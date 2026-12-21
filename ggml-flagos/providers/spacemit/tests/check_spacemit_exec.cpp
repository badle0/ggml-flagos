#include "flagos-spacemit-exec.h"

#ifdef FLAGOS_SPACEMIT_TEST_MOCK_SPERT
#    include <spert.hpp>
#endif

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                                           \
    do {                                                                                                      \
        if (!(cond)) {                                                                                        \
            std::fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond);                             \
            g_failures++;                                                                                     \
        }                                                                                                     \
    } while (0)

#define REQUIRE(cond)                                                                                         \
    do {                                                                                                      \
        if (!(cond)) {                                                                                        \
            std::fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond);                             \
            std::_Exit(1);                                                                                    \
        }                                                                                                     \
    } while (0)

#ifndef FLAGOS_SPACEMIT_TEST_MOCK_SPERT
struct env_override {
    std::string name;
    bool        had = false;
    std::string prev;

    env_override(const char * n, const char * val) : name(n) {
        if (const char * old = std::getenv(n)) {
            had  = true;
            prev = old;
        }
        set(val);
    }

    ~env_override() { set(had ? prev.c_str() : nullptr); }

    void set(const char * val) const {
#    if defined(_WIN32)
        _putenv_s(name.c_str(), val != nullptr ? val : "");
#    else
        if (val != nullptr) {
            setenv(name.c_str(), val, 1);
        } else {
            unsetenv(name.c_str());
        }
#    endif
    }
};
#endif

// Run a test case with a strict wall-clock watchdog so any barrier deadlock fails fast instead of hanging CI.
void run_bounded(const char * name, const std::function<void()> & fn, int timeout_ms = 5000) {
    std::mutex              mtx;
    std::condition_variable cv;
    bool                    done = false;
    std::thread             worker([&] {
        fn();
        {
            std::lock_guard<std::mutex> lock(mtx);
            done = true;
        }
        cv.notify_one();
    });
    {
        std::unique_lock<std::mutex> lock(mtx);
        if (!cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] { return done; })) {
            std::fprintf(stderr, "FAIL: %s timed out after %d ms (deadlock/hang)\n", name, timeout_ms);
            std::_Exit(1);
        }
    }
    worker.join();
}

// Reusable sentinel step and healthy follow-up step for collective-termination checks.
std::atomic<uint32_t> g_sentinel_hits{ 0 };
std::atomic<uint32_t> g_followup_mask{ 0 };

bool sentinel_step(spacemit_tile *, ggml_tensor *) {
    g_sentinel_hits.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool followup_step(spacemit_tile * tile, ggml_tensor *) {
    if (tile->sync != nullptr && !spacemit_tile_sync(*tile)) {
        return false;
    }
    g_followup_mask.fetch_or(uint32_t{ 1 } << tile->ith, std::memory_order_relaxed);
    return true;
}

void verify_followup_reuse(spacemit_executor & exec, uint32_t n_tiles) {
    g_followup_mask.store(0, std::memory_order_relaxed);
    const spacemit_plugin_step steps[] = { { followup_step, nullptr }, { followup_step, nullptr } };
    CHECK(exec.run(steps, 2, nullptr, 0, {}));
    const uint32_t want = (uint32_t{ 1 } << n_tiles) - 1u;
    CHECK(g_followup_mask.load(std::memory_order_relaxed) == want);
}

// ---------------------------------------------------------------------------
// Collective termination tests (shared by host_executor and spert_executor)
// ---------------------------------------------------------------------------

struct fail_coord {
    std::atomic<uint32_t> entered{ 0 };
    std::atomic<uint32_t> sync1_ok{ 0 };
    std::atomic<uint32_t> sync2_ok{ 0 };
    std::atomic<uint32_t> pair_entered{ 0 };
    uint32_t              fail_mask_before_sync1 = 0;
    uint32_t              fail_mask_before_sync2 = 0;
    uint32_t              fail_mask_after_syncs  = 0;
    uint32_t              wait_enter_count       = 0;
    uint32_t              wait_sync1_count       = 0;
    int                   num_syncs              = 1;
    bool                  use_pair_wait          = false;
    bool                  yield_non_failing      = false;

    void reset() {
        entered.store(0, std::memory_order_relaxed);
        sync1_ok.store(0, std::memory_order_relaxed);
        sync2_ok.store(0, std::memory_order_relaxed);
        pair_entered.store(0, std::memory_order_relaxed);
        fail_mask_before_sync1 = 0;
        fail_mask_before_sync2 = 0;
        fail_mask_after_syncs  = 0;
        wait_enter_count       = 0;
        wait_sync1_count       = 0;
        num_syncs              = 1;
        use_pair_wait          = false;
        yield_non_failing      = false;
    }
};

fail_coord g_fc;

bool coord_step(spacemit_tile * tile, ggml_tensor *) {
    const uint32_t bit = uint32_t{ 1 } << tile->ith;
    g_fc.entered.fetch_add(1, std::memory_order_acq_rel);

    if ((g_fc.fail_mask_before_sync1 & bit) != 0) {
        while (g_fc.entered.load(std::memory_order_acquire) < g_fc.wait_enter_count) {
            std::this_thread::yield();
        }
        return false;
    }

    if (g_fc.num_syncs >= 1) {
        if (!spacemit_tile_sync(*tile)) {
            return false;
        }
        g_fc.sync1_ok.fetch_add(1, std::memory_order_acq_rel);
    }

    if ((g_fc.fail_mask_before_sync2 & bit) != 0) {
        while (g_fc.sync1_ok.load(std::memory_order_acquire) < g_fc.wait_sync1_count) {
            std::this_thread::yield();
        }
        return false;
    }

    if (g_fc.yield_non_failing) {
        std::this_thread::yield();
    }

    if (g_fc.use_pair_wait) {
        g_fc.pair_entered.fetch_add(1, std::memory_order_acq_rel);
        if (!spacemit_pair_wait(*tile)) {
            return false;
        }
    }

    if (g_fc.num_syncs >= 2) {
        if (!spacemit_tile_sync(*tile)) {
            return false;
        }
        g_fc.sync2_ok.fetch_add(1, std::memory_order_acq_rel);
    }

    if ((g_fc.fail_mask_after_syncs & bit) != 0) {
        return false;
    }
    return true;
}

void test_collective_termination_common() {
    // 1. Failure before first internal sync (2 tiles, + sentinel step, + follow-up reuse)
    run_bounded("fail_before_first_sync", [] {
        auto exec = spacemit_executor_create(2);
        g_fc.reset();
        g_fc.num_syncs              = 1;
        g_fc.fail_mask_before_sync1 = 1u << 0;
        g_fc.wait_enter_count       = 2;
        g_sentinel_hits.store(0, std::memory_order_relaxed);
        const spacemit_plugin_step steps[] = { { coord_step, nullptr }, { sentinel_step, nullptr } };
        CHECK(!exec->run(steps, 2, nullptr, 0, {}));
        CHECK(g_fc.sync1_ok.load(std::memory_order_relaxed) == 0);
        CHECK(g_sentinel_hits.load(std::memory_order_relaxed) == 0);
        verify_followup_reuse(*exec, 2);
    });

    // 2. Failure between two internal syncs (2 tiles, + sentinel step, + follow-up reuse)
    run_bounded("fail_between_two_syncs", [] {
        auto exec = spacemit_executor_create(2);
        g_fc.reset();
        g_fc.num_syncs              = 2;
        g_fc.fail_mask_before_sync2 = 1u << 0;
        g_fc.wait_sync1_count       = 2;
        g_sentinel_hits.store(0, std::memory_order_relaxed);
        const spacemit_plugin_step steps[] = { { coord_step, nullptr }, { sentinel_step, nullptr } };
        CHECK(!exec->run(steps, 2, nullptr, 0, {}));
        CHECK(g_fc.sync1_ok.load(std::memory_order_relaxed) == 2);
        CHECK(g_fc.sync2_ok.load(std::memory_order_relaxed) == 0);
        CHECK(g_sentinel_hits.load(std::memory_order_relaxed) == 0);
        verify_followup_reuse(*exec, 2);
    });

    // 3. Failure after last internal sync (both early return and opt.fail_step, + sentinel step, + reuse)
    run_bounded("fail_after_last_sync", [] {
        auto exec = spacemit_executor_create(2);
        const spacemit_plugin_step steps[] = { { coord_step, nullptr }, { sentinel_step, nullptr } };

        g_fc.reset();
        g_fc.num_syncs             = 1;
        g_fc.fail_mask_after_syncs = 1u << 1;
        g_sentinel_hits.store(0, std::memory_order_relaxed);
        CHECK(!exec->run(steps, 2, nullptr, 0, {}));
        CHECK(g_fc.sync1_ok.load(std::memory_order_relaxed) == 2);
        CHECK(g_sentinel_hits.load(std::memory_order_relaxed) == 0);
        verify_followup_reuse(*exec, 2);

        g_fc.reset();
        g_fc.num_syncs = 1;
        g_sentinel_hits.store(0, std::memory_order_relaxed);
        spacemit_run_options opt{};
        opt.fail_step = 0;
        CHECK(!exec->run(steps, 2, nullptr, 0, opt));
        CHECK(g_fc.sync1_ok.load(std::memory_order_relaxed) == 2);
        CHECK(g_sentinel_hits.load(std::memory_order_relaxed) == 0);
        verify_followup_reuse(*exec, 2);
    });

    // 4. Failure on multiple tiles simultaneously (4 tiles, before sync #1 and between sync #1 and #2)
    run_bounded("fail_multiple_tiles", [] {
        auto exec = spacemit_executor_create(4);
        const spacemit_plugin_step steps[] = { { coord_step, nullptr }, { sentinel_step, nullptr } };

        g_fc.reset();
        g_fc.num_syncs              = 2;
        g_fc.fail_mask_before_sync1 = (1u << 0) | (1u << 2);
        g_fc.wait_enter_count       = 4;
        g_sentinel_hits.store(0, std::memory_order_relaxed);
        CHECK(!exec->run(steps, 2, nullptr, 0, {}));
        CHECK(g_fc.sync1_ok.load(std::memory_order_relaxed) == 0);
        CHECK(g_sentinel_hits.load(std::memory_order_relaxed) == 0);
        verify_followup_reuse(*exec, 4);

        g_fc.reset();
        g_fc.num_syncs              = 2;
        g_fc.fail_mask_before_sync2 = (1u << 0) | (1u << 3);
        g_fc.wait_sync1_count       = 4;
        g_sentinel_hits.store(0, std::memory_order_relaxed);
        CHECK(!exec->run(steps, 2, nullptr, 0, {}));
        CHECK(g_fc.sync1_ok.load(std::memory_order_relaxed) == 4);
        CHECK(g_fc.sync2_ok.load(std::memory_order_relaxed) == 0);
        CHECK(g_sentinel_hits.load(std::memory_order_relaxed) == 0);
        verify_followup_reuse(*exec, 4);
    });

    // 5. Fast tile publishes failure for g+1 while peer is leaving barrier g (repeated stress + multi-step)
    run_bounded("fast_publish_next_gen", [] {
        auto exec = spacemit_executor_create(4);
        const spacemit_plugin_step steps_2sync[] = { { coord_step, nullptr }, { sentinel_step, nullptr } };
        for (int iter = 0; iter < 32; iter++) {
            g_fc.reset();
            g_fc.num_syncs              = 2;
            g_fc.fail_mask_before_sync2 = 1u << (iter % 4);
            g_fc.wait_sync1_count       = 1;  // fail immediately after leaving sync #1 without waiting for peers
            g_fc.yield_non_failing      = true;
            g_sentinel_hits.store(0, std::memory_order_relaxed);
            CHECK(!exec->run(steps_2sync, 2, nullptr, 0, {}));
            CHECK(g_sentinel_hits.load(std::memory_order_relaxed) == 0);
        }
        verify_followup_reuse(*exec, 4);

        // Multi-step: step 0 passes normally (outer barrier g), then fast tile fails immediately at start of step 1
        // before step 1's internal sync (g+1), followed by sentinel step 2.
        const spacemit_plugin_step steps_multi[] = {
            { followup_step, nullptr },
            { coord_step, nullptr },
            { sentinel_step, nullptr },
        };
        for (int iter = 0; iter < 32; iter++) {
            g_fc.reset();
            g_fc.num_syncs              = 1;
            g_fc.fail_mask_before_sync1 = 1u << (iter % 4);
            g_fc.wait_enter_count       = 1;  // fail immediately after leaving step 0's outer barrier
            g_fc.yield_non_failing      = true;
            g_sentinel_hits.store(0, std::memory_order_relaxed);
            CHECK(!exec->run(steps_multi, 3, nullptr, 0, {}));
            CHECK(g_sentinel_hits.load(std::memory_order_relaxed) == 0);
        }
        verify_followup_reuse(*exec, 4);
    });

    // 6. Waiting pair woken promptly by collective failure + sentinel skipped + reuse
    run_bounded("waiting_pair_with_failure", [] {
        auto exec = spacemit_executor_create(4);
        const spacemit_plugin_step steps[] = { { coord_step, nullptr }, { sentinel_step, nullptr } };

        g_fc.reset();
        g_fc.num_syncs              = 2;
        g_fc.use_pair_wait          = true;
        g_fc.fail_mask_before_sync2 = 1u << 0;  // tile 0 fails while partner tile 1 enters spacemit_pair_wait
        g_fc.wait_sync1_count       = 4;
        g_sentinel_hits.store(0, std::memory_order_relaxed);

        const auto t0 = std::chrono::steady_clock::now();
        CHECK(!exec->run(steps, 2, nullptr, 0, {}));
        const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        CHECK(elapsed_s < 2.0);
        CHECK(g_fc.sync1_ok.load(std::memory_order_relaxed) == 4);
        CHECK(g_fc.sync2_ok.load(std::memory_order_relaxed) == 0);
        CHECK(g_sentinel_hits.load(std::memory_order_relaxed) == 0);
        verify_followup_reuse(*exec, 4);
    });
}

#ifndef FLAGOS_SPACEMIT_TEST_MOCK_SPERT

bool serial_check_no_sync_step(spacemit_tile * tile, ggml_tensor *) {
    CHECK(tile->sync == nullptr);
    return !spacemit_tile_sync(*tile);  // must return false cleanly in serial mode
}

bool serial_balanced_pair_step(spacemit_tile * tile, ggml_tensor *) {
    return spacemit_pair_wait(*tile);
}

bool serial_unbalanced_pair_step(spacemit_tile * tile, ggml_tensor *) {
    if (tile->ith == 0) {
        return spacemit_pair_wait(*tile);
    }
    return true;
}

void test_host_serial_mode() {
    run_bounded("host_serial_mode_preserved", [] {
        env_override ser("FLAGOS_SPACEMIT_TEST_THREADS", "0");
        auto         exec = spacemit_executor_create(2);
        CHECK(std::strstr(exec->name(), "serial") != nullptr);

        // Calling spacemit_tile_sync returns false cleanly (kernel checks return value)
        const spacemit_plugin_step s_no_sync = { serial_check_no_sync_step, nullptr };
        CHECK(exec->run(&s_no_sync, 1, nullptr, 0, {}));

        // Balanced pair waits pass
        const spacemit_plugin_step s_bal = { serial_balanced_pair_step, nullptr };
        CHECK(exec->run(&s_bal, 1, nullptr, 0, {}));

        // Unbalanced pair waits fail cleanly
        const spacemit_plugin_step s_unbal = { serial_unbalanced_pair_step, nullptr };
        CHECK(!exec->run(&s_unbal, 1, nullptr, 0, {}));

        // Follow-up launch still succeeds
        CHECK(exec->run(&s_bal, 1, nullptr, 0, {}));
    });
}

#else  // FLAGOS_SPACEMIT_TEST_MOCK_SPERT

// ---------------------------------------------------------------------------
// Mock-spert tests: deterministic fast-publish-next-gen and broken barrier errors
// ---------------------------------------------------------------------------

std::atomic<bool> g_det_release{ false };
std::atomic<int>  g_det_sync2_calls{ 0 };

bool det_fast_publish_step(spacemit_tile * tile, ggml_tensor *) {
    if (!spacemit_tile_sync(*tile)) {
        return false;
    }
    if (tile->ith == 0) {
        return false;
    }
    g_det_sync2_calls.fetch_add(1, std::memory_order_relaxed);
    return spacemit_tile_sync(*tile);
}

bool spert_sync_only_step(spacemit_tile * tile, ggml_tensor *) {
    return spacemit_tile_sync(*tile);
}

void verify_spert_followup(spacemit_executor & exec, uint32_t n_tiles) {
    spert::g_config.reset();
    verify_followup_reuse(exec, n_tiles);
}

void test_spert_tcm_and_termination() {
    // 1. Deterministic fast-publish-next-gen: hold slow peer (tile 1) inside mock spert::Context::sync()
    //    right after physical barrier g releases until tile 0 has already published failure for g+1 and arrived
    //    at barrier g+1; tile 1 must NOT terminate at g and must still arrive at g+1 to release tile 0.
    run_bounded("spert_deterministic_fast_publish_next_gen", [] {
        auto exec = spacemit_executor_create(2);
        spert::g_config.reset();
        g_det_release.store(false, std::memory_order_relaxed);
        g_det_sync2_calls.store(0, std::memory_order_relaxed);
        g_sentinel_hits.store(0, std::memory_order_relaxed);

        spert::g_config.hold_sync    = 2;
        spert::g_config.hold_tile    = 1;
        spert::g_config.hold_release = &g_det_release;
        const spacemit_plugin_step steps[] = { { det_fast_publish_step, nullptr }, { sentinel_step, nullptr } };
        CHECK(!exec->run(steps, 2, nullptr, 0, {}));
        CHECK(g_det_release.load(std::memory_order_acquire));
        CHECK(g_det_sync2_calls.load(std::memory_order_relaxed) == 1);
        CHECK(g_sentinel_hits.load(std::memory_order_relaxed) == 0);
        verify_spert_followup(*exec, 2);
    });

    // 2. Collective broken runtime barrier: must unwind immediately without calling ctx->sync() again.
    run_bounded("spert_broken_runtime_barrier", [] {
        auto                       exec    = spacemit_executor_create(2);
        const spacemit_plugin_step steps[] = { { spert_sync_only_step, nullptr }, { sentinel_step, nullptr } };
        for (unsigned err_sync : { 1u, 2u, 3u }) {
            spert::g_config.reset();
            spert::g_config.error_on_sync = err_sync;
            g_sentinel_hits.store(0, std::memory_order_relaxed);
            CHECK(!exec->run(steps, 2, nullptr, 0, {}));
            CHECK(spert::g_config.sync_after_error.load(std::memory_order_relaxed) == 0);
            CHECK(g_sentinel_hits.load(std::memory_order_relaxed) == 0);
            verify_spert_followup(*exec, 2);
        }
    });
}

#endif  // !FLAGOS_SPACEMIT_TEST_MOCK_SPERT

}  // namespace

int main() {
#ifndef FLAGOS_SPACEMIT_TEST_MOCK_SPERT
    env_override thr("FLAGOS_SPACEMIT_TEST_THREADS", "1");
    test_collective_termination_common();
    test_host_serial_mode();
    if (g_failures == 0) {
        std::printf("flagos-check-spacemit-exec-host: all checks passed\n");
    }
#else
    spert::g_config.reset();
    test_collective_termination_common();
    test_spert_tcm_and_termination();
    if (g_failures == 0) {
        std::printf("flagos-check-spacemit-exec-spert: all checks passed\n");
    }
#endif
    return g_failures == 0 ? 0 : 1;
}
