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
    // 0. Invalid tile counts (0 and > SPACEMIT_MAX_TILES) must be rejected before creating an executor.
    run_bounded("invalid_executor_tile_counts", [] {
        (void) spacemit_executors_take();
        CHECK(spacemit_executor_create(0) == nullptr);
        CHECK(spacemit_executor_create(SPACEMIT_MAX_TILES + 1u) == nullptr);
        CHECK(spacemit_executors_take() == 0);
    });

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
// Mock-spert tests: TCM refresh across worker swaps, shrink + collective
// termination, deterministic fast-publish-next-gen, and broken barrier errors
// ---------------------------------------------------------------------------

struct tcm_obs {
    void * ptr  = nullptr;
    size_t size = 0;
};

struct tcm_trace {
    tcm_obs               step0_pre[spert::k_max_workers]  = {};
    tcm_obs               step0_post[spert::k_max_workers] = {};
    tcm_obs               step1_pre[spert::k_max_workers]  = {};
    std::atomic<uint32_t> step0_ran{ 0 };
    std::atomic<uint32_t> step1_ran{ 0 };

    void reset() {
        std::memset(step0_pre, 0, sizeof(step0_pre));
        std::memset(step0_post, 0, sizeof(step0_post));
        std::memset(step1_pre, 0, sizeof(step1_pre));
        step0_ran.store(0, std::memory_order_relaxed);
        step1_ran.store(0, std::memory_order_relaxed);
    }
};

tcm_trace g_tt;

bool tcm_step0_with_sync(spacemit_tile * tile, ggml_tensor *) {
    g_tt.step0_ran.fetch_add(1, std::memory_order_relaxed);
    g_tt.step0_pre[tile->ith] = { tile->tcm, tile->tcm_size };
    if (!spacemit_tile_sync(*tile)) {
        return false;
    }
    g_tt.step0_post[tile->ith] = { tile->tcm, tile->tcm_size };
    return true;
}

bool tcm_step1_check(spacemit_tile * tile, ggml_tensor *) {
    g_tt.step1_ran.fetch_add(1, std::memory_order_relaxed);
    g_tt.step1_pre[tile->ith] = { tile->tcm, tile->tcm_size };
    return true;
}

std::atomic<bool> g_det_release{ false };
std::atomic<bool> g_det_sync1_peer_done{ false };
std::atomic<int>  g_det_sync2_calls{ 0 };

bool det_fast_publish_step(spacemit_tile * tile, ggml_tensor *) {
    // Sync #1 is barrier generation 1 (sync_count 2 in mock_spert).
    // Tile 1 is held inside mock_spert::Context::sync() until tile 0 sets g_det_release right before failing!
    if (!spacemit_tile_sync(*tile)) {
        return false;
    }
    if (tile->ith == 0) {
        // Release tile 1 from inside sync #1 only AFTER tile 0 fails and enters barrier g+1?
        // We release right before returning false, and also test releasing after a short yield;
        // even better: tile 0 returns false -> publishes fail_gen=2 -> enters sync #2. To guarantee
        // tile 1 is still inside sync #1 until fail_gen is published, release via a separate monitor or
        // let tile 0 publish by failing immediately on step 0 while tile 1 is held on barrier 1.
        return false;
    }
    g_det_sync2_calls.fetch_add(1, std::memory_order_relaxed);
    return spacemit_tile_sync(*tile);
}

bool double_sync_shrink_step(spacemit_tile * tile, ggml_tensor *) {
    if (!spacemit_tile_sync(*tile)) {
        // When tile 0 fails TCM refresh inside sync #1, tile->tcm must already be cleared to nullptr
        // and tile->tcm_size must NOT have been shrunk locally on tile 0.
        CHECK(tile->tcm == nullptr);
        CHECK(tile->tcm_size == 512);
        return false;
    }
    if (tile->ith == 1) {
        // Signal tile 0's mock shared_buffer() to now return the shrunk buffer!
        // Tile 1 has already exited sync #1 with ok=true and is heading to sync #2.
        g_det_sync1_peer_done.store(true, std::memory_order_release);
    }
    g_det_sync2_calls.fetch_add(1, std::memory_order_relaxed);
    return spacemit_tile_sync(*tile);
}

bool pair_wait_after_sync_step(spacemit_tile * tile, ggml_tensor *) {
    if (!spacemit_tile_sync(*tile)) {
        CHECK(tile->tcm == nullptr);
        return false;
    }
    if (tile->ith == 1) {
        g_det_sync1_peer_done.store(true, std::memory_order_release);
    }
    return spacemit_pair_wait(*tile);
}

bool post_negotiation_pair_step(spacemit_tile * tile, ggml_tensor *) {
    g_tt.step0_ran.fetch_add(1, std::memory_order_relaxed);
    return spacemit_pair_wait(*tile);
}

void verify_spert_followup(spacemit_executor & exec, uint32_t n_tiles) {
    spert::g_config.reset();
    verify_followup_reuse(exec, n_tiles);
}

void test_spert_tcm_and_termination() {
    // 1. Worker swap on every barrier: verify exact pointers at step 0 (sync #1), after internal sync (#2),
    //    and at step 1 (sync #3); also verify last outer barrier (#4) does NOT invoke shared_buffer().
    run_bounded("spert_tcm_pointer_refresh", [] {
        spert::g_config.reset();
        g_tt.reset();
        auto                       exec    = spacemit_executor_create(2);
        const spacemit_plugin_step steps[] = { { tcm_step0_with_sync, nullptr }, { tcm_step1_check, nullptr } };
        CHECK(exec->run(steps, 2, nullptr, 0, {}));
        for (unsigned i = 0; i < 2; ++i) {
            CHECK(g_tt.step0_pre[i].ptr == spert::buffers[(i + 1) % 2]);
            CHECK(g_tt.step0_pre[i].size == 512);
            CHECK(g_tt.step0_post[i].ptr == spert::buffers[(i + 2) % 2]);
            CHECK(g_tt.step0_post[i].size == 512);
            CHECK(g_tt.step1_pre[i].ptr == spert::buffers[(i + 3) % 2]);
            CHECK(g_tt.step1_pre[i].size == 512);
        }
        // sync #4 is the last outer step barrier: no post-barrier TCM refresh should occur after it.
        CHECK(spert::g_config.sb_calls_at_sync[4].load(std::memory_order_relaxed) == 0);
    });

    // 2. Heterogeneous initial capacities (1024 B vs 512 B) and larger replacement buffers (1536 B):
    //    both tiles must expose exact agreed capacity (512 B) across all barriers while pointers refresh.
    run_bounded("spert_tcm_heterogeneous_and_larger_replacement", [] {
        spert::g_config.reset();
        spert::g_config.init_sizes[0]          = 1024;
        spert::g_config.init_sizes[1]          = 512;
        spert::g_config.post_sync_default_size = 1536;
        g_tt.reset();
        auto                       exec    = spacemit_executor_create(2);
        const spacemit_plugin_step steps[] = { { tcm_step0_with_sync, nullptr }, { tcm_step1_check, nullptr } };
        CHECK(exec->run(steps, 2, nullptr, 0, {}));
        for (unsigned i = 0; i < 2; ++i) {
            CHECK(g_tt.step0_pre[i].ptr == spert::buffers[(i + 1) % 2]);
            CHECK(g_tt.step0_pre[i].size == 512);
            CHECK(g_tt.step0_post[i].ptr == spert::buffers[(i + 2) % 2]);
            CHECK(g_tt.step0_post[i].size == 512);
            CHECK(g_tt.step1_pre[i].ptr == spert::buffers[(i + 3) % 2]);
            CHECK(g_tt.step1_pre[i].size == 512);
        }
    });

    // 3. Zero TCM on one tile (null or 0 bytes): both tiles must see nullptr and 0 size throughout.
    run_bounded("spert_tcm_zero_capacity", [] {
        auto                       exec    = spacemit_executor_create(2);
        const spacemit_plugin_step steps[] = { { tcm_step0_with_sync, nullptr }, { tcm_step1_check, nullptr } };

        for (int variant = 0; variant < 2; ++variant) {
            spert::g_config.reset();
            spert::g_config.init_sizes[0] = 512;
            spert::g_config.init_sizes[1] = 0;
            spert::g_config.init_null[1]  = (variant == 1);
            g_tt.reset();
            CHECK(exec->run(steps, 2, nullptr, 0, {}));
            for (unsigned i = 0; i < 2; ++i) {
                CHECK(g_tt.step0_pre[i].ptr == nullptr && g_tt.step0_pre[i].size == 0);
                CHECK(g_tt.step0_post[i].ptr == nullptr && g_tt.step0_post[i].size == 0);
                CHECK(g_tt.step1_pre[i].ptr == nullptr && g_tt.step1_pre[i].size == 0);
            }
            // No post-barrier shared_buffer() queries needed when agreed size is 0.
            CHECK(spert::g_config.sb_calls_at_sync[1].load(std::memory_order_relaxed) == 0);
            CHECK(spert::g_config.sb_calls_at_sync[2].load(std::memory_order_relaxed) == 0);
        }
    });

    // 4. Loss of capacity immediately after initial negotiation (sync #1):
    //    (a) peer entering a step with internal sync, (b) peer entering a normal step, (c) peer entering pair wait,
    //    (d) null replacement buffer. All must fail cleanly without hang, skip sentinel, and allow reuse.
    run_bounded("spert_tcm_shrink_after_negotiation", [] {
        auto exec = spacemit_executor_create(2);

        // (a) step 0 has internal sync + sentinel step 1 (size shrinks 512 -> 256)
        {
            spert::g_config.reset();
            spert::g_config.override_sync = 1;
            spert::g_config.override_tile = 0;
            spert::g_config.override_size = 256;
            g_tt.reset();
            g_sentinel_hits.store(0, std::memory_order_relaxed);
            const spacemit_plugin_step steps[] = { { tcm_step0_with_sync, nullptr }, { sentinel_step, nullptr } };
            CHECK(!exec->run(steps, 2, nullptr, 0, {}));
            // Tile 0 must never run step 0 after its post-negotiation refresh failed; sentinel never runs.
            CHECK(g_tt.step0_pre[0].ptr == nullptr);
            CHECK(g_sentinel_hits.load(std::memory_order_relaxed) == 0);
            verify_spert_followup(*exec, 2);
        }

        // (b) step 0 is normal (no internal sync), null buffer on tile 1 after negotiation + sentinel step 1
        {
            spert::g_config.reset();
            spert::g_config.override_sync = 1;
            spert::g_config.override_tile = 1;
            spert::g_config.override_null = true;
            g_tt.reset();
            g_sentinel_hits.store(0, std::memory_order_relaxed);
            const spacemit_plugin_step steps[] = { { tcm_step1_check, nullptr }, { sentinel_step, nullptr } };
            CHECK(!exec->run(steps, 2, nullptr, 0, {}));
            CHECK(g_tt.step1_pre[1].ptr == nullptr);
            CHECK(g_sentinel_hits.load(std::memory_order_relaxed) == 0);
            verify_spert_followup(*exec, 2);
        }

        // (c) step 0 has spacemit_pair_wait: tile 0 shrinks after negotiation, tile 1 wakes promptly without 10s wait
        {
            spert::g_config.reset();
            spert::g_config.override_sync = 1;
            spert::g_config.override_tile = 0;
            spert::g_config.override_size = 256;
            g_tt.reset();
            g_sentinel_hits.store(0, std::memory_order_relaxed);
            const spacemit_plugin_step steps[] = { { post_negotiation_pair_step, nullptr },
                                                   { sentinel_step, nullptr } };
            const auto                 t0      = std::chrono::steady_clock::now();
            CHECK(!exec->run(steps, 2, nullptr, 0, {}));
            const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            CHECK(elapsed_s < 2.0);
            CHECK(g_sentinel_hits.load(std::memory_order_relaxed) == 0);
            verify_spert_followup(*exec, 2);
        }
    });

    // 5. Loss of capacity after an internal sync (sync #2) with peer deterministically entering a second
    //    internal sync (double_sync_shrink) or a pair wait: must terminate collectively at g+1 and allow reuse.
    run_bounded("spert_tcm_shrink_after_internal_sync", [] {
        auto exec = spacemit_executor_create(2);

        // (a) Peer deterministically passes sync #1 and enters sync #2 while tile 0 shrinks at sync #1
        {
            spert::g_config.reset();
            g_det_sync1_peer_done.store(false, std::memory_order_relaxed);
            g_det_sync2_calls.store(0, std::memory_order_relaxed);
            g_sentinel_hits.store(0, std::memory_order_relaxed);
            spert::g_config.override_sync       = 2;  // sync #1 = negotiation, sync #2 = first spacemit_tile_sync
            spert::g_config.override_tile       = 0;
            spert::g_config.override_size       = 256;
            spert::g_config.override_wait_until = &g_det_sync1_peer_done;
            const spacemit_plugin_step steps[]  = { { double_sync_shrink_step, nullptr }, { sentinel_step, nullptr } };
            CHECK(!exec->run(steps, 2, nullptr, 0, {}));
            CHECK(g_det_sync2_calls.load(std::memory_order_relaxed) == 1);  // tile 1 reached sync #2 cleanly
            CHECK(g_sentinel_hits.load(std::memory_order_relaxed) == 0);
            verify_spert_followup(*exec, 2);
        }

        // (b) Peer deterministically passes sync #1 and enters spacemit_pair_wait while tile 0 shrinks at sync #1
        {
            spert::g_config.reset();
            g_det_sync1_peer_done.store(false, std::memory_order_relaxed);
            g_sentinel_hits.store(0, std::memory_order_relaxed);
            spert::g_config.override_sync       = 2;
            spert::g_config.override_tile       = 0;
            spert::g_config.override_size       = 128;
            spert::g_config.override_wait_until = &g_det_sync1_peer_done;
            const spacemit_plugin_step steps[]  = { { pair_wait_after_sync_step, nullptr },
                                                    { sentinel_step, nullptr } };
            const auto                 t0       = std::chrono::steady_clock::now();
            CHECK(!exec->run(steps, 2, nullptr, 0, {}));
            const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            CHECK(elapsed_s < 2.0);
            CHECK(g_sentinel_hits.load(std::memory_order_relaxed) == 0);
            verify_spert_followup(*exec, 2);
        }
    });

    // 6. Shrink after mid-launch outer step barrier vs after last outer step barrier:
    //    - Mid-launch shrink (sync #2 between step 0 and step 1): fails cleanly, step 2 sentinel never runs.
    //    - Last outer barrier shrink (sync #2 after step 0 when n_steps == 1): succeeds (no further TCM access).
    run_bounded("spert_tcm_shrink_outer_barrier", [] {
        auto exec = spacemit_executor_create(2);

        // Mid-launch outer barrier (step 0 has no internal sync, so sync #2 is outer barrier after step 0)
        {
            spert::g_config.reset();
            spert::g_config.override_sync = 2;
            spert::g_config.override_tile = 0;
            spert::g_config.override_size = 256;
            g_tt.reset();
            g_sentinel_hits.store(0, std::memory_order_relaxed);
            const spacemit_plugin_step steps[] = {
                { tcm_step1_check, nullptr },
                { tcm_step0_with_sync, nullptr },
                { sentinel_step, nullptr },
            };
            CHECK(!exec->run(steps, 3, nullptr, 0, {}));
            CHECK(g_tt.step0_pre[0].ptr == nullptr);  // tile 0 skipped step 1 after post-step-0 shrink
            CHECK(g_sentinel_hits.load(std::memory_order_relaxed) == 0);
            verify_spert_followup(*exec, 2);
        }

        // Last outer barrier (n_steps == 1, sync #2 is after final step): no refresh -> launch still succeeds
        {
            spert::g_config.reset();
            spert::g_config.override_sync = 2;
            spert::g_config.override_tile = 0;
            spert::g_config.override_size = 256;
            g_tt.reset();
            const spacemit_plugin_step steps[] = { { tcm_step1_check, nullptr } };
            CHECK(exec->run(steps, 1, nullptr, 0, {}));
            CHECK(spert::g_config.sb_calls_at_sync[2].load(std::memory_order_relaxed) == 0);
        }

        // Zero-step launch: no post-negotiation TCM refresh failure and succeeds cleanly
        {
            spert::g_config.reset();
            spert::g_config.override_sync = 1;
            spert::g_config.override_tile = 0;
            spert::g_config.override_size = 0;
            CHECK(exec->run(nullptr, 0, nullptr, 0, {}));
            CHECK(spert::g_config.sb_calls_at_sync[1].load(std::memory_order_relaxed) == 0);
        }
    });

    // 7. Deterministic fast-publish-next-gen: hold slow peer (tile 1) inside mock spert::Context::sync()
    //    right after physical barrier g releases until tile 0 has already published failure for g+1 and arrived
    //    at barrier g+1; tile 1 must NOT terminate at g and must still arrive at g+1 to release tile 0.
    run_bounded("spert_deterministic_fast_publish_next_gen", [] {
        auto exec = spacemit_executor_create(2);
        spert::g_config.reset();
        g_det_release.store(false, std::memory_order_relaxed);
        g_det_sync2_calls.store(0, std::memory_order_relaxed);
        g_sentinel_hits.store(0, std::memory_order_relaxed);

        // Hold tile 1 inside sync #2 (first internal spacemit_tile_sync) after physical barrier release until
        // tile 0 has returned false, published fail_gen=2, and entered barrier #3 (which releases tile 1
        // deterministically inside mock_spert::Context::sync()).
        spert::g_config.hold_sync    = 2;
        spert::g_config.hold_tile    = 1;
        spert::g_config.hold_release = &g_det_release;
        const spacemit_plugin_step steps[] = { { det_fast_publish_step, nullptr }, { sentinel_step, nullptr } };
        CHECK(!exec->run(steps, 2, nullptr, 0, {}));
        CHECK(g_det_release.load(std::memory_order_acquire));
        CHECK(g_det_sync2_calls.load(std::memory_order_relaxed) == 1);  // tile 1 did NOT exit at sync #1; reached #2
        CHECK(g_sentinel_hits.load(std::memory_order_relaxed) == 0);
        verify_spert_followup(*exec, 2);
    });

    // 8. Collective broken runtime barrier (Status::Error returned to all tiles at negotiation, internal sync,
    //    and outer barrier, matching observed libspert 0.6.3-0.7.6 collective ctx_sync() non-OK behavior):
    //    must unwind immediately without calling ctx->sync() again after non-OK status.
    run_bounded("spert_broken_runtime_barrier", [] {
        auto                       exec    = spacemit_executor_create(2);
        const spacemit_plugin_step steps[] = { { tcm_step0_with_sync, nullptr }, { sentinel_step, nullptr } };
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

    // 9. Oversized SPERT core grant (> SPACEMIT_MAX_TILES) must be rejected and released immediately,
    //    never retained inside persistent_stream; a subsequent valid grant on the same executor must succeed.
    run_bounded("spert_oversized_grant_released", [] {
        spert::g_config.reset();
        const unsigned created_before   = spert::g_config.streams_created.load(std::memory_order_relaxed);
        const unsigned destroyed_before = spert::g_config.streams_destroyed.load(std::memory_order_relaxed);
        CHECK(spert::g_config.live_streams.load(std::memory_order_relaxed) == 0);

        {
            auto                       exec    = spacemit_executor_create(2);
            const spacemit_plugin_step steps[] = { { sentinel_step, nullptr } };

            spert::g_config.override_core_count = SPACEMIT_MAX_TILES + 1u;
            g_sentinel_hits.store(0, std::memory_order_relaxed);
            CHECK(!exec->run(steps, 1, nullptr, 0, {}));
            CHECK(g_sentinel_hits.load(std::memory_order_relaxed) == 0);
            CHECK(spert::g_config.live_streams.load(std::memory_order_relaxed) == 0);
            CHECK(spert::g_config.streams_created.load(std::memory_order_relaxed) == created_before + 1u);
            CHECK(spert::g_config.streams_destroyed.load(std::memory_order_relaxed) == destroyed_before + 1u);

            // Clearing the oversized runtime grant allows the same executor to acquire a valid persistent stream.
            spert::g_config.override_core_count = 0;
            verify_spert_followup(*exec, 2);
            CHECK(spert::g_config.live_streams.load(std::memory_order_relaxed) == 1);
        }
        CHECK(spert::g_config.live_streams.load(std::memory_order_relaxed) == 0);
        CHECK(spert::g_config.streams_created.load(std::memory_order_relaxed) == created_before + 2u);
        CHECK(spert::g_config.streams_destroyed.load(std::memory_order_relaxed) == destroyed_before + 2u);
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
