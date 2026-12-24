#pragma once

// Test-only mock of spine-runtime's spert.hpp used exclusively by flagos-check-spacemit-exec-spert.
// Simulates legal worker reassignment on every ctx->sync() barrier, heterogeneous/zero/growing/shrinking
// per-worker shared buffers, deterministic post-barrier coordination, and non-OK barrier status.

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace spert {

enum class Status { Ok = 0, Error = 1 };

inline int status_code(Status s) {
    return static_cast<int>(s);
}

struct SharedBufferView {
    void * data;
    size_t size;
};

struct Grid {
    unsigned n;
};

struct Future {
    Status sync() const { return Status::Ok; }
};

constexpr unsigned k_max_workers = 8;
constexpr size_t   k_buf_cap     = 2048;

alignas(128) inline char buffers[k_max_workers][k_buf_cap];

struct MockConfig {
    bool                  swap_on_sync           = true;
    size_t                init_sizes[k_max_workers] = { 512, 512, 512, 512, 512, 512, 512, 512 };
    bool                  init_null[k_max_workers]  = {};
    size_t                post_sync_default_size = 512;

    // Optional single-tile shared_buffer() override at a specific post-sync generation (sync_count >= 1).
    unsigned              override_sync          = 0;
    unsigned              override_tile          = 0;
    size_t                override_size          = 0;
    bool                  override_null          = false;
    std::atomic<bool> *   override_wait_until    = nullptr;

    // Optional deterministic hold inside sync() right after physical barrier release, before returning to caller.
    unsigned              hold_sync              = 0;
    unsigned              hold_tile              = 0;
    std::atomic<bool> *   hold_release           = nullptr;

    // Optional collective barrier failure injection: returns Status::Error to all tiles on the
    // error_on_sync-th sync() call (1-based), matching observed libspert (0.6.3-0.7.6) collective ctx_sync()
    // non-OK returns (e.g. Status::NoMem when launch grid barrier allocation failed).
    unsigned              error_on_sync          = 0;

    // Optional stream grant overrides and lifetime counters for testing grant validation/release.
    unsigned              override_core_count    = 0;
    std::atomic<int>      live_streams{ 0 };
    std::atomic<unsigned> streams_created{ 0 };
    std::atomic<unsigned> streams_destroyed{ 0 };

    // Diagnostics reset on each Stream::launch().
    std::atomic<unsigned> sync_after_error{ 0 };
    std::atomic<unsigned> sb_calls_at_sync[16]   = {};

    void reset() {
        swap_on_sync           = true;
        post_sync_default_size = 512;
        for (unsigned i = 0; i < k_max_workers; ++i) {
            init_sizes[i] = 512;
            init_null[i]  = false;
        }
        override_sync       = 0;
        override_tile       = 0;
        override_size       = 0;
        override_null       = false;
        override_wait_until = nullptr;
        hold_sync           = 0;
        hold_tile           = 0;
        hold_release        = nullptr;
        error_on_sync       = 0;
        override_core_count = 0;
        sync_after_error.store(0, std::memory_order_relaxed);
        for (auto & c : sb_calls_at_sync) {
            c.store(0, std::memory_order_relaxed);
        }
    }
};

inline MockConfig g_config{};

struct BarrierState {
    std::mutex              mtx;
    std::condition_variable cv;
    unsigned                n       = 2;
    unsigned                arrived = 0;
    unsigned                round   = 0;

    void wait() {
        std::unique_lock<std::mutex> lock(mtx);
        const unsigned               r = round;
        if (++arrived == n) {
            arrived = 0;
            round++;
            cv.notify_all();
        } else {
            cv.wait(lock, [&] { return round != r; });
        }
    }
};

struct Context {
    unsigned       id;
    unsigned       n;
    unsigned       sync_count = 0;
    bool           saw_error  = false;
    BarrierState * barrier    = nullptr;

    unsigned program_id(int) const { return id; }
    unsigned grid_dim(int) const { return n; }

    unsigned current_worker() const { return g_config.swap_on_sync ? ((id + sync_count) % n) : id; }

    SharedBufferView shared_buffer() const {
        if (sync_count < 16) {
            g_config.sb_calls_at_sync[sync_count].fetch_add(1, std::memory_order_relaxed);
        }
        const unsigned w = current_worker();
        if (sync_count == 0) {
            if (g_config.init_null[id]) {
                return { nullptr, 0 };
            }
            return { buffers[w], g_config.init_sizes[id] };
        }
        if (g_config.override_sync != 0 && sync_count == g_config.override_sync && id == g_config.override_tile) {
            if (g_config.override_wait_until != nullptr) {
                while (!g_config.override_wait_until->load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
            }
            if (g_config.override_null) {
                return { nullptr, 0 };
            }
            return { buffers[w], g_config.override_size };
        }
        return { buffers[w], g_config.post_sync_default_size };
    }

    Status sync() {
        if (saw_error) {
            g_config.sync_after_error.fetch_add(1, std::memory_order_relaxed);
            return Status::Error;
        }
        // If another tile is held leaving the previous barrier (hold_sync == sync_count), entering the next
        // barrier proves this tile has already published any failure for generation `sync_count` and arrived here.
        if (g_config.hold_sync != 0 && sync_count == g_config.hold_sync && id != g_config.hold_tile &&
            g_config.hold_release != nullptr) {
            g_config.hold_release->store(true, std::memory_order_release);
        }
        barrier->wait();
        sync_count++;
        if (g_config.error_on_sync != 0 && sync_count == g_config.error_on_sync) {
            saw_error = true;
            return Status::Error;
        }
        if (g_config.hold_sync != 0 && sync_count == g_config.hold_sync && id == g_config.hold_tile &&
            g_config.hold_release != nullptr) {
            while (!g_config.hold_release->load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
        }
        return Status::Ok;
    }
};

struct Stream {
    unsigned n_cores;

    explicit Stream(unsigned n)
        : n_cores(g_config.override_core_count != 0 ? g_config.override_core_count : n) {
        g_config.streams_created.fetch_add(1, std::memory_order_relaxed);
        g_config.live_streams.fetch_add(1, std::memory_order_relaxed);
    }

    ~Stream() {
        g_config.live_streams.fetch_sub(1, std::memory_order_relaxed);
        g_config.streams_destroyed.fetch_add(1, std::memory_order_relaxed);
    }

    Stream(const Stream &)             = delete;
    Stream & operator=(const Stream &) = delete;

    bool valid() const {
        return g_config.override_core_count != 0 ? (n_cores > 0) : (n_cores > 0 && n_cores <= k_max_workers);
    }

    unsigned core_count() const { return n_cores; }

    template <typename Fn, typename Arg>
    Future launch(Grid g, Fn fn, Arg arg) {
        g_config.sync_after_error.store(0, std::memory_order_relaxed);
        for (auto & c : g_config.sb_calls_at_sync) {
            c.store(0, std::memory_order_relaxed);
        }
        BarrierState barrier;
        barrier.n = g.n;
        std::vector<std::thread> threads;
        threads.reserve(g.n);
        for (unsigned i = 0; i < g.n; ++i) {
            threads.emplace_back([i, g, fn, arg, &barrier] {
                Context ctx{ i, g.n, 0, false, &barrier };
                fn(&ctx, arg);
            });
        }
        for (auto & t : threads) {
            t.join();
        }
        return {};
    }
};

}  // namespace spert
