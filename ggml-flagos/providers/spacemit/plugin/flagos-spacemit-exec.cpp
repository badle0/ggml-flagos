#include "flagos-spacemit-exec.h"

#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>

#if defined(GGML_FLAGOS_SPACEMIT_SPERT)
#    include <spert.hpp>
#else
#    include <condition_variable>
#    include <thread>
#endif

// the pair waits of one launch (spacemit_pair_wait). The counts only grow during the launch, so the waits of all its
// steps continue one count
struct spacemit_pairs {
    struct alignas(64) counter {  // one cache line each: the two tiles of a pair spin on theirs
        std::atomic<uint32_t> calls{ 0 };
    };
    struct alignas(64) own {  // one cache line each too: in one line every tile's wait would take it from the others
        uint32_t calls = 0;
    };
    counter                   by_pair[SPACEMIT_MAX_TILES / 2];  // the calls of both tiles of the pair
    own                       by_tile[SPACEMIT_MAX_TILES];      // each tile's own calls, written only by that tile
    const std::atomic<bool> * failed     = nullptr;             // the launch's failure flag
    bool                      concurrent = true;                // false: the tiles run one after another; only count
};

bool spacemit_pair_wait(const spacemit_tile & tile) {
    GGML_ASSERT(tile.pairs != nullptr);
    spacemit_pairs & p = *tile.pairs;
    const uint32_t   n = ++p.by_tile[tile.ith].calls;
    if (!p.concurrent) {
        return true;
    }
    std::atomic<uint32_t> & both = p.by_pair[tile.ith / 2].calls;
    both.fetch_add(1, std::memory_order_acq_rel);
    // the clock is read only by a slow wait: the timing starts at the first 65,536 spins
    bool                                  timing = false;
    std::chrono::steady_clock::time_point start;
    for (uint32_t spin = 1; both.load(std::memory_order_acquire) < 2 * n; spin++) {
        if (p.failed->load(std::memory_order_relaxed)) {
            return false;
        }
        if (spin % 65536 == 0) {
            const auto now = std::chrono::steady_clock::now();
            if (!timing) {
                timing = true;
                start  = now;
            } else if (now - start > std::chrono::seconds(10)) {
                GGML_LOG_ERROR("FlagOS SpacemiT: tile %u waited 10 s for tile %u at pair wait %u\n", tile.ith, tile.ith ^ 1u, n);
                return false;
            }
        }
#if defined(__riscv_zihintpause)
        __asm__ __volatile__("pause");
#endif
    }
    return true;
}

bool spacemit_pair_shared(const spacemit_tile & tile) {
    GGML_ASSERT(tile.pairs != nullptr);
    return (tile.ith ^ 1u) < tile.nth && tile.pairs->concurrent;
}

bool spacemit_tile_sync(spacemit_tile & tile) {
    if (tile.sync == nullptr) {
        GGML_LOG_ERROR("FlagOS SpacemiT: tile %u called spacemit_tile_sync() without a concurrent executor barrier\n",
                       tile.ith);
        return false;
    }
    return tile.sync(&tile);
}

namespace {

std::atomic<uint64_t> g_steps_launched{ 0 };    // test-only (spacemit_steps_take)
std::atomic<uint64_t> g_executors_created{ 0 };  // test-only (spacemit_executors_take)

constexpr uint64_t k_no_fail_gen = std::numeric_limits<uint64_t>::max();

struct spacemit_launch {
    const spacemit_plugin_step * steps          = nullptr;
    size_t                       n_steps        = 0;
    void *                       workspace      = nullptr;
    size_t                       workspace_size = 0;
    int64_t                      fail_step      = -1;
    std::atomic<bool>            failed{ false };
    std::atomic<uint64_t>        fail_gen{ k_no_fail_gen };  // earliest grid barrier generation that terminates launch
    std::atomic<bool>            tcm_error_logged{ false };  // log post-barrier TCM shrink at most once per launch
    size_t               tcm_sizes[SPACEMIT_MAX_TILES] = {};  // each tile's TCM, so all can agree on one size
    spacemit_pairs       pairs;
    spacemit_run_stats * stats      = nullptr;  // test-only (E3c): where the tiles note their times, if anywhere
    size_t               stats_base = 0;        // the first step of this launch in stats

    spacemit_launch() { pairs.failed = &failed; }
};

enum class spacemit_barrier_result {
    ok,
    terminated,     // collective termination completed at this grid barrier (fail_gen <= g)
    runtime_error,  // underlying runtime barrier failed; do not attempt another grid wait
};

// Per-tile collective termination state, shared by the spine-runtime and threaded host executors.
// Every physical grid barrier (initial negotiation, intra-step sync, outer step barrier) consumes one generation.
struct spacemit_tile_state {
    spacemit_launch * launch     = nullptr;
    uint64_t          next_gen   = 0;
    bool              terminated = false;
};

// Publish fail_gen before setting failed=true so any peer woken from spacemit_pair_wait() or checking failed
// before arriving at barrier `gen` is guaranteed to observe fail_gen <= gen after the barrier releases.
void spacemit_publish_failure(spacemit_launch & launch, uint64_t gen) {
    uint64_t cur = launch.fail_gen.load(std::memory_order_relaxed);
    while (gen < cur && !launch.fail_gen.compare_exchange_weak(cur, gen, std::memory_order_release,
                                                               std::memory_order_relaxed)) {
    }
    launch.failed.store(true, std::memory_order_release);
}

template <typename WaitFn>
spacemit_barrier_result spacemit_grid_barrier(spacemit_tile_state & state, WaitFn && wait_fn) {
    GGML_ASSERT(!state.terminated);
    const uint64_t g = state.next_gen;
    if (!wait_fn()) {
        // Observed spine-runtime (libspert 0.6.3 / 0.7.2 / 0.7.6) ctx_sync() returns non-OK only collectively
        // (Status::NoMem when the launch's shared grid barrier was not allocated, or Status::Unsupported outside
        // a tile); barrier_coro returns Status::Ok on normal paths and stream cancellation/deadlock are retired
        // via the launch Future. Do not attempt a speculative recovery barrier after a non-OK wait status; if a
        // future runtime ever returned an asymmetric per-tile error here, peers still inside ctx->sync() would
        // rely on runtime deadlock detection or stream teardown.
        state.launch->failed.store(true, std::memory_order_release);
        state.terminated = true;
        return spacemit_barrier_result::runtime_error;
    }
    state.next_gen = g + 1;
    if (state.launch->fail_gen.load(std::memory_order_acquire) <= g) {
        state.terminated = true;
        return spacemit_barrier_result::terminated;
    }
    return spacemit_barrier_result::ok;
}

bool spacemit_run_step(const spacemit_launch & launch, size_t i, spacemit_tile & tile) {
    const spacemit_plugin_step & step = launch.steps[i];
    const bool                   ok   = step.fn(&tile, step.node);
    return ok && !(static_cast<int64_t>(i) == launch.fail_step && tile.ith == 0);
}

// test-only (structural-experiments.md E3c): the tiles read the clock only when their launch keeps statistics. A tile
// writes its kernel times into its own row of stats->kernel_ns and its barrier time once, at the end of the launch, so
// the tiles do not share cache lines step by step
using spacemit_clock = std::chrono::steady_clock;

spacemit_clock::time_point spacemit_stats_now(const spacemit_launch & launch) {
    return launch.stats != nullptr ? spacemit_clock::now() : spacemit_clock::time_point{};
}

uint64_t spacemit_ns(spacemit_clock::duration d) {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(d).count());
}

// tile ith spent t0 to t1 in step i's kernel and t1 to t2 at the barrier after it; returns the barrier time
uint64_t spacemit_stats_step(const spacemit_launch & launch, size_t i, uint32_t ith, spacemit_clock::time_point t0,
                             spacemit_clock::time_point t1, spacemit_clock::time_point t2) {
    spacemit_run_stats * stats   = launch.stats;
    const size_t         at      = ith * stats->stride + launch.stats_base + i;
    const uint64_t       barrier = spacemit_ns(t2 - t1);
    stats->kernel_ns[at]         = static_cast<uint32_t>(spacemit_ns(t1 - t0));
    stats->step_barrier_ns[at]   = static_cast<uint32_t>(barrier);
    return barrier;
}

// before a launch of nth tiles: its steps follow those of the graph's earlier launches
void spacemit_stats_begin(spacemit_launch & launch, spacemit_run_stats * stats, uint32_t nth) {
    launch.stats = stats;
    if (stats == nullptr) {
        return;
    }
    GGML_ASSERT(stats->n_steps + launch.n_steps <= stats->stride && nth <= stats->max_tiles);
    stats->n_tiles    = nth;
    launch.stats_base = stats->n_steps;
    stats->n_steps += launch.n_steps;
}

// after the host's wait for the launch, which it started at t
void spacemit_stats_end(const spacemit_launch & launch, spacemit_clock::time_point t) {
    if (launch.stats != nullptr) {
        launch.stats->launches++;
        launch.stats->launch_us += std::chrono::duration<double, std::micro>(spacemit_clock::now() - t).count();
    }
}

// Shared step loop for both spine-runtime and threaded host executors:
// every recoverable failure terminates all tiles collectively at the same physical grid barrier (whether entered
// through spacemit_tile_sync() or the outer step barrier). A tile whose internal sync already completed the
// terminating barrier (or hit a runtime barrier error) breaks directly without joining another barrier.
template <typename WaitFn, typename PostBarrierFn>
void spacemit_run_tile_steps(spacemit_launch & launch, spacemit_tile_state & state, spacemit_tile & tile,
                             WaitFn && wait_fn, PostBarrierFn && post_barrier_fn) {
    uint64_t barrier_ns = 0;  // test-only (E3c)
    for (size_t i = 0; i < launch.n_steps; i++) {
        const spacemit_clock::time_point t0 = spacemit_stats_now(launch);
        if (!launch.failed.load(std::memory_order_acquire) && !spacemit_run_step(launch, i, tile)) {
            if (state.terminated) {
                break;
            }
            spacemit_publish_failure(launch, state.next_gen);
        }
        const spacemit_clock::time_point t1 = spacemit_stats_now(launch);
        const spacemit_barrier_result    br = spacemit_grid_barrier(state, wait_fn);
        if (launch.stats != nullptr) {
            barrier_ns += spacemit_stats_step(launch, i, tile.ith, t0, t1, spacemit_clock::now());
        }
        if (br != spacemit_barrier_result::ok) {
            break;
        }
        if (i + 1 < launch.n_steps) {
            post_barrier_fn(i);
        }
    }
    if (launch.stats != nullptr) {
        launch.stats->barrier_ns[tile.ith] += barrier_ns;
    }
}

#if defined(GGML_FLAGOS_SPACEMIT_SPERT)

struct spert_sync_ctx {
    spert::Context *      ctx             = nullptr;
    spacemit_tile_state * state           = nullptr;
    size_t                agreed_tcm_size = 0;
};

// Reacquire and validate the active worker's shared scratch buffer after any grid barrier (initial negotiation,
// intra-step sync, or non-final outer step barrier). Clears tile.tcm before validation; never alters tile.tcm_size
// on a single tile. A failed refresh after barrier g publishes failure for generation g+1 (state.next_gen) while
// leaving state.terminated false so this tile still completes the required g+1 arrival.
bool spert_refresh_tcm(spert::Context * ctx, spacemit_tile_state & state, spacemit_tile & tile, size_t agreed_tcm_size,
                       const char * where, int64_t step_idx) {
    tile.tcm = nullptr;
    if (agreed_tcm_size == 0) {
        return true;
    }
    const spert::SharedBufferView fresh = ctx->shared_buffer();
    if (fresh.data == nullptr || fresh.size < agreed_tcm_size) {
        spacemit_publish_failure(*state.launch, state.next_gen);
        if (!state.launch->tcm_error_logged.exchange(true, std::memory_order_relaxed)) {
            if (step_idx >= 0) {
                GGML_LOG_ERROR("FlagOS SpacemiT: tile %u: the shared buffer after step %lld holds %zu bytes, %zu "
                               "agreed at the launch's start\n",
                               tile.ith, (long long) step_idx, fresh.data != nullptr ? fresh.size : (size_t) 0,
                               agreed_tcm_size);
            } else {
                GGML_LOG_ERROR("FlagOS SpacemiT: tile %u: shared buffer after %s holds %zu bytes, %zu agreed at "
                               "launch start\n",
                               tile.ith, where, fresh.data != nullptr ? fresh.size : (size_t) 0, agreed_tcm_size);
            }
        }
        return false;
    }
    tile.tcm = fresh.data;
    return true;
}

bool spert_tile_sync(spacemit_tile * tile) {
    auto * const sc = static_cast<spert_sync_ctx *>(tile->sync_ctx);
    if (sc->state->terminated) {
        tile->tcm = nullptr;
        return false;
    }
    const auto                    wait_fn = [sc] { return sc->ctx->sync() == spert::Status::Ok; };
    const spacemit_barrier_result br      = spacemit_grid_barrier(*sc->state, wait_fn);
    if (br != spacemit_barrier_result::ok) {
        tile->tcm = nullptr;
        return false;
    }
    return spert_refresh_tcm(sc->ctx, *sc->state, *tile, sc->agreed_tcm_size, "intra-step sync", -1);
}

void spacemit_tile_main(spert::Context * ctx, spacemit_launch * launch) noexcept {
    const uint32_t ith = ctx->program_id(0);
    const uint32_t nth = ctx->grid_dim(0);

    // Use the initial view only to publish this worker's capacity; the view is valid only while the tile stays on
    // that worker (spert.hpp), so tile.tcm is reacquired after the negotiation barrier below before step 0.
    const spert::SharedBufferView init_tcm = ctx->shared_buffer();
    launch->tcm_sizes[ith]                 = init_tcm.data != nullptr ? init_tcm.size : 0;

    spacemit_tile_state state{ launch, 0, false };
    const auto          wait_fn = [ctx] { return ctx->sync() == spert::Status::Ok; };
    if (spacemit_grid_barrier(state, wait_fn) != spacemit_barrier_result::ok) {
        return;  // spine-runtime's barrier itself failed: nothing can keep the tiles together
    }
    size_t tcm_size = launch->tcm_sizes[0];
    for (uint32_t i = 1; i < nth; i++) {
        tcm_size = std::min(tcm_size, launch->tcm_sizes[i]);
    }
    if (launch->n_steps == 0) {
        return;
    }

    spert_sync_ctx sync_state = { ctx, &state, tcm_size };
    spacemit_tile  tile       = { ith,
                                  nth,
                                  nullptr,
                                  tcm_size,
                                  launch->workspace,
                                  launch->workspace_size,
                                  &launch->pairs,
                                  spert_tile_sync,
                                  &sync_state };
    spert_refresh_tcm(ctx, state, tile, tcm_size, "initial negotiation", -1);

    spacemit_run_tile_steps(*launch, state, tile, wait_fn, [&](size_t i) {
        spert_refresh_tcm(ctx, state, tile, tcm_size, "step", static_cast<int64_t>(i));
    });
}

class spert_executor final : public spacemit_executor {
  public:
    explicit spert_executor(uint32_t n_cores) : n_cores(n_cores) {}

    bool run(const spacemit_plugin_step * steps, size_t n_steps, void * workspace, size_t workspace_size,
             const spacemit_run_options & options) override {
        spert::Stream * stream = stream_for_run();
        if (stream == nullptr) {
            return false;
        }

        spacemit_launch launch;
        launch.steps          = steps;
        launch.n_steps        = n_steps;
        launch.workspace      = workspace;
        launch.workspace_size = workspace_size;
        launch.fail_step      = options.fail_step;
        g_steps_launched += n_steps;
        spacemit_stats_begin(launch, options.stats, static_cast<uint32_t>(stream->core_count()));
        const spacemit_clock::time_point t      = spacemit_stats_now(launch);
        const spert::Future              future = stream->launch(spert::Grid{ stream->core_count() }, spacemit_tile_main,
                                                                 &launch);
        const spert::Status              status = future.sync();
        spacemit_stats_end(launch, t);
        if (status != spert::Status::Ok) {
            GGML_LOG_ERROR("FlagOS SpacemiT: spine-runtime launch failed with status %d\n", spert::status_code(status));
            return false;
        }
        return !launch.failed.load();
    }

    const char * name() const override {
        return "spine-runtime";
    }

  private:
    // the device's one stream (core grant), created at the first run and kept until the executor is freed
    spert::Stream * stream_for_run() {
        if (persistent_stream == nullptr) {
            persistent_stream = make_stream();
        }
        spert::Stream * stream = persistent_stream.get();
        if (stream != nullptr && static_cast<uint32_t>(stream->core_count()) > SPACEMIT_MAX_TILES) {
            GGML_LOG_ERROR("FlagOS SpacemiT: %u AI cores, at most %u supported\n",
                           static_cast<uint32_t>(stream->core_count()), SPACEMIT_MAX_TILES);
            persistent_stream.reset();
            return nullptr;
        }
        return stream;
    }

    std::unique_ptr<spert::Stream> make_stream() const {
        auto stream = std::make_unique<spert::Stream>(n_cores);
        if (!stream->valid() || stream->core_count() == 0) {
            GGML_LOG_ERROR("FlagOS SpacemiT: could not get %u AI cores from spine-runtime\n", n_cores);
            return nullptr;
        }
        if (static_cast<uint32_t>(stream->core_count()) > SPACEMIT_MAX_TILES) {
            GGML_LOG_ERROR("FlagOS SpacemiT: %u AI cores, at most %u supported\n",
                           static_cast<uint32_t>(stream->core_count()), SPACEMIT_MAX_TILES);
            return nullptr;
        }
        return stream;
    }

    uint32_t                       n_cores;
    std::unique_ptr<spert::Stream> persistent_stream;
};

#else

// with its tiles one after another, the host executor can only count their pair waits. On the AI cores a pair whose
// tiles waited unequally often in a step would wait until the launch fails
bool spacemit_pairs_balanced(const spacemit_pairs & p, uint32_t n_tiles) {
    for (uint32_t t = 0; t + 1 < n_tiles; t += 2) {
        if (p.by_tile[t].calls != p.by_tile[t + 1].calls) {
            GGML_LOG_ERROR("FlagOS SpacemiT: tiles %u and %u made %u and %u pair waits\n", t, t + 1,
                           p.by_tile[t].calls, p.by_tile[t + 1].calls);
            return false;
        }
    }
    return true;
}

// the barrier after each step when the host executor runs its tiles on threads
class host_barrier {
  public:
    explicit host_barrier(uint32_t n) : n(n) {}

    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        const uint64_t               round = rounds;
        if (++arrived == n) {
            arrived = 0;
            rounds++;
            done.notify_all();
        } else {
            done.wait(lock, [&] { return rounds != round; });
        }
    }

  private:
    std::mutex              mutex;
    std::condition_variable done;
    const uint32_t          n;
    uint32_t                arrived = 0;
    uint64_t                rounds  = 0;
};

struct host_sync_ctx {
    host_barrier *        barrier = nullptr;
    spacemit_tile_state * state   = nullptr;
};

bool host_tile_sync(spacemit_tile * tile) {
    auto * const hc = static_cast<host_sync_ctx *>(tile->sync_ctx);
    if (hc->state->terminated) {
        return false;
    }
    const auto wait_fn = [hc] {
        hc->barrier->wait();
        return true;
    };
    return spacemit_grid_barrier(*hc->state, wait_fn) == spacemit_barrier_result::ok;
}

// Host executor for CI and non-K3 machines without spine-runtime.
// Defaults to a persistent worker pool of n_tiles concurrent threads (matching K3's concurrent SPMD model so
// spacemit_tile_sync() and spacemit_pair_wait() behave identically to spine-runtime without per-launch thread-spawn
// overhead). Setting FLAGOS_SPACEMIT_TEST_THREADS=0 explicitly selects legacy serial execution for barrier-free tests.
// FLAGOS_SPACEMIT_TEST_TCM=<bytes> gives each tile a heap stand-in for TCM.
class host_executor final : public spacemit_executor {
  public:
    explicit host_executor(uint32_t n_tiles) : n_tiles(n_tiles), barrier(n_tiles) {
        const char * threads_value = std::getenv("FLAGOS_SPACEMIT_TEST_THREADS");
        threaded                   = threads_value == nullptr || *threads_value == '\0' || std::strcmp(threads_value, "0") != 0;
        const char * value         = std::getenv("FLAGOS_SPACEMIT_TEST_TCM");
        const size_t size          = value != nullptr ? (size_t) std::max(0LL, std::atoll(value)) : 0;
        tcm_stride                 = GGML_PAD(size, 64);
        tcm_bytes                  = tcm_stride * (threaded ? n_tiles : 1);  // one stand-in per tile on threads
        tcm                        = size > 0 ? ggml_aligned_malloc(tcm_bytes) : nullptr;
        tcm_size                   = tcm != nullptr ? size : 0;
        if (threaded) {
            workers.reserve(n_tiles);
            for (uint32_t ith = 0; ith < n_tiles; ith++) {
                workers.emplace_back([this, ith] { worker_loop(ith); });
            }
        }
    }

    ~host_executor() override {
        if (threaded) {
            {
                std::lock_guard<std::mutex> lock(pool_mutex);
                stop = true;
            }
            work_cv.notify_all();
            for (std::thread & t : workers) {
                t.join();
            }
        }
        if (tcm != nullptr) {
            ggml_aligned_free(tcm, tcm_bytes);
        }
    }

    bool run(const spacemit_plugin_step * steps, size_t n_steps, void * workspace, size_t workspace_size,
             const spacemit_run_options & options) override {
        spacemit_launch launch;
        launch.steps          = steps;
        launch.n_steps        = n_steps;
        launch.workspace      = workspace;
        launch.workspace_size = workspace_size;
        launch.fail_step      = options.fail_step;
        g_steps_launched += n_steps;
        spacemit_stats_begin(launch, options.stats, n_tiles);
        const spacemit_clock::time_point start = spacemit_stats_now(launch);
        if (threaded) {
            {
                std::lock_guard<std::mutex> lock(pool_mutex);
                active_launch = &launch;
                workers_done  = 0;
                generation++;
            }
            work_cv.notify_all();
            {
                std::unique_lock<std::mutex> lock(pool_mutex);
                done_cv.wait(lock, [&] { return workers_done == n_tiles; });
                active_launch = nullptr;
            }
            spacemit_stats_end(launch, start);
            return !launch.failed.load();
        }

        launch.pairs.concurrent = false;
        for (size_t i = 0; i < n_steps && !launch.failed.load(); i++) {
            for (uint32_t ith = 0; ith < n_tiles; ith++) {
                const spacemit_clock::time_point t0   = spacemit_stats_now(launch);
                spacemit_tile                    tile = { ith,           n_tiles,        tcm_of(ith), tcm_size,
                                                          workspace,     workspace_size, &launch.pairs,
                                                          nullptr,       nullptr };
                if (!spacemit_run_step(launch, i, tile)) {
                    launch.failed.store(true);
                }
                if (launch.stats != nullptr) {
                    const spacemit_clock::time_point t1 = spacemit_clock::now();
                    spacemit_stats_step(launch, i, ith, t0, t1, t1);  // no barriers between tiles run in turn
                }
            }
            if (!spacemit_pairs_balanced(launch.pairs, n_tiles)) {
                launch.failed.store(true);
            }
        }
        spacemit_stats_end(launch, start);
        return !launch.failed.load();
    }

    const char * name() const override {
        return threaded ? "host threads (no spine-runtime)" : "serial (no spine-runtime)";
    }

  private:
    void worker_loop(uint32_t ith) {
        uint64_t seen = 0;
        for (;;) {
            spacemit_launch * launch = nullptr;
            {
                std::unique_lock<std::mutex> lock(pool_mutex);
                work_cv.wait(lock, [&] { return stop || generation != seen; });
                if (stop) {
                    return;
                }
                seen   = generation;
                launch = active_launch;
            }
            spacemit_tile_state state{ launch, 0, false };
            host_sync_ctx       sync_state = { &barrier, &state };
            spacemit_tile       tile       = { ith,
                                               n_tiles,
                                               tcm_of(ith),
                                               tcm_size,
                                               launch->workspace,
                                               launch->workspace_size,
                                               &launch->pairs,
                                               host_tile_sync,
                                               &sync_state };
            const auto          wait_fn    = [this] {
                barrier.wait();
                return true;
            };
            spacemit_run_tile_steps(*launch, state, tile, wait_fn, [](size_t) {});
            bool all_done = false;
            {
                std::lock_guard<std::mutex> lock(pool_mutex);
                all_done = (++workers_done == n_tiles);
            }
            if (all_done) {
                done_cv.notify_one();
            }
        }
    }

    void * tcm_of(uint32_t ith) const {
        return tcm == nullptr ? nullptr : static_cast<uint8_t *>(tcm) + (threaded ? ith * tcm_stride : 0);
    }

    uint32_t                 n_tiles;
    bool                     threaded   = true;
    void *                   tcm        = nullptr;
    size_t                   tcm_size   = 0;
    size_t                   tcm_stride = 0;
    size_t                   tcm_bytes  = 0;
    host_barrier             barrier;
    std::mutex               pool_mutex;
    std::condition_variable  work_cv;
    std::condition_variable  done_cv;
    std::vector<std::thread> workers;
    spacemit_launch *        active_launch = nullptr;
    uint64_t                 generation    = 0;
    uint32_t                 workers_done  = 0;
    bool                     stop          = false;
};

#endif

}  // namespace

uint64_t spacemit_steps_take() {
    return g_steps_launched.exchange(0);
}

uint64_t spacemit_executors_take() {
    return g_executors_created.exchange(0);
}

std::unique_ptr<spacemit_executor> spacemit_executor_create(uint32_t n_cores) {
    if (n_cores == 0 || n_cores > SPACEMIT_MAX_TILES) {
        GGML_LOG_ERROR("FlagOS SpacemiT: invalid tile count %u (supported: 1..%u)\n", n_cores, SPACEMIT_MAX_TILES);
        return nullptr;
    }
    g_executors_created++;
#if defined(GGML_FLAGOS_SPACEMIT_SPERT)
    return std::make_unique<spert_executor>(n_cores);
#else
    return std::make_unique<host_executor>(n_cores);
#endif
}
