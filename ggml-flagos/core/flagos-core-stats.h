#pragma once

#include <stddef.h>
#include <stdint.h>

// Per-graph run statistics recorded by the shared diagnostics layer.
// When a provider does not expose per-tile step clocks, n_tiles is 0 and
// kernel_ns / step_barrier_ns / barrier_ns are NULL while host-level graph,
// step, launch, and plan-cache counters are still recorded.
struct flagos_core_run_stats {
    size_t     stride;
    size_t     n_steps;
    uint32_t   n_tiles;
    uint32_t   max_tiles;
    uint64_t   launches;
    uint64_t   graph_captures;
    uint64_t   graph_replays;
    double     launch_us;
    uint32_t * kernel_ns;
    uint32_t * step_barrier_ns;
    uint64_t * barrier_ns;
};
