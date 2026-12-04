#pragma once

// The core's per-step clock reads: the struct the diagnostics fill and the plugin's tiles write into, so that the
// core's diagnostics need no plugin header. The executor includes this file.
// Plain C; the core owns the storage (spacemit_run_stats_store, flagos-spacemit-diagnostics.h).

#include <stddef.h>
#include <stdint.h>

// Per-graph step and tile timing counters (test/diagnostics). The executor fills it during run() when attached;
// multiple runs of a graph append their steps one after another.
struct spacemit_run_stats {
    size_t     stride;     // steps one tile's row of kernel_ns holds (the graph's steps)
    size_t     n_steps;    // steps recorded so far
    uint32_t   n_tiles;    // tiles of the runs
    uint32_t   max_tiles;  // tile rows allocated
    uint64_t   launches;
    double     launch_us;  // host: from each launch to the end of the wait for it, summed
    uint32_t * kernel_ns;        // [tile * stride + step]: the tile's time in the step's kernel
    uint32_t * step_barrier_ns;  // [tile * stride + step]: the tile's time at the barrier after the step
    uint64_t * barrier_ns;       // [tile]: at the barriers after its steps, summed
};
