#pragma once

#include "../core/flagos-spacemit-plugin.h"  // spacemit_tile

#include <cstdint>

// most tiles one launch can have (the K3 has 8 AI cores); per-tile workspace slices are sized for this many
constexpr uint32_t SPACEMIT_MAX_TILES = 64;

// for the 1-row matmuls (flagos-spacemit-ime.cpp; plan.md, "1-row matmul bandwidth") and the FP16 path's pairs route
// (flagos-spacemit-f16.cpp): tile ith waits until its partner, tile ith ^ 1 (on the other core of its pair), has called
// this as often as it has in this launch. Both tiles of a pair must call it equally often in every step. A wait gives
// up, returning false, once the launch has failed (so a partner that skipped the step cannot hang it) or after 10 s;
// the kernel should then return false. The host executor, by default running the tiles one after another, only counts
// the calls there, and fails the launch when a pair's counts differ after a step.
bool spacemit_pair_wait(const spacemit_tile & tile);

// true when tile ith has a partner ((ith ^ 1) < nth) and the launch's tiles run at the same time, so that the two may
// read each other's memory between two pair waits; false on the host's serial executor, where a tile must not read
// what its partner will only write after it ran
bool spacemit_pair_shared(const spacemit_tile & tile);

// Host-executor stand-in for spert::Context* when running mock AOT kernels in non-riscv64 tests.
struct spacemit_host_tile_ctx {
    uint32_t ith;
    uint32_t nth;
};

// Returns the live spert::Context* (or spacemit_host_tile_ctx* on host tests) for the currently executing tile step,
// set for the duration of one step inside spacemit_tile_main / host_executor::run and cleared before every barrier.
void * spacemit_current_spert_ctx();

class spacemit_spert_ctx_scope {
  public:
    explicit spacemit_spert_ctx_scope(void * ctx);
    ~spacemit_spert_ctx_scope();

    spacemit_spert_ctx_scope(const spacemit_spert_ctx_scope &)             = delete;
    spacemit_spert_ctx_scope & operator=(const spacemit_spert_ctx_scope &) = delete;

  private:
    void * prev_;
};
