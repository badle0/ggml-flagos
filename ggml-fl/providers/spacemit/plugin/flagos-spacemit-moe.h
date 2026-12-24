#pragma once

#include "flagos-spacemit-tile.h"

// The kernels of the MoE router (Qwen3.6-35B-A3B, build_moe_ffn in src/llama-graph.cpp): SOFT_MAX without a mask,
// ARGSORT, SUM_ROWS, CLAMP and DIV, all on F32 (ARGSORT into I32). Each has a portable reference that follows
// ggml-cpu's own code with the rows split over the tiles; SOFT_MAX, ARGSORT (256-expert single-row DESC rank-sort),
// SUM_ROWS and DIV also have the RVV body of SpacemiT's ggml-spacemit, used on the K3 unless
// GGML_FLAGOS_KERNEL_VARIANTS=0.

bool spacemit_kernel_soft_max_f32(spacemit_tile * tile, ggml_tensor * dst);
bool spacemit_kernel_argsort_f32(spacemit_tile * tile, ggml_tensor * dst);
bool spacemit_kernel_sum_rows_f32(spacemit_tile * tile, ggml_tensor * dst);
bool spacemit_kernel_clamp_f32(spacemit_tile * tile, ggml_tensor * dst);
bool spacemit_kernel_div_f32(spacemit_tile * tile, ggml_tensor * dst);

// FLAGOS_SPACEMIT_ARGSORT_STATS=<path|stderr|1> (diagnostic/test, opt-in): disabled path still checks the cached
// switch on tile 0 and exchanges counters on stream teardown; enabled counters are shared across streams and flush on
// stream destroy (keep unset during throughput runs)
uint32_t spacemit_argsort_stats_on();
void     spacemit_argsort_stats_flush();
// test-only (spacemit_argsort_stats_take_fn): tile-0 counters since the last take or flush
void spacemit_argsort_stats_take(uint64_t * total, uint64_t * eligible, uint64_t * fast_completed,
                                 uint64_t * tie_nan_fallback, uint64_t * sync_ref_fallback, uint64_t * sync_error,
                                 uint64_t * non_eligible);
