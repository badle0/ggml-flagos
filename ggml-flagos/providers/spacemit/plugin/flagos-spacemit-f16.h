#pragma once

#include "flagos-spacemit-tile.h"

#include <cstdint>

// MUL_MAT on 2-D Q4_0 weights (q4_0 32x256) in FP16 arithmetic (plan.md "The dense Q4_0 matmuls in FP16: the port"),
// behind FLAGOS_SPACEMIT_DENSE_Q4_0 (on by default). K is cut in 4 slices (the pairs route, the default with 8 tiles)
// or 8 (the plain route, else or under FLAGOS_SPACEMIT_F16_ROUTE=plain); the products step writes each slice's fp16
// partial sums of a 16 x 32 output tile to the workspace, the sum step adds the slices into the f32 output. On the K3
// the IME2 kernels (flagos-spacemit-f16-kernels.h), elsewhere the scalar references. The routes, the arithmetic, the
// passes and the workspace layout are in the .cpp.

// the claim of both steps: the switch on, a 2-D weight in q4_0_32x256 (FLAGOS_SPACEMIT_DENSE_Q4_0) or
// q4_1_min_32x256 (FLAGOS_SPACEMIT_DENSE_Q4_1), K % 256 == 0 and K <= 32768, M at or above the threshold,
// GGML_PAD(M, 16) * GGML_PAD(N, 32) <= 2^24. Otherwise the int8 contract takes the node
bool   spacemit_mul_mat_f16_supported(const ggml_tensor * op);
size_t spacemit_mul_mat_f16_workspace(const ggml_tensor * node, uint32_t n_tiles);
bool   spacemit_mul_mat_f16_products(spacemit_tile * tile, ggml_tensor * node);
bool   spacemit_mul_mat_f16_sum(spacemit_tile * tile, ggml_tensor * node);

// 1-step direct-FP32 FP16 matmul route for small K (K < 2048 under default auto route, or FLAGOS_SPACEMIT_F16_ROUTE=direct):
// splits N (M <= 256) or M/N (M > 256) across tiles and accumulates directly in FP32 via vfwmadot (zero partials buffer,
// zero sum step, zero barriers). Registered via ABI v4 PRIMARY_OP | PRIORITY.
bool   spacemit_mul_mat_f16_direct_supported(const ggml_tensor * op);
size_t spacemit_mul_mat_f16_direct_workspace(const ggml_tensor * node, uint32_t n_tiles);
bool   spacemit_mul_mat_f16_direct(spacemit_tile * tile, ggml_tensor * node);

// FLAGOS_SPACEMIT_DENSE_Q4_0 as parsed: 0 off (int8), else the row threshold (unset, empty, f16 or a bad value: 16,
// the default; f16:<rows>: 1 to 4096). Test-only: FLAGOS_SPACEMIT_F16_STATS (1 when set). Both read at registration
// too, so a bad value's warning shows
uint32_t spacemit_dense_q4_0_threshold();
uint32_t spacemit_f16_stats_on();

// FLAGOS_SPACEMIT_F16_ROUTE as parsed: 2 auto (default: direct split-N/MN for K < 2048, pairs/plain split-K for K >= 2048),
// 1 pairs (split-K pairs/plain), 0 plain (split-K plain), 3 direct (force direct split-N/MN). Read at registration too.
uint32_t spacemit_f16_route_pairs();

// test-only (FLAGOS_SPACEMIT_F16_STATS=<path>): appends what the products steps recorded since the last flush to the
// file and clears it; nothing when no matmul was taken. Called when a stream is destroyed. The first line:
// "mul_mat.f16: matmuls <n> (pairs <n>), overflows <n>, threshold <rows>, pair waits <n>", the last tile 0's on the
// pairs route
void spacemit_mul_mat_f16_stats_flush();

// test-only: the fp16 bits of weight w's slice `slice` and 32-column tile `col_tile` as the reference dequantization
// stages them, [32 rows][K / 8] into out
void spacemit_mul_mat_f16_stage_weights(const ggml_tensor * w, int64_t slice, int64_t col_tile, uint16_t * out);

// test-only: the route both steps take for node on nth tiles with TCM of tcm_size bytes (0: none), under the switch
// as parsed now: out[0] the slices (8 or 4), out[1] the weight slots, out[2] the row passes, out[3] 1 when the stage
// is the TCM (out[1] to out[3] 0 on the plain route)
void spacemit_mul_mat_f16_route(const ggml_tensor * node, uint32_t nth, size_t tcm_size, int64_t * out);

// test-only: the two steps with the scalar references whatever the build, so safe on any thread (the kernels' IME code
// runs only on the AI cores)
bool spacemit_mul_mat_f16_products_reference(spacemit_tile * tile, ggml_tensor * node);
bool spacemit_mul_mat_f16_sum_reference(spacemit_tile * tile, ggml_tensor * node);
