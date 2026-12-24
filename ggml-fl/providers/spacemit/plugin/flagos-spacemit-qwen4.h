#pragma once

// ABI v4 PRIMARY_OP kernels for Qwen4-35B-A3B (LLM_ARCH_QWEN4EXP) and general fallback extensions on SpacemiT K3:
//   - repeat.f32_f16        (GGML_OP_REPEAT)
//   - abs.f32, sqrt.f32, sgn.f32 (GGML_OP_UNARY)
//   - conv_2d_dw.f32        (GGML_OP_CONV_2D_DW)
//   - dsv4_hc_pre.f32       (GGML_OP_DSV4_HC_PRE)
//   - dsv4_hc_post.f32      (GGML_OP_DSV4_HC_POST)
//   - lightning_indexer.f32 (GGML_OP_LIGHTNING_INDEXER)
//   - top_k.f32             (GGML_OP_TOP_K)
//   - top_k_mask.f16_f32    (GGML_OP_TOP_K_MASK)
//   - mul_mat.bf16          (GGML_OP_MUL_MAT, PRIORITY | USES_SYNC)
//   - get_rows.f16_bf16     (GGML_OP_GET_ROWS fallback)
//   - get_rows.iq4_nl       (GGML_OP_GET_ROWS fallback)
//   - cont.strided          (GGML_OP_CONT fallback)
//   - fill.f16              (GGML_OP_FILL fallback)

#include "flagos-spacemit-tile.h"

#include <cstddef>
#include <cstdint>

bool spacemit_repeat_supported(const ggml_tensor * op);
bool spacemit_kernel_repeat(spacemit_tile * tile, ggml_tensor * dst);

bool spacemit_abs_f32_supported(const ggml_tensor * op);
bool spacemit_kernel_abs_f32(spacemit_tile * tile, ggml_tensor * dst);

bool spacemit_sqrt_f32_supported(const ggml_tensor * op);
bool spacemit_kernel_sqrt_f32(spacemit_tile * tile, ggml_tensor * dst);

bool spacemit_sgn_f32_supported(const ggml_tensor * op);
bool spacemit_kernel_sgn_f32(spacemit_tile * tile, ggml_tensor * dst);

bool spacemit_conv_2d_dw_f32_supported(const ggml_tensor * op);
bool spacemit_kernel_conv_2d_dw_f32(spacemit_tile * tile, ggml_tensor * dst);

bool spacemit_dsv4_hc_pre_f32_supported(const ggml_tensor * op);
bool spacemit_kernel_dsv4_hc_pre_f32(spacemit_tile * tile, ggml_tensor * dst);

bool spacemit_dsv4_hc_post_f32_supported(const ggml_tensor * op);
bool spacemit_kernel_dsv4_hc_post_f32(spacemit_tile * tile, ggml_tensor * dst);

bool   spacemit_lightning_indexer_f32_supported(const ggml_tensor * op);
size_t spacemit_lightning_indexer_f32_workspace(const ggml_tensor * node, uint32_t n_tiles);
bool   spacemit_kernel_lightning_indexer_f32(spacemit_tile * tile, ggml_tensor * dst);
// test-only: lightning_indexer.f32 tile calls since the last take (IME2, RVV, scalar reference)
void   spacemit_indexer_paths_take(uint64_t * ime2, uint64_t * rvv, uint64_t * ref);

bool   spacemit_top_k_f32_supported(const ggml_tensor * op);
size_t spacemit_top_k_f32_workspace(const ggml_tensor * node, uint32_t n_tiles);
bool   spacemit_kernel_top_k_f32(spacemit_tile * tile, ggml_tensor * dst);

bool spacemit_top_k_mask_supported(const ggml_tensor * op);
bool spacemit_kernel_top_k_mask(spacemit_tile * tile, ggml_tensor * dst);

bool   spacemit_mul_mat_bf16_supported(const ggml_tensor * op);
size_t spacemit_mul_mat_bf16_workspace(const ggml_tensor * node, uint32_t n_tiles);
bool   spacemit_kernel_mul_mat_bf16(spacemit_tile * tile, ggml_tensor * dst);

bool spacemit_get_rows_f16_bf16_supported(const ggml_tensor * op);
bool spacemit_kernel_get_rows_f16_bf16(spacemit_tile * tile, ggml_tensor * dst);

bool spacemit_get_rows_iq4_nl_supported(const ggml_tensor * op);
bool spacemit_kernel_get_rows_iq4_nl(spacemit_tile * tile, ggml_tensor * dst);

bool spacemit_cont_strided_supported(const ggml_tensor * op);
bool spacemit_kernel_cont_strided(spacemit_tile * tile, ggml_tensor * dst);

bool spacemit_fill_f16_supported(const ggml_tensor * op);
bool spacemit_kernel_fill_f16(spacemit_tile * tile, ggml_tensor * dst);

bool spacemit_concat_f32_dim1_supported(const ggml_tensor * op);
bool spacemit_kernel_concat_f32_dim1(spacemit_tile * tile, ggml_tensor * dst);
