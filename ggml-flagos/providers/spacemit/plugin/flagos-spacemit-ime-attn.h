#pragma once

// IME2 tiled flash attention (FLASH_ATTN_EXT) for VLEN 1024 A100 cores, using vfwmadot (16x32x8, F16xF16->F32) for
// both QK and PV, with optional shared KV prepacking across tiles (for D = 256 GQA). Portable scalar references run on
// hosts without GGML_FLAGOS_SPACEMIT_IME2 and under GGML_FLAGOS_KERNEL_VARIANTS=0. flagos-spacemit-attn.cpp decides
// when these apply.

#include "ggml.h"

#include <cstddef>
#include <cstdint>

namespace spacemit_ime_attn {

constexpr int64_t q_tile_sz  = 64;
constexpr int64_t kv_tile_sz = 64;

// head dimensions the IME2 tiled kernels handle: DK a multiple of 8, DV a multiple of 32, both in 1..256
bool supported_shape(int64_t dk, int64_t dv);

// per-tile TCM scratch bytes required by the IME2 tiled kernel (112 KiB at D=128, 192 KiB at D=256)
size_t scratch_bytes(int64_t dk, int64_t dv);

// shared workspace bytes for prepacked K and V tiles across all KV heads
size_t prepack_workspace_bytes(const ggml_tensor * node);

// step 1 of the 2-step prepack contract: each tile packs its share of (kv_head x kv_tile) K and V tiles into
// workspace (must be at least prepack_workspace_bytes(dst) bytes)
void prepack_kv(const ggml_tensor * dst, int64_t ith, int64_t nth, void * workspace, size_t workspace_size,
                bool use_reference);

// tiled IME2 attention over rows [ir0, ir1) of dst. When packed_kv is non-null, K and V tiles are read from the
// prepacked workspace produced by prepack_kv; otherwise each tile packs K and V on the fly into its scratch.
// On K3 with VLEN 1024 and sufficient TCM scratch (and !use_reference), runs the IME2 vfwmadot kernels; otherwise
// runs the portable scalar reference matching the same packed layouts and F16 probability rounding.
void forward_tiled(const ggml_tensor * dst, int64_t ir0, int64_t ir1, void * tcm, size_t tcm_size,
                   const void * packed_kv, size_t packed_kv_size, bool use_reference);

// Per-tile TCM scratch bytes for kv_rows GQA-fused tiled IME2 attention (112 KiB at D=128, 192 KiB at D=256,
// 160 KiB at DK=256/DV=128). Sizes both K and V ping-pong scratch slots to 64 * max(dk, dv) * sizeof(uint16_t).
size_t kv_rows_scratch_bytes(int64_t dk, int64_t dv);

// GQA-fused IME2 tiled attention for FLASH_ATTN_EXT with src[5] (kv_rows != nullptr).
// Work units are (slice iq3, kv_head kvh, q_tile qt) over M = nq * rk2 query rows ordered (iq1, h_local).
// Uses portable scalar reference when use_reference is true, on non-IME2 hosts, or when tcm is null/too small.
void forward_tiled_kv_rows(const ggml_tensor * dst, int64_t ith, int64_t nth, void * tcm, size_t tcm_size,
                           bool use_reference);

#if defined(GGML_FLAGOS_SPACEMIT_IME2)
// Direct FP16 x FP16 -> FP32 16x32x8 vfwmadot GEMM kernel (reused by small-K dense FP16 matmul split-N/MN paths).
void gemm_f16f16f32_m16(size_t gemm_k, const uint16_t * b_f16_k8, const uint16_t * a_f16_k8, float * c_ptr,
                        size_t count_m, size_t count_n, size_t ldc, bool accumulate);
// Direct accumulating 16x32x8 vfwmadot GEMM kernel (unconditionally adds into c_ptr, clipping count_m and count_n,
// bypassing via_tile scalar staging).
void gemm_f16f16f32_m16_accumulate(size_t gemm_k, const uint16_t * b_f16_k8, const uint16_t * a_f16_k8, float * c_ptr,
                                   size_t count_m, size_t count_n, size_t ldc);
// Decode QK: A is [depth/8][8][8], B is [depth/8][32][8], out is [8][ldc] F32 (ported from mtmd-backend).
void fa_qk_f16f16f32_m8n32(size_t depth, const uint16_t * b, const uint16_t * a, float * out, size_t ldc);
// Pack row-major F16 rows into IME2 [depth/8][panel_rows][8] panels.
void pack_f16_k8(uint16_t * dst, const char * src, size_t row_bytes, int rows, int depth, int panel_rows);
#endif

}  // namespace spacemit_ime_attn
