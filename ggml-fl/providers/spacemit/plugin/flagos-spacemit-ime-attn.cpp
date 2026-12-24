// IME2 tiled flash attention (FLASH_ATTN_EXT) for K3 A100 cores (VLEN 1024).
//
// Copied from SpacemiT's fork (spacemit-com/llama.cpp mtmd-backend @ 7110fc0fc281ef8465b4550477f57232521f20b6,
// ggml/src/ggml-spacemit, MIT license):
//   ime2_kernels.cpp  gemm_kernel_f16f16f32_m16_vfwmadot_impl (4896-5354), fa_pack_f16_k8 (5358-5391),
//                     fa_pack_v_f16 (5393-5432), forward_flash_attn_ext_f16_prepack (5461-5484),
//                     forward_flash_attn_ext_f16_tiled_ime2 (5486-5755)
//   rvv_kernels.h     detail::fa_tiled_thread_bytes, rvv_fill_f16, rvv_tanh_approx_f32m2,
//                     rvv_softcap_tanh_inplace_f32, rvv_zero_f32, rvv_scale_f32, rvv_add_inplace_f32,
//                     rvv_max_f32, rvv_pack_f32_as_scaled_f16, rvv_pack_scaled_f16_as_f32,
//                     rvv_pack_scaled_f32_as_f32, fa_update_softmax, fa_store_tile (67-358)
//
// Changes, marked "flagos":
// - no ggml::spacemit::context or ctx.sync() inside the kernel: shared KV prepacking is a separate first step
//   (prepack_kv) followed by the executor's step barrier, and forward_tiled runs in the tile's TCM (scratch_bytes);
// - head dimensions capped at 256 (matching flagos-spacemit-attn.cpp);
// - vfwmadot asm wrappers kept out-of-line (noinline) so the compiler resets vl/vtype across the call boundary;
// - mask scan keeps our vectorized last-column fast path (rvv_last_column_visible) to skip per-row scans on
//   unmasked past KV tiles;
// - skips V copy and PV when every row in a KV tile is fully masked after softmax;
// - portable scalar references (prepack_ref, forward_tiled_ref) match the exact packed K/V layouts and F16
//   probability rounding for host testing and GGML_FLAGOS_KERNEL_VARIANTS=0.

#include "flagos-spacemit-ime-attn.h"

#include "flagos-spacemit-ime-kernels.h"

#include "ggml-impl.h"

#if defined(GGML_FLAGOS_SPACEMIT_IME2)
#    include "flagos-spacemit-rvv-math.h"
#    include <riscv_vector.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace spacemit_ime_attn {

namespace {

constexpr int64_t k_max_head_size = 256;
constexpr int     k_q_tile        = static_cast<int>(q_tile_sz);
constexpr int     k_kv_tile       = static_cast<int>(kv_tile_sz);

static_assert(k_q_tile == 64 && k_kv_tile == 64, "IME2 Q staging and K8 tiles require Q=KV=64");

constexpr size_t align_up(size_t value, size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

// Packed K layout for one 64-row KV tile: [KV/32][DK/8][32][8] in fp16.
inline size_t packed_k_index(int r, int d, int64_t dk) {
    return static_cast<size_t>((r / 32) * 32 * dk + (d / 8) * 32 * 8 + (r % 32) * 8 + (d % 8));
}

// Packed V layout for one 64-row KV tile: [DV/32][KV/8][32][8] in fp16 (transposed for PV).
inline size_t packed_v_index(int tk, int d) {
    return static_cast<size_t>((d / 32) * 32 * k_kv_tile + (tk / 8) * 32 * 8 + (d % 32) * 8 + (tk % 8));
}

// Portable scalar prepack matching fa_pack_f16_k8 and fa_pack_v_f16 layouts exactly.
void prepack_ref(const ggml_tensor * dst, int64_t ith, int64_t nth, void * workspace, size_t workspace_size) {
    GGML_ASSERT(workspace != nullptr && workspace_size >= prepack_workspace_bytes(dst));
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const int64_t       dk    = k->ne[0];
    const int64_t       dv    = v->ne[0];
    const int64_t       n_kv  = k->ne[1];
    const int64_t       n_kvh = k->ne[2];
    const int64_t       tiles = (n_kv + k_kv_tile - 1) / k_kv_tile;
    const int64_t       tasks = tiles * n_kvh;

    ggml_fp16_t * packed_k = static_cast<ggml_fp16_t *>(workspace);
    ggml_fp16_t * packed_v = packed_k + static_cast<size_t>(tasks) * k_kv_tile * static_cast<size_t>(dk);

    const ggml_fp16_t zero16 = GGML_FP32_TO_FP16(0.0f);
    for (int64_t task = ith; task < tasks; task += nth) {
        const int64_t h    = task / tiles;
        const int64_t row0 = (task % tiles) * k_kv_tile;
        const int     rows = static_cast<int>(std::min<int64_t>(k_kv_tile, n_kv - row0));

        ggml_fp16_t * pk = packed_k + static_cast<size_t>(task) * k_kv_tile * static_cast<size_t>(dk);
        ggml_fp16_t * pv = packed_v + static_cast<size_t>(task) * k_kv_tile * static_cast<size_t>(dv);
        if (rows < k_kv_tile) {
            std::fill_n(pk, static_cast<size_t>(k_kv_tile) * static_cast<size_t>(dk), zero16);
            std::fill_n(pv, static_cast<size_t>(k_kv_tile) * static_cast<size_t>(dv), zero16);
        }
        for (int r = 0; r < rows; ++r) {
            const ggml_fp16_t * ks = reinterpret_cast<const ggml_fp16_t *>(
                static_cast<const char *>(k->data) + h * k->nb[2] + (row0 + r) * k->nb[1]);
            for (int d = 0; d < dk; ++d) {
                pk[packed_k_index(r, d, dk)] = ks[d];
            }
            const ggml_fp16_t * vs = reinterpret_cast<const ggml_fp16_t *>(
                static_cast<const char *>(v->data) + h * v->nb[2] + (row0 + r) * v->nb[1]);
            for (int d = 0; d < dv; ++d) {
                pv[packed_v_index(r, d)] = vs[d];
            }
        }
    }
}

// Portable scalar reference matching IME2 tiled attention: Q scaled to F16, KQ in F32, online softmax in F32,
// probabilities P rounded to F16 before F32 PV accumulation, optional prepacked K/V workspace.
void forward_tiled_ref(const ggml_tensor * dst, int64_t ir0, int64_t ir1, const void * packed_kv,
                       size_t packed_kv_size) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    const int64_t dk   = k->ne[0];
    const int64_t dv   = v->ne[0];
    const int64_t n_kv = k->ne[1];
    const int64_t neq1 = q->ne[1];
    const int64_t neq2 = q->ne[2];
    const int64_t ne1  = dst->ne[1];
    const int64_t ne2  = dst->ne[2];

    const int64_t rk2 = neq2 / k->ne[2];
    const int64_t rk3 = q->ne[3] / k->ne[3];
    const int64_t rv2 = neq2 / v->ne[2];
    const int64_t rv3 = q->ne[3] / v->ne[3];

    float       scale         = ggml_get_op_params_f32(dst, 0);
    const float max_bias      = ggml_get_op_params_f32(dst, 1);
    const float logit_softcap = ggml_get_op_params_f32(dst, 2);
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const uint32_t n_head_log2 = 1u << static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(neq2))));
    const float    m0          = std::pow(2.0f, -max_bias / static_cast<float>(n_head_log2));
    const float    m1          = std::pow(2.0f, -(max_bias / 2.0f) / static_cast<float>(n_head_log2));

    const bool          use_packed = packed_kv != nullptr;
    const int64_t       kv_tiles   = (n_kv + k_kv_tile - 1) / k_kv_tile;
    const ggml_fp16_t * packed_k   = nullptr;
    const ggml_fp16_t * packed_v   = nullptr;
    if (use_packed) {
        GGML_ASSERT(packed_kv_size >= prepack_workspace_bytes(dst));
        packed_k = static_cast<const ggml_fp16_t *>(packed_kv);
        packed_v = packed_k + static_cast<size_t>(kv_tiles * k->ne[2]) * k_kv_tile * static_cast<size_t>(dk);
    }

    std::vector<float> q16(static_cast<size_t>(k_q_tile * dk));
    std::vector<float> vkq(static_cast<size_t>(k_q_tile * dv));
    float              kq[k_q_tile * k_kv_tile];
    float              mask32[k_q_tile * k_kv_tile];
    float              M[k_q_tile];
    float              S[k_q_tile];

    int64_t ir = ir0;
    while (ir < ir1) {
        const int64_t iq3       = ir / (neq2 * neq1);
        const int64_t iq2       = (ir - iq3 * neq2 * neq1) / neq1;
        const int64_t iq1       = ir - iq3 * neq2 * neq1 - iq2 * neq1;
        const int     tile_rows = static_cast<int>(std::min<int64_t>(k_q_tile, std::min(ir1 - ir, neq1 - iq1)));

        const uint32_t h     = static_cast<uint32_t>(iq2);
        const float    slope = (max_bias > 0.0f)
                                   ? (h < n_head_log2 ? std::pow(m0, static_cast<float>(h + 1))
                                                      : std::pow(m1, static_cast<float>(2 * (h - n_head_log2) + 1)))
                                   : 1.0f;

        for (int tq = 0; tq < tile_rows; ++tq) {
            M[tq] = -INFINITY;
            S[tq] = 0.0f;
            const float * pq = reinterpret_cast<const float *>(
                static_cast<const char *>(q->data) + (iq1 + tq) * q->nb[1] + iq2 * q->nb[2] + iq3 * q->nb[3]);
            for (int64_t d = 0; d < dk; ++d) {
                q16[static_cast<size_t>(tq * dk + d)] = GGML_FP16_TO_FP32(GGML_FP32_TO_FP16(pq[d] * scale));
            }
        }
        std::fill_n(vkq.data(), static_cast<size_t>(tile_rows * dv), 0.0f);

        const int64_t ik2 = iq2 / rk2;
        const int64_t ik3 = iq3 / rk3;
        const int64_t iv2 = iq2 / rv2;
        const int64_t iv3 = iq3 / rv3;

        for (int64_t ic = 0; ic < n_kv; ic += k_kv_tile) {
            const int kv_tile = static_cast<int>(std::min<int64_t>(k_kv_tile, n_kv - ic));
            int       active_kv[k_q_tile];
            int       max_active_kv = kv_tile;

            if (mask != nullptr) {
                max_active_kv = 0;
                for (int tq = 0; tq < tile_rows; ++tq) {
                    const ggml_fp16_t * mp = reinterpret_cast<const ggml_fp16_t *>(
                        static_cast<const char *>(mask->data) + (iq1 + tq) * mask->nb[1] +
                        (iq2 % mask->ne[2]) * mask->nb[2] + (iq3 % mask->ne[3]) * mask->nb[3]);
                    int last_vis = 0;
                    for (int tk = 0; tk < kv_tile; ++tk) {
                        const float mv              = slope * GGML_FP16_TO_FP32(mp[ic + tk]);
                        mask32[tq * k_kv_tile + tk] = mv;
                        if (mv != -INFINITY) {
                            last_vis = tk + 1;
                        }
                    }
                    active_kv[tq] = last_vis;
                    max_active_kv = std::max(max_active_kv, last_vis);
                }
                if (max_active_kv == 0) {
                    continue;
                }
            } else {
                std::fill_n(active_kv, tile_rows, kv_tile);
            }

            const ggml_fp16_t * pk_tile =
                use_packed ? packed_k + static_cast<size_t>(ik2 * kv_tiles + ic / k_kv_tile) * k_kv_tile *
                                            static_cast<size_t>(dk)
                           : nullptr;
            const ggml_fp16_t * pv_tile =
                use_packed ? packed_v + static_cast<size_t>(iv2 * kv_tiles + ic / k_kv_tile) * k_kv_tile *
                                            static_cast<size_t>(dv)
                           : nullptr;

            // QK in F32 (from F16 Q and F16 K)
            for (int tq = 0; tq < tile_rows; ++tq) {
                const float * q_row = q16.data() + static_cast<size_t>(tq * dk);
                for (int tk = 0; tk < max_active_kv; ++tk) {
                    float sum = 0.0f;
                    if (use_packed) {
                        for (int d = 0; d < dk; ++d) {
                            sum += q_row[d] * GGML_FP16_TO_FP32(pk_tile[packed_k_index(tk, d, dk)]);
                        }
                    } else {
                        const ggml_fp16_t * kr = reinterpret_cast<const ggml_fp16_t *>(
                            static_cast<const char *>(k->data) + (ic + tk) * k->nb[1] + ik2 * k->nb[2] +
                            ik3 * k->nb[3]);
                        for (int64_t d = 0; d < dk; ++d) {
                            sum += q_row[d] * GGML_FP16_TO_FP32(kr[d]);
                        }
                    }
                    kq[tq * k_kv_tile + tk] = sum;
                }
            }

            // Online softmax in F32; probabilities P rounded to F16 for PV
            bool skip[k_q_tile] = {};
            bool any_active     = false;
            for (int tq = 0; tq < tile_rows; ++tq) {
                const int row_active = active_kv[tq];
                if (row_active == 0) {
                    skip[tq] = true;
                    continue;
                }
                float * kq_row   = kq + tq * k_kv_tile;
                float   tile_max = -INFINITY;
                for (int tk = 0; tk < row_active; ++tk) {
                    float s = kq_row[tk];
                    if (logit_softcap != 0.0f) {
                        s = logit_softcap * std::tanh(s);
                    }
                    if (mask != nullptr) {
                        s += mask32[tq * k_kv_tile + tk];
                    }
                    kq_row[tk] = s;
                    tile_max   = std::max(tile_max, s);
                }
                if (tile_max == -INFINITY) {
                    skip[tq] = true;
                    continue;
                }
                any_active       = true;
                const float Mold = M[tq];
                const float Mnew = std::max(Mold, tile_max);
                if (Mnew > Mold) {
                    const float ms = std::exp(Mold - Mnew);
                    float *     o  = vkq.data() + static_cast<size_t>(tq * dv);
                    for (int64_t d = 0; d < dv; ++d) {
                        o[d] *= ms;
                    }
                    S[tq] *= ms;
                }
                M[tq] = Mnew;
                float row_sum = 0.0f;
                for (int tk = 0; tk < row_active; ++tk) {
                    const float p = std::exp(kq_row[tk] - Mnew);
                    kq_row[tk]    = GGML_FP16_TO_FP32(GGML_FP32_TO_FP16(p));
                    row_sum += p;
                }
                S[tq] += row_sum;
            }

            if (!any_active) {
                continue;
            }

            // PV accumulation in F32 (from F16 P and F16 V)
            for (int tq = 0; tq < tile_rows; ++tq) {
                if (skip[tq]) {
                    continue;
                }
                const float * p_row      = kq + tq * k_kv_tile;
                float *       o_row      = vkq.data() + static_cast<size_t>(tq * dv);
                const int     row_active = active_kv[tq];
                for (int tk = 0; tk < row_active; ++tk) {
                    const float p = p_row[tk];
                    if (use_packed) {
                        for (int d = 0; d < dv; ++d) {
                            o_row[d] += p * GGML_FP16_TO_FP32(pv_tile[packed_v_index(tk, d)]);
                        }
                    } else {
                        const ggml_fp16_t * vr = reinterpret_cast<const ggml_fp16_t *>(
                            static_cast<const char *>(v->data) + (ic + tk) * v->nb[1] + iv2 * v->nb[2] +
                            iv3 * v->nb[3]);
                        for (int64_t d = 0; d < dv; ++d) {
                            o_row[d] += p * GGML_FP16_TO_FP32(vr[d]);
                        }
                    }
                }
            }
        }

        // Sinks and final scaling
        for (int tq = 0; tq < tile_rows; ++tq) {
            float * o_row = vkq.data() + static_cast<size_t>(tq * dv);
            if (sinks != nullptr) {
                const float s  = static_cast<const float *>(sinks->data)[h];
                float       ms = 1.0f;
                float       vs = 1.0f;
                if (s > M[tq]) {
                    ms = std::exp(M[tq] - s);
                    for (int64_t d = 0; d < dv; ++d) {
                        o_row[d] *= ms;
                    }
                } else {
                    vs = std::exp(s - M[tq]);
                }
                S[tq] = S[tq] * ms + vs;
            }
            const float s_inv = S[tq] == 0.0f ? 0.0f : 1.0f / S[tq];
            float *     out   = reinterpret_cast<float *>(
                static_cast<char *>(dst->data) + (iq3 * ne2 * ne1 + iq2 + (iq1 + tq) * ne1) * dst->nb[1]);
            for (int64_t d = 0; d < dv; ++d) {
                out[d] = o_row[d] * s_inv;
            }
        }

        ir += tile_rows;
    }
}

inline int64_t find_active_kv_rows_scalar(const int32_t * rows, int64_t n_rows, int64_t n_cells) {
    if (n_rows <= 0 || n_cells <= 0) {
        return 0;
    }
    for (int64_t i = n_rows - 1; i >= 0; --i) {
        const int64_t r = rows[i];
        if (r >= 0 && r < n_cells) {
            return i + 1;
        }
    }
    return 0;
}

inline float alibi_slope(int64_t iq2, float max_bias, uint32_t n_head_log2, float m0, float m1) {
    if (max_bias <= 0.0f) {
        return 1.0f;
    }
    const uint32_t h = static_cast<uint32_t>(iq2);
    return h < n_head_log2 ? std::pow(m0, static_cast<float>(h + 1))
                           : std::pow(m1, static_cast<float>(2 * (h - n_head_log2) + 1));
}

// Portable scalar reference for GQA-fused kv_rows tiled attention matching forward_tiled_kv_rows_ime2:
// exact same (iq3, kvh, qt) work units, active_n trimming, invalid-row masking, F16 Q/P rounding,
// per-row ALiBi/softcap/sinks, and output layout.
void forward_tiled_kv_rows_ref(const ggml_tensor * dst, int64_t ith, int64_t nth) {
    const ggml_tensor * q       = dst->src[0];
    const ggml_tensor * k       = dst->src[1];
    const ggml_tensor * v       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];

    GGML_ASSERT(kv_rows != nullptr);
    GGML_ASSERT(k->ne[2] == v->ne[2] && k->ne[3] == 1 && v->ne[3] == 1);

    const int64_t dk       = k->ne[0];
    const int64_t dv       = v->ne[0];
    const int64_t n_cells  = k->ne[1];
    const int64_t n_kvh    = k->ne[2];
    const int64_t n_rows   = kv_rows->ne[0];
    const int64_t neq1     = q->ne[1];
    const int64_t neq2     = q->ne[2];
    const int64_t n_slices = q->ne[3];
    const int64_t ne1      = dst->ne[1];
    const int64_t ne2      = dst->ne[2];

    const int64_t rk2      = neq2 / n_kvh;
    const int64_t M_rows   = neq1 * rk2;
    const int64_t n_qtiles = (M_rows + k_q_tile - 1) / k_q_tile;
    const int64_t n_units  = n_slices * n_kvh * n_qtiles;

    float       scale         = ggml_get_op_params_f32(dst, 0);
    const float max_bias      = ggml_get_op_params_f32(dst, 1);
    const float logit_softcap = ggml_get_op_params_f32(dst, 2);
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const uint32_t n_head_log2 = 1u << static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(neq2))));
    const float    m0          = std::pow(2.0f, -max_bias / static_cast<float>(n_head_log2));
    const float    m1          = std::pow(2.0f, -(max_bias / 2.0f) / static_cast<float>(n_head_log2));

    std::vector<float> q16(static_cast<size_t>(k_q_tile * dk));
    std::vector<float> vkq(static_cast<size_t>(k_q_tile * dv));
    float              kq[k_q_tile * k_kv_tile];
    float              mask32[k_q_tile * k_kv_tile];
    float              M[k_q_tile];
    float              S[k_q_tile];
    float              row_slopes[k_q_tile];

    for (int64_t u = ith; u < n_units; u += nth) {
        const int64_t iq3       = u / (n_kvh * n_qtiles);
        const int64_t kvh       = (u / n_qtiles) % n_kvh;
        const int64_t qt        = u % n_qtiles;
        const int64_t g0        = qt * k_q_tile;
        const int     tile_rows = static_cast<int>(std::min<int64_t>(k_q_tile, M_rows - g0));

        const int32_t * rows = reinterpret_cast<const int32_t *>(
            static_cast<const char *>(kv_rows->data) + iq3 * kv_rows->nb[1]);
        const int64_t active_n = find_active_kv_rows_scalar(rows, n_rows, n_cells);

        if (active_n == 0) {
            for (int tq = 0; tq < tile_rows; ++tq) {
                const int64_t g   = g0 + tq;
                const int64_t iq1 = g / rk2;
                const int64_t iq2 = kvh * rk2 + (g % rk2);
                float *       out = reinterpret_cast<float *>(
                    static_cast<char *>(dst->data) + ((iq3 * ne2 + iq1) * ne1 + iq2) * dst->nb[1]);
                std::fill_n(out, static_cast<size_t>(dv), 0.0f);
            }
            continue;
        }

        for (int tq = 0; tq < tile_rows; ++tq) {
            const int64_t g   = g0 + tq;
            const int64_t iq1 = g / rk2;
            const int64_t iq2 = kvh * rk2 + (g % rk2);
            M[tq]             = -INFINITY;
            S[tq]             = 0.0f;
            row_slopes[tq]    = alibi_slope(iq2, max_bias, n_head_log2, m0, m1);

            const float * pq = reinterpret_cast<const float *>(
                static_cast<const char *>(q->data) + iq1 * q->nb[1] + iq2 * q->nb[2] + iq3 * q->nb[3]);
            for (int64_t d = 0; d < dk; ++d) {
                q16[static_cast<size_t>(tq * dk + d)] = GGML_FP16_TO_FP32(GGML_FP32_TO_FP16(pq[d] * scale));
            }
        }
        std::fill_n(vkq.data(), static_cast<size_t>(tile_rows * dv), 0.0f);

        const char * k_head_base = static_cast<const char *>(k->data) + kvh * k->nb[2];
        const char * v_head_base = static_cast<const char *>(v->data) + kvh * v->nb[2];

        for (int64_t ic = 0; ic < active_n; ic += k_kv_tile) {
            const int       kv_tile       = static_cast<int>(std::min<int64_t>(k_kv_tile, active_n - ic));
            const int32_t * tile_rows_idx = rows + ic;
            int             active_kv[k_q_tile];
            uint64_t        col_mask = 0;

            for (int tq = 0; tq < tile_rows; ++tq) {
                const int64_t       g   = g0 + tq;
                const int64_t       iq1 = g / rk2;
                const int64_t       iq2 = kvh * rk2 + (g % rk2);
                const ggml_fp16_t * mp  = mask != nullptr
                                              ? reinterpret_cast<const ggml_fp16_t *>(
                                                    static_cast<const char *>(mask->data) + iq1 * mask->nb[1] +
                                                    (iq2 % mask->ne[2]) * mask->nb[2] +
                                                    (iq3 % mask->ne[3]) * mask->nb[3])
                                              : nullptr;
                int last_vis = 0;
                for (int tk = 0; tk < kv_tile; ++tk) {
                    const int64_t ridx = tile_rows_idx[tk];
                    float         mv;
                    if (ridx < 0 || ridx >= n_cells) {
                        mv = -INFINITY;
                    } else if (mp != nullptr) {
                        mv = row_slopes[tq] * GGML_FP16_TO_FP32(mp[ic + tk]);
                    } else {
                        mv = 0.0f;
                    }
                    mask32[tq * k_kv_tile + tk] = mv;
                    if (mv != -INFINITY) {
                        last_vis = tk + 1;
                        col_mask |= (uint64_t(1) << tk);
                    }
                }
                active_kv[tq] = last_vis;
            }

            if (col_mask == 0) {
                continue;
            }
            const int max_active_kv = 64 - __builtin_clzll(col_mask);

            // QK in F32 (from F16 Q and F16 K)
            for (int tq = 0; tq < tile_rows; ++tq) {
                const float * q_row = q16.data() + static_cast<size_t>(tq * dk);
                for (int tk = 0; tk < max_active_kv; ++tk) {
                    if (((col_mask >> tk) & 1u) == 0) {
                        kq[tq * k_kv_tile + tk] = 0.0f;
                        continue;
                    }
                    const int64_t       ridx = tile_rows_idx[tk];
                    const ggml_fp16_t * kr   = reinterpret_cast<const ggml_fp16_t *>(k_head_base + ridx * k->nb[1]);
                    float               sum  = 0.0f;
                    for (int64_t d = 0; d < dk; ++d) {
                        sum += q_row[d] * GGML_FP16_TO_FP32(kr[d]);
                    }
                    kq[tq * k_kv_tile + tk] = sum;
                }
            }

            // Online softmax in F32; probabilities P rounded to F16 for PV
            bool skip[k_q_tile] = {};
            bool any_active     = false;
            for (int tq = 0; tq < tile_rows; ++tq) {
                const int row_active = active_kv[tq];
                if (row_active == 0) {
                    skip[tq] = true;
                    continue;
                }
                float * kq_row   = kq + tq * k_kv_tile;
                float   tile_max = -INFINITY;
                for (int tk = 0; tk < row_active; ++tk) {
                    float s = kq_row[tk];
                    if (logit_softcap != 0.0f) {
                        s = logit_softcap * std::tanh(s);
                    }
                    s += mask32[tq * k_kv_tile + tk];
                    kq_row[tk] = s;
                    tile_max   = std::max(tile_max, s);
                }
                if (tile_max == -INFINITY) {
                    skip[tq] = true;
                    continue;
                }
                any_active       = true;
                const float Mold = M[tq];
                const float Mnew = std::max(Mold, tile_max);
                if (Mnew > Mold) {
                    const float ms = std::exp(Mold - Mnew);
                    float *     o  = vkq.data() + static_cast<size_t>(tq * dv);
                    for (int64_t d = 0; d < dv; ++d) {
                        o[d] *= ms;
                    }
                    S[tq] *= ms;
                }
                M[tq]         = Mnew;
                float row_sum = 0.0f;
                for (int tk = 0; tk < row_active; ++tk) {
                    const float p = std::exp(kq_row[tk] - Mnew);
                    kq_row[tk]    = GGML_FP16_TO_FP32(GGML_FP32_TO_FP16(p));
                    row_sum += p;
                }
                S[tq] += row_sum;
            }

            if (!any_active) {
                continue;
            }

            // PV accumulation in F32 (from F16 P and F16 V)
            for (int tq = 0; tq < tile_rows; ++tq) {
                if (skip[tq]) {
                    continue;
                }
                const float * p_row      = kq + tq * k_kv_tile;
                float *       o_row      = vkq.data() + static_cast<size_t>(tq * dv);
                const int     row_active = active_kv[tq];
                for (int tk = 0; tk < row_active; ++tk) {
                    if (((col_mask >> tk) & 1u) == 0) {
                        continue;
                    }
                    const float         p    = p_row[tk];
                    const int64_t       ridx = tile_rows_idx[tk];
                    const ggml_fp16_t * vr   = reinterpret_cast<const ggml_fp16_t *>(v_head_base + ridx * v->nb[1]);
                    for (int64_t d = 0; d < dv; ++d) {
                        o_row[d] += p * GGML_FP16_TO_FP32(vr[d]);
                    }
                }
            }
        }

        const float * sink_data = sinks != nullptr ? static_cast<const float *>(sinks->data) : nullptr;
        for (int tq = 0; tq < tile_rows; ++tq) {
            const int64_t g   = g0 + tq;
            const int64_t iq1 = g / rk2;
            const int64_t iq2 = kvh * rk2 + (g % rk2);
            const float * o   = vkq.data() + static_cast<size_t>(tq * dv);

            float scale_out;
            if (M[tq] == -INFINITY) {
                scale_out = 0.0f;
            } else if (sink_data != nullptr) {
                const float s  = sink_data[iq2];
                float       ms = 1.0f;
                float       vs = 1.0f;
                if (s > M[tq]) {
                    ms = std::exp(M[tq] - s);
                } else {
                    vs = std::exp(s - M[tq]);
                }
                const float s_temp = S[tq] * ms + vs;
                scale_out          = s_temp == 0.0f ? 0.0f : ms / s_temp;
            } else {
                scale_out = S[tq] == 0.0f ? 0.0f : 1.0f / S[tq];
            }

            float * out = reinterpret_cast<float *>(
                static_cast<char *>(dst->data) + ((iq3 * ne2 + iq1) * ne1 + iq2) * dst->nb[1]);
            for (int64_t d = 0; d < dv; ++d) {
                out[d] = o[d] * scale_out;
            }
        }
    }
}

#if defined(GGML_FLAGOS_SPACEMIT_IME2)

// flagos: copied from SpacemiT's rvv_kernels.h (76-358), using our shared flagos-spacemit-rvv-math.h for exp/softmax
inline void rvv_fill_f16(_Float16 * dst, float value, int64_t n) {
    for (int64_t d0 = 0; d0 < n;) {
        const size_t vl = __riscv_vsetvl_e16m2(static_cast<size_t>(n - d0));
        __riscv_vse16_v_f16m2(dst + d0, __riscv_vfmv_v_f_f16m2(static_cast<_Float16>(value), vl), vl);
        d0 += static_cast<int64_t>(vl);
    }
}

inline vfloat32m2_t rvv_tanh_approx_f32m2(vfloat32m2_t x, size_t vl) {
    const vfloat32m2_t abs_x       = __riscv_vfabs_v_f32m2(x, vl);
    const vfloat32m2_t neg_2_abs   = __riscv_vfmul_vf_f32m2(abs_x, -2.0f, vl);
    const vfloat32m2_t exp_term    = rvv_expf_approx_f32m2(neg_2_abs, vl);
    const vfloat32m2_t numerator   = __riscv_vfsub_vf_f32m2(exp_term, 1.0f, vl);
    const vfloat32m2_t denominator = __riscv_vfadd_vf_f32m2(exp_term, 1.0f, vl);
    const vfloat32m2_t tanh_abs    = __riscv_vfneg_v_f32m2(__riscv_vfdiv_vv_f32m2(numerator, denominator, vl), vl);
    const vbool16_t    neg_mask    = __riscv_vmflt_vf_f32m2_b16(x, 0.0f, vl);
    const vfloat32m2_t tanh_neg    = __riscv_vfneg_v_f32m2(tanh_abs, vl);
    return __riscv_vmerge_vvm_f32m2(tanh_abs, tanh_neg, neg_mask, vl);
}

inline void rvv_softcap_tanh_inplace_f32(float * dst, int64_t dst_stride, int64_t tile_rows, int64_t n, float softcap) {
    for (int64_t tq = 0; tq < tile_rows; ++tq, dst += dst_stride) {
        float * dst_row   = dst;
        int64_t remaining = n;
        while (remaining > 0) {
            const size_t vl = __riscv_vsetvl_e32m2(static_cast<size_t>(remaining));
            vfloat32m2_t v  = __riscv_vle32_v_f32m2(dst_row, vl);
            v               = rvv_tanh_approx_f32m2(v, vl);
            v               = __riscv_vfmul_vf_f32m2(v, softcap, vl);
            __riscv_vse32_v_f32m2(dst_row, v, vl);
            dst_row += vl;
            remaining -= static_cast<int64_t>(vl);
        }
    }
}

inline void rvv_zero_f32(float * dst, int64_t n) {
    while (n > 0) {
        const size_t       vl = __riscv_vsetvl_e32m4(static_cast<size_t>(n));
        const vfloat32m4_t z  = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        __riscv_vse32_v_f32m4(dst, z, vl);
        dst += vl;
        n -= static_cast<int64_t>(vl);
    }
}

inline void rvv_scale_f32(float * dst, float scale, int64_t n) {
    while (n > 0) {
        const size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(n));
        vfloat32m4_t v  = __riscv_vle32_v_f32m4(dst, vl);
        v               = __riscv_vfmul_vf_f32m4(v, scale, vl);
        __riscv_vse32_v_f32m4(dst, v, vl);
        dst += vl;
        n -= static_cast<int64_t>(vl);
    }
}

inline void rvv_add_inplace_f32(float * dst, int64_t dst_stride, const float * src, int64_t src_stride,
                                int64_t tile_rows, int64_t n) {
    for (int64_t tq = 0; tq < tile_rows; ++tq, dst += dst_stride, src += src_stride) {
        int64_t       remaining = n;
        float *       dst_row   = dst;
        const float * src_row   = src;
        while (remaining > 0) {
            const size_t vl   = __riscv_vsetvl_e32m4(static_cast<size_t>(remaining));
            vfloat32m4_t vdst = __riscv_vle32_v_f32m4(dst_row, vl);
            vfloat32m4_t vsrc = __riscv_vle32_v_f32m4(src_row, vl);
            vdst              = __riscv_vfadd_vv_f32m4(vdst, vsrc, vl);
            __riscv_vse32_v_f32m4(dst_row, vdst, vl);
            dst_row += vl;
            src_row += vl;
            remaining -= static_cast<int64_t>(vl);
        }
    }
}

inline float rvv_max_f32(const float * src, int64_t n) {
    float max_val = -INFINITY;
    while (n > 0) {
        const size_t       vl   = __riscv_vsetvl_e32m4(static_cast<size_t>(n));
        const vfloat32m4_t v    = __riscv_vle32_v_f32m4(src, vl);
        vfloat32m1_t       seed = __riscv_vfmv_v_f_f32m1(max_val, 1);
        seed                    = __riscv_vfredmax_vs_f32m4_f32m1(v, seed, vl);
        max_val                 = __riscv_vfmv_f_s_f32m1_f32(seed);
        src += vl;
        n -= static_cast<int64_t>(vl);
    }
    return max_val;
}

inline void rvv_pack_f32_as_scaled_f16(void * dst, size_t dst_row_stride, const void * src, size_t src_row_stride,
                                       int64_t tile_rows, int64_t n, float scale) {
    for (int64_t tq = 0; tq < tile_rows; ++tq) {
        const float * row_ptr =
            reinterpret_cast<const float *>(static_cast<const char *>(src) + static_cast<size_t>(tq) * src_row_stride);
        _Float16 * dst_row_ptr =
            reinterpret_cast<_Float16 *>(static_cast<char *>(dst) + static_cast<size_t>(tq) * dst_row_stride);
        int64_t remaining = n;
        while (remaining > 0) {
            const size_t       vl  = __riscv_vsetvl_e32m4(static_cast<size_t>(remaining));
            vfloat32m4_t       v32 = __riscv_vle32_v_f32m4(row_ptr, vl);
            v32                    = __riscv_vfmul_vf_f32m4(v32, scale, vl);
            const vfloat16m2_t v16 = __riscv_vfncvt_f_f_w_f16m2(v32, vl);
            __riscv_vse16_v_f16m2(dst_row_ptr, v16, vl);
            dst_row_ptr += vl;
            row_ptr += vl;
            remaining -= static_cast<int64_t>(vl);
        }
    }
}

inline void rvv_pack_scaled_f16_as_f32(void * dst, size_t dst_row_stride, const void * src, size_t src_row_stride,
                                       int64_t tile_rows, int64_t n, float scale) {
    for (int64_t tq = 0; tq < tile_rows; ++tq) {
        const _Float16 * row_ptr = reinterpret_cast<const _Float16 *>(
            static_cast<const char *>(src) + static_cast<size_t>(tq) * src_row_stride);
        float * dst_row_ptr =
            reinterpret_cast<float *>(static_cast<char *>(dst) + static_cast<size_t>(tq) * dst_row_stride);
        int64_t remaining = n;
        while (remaining > 0) {
            const size_t       vl  = __riscv_vsetvl_e16m2(static_cast<size_t>(remaining));
            const vfloat16m2_t v16 = __riscv_vle16_v_f16m2(row_ptr, vl);
            vfloat32m4_t       v32 = __riscv_vfwcvt_f_f_v_f32m4(v16, vl);
            v32                    = __riscv_vfmul_vf_f32m4(v32, scale, vl);
            __riscv_vse32_v_f32m4(dst_row_ptr, v32, vl);
            dst_row_ptr += vl;
            row_ptr += vl;
            remaining -= static_cast<int64_t>(vl);
        }
    }
}

inline void rvv_pack_scaled_f32_as_f32(void * dst, size_t dst_row_stride, const void * src, size_t src_row_stride,
                                       int64_t tile_rows, int64_t n, const float * scale) {
    for (int64_t tq = 0; tq < tile_rows; ++tq) {
        const float * row_ptr =
            reinterpret_cast<const float *>(static_cast<const char *>(src) + static_cast<size_t>(tq) * src_row_stride);
        float * dst_row_ptr =
            reinterpret_cast<float *>(static_cast<char *>(dst) + static_cast<size_t>(tq) * dst_row_stride);
        int64_t remaining = n;
        while (remaining > 0) {
            const size_t vl  = __riscv_vsetvl_e32m4(static_cast<size_t>(remaining));
            vfloat32m4_t v32 = __riscv_vle32_v_f32m4(row_ptr, vl);
            v32              = __riscv_vfmul_vf_f32m4(v32, scale[tq], vl);
            __riscv_vse32_v_f32m4(dst_row_ptr, v32, vl);
            dst_row_ptr += vl;
            row_ptr += vl;
            remaining -= static_cast<int64_t>(vl);
        }
    }
}

// flagos: L4 vectorized check whether every row's last column of a KV tile is visible (not -inf)
inline bool rvv_last_column_visible(const float * mask32, int kv_stride, int tile_rows, int kv_tile) {
    const size_t       vl   = __riscv_vsetvl_e32m2(static_cast<size_t>(tile_rows));
    const vfloat32m2_t last = __riscv_vlse32_v_f32m2(
        mask32 + kv_tile - 1, static_cast<ptrdiff_t>(static_cast<size_t>(kv_stride) * sizeof(float)), vl);
    const vbool16_t hidden = __riscv_vmfeq_vf_f32m2_b16(last, -INFINITY, vl);
    return __riscv_vcpop_m_b16(hidden, vl) == 0;
}

inline void fa_update_softmax(float * kq, const float * mask32, bool has_mask, float logit_softcap,
                              const int * active_kv, bool * skip, int tile_rows, int kv_stride, int64_t dv, float * M,
                              float * S, float * VKQ32) {
    for (int tq = 0; tq < tile_rows; ++tq) {
        float *   kq_row     = kq + tq * kv_stride;
        const int row_active = active_kv[tq];

        if (row_active == 0) {
            skip[tq] = true;
            continue;
        }

        if (logit_softcap != 0.0f) {
            rvv_softcap_tanh_inplace_f32(kq_row, kv_stride, 1, row_active, logit_softcap);
        }
        if (has_mask) {
            rvv_add_inplace_f32(kq_row, kv_stride, mask32 + tq * kv_stride, kv_stride, 1, row_active);
        }

        const float tile_max = rvv_max_f32(kq_row, row_active);

        if (tile_max == -INFINITY) {
            skip[tq] = true;
            continue;
        }

        const float Mold = M[tq];
        const float Mnew = fmaxf(Mold, tile_max);

        if (Mnew > Mold) {
            const float ms = expf(Mold - Mnew);
            rvv_scale_f32(VKQ32 + tq * dv, ms, dv);
            S[tq] *= ms;
        }
        M[tq] = Mnew;

        S[tq] += rvv_softmax_exp_inplace_f32(kq_row, row_active, Mnew);
    }
}

inline void fa_store_tile(float * dst, size_t dst_stride, float * VKQ32, int64_t dv, int tile_rows, const float * M,
                          float * S, const float * sink) {
    if (sink != nullptr) {
        const float s = *sink;

        for (int tq = 0; tq < tile_rows; ++tq) {
            float ms = 1.0f;
            float vs = 1.0f;

            if (s > M[tq]) {
                ms = expf(M[tq] - s);
                rvv_scale_f32(VKQ32 + tq * dv, ms, dv);
            } else {
                vs = expf(s - M[tq]);
            }

            const float s_temp = S[tq] * ms + vs;
            S[tq]              = s_temp == 0.0f ? 0.0f : 1.0f / s_temp;
        }
    } else {
        for (int tq = 0; tq < tile_rows; ++tq) {
            S[tq] = S[tq] == 0.0f ? 0.0f : 1.0f / S[tq];
        }
    }

    rvv_pack_scaled_f32_as_f32(dst, dst_stride, VKQ32, static_cast<size_t>(dv) * sizeof(float), tile_rows, dv, S);
}

// A/B use [K/8][M16|N32][K8]; the output is row-major FP32.
// flagos: kept out-of-line (noinline) so the compiler resets vl/vtype across the asm boundary.
template <bool FA_DIRECT_ACCUMULATE>
static __attribute__((noinline)) void gemm_kernel_f16f16f32_m16_vfwmadot_impl(size_t           gemm_k,
                                                                              const _Float16 * b_f16_k8,
                                                                              const _Float16 * a_f16_k8,
                                                                              float *          c_ptr,
                                                                              size_t           count_m,
                                                                              size_t           count_n,
                                                                              size_t           ldc,
                                                                              bool             accumulate) {
    GGML_ASSERT(count_m > 0 && count_m <= 16);
    GGML_ASSERT(count_n > 0 && count_n <= 32);
    GGML_ASSERT(gemm_k > 0 && gemm_k % 8 == 0);

    alignas(128) float tile[16 * 32];
    const _Float16 *   a0            = a_f16_k8;
    const _Float16 *   a1            = a_f16_k8 + 64;
    const _Float16 *   b0            = b_f16_k8;
    const _Float16 *   b1            = b_f16_k8 + 64;
    const _Float16 *   b2            = b_f16_k8 + 128;
    const _Float16 *   b3            = b_f16_k8 + 192;
    size_t             kc_left       = gemm_k / 8;
    const bool         via_tile      = !FA_DIRECT_ACCUMULATE && (accumulate || count_m != 16);
    const bool         store_vs8r    = count_m == 16 && count_n == 32 && ldc == 32 && !accumulate;
    float *            out           = via_tile ? tile : c_ptr;
    const size_t       out_row_bytes = (via_tile ? size_t{ 32 } : ldc) * sizeof(float);

#define FLAGOS_IME2_PV_ACCUMULATE_ROW(VREG)          \
    "vle32.v   v0, (%[out])\n\t"                     \
    "vfadd.vv  " #VREG ", v0, " #VREG "\n\t"         \
    "vse32.v   " #VREG ", (%[out])\n\t"              \
    "addi      t1, t1, -1\n\t"                       \
    "beqz      t1, .L_f16_store_done_%=\n\t"         \
    "add       %[out], %[out], %[out_stride]\n\t"

    __asm__ volatile(
        "vsetvli   t0, zero, e32, m4, tu, mu\n\t"
        "vxor.vv   v12, v12, v12\n\t"
        "vxor.vv   v16, v16, v16\n\t"
        "vxor.vv   v20, v20, v20\n\t"
        "vxor.vv   v24, v24, v24\n\t"
        "vsetvli   t0, zero, e16, m1, tu, mu\n\t"
        "addi      %[kc], %[kc], -1\n\t"
        "beqz      %[kc], .L_f16_l2_single_%=\n\t"
        "vle16.v   v0, (%[a0])\n\t"
        "vle16.v   v6, (%[a0])\n\t"
        "addi      %[a0], %[a0], 256\n\t"
        "vle16.v   v1, (%[a1])\n\t"
        "vle16.v   v7, (%[a1])\n\t"
        "addi      %[a1], %[a1], 256\n\t"
        "vle16.v   v2, (%[b0])\n\t"
        "addi      %[b0], %[b0], 512\n\t"
        "vle16.v   v8, (%[b0])\n\t"
        "addi      %[b0], %[b0], 512\n\t"
        "vle16.v   v3, (%[b1])\n\t"
        "addi      %[b1], %[b1], 512\n\t"
        "vle16.v   v9, (%[b1])\n\t"
        "addi      %[b1], %[b1], 512\n\t"
        "vle16.v   v4, (%[b2])\n\t"
        "addi      %[b2], %[b2], 512\n\t"
        "vle16.v   v10, (%[b2])\n\t"
        "addi      %[b2], %[b2], 512\n\t"
        "vle16.v   v5, (%[b3])\n\t"
        "addi      %[b3], %[b3], 512\n\t"
        "vle16.v   v11, (%[b3])\n\t"
        "addi      %[b3], %[b3], 512\n\t"
        "addi      %[kc], %[kc], -1\n\t"
        "beqz      %[kc], .L_f16_l2_tail_0_%=\n\t"
        ".L_f16_l2_loop_%=:\n\t"
        "vle16.v   v6, (%[a0])\n\t"
        "addi      %[a0], %[a0], 256\n\t"
        "vfwmadot  v12, v0, v2\n\t"
        "vle16.v   v7, (%[a1])\n\t"
        "addi      %[a1], %[a1], 256\n\t"
        "vfwmadot  v20, v1, v2\n\t"
        "vle16.v   v28, (%[b0])\n\t"
        "addi      %[b0], %[b0], 512\n\t"
        "vfwmadot  v14, v0, v3\n\t"
        "vfwmadot  v22, v1, v3\n\t"
        "vle16.v   v29, (%[b1])\n\t"
        "addi      %[b1], %[b1], 512\n\t"
        "vfwmadot  v16, v0, v4\n\t"
        "vfwmadot  v24, v1, v4\n\t"
        "vle16.v   v30, (%[b2])\n\t"
        "addi      %[b2], %[b2], 512\n\t"
        "vfwmadot  v18, v0, v5\n\t"
        "vle16.v   v31, (%[b3])\n\t"
        "addi      %[b3], %[b3], 512\n\t"
        "vfwmadot  v26, v1, v5\n\t"
        "addi      %[kc], %[kc], -1\n\t"
        "beqz      %[kc], .L_f16_l2_tail_1_%=\n\t"
        "vle16.v   v0, (%[a0])\n\t"
        "addi      %[a0], %[a0], 256\n\t"
        "vfwmadot  v12, v6, v8\n\t"
        "vle16.v   v1, (%[a1])\n\t"
        "addi      %[a1], %[a1], 256\n\t"
        "vfwmadot  v20, v7, v8\n\t"
        "vle16.v   v2, (%[b0])\n\t"
        "addi      %[b0], %[b0], 512\n\t"
        "vfwmadot  v14, v6, v9\n\t"
        "vfwmadot  v22, v7, v9\n\t"
        "vle16.v   v3, (%[b1])\n\t"
        "addi      %[b1], %[b1], 512\n\t"
        "vfwmadot  v16, v6, v10\n\t"
        "vfwmadot  v24, v7, v10\n\t"
        "vle16.v   v4, (%[b2])\n\t"
        "addi      %[b2], %[b2], 512\n\t"
        "vfwmadot  v18, v6, v11\n\t"
        "vle16.v   v5, (%[b3])\n\t"
        "addi      %[b3], %[b3], 512\n\t"
        "vfwmadot  v26, v7, v11\n\t"
        "addi      %[kc], %[kc], -1\n\t"
        "beqz      %[kc], .L_f16_l2_tail_2_%=\n\t"
        "vle16.v   v6, (%[a0])\n\t"
        "addi      %[a0], %[a0], 256\n\t"
        "vfwmadot  v12, v0, v28\n\t"
        "vle16.v   v7, (%[a1])\n\t"
        "addi      %[a1], %[a1], 256\n\t"
        "vfwmadot  v20, v1, v28\n\t"
        "vle16.v   v8, (%[b0])\n\t"
        "addi      %[b0], %[b0], 512\n\t"
        "vfwmadot  v14, v0, v29\n\t"
        "vfwmadot  v22, v1, v29\n\t"
        "vle16.v   v9, (%[b1])\n\t"
        "addi      %[b1], %[b1], 512\n\t"
        "vfwmadot  v16, v0, v30\n\t"
        "vfwmadot  v24, v1, v30\n\t"
        "vle16.v   v10, (%[b2])\n\t"
        "addi      %[b2], %[b2], 512\n\t"
        "vfwmadot  v18, v0, v31\n\t"
        "vle16.v   v11, (%[b3])\n\t"
        "addi      %[b3], %[b3], 512\n\t"
        "vfwmadot  v26, v1, v31\n\t"
        "addi      %[kc], %[kc], -1\n\t"
        "beqz      %[kc], .L_f16_l2_tail_3_%=\n\t"
        "vle16.v   v0, (%[a0])\n\t"
        "addi      %[a0], %[a0], 256\n\t"
        "vfwmadot  v12, v6, v2\n\t"
        "vle16.v   v1, (%[a1])\n\t"
        "addi      %[a1], %[a1], 256\n\t"
        "vfwmadot  v20, v7, v2\n\t"
        "vle16.v   v28, (%[b0])\n\t"
        "addi      %[b0], %[b0], 512\n\t"
        "vfwmadot  v14, v6, v3\n\t"
        "vfwmadot  v22, v7, v3\n\t"
        "vle16.v   v29, (%[b1])\n\t"
        "addi      %[b1], %[b1], 512\n\t"
        "vfwmadot  v16, v6, v4\n\t"
        "vfwmadot  v24, v7, v4\n\t"
        "vle16.v   v30, (%[b2])\n\t"
        "addi      %[b2], %[b2], 512\n\t"
        "vfwmadot  v18, v6, v5\n\t"
        "vle16.v   v31, (%[b3])\n\t"
        "addi      %[b3], %[b3], 512\n\t"
        "vfwmadot  v26, v7, v5\n\t"
        "addi      %[kc], %[kc], -1\n\t"
        "beqz      %[kc], .L_f16_l2_tail_4_%=\n\t"
        "vle16.v   v6, (%[a0])\n\t"
        "addi      %[a0], %[a0], 256\n\t"
        "vfwmadot  v12, v0, v8\n\t"
        "vle16.v   v7, (%[a1])\n\t"
        "addi      %[a1], %[a1], 256\n\t"
        "vfwmadot  v20, v1, v8\n\t"
        "vle16.v   v2, (%[b0])\n\t"
        "addi      %[b0], %[b0], 512\n\t"
        "vfwmadot  v14, v0, v9\n\t"
        "vfwmadot  v22, v1, v9\n\t"
        "vle16.v   v3, (%[b1])\n\t"
        "addi      %[b1], %[b1], 512\n\t"
        "vfwmadot  v16, v0, v10\n\t"
        "vfwmadot  v24, v1, v10\n\t"
        "vle16.v   v4, (%[b2])\n\t"
        "addi      %[b2], %[b2], 512\n\t"
        "vfwmadot  v18, v0, v11\n\t"
        "vle16.v   v5, (%[b3])\n\t"
        "addi      %[b3], %[b3], 512\n\t"
        "vfwmadot  v26, v1, v11\n\t"
        "addi      %[kc], %[kc], -1\n\t"
        "beqz      %[kc], .L_f16_l2_tail_5_%=\n\t"
        "vle16.v   v0, (%[a0])\n\t"
        "addi      %[a0], %[a0], 256\n\t"
        "vfwmadot  v12, v6, v28\n\t"
        "vle16.v   v1, (%[a1])\n\t"
        "addi      %[a1], %[a1], 256\n\t"
        "vfwmadot  v20, v7, v28\n\t"
        "vle16.v   v8, (%[b0])\n\t"
        "addi      %[b0], %[b0], 512\n\t"
        "vfwmadot  v14, v6, v29\n\t"
        "vfwmadot  v22, v7, v29\n\t"
        "vle16.v   v9, (%[b1])\n\t"
        "addi      %[b1], %[b1], 512\n\t"
        "vfwmadot  v16, v6, v30\n\t"
        "vfwmadot  v24, v7, v30\n\t"
        "vle16.v   v10, (%[b2])\n\t"
        "addi      %[b2], %[b2], 512\n\t"
        "vfwmadot  v18, v6, v31\n\t"
        "vle16.v   v11, (%[b3])\n\t"
        "addi      %[b3], %[b3], 512\n\t"
        "vfwmadot  v26, v7, v31\n\t"
        "addi      %[kc], %[kc], -1\n\t"
        "beqz      %[kc], .L_f16_l2_tail_0_%=\n\t"
        "j         .L_f16_l2_loop_%=\n\t"
        ".L_f16_l2_tail_0_%=:\n\t"
        "vle16.v   v6, (%[a0])\n\t"
        "vfwmadot  v12, v0, v2\n\t"
        "vle16.v   v7, (%[a1])\n\t"
        "vfwmadot  v20, v1, v2\n\t"
        "vfwmadot  v14, v0, v3\n\t"
        "vfwmadot  v22, v1, v3\n\t"
        "vfwmadot  v16, v0, v4\n\t"
        "vfwmadot  v24, v1, v4\n\t"
        "vfwmadot  v18, v0, v5\n\t"
        "vfwmadot  v26, v1, v5\n\t"
        "vfwmadot  v12, v6, v8\n\t"
        "vfwmadot  v20, v7, v8\n\t"
        "vfwmadot  v14, v6, v9\n\t"
        "vfwmadot  v22, v7, v9\n\t"
        "vfwmadot  v16, v6, v10\n\t"
        "vfwmadot  v24, v7, v10\n\t"
        "vfwmadot  v18, v6, v11\n\t"
        "vfwmadot  v26, v7, v11\n\t"
        "j         .L_f16_l2_pack_%=\n\t"
        ".L_f16_l2_tail_1_%=:\n\t"
        "vle16.v   v0, (%[a0])\n\t"
        "vfwmadot  v12, v6, v8\n\t"
        "vle16.v   v1, (%[a1])\n\t"
        "vfwmadot  v20, v7, v8\n\t"
        "vfwmadot  v14, v6, v9\n\t"
        "vfwmadot  v22, v7, v9\n\t"
        "vfwmadot  v16, v6, v10\n\t"
        "vfwmadot  v24, v7, v10\n\t"
        "vfwmadot  v18, v6, v11\n\t"
        "vfwmadot  v26, v7, v11\n\t"
        "vfwmadot  v12, v0, v28\n\t"
        "vfwmadot  v20, v1, v28\n\t"
        "vfwmadot  v14, v0, v29\n\t"
        "vfwmadot  v22, v1, v29\n\t"
        "vfwmadot  v16, v0, v30\n\t"
        "vfwmadot  v24, v1, v30\n\t"
        "vfwmadot  v18, v0, v31\n\t"
        "vfwmadot  v26, v1, v31\n\t"
        "j         .L_f16_l2_pack_%=\n\t"
        ".L_f16_l2_tail_2_%=:\n\t"
        "vle16.v   v6, (%[a0])\n\t"
        "vfwmadot  v12, v0, v28\n\t"
        "vle16.v   v7, (%[a1])\n\t"
        "vfwmadot  v20, v1, v28\n\t"
        "vfwmadot  v14, v0, v29\n\t"
        "vfwmadot  v22, v1, v29\n\t"
        "vfwmadot  v16, v0, v30\n\t"
        "vfwmadot  v24, v1, v30\n\t"
        "vfwmadot  v18, v0, v31\n\t"
        "vfwmadot  v26, v1, v31\n\t"
        "vfwmadot  v12, v6, v2\n\t"
        "vfwmadot  v20, v7, v2\n\t"
        "vfwmadot  v14, v6, v3\n\t"
        "vfwmadot  v22, v7, v3\n\t"
        "vfwmadot  v16, v6, v4\n\t"
        "vfwmadot  v24, v7, v4\n\t"
        "vfwmadot  v18, v6, v5\n\t"
        "vfwmadot  v26, v7, v5\n\t"
        "j         .L_f16_l2_pack_%=\n\t"
        ".L_f16_l2_tail_3_%=:\n\t"
        "vle16.v   v0, (%[a0])\n\t"
        "vfwmadot  v12, v6, v2\n\t"
        "vle16.v   v1, (%[a1])\n\t"
        "vfwmadot  v20, v7, v2\n\t"
        "vfwmadot  v14, v6, v3\n\t"
        "vfwmadot  v22, v7, v3\n\t"
        "vfwmadot  v16, v6, v4\n\t"
        "vfwmadot  v24, v7, v4\n\t"
        "vfwmadot  v18, v6, v5\n\t"
        "vfwmadot  v26, v7, v5\n\t"
        "vfwmadot  v12, v0, v8\n\t"
        "vfwmadot  v20, v1, v8\n\t"
        "vfwmadot  v14, v0, v9\n\t"
        "vfwmadot  v22, v1, v9\n\t"
        "vfwmadot  v16, v0, v10\n\t"
        "vfwmadot  v24, v1, v10\n\t"
        "vfwmadot  v18, v0, v11\n\t"
        "vfwmadot  v26, v1, v11\n\t"
        "j         .L_f16_l2_pack_%=\n\t"
        ".L_f16_l2_tail_4_%=:\n\t"
        "vle16.v   v6, (%[a0])\n\t"
        "vfwmadot  v12, v0, v8\n\t"
        "vle16.v   v7, (%[a1])\n\t"
        "vfwmadot  v20, v1, v8\n\t"
        "vfwmadot  v14, v0, v9\n\t"
        "vfwmadot  v22, v1, v9\n\t"
        "vfwmadot  v16, v0, v10\n\t"
        "vfwmadot  v24, v1, v10\n\t"
        "vfwmadot  v18, v0, v11\n\t"
        "vfwmadot  v26, v1, v11\n\t"
        "vfwmadot  v12, v6, v28\n\t"
        "vfwmadot  v20, v7, v28\n\t"
        "vfwmadot  v14, v6, v29\n\t"
        "vfwmadot  v22, v7, v29\n\t"
        "vfwmadot  v16, v6, v30\n\t"
        "vfwmadot  v24, v7, v30\n\t"
        "vfwmadot  v18, v6, v31\n\t"
        "vfwmadot  v26, v7, v31\n\t"
        "j         .L_f16_l2_pack_%=\n\t"
        ".L_f16_l2_tail_5_%=:\n\t"
        "vle16.v   v0, (%[a0])\n\t"
        "vfwmadot  v12, v6, v28\n\t"
        "vle16.v   v1, (%[a1])\n\t"
        "vfwmadot  v20, v7, v28\n\t"
        "vfwmadot  v14, v6, v29\n\t"
        "vfwmadot  v22, v7, v29\n\t"
        "vfwmadot  v16, v6, v30\n\t"
        "vfwmadot  v24, v7, v30\n\t"
        "vfwmadot  v18, v6, v31\n\t"
        "vfwmadot  v26, v7, v31\n\t"
        "vfwmadot  v12, v0, v2\n\t"
        "vfwmadot  v20, v1, v2\n\t"
        "vfwmadot  v14, v0, v3\n\t"
        "vfwmadot  v22, v1, v3\n\t"
        "vfwmadot  v16, v0, v4\n\t"
        "vfwmadot  v24, v1, v4\n\t"
        "vfwmadot  v18, v0, v5\n\t"
        "vfwmadot  v26, v1, v5\n\t"
        "j         .L_f16_l2_pack_%=\n\t"
        ".L_f16_l2_single_%=:\n\t"
        "vle16.v   v0, (%[a0])\n\t"
        "vle16.v   v1, (%[a1])\n\t"
        "vle16.v   v2, (%[b0])\n\t"
        "vle16.v   v3, (%[b1])\n\t"
        "vle16.v   v4, (%[b2])\n\t"
        "vle16.v   v5, (%[b3])\n\t"
        "vfwmadot  v12, v0, v2\n\t"
        "vfwmadot  v20, v1, v2\n\t"
        "vfwmadot  v14, v0, v3\n\t"
        "vfwmadot  v22, v1, v3\n\t"
        "vfwmadot  v16, v0, v4\n\t"
        "vfwmadot  v24, v1, v4\n\t"
        "vfwmadot  v18, v0, v5\n\t"
        "vfwmadot  v26, v1, v5\n\t"
        ".L_f16_l2_pack_%=:\n\t"
        "vsetvli   t0, zero, e32, m1, tu, mu\n\t"
        "vpack.vv  v0, v12, v14, 2\n\t"
        "vpack.vv  v2, v16, v18, 2\n\t"
        "vpack.vv  v4, v13, v15, 2\n\t"
        "vpack.vv  v6, v17, v19, 2\n\t"
        "vpack.vv  v8, v20, v22, 2\n\t"
        "vpack.vv  v10, v24, v26, 2\n\t"
        "vpack.vv  v12, v21, v23, 2\n\t"
        "vpack.vv  v14, v25, v27, 2\n\t"
        "vpack.vv  v16, v0, v2, 3\n\t"
        "vpack.vv  v18, v1, v3, 3\n\t"
        "vpack.vv  v20, v4, v6, 3\n\t"
        "vpack.vv  v22, v5, v7, 3\n\t"
        "vpack.vv  v24, v8, v10, 3\n\t"
        "vpack.vv  v26, v9, v11, 3\n\t"
        "vpack.vv  v28, v12, v14, 3\n\t"
        "vpack.vv  v30, v13, v15, 3\n\t"
        ".if       %[fa_direct_accumulate]\n\t"
        "vsetvli   t0, %[count_n], e32, m1, tu, mu\n\t"
        "mv        t1, %[count_m]\n\t"
        FLAGOS_IME2_PV_ACCUMULATE_ROW(v16)
        FLAGOS_IME2_PV_ACCUMULATE_ROW(v17)
        FLAGOS_IME2_PV_ACCUMULATE_ROW(v18)
        FLAGOS_IME2_PV_ACCUMULATE_ROW(v19)
        FLAGOS_IME2_PV_ACCUMULATE_ROW(v20)
        FLAGOS_IME2_PV_ACCUMULATE_ROW(v21)
        FLAGOS_IME2_PV_ACCUMULATE_ROW(v22)
        FLAGOS_IME2_PV_ACCUMULATE_ROW(v23)
        FLAGOS_IME2_PV_ACCUMULATE_ROW(v24)
        FLAGOS_IME2_PV_ACCUMULATE_ROW(v25)
        FLAGOS_IME2_PV_ACCUMULATE_ROW(v26)
        FLAGOS_IME2_PV_ACCUMULATE_ROW(v27)
        FLAGOS_IME2_PV_ACCUMULATE_ROW(v28)
        FLAGOS_IME2_PV_ACCUMULATE_ROW(v29)
        FLAGOS_IME2_PV_ACCUMULATE_ROW(v30)
        FLAGOS_IME2_PV_ACCUMULATE_ROW(v31)
        ".else\n\t"
        "bnez      %[store_vs8r], .L_f16_store_whole_registers_%=\n\t"
        "vsetvli   t0, %[count_n], e32, m1, tu, mu\n\t"
        "vse32.v   v16, (%[out])\n\t"
        "add       %[out], %[out], %[out_stride]\n\t"
        "vse32.v   v17, (%[out])\n\t"
        "add       %[out], %[out], %[out_stride]\n\t"
        "vse32.v   v18, (%[out])\n\t"
        "add       %[out], %[out], %[out_stride]\n\t"
        "vse32.v   v19, (%[out])\n\t"
        "add       %[out], %[out], %[out_stride]\n\t"
        "vse32.v   v20, (%[out])\n\t"
        "add       %[out], %[out], %[out_stride]\n\t"
        "vse32.v   v21, (%[out])\n\t"
        "add       %[out], %[out], %[out_stride]\n\t"
        "vse32.v   v22, (%[out])\n\t"
        "add       %[out], %[out], %[out_stride]\n\t"
        "vse32.v   v23, (%[out])\n\t"
        "add       %[out], %[out], %[out_stride]\n\t"
        "vse32.v   v24, (%[out])\n\t"
        "add       %[out], %[out], %[out_stride]\n\t"
        "vse32.v   v25, (%[out])\n\t"
        "add       %[out], %[out], %[out_stride]\n\t"
        "vse32.v   v26, (%[out])\n\t"
        "add       %[out], %[out], %[out_stride]\n\t"
        "vse32.v   v27, (%[out])\n\t"
        "add       %[out], %[out], %[out_stride]\n\t"
        "vse32.v   v28, (%[out])\n\t"
        "add       %[out], %[out], %[out_stride]\n\t"
        "vse32.v   v29, (%[out])\n\t"
        "add       %[out], %[out], %[out_stride]\n\t"
        "vse32.v   v30, (%[out])\n\t"
        "add       %[out], %[out], %[out_stride]\n\t"
        "vse32.v   v31, (%[out])\n\t"
        "j         .L_f16_store_done_%=\n\t"
        ".L_f16_store_whole_registers_%=:\n\t"
        "vs8r.v    v16, (%[out])\n\t"
        "addi      %[out], %[out], 1024\n\t"
        "vs8r.v    v24, (%[out])\n\t"
        ".endif\n\t"
        ".L_f16_store_done_%=:\n\t"
        : [a0] "+&r"(a0), [a1] "+&r"(a1), [b0] "+&r"(b0), [b1] "+&r"(b1),
          [b2] "+&r"(b2), [b3] "+&r"(b3), [kc] "+&r"(kc_left), [out] "+&r"(out)
        : [count_n] "r"(count_n), [out_stride] "r"(out_row_bytes), [store_vs8r] "r"(store_vs8r),
          [count_m] "r"(count_m), [fa_direct_accumulate] "i"(FA_DIRECT_ACCUMULATE ? 1 : 0)
        : "cc", "memory", "t0", "t1", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
#undef FLAGOS_IME2_PV_ACCUMULATE_ROW

    if (via_tile) {
        for (size_t m = 0; m < count_m; ++m) {
            for (size_t n = 0; n < count_n; ++n) {
                c_ptr[m * ldc + n] = accumulate ? c_ptr[m * ldc + n] + tile[m * 32 + n] : tile[m * 32 + n];
            }
        }
    }
}

inline void fa_qk_f16f16f32_m16(size_t gemm_k, const _Float16 * b_f16_k8, const _Float16 * a_f16_k8, float * c_ptr,
                                size_t count_m, size_t count_n, size_t ldc) {
    gemm_kernel_f16f16f32_m16_vfwmadot_impl<false>(gemm_k, b_f16_k8, a_f16_k8, c_ptr, count_m, count_n, ldc, false);
}

inline void fa_pv_f16f16f32_m16n32_k64_accumulate(const _Float16 * b_f16_k8, const _Float16 * a_f16_k8, float * c_ptr,
                                                  size_t count_m, size_t ldc) {
    gemm_kernel_f16f16f32_m16_vfwmadot_impl<true>(64, b_f16_k8, a_f16_k8, c_ptr, count_m, 32, ldc, true);
}

// Decode QK: A is [depth/8][8][8], B is [depth/8][32][8], out is [8][ldc] F32.
// Ported verbatim from spacemit-com/llama.cpp@v0.2.6 (ime2_kernels.cpp:5467-5566).
void fa_qk_f16f16f32_m8n32_impl(size_t depth, const _Float16 * b, const _Float16 * a, float * out, size_t ldc) {
    GGML_ASSERT(depth > 0 && depth % 8 == 0 && ldc >= 32);
    const _Float16 * b0     = b;
    const _Float16 * b1     = b + 64;
    const _Float16 * b2     = b + 128;
    const _Float16 * b3     = b + 192;
    size_t           kc     = depth / 8;
    const size_t     stride = ldc * sizeof(float);
    __asm__ volatile(
        "vsetvli t0, zero, e32, m8, tu, mu\n\t"
        "vxor.vv v16, v16, v16\n\t"
        "vsetvli t0, zero, e16, m1, tu, mu\n\t"
        "vle16.v v0, (%[a])\n\t"
        "addi %[a], %[a], 128\n\t"
        "vle16.v v2, (%[b0])\n\t"
        "addi %[b0], %[b0], 512\n\t"
        "vle16.v v3, (%[b1])\n\t"
        "addi %[b1], %[b1], 512\n\t"
        "vle16.v v4, (%[b2])\n\t"
        "addi %[b2], %[b2], 512\n\t"
        "vle16.v v5, (%[b3])\n\t"
        "addi %[b3], %[b3], 512\n\t"
        "addi %[kc], %[kc], -1\n\t"
        "beqz %[kc], .L_qk8_cur_%=\n\t"
        ".L_qk8_loop_%=:\n\t"
        "vle16.v v1, (%[a])\n\t"
        "addi %[a], %[a], 128\n\t"
        "vle16.v v6, (%[b0])\n\t"
        "addi %[b0], %[b0], 512\n\t"
        "vfwmadot v16, v0, v2\n\t"
        "vle16.v v7, (%[b1])\n\t"
        "addi %[b1], %[b1], 512\n\t"
        "vfwmadot v18, v0, v3\n\t"
        "vle16.v v8, (%[b2])\n\t"
        "addi %[b2], %[b2], 512\n\t"
        "vfwmadot v20, v0, v4\n\t"
        "vle16.v v9, (%[b3])\n\t"
        "addi %[b3], %[b3], 512\n\t"
        "vfwmadot v22, v0, v5\n\t"
        "addi %[kc], %[kc], -1\n\t"
        "beqz %[kc], .L_qk8_next_%=\n\t"
        "vle16.v v0, (%[a])\n\t"
        "addi %[a], %[a], 128\n\t"
        "vle16.v v2, (%[b0])\n\t"
        "addi %[b0], %[b0], 512\n\t"
        "vfwmadot v16, v1, v6\n\t"
        "vle16.v v3, (%[b1])\n\t"
        "addi %[b1], %[b1], 512\n\t"
        "vfwmadot v18, v1, v7\n\t"
        "vle16.v v4, (%[b2])\n\t"
        "addi %[b2], %[b2], 512\n\t"
        "vfwmadot v20, v1, v8\n\t"
        "vle16.v v5, (%[b3])\n\t"
        "addi %[b3], %[b3], 512\n\t"
        "vfwmadot v22, v1, v9\n\t"
        "addi %[kc], %[kc], -1\n\t"
        "bnez %[kc], .L_qk8_loop_%=\n\t"
        ".L_qk8_cur_%=:\n\t"
        "vfwmadot v16, v0, v2\n\t"
        "vfwmadot v18, v0, v3\n\t"
        "vfwmadot v20, v0, v4\n\t"
        "vfwmadot v22, v0, v5\n\t"
        "j .L_qk8_pack_%=\n\t"
        ".L_qk8_next_%=:\n\t"
        "vfwmadot v16, v1, v6\n\t"
        "vfwmadot v18, v1, v7\n\t"
        "vfwmadot v20, v1, v8\n\t"
        "vfwmadot v22, v1, v9\n\t"
        ".L_qk8_pack_%=:\n\t"
        "vsetvli t0, zero, e32, m1, tu, mu\n\t"
        "vpack.vv v0, v16, v18, 2\n\t"
        "vpack.vv v2, v20, v22, 2\n\t"
        "vpack.vv v4, v17, v19, 2\n\t"
        "vpack.vv v6, v21, v23, 2\n\t"
        "vpack.vv v16, v0, v2, 3\n\t"
        "vpack.vv v18, v1, v3, 3\n\t"
        "vpack.vv v20, v4, v6, 3\n\t"
        "vpack.vv v22, v5, v7, 3\n\t"
        "vse32.v v16, (%[out])\n\t"
        "add %[out], %[out], %[stride]\n\t"
        "vse32.v v17, (%[out])\n\t"
        "add %[out], %[out], %[stride]\n\t"
        "vse32.v v18, (%[out])\n\t"
        "add %[out], %[out], %[stride]\n\t"
        "vse32.v v19, (%[out])\n\t"
        "add %[out], %[out], %[stride]\n\t"
        "vse32.v v20, (%[out])\n\t"
        "add %[out], %[out], %[stride]\n\t"
        "vse32.v v21, (%[out])\n\t"
        "add %[out], %[out], %[stride]\n\t"
        "vse32.v v22, (%[out])\n\t"
        "add %[out], %[out], %[stride]\n\t"
        "vse32.v v23, (%[out])\n\t"
        : [a] "+&r"(a), [b0] "+&r"(b0), [b1] "+&r"(b1), [b2] "+&r"(b2), [b3] "+&r"(b3), [kc] "+&r"(kc), [out] "+&r"(out)
        : [stride] "r"(stride)
        : "memory", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v16", "v17", "v18", "v19", "v20",
          "v21", "v22", "v23");
}

// Pack row-major F16 rows into IME2 [K/8][panel_rows][8] panels.
// Callers zero the destination for padding rows before packing.
void fa_pack_f16_k8(_Float16 * dst, const char * src, size_t row_bytes, int rows, int depth, int panel_rows) {
    // On LP64 riscv64 Linux, uint64_t is unsigned long (matches RVV e64 intrinsic pointers and macOS syntax checks).
    using rvv_u64_t = unsigned long;
    static_assert(sizeof(rvv_u64_t) == sizeof(uint64_t), "RVV e64 expects 64-bit unsigned long");
    if (depth >= 128) {
        for (int r = 0; r < rows; r += panel_rows) {
            const size_t count = static_cast<size_t>(std::min(panel_rows, rows - r));
            for (int k = 0; k < depth; k += 8) {
                const auto x = __riscv_vlsseg2e64_v_u64m2x2(
                    reinterpret_cast<const rvv_u64_t *>(src + static_cast<size_t>(r) * row_bytes +
                                                        static_cast<size_t>(k) * sizeof(_Float16)),
                    static_cast<ptrdiff_t>(row_bytes), count);
                __riscv_vsseg2e64_v_u64m2x2(
                    reinterpret_cast<rvv_u64_t *>(dst + r * depth + (k / 8) * panel_rows * 8), x, count);
            }
        }
        return;
    }
    const auto even = __riscv_vsll_vx_u64m1(__riscv_vid_v_u64m1(8), 1, 8);
    const auto odd  = __riscv_vadd_vx_u64m1(even, 1, 8);
    for (int r = 0; r < rows; ++r) {
        const auto * row = reinterpret_cast<const rvv_u64_t *>(src + static_cast<size_t>(r) * row_bytes);
        auto *       out = dst + (r / panel_rows) * panel_rows * depth + (r % panel_rows) * 8;
        for (int k = 0; k < depth; k += 64) {
            const size_t count  = static_cast<size_t>(std::min(64, depth - k) / 8);
            const auto   words  = __riscv_vle64_v_u64m1(row + k / 4, count * 2);
            const auto   packed = __riscv_vcreate_v_u64m1x2(__riscv_vrgather_vv_u64m1(words, even, count),
                                                            __riscv_vrgather_vv_u64m1(words, odd, count));
            __riscv_vssseg2e64_v_u64m1x2(reinterpret_cast<rvv_u64_t *>(out + k * panel_rows),
                                         static_cast<ptrdiff_t>(static_cast<size_t>(panel_rows) * 8 * sizeof(_Float16)),
                                         packed, count);
        }
    }
}

void fa_pack_v_f16(_Float16 * dst, const char * src_data, size_t stride, int rows, int dv) {
    if (rows < k_kv_tile) {
        rvv_fill_f16(dst, 0.0f, static_cast<int64_t>(k_kv_tile) * dv);
    }
    int tk = 0;
    for (; tk + 7 < rows; tk += 8) {
        const char * src = src_data + static_cast<size_t>(tk) * stride;
        for (int d = 0; d < dv; d += 32) {
            const auto x = __riscv_vcreate_v_f16m1x8(
                __riscv_vle16_v_f16m1(reinterpret_cast<const _Float16 *>(src + 0 * stride) + d, 32),
                __riscv_vle16_v_f16m1(reinterpret_cast<const _Float16 *>(src + 1 * stride) + d, 32),
                __riscv_vle16_v_f16m1(reinterpret_cast<const _Float16 *>(src + 2 * stride) + d, 32),
                __riscv_vle16_v_f16m1(reinterpret_cast<const _Float16 *>(src + 3 * stride) + d, 32),
                __riscv_vle16_v_f16m1(reinterpret_cast<const _Float16 *>(src + 4 * stride) + d, 32),
                __riscv_vle16_v_f16m1(reinterpret_cast<const _Float16 *>(src + 5 * stride) + d, 32),
                __riscv_vle16_v_f16m1(reinterpret_cast<const _Float16 *>(src + 6 * stride) + d, 32),
                __riscv_vle16_v_f16m1(reinterpret_cast<const _Float16 *>(src + 7 * stride) + d, 32));
            __riscv_vsseg8e16_v_f16m1x8(dst + (d / 32) * 32 * k_kv_tile + tk * 32, x, 32);
        }
    }
    for (; tk < rows; ++tk) {
        const auto * src = reinterpret_cast<const _Float16 *>(src_data + static_cast<size_t>(tk) * stride);
        for (int d = 0; d < dv; d += 32) {
            const auto x = __riscv_vle16_v_f16m1(src + d, 32);
            __riscv_vsse16_v_f16m1(dst + (d / 32) * 32 * k_kv_tile + (tk / 8) * 32 * 8 + tk % 8,
                                   static_cast<ptrdiff_t>(8 * sizeof(_Float16)), x, 32);
        }
    }
}

void prepack_ime2(const ggml_tensor * dst, int64_t ith, int64_t nth, void * workspace, size_t workspace_size) {
    GGML_ASSERT(workspace != nullptr && workspace_size >= prepack_workspace_bytes(dst));
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const int64_t       dk    = k->ne[0];
    const int64_t       dv    = v->ne[0];
    const int64_t       n_kv  = k->ne[1];
    const int64_t       n_kvh = k->ne[2];
    const int64_t       tiles = (n_kv + k_kv_tile - 1) / k_kv_tile;
    const int64_t       tasks = tiles * n_kvh;

    auto * packed_k = static_cast<_Float16 *>(workspace);
    auto * packed_v = packed_k + static_cast<size_t>(tasks) * k_kv_tile * static_cast<size_t>(dk);

    for (int64_t task = ith; task < tasks; task += nth) {
        const int64_t h    = task / tiles;
        const int64_t row0 = (task % tiles) * k_kv_tile;
        const int     rows = static_cast<int>(std::min<int64_t>(k_kv_tile, n_kv - row0));
        const char *  ks   = static_cast<const char *>(k->data) + h * k->nb[2] + row0 * k->nb[1];
        const char *  vs   = static_cast<const char *>(v->data) + h * v->nb[2] + row0 * v->nb[1];
        _Float16 *    pk   = packed_k + static_cast<size_t>(task) * k_kv_tile * static_cast<size_t>(dk);
        _Float16 *    pv   = packed_v + static_cast<size_t>(task) * k_kv_tile * static_cast<size_t>(dv);
        if (rows < k_kv_tile) {
            rvv_fill_f16(pk, 0.0f, static_cast<int64_t>(k_kv_tile) * dk);
        }
        fa_pack_f16_k8(pk, ks, k->nb[1], rows, static_cast<int>(dk), 32);
        fa_pack_v_f16(pv, vs, v->nb[1], rows, static_cast<int>(dv));
    }
}

void forward_tiled_ime2(const ggml_tensor * dst, int64_t ir0, int64_t ir1, void * tcm, size_t tcm_size,
                        const void * packed_kv, size_t packed_kv_size) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    const int64_t dk   = k->ne[0];
    const int64_t dv   = v->ne[0];
    const int64_t n_kv = k->ne[1];
    const int64_t neq1 = q->ne[1];
    const int64_t neq2 = q->ne[2];
    const int64_t ne1  = dst->ne[1];
    const int64_t ne2  = dst->ne[2];

    GGML_ASSERT(supported_shape(dk, dv));
    GGML_ASSERT(__riscv_vlenb() == 128);
    GGML_ASSERT(tcm != nullptr && reinterpret_cast<uintptr_t>(tcm) % alignof(float) == 0 &&
                tcm_size >= scratch_bytes(dk, dv));

    const int64_t rk2 = neq2 / k->ne[2];
    const int64_t rk3 = q->ne[3] / k->ne[3];
    const int64_t rv2 = neq2 / v->ne[2];
    const int64_t rv3 = q->ne[3] / v->ne[3];

    float       scale         = ggml_get_op_params_f32(dst, 0);
    const float max_bias      = ggml_get_op_params_f32(dst, 1);
    const float logit_softcap = ggml_get_op_params_f32(dst, 2);
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const uint32_t n_head_log2 = 1u << static_cast<uint32_t>(floor(log2(static_cast<double>(neq2))));
    const float    m0          = powf(2.0f, -max_bias / static_cast<float>(n_head_log2));
    const float    m1          = powf(2.0f, -(max_bias / 2.0f) / static_cast<float>(n_head_log2));

    const bool       use_shared_kv = packed_kv != nullptr;
    const int64_t    kv_tiles      = (n_kv + k_kv_tile - 1) / k_kv_tile;
    const _Float16 * packed_k      = nullptr;
    const _Float16 * packed_v      = nullptr;
    if (use_shared_kv) {
        GGML_ASSERT(packed_kv_size >= prepack_workspace_bytes(dst));
        packed_k = static_cast<const _Float16 *>(packed_kv);
        packed_v = packed_k + static_cast<size_t>(kv_tiles * k->ne[2]) * k_kv_tile * static_cast<size_t>(dk);
    }

    const size_t q_bytes = static_cast<size_t>(k_q_tile) * static_cast<size_t>(dk) * sizeof(_Float16);
    const size_t v_bytes = static_cast<size_t>(k_kv_tile) * static_cast<size_t>(dv) * sizeof(_Float16);
    char *       base    = static_cast<char *>(tcm);

    float   sm_buf[k_q_tile * 2];
    float * S = sm_buf;
    float * M = sm_buf + k_q_tile;

    int64_t ir = ir0;
    while (ir < ir1) {
        const int64_t iq3       = ir / (neq2 * neq1);
        const int64_t iq2       = (ir - iq3 * neq2 * neq1) / neq1;
        const int64_t iq1       = ir - iq3 * neq2 * neq1 - iq2 * neq1;
        const int     tile_rows = static_cast<int>(std::min<int64_t>(k_q_tile, std::min(ir1 - ir, neq1 - iq1)));
        GGML_ASSERT(tile_rows > 0);

        const uint32_t h     = static_cast<uint32_t>(iq2);
        const float    slope = (max_bias > 0.0f)
                                   ? (h < n_head_log2 ? powf(m0, static_cast<float>(h + 1))
                                                      : powf(m1, static_cast<float>(2 * (h - n_head_log2) + 1)))
                                   : 1.0f;

        for (int i = 0; i < k_q_tile; ++i) {
            S[i] = 0.0f;
            M[i] = -INFINITY;
        }

        _Float16 * Q_f16  = reinterpret_cast<_Float16 *>(base);
        float *    KQ     = reinterpret_cast<float *>(base + q_bytes);
        float *    mask32 = KQ + k_q_tile * k_kv_tile;
        float *    VKQ32  = mask32 + k_q_tile * k_kv_tile;
        _Float16 * V_f16  = reinterpret_cast<_Float16 *>(VKQ32 + static_cast<size_t>(k_q_tile) * static_cast<size_t>(dv));
        _Float16 * K_f16  = reinterpret_cast<_Float16 *>(reinterpret_cast<char *>(V_f16) + v_bytes);

        rvv_zero_f32(VKQ32, static_cast<int64_t>(k_q_tile) * dv);

        const int64_t ik3 = iq3 / rk3;
        const int64_t ik2 = iq2 / rk2;
        const int64_t iv3 = iq3 / rv3;
        const int64_t iv2 = iq2 / rv2;

        const char * pq = static_cast<const char *>(q->data) + iq1 * q->nb[1] + iq2 * q->nb[2] + iq3 * q->nb[3];
        // K scratch is dead until the KV loop; stage scaled F16 Q there before K8 panel packing.
        rvv_pack_f32_as_scaled_f16(K_f16, static_cast<size_t>(dk) * sizeof(_Float16), pq, q->nb[1], tile_rows, dk,
                                   scale);
        rvv_fill_f16(Q_f16, 0.0f, static_cast<int64_t>(k_q_tile) * dk);
        fa_pack_f16_k8(Q_f16, reinterpret_cast<const char *>(K_f16), static_cast<size_t>(dk) * sizeof(_Float16),
                       tile_rows, static_cast<int>(dk), 16);

        const auto even = __riscv_vsll_vx_u64m1(__riscv_vid_v_u64m1(8), 1, 8);
        const auto odd  = __riscv_vadd_vx_u64m1(even, 1, 8);

        for (int64_t ic = 0; ic < n_kv; ic += k_kv_tile) {
            const int kv_tile = static_cast<int>(std::min<int64_t>(k_kv_tile, n_kv - ic));
            int       active_kv[k_q_tile];
            int       max_active_kv = kv_tile;

            if (mask != nullptr) {
                const ggml_fp16_t * mp_row = reinterpret_cast<const ggml_fp16_t *>(
                    static_cast<const char *>(mask->data) + iq1 * mask->nb[1] + (iq2 % mask->ne[2]) * mask->nb[2] +
                    (iq3 % mask->ne[3]) * mask->nb[3]);
                rvv_pack_scaled_f16_as_f32(mask32, static_cast<size_t>(k_kv_tile) * sizeof(float), mp_row + ic,
                                           mask->nb[1], tile_rows, kv_tile, slope);

                // flagos: L4 vectorized fast path when every row's last column is visible
                if (rvv_last_column_visible(mask32, k_kv_tile, tile_rows, kv_tile)) {
                    std::fill_n(active_kv, tile_rows, kv_tile);
                    max_active_kv = kv_tile;
                } else {
                    max_active_kv = 0;
                    for (int tq = 0; tq < tile_rows; ++tq) {
                        int tk = kv_tile;
                        if (mask32[tq * k_kv_tile + tk - 1] == -INFINITY) {
                            const size_t vl       = __riscv_vsetvl_e32m2(static_cast<size_t>(tk));
                            const auto   values   = __riscv_vle32_v_f32m2(mask32 + tq * k_kv_tile, vl);
                            const auto   valid    = __riscv_vmfne_vf_f32m2_b16(values, -INFINITY, vl);
                            const auto   indices  = __riscv_vadd_vx_u32m2(__riscv_vid_v_u32m2(vl), 1, vl);
                            const auto   selected = __riscv_vmerge_vvm_u32m2(__riscv_vmv_v_x_u32m2(0, vl), indices,
                                                                             valid, vl);
                            const auto   last = __riscv_vredmaxu_vs_u32m2_u32m1(selected, __riscv_vmv_v_x_u32m1(0, 1),
                                                                                vl);
                            tk = static_cast<int>(__riscv_vmv_x_s_u32m1_u32(last));
                        }
                        active_kv[tq] = tk;
                        max_active_kv = std::max(max_active_kv, tk);
                    }
                    if (max_active_kv == 0) {
                        continue;
                    }
                }
            } else {
                std::fill_n(active_kv, tile_rows, kv_tile);
            }

            if (!use_shared_kv && max_active_kv < k_kv_tile) {
                rvv_fill_f16(K_f16, 0.0f, dk * k_kv_tile);
            }
            if (use_shared_kv) {
                const int64_t tile = ik2 * kv_tiles + ic / k_kv_tile;
                spacemit_ime::copy(K_f16, packed_k + static_cast<size_t>(tile) * k_kv_tile * static_cast<size_t>(dk),
                                   static_cast<size_t>(k_kv_tile) * static_cast<size_t>(dk) * sizeof(_Float16));
                for (int r = max_active_kv; r < k_kv_tile; ++r) {
                    for (int64_t d = 0; d < dk; d += 8) {
                        rvv_fill_f16(K_f16 + (r / 32) * 32 * dk + d * 32 + (r % 32) * 8, 0.0f, 8);
                    }
                }
            } else {
                fa_pack_f16_k8(K_f16,
                               static_cast<const char *>(k->data) + ic * k->nb[1] + ik2 * k->nb[2] + ik3 * k->nb[3],
                               k->nb[1], max_active_kv, static_cast<int>(dk), 32);
            }

            for (int tq = 0; tq < tile_rows; tq += 16) {
                for (int tk = 0; tk < max_active_kv; tk += 32) {
                    fa_qk_f16f16f32_m16(static_cast<size_t>(dk), K_f16 + tk * dk, Q_f16 + tq * dk,
                                        KQ + tq * k_kv_tile + tk, static_cast<size_t>(std::min(16, tile_rows - tq)),
                                        static_cast<size_t>(std::min(32, max_active_kv - tk)), k_kv_tile);
                }
            }

            bool skip[k_q_tile] = {};
            fa_update_softmax(KQ, mask32, mask != nullptr, logit_softcap, active_kv, skip, tile_rows, k_kv_tile, dv, M,
                              S, VKQ32);

            bool any_active = false;
            for (int tq = 0; tq < tile_rows; ++tq) {
                if (!skip[tq]) {
                    any_active = true;
                    break;
                }
            }
            if (!any_active) {
                continue;
            }

            // mask32 is dead here and holds the packed F16 probability tile P_ime2.
            auto * P_ime2 = reinterpret_cast<_Float16 *>(mask32);
            std::memset(P_ime2, 0, static_cast<size_t>(k_q_tile * k_kv_tile) * sizeof(_Float16));
            const auto zero = __riscv_vfmv_v_f_f32m2(0.0f, k_kv_tile);
            for (int tq = 0; tq < tile_rows; ++tq) {
                if (skip[tq]) {
                    continue;
                }
                auto *     row    = P_ime2 + (tq / 16) * 16 * k_kv_tile + (tq % 16) * 8;
                const auto p32    = __riscv_vle32_v_f32m2_tu(zero, KQ + tq * k_kv_tile,
                                                             static_cast<size_t>(active_kv[tq]));
                const auto p16    = __riscv_vfncvt_f_f_w_f16m1(p32, k_kv_tile);
                const auto words  = __riscv_vreinterpret_v_u16m1_u64m1(__riscv_vreinterpret_v_f16m1_u16m1(p16));
                const auto packed = __riscv_vcreate_v_u64m1x2(__riscv_vrgather_vv_u64m1(words, even, 8),
                                                              __riscv_vrgather_vv_u64m1(words, odd, 8));
                __riscv_vssseg2e64_v_u64m1x2(reinterpret_cast<unsigned long *>(row),
                                             static_cast<ptrdiff_t>(16 * 8 * sizeof(_Float16)), packed, 8);
            }

            if (use_shared_kv) {
                const int64_t tile = iv2 * kv_tiles + ic / k_kv_tile;
                spacemit_ime::copy(V_f16, packed_v + static_cast<size_t>(tile) * k_kv_tile * static_cast<size_t>(dv),
                                   static_cast<size_t>(k_kv_tile) * static_cast<size_t>(dv) * sizeof(_Float16));
                if (max_active_kv < k_kv_tile) {
                    const auto zero16 = __riscv_vfmv_v_f_f16m1(static_cast<_Float16>(0), 32);
                    for (int64_t d = 0; d < dv; d += 32) {
                        for (int tk = max_active_kv; tk < k_kv_tile; ++tk) {
                            __riscv_vsse16_v_f16m1(V_f16 + d * k_kv_tile + (tk / 8) * 256 + tk % 8,
                                                   static_cast<ptrdiff_t>(8 * sizeof(_Float16)), zero16, 32);
                        }
                    }
                }
            } else {
                fa_pack_v_f16(V_f16,
                              static_cast<const char *>(v->data) + ic * v->nb[1] + iv2 * v->nb[2] + iv3 * v->nb[3],
                              v->nb[1], max_active_kv, static_cast<int>(dv));
            }

            for (int tq = 0; tq < tile_rows; tq += 16) {
                for (int64_t d = 0; d < dv; d += 32) {
                    fa_pv_f16f16f32_m16n32_k64_accumulate(V_f16 + d * k_kv_tile, P_ime2 + tq * k_kv_tile,
                                                          VKQ32 + tq * dv + d,
                                                          static_cast<size_t>(std::min(16, tile_rows - tq)),
                                                          static_cast<size_t>(dv));
                }
            }
        }

        const float * sink    = sinks != nullptr ? static_cast<const float *>(sinks->data) + h : nullptr;
        float *       dst_ptr = reinterpret_cast<float *>(static_cast<char *>(dst->data) +
                                                          (iq3 * ne2 * ne1 + iq2 + iq1 * ne1) * dst->nb[1]);
        fa_store_tile(dst_ptr, dst->nb[1] * static_cast<size_t>(ne1), VKQ32, dv, tile_rows, M, S, sink);

        ir += tile_rows;
    }
}

inline int64_t find_active_kv_rows_rvv(const int32_t * rows, int64_t n_rows, int64_t n_cells) {
    if (n_rows <= 0 || n_cells <= 0) {
        return 0;
    }
    if (n_cells > INT32_MAX) {
        return find_active_kv_rows_scalar(rows, n_rows, n_cells);
    }
    const uint32_t limit = static_cast<uint32_t>(n_cells);
    int64_t        end   = n_rows;
    while (end > 0) {
        const size_t     vl    = __riscv_vsetvl_e32m4(static_cast<size_t>(end));
        const int64_t    base  = end - static_cast<int64_t>(vl);
        const vint32m4_t v     = __riscv_vle32_v_i32m4(rows + base, vl);
        const vbool8_t   valid = __riscv_vmsltu_vx_u32m4_b8(__riscv_vreinterpret_v_i32m4_u32m4(v), limit, vl);
        if (__riscv_vfirst_m_b8(valid, vl) >= 0) {
            const vuint32m4_t idx  = __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(vl), 1, vl);
            const vuint32m4_t sel  = __riscv_vmerge_vvm_u32m4(__riscv_vmv_v_x_u32m4(0, vl), idx, valid, vl);
            const vuint32m1_t last = __riscv_vredmaxu_vs_u32m4_u32m1(sel, __riscv_vmv_v_x_u32m1(0, 1), vl);
            return base + static_cast<int64_t>(__riscv_vmv_x_s_u32m1_u32(last));
        }
        end = base;
    }
    return 0;
}

inline uint64_t rvv_mask64_from_b16(vbool16_t m, size_t vl) {
    uint64_t bits = 0;
    __riscv_vsm_v_b16(reinterpret_cast<uint8_t *>(&bits), m, vl);
    if (vl < 64) {
        bits &= (uint64_t(1) << vl) - 1;
    }
    return bits;
}

// High-throughput ping-pong KV gather staging into TCM.
// Coalesces contiguous runs when row_stride == elem_bytes; otherwise uses 4-way unrolled RVV gather
// with zicbop prefetching for hot head sizes (512B/256B/128B at VLEN 1024) and single-vector zeroing
// for masked slots.
inline void stage_kv_runs(void * dst_buf, size_t dst_stride, const char * head_base, size_t row_stride,
                          const int32_t * tile_rows_idx, int max_active_kv, uint64_t col_mask, size_t elem_bytes) {
    uint8_t * dst = static_cast<uint8_t *>(dst_buf);

    if (row_stride == elem_bytes && dst_stride == elem_bytes) {
        int j = 0;
        while (j < max_active_kv) {
            if (((col_mask >> j) & 1u) == 0) {
                int j1 = j + 1;
                while (j1 < max_active_kv && ((col_mask >> j1) & 1u) == 0) {
                    ++j1;
                }
                rvv_fill_f16(reinterpret_cast<_Float16 *>(dst + static_cast<size_t>(j) * elem_bytes), 0.0f,
                             static_cast<int64_t>(j1 - j) * static_cast<int64_t>(elem_bytes / sizeof(_Float16)));
                j = j1;
            } else {
                const int32_t r0 = tile_rows_idx[j];
                int           j1 = j + 1;
                while (j1 < max_active_kv && ((col_mask >> j1) & 1u) != 0 && tile_rows_idx[j1] == r0 + (j1 - j)) {
                    ++j1;
                }
                const size_t nbytes = static_cast<size_t>(j1 - j) * elem_bytes;
                uint8_t *    d_ptr  = dst + static_cast<size_t>(j) * elem_bytes;
                const char * s_ptr  = head_base + static_cast<size_t>(r0) * row_stride;
                if (nbytes <= 1024) {
                    const size_t vl = __riscv_vsetvl_e8m8(nbytes);
                    __riscv_vse8_v_u8m8(d_ptr, __riscv_vle8_v_u8m8(reinterpret_cast<const uint8_t *>(s_ptr), vl), vl);
                } else {
                    spacemit_ime::copy(d_ptr, s_ptr, nbytes);
                }
                j = j1;
            }
        }
        return;
    }

    if (elem_bytes == 512) {
        int j = 0;
        // 8-way e8m4 unroll fills the 32-register RVV file (4096 B in flight) without software prefetches,
        // which regressed K3 R2 latency by 4-9% in measured --bench-qsa sweeps.
        while (j + 8 <= max_active_kv && ((col_mask >> j) & 0xFFu) == 0xFFu) {
            const auto r0 = __riscv_vle8_v_u8m4(
                reinterpret_cast<const uint8_t *>(head_base + static_cast<size_t>(tile_rows_idx[j + 0]) * row_stride),
                512);
            const auto r1 = __riscv_vle8_v_u8m4(
                reinterpret_cast<const uint8_t *>(head_base + static_cast<size_t>(tile_rows_idx[j + 1]) * row_stride),
                512);
            const auto r2 = __riscv_vle8_v_u8m4(
                reinterpret_cast<const uint8_t *>(head_base + static_cast<size_t>(tile_rows_idx[j + 2]) * row_stride),
                512);
            const auto r3 = __riscv_vle8_v_u8m4(
                reinterpret_cast<const uint8_t *>(head_base + static_cast<size_t>(tile_rows_idx[j + 3]) * row_stride),
                512);
            const auto r4 = __riscv_vle8_v_u8m4(
                reinterpret_cast<const uint8_t *>(head_base + static_cast<size_t>(tile_rows_idx[j + 4]) * row_stride),
                512);
            const auto r5 = __riscv_vle8_v_u8m4(
                reinterpret_cast<const uint8_t *>(head_base + static_cast<size_t>(tile_rows_idx[j + 5]) * row_stride),
                512);
            const auto r6 = __riscv_vle8_v_u8m4(
                reinterpret_cast<const uint8_t *>(head_base + static_cast<size_t>(tile_rows_idx[j + 6]) * row_stride),
                512);
            const auto r7 = __riscv_vle8_v_u8m4(
                reinterpret_cast<const uint8_t *>(head_base + static_cast<size_t>(tile_rows_idx[j + 7]) * row_stride),
                512);
            __riscv_vse8_v_u8m4(dst + static_cast<size_t>(j + 0) * dst_stride, r0, 512);
            __riscv_vse8_v_u8m4(dst + static_cast<size_t>(j + 1) * dst_stride, r1, 512);
            __riscv_vse8_v_u8m4(dst + static_cast<size_t>(j + 2) * dst_stride, r2, 512);
            __riscv_vse8_v_u8m4(dst + static_cast<size_t>(j + 3) * dst_stride, r3, 512);
            __riscv_vse8_v_u8m4(dst + static_cast<size_t>(j + 4) * dst_stride, r4, 512);
            __riscv_vse8_v_u8m4(dst + static_cast<size_t>(j + 5) * dst_stride, r5, 512);
            __riscv_vse8_v_u8m4(dst + static_cast<size_t>(j + 6) * dst_stride, r6, 512);
            __riscv_vse8_v_u8m4(dst + static_cast<size_t>(j + 7) * dst_stride, r7, 512);
            j += 8;
        }
        while (j < max_active_kv) {
            if (j + 4 <= max_active_kv && ((col_mask >> j) & 0xFu) == 0xFu) {
                const auto r0 = __riscv_vle8_v_u8m4(
                    reinterpret_cast<const uint8_t *>(head_base + static_cast<size_t>(tile_rows_idx[j + 0]) * row_stride),
                    512);
                const auto r1 = __riscv_vle8_v_u8m4(
                    reinterpret_cast<const uint8_t *>(head_base + static_cast<size_t>(tile_rows_idx[j + 1]) * row_stride),
                    512);
                const auto r2 = __riscv_vle8_v_u8m4(
                    reinterpret_cast<const uint8_t *>(head_base + static_cast<size_t>(tile_rows_idx[j + 2]) * row_stride),
                    512);
                const auto r3 = __riscv_vle8_v_u8m4(
                    reinterpret_cast<const uint8_t *>(head_base + static_cast<size_t>(tile_rows_idx[j + 3]) * row_stride),
                    512);
                __riscv_vse8_v_u8m4(dst + static_cast<size_t>(j + 0) * dst_stride, r0, 512);
                __riscv_vse8_v_u8m4(dst + static_cast<size_t>(j + 1) * dst_stride, r1, 512);
                __riscv_vse8_v_u8m4(dst + static_cast<size_t>(j + 2) * dst_stride, r2, 512);
                __riscv_vse8_v_u8m4(dst + static_cast<size_t>(j + 3) * dst_stride, r3, 512);
                j += 4;
            } else if (((col_mask >> j) & 1u) == 0) {
                __riscv_vse8_v_u8m4(dst + static_cast<size_t>(j) * dst_stride, __riscv_vmv_v_x_u8m4(0, 512), 512);
                ++j;
            } else {
                const auto r0 = __riscv_vle8_v_u8m4(
                    reinterpret_cast<const uint8_t *>(head_base + static_cast<size_t>(tile_rows_idx[j]) * row_stride),
                    512);
                __riscv_vse8_v_u8m4(dst + static_cast<size_t>(j) * dst_stride, r0, 512);
                ++j;
            }
        }
        return;
    }

    if (elem_bytes == 256) {
        const vuint8m2_t z = __riscv_vmv_v_x_u8m2(0, 256);
        int              j = 0;
        while (j < max_active_kv) {
            if (j + 4 <= max_active_kv && ((col_mask >> j) & 0xFu) == 0xFu) {
                if (j + 4 < max_active_kv && ((col_mask >> (j + 4)) & 1u) != 0) {
                    __builtin_prefetch(head_base + static_cast<size_t>(tile_rows_idx[j + 4]) * row_stride, 0, 1);
                }
                if (j + 5 < max_active_kv && ((col_mask >> (j + 5)) & 1u) != 0) {
                    __builtin_prefetch(head_base + static_cast<size_t>(tile_rows_idx[j + 5]) * row_stride, 0, 1);
                }
                if (j + 6 < max_active_kv && ((col_mask >> (j + 6)) & 1u) != 0) {
                    __builtin_prefetch(head_base + static_cast<size_t>(tile_rows_idx[j + 6]) * row_stride, 0, 1);
                }
                if (j + 7 < max_active_kv && ((col_mask >> (j + 7)) & 1u) != 0) {
                    __builtin_prefetch(head_base + static_cast<size_t>(tile_rows_idx[j + 7]) * row_stride, 0, 1);
                }
                const auto r0 = __riscv_vle8_v_u8m2(
                    reinterpret_cast<const uint8_t *>(head_base + static_cast<size_t>(tile_rows_idx[j + 0]) * row_stride),
                    256);
                const auto r1 = __riscv_vle8_v_u8m2(
                    reinterpret_cast<const uint8_t *>(head_base + static_cast<size_t>(tile_rows_idx[j + 1]) * row_stride),
                    256);
                const auto r2 = __riscv_vle8_v_u8m2(
                    reinterpret_cast<const uint8_t *>(head_base + static_cast<size_t>(tile_rows_idx[j + 2]) * row_stride),
                    256);
                const auto r3 = __riscv_vle8_v_u8m2(
                    reinterpret_cast<const uint8_t *>(head_base + static_cast<size_t>(tile_rows_idx[j + 3]) * row_stride),
                    256);
                __riscv_vse8_v_u8m2(dst + static_cast<size_t>(j + 0) * 256, r0, 256);
                __riscv_vse8_v_u8m2(dst + static_cast<size_t>(j + 1) * 256, r1, 256);
                __riscv_vse8_v_u8m2(dst + static_cast<size_t>(j + 2) * 256, r2, 256);
                __riscv_vse8_v_u8m2(dst + static_cast<size_t>(j + 3) * 256, r3, 256);
                j += 4;
            } else if (((col_mask >> j) & 1u) == 0) {
                __riscv_vse8_v_u8m2(dst + static_cast<size_t>(j) * 256, z, 256);
                ++j;
            } else {
                if (j + 4 < max_active_kv && ((col_mask >> (j + 4)) & 1u) != 0) {
                    __builtin_prefetch(head_base + static_cast<size_t>(tile_rows_idx[j + 4]) * row_stride, 0, 1);
                }
                const auto r0 = __riscv_vle8_v_u8m2(
                    reinterpret_cast<const uint8_t *>(head_base + static_cast<size_t>(tile_rows_idx[j]) * row_stride),
                    256);
                __riscv_vse8_v_u8m2(dst + static_cast<size_t>(j) * 256, r0, 256);
                ++j;
            }
        }
        return;
    }

    if (elem_bytes == 128) {
        const vuint8m1_t z = __riscv_vmv_v_x_u8m1(0, 128);
        int              j = 0;
        while (j < max_active_kv) {
            if (j + 4 <= max_active_kv && ((col_mask >> j) & 0xFu) == 0xFu) {
                if (j + 4 < max_active_kv && ((col_mask >> (j + 4)) & 1u) != 0) {
                    __builtin_prefetch(head_base + static_cast<size_t>(tile_rows_idx[j + 4]) * row_stride, 0, 1);
                }
                if (j + 5 < max_active_kv && ((col_mask >> (j + 5)) & 1u) != 0) {
                    __builtin_prefetch(head_base + static_cast<size_t>(tile_rows_idx[j + 5]) * row_stride, 0, 1);
                }
                if (j + 6 < max_active_kv && ((col_mask >> (j + 6)) & 1u) != 0) {
                    __builtin_prefetch(head_base + static_cast<size_t>(tile_rows_idx[j + 6]) * row_stride, 0, 1);
                }
                if (j + 7 < max_active_kv && ((col_mask >> (j + 7)) & 1u) != 0) {
                    __builtin_prefetch(head_base + static_cast<size_t>(tile_rows_idx[j + 7]) * row_stride, 0, 1);
                }
                const auto r0 = __riscv_vle8_v_u8m1(
                    reinterpret_cast<const uint8_t *>(head_base + static_cast<size_t>(tile_rows_idx[j + 0]) * row_stride),
                    128);
                const auto r1 = __riscv_vle8_v_u8m1(
                    reinterpret_cast<const uint8_t *>(head_base + static_cast<size_t>(tile_rows_idx[j + 1]) * row_stride),
                    128);
                const auto r2 = __riscv_vle8_v_u8m1(
                    reinterpret_cast<const uint8_t *>(head_base + static_cast<size_t>(tile_rows_idx[j + 2]) * row_stride),
                    128);
                const auto r3 = __riscv_vle8_v_u8m1(
                    reinterpret_cast<const uint8_t *>(head_base + static_cast<size_t>(tile_rows_idx[j + 3]) * row_stride),
                    128);
                __riscv_vse8_v_u8m1(dst + static_cast<size_t>(j + 0) * 128, r0, 128);
                __riscv_vse8_v_u8m1(dst + static_cast<size_t>(j + 1) * 128, r1, 128);
                __riscv_vse8_v_u8m1(dst + static_cast<size_t>(j + 2) * 128, r2, 128);
                __riscv_vse8_v_u8m1(dst + static_cast<size_t>(j + 3) * 128, r3, 128);
                j += 4;
            } else if (((col_mask >> j) & 1u) == 0) {
                __riscv_vse8_v_u8m1(dst + static_cast<size_t>(j) * 128, z, 128);
                ++j;
            } else {
                if (j + 4 < max_active_kv && ((col_mask >> (j + 4)) & 1u) != 0) {
                    __builtin_prefetch(head_base + static_cast<size_t>(tile_rows_idx[j + 4]) * row_stride, 0, 1);
                }
                const auto r0 = __riscv_vle8_v_u8m1(
                    reinterpret_cast<const uint8_t *>(head_base + static_cast<size_t>(tile_rows_idx[j]) * row_stride),
                    128);
                __riscv_vse8_v_u8m1(dst + static_cast<size_t>(j) * 128, r0, 128);
                ++j;
            }
        }
        return;
    }

    for (int j = 0; j < max_active_kv; ++j) {
        uint8_t * d_row = dst + static_cast<size_t>(j) * dst_stride;
        if (((col_mask >> j) & 1u) == 0) {
            size_t rem = elem_bytes;
            while (rem > 0) {
                const size_t vl = __riscv_vsetvl_e8m4(rem);
                __riscv_vse8_v_u8m4(d_row, __riscv_vmv_v_x_u8m4(0, vl), vl);
                d_row += vl;
                rem -= vl;
            }
        } else {
            if (j + 4 < max_active_kv && ((col_mask >> (j + 4)) & 1u) != 0) {
                __builtin_prefetch(head_base + static_cast<size_t>(tile_rows_idx[j + 4]) * row_stride, 0, 1);
            }
            const uint8_t * s_row =
                reinterpret_cast<const uint8_t *>(head_base + static_cast<size_t>(tile_rows_idx[j]) * row_stride);
            size_t rem = elem_bytes;
            while (rem > 0) {
                const size_t vl = __riscv_vsetvl_e8m4(rem);
                __riscv_vse8_v_u8m4(d_row, __riscv_vle8_v_u8m4(s_row, vl), vl);
                d_row += vl;
                s_row += vl;
                rem -= vl;
            }
        }
    }
}

inline void fa_store_tile_gqa(const ggml_tensor * dst, int64_t iq3, int64_t kvh, int64_t rk2, int64_t g0,
                              int tile_rows, const float * VKQ32, int64_t dv, const float * M, const float * S,
                              const float * sinks) {
    const int64_t ne1 = dst->ne[1];
    const int64_t ne2 = dst->ne[2];
    for (int tq = 0; tq < tile_rows; ++tq) {
        const int64_t g   = g0 + tq;
        const int64_t iq1 = g / rk2;
        const int64_t iq2 = kvh * rk2 + (g % rk2);

        float scale_out;
        if (M[tq] == -INFINITY) {
            scale_out = 0.0f;
        } else if (sinks != nullptr) {
            const float s  = sinks[iq2];
            float       ms = 1.0f;
            float       vs = 1.0f;
            if (s > M[tq]) {
                ms = expf(M[tq] - s);
            } else {
                vs = expf(s - M[tq]);
            }
            const float s_temp = S[tq] * ms + vs;
            scale_out          = s_temp == 0.0f ? 0.0f : ms / s_temp;
        } else {
            scale_out = S[tq] == 0.0f ? 0.0f : 1.0f / S[tq];
        }

        const float * src_ptr = VKQ32 + static_cast<size_t>(tq) * static_cast<size_t>(dv);
        float *       dst_ptr = reinterpret_cast<float *>(
            static_cast<char *>(dst->data) + ((iq3 * ne2 + iq1) * ne1 + iq2) * dst->nb[1]);
        int64_t remaining = dv;
        while (remaining > 0) {
            const size_t vl  = __riscv_vsetvl_e32m4(static_cast<size_t>(remaining));
            vfloat32m4_t v32 = __riscv_vle32_v_f32m4(src_ptr, vl);
            v32              = __riscv_vfmul_vf_f32m4(v32, scale_out, vl);
            __riscv_vse32_v_f32m4(dst_ptr, v32, vl);
            src_ptr += vl;
            dst_ptr += vl;
            remaining -= static_cast<int64_t>(vl);
        }
    }
}

// Pack row-major F16 V rows (rows must be a multiple of 8, dv a multiple of 32) into IME2
// [dv/32][k_kv_tile/8][32][8] panels using u16->u32 pairwise interleaving + vsseg4e32 instead of vsseg8e16.
// Caller pads rows [max_active_kv, rows) with zeros in src_data before calling.
inline void fa_pack_v_f16_kv_rows(_Float16 * dst, const char * src_data, size_t stride, int rows, int dv) {
    GGML_ASSERT(rows % 8 == 0 && dv % 32 == 0);
    for (int tk = 0; tk < rows; tk += 8) {
        const auto * r0 = reinterpret_cast<const uint16_t *>(src_data + static_cast<size_t>(tk + 0) * stride);
        const auto * r1 = reinterpret_cast<const uint16_t *>(src_data + static_cast<size_t>(tk + 1) * stride);
        const auto * r2 = reinterpret_cast<const uint16_t *>(src_data + static_cast<size_t>(tk + 2) * stride);
        const auto * r3 = reinterpret_cast<const uint16_t *>(src_data + static_cast<size_t>(tk + 3) * stride);
        const auto * r4 = reinterpret_cast<const uint16_t *>(src_data + static_cast<size_t>(tk + 4) * stride);
        const auto * r5 = reinterpret_cast<const uint16_t *>(src_data + static_cast<size_t>(tk + 5) * stride);
        const auto * r6 = reinterpret_cast<const uint16_t *>(src_data + static_cast<size_t>(tk + 6) * stride);
        const auto * r7 = reinterpret_cast<const uint16_t *>(src_data + static_cast<size_t>(tk + 7) * stride);
        for (int d = 0; d < dv; d += 32) {
            const auto p01 = __riscv_vor_vv_u32m1(
                __riscv_vwcvtu_x_x_v_u32m1(__riscv_vle16_v_u16mf2(r0 + d, 32), 32),
                __riscv_vsll_vx_u32m1(__riscv_vwcvtu_x_x_v_u32m1(__riscv_vle16_v_u16mf2(r1 + d, 32), 32), 16, 32), 32);
            const auto p23 = __riscv_vor_vv_u32m1(
                __riscv_vwcvtu_x_x_v_u32m1(__riscv_vle16_v_u16mf2(r2 + d, 32), 32),
                __riscv_vsll_vx_u32m1(__riscv_vwcvtu_x_x_v_u32m1(__riscv_vle16_v_u16mf2(r3 + d, 32), 32), 16, 32), 32);
            const auto p45 = __riscv_vor_vv_u32m1(
                __riscv_vwcvtu_x_x_v_u32m1(__riscv_vle16_v_u16mf2(r4 + d, 32), 32),
                __riscv_vsll_vx_u32m1(__riscv_vwcvtu_x_x_v_u32m1(__riscv_vle16_v_u16mf2(r5 + d, 32), 32), 16, 32), 32);
            const auto p67 = __riscv_vor_vv_u32m1(
                __riscv_vwcvtu_x_x_v_u32m1(__riscv_vle16_v_u16mf2(r6 + d, 32), 32),
                __riscv_vsll_vx_u32m1(__riscv_vwcvtu_x_x_v_u32m1(__riscv_vle16_v_u16mf2(r7 + d, 32), 32), 16, 32), 32);
            __riscv_vsseg4e32_v_u32m1x4(reinterpret_cast<uint32_t *>(dst + (d / 32) * 32 * k_kv_tile + tk * 32),
                                        __riscv_vcreate_v_u32m1x4(p01, p23, p45, p67), 32);
        }
    }
}

void forward_tiled_kv_rows_ime2(const ggml_tensor * dst, int64_t ith, int64_t nth, void * tcm, size_t tcm_size) {
    const ggml_tensor * q       = dst->src[0];
    const ggml_tensor * k       = dst->src[1];
    const ggml_tensor * v       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];

    GGML_ASSERT(kv_rows != nullptr);
    GGML_ASSERT(k->ne[2] == v->ne[2] && k->ne[3] == 1 && v->ne[3] == 1);

    const int64_t dk       = k->ne[0];
    const int64_t dv       = v->ne[0];
    const int64_t n_cells  = k->ne[1];
    const int64_t n_kvh    = k->ne[2];
    const int64_t n_rows   = kv_rows->ne[0];
    const int64_t neq1     = q->ne[1];
    const int64_t neq2     = q->ne[2];
    const int64_t n_slices = q->ne[3];
    const int64_t ne1      = dst->ne[1];
    const int64_t ne2      = dst->ne[2];

    GGML_ASSERT(supported_shape(dk, dv));
    GGML_ASSERT(__riscv_vlenb() == 128);
    GGML_ASSERT(tcm != nullptr && reinterpret_cast<uintptr_t>(tcm) % alignof(float) == 0 &&
                tcm_size >= kv_rows_scratch_bytes(dk, dv));

    const int64_t rk2      = neq2 / n_kvh;
    const int64_t M_rows   = neq1 * rk2;
    const int64_t n_qtiles = (M_rows + k_q_tile - 1) / k_q_tile;
    const int64_t n_units  = n_slices * n_kvh * n_qtiles;

    float       scale         = ggml_get_op_params_f32(dst, 0);
    const float max_bias      = ggml_get_op_params_f32(dst, 1);
    const float logit_softcap = ggml_get_op_params_f32(dst, 2);
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const uint32_t n_head_log2 = 1u << static_cast<uint32_t>(floor(log2(static_cast<double>(neq2))));
    const float    m0          = powf(2.0f, -max_bias / static_cast<float>(n_head_log2));
    const float    m1          = powf(2.0f, -(max_bias / 2.0f) / static_cast<float>(n_head_log2));

    const size_t k_row_bytes    = static_cast<size_t>(dk) * sizeof(_Float16);
    const size_t v_row_bytes    = static_cast<size_t>(dv) * sizeof(_Float16);
    // Pad 512-byte staged TCM rows to 576 bytes to avoid power-of-2 stride bank aliasing in vlsseg2e64 / pack reads.
    const size_t k_stage_stride = (k_row_bytes == 512 && k->nb[1] != k_row_bytes) ? 576 : k_row_bytes;
    const size_t v_stage_stride = (v_row_bytes == 512 && v->nb[1] != v_row_bytes) ? 576 : v_row_bytes;
    const size_t q_bytes        = static_cast<size_t>(k_q_tile) * k_row_bytes;
    const size_t kv_slot        = static_cast<size_t>(k_kv_tile) *
                           (static_cast<size_t>(std::max(dk, dv)) * sizeof(_Float16) +
                            (std::max(dk, dv) == 256 ? 64 : 0));
    char *       base    = static_cast<char *>(tcm);

    _Float16 * Q_f16  = reinterpret_cast<_Float16 *>(base);
    float *    KQ     = reinterpret_cast<float *>(base + q_bytes);
    float *    mask32 = KQ + k_q_tile * k_kv_tile;
    float *    VKQ32  = mask32 + k_q_tile * k_kv_tile;
    _Float16 * V_f16  = reinterpret_cast<_Float16 *>(VKQ32 + static_cast<size_t>(k_q_tile) * static_cast<size_t>(dv));
    _Float16 * K_f16  = reinterpret_cast<_Float16 *>(reinterpret_cast<char *>(V_f16) + kv_slot);

    using rvv_u64_t = unsigned long;
    static_assert(sizeof(rvv_u64_t) == sizeof(uint64_t), "RVV e64 expects 64-bit unsigned long");
    const auto even = __riscv_vsll_vx_u64m1(__riscv_vid_v_u64m1(8), 1, 8);
    const auto odd  = __riscv_vadd_vx_u64m1(even, 1, 8);

    float   sm_buf[k_q_tile * 2];
    float * S = sm_buf;
    float * M = sm_buf + k_q_tile;
    float   row_slopes[k_q_tile];

    const bool broadcast_mask = mask != nullptr && mask->ne[2] == 1 && max_bias == 0.0f;

    for (int64_t u = ith; u < n_units; u += nth) {
        const int64_t iq3       = u / (n_kvh * n_qtiles);
        const int64_t kvh       = (u / n_qtiles) % n_kvh;
        const int64_t qt        = u % n_qtiles;
        const int64_t g0        = qt * k_q_tile;
        const int     tile_rows = static_cast<int>(std::min<int64_t>(k_q_tile, M_rows - g0));
        GGML_ASSERT(tile_rows > 0);

        const int32_t * rows = reinterpret_cast<const int32_t *>(
            static_cast<const char *>(kv_rows->data) + iq3 * kv_rows->nb[1]);
        const int64_t active_n = find_active_kv_rows_rvv(rows, n_rows, n_cells);

        if (active_n == 0) {
            for (int tq = 0; tq < tile_rows; ++tq) {
                const int64_t g   = g0 + tq;
                const int64_t iq1 = g / rk2;
                const int64_t iq2 = kvh * rk2 + (g % rk2);
                float *       out = reinterpret_cast<float *>(
                    static_cast<char *>(dst->data) + ((iq3 * ne2 + iq1) * ne1 + iq2) * dst->nb[1]);
                rvv_zero_f32(out, dv);
            }
            continue;
        }

        for (int i = 0; i < tile_rows; ++i) {
            S[i] = 0.0f;
            M[i] = -INFINITY;
        }
        rvv_zero_f32(VKQ32, static_cast<int64_t>(tile_rows) * dv);

        // Stage scaled F16 Q rows into K_f16 (dead before KV loop), then pack into Q_f16.
        for (int tq = 0; tq < tile_rows;) {
            const int64_t g0_row = g0 + tq;
            const int64_t iq1    = g0_row / rk2;
            const int64_t iq2_0  = kvh * rk2 + (g0_row % rk2);
            int           tq_end = tq + 1;
            while (tq_end < tile_rows && (g0 + tq_end) / rk2 == iq1) {
                ++tq_end;
            }
            if (!broadcast_mask && mask != nullptr) {
                for (int r = tq; r < tq_end; ++r) {
                    row_slopes[r] = alibi_slope(kvh * rk2 + ((g0 + r) % rk2), max_bias, n_head_log2, m0, m1);
                }
            }
            const char * pq = static_cast<const char *>(q->data) + iq1 * q->nb[1] + iq2_0 * q->nb[2] + iq3 * q->nb[3];
            rvv_pack_f32_as_scaled_f16(K_f16 + static_cast<size_t>(tq) * static_cast<size_t>(dk),
                                       static_cast<size_t>(dk) * sizeof(_Float16), pq, q->nb[2], tq_end - tq, dk,
                                       scale);
            tq = tq_end;
        }
        const int panel_rows = (tile_rows <= 8) ? 8 : 16;
        const int q_padded   = ((tile_rows + panel_rows - 1) / panel_rows) * panel_rows;
        if (tile_rows < q_padded) {
            rvv_fill_f16(Q_f16, 0.0f, static_cast<int64_t>(q_padded) * dk);
        }
        fa_pack_f16_k8(Q_f16, reinterpret_cast<const char *>(K_f16), static_cast<size_t>(dk) * sizeof(_Float16),
                       tile_rows, static_cast<int>(dk), panel_rows);

        const char * k_head_base = static_cast<const char *>(k->data) + kvh * k->nb[2];
        const char * v_head_base = static_cast<const char *>(v->data) + kvh * v->nb[2];

        for (int64_t ic = 0; ic < active_n; ic += k_kv_tile) {
            const int       kv_tile       = static_cast<int>(std::min<int64_t>(k_kv_tile, active_n - ic));
            const int32_t * tile_rows_idx = rows + ic;

            const size_t     vl_kv   = __riscv_vsetvl_e32m2(static_cast<size_t>(kv_tile));
            const vint32m2_t ridx    = __riscv_vle32_v_i32m2(tile_rows_idx, vl_kv);
            const vbool16_t  row_bad = (n_cells <= INT32_MAX)
                                           ? __riscv_vmsgeu_vx_u32m2_b16(__riscv_vreinterpret_v_i32m2_u32m2(ridx),
                                                                         static_cast<uint32_t>(n_cells), vl_kv)
                                           : __riscv_vmslt_vx_i32m2_b16(ridx, 0, vl_kv);

            int      active_kv[k_q_tile];
            uint64_t col_mask      = 0;
            bool     tile_has_mask = mask != nullptr;

            if (broadcast_mask) {
                int tq = 0;
                while (tq < tile_rows) {
                    const int64_t iq1    = (g0 + tq) / rk2;
                    int           tq_end = tq + 1;
                    while (tq_end < tile_rows && (g0 + tq_end) / rk2 == iq1) {
                        ++tq_end;
                    }
                    const _Float16 * mp = reinterpret_cast<const _Float16 *>(
                        static_cast<const char *>(mask->data) + iq1 * mask->nb[1] + (iq3 % mask->ne[3]) * mask->nb[3]);
                    // kv_tile <= 64 fits in one e16m1 -> e32m2 pair at VLEN 1024; filter in registers without a TCM reload.
                    vfloat32m2_t    mv       = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(mp + ic, vl_kv), vl_kv);
                    mv                       = __riscv_vfmerge_vfm_f32m2(mv, -INFINITY, row_bad, vl_kv);
                    const vbool16_t vis      = __riscv_vmfne_vf_f32m2_b16(mv, -INFINITY, vl_kv);
                    const uint64_t  row_bits = rvv_mask64_from_b16(vis, vl_kv);
                    const int       row_act  = (row_bits == 0) ? 0 : (64 - __builtin_clzll(row_bits));
                    col_mask |= row_bits;
                    for (int r = tq; r < tq_end; ++r) {
                        active_kv[r] = row_act;
                    }
                    if (row_bits != 0) {
                        for (int r = tq; r < tq_end; ++r) {
                            __riscv_vse32_v_f32m2(mask32 + r * k_kv_tile, mv, vl_kv);
                        }
                    }
                    tq = tq_end;
                }
            } else if (mask != nullptr) {
                for (int tq = 0; tq < tile_rows; ++tq) {
                    const int64_t    g   = g0 + tq;
                    const int64_t    iq1 = g / rk2;
                    const int64_t    iq2 = kvh * rk2 + (g % rk2);
                    const _Float16 * mp  = reinterpret_cast<const _Float16 *>(
                        static_cast<const char *>(mask->data) + iq1 * mask->nb[1] + (iq2 % mask->ne[2]) * mask->nb[2] +
                        (iq3 % mask->ne[3]) * mask->nb[3]);
                    vfloat32m2_t mv = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(mp + ic, vl_kv), vl_kv);
                    if (row_slopes[tq] != 1.0f) {
                        mv = __riscv_vfmul_vf_f32m2(mv, row_slopes[tq], vl_kv);
                    }
                    mv                       = __riscv_vfmerge_vfm_f32m2(mv, -INFINITY, row_bad, vl_kv);
                    const vbool16_t vis      = __riscv_vmfne_vf_f32m2_b16(mv, -INFINITY, vl_kv);
                    const uint64_t  row_bits = rvv_mask64_from_b16(vis, vl_kv);
                    active_kv[tq]            = (row_bits == 0) ? 0 : (64 - __builtin_clzll(row_bits));
                    col_mask |= row_bits;
                    if (row_bits != 0) {
                        __riscv_vse32_v_f32m2(mask32 + tq * k_kv_tile, mv, vl_kv);
                    }
                }
            } else {
                const vbool16_t row_ok     = __riscv_vmnot_m_b16(row_bad, vl_kv);
                const uint64_t  valid_bits = rvv_mask64_from_b16(row_ok, vl_kv);
                if (valid_bits == 0) {
                    continue;
                }
                col_mask              = valid_bits;
                const int      act    = 64 - __builtin_clzll(col_mask);
                const uint64_t prefix = (act == 64) ? ~uint64_t(0) : ((uint64_t(1) << act) - 1);
                std::fill_n(active_kv, tile_rows, act);
                if ((valid_bits & prefix) != prefix) {
                    tile_has_mask      = true;
                    const auto mv      = __riscv_vfmerge_vfm_f32m2(__riscv_vfmv_v_f_f32m2(0.0f, vl_kv), -INFINITY,
                                                                   row_bad, vl_kv);
                    for (int tq = 0; tq < tile_rows; ++tq) {
                        __riscv_vse32_v_f32m2(mask32 + tq * k_kv_tile, mv, vl_kv);
                    }
                }
            }

            if (col_mask == 0) {
                continue;
            }
            const int max_active_kv = 64 - __builtin_clzll(col_mask);

            // Ping-pong stage K into dead V_f16 slot, then pack into K_f16.
            stage_kv_runs(V_f16, k_stage_stride, k_head_base, k->nb[1], tile_rows_idx, max_active_kv, col_mask,
                          k_row_bytes);
            if (max_active_kv % 32 != 0) {
                rvv_fill_f16(K_f16 + static_cast<size_t>(max_active_kv / 32) * 32 * static_cast<size_t>(dk), 0.0f,
                             static_cast<int64_t>(32) * dk);
            }
            fa_pack_f16_k8(K_f16, reinterpret_cast<const char *>(V_f16), k_stage_stride, max_active_kv,
                           static_cast<int>(dk), 32);

            if (tile_rows <= 8) {
                for (int tk = 0; tk < max_active_kv; tk += 32) {
                    fa_qk_f16f16f32_m8n32_impl(static_cast<size_t>(dk), K_f16 + tk * dk, Q_f16, KQ + tk, k_kv_tile);
                }
            } else {
                for (int tq = 0; tq < tile_rows; tq += 16) {
                    for (int tk = 0; tk < max_active_kv; tk += 32) {
                        fa_qk_f16f16f32_m16(static_cast<size_t>(dk), K_f16 + tk * dk, Q_f16 + tq * dk,
                                            KQ + tq * k_kv_tile + tk, static_cast<size_t>(std::min(16, tile_rows - tq)),
                                            static_cast<size_t>(std::min(32, max_active_kv - tk)), k_kv_tile);
                    }
                }
            }

            bool skip[k_q_tile] = {};
            fa_update_softmax(KQ, mask32, tile_has_mask, logit_softcap, active_kv, skip, tile_rows, k_kv_tile, dv, M, S,
                              VKQ32);

            bool any_active = false;
            bool any_skip   = false;
            for (int tq = 0; tq < tile_rows; ++tq) {
                if (skip[tq]) {
                    any_skip = true;
                } else {
                    any_active = true;
                }
            }
            if (!any_active) {
                continue;
            }

            // mask32 is dead here and holds packed F16 probabilities P_ime2.
            // When tile_rows fills p_padded and no row is skipped, every row overwrites all 64 columns below.
            auto *    P_ime2   = reinterpret_cast<_Float16 *>(mask32);
            const int p_padded = ((tile_rows + 15) / 16) * 16;
            if (tile_rows < p_padded || any_skip) {
                rvv_fill_f16(P_ime2, 0.0f, static_cast<int64_t>(p_padded) * k_kv_tile);
            }
            const auto zero = __riscv_vfmv_v_f_f32m2(0.0f, k_kv_tile);
            for (int tq = 0; tq < tile_rows; ++tq) {
                if (skip[tq]) {
                    continue;
                }
                auto *     row    = P_ime2 + (tq / 16) * 16 * k_kv_tile + (tq % 16) * 8;
                const auto p32    = __riscv_vle32_v_f32m2_tu(zero, KQ + tq * k_kv_tile,
                                                             static_cast<size_t>(active_kv[tq]));
                const auto p16    = __riscv_vfncvt_f_f_w_f16m1(p32, k_kv_tile);
                const auto words  = __riscv_vreinterpret_v_u16m1_u64m1(__riscv_vreinterpret_v_f16m1_u16m1(p16));
                const auto packed = __riscv_vcreate_v_u64m1x2(__riscv_vrgather_vv_u64m1(words, even, 8),
                                                              __riscv_vrgather_vv_u64m1(words, odd, 8));
                __riscv_vssseg2e64_v_u64m1x2(reinterpret_cast<rvv_u64_t *>(row),
                                             static_cast<ptrdiff_t>(16 * 8 * sizeof(_Float16)), packed, 8);
            }

            // Ping-pong stage V into dead K_f16 slot (zero-padding tail up to pv_k), then pack via vsseg4e32.
            const int pv_k = ((max_active_kv + 7) / 8) * 8;
            stage_kv_runs(K_f16, v_stage_stride, v_head_base, v->nb[1], tile_rows_idx, max_active_kv, col_mask,
                          v_row_bytes);
            for (int j = max_active_kv; j < pv_k; ++j) {
                rvv_fill_f16(reinterpret_cast<_Float16 *>(reinterpret_cast<uint8_t *>(K_f16) +
                                                          static_cast<size_t>(j) * v_stage_stride),
                             0.0f, dv);
            }
            fa_pack_v_f16_kv_rows(V_f16, reinterpret_cast<const char *>(K_f16), v_stage_stride, pv_k,
                                  static_cast<int>(dv));

            for (int tq = 0; tq < tile_rows; tq += 16) {
                for (int64_t d = 0; d < dv; d += 32) {
                    gemm_kernel_f16f16f32_m16_vfwmadot_impl<true>(
                        static_cast<size_t>(pv_k), V_f16 + d * k_kv_tile, P_ime2 + tq * k_kv_tile,
                        VKQ32 + tq * dv + d, static_cast<size_t>(std::min(16, tile_rows - tq)), 32,
                        static_cast<size_t>(dv), true);
                }
            }
        }

        const float * sink_data = sinks != nullptr ? static_cast<const float *>(sinks->data) : nullptr;
        fa_store_tile_gqa(dst, iq3, kvh, rk2, g0, tile_rows, VKQ32, dv, M, S, sink_data);
    }
}

#endif  // GGML_FLAGOS_SPACEMIT_IME2

}  // namespace

bool supported_shape(int64_t dk, int64_t dv) {
    return dk > 0 && dk <= k_max_head_size && dv > 0 && dv <= k_max_head_size && dk % 8 == 0 && dv % 32 == 0;
}

size_t scratch_bytes(int64_t dk, int64_t dv) {
    const size_t f16_part =
        (static_cast<size_t>(k_q_tile) * static_cast<size_t>(dk) +
         static_cast<size_t>(k_kv_tile) * static_cast<size_t>(dk + dv)) *
        sizeof(uint16_t);
    const size_t f32_part =
        (static_cast<size_t>(2 * k_q_tile * k_kv_tile) + static_cast<size_t>(k_q_tile) * static_cast<size_t>(dv)) *
        sizeof(float);
    return align_up(f16_part + f32_part, 64);
}

size_t prepack_workspace_bytes(const ggml_tensor * node) {
    const ggml_tensor * k     = node->src[1];
    const ggml_tensor * v     = node->src[2];
    const size_t        tiles = static_cast<size_t>((k->ne[1] + k_kv_tile - 1) / k_kv_tile);
    return tiles * static_cast<size_t>(k_kv_tile) * static_cast<size_t>(k->ne[2]) *
           static_cast<size_t>(k->ne[0] + v->ne[0]) * sizeof(uint16_t);
}

void prepack_kv(const ggml_tensor * dst, int64_t ith, int64_t nth, void * workspace, size_t workspace_size,
                bool use_reference) {
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    if (!use_reference && __riscv_vlenb() == 128) {
        prepack_ime2(dst, ith, nth, workspace, workspace_size);
        return;
    }
#else
    (void) use_reference;
#endif
    prepack_ref(dst, ith, nth, workspace, workspace_size);
}

void forward_tiled(const ggml_tensor * dst, int64_t ir0, int64_t ir1, void * tcm, size_t tcm_size,
                   const void * packed_kv, size_t packed_kv_size, bool use_reference) {
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    if (!use_reference && __riscv_vlenb() == 128 && tcm != nullptr &&
        tcm_size >= scratch_bytes(dst->src[1]->ne[0], dst->src[2]->ne[0])) {
        forward_tiled_ime2(dst, ir0, ir1, tcm, tcm_size, packed_kv, packed_kv_size);
        return;
    }
#else
    (void) tcm;
    (void) tcm_size;
    (void) use_reference;
#endif
    forward_tiled_ref(dst, ir0, ir1, packed_kv, packed_kv_size);
}

size_t kv_rows_scratch_bytes(int64_t dk, int64_t dv) {
    const int64_t max_d   = std::max(dk, dv);
    const size_t  kv_slot = static_cast<size_t>(k_kv_tile) *
                           (static_cast<size_t>(max_d) * sizeof(uint16_t) + (max_d == 256 ? 64 : 0));
    const size_t f16_part = static_cast<size_t>(k_q_tile) * static_cast<size_t>(dk) * sizeof(uint16_t) + 2 * kv_slot;
    const size_t f32_part =
        (static_cast<size_t>(2 * k_q_tile * k_kv_tile) + static_cast<size_t>(k_q_tile) * static_cast<size_t>(dv)) *
        sizeof(float);
    return align_up(f16_part + f32_part, 64);
}

void forward_tiled_kv_rows(const ggml_tensor * dst, int64_t ith, int64_t nth, void * tcm, size_t tcm_size,
                           bool use_reference) {
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    if (!use_reference && __riscv_vlenb() == 128 && tcm != nullptr &&
        reinterpret_cast<uintptr_t>(tcm) % alignof(float) == 0 &&
        tcm_size >= kv_rows_scratch_bytes(dst->src[1]->ne[0], dst->src[2]->ne[0])) {
        forward_tiled_kv_rows_ime2(dst, ith, nth, tcm, tcm_size);
        return;
    }
#else
    (void) tcm;
    (void) tcm_size;
    (void) use_reference;
#endif
    forward_tiled_kv_rows_ref(dst, ith, nth);
}

#if defined(GGML_FLAGOS_SPACEMIT_IME2)
void gemm_f16f16f32_m16(size_t gemm_k, const uint16_t * b_f16_k8, const uint16_t * a_f16_k8, float * c_ptr,
                        size_t count_m, size_t count_n, size_t ldc, bool accumulate) {
    gemm_kernel_f16f16f32_m16_vfwmadot_impl<false>(
        gemm_k, reinterpret_cast<const _Float16 *>(b_f16_k8), reinterpret_cast<const _Float16 *>(a_f16_k8), c_ptr,
        count_m, count_n, ldc, accumulate);
}

void gemm_f16f16f32_m16_accumulate(size_t gemm_k, const uint16_t * b_f16_k8, const uint16_t * a_f16_k8, float * c_ptr,
                                   size_t count_m, size_t count_n, size_t ldc) {
    gemm_kernel_f16f16f32_m16_vfwmadot_impl<true>(
        gemm_k, reinterpret_cast<const _Float16 *>(b_f16_k8), reinterpret_cast<const _Float16 *>(a_f16_k8), c_ptr,
        count_m, count_n, ldc, true);
}

void fa_qk_f16f16f32_m8n32(size_t depth, const uint16_t * b, const uint16_t * a, float * out, size_t ldc) {
    fa_qk_f16f16f32_m8n32_impl(depth, reinterpret_cast<const _Float16 *>(b), reinterpret_cast<const _Float16 *>(a), out,
                               ldc);
}

void pack_f16_k8(uint16_t * dst, const char * src, size_t row_bytes, int rows, int depth, int panel_rows) {
    fa_pack_f16_k8(reinterpret_cast<_Float16 *>(dst), src, row_bytes, rows, depth, panel_rows);
}
#endif

}  // namespace spacemit_ime_attn
