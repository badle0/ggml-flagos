// FLASH_ATTN_EXT on the AI cores (plan.md, M2e design): the claim, the split of the rows over the tiles, and the
// portable reference; for one token per call from n_kv 512, the split of the KV positions over the tiles and the merge
// of their partial results (plan.md, M2e.3 round 2); for 2 to 8 tokens (FLAGOS_SPACEMIT_ATTN_KVH=off: none),
// ggml-spacemit's split by KV head and its merge (plan.md, "The KV-head split for a few tokens, from SpacemiT's fork").

#include "flagos-spacemit-attn.h"

#include "flagos-spacemit-ime-attn.h"
#include "flagos-spacemit-kernels.h"
#include "flagos-spacemit-qsa-ops.h"
#include "flagos-spacemit-rvv-attn.h"

#include "ggml-impl.h"

#if defined(GGML_FLAGOS_SPACEMIT_RVV)
#    include <riscv_vector.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

// largest DK and DV of the claim and of the references' local arrays (2 KiB of stack at most per frame, as the RVV
// ROPE's table). The RVV kernels take the same (spacemit_rvv_attn::supported_shape; above 128 in segments)
constexpr int64_t max_head_size = 256;

#if defined(GGML_FLAGOS_SPACEMIT_RVV)
// the tiled kernel from this many tokens per call, the default since T1 step 2 (measured on the K3 2026-11-11, plan.md
// "T1 spec"); 2-8 tokens go to the KV-head split before this kernel is reached
constexpr int64_t tiled_rows = 9;
#endif

// test-only (spacemit_attn_paths_take, spacemit_attn_ime2_paths_take, spacemit_attn_kv_rows_paths_take): calls counted by tile 0
std::atomic<uint64_t> g_attn_tiled{ 0 }, g_attn_one_chunk{ 0 }, g_attn_reference{ 0 };
std::atomic<uint64_t> g_attn_ime2_tcm{ 0 }, g_attn_ime2_prepack{ 0 };
std::atomic<uint64_t> g_attn_kv_rows_ime2{ 0 }, g_attn_kv_rows_split{ 0 }, g_attn_kv_rows_reference{ 0 };

// IME2 tiled flash attention (vfwmadot) from this many tokens per call: 32 matches the smallest zero-waste IME2 tile
// height (measured on K3 2026-12-04: +15..19% at pp32@d4096 over 64 with no pp16/pp26 regression; 16 regresses pp16@d4096).
// 9..31 tokens stay on the RVV tiled kernel; 2..8 go to the KV-head split; 1 goes to the KV split / one-chunk path.
constexpr int64_t ime2_tiled_rows = 32;

bool divides(int64_t d, int64_t n) {
    return d > 0 && n % d == 0;
}

// ops.cpp ggml_compute_forward_flash_attn_ext_f16_one_chunk (ggml-cpu @ ba360ef) for F16 K and V, rows [ir0, ir1):
// q rounded to F16 and dotted with K in F32, online softmax, sinks at the end. flagos: V accumulated in F32, not F16
void flash_attn_ref(const ggml_tensor * dst, int64_t ir0, int64_t ir1) {
    const ggml_tensor * q       = dst->src[0];
    const ggml_tensor * k       = dst->src[1];
    const ggml_tensor * v       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];

    const int64_t DK      = k->ne[0];
    const int64_t DV      = v->ne[0];
    const int64_t n_cells = k->ne[1];
    const int64_t neq1    = q->ne[1];
    const int64_t neq2    = q->ne[2];
    const int64_t ne1     = dst->ne[1];
    const int64_t ne2     = dst->ne[2];

    // broadcast factors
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

    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(neq2));
    const float    m0          = powf(2.0f, -(max_bias) / n_head_log2);
    const float    m1          = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t iq3 = ir / (neq2 * neq1);
        const int64_t iq2 = (ir - iq3 * neq2 * neq1) / neq1;
        const int64_t iq1 = ir - iq3 * neq2 * neq1 - iq2 * neq1;

        const uint32_t h = iq2;  // head index
        const float    slope =
            (max_bias > 0.0f) ? h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2 * (h - n_head_log2) + 1) : 1.0f;

        const ggml_fp16_t * mp =
            mask ? (const ggml_fp16_t *) ((const char *) mask->data + iq1 * mask->nb[1] +
                                          (iq2 % mask->ne[2]) * mask->nb[2] + (iq3 % mask->ne[3]) * mask->nb[3]) :
                   nullptr;
        const char * k_head = (const char *) k->data + (iq2 / rk2) * k->nb[2] + (iq3 / rk3) * k->nb[3];
        const char * v_head = (const char *) v->data + (iq2 / rv2) * v->nb[2] + (iq3 / rv3) * v->nb[3];

        const int32_t * rows =
            kv_rows != nullptr ? (const int32_t *) ((const char *) kv_rows->data + iq3 * kv_rows->nb[1]) : nullptr;
        const int64_t n_kv = rows != nullptr ? spacemit_kv_rows_active_len(rows, kv_rows->ne[0], n_cells) : n_cells;

        const float * pq = (const float *) ((const char *) q->data + iq1 * q->nb[1] + iq2 * q->nb[2] + iq3 * q->nb[3]);
        float         q16[max_head_size];
        for (int64_t d = 0; d < DK; ++d) {
            q16[d] = GGML_FP16_TO_FP32(GGML_FP32_TO_FP16(pq[d]));
        }

        float VKQ[max_head_size] = {};

        float S = 0.0f;       // sum
        float M = -INFINITY;  // maximum KQ value

        for (int64_t ic = 0; ic < n_kv; ++ic) {
            const int64_t row_idx = rows != nullptr ? (int64_t) rows[ic] : ic;
            if (row_idx < 0 || row_idx >= n_cells) {
                continue;
            }
            const float mv = mp ? slope * GGML_FP16_TO_FP32(mp[ic]) : 0.0f;
            if (mv == -INFINITY) {
                continue;
            }

            const ggml_fp16_t * kr = (const ggml_fp16_t *) (k_head + row_idx * k->nb[1]);
            float               s  = 0.0f;
            for (int64_t d = 0; d < DK; ++d) {
                s += q16[d] * GGML_FP16_TO_FP32(kr[d]);
            }
            s = s * scale;
            if (logit_softcap != 0.0f) {
                s = logit_softcap * tanhf(s);
            }
            s += mv;

            float ms = 1.0f;  // upon a new maximum, scales VKQ and S
            float vs = 1.0f;  // expf(s - M)
            if (s > M) {
                ms = expf(M - s);
                M  = s;
                for (int64_t d = 0; d < DV; ++d) {
                    VKQ[d] *= ms;
                }
            } else {
                vs = expf(s - M);
            }

            const ggml_fp16_t * vr = (const ggml_fp16_t *) (v_head + row_idx * v->nb[1]);
            for (int64_t d = 0; d < DV; ++d) {
                VKQ[d] += GGML_FP16_TO_FP32(vr[d]) * vs;
            }
            S = S * ms + vs;
        }

        if (sinks) {
            const float s  = ((const float *) sinks->data)[h];
            float       ms = 1.0f;
            float       vs = 1.0f;
            if (s > M) {
                ms = expf(M - s);
                M  = s;
                for (int64_t d = 0; d < DV; ++d) {
                    VKQ[d] *= ms;
                }
            } else {
                vs = expf(s - M);
            }
            S = S * ms + vs;
        }

        // V /= S, written permuted (0, 2, 1, 3)
        const float S_inv = S == 0.0f ? 0.0f : 1.0f / S;
        float *     out   = (float *) ((char *) dst->data + (iq3 * ne2 * ne1 + iq2 + iq1 * ne1) * dst->nb[1]);
        for (int64_t d = 0; d < DV; ++d) {
            out[d] = VKQ[d] * S_inv;
        }
    }
}

// the split (M2e.3 round 2) from this many positions, as ggml-cpu's for one token (ops.cpp:9115): 8 blocks of 64
constexpr int64_t split_min_kv = 512;

// how the calls the split takes run (plan.md M2e.3, round 2, adopted 2026-10-14): 2 the split with the turns of the two
// tiles of a pair (the default; tg32 at depth 4096 +20%), 1 the split without the turns (the same outputs), 0 the
// one-chunk kernels as before. test-only: FLAGOS_SPACEMIT_ATTN=split or one-chunk, for comparisons (paired names the
// default), parsed once (spacemit_cached_switch; the check program resets between its settings); anything else is
// reported once and ignored
int parse_split_setting() {
    const char * v = std::getenv("FLAGOS_SPACEMIT_ATTN");
    if (v == nullptr || *v == '\0' || std::strcmp(v, "paired") == 0) {
        return 2;
    }
    if (std::strcmp(v, "split") == 0) {
        return 1;
    }
    if (std::strcmp(v, "one-chunk") == 0) {
        return 0;
    }
    static std::atomic<bool> warned{ false };
    if (!warned.exchange(true)) {
        GGML_LOG_WARN("%s: FLAGOS_SPACEMIT_ATTN=%s: unknown setting ignored\n", __func__, v);
    }
    return 2;
}

int split_setting_from_env() {
    static std::atomic<int>      value{ 0 };
    static std::atomic<uint32_t> seen{ 0 };
    return spacemit_cached_switch(value, seen, parse_split_setting);
}

// the shapes the split takes: one token and one stream, from split_min_kv positions, F16 K and V in llama.cpp's cache
// layout (a position's cell holds every KV head, one after another), no ALiBi and no softcap, the mask (if any) one row
// for every head
bool split_shape(const ggml_tensor * op) {
    const ggml_tensor * q       = op->src[0];
    const ggml_tensor * k       = op->src[1];
    const ggml_tensor * v       = op->src[2];
    const ggml_tensor * mask    = op->src[3];
    const ggml_tensor * kv_rows = op->src[5];
    const auto          cells   = [](const ggml_tensor * t) {
        return t->nb[2] == (size_t) t->ne[0] * sizeof(ggml_fp16_t) && t->nb[1] == (size_t) t->ne[2] * t->nb[2];
    };
    const int64_t n_kv = kv_rows != nullptr ? kv_rows->ne[0] : k->ne[1];
    // Lower the split threshold from 512 to 256 for narrow-KV-head kv_rows (e.g. hkv=2, where IME2 leaves cores idle
    // and split wins on K3: 74.3 vs 94.4 us at d256 kv=256) and for non-IME2 shapes (keeping RVV split instead of the
    // scalar fallback). For IME2-supported shapes with hkv >= 4, keep 512 so kv=256 stays on GQA-fused IME2 (measured
    // 86.0 vs 170.2 us at d128 h32/8 and 72.3 vs 144.1 us at d128 h32/4).
    const bool    kv_rows_has_ime2 =
        kv_rows != nullptr && k->ne[2] == v->ne[2] && spacemit_ime_attn::supported_shape(k->ne[0], v->ne[0]);
    const int64_t min_kv = (kv_rows != nullptr && (!kv_rows_has_ime2 || k->ne[2] < 4)) ? 256 : split_min_kv;
    return q->ne[1] == 1 && q->ne[3] == 1 && k->ne[3] == 1 && v->ne[3] == 1 && n_kv >= min_kv &&
           k->ne[2] == v->ne[2] && cells(k) && cells(v) && ggml_get_op_params_f32(op, 1) == 0.0f &&
           ggml_get_op_params_f32(op, 2) == 0.0f && (mask == nullptr || (mask->ne[2] == 1 && mask->ne[3] == 1));
}

// the reference of the split's step 1, also its path without the RVV kernels or without TCM: blocks of 64
// positions, every query head, ggml-cpu's one-row algorithm with V summed in F32; the partial result as
// spacemit_rvv_attn::split_end writes it (per query head the maximum, the sum, then DV floats)
struct split_ref {
    static constexpr int64_t block = 64;

    const ggml_tensor *  dst;
    const ggml_tensor *  q, *k, *v, *mask, *kv_rows;
    int64_t              DK, DV, n_cells, n_kv, n_head, rk2;
    float                scale;
    std::vector<float>   q16, acc, M, S;
    const ggml_fp16_t *  mp;
    const int32_t *      rows;

    explicit split_ref(const ggml_tensor * dst, int64_t n_kv_override = -1) :
        dst(dst),
        q(dst->src[0]),
        k(dst->src[1]),
        v(dst->src[2]),
        mask(dst->src[3]),
        kv_rows(dst->src[5]),
        DK(k->ne[0]),
        DV(v->ne[0]),
        n_cells(k->ne[1]),
        n_kv(n_kv_override >= 0 ? n_kv_override : (kv_rows != nullptr ? kv_rows->ne[0] : k->ne[1])),
        n_head(q->ne[2]),
        rk2(q->ne[2] / k->ne[2]),
        scale(ggml_get_op_params_f32(dst, 0)),
        q16(n_head * DK),
        acc(n_head * DV, 0.0f),
        M(n_head, -INFINITY),
        S(n_head, 0.0f),
        mp(mask != nullptr ? (const ggml_fp16_t *) mask->data : nullptr),
        rows(kv_rows != nullptr ? (const int32_t *) kv_rows->data : nullptr) {
        for (int64_t h = 0; h < n_head; ++h) {
            const float * pq = (const float *) ((const char *) q->data + h * q->nb[2]);
            for (int64_t d = 0; d < DK; ++d) {
                q16[h * DK + d] = GGML_FP16_TO_FP32(GGML_FP32_TO_FP16(pq[d]));
            }
        }
    }

    int64_t n_blocks() const { return (n_kv + block - 1) / block; }

    float mask_value(int64_t ic) const { return mp != nullptr ? GGML_FP16_TO_FP32(mp[ic]) : 0.0f; }

    // whether block b has a visible position
    bool stage(int64_t b) const {
        for (int64_t ic = b * block; ic < std::min(n_kv, (b + 1) * block); ++ic) {
            if (rows != nullptr && (rows[ic] < 0 || rows[ic] >= n_cells)) {
                continue;
            }
            if (mask_value(ic) != -INFINITY) {
                return true;
            }
        }
        return false;
    }

    void compute(int64_t b) {
        for (int64_t ic = b * block; ic < std::min(n_kv, (b + 1) * block); ++ic) {
            const int64_t row_idx = rows != nullptr ? (int64_t) rows[ic] : ic;
            if (row_idx < 0 || row_idx >= n_cells) {
                continue;
            }
            const float mv = mask_value(ic);
            if (mv == -INFINITY) {
                continue;
            }
            for (int64_t h = 0; h < n_head; ++h) {
                const ggml_fp16_t * kr =
                    (const ggml_fp16_t *) ((const char *) k->data + row_idx * k->nb[1] + (h / rk2) * k->nb[2]);
                float s = 0.0f;
                for (int64_t d = 0; d < DK; ++d) {
                    s += q16[h * DK + d] * GGML_FP16_TO_FP32(kr[d]);
                }
                s = s * scale + mv;

                float ms = 1.0f;
                float vs = 1.0f;
                if (s > M[h]) {
                    ms   = expf(M[h] - s);
                    M[h] = s;
                    for (int64_t d = 0; d < DV; ++d) {
                        acc[h * DV + d] *= ms;
                    }
                } else {
                    vs = expf(s - M[h]);
                }
                const ggml_fp16_t * vr =
                    (const ggml_fp16_t *) ((const char *) v->data + row_idx * v->nb[1] + (h / rk2) * v->nb[2]);
                for (int64_t d = 0; d < DV; ++d) {
                    acc[h * DV + d] += GGML_FP16_TO_FP32(vr[d]) * vs;
                }
                S[h] = S[h] * ms + vs;
            }
        }
    }

    void end(float * partial) const {
        for (int64_t h = 0; h < n_head; ++h) {
            float * p = partial + h * (DV + 2);
            p[0]      = M[h];
            p[1]      = S[h];
            std::copy(acc.begin() + h * DV, acc.begin() + (h + 1) * DV, p + 2);
        }
    }
};

// a tile's blocks of the split: b = ith, ith + nth, ..., each staged (stage(b): false when the mask hides all of it)
// and then computed. With paired, as the 1-row matmuls' paired (flagos-spacemit-ime.cpp): the even tile of a pair
// stages its first block while the odd one waits, then in every round one computes while the other stages. Both wait
// 1 + rounds times, rounds being the even tile's number of blocks (the odd tile may have one fewer and still waits in
// the last round); a tile without a partner runs as without the turns. False when a wait gave up
template <typename Stage, typename Compute>
bool split_blocks(const spacemit_tile & tile, int64_t n_blocks, bool paired, Stage && stage, Compute && compute) {
    const int64_t ith     = tile.ith;
    const int64_t nth     = tile.nth;
    bool          visible = false;  // the staged block has a visible position
    const auto    stage_b = [&](int64_t b) { visible = b < n_blocks && stage(b); };
    const auto    comp_b  = [&](int64_t b) {
        if (visible) {
            compute(b);
        }
    };
    if (!paired) {
        for (int64_t b = ith; b < n_blocks; b += nth) {
            stage_b(b);
            comp_b(b);
        }
        return true;
    }
    const int64_t first   = ith & ~int64_t(1);
    const int64_t rounds  = first < n_blocks ? (n_blocks - first + nth - 1) / nth : 0;
    const bool    even    = ith % 2 == 0;
    const bool    partner = (ith ^ 1) < nth;
    const auto    wait    = [&] { return !partner || spacemit_pair_wait(tile); };
    if (rounds == 0) {
        return true;
    }
    int64_t b = ith;
    if (even) {
        stage_b(b);
    }
    if (!wait()) {
        return false;
    }
    if (!even) {
        stage_b(b);
    }
    for (int64_t r = 0; r < rounds; r++, b += nth) {
        if (!even && !wait()) {
            return false;
        }
        comp_b(b);
        if (even && !wait()) {
            return false;
        }
        stage_b(b + nth);
    }
    return true;
}

// step 1 of the split: this tile's partial result into its slice of the workspace
bool split_partial(const spacemit_tile & tile, ggml_tensor * dst, bool paired) {
    const ggml_tensor * kv_rows = dst->src[5];
    const int64_t       n_head  = dst->src[0]->ne[2];
    const int64_t       DV      = dst->src[2]->ne[0];
    GGML_ASSERT(tile.nth <= SPACEMIT_MAX_TILES && tile.workspace != nullptr &&
                tile.workspace_size >= spacemit_flash_attn_split_workspace(dst, tile.nth));
    float * partial = (float *) tile.workspace + (size_t) tile.ith * n_head * (DV + 2);
    int64_t n_kv    = dst->src[1]->ne[1];
    if (kv_rows != nullptr) {
        const int32_t * rows = (const int32_t *) kv_rows->data;
        n_kv                 = spacemit_kv_rows_active_len(rows, kv_rows->ne[0], dst->src[1]->ne[1]);
        if (tile.ith == 0) {
            g_attn_kv_rows_split.fetch_add(1, std::memory_order_relaxed);
        }
        if (n_kv == 0) {
            for (int64_t h = 0; h < n_head; ++h) {
                float * p = partial + h * (DV + 2);
                p[0]      = -INFINITY;
                p[1]      = 0.0f;
                std::fill(p + 2, p + 2 + DV, 0.0f);
            }
            return true;
        }
    }
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
    const int64_t DK      = dst->src[1]->ne[0];
    const int64_t max_blk = (kv_rows != nullptr && n_kv < 512) ? 32 : 64;
    const int64_t n_kv_ov = kv_rows != nullptr ? n_kv : -1;
    const int64_t block =
        tile.tcm != nullptr ? spacemit_rvv_attn::split_block_positions(dst, tile.tcm_size, max_blk, n_kv_ov) : 0;
    if (!spacemit_use_reference() && __riscv_vlenb() == 128 && spacemit_rvv_attn::supported_shape(DK, DV) &&
        block >= 8) {
        spacemit_rvv_attn::split_begin(dst, tile.tcm, tile.tcm_size, max_blk, n_kv_ov);
        const bool ok = split_blocks(
            tile, (n_kv + block - 1) / block, paired,
            [&](int64_t b) { return spacemit_rvv_attn::split_stage(dst, b, tile.tcm, tile.tcm_size, max_blk, n_kv_ov); },
            [&](int64_t b) { spacemit_rvv_attn::split_compute(dst, b, tile.tcm, tile.tcm_size, max_blk, n_kv_ov); });
        if (!ok) {
            return false;
        }
        spacemit_rvv_attn::split_end(dst, tile.tcm, tile.tcm_size, partial, max_blk, n_kv_ov);
        return true;
    }
#endif
    split_ref  ref(dst, kv_rows != nullptr ? n_kv : -1);
    const auto stage   = [&](int64_t b) { return ref.stage(b); };
    const auto compute = [&](int64_t b) { ref.compute(b); };
    if (!split_blocks(tile, ref.n_blocks(), paired, stage, compute)) {
        return false;
    }
    ref.end(partial);
    return true;
}

// the KV-head split for a few tokens (plan.md "The KV-head split for a few tokens, from SpacemiT's fork"): 2 to 8
// tokens per call. FLAGOS_SPACEMIT_ATTN_KVH=off turns it off, for comparisons (2-8 names the default). 1 on, 0 off;
// parsed once (spacemit_cached_switch); anything else is reported once and taken as off
constexpr int64_t kvh_min_tokens = 2;
constexpr int64_t kvh_max_tokens = 8;

int parse_kvh_setting() {
    const char * v = std::getenv("FLAGOS_SPACEMIT_ATTN_KVH");
    if (v == nullptr || *v == '\0' || std::strcmp(v, "2-8") == 0) {
        return 1;
    }
    if (std::strcmp(v, "off") == 0) {
        return 0;
    }
    static std::atomic<bool> warned{ false };
    if (!warned.exchange(true)) {
        GGML_LOG_WARN("%s: FLAGOS_SPACEMIT_ATTN_KVH=%s: not off or 2-8, taken as off\n", __func__, v);
    }
    return 0;
}

int kvh_setting_from_env() {
    static std::atomic<int>      value{ 0 };
    static std::atomic<uint32_t> seen{ 0 };
    return spacemit_cached_switch(value, seen, parse_kvh_setting);
}

// the KV-head split's units: a KV head times a chunk of its positions, n_chunks = max(1, n_tiles / KV heads)
constexpr uint32_t kvh_default_units = 8;

int64_t kvh_n_chunks(const ggml_tensor * op, uint32_t n_tiles) {
    const int64_t units = std::max<int64_t>(1, (int64_t) n_tiles);
    return std::max<int64_t>(1, units / op->src[1]->ne[2]);
}

// the shapes the KV-head split takes (ggml-spacemit 855a53b, rvv_kernels.cpp:1380-1402, with 2 to 8 tokens for its
// 1 to 4): one stream, as many K as V heads, 2, 4 or 8 query heads per KV head, no ALiBi, the mask (if any) one row per
// token for every head, from 128 positions per chunk. Softcap and sinks allowed
bool kvh_shape(const ggml_tensor * op) {
    if (op->src[5] != nullptr || kvh_setting_from_env() == 0) {
        return false;
    }
    const ggml_tensor * q    = op->src[0];
    const ggml_tensor * k    = op->src[1];
    const ggml_tensor * v    = op->src[2];
    const ggml_tensor * mask = op->src[3];
    const int64_t       rk2  = q->ne[2] / k->ne[2];
    return q->ne[1] >= kvh_min_tokens && q->ne[1] <= kvh_max_tokens && q->ne[3] == 1 && k->ne[3] == 1 &&
           v->ne[3] == 1 && k->ne[2] == v->ne[2] && (rk2 == 2 || rk2 == 4 || rk2 == 8) &&
           ggml_get_op_params_f32(op, 1) == 0.0f && (mask == nullptr || (mask->ne[2] == 1 && mask->ne[3] == 1)) &&
           k->ne[1] >= 128 * kvh_n_chunks(op, kvh_default_units);
}

// the reference of the KV-head split's step 1, also its path without the RVV kernels or without TCM: the units, their
// dealing and the partials' layout of spacemit_rvv_attn::kvh_partial; per unit, token and query head ggml-cpu's one-row
// algorithm over the chunk's positions, V summed in F32 (as split_ref)
void kvh_partial_ref(const ggml_tensor * dst, int64_t n_chunks, int64_t ith, int64_t nth, float * partials) {
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int64_t DK    = k->ne[0];
    const int64_t DV    = v->ne[0];
    const int64_t n_kv  = k->ne[1];
    const int64_t n_kvh = k->ne[2];
    const int64_t nh    = q->ne[2];
    const int64_t nq    = q->ne[1];
    const int64_t rk2   = nh / n_kvh;
    const int64_t chunk = (n_kv + n_chunks - 1) / n_chunks;

    float       scale         = ggml_get_op_params_f32(dst, 0);
    const float logit_softcap = ggml_get_op_params_f32(dst, 2);
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    for (int64_t u = ith; u < n_kvh * n_chunks; u += nth) {
        const int64_t kvh = u / n_chunks;
        const int64_t c   = u % n_chunks;
        const int64_t c0  = std::min(n_kv, c * chunk);
        const int64_t c1  = std::min(n_kv, c0 + chunk);
        for (int64_t t = 0; t < nq; ++t) {
            const ggml_fp16_t * mp =
                mask != nullptr ? (const ggml_fp16_t *) ((const char *) mask->data + t * mask->nb[1]) : nullptr;
            for (int64_t h = kvh * rk2; h < (kvh + 1) * rk2; ++h) {
                const float * pq = (const float *) ((const char *) q->data + t * q->nb[1] + h * q->nb[2]);
                float         q16[max_head_size];
                for (int64_t d = 0; d < DK; ++d) {
                    q16[d] = GGML_FP16_TO_FP32(GGML_FP32_TO_FP16(pq[d]));
                }
                float VKQ[max_head_size] = {};
                float S                  = 0.0f;
                float M                  = -INFINITY;
                for (int64_t ic = c0; ic < c1; ++ic) {
                    const float mv = mp != nullptr ? GGML_FP16_TO_FP32(mp[ic]) : 0.0f;
                    if (mv == -INFINITY) {
                        continue;
                    }
                    const ggml_fp16_t * kr =
                        (const ggml_fp16_t *) ((const char *) k->data + ic * k->nb[1] + kvh * k->nb[2]);
                    float s = 0.0f;
                    for (int64_t d = 0; d < DK; ++d) {
                        s += q16[d] * GGML_FP16_TO_FP32(kr[d]);
                    }
                    s = s * scale;
                    if (logit_softcap != 0.0f) {
                        s = logit_softcap * tanhf(s);
                    }
                    s += mv;

                    float ms = 1.0f;
                    float vs = 1.0f;
                    if (s > M) {
                        ms = expf(M - s);
                        M  = s;
                        for (int64_t d = 0; d < DV; ++d) {
                            VKQ[d] *= ms;
                        }
                    } else {
                        vs = expf(s - M);
                    }
                    const ggml_fp16_t * vr =
                        (const ggml_fp16_t *) ((const char *) v->data + ic * v->nb[1] + kvh * v->nb[2]);
                    for (int64_t d = 0; d < DV; ++d) {
                        VKQ[d] += GGML_FP16_TO_FP32(vr[d]) * vs;
                    }
                    S = S * ms + vs;
                }
                float * p = partials + ((t * nh + h) * n_chunks + c) * (DV + 2);
                p[0]      = M;
                p[1]      = S;
                std::copy(VKQ, VKQ + DV, p + 2);
            }
        }
    }
}

}  // namespace

// FLASH_ATTN_EXT: F32 q and F16 K and V, each with contiguous rows; DK (q's and K's row length) and DV in 1..256;
// query heads broadcast over the K and V heads (GQA), streams do not; mask absent or F16 covering n_kv and the rows,
// broadcast over heads and streams as ggml allows; sinks absent or F32, one per query head; dst as ggml_flash_attn_ext
// makes it (the kernels write whole rows of it, permuted). ALiBi and softcap included: the kernels and the reference
// handle them, and test-backend-ops passes their cases on the K3 (plan.md, M2e design). Not the K/V rows by index
// K/V rows by index (src[5], ggml_flash_attn_ext_rows) are gated by FLAGOS_SPACEMIT_QSA_KV_ROWS; dense/indexed bias
// (src[6], src[7]) are refused. The accumulator precision
// UNDEFINED, F32, BF16 or F16: the references, the split and the tiled kernels sum V in F32, which each admits (the
// K3's one-chunk and KV-head-split kernels keep the sum in F16, as before this rule).
// n_kv_max (op_params 4) is only a hint for a sparse mask: the kernels read the whole mask
bool spacemit_flash_attn_supported(const ggml_tensor * op) {
    const ggml_tensor * q       = op->src[0];
    const ggml_tensor * k       = op->src[1];
    const ggml_tensor * v       = op->src[2];
    const ggml_tensor * mask    = op->src[3];
    const ggml_tensor * sinks   = op->src[4];
    const ggml_tensor * kv_rows = op->src[5];

    const auto f16_rows = [](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F16 && t->nb[0] == sizeof(ggml_fp16_t);
    };
    const int64_t DK       = k->ne[0];
    const int64_t DV       = v->ne[0];
    const int32_t prec     = ggml_get_op_params_i32(op, 3);
    const bool    has_rows = kv_rows != nullptr;
    const bool    ne3_ok   = has_rows ? (k->ne[3] == 1 && v->ne[3] == 1) : (k->ne[3] == q->ne[3] && v->ne[3] == q->ne[3]);

    const bool qkv = q->type == GGML_TYPE_F32 && q->nb[0] == sizeof(float) && f16_rows(k) && f16_rows(v) &&
                     q->ne[0] == DK && DK >= 1 && DK <= max_head_size && DV >= 1 && DV <= max_head_size &&
                     k->ne[1] == v->ne[1] && divides(k->ne[2], q->ne[2]) && divides(v->ne[2], q->ne[2]) && ne3_ok;
    const bool out = op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) && op->ne[0] == DV && op->ne[1] == q->ne[2] &&
                     op->ne[2] == q->ne[1] && op->ne[3] == q->ne[3];
    const spacemit_kv_rows_mode kv_rows_mode = has_rows ? spacemit_qsa_kv_rows_mode() : spacemit_kv_rows_mode::off;
    // Upstream unified-KV attention passes a graph-input leaf (GGML_OP_NONE with GGML_TENSOR_FLAG_INPUT), whereas
    // Qwen4 QSA produces a GGML_OP_CUSTOM ("ggml_internal_top_k_rows") tensor and unit tests omit the input flag.
    const bool is_unified_kv_input =
        has_rows && kv_rows->op == GGML_OP_NONE && (kv_rows->flags & GGML_TENSOR_FLAG_INPUT) != 0;
    const bool ime2_kv_rows_shape = k->ne[2] == v->ne[2] && spacemit_ime_attn::supported_shape(DK, DV);
    const bool kv_rows_policy_ok  = !is_unified_kv_input || kv_rows_mode == spacemit_kv_rows_mode::all ||
                                    (kv_rows_mode == spacemit_kv_rows_mode::supported && ime2_kv_rows_shape);
    const bool kv_rows_ok = !has_rows ||
                            (kv_rows_mode != spacemit_kv_rows_mode::off && kv_rows_policy_ok &&
                             kv_rows->type == GGML_TYPE_I32 && ggml_is_contiguous(kv_rows) && kv_rows->ne[0] >= 0 &&
                             kv_rows->ne[1] == q->ne[3] && kv_rows->ne[2] == 1 && kv_rows->ne[3] == 1);
    const bool mask_ok =
        has_rows ? (mask != nullptr && mask->type == GGML_TYPE_F16 && ggml_is_contiguous(mask) &&
                    mask->ne[0] == kv_rows->ne[0] && mask->ne[1] >= q->ne[1] && divides(mask->ne[2], q->ne[2]) &&
                    divides(mask->ne[3], q->ne[3])) :
                   (mask == nullptr ||
                    (mask->type == GGML_TYPE_F16 && ggml_is_contiguous(mask) && mask->ne[0] >= k->ne[1] &&
                     mask->ne[1] >= q->ne[1] && divides(mask->ne[2], q->ne[2]) && divides(mask->ne[3], q->ne[3])));
    const bool sinks_ok =
        sinks == nullptr || (sinks->type == GGML_TYPE_F32 && ggml_is_contiguous(sinks) && sinks->ne[0] >= q->ne[2]);
    const bool prec_ok = prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_F32 || prec == GGML_PREC_BF16 ||
                         prec == GGML_PREC_F16;
    const bool plain   = op->src[6] == nullptr && op->src[7] == nullptr;
    return qkv && out && kv_rows_ok && mask_ok && sinks_ok && prec_ok && plain;
}

// one step: each tile takes a contiguous range of rows (query head x token x stream, ggml-cpu's order) and writes
// their dst rows only, so tiles neither share scratch nor wait for each other
bool spacemit_kernel_flash_attn(spacemit_tile * tile_p, ggml_tensor * dst) {
    const spacemit_tile & tile = *tile_p;
    const ggml_tensor *   q    = dst->src[0];
    if (dst->src[5] != nullptr) {
        const int64_t DK = dst->src[1]->ne[0];
        const int64_t DV = dst->src[2]->ne[0];
        if (dst->src[1]->ne[2] == dst->src[2]->ne[2] && spacemit_ime_attn::supported_shape(DK, DV)) {
            bool has_ime2_tcm = false;
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
            has_ime2_tcm = __riscv_vlenb() == 128 && tile.tcm != nullptr &&
                           reinterpret_cast<uintptr_t>(tile.tcm) % alignof(float) == 0 &&
                           tile.tcm_size >= spacemit_ime_attn::kv_rows_scratch_bytes(DK, DV);
#endif
            const bool use_ref = spacemit_use_reference() || !has_ime2_tcm;
            if (tile.ith == 0) {
                if (use_ref) {
                    g_attn_kv_rows_reference.fetch_add(1, std::memory_order_relaxed);
                } else {
                    g_attn_kv_rows_ime2.fetch_add(1, std::memory_order_relaxed);
                }
            }
            spacemit_ime_attn::forward_tiled_kv_rows(dst, tile.ith, tile.nth, tile.tcm, tile.tcm_size, use_ref);
            return true;
        }
        int64_t ir0, ir1;
        tile_range(q->ne[1] * q->ne[2] * q->ne[3], tile, ir0, ir1);
        if (ir0 >= ir1) {
            return true;
        }
        if (tile.ith == 0) {
            g_attn_kv_rows_reference.fetch_add(1, std::memory_order_relaxed);
        }
        flash_attn_ref(dst, ir0, ir1);
        return true;
    }
    int64_t             ir0, ir1;
    tile_range(q->ne[1] * q->ne[2] * q->ne[3], tile, ir0, ir1);
    if (ir0 >= ir1) {
        return true;
    }
    const int64_t DK = dst->src[1]->ne[0];
    const int64_t DV = dst->src[2]->ne[0];
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    if (!spacemit_use_reference() && q->ne[1] >= ime2_tiled_rows && __riscv_vlenb() == 128 &&
        spacemit_ime_attn::supported_shape(DK, DV) && tile.tcm != nullptr &&
        tile.tcm_size >= spacemit_ime_attn::scratch_bytes(DK, DV)) {
        if (tile.ith == 0) {
            g_attn_tiled.fetch_add(1, std::memory_order_relaxed);
            g_attn_ime2_tcm.fetch_add(1, std::memory_order_relaxed);
        }
        spacemit_ime_attn::forward_tiled(dst, ir0, ir1, tile.tcm, tile.tcm_size, nullptr, 0, false);
        return true;
    }
#endif
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
    // the copied kernels need VLEN 1024, read on the core that runs them (ime.cpp checks the same); the tiled kernel
    // keeps its scratch in TCM, the one-chunk kernels use TCM when there is some and otherwise go row by row
    if (!spacemit_use_reference() && __riscv_vlenb() == 128 && spacemit_rvv_attn::supported_shape(DK, DV)) {
        if (q->ne[1] >= tiled_rows && tile.tcm != nullptr &&
            tile.tcm_size >= spacemit_rvv_attn::tiled_scratch_bytes(DK, DV)) {
            if (tile.ith == 0) {
                g_attn_tiled.fetch_add(1, std::memory_order_relaxed);
            }
            spacemit_rvv_attn::forward_tiled(dst, ir0, ir1, tile.tcm, tile.tcm_size);
        } else {
            if (tile.ith == 0) {
                g_attn_one_chunk.fetch_add(1, std::memory_order_relaxed);
            }
            spacemit_rvv_attn::forward_one_chunk(dst, ir0, ir1, tile.tcm, tile.tcm_size);
        }
        return true;
    }
#endif
    if (tile.ith == 0) {
        g_attn_reference.fetch_add(1, std::memory_order_relaxed);
    }
    flash_attn_ref(dst, ir0, ir1);
    return true;
}

int spacemit_flash_attn_split(const ggml_tensor * op) {
    const int setting = split_setting_from_env();
    return setting != 0 && split_shape(op) ? setting : 0;
}

void spacemit_flash_attn_read_switch() {
    (void) split_setting_from_env();
    (void) kvh_setting_from_env();
}

void spacemit_attn_paths_take(uint64_t * tiled, uint64_t * one_chunk, uint64_t * reference) {
    *tiled     = g_attn_tiled.exchange(0);
    *one_chunk = g_attn_one_chunk.exchange(0);
    *reference = g_attn_reference.exchange(0);
}

void spacemit_attn_ime2_paths_take(uint64_t * tcm, uint64_t * prepack) {
    *tcm     = g_attn_ime2_tcm.exchange(0);
    *prepack = g_attn_ime2_prepack.exchange(0);
}

void spacemit_attn_kv_rows_paths_take(uint64_t * ime2, uint64_t * split, uint64_t * reference) {
    *ime2      = g_attn_kv_rows_ime2.exchange(0);
    *split     = g_attn_kv_rows_split.exchange(0);
    *reference = g_attn_kv_rows_reference.exchange(0);
}

constexpr int64_t ime2_prepack_d128_rows = 64;

bool spacemit_flash_attn_ime2_prepack_supported(const ggml_tensor * op) {
    if (op->src[5] != nullptr || !spacemit_flash_attn_supported(op) || spacemit_flash_attn_split(op) != 0 ||
        kvh_shape(op)) {
        return false;
    }
    const ggml_tensor * q    = op->src[0];
    const ggml_tensor * k    = op->src[1];
    const ggml_tensor * v    = op->src[2];
    const bool          d256 = q->ne[0] == 256 && k->ne[0] == 256 && v->ne[0] == 256 && q->ne[1] >= ime2_tiled_rows;
    const bool          d128 = q->ne[0] == 128 && k->ne[0] == 128 && v->ne[0] == 128 && q->ne[2] == 32 &&
                      k->ne[2] == 8 && q->ne[1] >= ime2_prepack_d128_rows;
    return (d256 || d128) && k->ne[1] > 0 && k->ne[1] == v->ne[1] && k->ne[2] > 0 && k->ne[2] == v->ne[2] &&
           q->ne[2] % k->ne[2] == 0 && q->ne[3] == 1 && k->ne[3] == 1 && v->ne[3] == 1;
}

size_t spacemit_flash_attn_ime2_prepack_workspace(const ggml_tensor * node, uint32_t n_tiles) {
    (void) n_tiles;
    return spacemit_ime_attn::prepack_workspace_bytes(node);
}

bool spacemit_kernel_flash_attn_ime2_prepack(spacemit_tile * tile_p, ggml_tensor * dst) {
    const spacemit_tile & tile = *tile_p;
    GGML_ASSERT(tile.workspace != nullptr &&
                tile.workspace_size >= spacemit_flash_attn_ime2_prepack_workspace(dst, tile.nth));
    spacemit_ime_attn::prepack_kv(dst, tile.ith, tile.nth, tile.workspace, tile.workspace_size,
                                  spacemit_use_reference());
    return true;
}

bool spacemit_kernel_flash_attn_ime2_tiled(spacemit_tile * tile_p, ggml_tensor * dst) {
    const spacemit_tile & tile = *tile_p;
    const ggml_tensor *   q    = dst->src[0];
    int64_t               ir0, ir1;
    tile_range(q->ne[1] * q->ne[2] * q->ne[3], tile, ir0, ir1);
    if (ir0 >= ir1) {
        return true;
    }
    if (tile.ith == 0) {
        g_attn_ime2_prepack.fetch_add(1, std::memory_order_relaxed);
    }
    spacemit_ime_attn::forward_tiled(dst, ir0, ir1, tile.tcm, tile.tcm_size, tile.workspace, tile.workspace_size,
                                     spacemit_use_reference());
    return true;
}

bool spacemit_flash_attn_one_step_supported(const ggml_tensor * op) {
    return spacemit_flash_attn_supported(op) && spacemit_flash_attn_split(op) == 0;
}

bool spacemit_flash_attn_split_supported(const ggml_tensor * op) {
    return spacemit_flash_attn_supported(op) && spacemit_flash_attn_split(op) == 1;
}

bool spacemit_flash_attn_split_paired_supported(const ggml_tensor * op) {
    return spacemit_flash_attn_supported(op) && spacemit_flash_attn_split(op) == 2;
}

bool spacemit_flash_attn_split_any_supported(const ggml_tensor * op) {
    return spacemit_flash_attn_supported(op) && spacemit_flash_attn_split(op) != 0;
}

// a slice per tile: per query head the maximum, the sum and DV floats
size_t spacemit_flash_attn_split_workspace(const ggml_tensor * node, uint32_t n_tiles) {
    const uint32_t tiles = std::max<uint32_t>(1, n_tiles);
    return (size_t) tiles * (size_t) node->src[0]->ne[2] * (size_t) (node->src[2]->ne[0] + 2) * sizeof(float);
}

bool spacemit_kernel_flash_attn_split_partial(spacemit_tile * tile_p, ggml_tensor * dst) {
    const spacemit_tile & tile = *tile_p;
    return split_partial(tile, dst, false);
}

bool spacemit_kernel_flash_attn_split_partial_paired(spacemit_tile * tile_p, ggml_tensor * dst) {
    const spacemit_tile & tile = *tile_p;
    return split_partial(tile, dst, true);
}

// step 2 of the split: each tile merges the partial results of its query heads, the tiles' maxima brought to the
// largest, adds the sinks as ggml-cpu does after its positions, and writes dst (one token: query head h's row at h)
bool spacemit_kernel_flash_attn_split_merge(spacemit_tile * tile_p, ggml_tensor * dst) {
    const spacemit_tile & tile = *tile_p;
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * sinks = dst->src[4];
    const int64_t       n_head = q->ne[2];
    const int64_t       DV     = dst->src[2]->ne[0];
    const int64_t       stride = DV + 2;
    const float *       part   = (const float *) tile.workspace;
    int64_t             h0, h1;
    tile_range(n_head, tile, h0, h1);
    for (int64_t h = h0; h < h1; ++h) {
        float M = -INFINITY;
        for (uint32_t t = 0; t < tile.nth; ++t) {
            M = std::max(M, part[(t * n_head + h) * stride]);
        }
        float S                  = 0.0f;
        float out[max_head_size] = {};
        if (M != -INFINITY) {
            for (uint32_t t = 0; t < tile.nth; ++t) {
                const float * p = part + (t * n_head + h) * stride;
                if (p[1] == 0.0f) {
                    continue;  // no visible position in this tile's blocks
                }
                const float w = expf(p[0] - M);
                S += p[1] * w;
                for (int64_t d = 0; d < DV; ++d) {
                    out[d] += p[2 + d] * w;
                }
            }
        }
        if (sinks != nullptr) {
            const float s  = ((const float *) sinks->data)[h];
            float       ms = 1.0f;
            float       vs = 1.0f;
            if (s > M) {
                ms = expf(M - s);
                for (int64_t d = 0; d < DV; ++d) {
                    out[d] *= ms;
                }
            } else {
                vs = expf(s - M);
            }
            S = S * ms + vs;
        }
        const float S_inv = S == 0.0f ? 0.0f : 1.0f / S;
        float *     o     = (float *) ((char *) dst->data + h * dst->nb[1]);
        for (int64_t d = 0; d < DV; ++d) {
            o[d] = out[d] * S_inv;
        }
    }
    return true;
}

bool spacemit_flash_attn_kvh_supported(const ggml_tensor * op) {
    return spacemit_flash_attn_supported(op) && kvh_shape(op);
}

// the partials of every row (token x query head) and chunk: the maximum, the sum and DV floats
size_t spacemit_flash_attn_kvh_workspace(const ggml_tensor * node, uint32_t n_tiles) {
    return (size_t) node->src[0]->ne[1] * (size_t) node->src[0]->ne[2] * (size_t) kvh_n_chunks(node, n_tiles) *
           (size_t) (node->src[2]->ne[0] + 2) * sizeof(float);
}

// step 1 of the KV-head split: the tile's units into the workspace. The RVV kernel needs TCM for its q and V sums, as
// ggml-spacemit's dispatch (ime.cpp:1410-1421) needs its shared buffer
bool spacemit_kernel_flash_attn_kvh_partial(spacemit_tile * tile_p, ggml_tensor * dst) {
    const spacemit_tile & tile = *tile_p;
    GGML_ASSERT(tile.workspace != nullptr && tile.workspace_size >= spacemit_flash_attn_kvh_workspace(dst, tile.nth));
    const int64_t n_chunks = kvh_n_chunks(dst, tile.nth);
    float *       partials = (float *) tile.workspace;
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
    const int64_t DK = dst->src[1]->ne[0];
    const int64_t DV = dst->src[2]->ne[0];
    if (!spacemit_use_reference() && __riscv_vlenb() == 128 && spacemit_rvv_attn::supported_shape(DK, DV) &&
        tile.tcm != nullptr && tile.tcm_size >= spacemit_rvv_attn::kvh_scratch_bytes(dst)) {
        spacemit_rvv_attn::kvh_partial(dst, n_chunks, tile.ith, tile.nth, partials, tile.tcm, tile.tcm_size);
        return true;
    }
#endif
    kvh_partial_ref(dst, n_chunks, tile.ith, tile.nth, partials);
    return true;
}

// step 2 of the KV-head split: ggml-spacemit's forward_flash_attn_ext_f16_split_kv_reduce_vlen1024_vf16 (855a53b,
// rvv_kernels.cpp:1479-1543) in scalar loops. Per row (token t x query head h, dealt round-robin over the tiles) the
// chunks' maximum, their sums weighted in F32 (a chunk the mask hides skipped), the sinks, then dst's row t * ne[1] + h
bool spacemit_kernel_flash_attn_kvh_merge(spacemit_tile * tile_p, ggml_tensor * dst) {
    const spacemit_tile & tile     = *tile_p;
    const ggml_tensor *   q        = dst->src[0];
    const ggml_tensor *   sinks    = dst->src[4];
    const int64_t         DV       = dst->src[2]->ne[0];
    const int64_t         nh       = q->ne[2];
    const int64_t         nq       = q->ne[1];
    const int64_t         n_chunks = kvh_n_chunks(dst, tile.nth);
    const float *         partials = (const float *) tile.workspace;

    for (int64_t r = tile.ith; r < nq * nh; r += tile.nth) {
        const int64_t t  = r / nh;
        const int64_t h  = r % nh;
        const float * pr = partials + r * n_chunks * (2 + DV);

        float M = -INFINITY;
        for (int64_t c = 0; c < n_chunks; ++c) {
            M = std::max(M, pr[c * (2 + DV)]);
        }

        float acc[max_head_size] = {};
        float S                  = 0.0f;
        if (M != -INFINITY) {
            for (int64_t c = 0; c < n_chunks; ++c) {
                const float * pc = pr + c * (2 + DV);
                if (pc[0] == -INFINITY) {
                    continue;
                }
                const float w = expf(pc[0] - M);
                S += w * pc[1];
                for (int64_t d = 0; d < DV; ++d) {
                    acc[d] += w * pc[2 + d];
                }
            }
        }

        float ms = 1.0f;
        if (sinks != nullptr) {
            const float s  = ((const float *) sinks->data)[h];
            float       vs = 1.0f;
            if (s > M) {
                ms = M == -INFINITY ? 0.0f : expf(M - s);
            } else {
                vs = expf(s - M);
            }
            S = S * ms + vs;
        }
        const float f = S == 0.0f ? 0.0f : ms / S;

        float * out = (float *) ((char *) dst->data + (t * dst->ne[1] + h) * dst->nb[1]);
        for (int64_t d = 0; d < DV; ++d) {
            out[d] = acc[d] * f;
        }
    }
    return true;
}
