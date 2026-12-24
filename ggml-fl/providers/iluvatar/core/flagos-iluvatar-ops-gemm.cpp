// Iluvatar BI-V150 dense MUL_MAT and MoE MUL_MAT_ID (F16/BF16/F32 + repacked Q4_0/Q8_0 WNA16) op lowering.

#include "flagos-iluvatar-ops-internal.h"

#include <algorithm>
#include <cmath>

namespace flagos_iluvatar_detail {

// Helper: select WNA16/dense MoE GEMM kernels whose tile_k divides K (required for unmasked
// weight loads in fused_moe_kernel_gptq_awq when block_k_diviable=True).
kernel_selection select_moe_gemm_kernels(const std::vector<iluvatar_bound_kernel> & kernels,
                                         const iluvatar_runtime_resources * res, const kernel_query & q,
                                         bool require_k_div_tile_k, bool use_autotune_cache = true) {
    kernel_selection                           sel;
    std::vector<const iluvatar_bound_kernel *> matched;
    const auto *                               bucket = get_indexed_bucket(res, q.op, q.variant);
    if (bucket != nullptr) {
        for (const iluvatar_bound_kernel * bk : *bucket) {
            if (!matches_query(*bk, q)) {
                continue;
            }
            if (require_k_div_tile_k && (q.k % static_cast<int64_t>(bk->spec.launch.tile_k) != 0)) {
                continue;
            }
            matched.push_back(bk);
        }
    } else {
        for (const iluvatar_bound_kernel & bk : kernels) {
            if (!matches_query(bk, q)) {
                continue;
            }
            if (require_k_div_tile_k && (q.k % static_cast<int64_t>(bk.spec.launch.tile_k) != 0)) {
                continue;
            }
            matched.push_back(&bk);
        }
    }
    if (matched.empty()) {
        return sel;
    }
    if (bucket == nullptr && matched.size() > 1) {
        std::sort(matched.begin(), matched.end(), kernel_rank_less);
    }
    sel.chosen = matched[0];
    sel.res    = use_autotune_cache ? res : nullptr;
    const std::string & group = sel.chosen->spec.tune.group;
    if (!group.empty()) {
        for (const iluvatar_bound_kernel * bk : matched) {
            if (bk->spec.tune.group == group && bk->spec.launch.tile_m == sel.chosen->spec.launch.tile_m) {
                sel.siblings.push_back(bk);
            }
        }
        if (sel.siblings.size() > 1) {
            sel.cache_key = group + "|" + make_shape_key(q.m, q.n, q.k, q.ne);
        }
    }
    if (sel.siblings.empty()) {
        sel.siblings.push_back(sel.chosen);
    }
    return sel;
}

kernel_selection select_w4_words_kernels(const std::vector<iluvatar_bound_kernel> & kernels,
                                         const iluvatar_runtime_resources * res, int32_t top_k_eff,
                                         int64_t num_routes, int64_t n, int64_t k, int64_t ne,
                                         bool use_autotune_cache = true) {
    kernel_query q;
    q.op         = GGML_OP_MUL_MAT_ID;
    q.dtype_dst  = GGML_TYPE_F32;
    q.dtype_src  = { GGML_TYPE_Q4_0, GGML_TYPE_F32 };
    q.variant    = "wna16_words";
    q.top_k      = top_k_eff;
    q.quant_bits = 4;
    q.group_size = 32;
    q.m          = num_routes;
    q.n          = n;
    q.k          = k;
    q.ne         = ne;

    if ((k % 512) == 0) {
        q.even_k             = 1;
        kernel_selection sel = select_kernels(kernels, res, q, use_autotune_cache);
        bool even_ok         = (sel.chosen != nullptr);
        if (even_ok) {
            for (const iluvatar_bound_kernel * sib : sel.siblings) {
                if ((k % static_cast<int64_t>(sib->spec.launch.tile_k)) != 0) {
                    even_ok = false;
                    break;
                }
            }
        }
        if (even_ok) {
            return sel;
        }
    }

    q.even_k = 0;
    return select_kernels(kernels, res, q, use_autotune_cache);
}

constexpr uint64_t k_q4_dequant_ws_cap = 256ULL << 20;

bool q4_dequant_fits_ws(int64_t m_w, int64_t k) {
    if (m_w <= 0 || k <= 0) {
        return false;
    }
    return static_cast<uint64_t>(m_w) <= k_q4_dequant_ws_cap / (2ULL * static_cast<uint64_t>(k));
}

kernel_selection select_w4_dense_fp16_kernels(const std::vector<iluvatar_bound_kernel> & kernels,
                                              const iluvatar_runtime_resources * res,
                                              int64_t m, int64_t n, int64_t k, int64_t ne,
                                              bool use_autotune_cache = true) {
    kernel_query q;
    q.op         = GGML_OP_MUL_MAT;
    q.dtype_dst  = GGML_TYPE_F32;
    q.dtype_src  = { GGML_TYPE_Q4_0, GGML_TYPE_F32 };
    q.variant    = "wna16_dense_fp16";
    q.quant_bits = 4;
    q.group_size = 32;
    q.m          = m;
    q.n          = n;
    q.k          = k;
    q.ne         = ne;

    if ((k % 1024) == 0) {
        q.even_k             = 1;
        kernel_selection sel = select_kernels(kernels, res, q, use_autotune_cache);
        bool even_ok         = (sel.chosen != nullptr);
        if (even_ok) {
            for (const iluvatar_bound_kernel * sib : sel.siblings) {
                if ((k % static_cast<int64_t>(sib->spec.launch.tile_k)) != 0) {
                    even_ok = false;
                    break;
                }
            }
        }
        if (even_ok) {
            return sel;
        }
    }

    q.even_k = 0;
    return select_kernels(kernels, res, q, use_autotune_cache);
}

kernel_selection select_q4_dequant_f16_kernels(const std::vector<iluvatar_bound_kernel> & kernels,
                                               const iluvatar_runtime_resources * res,
                                               int64_t n, int64_t k,
                                               bool use_autotune_cache = true) {
    kernel_query q;
    q.op         = GGML_OP_MUL_MAT;
    q.dtype_dst  = GGML_TYPE_F16;
    q.dtype_src  = { GGML_TYPE_Q4_0 };
    q.variant    = "dequant_q4_0_f16";
    q.quant_bits = 4;
    q.group_size = 32;
    q.m          = 1;
    q.n          = n;
    q.k          = k;
    q.ne         = n * k;

    q.even_k             = 1;
    kernel_selection sel = select_kernels(kernels, res, q, use_autotune_cache);
    bool even_ok         = (sel.chosen != nullptr);
    if (even_ok) {
        for (const iluvatar_bound_kernel * sib : sel.siblings) {
            if ((k % static_cast<int64_t>(sib->spec.launch.tile_k)) != 0) {
                even_ok = false;
                break;
            }
        }
    }
    if (even_ok) {
        return sel;
    }

    q.even_k = 0;
    return select_kernels(kernels, res, q, use_autotune_cache);
}

// CoreX SME linear_*_evenk_* kernels are compiled with constexpr unit inner strides
// (stride_ik=1, stride_wk=1, stride_on=1), i32 outer strides, tt.divisibility=4 on
// K/stride_im/stride_wn, and use_sme=3. Fall back to even_k=0 (i64 strides, use_sme=0)
// whenever any assumption is not met.
bool linear_even_k_sme_ok(int64_t m, int64_t n, int64_t k,
                          int64_t w_s0, int64_t w_s1,
                          int64_t x_s0, int64_t x_s1,
                          int64_t d_s0, int64_t d_s1) {
    if (w_s0 != 1 || x_s0 != 1 || d_s0 != 1) {
        return false;
    }
    if (k <= 0 || (k % 32) != 0) {
        return false;
    }
    if (w_s1 < 0 || x_s1 < 0 || d_s1 < 0 || (w_s1 % 4) != 0 || (x_s1 % 4) != 0) {
        return false;
    }
    if (w_s1 > static_cast<int64_t>(INT32_MAX) || x_s1 > static_cast<int64_t>(INT32_MAX) ||
        d_s1 > static_cast<int64_t>(INT32_MAX)) {
        return false;
    }
    return mul_fits_i32(n, k) && mul_fits_i32(m, k) && mul_fits_i32(m, n) &&
           mul_fits_i32(n, w_s1) && mul_fits_i32(m, x_s1) && mul_fits_i32(m, d_s1);
}

kernel_selection select_linear_f16_kernels(const std::vector<iluvatar_bound_kernel> & kernels,
                                           const iluvatar_runtime_resources * res,
                                           int64_t m, int64_t n, int64_t k, int64_t ne,
                                           int64_t dst_s0, int64_t dst_s1,
                                           bool * out_need_cast, bool use_autotune_cache = true) {
    *out_need_cast = false;
    if (linear_even_k_sme_ok(m, n, k, 1, k, 1, k, dst_s0, dst_s1)) {
        kernel_query qe;
        qe.op        = GGML_OP_MUL_MAT;
        qe.dtype_dst = GGML_TYPE_F32;
        qe.dtype_src = { GGML_TYPE_F16, GGML_TYPE_F16 };
        qe.variant   = "linear";
        qe.even_k    = 1;
        qe.m         = m;
        qe.n         = n;
        qe.k         = k;
        qe.ne        = ne;
        kernel_selection sel = select_kernels(kernels, res, qe, use_autotune_cache);
        bool even_ok         = (sel.chosen != nullptr);
        if (even_ok) {
            for (const iluvatar_bound_kernel * sib : sel.siblings) {
                if ((k % static_cast<int64_t>(sib->spec.launch.tile_k)) != 0) {
                    even_ok = false;
                    break;
                }
            }
        }
        if (even_ok) {
            return sel;
        }
    }

    if (!has_copy_kernel(kernels, res, GGML_TYPE_F16, GGML_TYPE_F32, ne)) {
        return kernel_selection{};
    }
    kernel_query qg;
    qg.op        = GGML_OP_MUL_MAT;
    qg.dtype_dst = GGML_TYPE_F16;
    qg.dtype_src = { GGML_TYPE_F16, GGML_TYPE_F16 };
    qg.variant   = "linear";
    qg.even_k    = 0;
    qg.m         = m;
    qg.n         = n;
    qg.k         = k;
    qg.ne        = ne;
    kernel_selection sel = select_kernels(kernels, res, qg, use_autotune_cache);
    *out_need_cast       = (sel.chosen != nullptr);
    return sel;
}

kernel_selection select_mv_ws_kernels(const std::vector<iluvatar_bound_kernel> & kernels,
                                      const iluvatar_runtime_resources * res,
                                      enum ggml_type w_type, int64_t m, int64_t n, int64_t k, int64_t ne,
                                      bool use_autotune_cache = true) {
    kernel_query q;
    q.op        = GGML_OP_MUL_MAT;
    q.dtype_dst = GGML_TYPE_F32;
    q.dtype_src = { w_type, GGML_TYPE_F32 };
    q.variant   = "mv_ws";
    q.m         = m;
    q.n         = n;
    q.k         = k;
    q.ne        = ne;

    q.even_k             = 1;
    kernel_selection sel = select_kernels(kernels, res, q, use_autotune_cache);
    bool even_ok         = (sel.chosen != nullptr);
    if (even_ok) {
        for (const iluvatar_bound_kernel * sib : sel.siblings) {
            if ((k % static_cast<int64_t>(sib->spec.launch.tile_k)) != 0) {
                even_ok = false;
                break;
            }
        }
    }
    if (even_ok) {
        return sel;
    }

    q.even_k = 0;
    return select_kernels(kernels, res, q, use_autotune_cache);
}

const iluvatar_bound_kernel * find_align_stage1(const std::vector<iluvatar_bound_kernel> & kernels,
                                                const iluvatar_runtime_resources * res,
                                                int64_t num_experts, int64_t num_routes, int64_t em,
                                                int64_t numel_experts) {
    const iluvatar_bound_kernel * best   = nullptr;
    const auto *                  bucket = get_indexed_bucket(res, GGML_OP_MUL_MAT_ID, nullptr);
    auto                          check  = [&](const iluvatar_bound_kernel & bk) {
        if (bk.spec.op != GGML_OP_MUL_MAT_ID || bk.spec.contract.variant != "align_stage1") {
            return;
        }
        const int64_t tpt = static_cast<int64_t>(bk.spec.launch.block_elems);
        const int64_t bss = static_cast<int64_t>(bk.spec.launch.tile_m);
        const int64_t bse = static_cast<int64_t>(bk.spec.launch.tile_n);
        if (num_experts * tpt < num_routes || num_experts * bss < em || num_experts * bse < numel_experts) {
            return;
        }
        if (best == nullptr || bk.spec.launch.block_elems < best->spec.launch.block_elems) {
            best = &bk;
        }
    };
    if (bucket != nullptr) {
        for (const iluvatar_bound_kernel * bk : *bucket) { check(*bk); }
    } else {
        for (const iluvatar_bound_kernel & bk : kernels) { check(bk); }
    }
    return best;
}

const iluvatar_bound_kernel * find_align_stage2(const std::vector<iluvatar_bound_kernel> & kernels,
                                                const iluvatar_runtime_resources * res) {
    const auto * bucket = get_indexed_bucket(res, GGML_OP_MUL_MAT_ID, nullptr);
    if (bucket != nullptr) {
        for (const iluvatar_bound_kernel * bk : *bucket) {
            if (bk->spec.op == GGML_OP_MUL_MAT_ID && bk->spec.contract.variant == "align_stage2") {
                return bk;
            }
        }
        return nullptr;
    }
    for (const iluvatar_bound_kernel & bk : kernels) {
        if (bk.spec.op == GGML_OP_MUL_MAT_ID && bk.spec.contract.variant == "align_stage2") {
            return &bk;
        }
    }
    return nullptr;
}

const iluvatar_bound_kernel * find_align_stage3(const std::vector<iluvatar_bound_kernel> & kernels,
                                                const iluvatar_runtime_resources * res,
                                                int64_t num_experts, uint32_t block_m) {
    const iluvatar_bound_kernel * best   = nullptr;
    const auto *                  bucket = get_indexed_bucket(res, GGML_OP_MUL_MAT_ID, nullptr);
    auto                          check  = [&](const iluvatar_bound_kernel & bk) {
        if (bk.spec.op != GGML_OP_MUL_MAT_ID || bk.spec.contract.variant != "align_stage3") {
            return;
        }
        if (bk.spec.launch.tile_m != block_m || static_cast<int64_t>(bk.spec.launch.block_elems) < num_experts) {
            return;
        }
        if (best == nullptr || bk.spec.launch.block_elems < best->spec.launch.block_elems) {
            best = &bk;
        }
    };
    if (bucket != nullptr) {
        for (const iluvatar_bound_kernel * bk : *bucket) { check(*bk); }
    } else {
        for (const iluvatar_bound_kernel & bk : kernels) { check(bk); }
    }
    return best;
}

const iluvatar_bound_kernel * find_align_stage4(const std::vector<iluvatar_bound_kernel> & kernels,
                                                const iluvatar_runtime_resources * res,
                                                uint32_t tokens_per_thread, uint32_t block_m) {
    const auto * bucket = get_indexed_bucket(res, GGML_OP_MUL_MAT_ID, nullptr);
    if (bucket != nullptr) {
        for (const iluvatar_bound_kernel * bk : *bucket) {
            if (bk->spec.op == GGML_OP_MUL_MAT_ID && bk->spec.contract.variant == "align_stage4" &&
                bk->spec.launch.tile_m == block_m && bk->spec.launch.block_elems == tokens_per_thread) {
                return bk;
            }
        }
        return nullptr;
    }
    for (const iluvatar_bound_kernel & bk : kernels) {
        if (bk.spec.op == GGML_OP_MUL_MAT_ID && bk.spec.contract.variant == "align_stage4" &&
            bk.spec.launch.tile_m == block_m && bk.spec.launch.block_elems == tokens_per_thread) {
            return &bk;
        }
    }
    return nullptr;
}

const iluvatar_bound_kernel * find_align_singleton(const std::vector<iluvatar_bound_kernel> & kernels,
                                                   const iluvatar_runtime_resources * res,
                                                   uint32_t block_m) {
    const auto * bucket = get_indexed_bucket(res, GGML_OP_MUL_MAT_ID, nullptr);
    if (bucket != nullptr) {
        for (const iluvatar_bound_kernel * bk : *bucket) {
            if (bk->spec.op == GGML_OP_MUL_MAT_ID && bk->spec.contract.variant == "align_singleton" &&
                bk->spec.launch.tile_m == block_m) {
                return bk;
            }
        }
        return nullptr;
    }
    for (const iluvatar_bound_kernel & bk : kernels) {
        if (bk.spec.op == GGML_OP_MUL_MAT_ID && bk.spec.contract.variant == "align_singleton" &&
            bk.spec.launch.tile_m == block_m) {
            return &bk;
        }
    }
    return nullptr;
}

static bool mul_mat_src1_cast_allowed(const ggml_tensor * op, enum ggml_type target_dt) {
    const ggml_tensor * x = op->src[1];
    if (x == nullptr || x->type == target_dt) {
        return true;
    }
    const enum ggml_prec prec_src1 = ggml_prec_get_src(op, 1);
    if (prec_src1 == GGML_PREC_UNDEFINED) {
        return true;
    }
    // Ranks in decreasing precision order: F32 (10) < BF16 (15) < F16 (20).
    int target_rank = GGML_PREC_UNDEFINED;
    switch (target_dt) {
        case GGML_TYPE_F32:  target_rank = GGML_PREC_F32;  break;
        case GGML_TYPE_BF16: target_rank = GGML_PREC_BF16; break;
        case GGML_TYPE_F16:  target_rank = GGML_PREC_F16;  break;
        default:             return false;
    }
    return target_rank <= static_cast<int>(prec_src1);
}

bool supports_mul_mat_id(const std::vector<iluvatar_bound_kernel> & kernels,
                         const iluvatar_runtime_resources * res, const ggml_tensor * op) {
    const ggml_tensor * w   = op->src[0];
    const ggml_tensor * x   = op->src[1];
    const ggml_tensor * ids = op->src[2];
    if (w == nullptr || x == nullptr || ids == nullptr || op->src[3] != nullptr || op->src[4] != nullptr ||
        op->type != GGML_TYPE_F32) {
        return false;
    }
    if (w->view_src != nullptr || w->ne[3] != 1 || x->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        op->ne[3] != 1) {
        return false;
    }
    if (!is_dense_float_type(x->type) || ids->type != GGML_TYPE_I32 || !elem_strides_valid(x) ||
        !elem_strides_valid(ids) || !elem_strides_valid(op) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (x->nb[0] != ggml_type_size(x->type) || ids->nb[0] != sizeof(int32_t) || op->nb[0] != sizeof(float)) {
        return false;
    }

    const int64_t K          = w->ne[0];
    const int64_t N          = w->ne[1];
    const int64_t E          = w->ne[2];
    const int64_t top_k      = ids->ne[0];
    const int64_t n_tokens   = ids->ne[1];
    const int64_t n_in_slots = x->ne[1];
    if (K <= 0 || N <= 0 || E <= 0 || top_k <= 0 || n_tokens <= 0) {
        return false;
    }
    if (x->ne[0] != K || x->ne[2] != n_tokens || (n_in_slots != 1 && n_in_slots != top_k) ||
        op->ne[0] != N || op->ne[1] != top_k || op->ne[2] != n_tokens) {
        return false;
    }

    const bool is_quant = is_quant_wna16_type(w->type);
    if (is_quant) {
        if (iluvatar_tensor_layout(w) == iluvatar_weight_layout::plain || (K % 32) != 0) {
            return false;
        }
    } else if (is_dense_float_type(w->type)) {
        if (iluvatar_tensor_layout(w) != iluvatar_weight_layout::plain || !ggml_is_contiguous(w)) {
            return false;
        }
    } else {
        return false;
    }

    const int32_t top_k_eff  = static_cast<int32_t>(n_in_slots == 1 ? top_k : 1);
    const int64_t num_routes = top_k * n_tokens;
    const int64_t ne         = ggml_nelements(op);
    const enum ggml_type act_dt = is_quant ? GGML_TYPE_F16 : w->type;

    if (!ggml_is_contiguous(ids) && !has_copy_kernel(kernels, res, GGML_TYPE_I32, GGML_TYPE_I32, num_routes)) {
        return false;
    }

    // Small-batch Q4_0 MoE decode fast path: direct F32 -> w4a16_words_kernel -> F32 (no align / zero-fill).
    if (w->type == GGML_TYPE_Q4_0 && n_tokens <= k_w4_words_max_m) {
        const bool x_ok = (x->type == GGML_TYPE_F32 && ggml_is_contiguous(x)) ||
                          has_copy_kernel(kernels, res, x->type, GGML_TYPE_F32, ggml_nelements(x));
        if (x_ok && select_w4_words_kernels(kernels, res, top_k_eff, num_routes, N, K, ne, /*use_autotune_cache=*/false).chosen != nullptr) {
            return true;
        }
    }

    if (!mul_mat_src1_cast_allowed(op, act_dt)) {
        return false;
    }
    if ((x->type != act_dt || !ggml_is_contiguous(x)) &&
        !has_copy_kernel(kernels, res, x->type, act_dt, ggml_nelements(x))) {
        return false;
    }

    // Prefer F32-out GEMM if bound, else act_dt-out GEMM + cast to F32.
    const iluvatar_bound_kernel * gemm_bk = nullptr;
    for (enum ggml_type out_dt : { GGML_TYPE_F32, act_dt }) {
        if (out_dt != GGML_TYPE_F32 && !has_copy_kernel(kernels, res, out_dt, GGML_TYPE_F32, ne)) {
            continue;
        }
        kernel_query q;
        q.op         = GGML_OP_MUL_MAT_ID;
        q.dtype_dst  = out_dt;
        q.dtype_src  = { w->type, act_dt };
        q.variant    = is_quant ? "wna16" : "dense";
        q.top_k      = top_k_eff;
        q.quant_bits = is_quant ? (w->type == GGML_TYPE_Q4_0 ? 4 : 8) : 0;
        q.group_size = is_quant ? 32 : 0;
        q.m          = num_routes;
        q.n          = N;
        q.k          = K;
        q.ne         = ne;
        kernel_selection sel = select_moe_gemm_kernels(kernels, res, q, /*require_k_div_tile_k=*/is_quant, /*use_autotune_cache=*/false);
        if (sel.chosen != nullptr) {
            gemm_bk = sel.chosen;
            break;
        }
    }
    if (gemm_bk == nullptr) {
        return false;
    }

    const uint32_t block_m = gemm_bk->spec.launch.tile_m;
    if (n_tokens == 1) {
        return find_align_singleton(kernels, res, block_m) != nullptr;
    }

    const int64_t em            = static_cast<int64_t>(align_up(static_cast<size_t>(num_routes + E * (block_m - 1)), block_m));
    const int64_t numel_experts = em / static_cast<int64_t>(block_m);
    const iluvatar_bound_kernel * s1 = find_align_stage1(kernels, res, E, num_routes, em, numel_experts);
    if (s1 == nullptr || find_align_stage2(kernels, res) == nullptr ||
        find_align_stage3(kernels, res, E, block_m) == nullptr ||
        find_align_stage4(kernels, res, s1->spec.launch.block_elems, block_m) == nullptr) {
        return false;
    }
    kernel_query qf;
    qf.op        = GGML_OP_FILL;
    qf.dtype_dst = GGML_TYPE_I32;
    qf.dtype_src = { GGML_TYPE_I32 };
    qf.variant   = "rank4";
    qf.ne        = (E + 1) * E;
    if (find_any_kernel(kernels, res, qf) == nullptr) {
        return false;
    }
    // Pre-zero output buffer for n_tokens > 1 so skipped expert slots (id == -1) yield 0.0f.
    kernel_query qz;
    qz.op        = GGML_OP_FILL;
    qz.dtype_dst = gemm_bk->spec.contract.dtype_dst;
    qz.dtype_src = { gemm_bk->spec.contract.dtype_dst };
    qz.variant   = "rank4";
    qz.ne        = ne;
    return find_any_kernel(kernels, res, qz) != nullptr;
}

bool supports_mul_mat(const std::vector<iluvatar_bound_kernel> & kernels,
                      const iluvatar_runtime_resources * res, const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    if (w == nullptr || x == nullptr || op->src[2] != nullptr || op->src[3] != nullptr || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (is_quant_wna16_type(w->type)) {
        if (w->view_src != nullptr || iluvatar_tensor_layout(w) == iluvatar_weight_layout::plain) {
            return false;
        }
        if (w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 || op->ne[2] != 1 || op->ne[3] != 1) {
            return false;
        }
        if (!is_dense_float_type(x->type) || !elem_strides_valid(x) || !elem_strides_valid(op) ||
            x->nb[0] != ggml_type_size(x->type) || op->nb[0] != sizeof(float)) {
            return false;
        }
        if (w->ne[0] != x->ne[0] || w->ne[1] != op->ne[0] || x->ne[1] != op->ne[1] ||
            (w->ne[0] % 32) != 0 || x->ne[1] <= 0) {
            return false;
        }
        const int64_t ne = ggml_nelements(op);
        // Q4_0 dense decode V2: FP16-VALU direct F32 -> w4a16_dense_fp16_valu_kernel -> F32 (M=1..4)
        // (internally narrows x to F16 for FP16 VALU FMA, so respect src1 precision hint)
        if (w->type == GGML_TYPE_Q4_0 &&
            mul_mat_src1_cast_allowed(op, GGML_TYPE_F16) &&
            x->ne[1] >= 1 && x->ne[1] <= k_w4_words_max_m) {
            const bool x_ok = (x->type == GGML_TYPE_F32 && ggml_is_contiguous(x)) ||
                              has_copy_kernel(kernels, res, x->type, GGML_TYPE_F32, ggml_nelements(x));
            if (x_ok && select_w4_dense_fp16_kernels(kernels, res, x->ne[1], w->ne[1], w->ne[0], ne,
                                                     /*use_autotune_cache=*/false).chosen != nullptr) {
                return true;
            }
        }
        // Q4_0 decode V1 fallback: direct F32 -> w4a16_words_kernel -> F32
        const int64_t words_v1_cap =
            (res != nullptr && res->dense_max_tokens > 0) ? (static_cast<int64_t>(res->dense_max_tokens) / 16) : 4096;
        const bool words_v1_res_ok = (res == nullptr || res->dense_expert_ids_addr != 0);
        if (w->type == GGML_TYPE_Q4_0 && words_v1_res_ok &&
            x->ne[1] <= k_w4_words_max_m && x->ne[1] <= words_v1_cap) {
            const bool x_ok = (x->type == GGML_TYPE_F32 && ggml_is_contiguous(x)) ||
                              has_copy_kernel(kernels, res, x->type, GGML_TYPE_F32, ggml_nelements(x));
            if (x_ok && select_w4_words_kernels(kernels, res, 1, x->ne[1], w->ne[1], w->ne[0], ne,
                                                /*use_autotune_cache=*/false).chosen != nullptr) {
                return true;
            }
        }
        // Q4_0 2-step prefill: dequant_q4_0_f16 -> linear F16 (does not need MoE align tables)
        if (w->type == GGML_TYPE_Q4_0 &&
            mul_mat_src1_cast_allowed(op, GGML_TYPE_F16) &&
            x->ne[1] >= k_q4_dequant_min_m && q4_dequant_fits_ws(w->ne[1], w->ne[0])) {
            const bool x_f16_ok = (x->type == GGML_TYPE_F16 && ggml_is_contiguous(x)) ||
                                  has_copy_kernel(kernels, res, x->type, GGML_TYPE_F16, ggml_nelements(x));
            int64_t dst_s[4];
            get_elem_strides(op, dst_s);
            bool lin_need_cast = false;
            if (x_f16_ok &&
                select_q4_dequant_f16_kernels(kernels, res, w->ne[1], w->ne[0],
                                              /*use_autotune_cache=*/false).chosen != nullptr &&
                select_linear_f16_kernels(kernels, res, x->ne[1], w->ne[1], w->ne[0], ne,
                                          dst_s[0], dst_s[1],
                                          &lin_need_cast, /*use_autotune_cache=*/false).chosen != nullptr) {
                return true;
            }
        }
        // Fallback: dense WNA16 via fused_moe_kernel_gptq_awq
        const bool dense_res_ok =
            res == nullptr ? (x->ne[1] <= 65536)
                           : (res->dense_sorted_ids_addr != 0 && res->dense_expert_ids_addr != 0 &&
                              res->dense_num_padded_addr != 0 && x->ne[1] <= res->dense_max_tokens);
        if (!dense_res_ok || !mul_mat_src1_cast_allowed(op, GGML_TYPE_F16)) {
            return false;
        }
        if ((x->type != GGML_TYPE_F16 || !ggml_is_contiguous(x)) &&
            !has_copy_kernel(kernels, res, x->type, GGML_TYPE_F16, ggml_nelements(x))) {
            return false;
        }
        for (enum ggml_type out_dt : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
            if (out_dt != GGML_TYPE_F32 && !has_copy_kernel(kernels, res, out_dt, GGML_TYPE_F32, ne)) {
                continue;
            }
            kernel_query q;
            q.op         = GGML_OP_MUL_MAT_ID;
            q.dtype_dst  = out_dt;
            q.dtype_src  = { w->type, GGML_TYPE_F16 };
            q.variant    = "wna16";
            q.top_k      = 1;
            q.quant_bits = w->type == GGML_TYPE_Q4_0 ? 4 : 8;
            q.group_size = 32;
            q.m          = x->ne[1];
            q.n          = w->ne[1];
            q.k          = w->ne[0];
            q.ne         = ne;
            if (select_moe_gemm_kernels(kernels, res, q, /*require_k_div_tile_k=*/true, /*use_autotune_cache=*/false).chosen != nullptr) {
                return true;
            }
        }
        return false;
    }
    if (!is_dense_float_type(w->type) || !is_dense_float_type(x->type) ||
        iluvatar_tensor_layout(w) != iluvatar_weight_layout::plain) {
        return false;
    }
    if (!elem_strides_valid(w) || !elem_strides_valid(x) || !elem_strides_valid(op)) {
        return false;
    }
    if (w->nb[0] != ggml_type_size(w->type) || x->nb[0] != ggml_type_size(x->type) ||
        op->nb[0] != ggml_type_size(op->type)) {
        return false;
    }
    if (w->ne[0] != x->ne[0] || w->ne[1] != op->ne[0] || x->ne[1] != op->ne[1] ||
        x->ne[2] != op->ne[2] || x->ne[3] != op->ne[3]) {
        return false;
    }
    if (w->ne[2] <= 0 || w->ne[3] <= 0 || x->ne[2] % w->ne[2] != 0 || x->ne[3] % w->ne[3] != 0) {
        return false;
    }

    const int64_t K   = w->ne[0];
    const int64_t M_w = w->ne[1];
    const int64_t N_x = x->ne[1];
    const int64_t b2  = x->ne[2];
    const int64_t b3  = x->ne[3];

    // Small-batch F16/BF16 decode (M=1,2): direct W(F16/BF16) x X(F32) -> Y(F32) via mv_ws_valu_kernel
    if (b2 == 1 && b3 == 1 && (N_x == 1 || N_x == 2) &&
        (w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16) && x->type == GGML_TYPE_F32) {
        if (select_mv_ws_kernels(kernels, res, w->type, N_x, M_w, K, ggml_nelements(op),
                                 /*use_autotune_cache=*/false).chosen != nullptr) {
            return true;
        }
    }

    // Check the remaining shapes against FlagGems mv_kernel, linear_kernel or bmm_kernel.
    if (b2 == 1 && b3 == 1 && N_x == 1 && x->type == GGML_TYPE_F32) {
        kernel_query q;
        q.op        = GGML_OP_MUL_MAT;
        q.dtype_dst = GGML_TYPE_F32;
        q.dtype_src = { w->type, GGML_TYPE_F32 };
        q.variant   = "mv";
        q.m         = 1;
        q.n         = M_w;
        q.k         = K;
        q.ne        = ggml_nelements(op);
        return find_any_kernel(kernels, res, q) != nullptr;
    }

    if (b2 == 1 && b3 == 1 && N_x > 1) {
        if (!mul_mat_src1_cast_allowed(op, w->type)) {
            return false;
        }
        if (x->type != w->type && !has_copy_kernel(kernels, res, x->type, w->type, ggml_nelements(x))) {
            return false;
        }
        int64_t w_s[4], x_eff_s[4], d_s[4];
        get_elem_strides(w, w_s);
        if (x->type != w->type) {
            make_contig_strides(x->ne, x_eff_s);
        } else {
            get_elem_strides(x, x_eff_s);
        }
        get_elem_strides(op, d_s);
        // Check even_k fast path first (guarded for CoreX SME unit inner strides / i32 outer strides)
        if (linear_even_k_sme_ok(N_x, M_w, K, w_s[0], w_s[1], x_eff_s[0], x_eff_s[1], d_s[0], d_s[1])) {
            kernel_query qe;
            qe.op        = GGML_OP_MUL_MAT;
            qe.dtype_dst = GGML_TYPE_F32;
            qe.dtype_src = { w->type, w->type };
            qe.variant   = "linear";
            qe.even_k    = 1;
            qe.m         = N_x;
            qe.n         = M_w;
            qe.k         = K;
            qe.ne        = ggml_nelements(op);
            kernel_selection sel_e = select_kernels(kernels, res, qe, /*use_autotune_cache=*/false);
            bool even_ok           = (sel_e.chosen != nullptr);
            if (even_ok) {
                for (const iluvatar_bound_kernel * sib : sel_e.siblings) {
                    if (K % static_cast<int64_t>(sib->spec.launch.tile_k) != 0) {
                        even_ok = false;
                        break;
                    }
                }
            }
            if (even_ok) {
                return true;
            }
        }
        // General K fallback (output dtype matches w->type; cast to F32 if needed)
        kernel_query qg;
        qg.op        = GGML_OP_MUL_MAT;
        qg.dtype_dst = w->type;
        qg.dtype_src = { w->type, w->type };
        qg.variant   = "linear";
        qg.even_k    = 0;
        qg.m         = N_x;
        qg.n         = M_w;
        qg.k         = K;
        qg.ne        = ggml_nelements(op);
        if (find_any_kernel(kernels, res, qg) == nullptr) {
            return false;
        }
        return w->type == GGML_TYPE_F32 || has_copy_kernel(kernels, res, w->type, GGML_TYPE_F32, ggml_nelements(op));
    }

    // Batched 3D/4D -> bmm_kernel
    if (!mul_mat_src1_cast_allowed(op, w->type)) {
        return false;
    }
    if (x->type != w->type && !has_copy_kernel(kernels, res, x->type, w->type, ggml_nelements(x))) {
        return false;
    }
    kernel_query qb;
    qb.op        = GGML_OP_MUL_MAT;
    qb.dtype_dst = GGML_TYPE_F32;
    qb.dtype_src = { w->type, w->type };
    qb.variant   = "bmm";
    qb.m         = N_x;
    qb.n         = M_w;
    qb.k         = K;
    qb.ne        = ggml_nelements(op);
    return find_any_kernel(kernels, res, qb) != nullptr;
}

bool plan_mul_mat(
    const std::vector<iluvatar_bound_kernel> & kernels,
    iluvatar_runtime_resources * res, const ggml_tensor * node, size_t buffer_alignment,
    size_t ws, int64_t ne, bool can_tune_op,
    std::vector<iluvatar_plan_step> & out_steps,
    std::vector<iluvatar_launch_arg> & out_args,
    std::vector<iluvatar_plan_step_meta> & out_meta,
    std::vector<iluvatar_pending_tune> & out_pending_tunes,
    size_t * out_node_ws, iluvatar_plan_build_state * plan_state) {
    const ggml_tensor * w   = node->src[0];
    const ggml_tensor * x   = node->src[1];
    const int64_t       K   = w->ne[0];
    const int64_t       M_w = w->ne[1];
    const int64_t       N_x = x->ne[1];
    const int64_t       b2  = x->ne[2];
    const int64_t       b3  = x->ne[3];

    // Quantized dense Q4_0 / Q8_0: V2 FP16-VALU decode, V1 words decode, 2-step prefill, or fused_moe_kernel_gptq_awq
    if (is_quant_wna16_type(w->type)) {
        iluvatar_weight_geometry geom;
        if (!iluvatar_tensor_weight_geometry(w, &geom)) {
            return false;
        }

        int64_t dst_s_words[4];
        get_elem_strides(node, dst_s_words);

        // Path 1: Q4_0 dense decode V2 FP16-VALU (M=1..4, zero F32<->F16 casts, no MoE align tables).
        if (w->type == GGML_TYPE_Q4_0 &&
            mul_mat_src1_cast_allowed(node, GGML_TYPE_F16) &&
            N_x >= 1 && N_x <= k_w4_words_max_m && dst_s_words[0] == 1 && b2 == 1 && b3 == 1) {
            const bool x_ok = (x->type == GGML_TYPE_F32 && ggml_is_contiguous(x)) ||
                              has_copy_kernel(kernels, res, x->type, GGML_TYPE_F32, ggml_nelements(x));
            kernel_selection wsel_v2 =
                x_ok ? select_w4_dense_fp16_kernels(kernels, res, N_x, M_w, K, ne)
                     : kernel_selection{};
            if (wsel_v2.chosen != nullptr) {
                uint64_t x_addr  = tensor_addr(x);
                bool     x_is_ws = false;
                int64_t  x_s[4];
                get_elem_strides(x, x_s);
                if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x)) {
                    const size_t x_off = ws;
                    ws = align_up(ws + static_cast<size_t>(ggml_nelements(x)) * sizeof(float), buffer_alignment);
                    int64_t cs[4];
                    make_contig_strides(x->ne, cs);
                    if (!emit_copy_step(kernels, res, node, x->type, tensor_addr(x), false, x_s,
                                        GGML_TYPE_F32, x_off, true, cs, x->ne, ggml_is_contiguous(x),
                                        &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                        return false;
                    }
                    x_addr  = x_off;
                    x_is_ws = true;
                    for (int ax = 0; ax < 4; ++ax) {
                        x_s[ax] = cs[ax];
                    }
                }

                iluvatar_step_ctx ctx;
                ctx.src0            = tensor_addr(w);
                ctx.src1            = x_addr;
                ctx.src1_is_ws      = x_is_ws;
                ctx.dst             = tensor_addr(node);
                ctx.moe_b_scale_ptr = tensor_addr(w) + geom.scales_offset;
                ctx.mm_m            = N_x;
                ctx.mm_n            = M_w;
                ctx.mm_k            = K;
                ctx.src1_s[1]       = x_s[1];
                // Repacked Q4_0 W viewed as int32[N, K/8]: stride_wn = K/8
                ctx.src0_s[1]       = geom.k_pack / 4;
                // Repacked Q4_0 Scales [N, K/32]: stride_sn = K/32
                ctx.moe_b_scale_sn  = geom.k_groups;
                ctx.dst_s[1]        = dst_s_words[1];

                if (!emit_step_from_selection(wsel_v2, ctx, node, can_tune_op, &ws, buffer_alignment,
                                              out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
                *out_node_ws = ws;
                return true;
            }
        }

        // Path 2: Small-batch Q4_0 decode V1 fallback: direct F32 -> w4a16_words_kernel -> F32.
        if (w->type == GGML_TYPE_Q4_0 && N_x <= k_w4_words_max_m &&
            res != nullptr && res->dense_expert_ids_addr != 0 &&
            N_x <= (res->dense_max_tokens / 16) && dst_s_words[0] == 1 && b2 == 1 && b3 == 1) {
            const bool x_ok = (x->type == GGML_TYPE_F32 && ggml_is_contiguous(x)) ||
                              has_copy_kernel(kernels, res, x->type, GGML_TYPE_F32, ggml_nelements(x));
            kernel_selection wsel =
                x_ok ? select_w4_words_kernels(kernels, res, /*top_k_eff=*/1, N_x, M_w, K, ne)
                     : kernel_selection{};
            if (wsel.chosen != nullptr) {
                uint64_t x_addr  = tensor_addr(x);
                bool     x_is_ws = false;
                int64_t  x_s[4];
                get_elem_strides(x, x_s);
                if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x)) {
                    const size_t x_off = ws;
                    ws = align_up(ws + static_cast<size_t>(ggml_nelements(x)) * sizeof(float), buffer_alignment);
                    int64_t cs[4];
                    make_contig_strides(x->ne, cs);
                    if (!emit_copy_step(kernels, res, node, x->type, tensor_addr(x), false, x_s,
                                        GGML_TYPE_F32, x_off, true, cs, x->ne, ggml_is_contiguous(x),
                                        &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                        return false;
                    }
                    x_addr  = x_off;
                    x_is_ws = true;
                    for (int ax = 0; ax < 4; ++ax) {
                        x_s[ax] = cs[ax];
                    }
                }

                iluvatar_step_ctx ctx;
                ctx.src0                 = tensor_addr(w);
                ctx.src1                 = x_addr;
                ctx.src1_is_ws           = x_is_ws;
                ctx.dst                  = tensor_addr(node);
                ctx.moe_b_scale_ptr      = tensor_addr(w) + geom.scales_offset;
                ctx.moe_expert_ids_ptr   = res->dense_expert_ids_addr;
                ctx.mm_n                 = M_w;
                ctx.mm_k                 = K;
                ctx.moe_num_valid_tokens = N_x;
                ctx.src1_s[1]            = x_s[1];
                // Repacked Q4_0 W viewed as int32[E=1, N, K/8]: stride_we = (K/8)*N, stride_wn = K/8
                ctx.src0_s[2]            = (geom.k_pack / 4) * M_w;
                ctx.src0_s[1]            = geom.k_pack / 4;
                // Repacked Q4_0 Scales [E=1, N, K/32]: stride_se = (K/32)*N, stride_sn = K/32
                ctx.moe_b_scale_se       = geom.k_groups * M_w;
                ctx.moe_b_scale_sn       = geom.k_groups;
                ctx.dst_s[1]             = dst_s_words[1];

                if (!emit_step_from_selection(wsel, ctx, node, can_tune_op, &ws, buffer_alignment,
                                              out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
                *out_node_ws = ws;
                return true;
            }
        }

        // Path 3: Q4_0 2-step prefill (dequant_q4_0_f16 into workspace + FlagGems linear F16).
        if (w->type == GGML_TYPE_Q4_0 && b2 == 1 && b3 == 1 &&
            N_x >= k_q4_dequant_min_m && q4_dequant_fits_ws(M_w, K)) {
            const bool x_f16_ok = (x->type == GGML_TYPE_F16 && ggml_is_contiguous(x)) ||
                                  has_copy_kernel(kernels, res, x->type, GGML_TYPE_F16, ggml_nelements(x));
            kernel_selection dq_sel  = x_f16_ok ? select_q4_dequant_f16_kernels(kernels, res, M_w, K)
                                                : kernel_selection{};
            bool need_out_cast       = false;
            kernel_selection lin_sel = (dq_sel.chosen != nullptr)
                                           ? select_linear_f16_kernels(kernels, res, N_x, M_w, K, ne,
                                                                       dst_s_words[0], dst_s_words[1],
                                                                       &need_out_cast)
                                           : kernel_selection{};
            if (dq_sel.chosen != nullptr && lin_sel.chosen != nullptr) {
                // Stage X to contiguous F16 first so any persistent cast slot is allocated before ephemeral W_f16.
                uint64_t x_addr  = 0;
                bool     x_is_ws = false;
                int64_t  x_s[4];
                if (!stage_activation_to_dtype(kernels, res, node, x, GGML_TYPE_F16, /*require_contig=*/true,
                                               plan_state, &ws, buffer_alignment, out_steps, out_args,
                                               out_meta, out_pending_tunes, &x_addr, &x_is_ws, x_s)) {
                    return false;
                }

                // Step 1: Dequantize repacked Q4_0 W -> contiguous F16 [M_w, K] in ephemeral workspace.
                const size_t w_f16_off = ws;
                ws = align_up(ws + static_cast<size_t>(M_w) * static_cast<size_t>(K) * sizeof(uint16_t),
                              buffer_alignment);

                iluvatar_step_ctx dq_ctx;
                dq_ctx.src0           = tensor_addr(w);
                dq_ctx.moe_b_scale_ptr = tensor_addr(w) + geom.scales_offset;
                dq_ctx.dst            = w_f16_off;
                dq_ctx.dst_is_ws      = true;
                dq_ctx.mm_n           = M_w;
                dq_ctx.mm_k           = K;
                dq_ctx.src0_s[1]      = geom.k_pack;
                dq_ctx.moe_b_scale_sn = geom.k_groups;
                dq_ctx.dst_s[1]       = K;

                if (!emit_step_from_selection(dq_sel, dq_ctx, node, can_tune_op, &ws, buffer_alignment,
                                              out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }

                // Step 3: Emit FlagGems F16 linear GEMM (+ optional F16 -> F32 cast).
                uint64_t out_addr  = tensor_addr(node);
                bool     out_is_ws = false;
                int64_t  out_s[4];
                if (need_out_cast) {
                    out_addr  = ws;
                    out_is_ws = true;
                    ws        = align_up(ws + static_cast<size_t>(ne) * sizeof(uint16_t), buffer_alignment);
                    make_contig_strides(node->ne, out_s);
                } else {
                    for (int ax = 0; ax < 4; ++ax) {
                        out_s[ax] = dst_s_words[ax];
                    }
                }

                iluvatar_step_ctx lin_ctx;
                lin_ctx.src0       = w_f16_off;
                lin_ctx.src0_is_ws = true;
                lin_ctx.src1       = x_addr;
                lin_ctx.src1_is_ws = x_is_ws;
                lin_ctx.dst        = out_addr;
                lin_ctx.dst_is_ws  = out_is_ws;
                lin_ctx.mm_m       = N_x;
                lin_ctx.mm_n       = M_w;
                lin_ctx.mm_k       = K;
                lin_ctx.src0_s[0]  = 1;
                lin_ctx.src0_s[1]  = K;
                lin_ctx.src1_s[0]  = x_s[0];
                lin_ctx.src1_s[1]  = x_s[1];
                lin_ctx.dst_s[0]   = out_s[0];
                lin_ctx.dst_s[1]   = out_s[1];

                if (!emit_step_from_selection(lin_sel, lin_ctx, node, can_tune_op, &ws, buffer_alignment,
                                              out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
                if (need_out_cast) {
                    if (!emit_copy_step(kernels, res, node, GGML_TYPE_F16, out_addr, true, out_s,
                                        GGML_TYPE_F32, tensor_addr(node), false, dst_s_words, node->ne,
                                        ggml_is_contiguous(node), &ws, buffer_alignment,
                                        out_steps, out_args, out_meta, out_pending_tunes)) {
                        return false;
                    }
                }
                *out_node_ws = ws;
                return true;
            }
        }

        // Path 4: Fallback to dense WNA16 via fused_moe_kernel_gptq_awq
        if (res == nullptr || res->dense_sorted_ids_addr == 0 || res->dense_expert_ids_addr == 0 ||
            res->dense_num_padded_addr == 0 || N_x > res->dense_max_tokens) {
            return false;
        }

        kernel_selection sel;
        enum ggml_type   out_dt = GGML_TYPE_F32;
        for (enum ggml_type cand_dt : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
            if (cand_dt != GGML_TYPE_F32 && !has_copy_kernel(kernels, res, cand_dt, GGML_TYPE_F32, ne)) {
                continue;
            }
            kernel_query q;
            q.op         = GGML_OP_MUL_MAT_ID;
            q.dtype_dst  = cand_dt;
            q.dtype_src  = { w->type, GGML_TYPE_F16 };
            q.variant    = "wna16";
            q.top_k      = 1;
            q.quant_bits = w->type == GGML_TYPE_Q4_0 ? 4 : 8;
            q.group_size = 32;
            q.m          = N_x;
            q.n          = M_w;
            q.k          = K;
            q.ne         = ne;
            sel          = select_moe_gemm_kernels(kernels, res, q, /*require_k_div_tile_k=*/true);
            if (sel.chosen != nullptr) {
                out_dt = cand_dt;
                break;
            }
        }
        if (sel.chosen == nullptr) {
            return false;
        }

        uint64_t x_addr  = 0;
        bool     x_is_ws = false;
        int64_t  x_s[4];
        if (!stage_activation_to_dtype(kernels, res, node, x, GGML_TYPE_F16, /*require_contig=*/true,
                                       plan_state, &ws, buffer_alignment, out_steps, out_args,
                                       out_meta, out_pending_tunes, &x_addr, &x_is_ws, x_s)) {
            return false;
        }

        const bool need_out_cast = (out_dt != GGML_TYPE_F32);
        uint64_t   out_addr      = tensor_addr(node);
        bool       out_is_ws     = false;
        int64_t    out_s[4];
        get_elem_strides(node, out_s);
        if (need_out_cast) {
            out_addr  = ws;
            out_is_ws = true;
            ws        = align_up(ws + static_cast<size_t>(ne) * ggml_type_size(out_dt), buffer_alignment);
            make_contig_strides(node->ne, out_s);
        }

        const uint32_t tile_m = sel.chosen->spec.launch.tile_m;
        const int64_t  em     = static_cast<int64_t>(align_up(static_cast<size_t>(N_x), tile_m));

        iluvatar_step_ctx ctx;
        ctx.src0                 = tensor_addr(w);
        ctx.src1                 = x_addr;
        ctx.src1_is_ws           = x_is_ws;
        ctx.dst                  = out_addr;
        ctx.dst_is_ws            = out_is_ws;
        ctx.zero_ptr             = res->zero_addr;
        ctx.moe_b_scale_ptr      = tensor_addr(w) + geom.scales_offset;
        ctx.moe_sorted_ids_ptr   = res->dense_sorted_ids_addr;
        ctx.moe_expert_ids_ptr   = res->dense_expert_ids_addr;
        ctx.moe_num_padded_ptr   = res->dense_num_padded_addr;
        ctx.mm_n                 = M_w;
        ctx.mm_k                 = K;
        ctx.moe_em               = em;
        ctx.moe_num_valid_tokens = N_x;
        ctx.src1_s[0]            = x_s[0];
        ctx.src1_s[1]            = x_s[1];
        if (geom.layout == iluvatar_weight_layout::q4_0_w4a16_g32) {
            // Repacked Q4_0 W layout [E=1, N, K/2] (K-contiguous): stride_be = (K/2)*N, stride_bk = 1, stride_bn = K/2
            ctx.src0_s[2]      = geom.k_pack * M_w;
            ctx.src0_s[0]      = 1;
            ctx.src0_s[1]      = geom.k_pack;
            // Repacked Q4_0 Scales layout [E=1, N, K/32] (K-contiguous): stride_bse = (K/32)*N, stride_bsk = 1, stride_bsn = K/32
            ctx.moe_b_scale_se = geom.k_groups * M_w;
            ctx.moe_b_scale_sk = 1;
            ctx.moe_b_scale_sn = geom.k_groups;
        } else {
            // Repacked Q8_0 W layout [E=1, K, N] (N-contiguous): stride_be = K*N, stride_bk = N, stride_bn = 1
            ctx.src0_s[2]      = geom.k_pack * M_w;
            ctx.src0_s[0]      = M_w;
            ctx.src0_s[1]      = 1;
            // Repacked Q8_0 Scales layout [E=1, K/32, N] (N-contiguous): stride_bse = (K/32)*N, stride_bsk = N, stride_bsn = 1
            ctx.moe_b_scale_se = geom.k_groups * M_w;
            ctx.moe_b_scale_sk = M_w;
            ctx.moe_b_scale_sn = 1;
        }
        ctx.dst_s[0]             = out_s[0];
        ctx.dst_s[1]             = out_s[1];

        if (!emit_step_from_selection(sel, ctx, node, can_tune_op, &ws, buffer_alignment,
                                      out_steps, out_args, out_meta, out_pending_tunes)) {
            return false;
        }
        if (need_out_cast) {
            int64_t d_real_s[4];
            get_elem_strides(node, d_real_s);
            if (!emit_copy_step(kernels, res, node, out_dt, out_addr, true, out_s,
                                GGML_TYPE_F32, tensor_addr(node), false, d_real_s, node->ne,
                                ggml_is_contiguous(node), &ws, buffer_alignment,
                                out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }
        }
        *out_node_ws = ws;
        return true;
    }

    int64_t w_s[4], x_s[4], d_s[4];
    get_elem_strides(w, w_s);
    get_elem_strides(x, x_s);
    get_elem_strides(node, d_s);

    // Small-batch F16/BF16 decode (M=1,2): direct W(F16/BF16) x X(F32) -> Y(F32) via mv_ws_valu_kernel
    if (b2 == 1 && b3 == 1 && (N_x == 1 || N_x == 2) &&
        (w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16) && x->type == GGML_TYPE_F32 &&
        w_s[0] == 1 && x_s[0] == 1 && d_s[0] == 1) {
        kernel_selection sel = select_mv_ws_kernels(kernels, res, w->type, N_x, M_w, K, ne);
        if (sel.chosen != nullptr) {
            iluvatar_step_ctx ctx;
            ctx.src0      = tensor_addr(w);
            ctx.src1      = tensor_addr(x);
            ctx.dst       = tensor_addr(node);
            ctx.mm_m      = N_x;
            ctx.mm_n      = M_w;
            ctx.mm_k      = K;
            ctx.src0_s[1] = w_s[1];
            ctx.src1_s[1] = x_s[1];
            ctx.dst_s[1]  = d_s[1];

            if (!emit_step_from_selection(sel, ctx, node, can_tune_op, &ws, buffer_alignment,
                                          out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }
            *out_node_ws = ws;
            return true;
        }
    }

    // Case A: 2D Decode GEMV (N_x == 1) -> flag_gems.ops.mv::mv_kernel (zero workspace!)
    if (b2 == 1 && b3 == 1 && N_x == 1 && x->type == GGML_TYPE_F32) {
        kernel_query q;
        q.op        = GGML_OP_MUL_MAT;
        q.dtype_dst = GGML_TYPE_F32;
        q.dtype_src = { w->type, GGML_TYPE_F32 };
        q.variant   = "mv";
        q.m         = 1;
        q.n         = M_w;
        q.k         = K;
        q.ne        = ne;
        kernel_selection sel = select_kernels(kernels, res, q);
        if (sel.chosen == nullptr) {
            return false;
        }

        iluvatar_step_ctx ctx;
        ctx.src0      = tensor_addr(w);
        ctx.src1      = tensor_addr(x);
        ctx.dst       = tensor_addr(node);
        ctx.mm_m      = 1;
        ctx.mm_n      = M_w;
        ctx.mm_k      = K;
        ctx.src0_s[0] = w_s[0];
        ctx.src0_s[1] = w_s[1];
        ctx.src1_s[0] = x_s[0];
        ctx.dst_s[0]  = d_s[0];

        if (!emit_step_from_selection(sel, ctx, node, can_tune_op, &ws, buffer_alignment,
                                      out_steps, out_args, out_meta, out_pending_tunes)) {
            return false;
        }
        *out_node_ws = ws;
        return true;
    }

    // Stage X to W's dtype in workspace if mixed-dtype (e.g. F16 weight x F32 activation)
    uint64_t x_addr  = 0;
    bool     x_is_ws = false;
    int64_t  x_eff_s[4];
    if (!stage_activation_to_dtype(kernels, res, node, x, w->type, /*require_contig=*/false,
                                   plan_state, &ws, buffer_alignment, out_steps, out_args,
                                   out_meta, out_pending_tunes, &x_addr, &x_is_ws, x_eff_s)) {
        return false;
    }

    // Default Case B: 2D Prefill GEMM -> _iluvatar/ops/linear.py::linear_kernel
    if (b2 == 1 && b3 == 1 && N_x > 1) {
        kernel_selection sel;
        bool             even_ok = false;
        if (linear_even_k_sme_ok(N_x, M_w, K, w_s[0], w_s[1], x_eff_s[0], x_eff_s[1], d_s[0], d_s[1])) {
            kernel_query qe;
            qe.op        = GGML_OP_MUL_MAT;
            qe.dtype_dst = GGML_TYPE_F32;
            qe.dtype_src = { w->type, w->type };
            qe.variant   = "linear";
            qe.even_k    = 1;
            qe.m         = N_x;
            qe.n         = M_w;
            qe.k         = K;
            qe.ne        = ne;
            sel          = select_kernels(kernels, res, qe);
            // Ensure every sibling config in even_k group divides K; else use even_k=0 fallback.
            even_ok = (sel.chosen != nullptr);
            if (even_ok) {
                for (const iluvatar_bound_kernel * sib : sel.siblings) {
                    if (K % static_cast<int64_t>(sib->spec.launch.tile_k) != 0) {
                        even_ok = false;
                        break;
                    }
                }
            }
        }

        bool need_out_cast = false;
        if (!even_ok) {
            kernel_query qg;
            qg.op        = GGML_OP_MUL_MAT;
            qg.dtype_dst = w->type;
            qg.dtype_src = { w->type, w->type };
            qg.variant   = "linear";
            qg.even_k    = 0;
            qg.m         = N_x;
            qg.n         = M_w;
            qg.k         = K;
            qg.ne        = ne;
            sel           = select_kernels(kernels, res, qg);
            need_out_cast = (w->type != GGML_TYPE_F32);
        }
        if (sel.chosen == nullptr) {
            return false;
        }

        uint64_t out_addr  = tensor_addr(node);
        bool     out_is_ws = false;
        int64_t  out_s[4];
        if (need_out_cast) {
            out_addr  = ws;
            out_is_ws = true;
            ws        = align_up(ws + static_cast<size_t>(ne) * ggml_type_size(w->type), buffer_alignment);
            make_contig_strides(node->ne, out_s);
        } else {
            for (int k = 0; k < 4; ++k) {
                out_s[k] = d_s[k];
            }
        }

        iluvatar_step_ctx ctx;
        ctx.src0       = tensor_addr(w);
        ctx.src1       = x_addr;
        ctx.src1_is_ws = x_is_ws;
        ctx.dst        = out_addr;
        ctx.dst_is_ws  = out_is_ws;
        ctx.mm_m       = N_x;
        ctx.mm_n       = M_w;
        ctx.mm_k       = K;
        ctx.src0_s[0]  = w_s[0];
        ctx.src0_s[1]  = w_s[1];
        ctx.src1_s[0]  = x_eff_s[0];
        ctx.src1_s[1]  = x_eff_s[1];
        ctx.dst_s[0]   = out_s[0];
        ctx.dst_s[1]   = out_s[1];

        if (!emit_step_from_selection(sel, ctx, node, can_tune_op, &ws,
                                      buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
            return false;
        }
        if (need_out_cast) {
            if (!emit_copy_step(kernels, res, node, w->type, out_addr, true, out_s,
                                GGML_TYPE_F32, tensor_addr(node), false, d_s, node->ne,
                                ggml_is_contiguous(node), &ws, buffer_alignment,
                                out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }
        }
        *out_node_ws = ws;
        return true;
    }

    // Default Case C: Batched 3D/4D -> flag_gems.ops.bmm::bmm_kernel
    kernel_query qb;
    qb.op        = GGML_OP_MUL_MAT;
    qb.dtype_dst = GGML_TYPE_F32;
    qb.dtype_src = { w->type, w->type };
    qb.variant   = "bmm";
    qb.m         = N_x;
    qb.n         = M_w;
    qb.k         = K;
    qb.ne        = ne;
    kernel_selection bmm_sel = select_kernels(kernels, res, qb);
    if (bmm_sel.chosen == nullptr) {
        return false;
    }

    const size_t  es_w = ggml_type_size(w->type);
    const int64_t r2   = b2 / w->ne[2];
    const int64_t r3   = b3 / w->ne[3];
    for (int64_t i3 = 0; i3 < b3; ++i3) {
        const int64_t w_i3 = i3 / r3;
        if (r2 == 1) {
            iluvatar_step_ctx ctx;
            ctx.src0       = tensor_addr(w) + static_cast<uint64_t>(w_i3) * w->nb[3];
            ctx.src1       = x_addr + static_cast<uint64_t>(i3 * x_eff_s[3]) * es_w;
            ctx.src1_is_ws = x_is_ws;
            ctx.dst        = tensor_addr(node) + static_cast<uint64_t>(i3) * node->nb[3];
            ctx.mm_m       = N_x;
            ctx.mm_n       = M_w;
            ctx.mm_k       = K;
            ctx.mm_batch   = b2;
            for (int k = 0; k < 3; ++k) {
                ctx.src0_s[k] = w_s[k];
                ctx.src1_s[k] = x_eff_s[k];
                ctx.dst_s[k]  = d_s[k];
            }
            const bool tune_here = can_tune_op && b3 == 1;
            if (!emit_step_from_selection(bmm_sel, ctx, node, tune_here, &ws, buffer_alignment,
                                          out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }
        } else {
            for (int64_t g = 0; g < w->ne[2]; ++g) {
                iluvatar_step_ctx ctx;
                ctx.src0       = tensor_addr(w) + static_cast<uint64_t>(g) * w->nb[2] +
                                 static_cast<uint64_t>(w_i3) * w->nb[3];
                ctx.src1       = x_addr + static_cast<uint64_t>((g * r2) * x_eff_s[2] + i3 * x_eff_s[3]) * es_w;
                ctx.src1_is_ws = x_is_ws;
                ctx.dst        = tensor_addr(node) + static_cast<uint64_t>(g * r2) * node->nb[2] +
                                 static_cast<uint64_t>(i3) * node->nb[3];
                ctx.mm_m       = N_x;
                ctx.mm_n       = M_w;
                ctx.mm_k       = K;
                ctx.mm_batch   = r2;
                ctx.src0_s[0]  = w_s[0];
                ctx.src0_s[1]  = w_s[1];
                ctx.src0_s[2]  = 0;  // Broadcast single KV head across r2 query heads
                for (int k = 0; k < 3; ++k) {
                    ctx.src1_s[k] = x_eff_s[k];
                    ctx.dst_s[k]  = d_s[k];
                }
                if (!emit_step_from_selection(bmm_sel, ctx, node, false, &ws, buffer_alignment,
                                              out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
            }
        }
    }
    *out_node_ws = ws;
    return true;
}

bool plan_mul_mat_id(
    const std::vector<iluvatar_bound_kernel> & kernels,
    iluvatar_runtime_resources * res, const ggml_tensor * node, size_t buffer_alignment,
    size_t ws, int64_t ne, bool can_tune_op,
    std::vector<iluvatar_plan_step> & out_steps,
    std::vector<iluvatar_launch_arg> & out_args,
    std::vector<iluvatar_plan_step_meta> & out_meta,
    std::vector<iluvatar_pending_tune> & out_pending_tunes,
    size_t * out_node_ws, iluvatar_plan_build_state * plan_state) {
    (void) plan_state;
    const ggml_tensor * w          = node->src[0];
    const ggml_tensor * x          = node->src[1];
    const ggml_tensor * ids        = node->src[2];
    const int64_t       K          = w->ne[0];
    const int64_t       N          = w->ne[1];
    const int64_t       E          = w->ne[2];
    const int64_t       top_k      = ids->ne[0];
    const int64_t       n_tokens   = ids->ne[1];
    const int64_t       n_in_slots = x->ne[1];
    const int32_t       top_k_eff  = static_cast<int32_t>(n_in_slots == 1 ? top_k : 1);
    const int64_t       num_routes = top_k * n_tokens;
    const bool          is_quant   = is_quant_wna16_type(w->type);
    const enum ggml_type act_dt    = is_quant ? GGML_TYPE_F16 : w->type;

    iluvatar_weight_geometry geom;
    if (is_quant && !iluvatar_tensor_weight_geometry(w, &geom)) {
        return false;
    }
    if (res == nullptr || res->zero_addr == 0) {
        return false;
    }

    // 0. Small-batch Q4_0 MoE decode fast path: direct F32 -> w4a16_words_kernel -> F32
    // (skips moe_align_block_size and output zero-fill; kernel handles expert < 0 directly).
    if (w->type == GGML_TYPE_Q4_0 && n_tokens <= k_w4_words_max_m) {
        const bool x_ok = (x->type == GGML_TYPE_F32 && ggml_is_contiguous(x)) ||
                          has_copy_kernel(kernels, res, x->type, GGML_TYPE_F32, ggml_nelements(x));
        kernel_selection wsel =
            x_ok ? select_w4_words_kernels(kernels, res, top_k_eff, num_routes, N, K, ne)
                 : kernel_selection{};
        if (wsel.chosen != nullptr) {
            // Stage non-contiguous ids into contiguous I32 workspace.
            uint64_t ids_addr  = tensor_addr(ids);
            bool     ids_is_ws = false;
            if (!ggml_is_contiguous(ids)) {
                const size_t ids_off = ws;
                ws = align_up(ws + static_cast<size_t>(num_routes) * sizeof(int32_t), buffer_alignment);
                int64_t ids_s[4], cs[4];
                get_elem_strides(ids, ids_s);
                make_contig_strides(ids->ne, cs);
                if (!emit_copy_step(kernels, res, node, GGML_TYPE_I32, tensor_addr(ids), false, ids_s,
                                    GGML_TYPE_I32, ids_off, true, cs, ids->ne, false,
                                    &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
                ids_addr  = ids_off;
                ids_is_ws = true;
            }

            // Stage activations x into contiguous F32 only if needed.
            uint64_t x_addr  = tensor_addr(x);
            bool     x_is_ws = false;
            if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x)) {
                const size_t x_off = ws;
                ws = align_up(ws + static_cast<size_t>(ggml_nelements(x)) * sizeof(float), buffer_alignment);
                int64_t x_s[4], cs[4];
                get_elem_strides(x, x_s);
                make_contig_strides(x->ne, cs);
                if (!emit_copy_step(kernels, res, node, x->type, tensor_addr(x), false, x_s,
                                    GGML_TYPE_F32, x_off, true, cs, x->ne, ggml_is_contiguous(x),
                                    &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
                x_addr  = x_off;
                x_is_ws = true;
            }

            iluvatar_step_ctx wctx;
            wctx.src0                 = tensor_addr(w);
            wctx.src1                 = x_addr;
            wctx.src1_is_ws           = x_is_ws;
            wctx.dst                  = tensor_addr(node);
            wctx.moe_b_scale_ptr      = tensor_addr(w) + geom.scales_offset;
            wctx.moe_expert_ids_ptr   = ids_addr;
            wctx.moe_expert_ids_is_ws = ids_is_ws;
            wctx.mm_n                 = N;
            wctx.mm_k                 = K;
            wctx.moe_num_valid_tokens = num_routes;
            wctx.src1_s[1]            = K;
            // Repacked Q4_0 W viewed as int32[E, N, K/8]: stride_we = (K/8)*N, stride_wn = K/8
            wctx.src0_s[2]            = (geom.k_pack / 4) * N;
            wctx.src0_s[1]            = geom.k_pack / 4;
            // Repacked Q4_0 Scales [E, N, K/32]: stride_se = (K/32)*N, stride_sn = K/32
            wctx.moe_b_scale_se       = geom.k_groups * N;
            wctx.moe_b_scale_sn       = geom.k_groups;
            wctx.dst_s[1]             = N;

            if (!emit_step_from_selection(wsel, wctx, node, can_tune_op, &ws, buffer_alignment,
                                          out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }
            *out_node_ws = ws;
            return true;
        }
    }

    // 1. Select MoE GEMM kernel (prefer F32 output, else act_dt + cast).
    kernel_selection gemm_sel;
    enum ggml_type   out_dt = GGML_TYPE_F32;
    for (enum ggml_type cand_dt : { GGML_TYPE_F32, act_dt }) {
        if (cand_dt != GGML_TYPE_F32 && !has_copy_kernel(kernels, res, cand_dt, GGML_TYPE_F32, ne)) {
            continue;
        }
        kernel_query q;
        q.op         = GGML_OP_MUL_MAT_ID;
        q.dtype_dst  = cand_dt;
        q.dtype_src  = { w->type, act_dt };
        q.variant    = is_quant ? "wna16" : "dense";
        q.top_k      = top_k_eff;
        q.quant_bits = is_quant ? (w->type == GGML_TYPE_Q4_0 ? 4 : 8) : 0;
        q.group_size = is_quant ? 32 : 0;
        q.m          = num_routes;
        q.n          = N;
        q.k          = K;
        q.ne         = ne;
        gemm_sel     = select_moe_gemm_kernels(kernels, res, q, /*require_k_div_tile_k=*/is_quant);
        if (gemm_sel.chosen != nullptr) {
            out_dt = cand_dt;
            break;
        }
    }
    if (gemm_sel.chosen == nullptr) {
        return false;
    }

    const uint32_t block_m = gemm_sel.chosen->spec.launch.tile_m;

    // 2. Stage non-contiguous ids (e.g. ggml_argsort_top_k view) into contiguous workspace.
    uint64_t ids_addr  = tensor_addr(ids);
    bool     ids_is_ws = false;
    if (!ggml_is_contiguous(ids)) {
        const size_t ids_off = ws;
        ws = align_up(ws + static_cast<size_t>(num_routes) * sizeof(int32_t), buffer_alignment);
        int64_t ids_s[4], cs[4];
        get_elem_strides(ids, ids_s);
        make_contig_strides(ids->ne, cs);
        if (!emit_copy_step(kernels, res, node, GGML_TYPE_I32, tensor_addr(ids), false, ids_s,
                            GGML_TYPE_I32, ids_off, true, cs, ids->ne, false,
                            &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
            return false;
        }
        ids_addr  = ids_off;
        ids_is_ws = true;
    }

    // 3. Stage activations x to contiguous [K, n_in_slots * n_tokens] of act_dt.
    uint64_t x_addr  = tensor_addr(x);
    bool     x_is_ws = false;
    if (x->type != act_dt || !ggml_is_contiguous(x)) {
        const size_t x_off = ws;
        ws = align_up(ws + static_cast<size_t>(ggml_nelements(x)) * ggml_type_size(act_dt), buffer_alignment);
        int64_t x_s[4], cs[4];
        get_elem_strides(x, x_s);
        make_contig_strides(x->ne, cs);
        if (!emit_copy_step(kernels, res, node, x->type, tensor_addr(x), false, x_s,
                            act_dt, x_off, true, cs, x->ne, ggml_is_contiguous(x),
                            &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
            return false;
        }
        x_addr  = x_off;
        x_is_ws = true;
    }

    // 4. Emit moe_align_block_size (singleton decode fast path vs 4-stage prefill pipeline).
    const int64_t em = n_tokens == 1
                           ? num_routes * static_cast<int64_t>(block_m)
                           : static_cast<int64_t>(align_up(static_cast<size_t>(num_routes + E * (block_m - 1)), block_m));
    const int64_t numel_experts = em / static_cast<int64_t>(block_m);

    const size_t off_sorted_ids = ws;
    ws = align_up(ws + static_cast<size_t>(em) * sizeof(int32_t), buffer_alignment);
    const size_t off_expert_ids = ws;
    ws = align_up(ws + static_cast<size_t>(numel_experts) * sizeof(int32_t), buffer_alignment);
    const size_t off_num_padded = ws;
    ws = align_up(ws + sizeof(int32_t), buffer_alignment);

    if (n_tokens == 1) {
        const iluvatar_bound_kernel * sing_bk = find_align_singleton(kernels, res, block_m);
        if (sing_bk == nullptr) {
            return false;
        }
        kernel_selection sing_sel;
        sing_sel.chosen = sing_bk;
        sing_sel.siblings.push_back(sing_bk);

        iluvatar_step_ctx actx;
        actx.src2                  = ids_addr;
        actx.src2_is_ws            = ids_is_ws;
        actx.moe_sorted_ids_ptr    = off_sorted_ids; actx.moe_sorted_ids_is_ws = true;
        actx.moe_expert_ids_ptr    = off_expert_ids; actx.moe_expert_ids_is_ws = true;
        actx.moe_num_padded_ptr    = off_num_padded; actx.moe_num_padded_is_ws = true;
        actx.moe_num_valid_tokens  = num_routes;
        if (!emit_step_from_selection(sing_sel, actx, node, false, &ws, buffer_alignment,
                                      out_steps, out_args, out_meta, out_pending_tunes)) {
            return false;
        }
    } else {
        const iluvatar_bound_kernel * s1 = find_align_stage1(kernels, res, E, num_routes, em, numel_experts);
        const iluvatar_bound_kernel * s2 = find_align_stage2(kernels, res);
        const iluvatar_bound_kernel * s3 = find_align_stage3(kernels, res, E, block_m);
        const iluvatar_bound_kernel * s4 =
            s1 != nullptr ? find_align_stage4(kernels, res, s1->spec.launch.block_elems, block_m) : nullptr;
        if (s1 == nullptr || s2 == nullptr || s3 == nullptr || s4 == nullptr) {
            return false;
        }

        const int64_t cumsum_elems = E + 1;
        const int64_t cnts_elems   = (E + 1) * E;
        const size_t  off_cumsum   = ws;
        ws = align_up(ws + static_cast<size_t>(cumsum_elems) * sizeof(int32_t), buffer_alignment);
        const size_t  off_cnts     = ws;
        ws = align_up(ws + static_cast<size_t>(cnts_elems) * sizeof(int32_t), buffer_alignment);

        // Zero-initialize cumsum and tokens_cnts via FlagGems FILL (i32, rank4).
        auto emit_zero_i32 = [&](size_t ws_off, int64_t count) -> bool {
            kernel_query qf;
            qf.op        = GGML_OP_FILL;
            qf.dtype_dst = GGML_TYPE_I32;
            qf.dtype_src = { GGML_TYPE_I32 };
            qf.variant   = "rank4";
            qf.ne        = count;
            kernel_selection fsel = select_kernels(kernels, res, qf);
            if (fsel.chosen == nullptr) {
                return false;
            }
            const int64_t shape[4] = { count, 1, 1, 1 };
            int64_t       cs[4];
            make_contig_strides(shape, cs);
            iluvatar_step_ctx fctx;
            fctx.src0       = ws_off; fctx.src0_is_ws = true;
            fctx.dst        = ws_off; fctx.dst_is_ws  = true;
            fctx.nelements  = count;
            fctx.op_i32_0   = 0;
            for (int ax = 0; ax < 4; ++ax) {
                fctx.ne[ax]     = shape[ax];
                fctx.src0_s[ax] = cs[ax];
                fctx.dst_s[ax]  = cs[ax];
            }
            return emit_step_from_selection(fsel, fctx, node, false, &ws, buffer_alignment,
                                            out_steps, out_args, out_meta, out_pending_tunes);
        };

        if (!emit_zero_i32(off_cumsum, cumsum_elems) || !emit_zero_i32(off_cnts, cnts_elems)) {
            return false;
        }

        iluvatar_step_ctx actx;
        actx.src2                  = ids_addr;        actx.src2_is_ws            = ids_is_ws;
        actx.moe_sorted_ids_ptr    = off_sorted_ids;  actx.moe_sorted_ids_is_ws  = true;
        actx.moe_expert_ids_ptr    = off_expert_ids;  actx.moe_expert_ids_is_ws  = true;
        actx.moe_num_padded_ptr    = off_num_padded;  actx.moe_num_padded_is_ws  = true;
        actx.moe_tokens_cnts_ptr   = off_cnts;        actx.moe_tokens_cnts_is_ws = true;
        actx.moe_cumsum_ptr        = off_cumsum;      actx.moe_cumsum_is_ws      = true;
        actx.moe_num_experts       = E;
        actx.moe_num_valid_tokens  = num_routes;
        actx.moe_numel_sorted      = em;
        actx.moe_numel_experts     = numel_experts;

        auto emit_single = [&](const iluvatar_bound_kernel * bk) -> bool {
            kernel_selection ksel;
            ksel.chosen = bk;
            ksel.siblings.push_back(bk);
            return emit_step_from_selection(ksel, actx, node, false, &ws, buffer_alignment,
                                            out_steps, out_args, out_meta, out_pending_tunes);
        };
        if (!emit_single(s1) || !emit_single(s2) || !emit_single(s3) || !emit_single(s4)) {
            return false;
        }
    }

    // 5. Emit expert GEMM (fused_moe_kernel_gptq_awq or fused_moe_kernel).
    const bool need_out_cast = (out_dt != GGML_TYPE_F32);
    uint64_t   out_addr      = tensor_addr(node);
    bool       out_is_ws     = false;
    if (need_out_cast) {
        out_addr  = ws;
        out_is_ws = true;
        ws        = align_up(ws + static_cast<size_t>(ne) * ggml_type_size(out_dt), buffer_alignment);
    }

    // For n_tokens > 1, skipped expert slots (ids == -1) are omitted by stage1/stage4,
    // so pre-zero the GEMM output buffer to match GGML MUL_MAT_ID zero-fill semantics.
    if (n_tokens > 1) {
        kernel_query qz;
        qz.op        = GGML_OP_FILL;
        qz.dtype_dst = out_dt;
        qz.dtype_src = { out_dt };
        qz.variant   = "rank4";
        qz.ne        = ne;
        kernel_selection zsel = select_kernels(kernels, res, qz);
        if (zsel.chosen == nullptr) {
            return false;
        }
        const int64_t zshape[4] = { ne, 1, 1, 1 };
        int64_t       zcs[4];
        make_contig_strides(zshape, zcs);
        iluvatar_step_ctx zctx;
        zctx.src0       = out_addr; zctx.src0_is_ws = out_is_ws;
        zctx.dst        = out_addr; zctx.dst_is_ws  = out_is_ws;
        zctx.nelements  = ne;
        zctx.op_f32_0   = 0.0f;
        for (int ax = 0; ax < 4; ++ax) {
            zctx.ne[ax]     = zshape[ax];
            zctx.src0_s[ax] = zcs[ax];
            zctx.dst_s[ax]  = zcs[ax];
        }
        if (!emit_step_from_selection(zsel, zctx, node, false, &ws, buffer_alignment,
                                      out_steps, out_args, out_meta, out_pending_tunes)) {
            return false;
        }
    }

    iluvatar_step_ctx gctx;
    gctx.src0                 = tensor_addr(w);
    gctx.src1                 = x_addr;          gctx.src1_is_ws           = x_is_ws;
    gctx.dst                  = out_addr;        gctx.dst_is_ws            = out_is_ws;
    gctx.zero_ptr             = res->zero_addr;
    gctx.moe_sorted_ids_ptr   = off_sorted_ids;  gctx.moe_sorted_ids_is_ws = true;
    gctx.moe_expert_ids_ptr   = off_expert_ids;  gctx.moe_expert_ids_is_ws = true;
    gctx.moe_num_padded_ptr   = off_num_padded;  gctx.moe_num_padded_is_ws = true;
    gctx.mm_n                 = N;
    gctx.mm_k                 = K;
    gctx.moe_em               = em;
    gctx.moe_num_valid_tokens = num_routes;
    // Contiguous activations [K, n_in_slots * n_tokens]: stride_am = K, stride_ak = 1
    gctx.src1_s[1]            = K;
    gctx.src1_s[0]            = 1;
    // Output [N, top_k, n_tokens] flattened to [num_routes, N]: stride_cm = N, stride_cn = 1
    gctx.dst_s[1]             = N;
    gctx.dst_s[0]             = 1;

    if (is_quant) {
        gctx.moe_b_scale_ptr = tensor_addr(w) + geom.scales_offset;
        if (geom.layout == iluvatar_weight_layout::q4_0_w4a16_g32) {
            // Repacked Q4_0 W layout [E, N, K/2] (K-contiguous): stride_be = (K/2)*N, stride_bk = 1, stride_bn = K/2
            gctx.src0_s[2]      = geom.k_pack * N;  // stride_be
            gctx.src0_s[0]      = 1;                // stride_bk
            gctx.src0_s[1]      = geom.k_pack;      // stride_bn
            gctx.moe_b_scale_se = geom.k_groups * N;
            gctx.moe_b_scale_sk = 1;
            gctx.moe_b_scale_sn = geom.k_groups;
        } else {
            // Repacked Q8_0 W layout [E, K, N] (N-contiguous): stride_be = K*N, stride_bk = N, stride_bn = 1
            gctx.src0_s[2]      = geom.k_pack * N;  // stride_be
            gctx.src0_s[0]      = N;                // stride_bk
            gctx.src0_s[1]      = 1;                // stride_bn
            gctx.moe_b_scale_se = geom.k_groups * N;
            gctx.moe_b_scale_sk = N;
            gctx.moe_b_scale_sn = 1;
        }
    } else {
        // GGML dense [K, N, E] contiguous: stride_be = K*N, stride_bk = 1, stride_bn = K
        gctx.src0_s[2] = K * N;
        gctx.src0_s[0] = 1;
        gctx.src0_s[1] = K;
    }

    if (!emit_step_from_selection(gemm_sel, gctx, node, can_tune_op, &ws, buffer_alignment,
                                  out_steps, out_args, out_meta, out_pending_tunes)) {
        return false;
    }
    if (need_out_cast) {
        int64_t cs[4], ds[4];
        make_contig_strides(node->ne, cs);
        get_elem_strides(node, ds);
        if (!emit_copy_step(kernels, res, node, out_dt, out_addr, true, cs,
                            GGML_TYPE_F32, tensor_addr(node), false, ds, node->ne, true,
                            &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
            return false;
        }
    }
    *out_node_ws = ws;
    return true;
}

}  // namespace flagos_iluvatar_detail
