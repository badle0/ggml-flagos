// Iluvatar BI-V150 FlashAttention (decode Split-KV, custom prefill, scheduled dirKT SME prefill v2) op lowering.

#include "flagos-iluvatar-ops-internal.h"

#include <algorithm>
#include <cmath>

namespace flagos_iluvatar_detail {

bool prefill_v2_sme_ok(const ggml_tensor * node, const ggml_tensor * q, const ggml_tensor * k,
                       const ggml_tensor * v, const ggml_tensor * mask,
                       const int64_t qs[4], const int64_t ks[4], const int64_t vs[4],
                       const int64_t mask_s[4], const int64_t ds[4]) {
    if (node == nullptr || q == nullptr || k == nullptr || v == nullptr || mask == nullptr) {
        return false;
    }
    if (q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 || node->ne[3] != 1) {
        return false;
    }
    if (mask->ne[2] != 1 || mask->ne[3] != 1) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32) {
        return false;
    }
    if ((k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_BF16) || v->type != k->type) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_F32) {
        return false;
    }
    if (qs[0] != 1 || ks[0] != 1 || vs[0] != 1 || mask_s[0] != 1 || ds[0] != 1) {
        return false;
    }

    const int64_t i32_max = static_cast<int64_t>(INT32_MAX);
    const int64_t div16_strides[] = { qs[1], qs[2], ks[1], ks[2], vs[1], vs[2], ds[1], ds[2] };
    for (int64_t s : div16_strides) {
        if (s < 0 || s > i32_max || (s % 16) != 0) {
            return false;
        }
    }
    if (mask_s[1] < 0 || mask_s[1] > i32_max) {
        return false;
    }

    const int64_t head_dim = q->ne[0];
    const int64_t n_q      = q->ne[1];
    const int64_t n_head   = q->ne[2];
    const int64_t n_kv     = k->ne[1];
    const int64_t n_hkv    = k->ne[2];
    if ((head_dim != 64 && head_dim != 128) || n_q <= 0 || n_kv <= 0 || n_head <= 0 || n_hkv <= 0 ||
        (n_head % n_hkv) != 0 || n_q > i32_max || n_kv > i32_max) {
        return false;
    }
    const int64_t group_head = n_head / n_hkv;
    if (group_head != 1 && group_head != 2 && group_head != 4 && group_head != 8) {
        return false;
    }

    auto max_off_3d_fits_i32 = [&](int64_t d2, int64_t s2, int64_t d1, int64_t s1, int64_t d0) -> bool {
        if (d2 <= 0 || d1 <= 0 || d0 <= 0 || s2 < 0 || s1 < 0) {
            return false;
        }
        if (!mul_fits_i32(d2 - 1, s2) || !mul_fits_i32(d1, s1)) {
            return false;
        }
        const int64_t o2 = (d2 - 1) * s2;
        const int64_t o1 = d1 * s1;
        return o2 <= i32_max - o1 && (o2 + o1) <= i32_max - d0;
    };

    const int64_t n_q_pad  = ((n_q + 127) / 128) * 128;
    const int64_t n_kv_pad = ((n_kv + 127) / 128) * 128;
    if (n_q_pad > i32_max || n_kv_pad > i32_max || !mul_fits_i32(n_q_pad / 128, n_kv_pad / 128)) {
        return false;
    }
    // Check max element offsets for Q[D, Q, Hq], K[D, KV, Hkv], V[D, KV, Hkv], Mask[KV, Q], Out[D, Hq, Q]
    if (!max_off_3d_fits_i32(n_head, qs[2], n_q_pad, qs[1], head_dim) ||
        !max_off_3d_fits_i32(n_hkv, ks[2], n_kv_pad, ks[1], head_dim) ||
        !max_off_3d_fits_i32(n_hkv, vs[2], n_kv_pad, vs[1], head_dim) ||
        !max_off_3d_fits_i32(1, 0, n_q_pad, mask_s[1], n_kv_pad) ||
        !max_off_3d_fits_i32(n_q_pad, ds[2], n_head, ds[1], head_dim)) {
        return false;
    }
    return true;
}

struct masked_prefill_v2_attn_match {
    kernel_selection classify;
    kernel_selection schedule;
    kernel_selection prefill;

    bool found() const {
        return classify.chosen != nullptr && schedule.chosen != nullptr && prefill.chosen != nullptr;
    }
};

masked_prefill_v2_attn_match select_masked_prefill_v2_attn(const std::vector<iluvatar_bound_kernel> & kernels,
                                                           const iluvatar_runtime_resources * res,
                                                           const ggml_tensor * node,
                                                           bool use_autotune_cache = true) {
    masked_prefill_v2_attn_match out;
    const ggml_tensor * q    = node->src[0];
    const ggml_tensor * k    = node->src[1];
    const ggml_tensor * v    = node->src[2];
    const ggml_tensor * mask = node->src[3];
    if (q == nullptr || k == nullptr || v == nullptr || mask == nullptr) {
        return out;
    }

    int64_t qs[4], ks[4], vs[4], mask_s[4], ds[4];
    get_elem_strides(q, qs);
    get_elem_strides(k, ks);
    get_elem_strides(v, vs);
    get_elem_strides(mask, mask_s);
    get_elem_strides(node, ds);
    if (!prefill_v2_sme_ok(node, q, k, v, mask, qs, ks, vs, mask_s, ds)) {
        return out;
    }

    const int64_t head_dim   = q->ne[0];
    const int64_t n_q        = q->ne[1];
    const int64_t n_head     = q->ne[2];
    const int64_t n_kv       = k->ne[1];
    const int64_t n_hkv      = k->ne[2];
    const int32_t group_head = static_cast<int32_t>(n_head / n_hkv);
    const int64_t ne         = ggml_nelements(node);

    kernel_query qc;
    qc.op        = GGML_OP_FLASH_ATTN_EXT;
    qc.dtype_dst = GGML_TYPE_F32;
    qc.dtype_src = { mask->type };
    qc.has_mask  = 1;
    qc.variant   = "mask_classify_v2";
    qc.m         = n_q;
    qc.k         = n_kv;
    qc.ne        = ne;
    kernel_selection c_sel = select_kernels(kernels, res, qc, use_autotune_cache);
    if (c_sel.chosen == nullptr) {
        return out;
    }

    kernel_query qsc;
    qsc.op        = GGML_OP_FLASH_ATTN_EXT;
    qsc.dtype_dst = GGML_TYPE_F32;
    qsc.dtype_src = {};
    qsc.variant   = "mask_schedule_v2";
    qsc.m         = n_q;
    qsc.k         = n_kv;
    qsc.ne        = ne;
    kernel_selection s_sel = select_kernels(kernels, res, qsc, use_autotune_cache);
    if (s_sel.chosen == nullptr) {
        return out;
    }

    kernel_query qp;
    qp.op         = GGML_OP_FLASH_ATTN_EXT;
    qp.dtype_dst  = GGML_TYPE_F32;
    qp.dtype_src  = { GGML_TYPE_F32, k->type, k->type, mask->type };
    qp.head_dim   = static_cast<int32_t>(head_dim);
    qp.group_head = group_head;
    qp.has_mask   = 1;
    qp.variant    = "masked_prefill_v2";
    qp.m          = n_q;
    qp.k          = n_kv;
    qp.ne         = ne;
    kernel_selection p_sel = select_kernels(kernels, res, qp, use_autotune_cache);
    if (p_sel.chosen == nullptr) {
        return out;
    }

    if (c_sel.chosen->spec.launch.tile_m != p_sel.chosen->spec.launch.tile_m ||
        c_sel.chosen->spec.launch.tile_n != p_sel.chosen->spec.launch.tile_n ||
        s_sel.chosen->spec.launch.tile_m != p_sel.chosen->spec.launch.tile_m) {
        return out;
    }

    out.classify = std::move(c_sel);
    out.schedule = std::move(s_sel);
    out.prefill  = std::move(p_sel);
    return out;
}

kernel_selection select_masked_prefill_attn(const std::vector<iluvatar_bound_kernel> & kernels,
                                            const iluvatar_runtime_resources * res,
                                            const ggml_tensor * node, bool use_autotune_cache = true) {
    kernel_selection out;
    const ggml_tensor * q    = node->src[0];
    const ggml_tensor * k    = node->src[1];
    const ggml_tensor * v    = node->src[2];
    const ggml_tensor * mask = node->src[3];
    if (q == nullptr || k == nullptr || v == nullptr || q->type != GGML_TYPE_F32 || k->type != v->type) {
        return out;
    }
    const int64_t head_dim = q->ne[0];
    const int64_t n_q      = q->ne[1];
    const int64_t n_head   = q->ne[2];
    const int64_t n_batch  = q->ne[3];
    const int64_t n_kv     = k->ne[1];
    const int64_t n_hkv    = k->ne[2];
    if (n_q <= 0 || n_kv <= 0 || n_head <= 0 || n_batch <= 0 || n_hkv <= 0 || n_head % n_hkv != 0) {
        return out;
    }
    const int32_t group_head = static_cast<int32_t>(n_head / n_hkv);
    if (head_dim != 64 && head_dim != 128 && head_dim != 256) {
        return out;
    }
    if (group_head != 1 && group_head != 2 && group_head != 4 && group_head != 8) {
        return out;
    }
    int64_t qs[4], ks[4], vs[4], ds[4];
    get_elem_strides(q, qs);
    get_elem_strides(k, ks);
    get_elem_strides(v, vs);
    get_elem_strides(node, ds);
    if (qs[0] != 1 || ks[0] != 1 || vs[0] != 1 || ds[0] != 1) {
        return out;
    }
    if (mask != nullptr) {
        int64_t ms[4];
        get_elem_strides(mask, ms);
        if (ms[0] != 1) {
            return out;
        }
    }

    kernel_query qp;
    qp.op         = GGML_OP_FLASH_ATTN_EXT;
    qp.dtype_dst  = GGML_TYPE_F32;
    qp.dtype_src  = mask != nullptr
                        ? std::vector<enum ggml_type>{ GGML_TYPE_F32, k->type, k->type, mask->type }
                        : std::vector<enum ggml_type>{ GGML_TYPE_F32, k->type, k->type };
    qp.head_dim   = static_cast<int32_t>(head_dim);
    qp.group_head = group_head;
    qp.has_mask   = mask != nullptr ? 1 : 0;
    qp.variant    = "masked_prefill";
    qp.m          = n_q;
    qp.k          = n_kv;
    qp.ne         = ggml_nelements(node);
    return select_kernels(kernels, res, qp, use_autotune_cache);
}

struct masked_decode_attn_match {
    kernel_selection splitk;
    kernel_selection reduce;
    int32_t          split_k = 0;

    bool found() const {
        return splitk.chosen != nullptr && reduce.chosen != nullptr && split_k > 0;
    }
};

masked_decode_attn_match select_masked_decode_attn(const std::vector<iluvatar_bound_kernel> & kernels,
                                                   const iluvatar_runtime_resources * res,
                                                   const ggml_tensor * node, bool use_autotune_cache = true) {
    masked_decode_attn_match out;
    const ggml_tensor * q    = node->src[0];
    const ggml_tensor * k    = node->src[1];
    const ggml_tensor * v    = node->src[2];
    const ggml_tensor * mask = node->src[3];
    if (q == nullptr || k == nullptr || v == nullptr || q->type != GGML_TYPE_F32 || k->type != v->type) {
        return out;
    }

    const int64_t head_dim = q->ne[0];
    const int64_t n_q      = q->ne[1];
    const int64_t n_head   = q->ne[2];
    const int64_t n_batch  = q->ne[3];
    const int64_t n_kv     = k->ne[1];
    const int64_t n_hkv    = k->ne[2];
    if (n_q <= 0 || n_q > k_attn_splitk_max_q || n_kv <= 0 || n_head <= 0 || n_batch <= 0 ||
        n_hkv <= 0 || n_head % n_hkv != 0) {
        return out;
    }
    const int32_t group_head = static_cast<int32_t>(n_head / n_hkv);
    if (head_dim != 64 && head_dim != 128 && head_dim != 256) {
        return out;
    }
    if (group_head != 1 && group_head != 2 && group_head != 4 && group_head != 8) {
        return out;
    }

    int64_t qs[4], ks[4], vs[4], ds[4];
    get_elem_strides(q, qs);
    get_elem_strides(k, ks);
    get_elem_strides(v, vs);
    get_elem_strides(node, ds);
    if (qs[0] != 1 || ks[0] != 1 || vs[0] != 1 || ds[0] != 1) {
        return out;
    }
    if (mask != nullptr) {
        int64_t ms[4];
        get_elem_strides(mask, ms);
        if (ms[0] != 1) {
            return out;
        }
    }

    const int64_t ne = ggml_nelements(node);

    auto try_variant = [&](const char * variant, const int32_t * sk_list, int sk_count) -> bool {
        for (int i = 0; i < sk_count; ++i) {
            const int32_t sk = sk_list[i];

            kernel_query qd;
            qd.op         = GGML_OP_FLASH_ATTN_EXT;
            qd.dtype_dst  = GGML_TYPE_F32;
            qd.dtype_src  = mask != nullptr
                                ? std::vector<enum ggml_type>{ GGML_TYPE_F32, k->type, k->type, mask->type }
                                : std::vector<enum ggml_type>{ GGML_TYPE_F32, k->type, k->type };
            qd.head_dim   = static_cast<int32_t>(head_dim);
            qd.group_head = group_head;
            qd.split_k    = sk;
            qd.has_mask   = mask != nullptr ? 1 : 0;
            qd.variant    = variant;
            qd.m          = n_q;
            qd.k          = n_kv;
            qd.ne         = ne;
            kernel_selection d_sel = select_kernels(kernels, res, qd, use_autotune_cache);
            if (d_sel.chosen == nullptr) {
                continue;
            }

            kernel_query qr;
            qr.op        = GGML_OP_FLASH_ATTN_EXT;
            qr.dtype_dst = GGML_TYPE_F32;
            qr.dtype_src = { GGML_TYPE_F32 };
            qr.head_dim  = static_cast<int32_t>(head_dim);
            qr.split_k   = sk;
            qr.variant   = "masked_decode_reduce";
            qr.m         = n_q;
            qr.k         = n_kv;
            qr.ne        = ne;
            kernel_selection r_sel = select_kernels(kernels, res, qr, use_autotune_cache);
            if (r_sel.chosen == nullptr) {
                continue;
            }

            out.splitk  = std::move(d_sel);
            out.reduce  = std::move(r_sel);
            out.split_k = sk;
            return true;
        }
        return false;
    };

    // Route 0a: GQA-grouped tl.dot Stage 1 (loads each K/V tile once per KV head).
    // Eligible for GROUP_HEAD > 1, F16/BF16 KV, and unmasked or head-broadcast mask (mask->ne[2] == 1).
    const bool try_gqa = group_head > 1 &&
                         (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_BF16) &&
                         (mask == nullptr || mask->ne[2] == 1);
    if (try_gqa) {
        int32_t gqa_pref[8] = {};
        int     n_gqa       = 0;
        auto    push_gqa    = [&](int32_t sk) {
            for (int j = 0; j < n_gqa; ++j) {
                if (gqa_pref[j] == sk) {
                    return;
                }
            }
            if (n_gqa < 8) {
                gqa_pref[n_gqa++] = sk;
            }
        };
        if (n_kv >= 16384) {
            if (n_q == 1) {
                push_gqa(128); push_gqa(64); push_gqa(32); push_gqa(16); push_gqa(8); push_gqa(4); push_gqa(1);
            } else {
                push_gqa(64); push_gqa(128); push_gqa(32); push_gqa(16); push_gqa(8); push_gqa(4); push_gqa(1);
            }
        } else if (n_kv >= 1024) {
            push_gqa(16); push_gqa(32); push_gqa(64); push_gqa(8); push_gqa(4); push_gqa(1);
        } else if (n_kv >= 256) {
            push_gqa(4); push_gqa(16); push_gqa(8); push_gqa(1);
        } else {
            push_gqa(1); push_gqa(4);
        }
        if (try_variant("masked_decode_gqa_splitk", gqa_pref, n_gqa)) {
            return out;
        }
    }

    // Route 0b: Per-Q-head Stage 1 fallback (g == 1, F32 KV, per-head mask,
    // or older bundles without masked_decode_gqa_splitk).
    int32_t sk_pref[6] = {};
    int     n_pref     = 0;
    auto    push_sk    = [&](int32_t sk) {
        for (int j = 0; j < n_pref; ++j) {
            if (sk_pref[j] == sk) {
                return;
            }
        }
        if (n_pref < 6) {
            sk_pref[n_pref++] = sk;
        }
    };
    if (n_kv >= 4096) {
        push_sk(32); push_sk(16); push_sk(8); push_sk(4); push_sk(1);
    } else if (n_kv >= 1024) {
        push_sk(8); push_sk(4); push_sk(1);
    } else if (n_kv >= 256) {
        push_sk(4); push_sk(8); push_sk(1);
    } else {
        push_sk(1); push_sk(4);
    }
    try_variant("masked_decode_splitk", sk_pref, n_pref);
    return out;
}

bool supports_flash_attn(const std::vector<iluvatar_bound_kernel> & kernels,
                         const iluvatar_runtime_resources * res, const ggml_tensor * op) {
    const ggml_tensor * q    = op->src[0];
    const ggml_tensor * k    = op->src[1];
    const ggml_tensor * v    = op->src[2];
    const ggml_tensor * mask = op->src[3];
    const ggml_tensor * sink = op->src[4];
    if (q == nullptr || k == nullptr || v == nullptr || sink != nullptr ||
        op->src[5] != nullptr || op->src[6] != nullptr || op->src[7] != nullptr) {
        return false;
    }
    if (op->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 || k->type != v->type) {
        return false;
    }
    if (!is_dense_float_type(k->type) || !elem_strides_valid(q) || !elem_strides_valid(k) ||
        !elem_strides_valid(v) || !elem_strides_valid(op)) {
        return false;
    }
    if (mask != nullptr && ((mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_F32) || !elem_strides_valid(mask))) {
        return false;
    }
    const float max_bias      = op_param_f32(op, 1);
    const float logit_softcap = op_param_f32(op, 2);
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    const int64_t head_dim = q->ne[0];
    const int64_t n_q      = q->ne[1];
    const int64_t n_head   = q->ne[2];
    const int64_t n_batch  = q->ne[3];
    const int64_t n_kv     = k->ne[1];
    const int64_t n_hkv    = k->ne[2];
    if (head_dim != k->ne[0] || head_dim != v->ne[0] || n_kv != v->ne[1] || n_hkv != v->ne[2] ||
        n_batch != k->ne[3] || n_batch != v->ne[3] || n_hkv <= 0 || n_head % n_hkv != 0) {
        return false;
    }
    const int32_t group_head = static_cast<int32_t>(n_head / n_hkv);
    if (mask != nullptr) {
        if (mask->ne[0] < n_kv || mask->ne[1] < n_q ||
            (mask->ne[2] != 1 && mask->ne[2] != n_head) ||
            (mask->ne[3] != 1 && mask->ne[3] != n_batch)) {
            return false;
        }
    }

    // Route 0: Masked / unmasked Split-KV decode (Q_CTX <= max_q) -> masked_decode_splitk + masked_decode_reduce
    if (select_masked_decode_attn(kernels, res, op, /*use_autotune_cache=*/false).found()) {
        return true;
    }

    // Route 1: Unmasked decode (Q_CTX == 1, F16/BF16 KV) -> _attn_decode_splitk + _attn_decode_reduce
    if (mask == nullptr && n_q == 1 && (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_BF16)) {
        const int32_t sk_candidates[] = { 8, 4, 1 };
        for (int32_t sk : sk_candidates) {
            if (sk > n_kv || (n_kv < 64 && sk > 1)) {
                continue;
            }
            kernel_query qd;
            qd.op         = GGML_OP_FLASH_ATTN_EXT;
            qd.dtype_dst  = GGML_TYPE_F32;
            qd.dtype_src  = { GGML_TYPE_F32, k->type, k->type };
            qd.head_dim   = static_cast<int32_t>(head_dim);
            qd.group_head = group_head;
            qd.split_k    = sk;
            qd.has_mask   = 0;
            qd.variant    = "decode_splitk";
            qd.k          = n_kv;
            qd.ne         = ggml_nelements(op);

            kernel_query qr;
            qr.op        = GGML_OP_FLASH_ATTN_EXT;
            qr.dtype_dst = GGML_TYPE_F32;
            qr.dtype_src = { GGML_TYPE_F32 };
            qr.head_dim  = static_cast<int32_t>(head_dim);
            qr.split_k   = sk;
            qr.variant   = "decode_reduce";
            qr.ne        = ggml_nelements(op);
            if (find_any_kernel(kernels, res, qd) != nullptr && find_any_kernel(kernels, res, qr) != nullptr) {
                return true;
            }
        }
    }

    // Scheduled dirKT + CoreX SME Prefill FlashAttention v2 (classify -> schedule -> prefill)
    if (select_masked_prefill_v2_attn(kernels, res, op, /*use_autotune_cache=*/false).found()) {
        return true;
    }

    // Custom NaN-safe tile-skipping prefill FlashAttention (zero workspace copies)
    if (select_masked_prefill_attn(kernels, res, op, /*use_autotune_cache=*/false).chosen != nullptr) {
        return true;
    }

    // Route 2: Prefill / masked decode -> _attn_fwd_prefill (master) or ops.attention::_attn_fwd (5.4.0, prefill_log2e)
    kernel_query qp;
    qp.op         = GGML_OP_FLASH_ATTN_EXT;
    qp.dtype_dst  = GGML_TYPE_F32;
    qp.dtype_src  = mask != nullptr ? std::vector<enum ggml_type>{ k->type, k->type, k->type, mask->type }
                                    : std::vector<enum ggml_type>{ k->type, k->type, k->type };
    qp.head_dim   = static_cast<int32_t>(head_dim);
    qp.group_head = group_head;
    qp.has_mask   = mask != nullptr ? 1 : 0;
    qp.variant    = "prefill";
    qp.k          = n_kv;
    qp.ne         = ggml_nelements(op);

    const iluvatar_bound_kernel * p_bk      = find_any_kernel(kernels, res, qp);
    bool                          is_log2e  = false;
    if (p_bk == nullptr) {
        qp.variant = "prefill_log2e";
        if (mask == nullptr) {
            // Work around CoreX BI-V150 LLVM mis-folding exp2(-inf - m_ij) -> 1.0 in FlagGems
            // ops.attention::_attn_fwd when HAS_ATTN_MASK=False (leaving l_i = 1.0 + sum(p)):
            // prefer the HAS_ATTN_MASK=True (mf16) kernel with a zero-stride broadcast of zero_addr.
            kernel_query qm = qp;
            qm.has_mask     = 1;
            qm.dtype_src    = { k->type, k->type, k->type, GGML_TYPE_F16 };
            p_bk            = find_any_kernel(kernels, res, qm);
        }
        if (p_bk == nullptr) {
            p_bk = find_any_kernel(kernels, res, qp);
        }
        is_log2e = (p_bk != nullptr);
    }
    if (p_bk == nullptr) {
        return false;
    }
    if (q->type != k->type && !has_copy_kernel(kernels, res, q->type, k->type, ggml_nelements(q))) {
        return false;
    }
    if (mask != nullptr) {
        if (is_log2e) {
            // FlagGems 5.4.0 ops.attention::_attn_fwd (STAGE=1) adds attn_mask after multiplying qk by LOG2E;
            // pre-scale the mask by LOG2E via FlagGems SCALE rank4 so arbitrary finite biases stay exact.
            kernel_query qsc;
            qsc.op                   = GGML_OP_SCALE;
            qsc.dtype_dst            = mask->type;
            qsc.dtype_src            = { mask->type };
            qsc.require_zero_bias_ok = true;
            qsc.variant              = "rank4";
            qsc.ne                   = n_kv * n_q * mask->ne[2] * mask->ne[3];
            if (find_any_kernel(kernels, res, qsc) == nullptr) {
                return false;
            }
        } else if (n_q > 1 && (n_q % static_cast<int64_t>(p_bk->spec.launch.tile_m) != 0)) {
            // Needs fill + copy to pad mask rows safely against _iluvatar _attn_fwd_inner mask load.
            kernel_query qf;
            qf.op        = GGML_OP_FILL;
            qf.dtype_dst = mask->type;
            qf.dtype_src = { mask->type };
            qf.variant   = "rank4";
            if (find_any_kernel(kernels, res, qf) == nullptr ||
                !has_copy_kernel(kernels, res, mask->type, mask->type, ggml_nelements(mask))) {
                return false;
            }
        }
    }
    int64_t ks[4], vs[4];
    get_elem_strides(k, ks);
    get_elem_strides(v, vs);
    if ((ks[2] != vs[2] || ks[3] != vs[3]) && !has_copy_kernel(kernels, res, v->type, v->type, ggml_nelements(v))) {
        return false;
    }
    return true;
}

bool plan_flash_attn(
    const std::vector<iluvatar_bound_kernel> & kernels,
    iluvatar_runtime_resources * res, const ggml_tensor * node, size_t buffer_alignment,
    size_t ws, int64_t ne, bool can_tune_op,
    std::vector<iluvatar_plan_step> & out_steps,
    std::vector<iluvatar_launch_arg> & out_args,
    std::vector<iluvatar_plan_step_meta> & out_meta,
    std::vector<iluvatar_pending_tune> & out_pending_tunes,
    size_t * out_node_ws, iluvatar_plan_build_state * plan_state) {
    const ggml_tensor * q    = node->src[0];
    const ggml_tensor * k    = node->src[1];
    const ggml_tensor * v    = node->src[2];
    const ggml_tensor * mask = node->src[3];

    const int64_t head_dim   = q->ne[0];
    const int64_t n_q        = q->ne[1];
    const int64_t n_head     = q->ne[2];
    const int64_t n_batch    = q->ne[3];
    const int64_t n_kv       = k->ne[1];
    const int64_t n_hkv      = k->ne[2];
    const int32_t group_head = static_cast<int32_t>(n_head / n_hkv);
    const float   sm_scale   = op_param_f32(node, 0);

    int64_t qs[4], ks[4], vs[4], ds[4];
    get_elem_strides(q, qs);
    get_elem_strides(k, ks);
    get_elem_strides(v, vs);
    get_elem_strides(node, ds);

    // Route 0: Masked / unmasked Split-KV decode (Q_CTX <= max_q) -> masked_decode_splitk + masked_decode_reduce
    {
        const masked_decode_attn_match m_match = select_masked_decode_attn(kernels, res, node);
        if (m_match.found()) {
            const int32_t sk     = m_match.split_k;
            const int64_t n_rows = n_q * n_batch * n_head;

            const size_t off_pout = ws;
            ws = align_up(ws + static_cast<size_t>(n_rows * sk * head_dim) * sizeof(float), buffer_alignment);
            const size_t off_pl = ws;
            ws = align_up(ws + static_cast<size_t>(n_rows * sk) * sizeof(float), buffer_alignment);
            const size_t off_pm = ws;
            ws = align_up(ws + static_cast<size_t>(n_rows * sk) * sizeof(float), buffer_alignment);

            int64_t mask_s[4] = { 0, 0, 0, 0 };
            if (mask != nullptr) {
                get_elem_strides(mask, mask_s);
                if (mask->ne[2] == 1 && n_head > 1) { mask_s[2] = 0; }
                if (mask->ne[3] == 1 && n_batch > 1) { mask_s[3] = 0; }
            }

            iluvatar_step_ctx ctx;
            ctx.src0          = tensor_addr(q);
            ctx.src1          = tensor_addr(k);
            ctx.src2          = tensor_addr(v);
            ctx.src3          = mask != nullptr ? tensor_addr(mask) : tensor_addr(q);
            ctx.dst           = tensor_addr(node);
            ctx.attn_pout_ptr = off_pout; ctx.attn_pout_is_ws = true;
            ctx.attn_pl_ptr   = off_pl;   ctx.attn_pl_is_ws   = true;
            ctx.attn_pm_ptr   = off_pm;   ctx.attn_pm_is_ws   = true;
            ctx.attn_sm_scale = sm_scale;
            ctx.attn_z        = n_batch;
            ctx.attn_q_heads  = n_head;
            ctx.attn_kv_heads = n_hkv;
            ctx.attn_q_ctx    = n_q;
            ctx.attn_kv_ctx   = n_kv;
            for (int ax = 0; ax < 4; ++ax) {
                ctx.src0_s[ax] = qs[ax];
                ctx.src1_s[ax] = ks[ax];
                ctx.src2_s[ax] = vs[ax];
                ctx.src3_s[ax] = mask_s[ax];
                ctx.dst_s[ax]  = ds[ax];
            }

            if (!emit_step_from_selection(m_match.splitk, ctx, node, can_tune_op, &ws, buffer_alignment,
                                          out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }
            if (!emit_step_from_selection(m_match.reduce, ctx, node, false, &ws, buffer_alignment,
                                          out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }
            *out_node_ws = ws;
            return true;
        }
    }

    // Route 1: Unmasked Decode (Q_CTX == 1, F16/BF16 KV) -> _attn_decode_splitk + _attn_decode_reduce
    if (mask == nullptr && n_q == 1 && (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_BF16)) {
        const int32_t sk_candidates[] = { 8, 4, 1 };
        for (int32_t sk : sk_candidates) {
            if (sk > n_kv || (n_kv < 64 && sk > 1)) {
                continue;
            }
            kernel_query qd;
            qd.op         = GGML_OP_FLASH_ATTN_EXT;
            qd.dtype_dst  = GGML_TYPE_F32;
            qd.dtype_src  = { GGML_TYPE_F32, k->type, k->type };
            qd.head_dim   = static_cast<int32_t>(head_dim);
            qd.group_head = group_head;
            qd.split_k    = sk;
            qd.has_mask   = 0;
            qd.variant    = "decode_splitk";
            qd.k          = n_kv;
            qd.ne         = ne;
            kernel_selection d_sel = select_kernels(kernels, res, qd);

            kernel_query qr;
            qr.op        = GGML_OP_FLASH_ATTN_EXT;
            qr.dtype_dst = GGML_TYPE_F32;
            qr.dtype_src = { GGML_TYPE_F32 };
            qr.head_dim  = static_cast<int32_t>(head_dim);
            qr.split_k   = sk;
            qr.variant   = "decode_reduce";
            qr.ne        = ne;
            kernel_selection r_sel = select_kernels(kernels, res, qr);

            if (d_sel.chosen != nullptr && r_sel.chosen != nullptr) {
                const size_t off_pout = ws;
                ws = align_up(ws + static_cast<size_t>(n_batch * n_head * sk * head_dim) * sizeof(float), buffer_alignment);
                const size_t off_pl = ws;
                ws = align_up(ws + static_cast<size_t>(n_batch * n_head * sk) * sizeof(float), buffer_alignment);
                const size_t off_pm = ws;
                ws = align_up(ws + static_cast<size_t>(n_batch * n_head * sk) * sizeof(float), buffer_alignment);
                const size_t off_m = ws;
                ws = align_up(ws + static_cast<size_t>(n_batch * n_head) * sizeof(float), buffer_alignment);

                iluvatar_step_ctx ctx;
                ctx.src0            = tensor_addr(q);
                ctx.src1            = tensor_addr(k);
                ctx.src2            = tensor_addr(v);
                ctx.dst             = tensor_addr(node);
                ctx.attn_pout_ptr   = off_pout; ctx.attn_pout_is_ws = true;
                ctx.attn_pl_ptr     = off_pl;   ctx.attn_pl_is_ws   = true;
                ctx.attn_pm_ptr     = off_pm;   ctx.attn_pm_is_ws   = true;
                ctx.attn_m_ptr      = off_m;    ctx.attn_m_is_ws    = true;
                ctx.attn_sm_scale   = sm_scale;
                ctx.attn_z          = n_batch;
                ctx.attn_q_heads    = n_head;
                ctx.attn_kv_heads   = n_hkv;
                ctx.attn_q_ctx      = 1;
                ctx.attn_kv_ctx     = n_kv;
                ctx.attn_op_sd      = 1;
                ctx.attn_op_ss      = head_dim;
                ctx.attn_op_sh      = static_cast<int64_t>(sk) * head_dim;
                ctx.attn_op_sb      = n_head * static_cast<int64_t>(sk) * head_dim;
                for (int ax = 0; ax < 4; ++ax) {
                    ctx.src0_s[ax] = qs[ax];
                    ctx.src1_s[ax] = ks[ax];
                    ctx.src2_s[ax] = vs[ax];
                    ctx.dst_s[ax]  = ds[ax];
                }

                if (!emit_step_from_selection(d_sel, ctx, node, can_tune_op, &ws, buffer_alignment,
                                              out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
                if (!emit_step_from_selection(r_sel, ctx, node, false, &ws, buffer_alignment,
                                              out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
                *out_node_ws = ws;
                return true;
            }
        }
    }

    // Scheduled dirKT + CoreX SME Prefill FlashAttention v2 (classify -> schedule -> prefill)
    {
        const masked_prefill_v2_attn_match v2_match = select_masked_prefill_v2_attn(kernels, res, node);
        if (v2_match.found()) {
            const uint32_t tile_m = v2_match.prefill.chosen->spec.launch.tile_m;
            const uint32_t tile_n = v2_match.prefill.chosen->spec.launch.tile_n;
            const int64_t  nqb    = static_cast<int64_t>(cdiv_u32(n_q, tile_m));
            const int64_t  nkb    = static_cast<int64_t>(cdiv_u32(n_kv, tile_n));

            int64_t mask_s[4] = { 0, 0, 0, 0 };
            get_elem_strides(mask, mask_s);

            const size_t zr_bytes = static_cast<size_t>(nqb * 3) * sizeof(int32_t);
            const size_t pi_bytes = static_cast<size_t>(nqb * nkb) * sizeof(int32_t);
            const size_t tt_bytes = static_cast<size_t>(nqb * nkb) * sizeof(uint8_t);

            const bool can_cache_sched = (plan_state != nullptr && mask != nullptr);
            const bool sched_hit = can_cache_sched &&
                                   plan_state->has_mask_sched &&
                                   plan_state->mask_addr == tensor_addr(mask) &&
                                   plan_state->mask_dt == mask->type &&
                                   plan_state->mask_s1 == mask_s[1] &&
                                   plan_state->mask_q_ctx == n_q &&
                                   plan_state->mask_kv_ctx == n_kv &&
                                   plan_state->mask_tile_m == tile_m &&
                                   plan_state->mask_tile_n == tile_n;

            size_t tile_type_off   = 0;
            size_t zero_range_off  = 0;
            size_t partial_idx_off = 0;

            if (sched_hit) {
                zero_range_off  = plan_state->mask_zero_range_off;
                partial_idx_off = plan_state->mask_partial_idx_off;
            } else if (can_cache_sched) {
                if (plan_state->mask_zero_range_cap >= zr_bytes &&
                    plan_state->mask_partial_idx_cap >= pi_bytes) {
                    zero_range_off  = plan_state->mask_zero_range_off;
                    partial_idx_off = plan_state->mask_partial_idx_off;
                } else {
                    zero_range_off                 = plan_state->persistent_ws_end;
                    plan_state->persistent_ws_end  = align_up(zero_range_off + zr_bytes, buffer_alignment);
                    partial_idx_off                = plan_state->persistent_ws_end;
                    plan_state->persistent_ws_end  = align_up(partial_idx_off + pi_bytes, buffer_alignment);
                    plan_state->mask_zero_range_off  = zero_range_off;
                    plan_state->mask_zero_range_cap  = zr_bytes;
                    plan_state->mask_partial_idx_off = partial_idx_off;
                    plan_state->mask_partial_idx_cap = pi_bytes;
                    if (ws < plan_state->persistent_ws_end) {
                        ws = plan_state->persistent_ws_end;
                    }
                }
                tile_type_off = ws;
                ws            = align_up(ws + tt_bytes, buffer_alignment);
            } else {
                tile_type_off   = ws;
                ws              = align_up(ws + tt_bytes, buffer_alignment);
                zero_range_off  = ws;
                ws              = align_up(ws + zr_bytes, buffer_alignment);
                partial_idx_off = ws;
                ws              = align_up(ws + pi_bytes, buffer_alignment);
            }

            iluvatar_step_ctx ctx;
            ctx.src0             = tensor_addr(q);
            ctx.src1             = tensor_addr(k);
            ctx.src2             = tensor_addr(v);
            ctx.src3             = tensor_addr(mask);
            ctx.dst              = tensor_addr(node);
            ctx.attn_tile_type   = tile_type_off;
            ctx.attn_zero_range  = zero_range_off;
            ctx.attn_partial_idx = partial_idx_off;
            ctx.attn_sched_in_ws = true;
            ctx.attn_sm_scale    = sm_scale;
            ctx.attn_z           = n_batch;
            ctx.attn_q_heads     = n_head;
            ctx.attn_kv_heads    = n_hkv;
            ctx.attn_q_ctx       = n_q;
            ctx.attn_kv_ctx      = n_kv;
            ctx.attn_n_kv_blocks = nkb;
            for (int ax = 0; ax < 4; ++ax) {
                ctx.src0_s[ax] = qs[ax];
                ctx.src1_s[ax] = ks[ax];
                ctx.src2_s[ax] = vs[ax];
                ctx.src3_s[ax] = mask_s[ax];
                ctx.dst_s[ax]  = ds[ax];
            }

            if (!sched_hit) {
                if (!emit_step_from_selection(v2_match.classify, ctx, node, false, &ws, buffer_alignment,
                                              out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
                if (!emit_step_from_selection(v2_match.schedule, ctx, node, false, &ws, buffer_alignment,
                                              out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
                if (can_cache_sched) {
                    plan_state->has_mask_sched = true;
                    plan_state->mask_addr      = tensor_addr(mask);
                    plan_state->mask_bytes     = tensor_span_bytes(mask);
                    plan_state->mask_dt        = mask->type;
                    plan_state->mask_s1        = mask_s[1];
                    plan_state->mask_q_ctx     = n_q;
                    plan_state->mask_kv_ctx    = n_kv;
                    plan_state->mask_tile_m    = tile_m;
                    plan_state->mask_tile_n    = tile_n;
                }
            }
            if (!emit_step_from_selection(v2_match.prefill, ctx, node, can_tune_op, &ws, buffer_alignment,
                                          out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }
            *out_node_ws = ws;
            return true;
        }
    }

    // Custom NaN-safe tile-skipping prefill FlashAttention (direct FP32 Q/Out, zero workspace copies)
    {
        const kernel_selection mp_sel = select_masked_prefill_attn(kernels, res, node);
        if (mp_sel.chosen != nullptr) {
            int64_t mask_s[4] = { 0, 0, 0, 0 };
            if (mask != nullptr) {
                get_elem_strides(mask, mask_s);
                if (mask->ne[2] == 1 && n_head > 1) { mask_s[2] = 0; }
                if (mask->ne[3] == 1 && n_batch > 1) { mask_s[3] = 0; }
            }
            iluvatar_step_ctx ctx;
            ctx.src0          = tensor_addr(q);
            ctx.src1          = tensor_addr(k);
            ctx.src2          = tensor_addr(v);
            ctx.src3          = mask != nullptr ? tensor_addr(mask) : tensor_addr(q);
            ctx.dst           = tensor_addr(node);
            ctx.attn_sm_scale = sm_scale;
            ctx.attn_z        = n_batch;
            ctx.attn_q_heads  = n_head;
            ctx.attn_kv_heads = n_hkv;
            ctx.attn_q_ctx    = n_q;
            ctx.attn_kv_ctx   = n_kv;
            for (int ax = 0; ax < 4; ++ax) {
                ctx.src0_s[ax] = qs[ax];
                ctx.src1_s[ax] = ks[ax];
                ctx.src2_s[ax] = vs[ax];
                ctx.src3_s[ax] = mask_s[ax];
                ctx.dst_s[ax]  = ds[ax];
            }
            if (!emit_step_from_selection(mp_sel, ctx, node, can_tune_op, &ws, buffer_alignment,
                                          out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }
            *out_node_ws = ws;
            return true;
        }
    }

    // Route 2: Prefill / masked decode -> _attn_fwd_prefill (master) or ops.attention::_attn_fwd (5.4.0, prefill_log2e)
    kernel_query qp;
    qp.op         = GGML_OP_FLASH_ATTN_EXT;
    qp.dtype_dst  = GGML_TYPE_F32;
    qp.dtype_src  = mask != nullptr ? std::vector<enum ggml_type>{ k->type, k->type, k->type, mask->type }
                                    : std::vector<enum ggml_type>{ k->type, k->type, k->type };
    qp.head_dim   = static_cast<int32_t>(head_dim);
    qp.group_head = group_head;
    qp.has_mask   = mask != nullptr ? 1 : 0;
    qp.variant    = "prefill";
    qp.k          = n_kv;
    qp.ne         = ne;
    kernel_selection p_sel             = select_kernels(kernels, res, qp);
    bool             is_log2e          = false;
    bool             use_zero_f16_mask = false;
    if (p_sel.chosen == nullptr) {
        qp.variant = "prefill_log2e";
        if (mask == nullptr && res != nullptr && res->zero_addr != 0) {
            // Work around CoreX BI-V150 exp2(-inf - m_ij) -> 1.0 bug in HAS_ATTN_MASK=False
            // ops.attention::_attn_fwd (l_i = 1.0 + sum(p)) by broadcasting a zero FP16 mask.
            kernel_query qm = qp;
            qm.has_mask     = 1;
            qm.dtype_src    = { k->type, k->type, k->type, GGML_TYPE_F16 };
            p_sel           = select_kernels(kernels, res, qm);
            if (p_sel.chosen != nullptr) {
                use_zero_f16_mask = true;
            }
        }
        if (p_sel.chosen == nullptr) {
            p_sel = select_kernels(kernels, res, qp);
        }
        is_log2e = (p_sel.chosen != nullptr);
    }
    if (p_sel.chosen == nullptr) {
        return false;
    }

    // Stage Q to K's dtype when mixed (e.g. Q: F32, K/V: F16)
    uint64_t q_addr  = tensor_addr(q);
    bool     q_is_ws = false;
    int64_t  q_eff_s[4];
    for (int ax = 0; ax < 4; ++ax) {
        q_eff_s[ax] = qs[ax];
    }
    if (q->type != k->type) {
        const size_t q_off = ws;
        ws = align_up(ws + static_cast<size_t>(ggml_nelements(q)) * ggml_type_size(k->type), buffer_alignment);
        make_contig_strides(q->ne, q_eff_s);
        if (!emit_copy_step(kernels, res, node, q->type, tensor_addr(q), false, qs,
                            k->type, q_off, true, q_eff_s, q->ne, ggml_is_contiguous(q),
                            &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
            return false;
        }
        q_addr  = q_off;
        q_is_ws = true;
    }

    // Upstream _attn_fwd_prefill invariant: kv_offset uses stride_k_batch/head for both K and V.
    uint64_t v_addr  = tensor_addr(v);
    bool     v_is_ws = false;
    int64_t  v_eff_s[4];
    for (int ax = 0; ax < 4; ++ax) {
        v_eff_s[ax] = vs[ax];
    }
    uint64_t k_addr  = tensor_addr(k);
    bool     k_is_ws = false;
    int64_t  k_eff_s[4];
    for (int ax = 0; ax < 4; ++ax) {
        k_eff_s[ax] = ks[ax];
    }
    if (ks[2] != vs[2] || ks[3] != vs[3]) {
        // Pack both K and V contiguously so their head/batch strides match identically.
        const size_t kv_bytes = static_cast<size_t>(ggml_nelements(k)) * ggml_type_size(k->type);
        make_contig_strides(k->ne, k_eff_s);
        make_contig_strides(v->ne, v_eff_s);
        const size_t k_off = ws;
        ws = align_up(ws + kv_bytes, buffer_alignment);
        const size_t v_off = ws;
        ws = align_up(ws + kv_bytes, buffer_alignment);
        if (!emit_copy_step(kernels, res, node, k->type, tensor_addr(k), false, ks,
                            k->type, k_off, true, k_eff_s, k->ne, ggml_is_contiguous(k),
                            &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes) ||
            !emit_copy_step(kernels, res, node, v->type, tensor_addr(v), false, vs,
                            v->type, v_off, true, v_eff_s, v->ne, ggml_is_contiguous(v),
                            &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
            return false;
        }
        k_addr = k_off; k_is_ws = true;
        v_addr = v_off; v_is_ws = true;
    }

    // Upstream _attn_fwd_inner mask OOB guard:
    //   - Q_CTX == 1: set stride_attn_mask_q_seqlen = 0 (zero copy, zero OOB)
    //   - Q_CTX > 1 && Q_CTX % max_tile_m != 0: pad mask rows to align_up(Q_CTX, max_tile_m) in workspace
    uint64_t mask_addr  = use_zero_f16_mask ? res->zero_addr : q_addr;
    bool     mask_is_ws = use_zero_f16_mask ? false : q_is_ws;
    int64_t  mask_s[4]  = { 0, 0, 0, 0 };
    if (mask != nullptr) {
        get_elem_strides(mask, mask_s);
        if (mask->ne[2] == 1 && n_head > 1) { mask_s[2] = 0; }
        if (mask->ne[3] == 1 && n_batch > 1) { mask_s[3] = 0; }

        if (is_log2e) {
            // FlagGems 5.4.0 ops.attention::_attn_fwd (STAGE=1) adds attn_mask after multiplying qk by LOG2E.
            // Pre-scale the active [n_kv, n_q, mask->ne[2], mask->ne[3]] slice by LOG2E into workspace.
            static constexpr float k_log2e = 1.4426950408889634f;
            const int64_t scale_shape[4]   = { n_kv, n_q, mask->ne[2], mask->ne[3] };
            const int64_t scale_ne         = scale_shape[0] * scale_shape[1] * scale_shape[2] * scale_shape[3];
            const size_t  ws_mask          = ws;
            ws = align_up(ws + static_cast<size_t>(scale_ne) * ggml_type_size(mask->type), buffer_alignment);

            int64_t raw_ms[4], dst_ms[4];
            get_elem_strides(mask, raw_ms);
            make_contig_strides(scale_shape, dst_ms);

            kernel_query qsc;
            qsc.op                   = GGML_OP_SCALE;
            qsc.dtype_dst            = mask->type;
            qsc.dtype_src            = { mask->type };
            qsc.require_zero_bias_ok = true;
            qsc.variant              = "rank4";
            qsc.ne                   = scale_ne;
            kernel_selection sc_sel  = select_kernels(kernels, res, qsc);
            if (sc_sel.chosen == nullptr) {
                return false;
            }
            iluvatar_step_ctx sc_ctx;
            sc_ctx.src0      = tensor_addr(mask);
            sc_ctx.dst       = ws_mask;
            sc_ctx.dst_is_ws = true;
            sc_ctx.nelements = scale_ne;
            sc_ctx.op_f32_0  = k_log2e;
            sc_ctx.op_f32_1  = 0.0f;
            for (int ax = 0; ax < 4; ++ax) {
                sc_ctx.ne[ax]     = scale_shape[ax];
                sc_ctx.src0_s[ax] = raw_ms[ax];
                sc_ctx.dst_s[ax]  = dst_ms[ax];
            }
            if (!emit_step_from_selection(sc_sel, sc_ctx, node, false, &ws, buffer_alignment,
                                          out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }
            mask_addr  = ws_mask;
            mask_is_ws = true;
            for (int ax = 0; ax < 4; ++ax) {
                mask_s[ax] = dst_ms[ax];
            }
            if (mask->ne[2] == 1 && n_head > 1) { mask_s[2] = 0; }
            if (mask->ne[3] == 1 && n_batch > 1) { mask_s[3] = 0; }
        } else {
            uint32_t max_tile_m = p_sel.chosen->spec.launch.tile_m;
            for (const iluvatar_bound_kernel * sib : p_sel.siblings) {
                max_tile_m = std::max(max_tile_m, sib->spec.launch.tile_m);
            }

            if (n_q == 1) {
                mask_addr  = tensor_addr(mask);
                mask_is_ws = false;
                mask_s[1]  = 0;
            } else if (n_q % static_cast<int64_t>(max_tile_m) != 0) {
                const int64_t q_pad         = static_cast<int64_t>(align_up(static_cast<size_t>(n_q), max_tile_m));
                const int64_t pad_shape[4]  = { n_kv, q_pad, mask->ne[2], mask->ne[3] };
                const int64_t copy_shape[4] = { n_kv, n_q, mask->ne[2], mask->ne[3] };
                const int64_t pad_ne        = pad_shape[0] * pad_shape[1] * pad_shape[2] * pad_shape[3];
                const size_t  ws_mask       = ws;
                ws = align_up(ws + static_cast<size_t>(pad_ne) * ggml_type_size(mask->type), buffer_alignment);

                int64_t pad_cs[4];
                make_contig_strides(pad_shape, pad_cs);

                kernel_query qf;
                qf.op        = GGML_OP_FILL;
                qf.dtype_dst = mask->type;
                qf.dtype_src = { mask->type };
                qf.variant   = "rank4";
                qf.ne        = pad_ne;
                kernel_selection f_sel = select_kernels(kernels, res, qf);
                if (f_sel.chosen == nullptr) {
                    return false;
                }
                iluvatar_step_ctx f_ctx;
                f_ctx.src0      = ws_mask; f_ctx.src0_is_ws = true;
                f_ctx.dst       = ws_mask; f_ctx.dst_is_ws  = true;
                f_ctx.nelements = pad_ne;
                f_ctx.op_f32_0  = 0.0f;
                for (int ax = 0; ax < 4; ++ax) {
                    f_ctx.ne[ax]     = pad_shape[ax];
                    f_ctx.src0_s[ax] = pad_cs[ax];
                    f_ctx.dst_s[ax]  = pad_cs[ax];
                }
                if (!emit_step_from_selection(f_sel, f_ctx, node, false, &ws, buffer_alignment,
                                              out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }

                int64_t raw_ms[4];
                get_elem_strides(mask, raw_ms);
                if (!emit_copy_step(kernels, res, node, mask->type, tensor_addr(mask), false, raw_ms,
                                    mask->type, ws_mask, true, pad_cs, copy_shape, false,
                                    &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }

                mask_addr  = ws_mask;
                mask_is_ws = true;
                for (int ax = 0; ax < 4; ++ax) {
                    mask_s[ax] = pad_cs[ax];
                }
                if (mask->ne[2] == 1 && n_head > 1) { mask_s[2] = 0; }
                if (mask->ne[3] == 1 && n_batch > 1) { mask_s[3] = 0; }
            } else {
                mask_addr  = tensor_addr(mask);
                mask_is_ws = false;
            }
        }
    }

    const size_t off_m = ws;
    ws = align_up(ws + static_cast<size_t>(n_batch * n_head * n_q) * sizeof(float), buffer_alignment);

    iluvatar_step_ctx ctx;
    ctx.src0          = q_addr;    ctx.src0_is_ws   = q_is_ws;
    ctx.src1          = k_addr;    ctx.src1_is_ws   = k_is_ws;
    ctx.src2          = v_addr;    ctx.src2_is_ws   = v_is_ws;
    ctx.src3          = mask_addr; ctx.src3_is_ws   = mask_is_ws;
    ctx.dst           = tensor_addr(node);
    ctx.attn_m_ptr    = off_m;     ctx.attn_m_is_ws = true;
    ctx.attn_sm_scale = sm_scale;
    ctx.attn_z        = n_batch;
    ctx.attn_q_heads  = n_head;
    ctx.attn_kv_heads = n_hkv;
    ctx.attn_q_ctx    = n_q;
    ctx.attn_kv_ctx   = n_kv;
    for (int ax = 0; ax < 4; ++ax) {
        ctx.src0_s[ax] = q_eff_s[ax];
        ctx.src1_s[ax] = k_eff_s[ax];
        ctx.src2_s[ax] = v_eff_s[ax];
        ctx.src3_s[ax] = mask_s[ax];
        ctx.dst_s[ax]  = ds[ax];
    }

    if (!emit_step_from_selection(p_sel, ctx, node, can_tune_op,
                                  &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
        return false;
    }
    *out_node_ws = ws;
    return true;
}

}  // namespace flagos_iluvatar_detail
