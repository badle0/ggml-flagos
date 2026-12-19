// Iluvatar BI-V150 hybrid recurrent, RoPE/IMRoPE, L2_NORM, and SOFT_MAX op lowering.

#include "flagos-iluvatar-ops-internal.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace flagos_iluvatar_detail {

//
// RoPE YaRN host table generator matching ggml-cpu/ops.cpp exact math
//

float rope_yarn_corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return static_cast<float>(n_dims) * std::log(static_cast<float>(n_ctx_orig) / (n_rot * 2.0f * 3.14159265358979323846f)) /
           (2.0f * std::log(base));
}

void rope_yarn_corr_dims(int n_dims, int n_ctx_orig, float freq_base, float beta_fast, float beta_slow,
                         bool truncate, float dims[2]) {
    float start = rope_yarn_corr_dim(n_dims, n_ctx_orig, beta_fast, freq_base);
    float end   = rope_yarn_corr_dim(n_dims, n_ctx_orig, beta_slow, freq_base);
    if (truncate) {
        start = std::floor(start);
        end   = std::ceil(end);
    }
    dims[0] = std::max(0.0f, start);
    dims[1] = std::min(static_cast<float>(n_dims - 1), end);
}

float rope_yarn_ramp(float low, float high, int i0) {
    const float y = (static_cast<float>(i0) / 2.0f - low) / std::max(0.001f, high - low);
    return 1.0f - std::min(1.0f, std::max(0.0f, y));
}

const iluvatar_bound_kernel * find_gdn_kernel(const std::vector<iluvatar_bound_kernel> & kernels,
                                              const iluvatar_runtime_resources * res,
                                              int64_t head_dim, int64_t ne) {
    const iluvatar_bound_kernel * best   = nullptr;
    const auto *                  bucket = get_indexed_bucket(res, GGML_OP_GATED_DELTA_NET, nullptr);
    auto                          check  = [&](const iluvatar_bound_kernel & bk) {
        if (bk.spec.op != GGML_OP_GATED_DELTA_NET || bk.spec.contract.dtype_dst != GGML_TYPE_F32 ||
            bk.spec.contract.dtype_src != std::vector<enum ggml_type>{ GGML_TYPE_F32 } ||
            ne > bk.spec.contract.max_ne) {
            return;
        }
        if (static_cast<int64_t>(bk.spec.launch.tile_k) < head_dim) {
            return;
        }
        if (best == nullptr || bk.spec.launch.tile_k < best->spec.launch.tile_k ||
            (bk.spec.launch.tile_k == best->spec.launch.tile_k && bk.spec.tune.is_default && !best->spec.tune.is_default)) {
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

bool supports_gated_delta_net(const std::vector<iluvatar_bound_kernel> & kernels,
                              const iluvatar_runtime_resources * res, const ggml_tensor * op) {
    const ggml_tensor * q     = op->src[0];
    const ggml_tensor * k     = op->src[1];
    const ggml_tensor * v     = op->src[2];
    const ggml_tensor * g     = op->src[3];
    const ggml_tensor * beta  = op->src[4];
    const ggml_tensor * state = op->src[5];
    if (q == nullptr || k == nullptr || v == nullptr || g == nullptr || beta == nullptr || state == nullptr) {
        return false;
    }
    if (op->src[6] != nullptr) {
        return false;  // Fail-closed on rs_replay pending token replay in v1
    }
    if (op->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 ||
        v->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || beta->type != GGML_TYPE_F32 ||
        state->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous_rows(q) || !ggml_is_contiguous_rows(k) || !ggml_is_contiguous_rows(v) ||
        !ggml_is_contiguous(g) || !ggml_is_contiguous(beta) || !ggml_is_contiguous(state) ||
        !ggml_is_contiguous(op)) {
        return false;
    }
    const int32_t K_snaps = op->op_params[0];
    if (K_snaps != 1) {
        return false;  // Single final state snapshot only
    }
    const int64_t S_v      = v->ne[0];
    const int64_t H_v      = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];
    const int64_t H_k      = q->ne[1];
    if (S_v <= 0 || S_v > 256 || H_v <= 0 || H_k <= 0 || n_tokens <= 0 || n_seqs <= 0) {
        return false;
    }
    if (q->ne[0] != S_v || k->ne[0] != S_v || k->ne[1] != H_k ||
        q->ne[2] != n_tokens || k->ne[2] != n_tokens || (H_v % H_k) != 0) {
        return false;
    }
    if (q->ne[3] <= 0 || k->ne[3] <= 0 || (n_seqs % q->ne[3]) != 0 || (n_seqs % k->ne[3]) != 0) {
        return false;
    }
    if (g->ne[0] != 1 || g->ne[1] != H_v || g->ne[2] != n_tokens || g->ne[3] != n_seqs) {
        return false;  // Scalar gate decay only (fail-closed on vector KDA)
    }
    if (beta->ne[0] != 1 || beta->ne[1] != H_v || beta->ne[2] != n_tokens || beta->ne[3] != n_seqs) {
        return false;
    }
    if (state->ne[0] != S_v || state->ne[1] != S_v || state->ne[2] != H_v || state->ne[3] != n_seqs) {
        return false;
    }
    const int64_t expected_out_ne = S_v * H_v * n_tokens * n_seqs + S_v * S_v * H_v * n_seqs;
    if (ggml_nelements(op) != expected_out_ne) {
        return false;
    }
    if ((H_v != H_k || q->ne[3] != n_seqs || k->ne[3] != n_seqs) &&
        !has_copy_kernel(kernels, res, GGML_TYPE_F32, GGML_TYPE_F32, S_v * H_v * n_tokens * n_seqs)) {
        return false;
    }
    return find_gdn_kernel(kernels, res, S_v, ggml_nelements(op)) != nullptr;
}

bool supports_ssm_conv(const std::vector<iluvatar_bound_kernel> & kernels,
                       const iluvatar_runtime_resources * res, const ggml_tensor * op) {
    const ggml_tensor * s0 = op->src[0];
    const ggml_tensor * s1 = op->src[1];
    if (s0 == nullptr || s1 == nullptr || op->type != GGML_TYPE_F32 || s0->type != GGML_TYPE_F32 ||
        s1->type != GGML_TYPE_F32) {
        return false;
    }
    if (!elem_strides_valid(s0) || !elem_strides_valid(s1) || !elem_strides_valid(op)) {
        return false;
    }
    if (s0->nb[0] != sizeof(float) || s1->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) {
        return false;
    }
    if (s0->ne[3] != 1 || s1->ne[2] != 1 || s1->ne[3] != 1 || op->ne[3] != 1) {
        return false;
    }
    const int64_t d_conv  = s1->ne[0];
    const int64_t d_inner = s1->ne[1];
    const int64_t n_t     = op->ne[1];
    const int64_t n_s     = op->ne[2];
    if (d_conv <= 0 || d_inner <= 0 || n_t <= 0 || n_s <= 0) {
        return false;
    }
    if (s0->ne[0] != d_conv - 1 + n_t || s0->ne[1] != d_inner || s0->ne[2] != n_s || op->ne[0] != d_inner) {
        return false;
    }
    kernel_query q;
    q.op         = GGML_OP_SSM_CONV;
    q.dtype_dst  = GGML_TYPE_F32;
    q.dtype_src  = { GGML_TYPE_F32, GGML_TYPE_F32 };
    q.conv_width = static_cast<int32_t>(d_conv);
    q.m          = n_s * n_t;
    q.n          = d_inner;
    q.k          = d_conv;
    q.ne         = ggml_nelements(op);
    return find_any_kernel(kernels, res, q) != nullptr;
}

bool supports_l2_norm(const std::vector<iluvatar_bound_kernel> & kernels,
                      const iluvatar_runtime_resources * res, const ggml_tensor * op) {
    const ggml_tensor * s0 = op->src[0];
    if (s0 == nullptr || op->type != GGML_TYPE_F32 || s0->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(s0, op) || !elem_strides_valid(s0) || !elem_strides_valid(op)) {
        return false;
    }
    const int64_t ne = ggml_nelements(op);
    if (!ggml_is_contiguous(s0) && !has_copy_kernel(kernels, res, GGML_TYPE_F32, GGML_TYPE_F32, ne)) {
        return false;
    }
    kernel_query qn;
    qn.op        = GGML_OP_L2_NORM;
    qn.dtype_dst = GGML_TYPE_F32;
    qn.dtype_src = { GGML_TYPE_F32 };
    qn.variant   = "norm";
    qn.k         = op->ne[0];
    qn.ne        = ne;
    if (find_any_kernel(kernels, res, qn) == nullptr) {
        return false;
    }
    kernel_query qc;
    qc.op        = GGML_OP_CLAMP;
    qc.dtype_dst = GGML_TYPE_F32;
    qc.dtype_src = { GGML_TYPE_F32 };
    qc.variant   = "rank4";
    qc.ne        = ggml_nrows(op);
    if (find_any_kernel(kernels, res, qc) == nullptr) {
        return false;
    }
    kernel_query qd;
    qd.op        = GGML_OP_DIV;
    qd.dtype_dst = GGML_TYPE_F32;
    qd.dtype_src = { GGML_TYPE_F32, GGML_TYPE_F32 };
    qd.variant   = "rank4";
    qd.ne        = ne;
    return find_any_kernel(kernels, res, qd) != nullptr;
}

bool supports_rope(const std::vector<iluvatar_bound_kernel> & kernels,
                   const iluvatar_runtime_resources * res, const ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * pos  = op->src[1];
    const ggml_tensor * freq = op->src[2];
    if (src0 == nullptr || pos == nullptr || freq != nullptr) {
        return false;
    }
    if ((op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16) || src0->type != op->type ||
        pos->type != GGML_TYPE_I32 || !ggml_are_same_shape(src0, op)) {
        return false;
    }
    if (!elem_strides_valid(src0) || !elem_strides_valid(op) || !elem_strides_valid(pos)) {
        return false;
    }
    const int32_t n_dims = op->op_params[1];
    const int32_t mode   = op->op_params[2];
    const int32_t n_offs = op->op_params[15];
    if (n_offs != 0 || n_dims <= 0 || n_dims > op->ne[0] || (n_dims & 1) != 0) {
        return false;
    }

    // M-RoPE / Interleaved M-RoPE (Qwen3.5 / Qwen2-VL / Qwen3-VL)
    if (mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE) {
        if (!ggml_is_contiguous(pos) || pos->ne[0] < 3 * op->ne[2]) {
            return false;
        }
        const int32_t half = n_dims / 2;
        const int32_t st   = op->op_params[11];
        const int32_t sh   = op->op_params[12];
        const int32_t sw   = op->op_params[13];
        const int32_t se   = op->op_params[14];
        if (se != 0 || st < 0 || sh < 0 || sw < 0 || (st + sh + sw) < half || (st + sh + sw) > op->ne[0]) {
            return false;
        }
        if (mode == GGML_ROPE_TYPE_IMROPE) {
            // Ensure no pair in [0, half) falls through to the 4th (extra) axis p_e,
            // which FlagGems mrope.py does not load.
            if (st < (half + 2) / 3 || sh < (half + 1) / 3 || sw < half / 3) {
                return false;
            }
        }
        if (!has_copy_kernel(kernels, res, src0->type, op->type, ggml_nelements(op))) {
            return false;
        }
        kernel_query q;
        q.op                = GGML_OP_ROPE;
        q.dtype_dst         = op->type;
        q.dtype_src         = { op->type, GGML_TYPE_I32 };
        q.variant           = "mrope";
        q.head_dim          = n_dims;
        q.mrope_interleaved = (mode == GGML_ROPE_TYPE_IMROPE) ? 1 : 0;
        q.ne                = ggml_nelements(op);
        return find_any_kernel(kernels, res, q) != nullptr;
    }

    if ((mode & ~(GGML_ROPE_TYPE_NEOX)) != 0) {
        return false;  // Fail-closed for VISION or unknown modes
    }
    // Needs copy kernel for partial RoPE trailing dims and for staging in-place RoPE inputs
    // out-of-place (upstream apply_rotary_pos_emb_kernel has no cross-warp barrier between
    // rotated_q load and output store when oq_ptr aliases q_ptr).
    if (!has_copy_kernel(kernels, res, src0->type, op->type, ggml_nelements(op))) {
        return false;
    }

    const int32_t interleaved = (mode & GGML_ROPE_TYPE_NEOX) != 0 ? 0 : 1;
    // Verify greedy head decomposition can cover op->ne[1]
    int64_t rem = op->ne[1];
    static constexpr int32_t k_head_chunks[] = { 32, 16, 8, 4, 2, 1 };
    while (rem > 0) {
        bool matched = false;
        for (int32_t ch : k_head_chunks) {
            if (ch > rem) {
                continue;
            }
            kernel_query q;
            q.op                 = GGML_OP_ROPE;
            q.dtype_dst          = op->type;
            q.dtype_src          = { src0->type, GGML_TYPE_I32 };
            q.head_dim           = n_dims;
            q.n_heads            = ch;
            q.rotary_interleaved = interleaved;
            q.ne                 = ggml_nelements(op);
            if (find_any_kernel(kernels, res, q) != nullptr) {
                rem -= ch;
                matched = true;
                break;
            }
        }
        if (!matched) {
            return false;
        }
    }
    return true;
}

bool supports_soft_max(const std::vector<iluvatar_bound_kernel> & kernels,
                       const iluvatar_runtime_resources * res, const ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * mask = op->src[1];
    const ggml_tensor * sink = op->src[2];
    if (src0 == nullptr || sink != nullptr || op->type != GGML_TYPE_F32 || src0->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(src0, op) || !elem_strides_valid(src0) || !elem_strides_valid(op)) {
        return false;
    }
    const float scale    = op_param_f32(op, 0);
    const float max_bias = op_param_f32(op, 1);
    if (max_bias != 0.0f) {
        return false;
    }
    if (mask != nullptr) {
        if ((mask->type != GGML_TYPE_F32 && mask->type != GGML_TYPE_F16) || !elem_strides_valid(mask)) {
            return false;
        }
        if (mask->ne[0] != op->ne[0] || mask->ne[1] < op->ne[1] ||
            (mask->ne[2] != 1 && mask->ne[2] != op->ne[2]) ||
            (mask->ne[3] != 1 && mask->ne[3] != op->ne[3])) {
            return false;
        }
        if (mask->type == GGML_TYPE_F16 && !has_copy_kernel(kernels, res, GGML_TYPE_F16, GGML_TYPE_F32, ggml_nelements(op))) {
            return false;
        }
        kernel_query qa;
        qa.op        = GGML_OP_ADD;
        qa.dtype_dst = GGML_TYPE_F32;
        qa.dtype_src = { GGML_TYPE_F32, GGML_TYPE_F32 };
        qa.variant   = "rank4";
        qa.ne        = ggml_nelements(op);
        if (find_any_kernel(kernels, res, qa) == nullptr) {
            return false;
        }
    }
    if (scale != 1.0f) {
        kernel_query qs;
        qs.op        = GGML_OP_SCALE;
        qs.dtype_dst = GGML_TYPE_F32;
        qs.dtype_src = { GGML_TYPE_F32 };
        qs.variant   = ggml_is_contiguous(src0) ? "contig" : "rank4";
        qs.ne        = ggml_nelements(op);
        if (find_any_kernel(kernels, res, qs) == nullptr) {
            return false;
        }
    }
    if ((!ggml_is_contiguous(src0) || !ggml_is_contiguous(op)) &&
        !has_copy_kernel(kernels, res, GGML_TYPE_F32, GGML_TYPE_F32, ggml_nelements(op))) {
        return false;
    }

    kernel_query q;
    q.op        = GGML_OP_SOFT_MAX;
    q.dtype_dst = GGML_TYPE_F32;
    q.dtype_src = { GGML_TYPE_F32 };
    q.k         = op->ne[0];
    q.ne        = ggml_nelements(op);
    return find_any_kernel(kernels, res, q) != nullptr;
}

bool plan_soft_max(
    const std::vector<iluvatar_bound_kernel> & kernels,
    iluvatar_runtime_resources * res, const ggml_tensor * node, size_t buffer_alignment,
    size_t ws, int64_t ne, bool can_tune_op,
    std::vector<iluvatar_plan_step> & out_steps,
    std::vector<iluvatar_launch_arg> & out_args,
    std::vector<iluvatar_plan_step_meta> & out_meta,
    std::vector<iluvatar_pending_tune> & out_pending_tunes,
    size_t * out_node_ws, iluvatar_plan_build_state * plan_state) {
    (void) plan_state;
    const ggml_tensor * s0    = node->src[0];
    const ggml_tensor * mask  = node->src[1];
    const float         scale = op_param_f32(node, 0);
    const int64_t       nrows = ggml_nrows(node);

    kernel_query qsm;
    qsm.op        = GGML_OP_SOFT_MAX;
    qsm.dtype_dst = GGML_TYPE_F32;
    qsm.dtype_src = { GGML_TYPE_F32 };
    qsm.k         = node->ne[0];
    qsm.ne        = ne;
    kernel_selection sm_sel = select_kernels(kernels, res, qsm);
    if (sm_sel.chosen == nullptr) {
        return false;
    }

    const bool direct = (scale == 1.0f && mask == nullptr && ggml_is_contiguous(s0) && ggml_is_contiguous(node));
    if (direct) {
        iluvatar_step_ctx ctx;
        ctx.src0  = tensor_addr(s0);
        ctx.dst   = tensor_addr(node);
        ctx.nrows = nrows;
        ctx.ne[0] = node->ne[0];
        if (!emit_step_from_selection(sm_sel, ctx, node, can_tune_op, &ws, buffer_alignment,
                                      out_steps, out_args, out_meta, out_pending_tunes)) {
            return false;
        }
        *out_node_ws = ws;
        return true;
    }

    // Pure-FlagGems workspace composition: scale -> add mask -> softmax_kernel_inner
    int64_t contig_s[4];
    make_contig_strides(node->ne, contig_s);
    const size_t ws_logits = ws;
    ws                     = align_up(ws + static_cast<size_t>(ne) * sizeof(float), buffer_alignment);

    if (scale != 1.0f) {
        kernel_query qs;
        qs.op                   = GGML_OP_SCALE;
        qs.dtype_dst            = GGML_TYPE_F32;
        qs.dtype_src            = { GGML_TYPE_F32 };
        qs.require_zero_bias_ok = true;
        qs.variant              = ggml_is_contiguous(s0) ? "contig" : "rank4";
        qs.ne                   = ne;
        kernel_selection sc_sel = select_kernels(kernels, res, qs);
        if (sc_sel.chosen == nullptr) {
            return false;
        }
        iluvatar_step_ctx sc_ctx;
        sc_ctx.src0      = tensor_addr(s0);
        sc_ctx.dst       = ws_logits;
        sc_ctx.dst_is_ws = true;
        sc_ctx.nelements = ne;
        sc_ctx.op_f32_0  = scale;
        sc_ctx.op_f32_1  = 0.0f;
        for (int k = 0; k < 4; ++k) {
            sc_ctx.ne[k]    = node->ne[k];
            sc_ctx.dst_s[k] = contig_s[k];
        }
        get_elem_strides(s0, sc_ctx.src0_s);
        if (!emit_step_from_selection(sc_sel, sc_ctx, node, false, &ws, buffer_alignment,
                                      out_steps, out_args, out_meta, out_pending_tunes)) {
            return false;
        }
    } else {
        int64_t s0_s[4];
        get_elem_strides(s0, s0_s);
        if (!emit_copy_step(kernels, res, node, GGML_TYPE_F32, tensor_addr(s0), false, s0_s,
                            GGML_TYPE_F32, ws_logits, true, contig_s, node->ne, ggml_is_contiguous(s0),
                            &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
            return false;
        }
    }

    size_t sm_in_ws = ws_logits;
    if (mask != nullptr) {
        uint64_t mask_addr  = tensor_addr(mask);
        bool     mask_is_ws = false;
        int64_t  mask_s[4];
        get_elem_strides(mask, mask_s);
        if (mask->ne[2] == 1 && node->ne[2] > 1) { mask_s[2] = 0; }
        if (mask->ne[3] == 1 && node->ne[3] > 1) { mask_s[3] = 0; }

        if (mask->type == GGML_TYPE_F16) {
            const int64_t m_shape[4] = { node->ne[0], node->ne[1], mask->ne[2], mask->ne[3] };
            const int64_t m_ne       = m_shape[0] * m_shape[1] * m_shape[2] * m_shape[3];
            const size_t  ws_mask    = ws;
            ws                       = align_up(ws + static_cast<size_t>(m_ne) * sizeof(float), buffer_alignment);
            int64_t m_raw_s[4], m_cs[4];
            get_elem_strides(mask, m_raw_s);
            make_contig_strides(m_shape, m_cs);
            if (!emit_copy_step(kernels, res, node, GGML_TYPE_F16, tensor_addr(mask), false, m_raw_s,
                                GGML_TYPE_F32, ws_mask, true, m_cs, m_shape, false,
                                &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }
            mask_addr  = ws_mask;
            mask_is_ws = true;
            for (int k = 0; k < 4; ++k) {
                mask_s[k] = m_cs[k];
            }
            if (mask->ne[2] == 1 && node->ne[2] > 1) { mask_s[2] = 0; }
            if (mask->ne[3] == 1 && node->ne[3] > 1) { mask_s[3] = 0; }
        }

        kernel_query qa;
        qa.op        = GGML_OP_ADD;
        qa.dtype_dst = GGML_TYPE_F32;
        qa.dtype_src = { GGML_TYPE_F32, GGML_TYPE_F32 };
        qa.variant   = "rank4";
        qa.ne        = ne;
        kernel_selection add_sel = select_kernels(kernels, res, qa);
        if (add_sel.chosen == nullptr) {
            return false;
        }

        const size_t ws_added = ws;
        ws                    = align_up(ws + static_cast<size_t>(ne) * sizeof(float), buffer_alignment);
        iluvatar_step_ctx add_ctx;
        add_ctx.src0       = ws_logits;
        add_ctx.src0_is_ws = true;
        add_ctx.src1       = mask_addr;
        add_ctx.src1_is_ws = mask_is_ws;
        add_ctx.dst        = ws_added;
        add_ctx.dst_is_ws  = true;
        add_ctx.nelements  = ne;
        for (int k = 0; k < 4; ++k) {
            add_ctx.ne[k]     = node->ne[k];
            add_ctx.src0_s[k] = contig_s[k];
            add_ctx.src1_s[k] = mask_s[k];
            add_ctx.dst_s[k]  = contig_s[k];
        }
        if (!emit_step_from_selection(add_sel, add_ctx, node, false, &ws, buffer_alignment,
                                      out_steps, out_args, out_meta, out_pending_tunes)) {
            return false;
        }
        sm_in_ws = ws_added;
    }

    const bool stage_out = !ggml_is_contiguous(node);
    uint64_t   sm_dst    = tensor_addr(node);
    bool       sm_dst_ws = false;
    if (stage_out) {
        sm_dst    = ws;
        sm_dst_ws = true;
        ws        = align_up(ws + static_cast<size_t>(ne) * sizeof(float), buffer_alignment);
    }

    iluvatar_step_ctx sm_ctx;
    sm_ctx.src0       = sm_in_ws;
    sm_ctx.src0_is_ws = true;
    sm_ctx.dst        = sm_dst;
    sm_ctx.dst_is_ws  = sm_dst_ws;
    sm_ctx.nrows      = nrows;
    sm_ctx.ne[0]      = node->ne[0];
    if (!emit_step_from_selection(sm_sel, sm_ctx, node, false, &ws, buffer_alignment,
                                  out_steps, out_args, out_meta, out_pending_tunes)) {
        return false;
    }
    if (stage_out) {
        int64_t d_s[4];
        get_elem_strides(node, d_s);
        if (!emit_copy_step(kernels, res, node, GGML_TYPE_F32, sm_dst, true, contig_s,
                            GGML_TYPE_F32, tensor_addr(node), false, d_s, node->ne, false,
                            &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
            return false;
        }
    }
    *out_node_ws = ws;
    return true;
}

bool plan_rope(
    const std::vector<iluvatar_bound_kernel> & kernels,
    iluvatar_runtime_resources * res, const ggml_tensor * node, size_t buffer_alignment,
    size_t ws, int64_t ne, bool can_tune_op,
    std::vector<iluvatar_plan_step> & out_steps,
    std::vector<iluvatar_launch_arg> & out_args,
    std::vector<iluvatar_plan_step_meta> & out_meta,
    std::vector<iluvatar_pending_tune> & out_pending_tunes,
    size_t * out_node_ws, iluvatar_plan_build_state * plan_state) {
    (void) plan_state;
    const ggml_tensor * s0          = node->src[0];
    const ggml_tensor * pos         = node->src[1];
    const int32_t       n_dims      = node->op_params[1];
    const int32_t       mode        = node->op_params[2];
    const int32_t       interleaved = (mode & GGML_ROPE_TYPE_NEOX) != 0 ? 0 : 1;

    // Phase 2: M-RoPE / Interleaved M-RoPE via FlagGems fused/mrope.py::_mrope_key_tail_kernel
    if (mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE) {
        uint64_t cos_sin_addr = 0;
        if (res == nullptr || res->zero_addr == 0 ||
            !iluvatar_get_or_create_mrope_cache(res, node, &cos_sin_addr)) {
            return false;
        }
        kernel_query q;
        q.op                = GGML_OP_ROPE;
        q.dtype_dst         = node->type;
        q.dtype_src         = { node->type, GGML_TYPE_I32 };
        q.variant           = "mrope";
        q.head_dim          = n_dims;
        q.mrope_interleaved = (mode == GGML_ROPE_TYPE_IMROPE) ? 1 : 0;
        q.ne                = ne;
        kernel_selection sel = select_kernels(kernels, res, q);
        if (sel.chosen == nullptr) {
            return false;
        }

        const bool   stage_out = !ggml_is_contiguous(node);
        const size_t es        = ggml_type_size(node->type);
        uint64_t     work_addr = tensor_addr(node);
        bool         work_ws   = false;
        int64_t      cs[4], s0_s[4], d_s[4];
        make_contig_strides(node->ne, cs);
        get_elem_strides(s0, s0_s);
        get_elem_strides(node, d_s);

        if (stage_out) {
            work_addr = ws;
            work_ws   = true;
            ws        = align_up(ws + static_cast<size_t>(ne) * es, buffer_alignment);
            if (!emit_copy_step(kernels, res, node, s0->type, tensor_addr(s0), false, s0_s,
                                node->type, work_addr, true, cs, node->ne, ggml_is_contiguous(s0),
                                &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }
        } else if (tensor_addr(s0) != tensor_addr(node)) {
            if (!emit_copy_step(kernels, res, node, s0->type, tensor_addr(s0), false, s0_s,
                                node->type, tensor_addr(node), false, d_s, node->ne,
                                ggml_is_contiguous(s0) && ggml_is_contiguous(node),
                                &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }
        }

        const int32_t st = node->op_params[11];
        const int32_t sh = node->op_params[12];
        const int32_t sw = node->op_params[13];
        const uint64_t slice_bytes =
            static_cast<uint64_t>(node->ne[0] * node->ne[1] * node->ne[2]) * es;

        for (int64_t i3 = 0; i3 < node->ne[3]; ++i3) {
            iluvatar_step_ctx ctx;
            ctx.dst             = work_addr + static_cast<uint64_t>(i3) * slice_bytes;
            ctx.dst_is_ws       = work_ws;
            ctx.rope_cos_ptr    = cos_sin_addr;
            ctx.src1            = tensor_addr(pos);
            ctx.zero_ptr        = res->zero_addr;
            ctx.rope_seq_len    = node->ne[2];
            ctx.mrope_n_heads   = node->ne[1];
            ctx.mrope_head_size = node->ne[0];
            ctx.mrope_st        = st;
            ctx.mrope_sh        = sh;
            ctx.mrope_sw        = sw;
            if (!emit_step_from_selection(sel, ctx, node, /*allow_runtime_tune=*/false, &ws, buffer_alignment,
                                          out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }
        }

        if (stage_out) {
            if (!emit_copy_step(kernels, res, node, node->type, work_addr, true, cs,
                                node->type, tensor_addr(node), false, d_s, node->ne, false,
                                &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }
        }
        *out_node_ws = ws;
        return true;
    }

    uint64_t cos_addr = 0, sin_addr = 0;
    int64_t  cos_s = 0;
    if (!iluvatar_get_or_create_rope_table(res, node, &cos_addr, &sin_addr, &cos_s)) {
        return false;
    }

    int64_t s0_s[4], d_s[4], p_s[4];
    get_elem_strides(s0, s0_s);
    get_elem_strides(node, d_s);
    get_elem_strides(pos, p_s);

    auto tensor_byte_span = [](const ggml_tensor * t) -> uint64_t {
        uint64_t span = static_cast<uint64_t>(ggml_type_size(t->type));
        for (int ax = 0; ax < 4; ++ax) {
            if (t->ne[ax] > 1) {
                span += static_cast<uint64_t>(t->ne[ax] - 1) * static_cast<uint64_t>(t->nb[ax]);
            }
        }
        return std::max(span, static_cast<uint64_t>(ggml_nbytes(t)));
    };
    const uint64_t s0_base      = tensor_addr(s0);
    const uint64_t dst_base     = tensor_addr(node);
    const uint64_t s0_span      = tensor_byte_span(s0);
    const uint64_t dst_span     = tensor_byte_span(node);
    const bool     overlaps_dst = (s0_base < dst_base + dst_span) && (dst_base < s0_base + s0_span);

    // Upstream FlagGems apply_rotary_pos_emb_kernel assigns 1 thread per element across
    // multiple warps without a barrier between loading rotated_q and storing y. When
    // ggml_rope_ext_inplace aliases src0 and dst, warps race on q[0..D/2-1] vs q[D/2..D-1].
    // Stage src0 into workspace so the kernel always executes strictly out-of-place.
    uint64_t src_base  = s0_base;
    bool     src_is_ws = false;
    if (overlaps_dst) {
        const size_t ws_in = ws;
        ws = align_up(ws + static_cast<size_t>(ne) * ggml_type_size(s0->type), buffer_alignment);
        int64_t cs[4];
        make_contig_strides(s0->ne, cs);
        if (!emit_copy_step(kernels, res, node, s0->type, s0_base, false, s0_s,
                            s0->type, ws_in, true, cs, s0->ne, ggml_is_contiguous(s0),
                            &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
            return false;
        }
        src_base  = ws_in;
        src_is_ws = true;
        for (int ax = 0; ax < 4; ++ax) {
            s0_s[ax] = cs[ax];
        }
    }

    // Partial RoPE: copy unrotated trailing dimensions first when dst doesn't already hold src0.
    if (n_dims < node->ne[0] && s0_base != dst_base) {
        if (!emit_copy_step(kernels, res, node, s0->type, src_base, src_is_ws, s0_s,
                            node->type, dst_base, false, d_s, node->ne,
                            (src_is_ws || ggml_is_contiguous(s0)) && ggml_is_contiguous(node),
                            &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
            return false;
        }
    }

    const size_t es = ggml_type_size(s0->type);
    static constexpr int32_t k_head_chunks[] = { 32, 16, 8, 4, 2, 1 };
    for (int64_t i3 = 0; i3 < node->ne[3]; ++i3) {
        int64_t h_off = 0;
        int64_t rem   = node->ne[1];
        while (rem > 0) {
            const iluvatar_bound_kernel * picked = nullptr;
            kernel_selection              sel;
            int32_t                       chunk = 0;
            for (int32_t ch : k_head_chunks) {
                if (ch > rem) {
                    continue;
                }
                kernel_query q;
                q.op                 = GGML_OP_ROPE;
                q.dtype_dst          = node->type;
                q.dtype_src          = { s0->type, GGML_TYPE_I32 };
                q.head_dim           = n_dims;
                q.n_heads            = ch;
                q.rotary_interleaved = interleaved;
                q.ne                 = ne;
                sel                  = select_kernels(kernels, res, q);
                if (sel.chosen != nullptr) {
                    picked = sel.chosen;
                    chunk  = ch;
                    break;
                }
            }
            if (picked == nullptr) {
                return false;
            }

            const uint64_t q_off =
                (static_cast<uint64_t>(i3) * static_cast<uint64_t>(s0_s[3]) +
                 static_cast<uint64_t>(h_off) * static_cast<uint64_t>(s0_s[1])) * es;
            const uint64_t oq_off = static_cast<uint64_t>(i3) * node->nb[3] + static_cast<uint64_t>(h_off) * node->nb[1];

            iluvatar_step_ctx ctx;
            ctx.src0         = src_base + q_off;
            ctx.src0_is_ws   = src_is_ws;
            ctx.src1         = tensor_addr(pos);
            ctx.dst          = dst_base + oq_off;
            ctx.rope_cos_ptr = cos_addr;
            ctx.rope_sin_ptr = sin_addr;
            ctx.rope_cos_s   = cos_s;
            ctx.rope_sin_s   = cos_s;
            ctx.rope_pos_s   = p_s[0];
            ctx.rope_seq_len = node->ne[2];
            for (int k = 0; k < 4; ++k) {
                ctx.src0_s[k] = s0_s[k];
                ctx.dst_s[k]  = d_s[k];
            }

            const bool tune_here = can_tune_op && node->ne[3] == 1 && h_off == 0 && rem == chunk;
            if (!emit_step_from_selection(sel, ctx, node, tune_here, &ws, buffer_alignment,
                                          out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }
            h_off += chunk;
            rem -= chunk;
        }
    }
    *out_node_ws = ws;
    return true;
}

bool plan_gated_delta_net(
    const std::vector<iluvatar_bound_kernel> & kernels,
    iluvatar_runtime_resources * res, const ggml_tensor * node, size_t buffer_alignment,
    size_t ws, int64_t ne, bool can_tune_op,
    std::vector<iluvatar_plan_step> & out_steps,
    std::vector<iluvatar_launch_arg> & out_args,
    std::vector<iluvatar_plan_step_meta> & out_meta,
    std::vector<iluvatar_pending_tune> & out_pending_tunes,
    size_t * out_node_ws, iluvatar_plan_build_state * plan_state) {
    (void) plan_state;
    const ggml_tensor * q     = node->src[0];
    const ggml_tensor * k     = node->src[1];
    const ggml_tensor * v     = node->src[2];
    const ggml_tensor * g     = node->src[3];
    const ggml_tensor * beta  = node->src[4];
    const ggml_tensor * state = node->src[5];

    const int64_t S_v      = v->ne[0];
    const int64_t H_v      = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];
    const int64_t H_k      = q->ne[1];

    if (res == nullptr || res->zero_addr == 0) {
        return false;
    }
    const iluvatar_bound_kernel * gdn_bk = find_gdn_kernel(kernels, res, S_v, ne);
    if (gdn_bk == nullptr) {
        return false;
    }
    kernel_selection gdn_sel;
    gdn_sel.chosen = gdn_bk;
    const auto * gdn_bucket = get_indexed_bucket(res, GGML_OP_GATED_DELTA_NET, nullptr);
    if (gdn_bucket != nullptr) {
        for (const iluvatar_bound_kernel * cand : *gdn_bucket) {
            if (!gdn_bk->spec.tune.group.empty() && cand->spec.tune.group == gdn_bk->spec.tune.group &&
                cand->spec.launch.tile_k == gdn_bk->spec.launch.tile_k) {
                gdn_sel.siblings.push_back(cand);
            }
        }
    } else {
        for (const iluvatar_bound_kernel & cand : kernels) {
            if (!gdn_bk->spec.tune.group.empty() && cand.spec.tune.group == gdn_bk->spec.tune.group &&
                cand.spec.launch.tile_k == gdn_bk->spec.launch.tile_k) {
                gdn_sel.siblings.push_back(&cand);
            }
        }
    }
    if (gdn_sel.siblings.empty()) {
        gdn_sel.siblings.push_back(gdn_bk);
    } else if (gdn_sel.siblings.size() > 1) {
        gdn_sel.cache_key = gdn_bk->spec.tune.group + "|" + make_shape_key(n_tokens, H_v, S_v, ne);
    }

    // Stage Q and K with cyclic head repeat (iq1 = iv1 % H_k, matching ggml-cpu & ggml-cuda)
    // when H_v != H_k or sequence batch broadcast is active.
    auto stage_qk = [&](const ggml_tensor * src, uint64_t * out_addr, bool * out_is_ws,
                        int64_t out_s[4]) -> bool {
        if (src->ne[1] == H_v && src->ne[3] == n_seqs) {
            *out_addr  = tensor_addr(src);
            *out_is_ws = false;
            get_elem_strides(src, out_s);
            return true;
        }
        const int64_t full_shape[4] = { S_v, H_v, n_tokens, n_seqs };
        const size_t  full_elems    = static_cast<size_t>(S_v * H_v * n_tokens * n_seqs);
        const size_t  ws_off        = ws;
        ws = align_up(ws + full_elems * sizeof(float), buffer_alignment);
        make_contig_strides(full_shape, out_s);

        int64_t src_s[4];
        get_elem_strides(src, src_s);
        const int64_t n_rep_h = H_v / H_k;
        const int64_t rq3     = n_seqs / src->ne[3];
        if (rq3 == 1 || src->ne[3] == 1) {
            int64_t eff_src_s[4] = { src_s[0], src_s[1], src_s[2], src->ne[3] == 1 ? 0 : src_s[3] };
            const int64_t copy_shape[4] = { S_v, H_k, n_tokens, n_seqs };
            for (int64_t r = 0; r < n_rep_h; ++r) {
                const uint64_t dst_off = ws_off + static_cast<uint64_t>(r * H_k * S_v) * sizeof(float);
                if (!emit_copy_step(kernels, res, node, GGML_TYPE_F32, tensor_addr(src), false, eff_src_s,
                                    GGML_TYPE_F32, dst_off, true, out_s, copy_shape, false,
                                    &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
            }
        } else {
            const int64_t copy_shape[4] = { S_v, H_k, n_tokens, 1 };
            for (int64_t s = 0; s < n_seqs; ++s) {
                const int64_t  src_s3  = s / rq3;
                const uint64_t src_ptr = tensor_addr(src) + static_cast<uint64_t>(src_s3) * src->nb[3];
                for (int64_t r = 0; r < n_rep_h; ++r) {
                    const uint64_t dst_off =
                        ws_off + static_cast<uint64_t>((s * n_tokens * H_v + r * H_k) * S_v) * sizeof(float);
                    if (!emit_copy_step(kernels, res, node, GGML_TYPE_F32, src_ptr, false, src_s,
                                        GGML_TYPE_F32, dst_off, true, out_s, copy_shape, false,
                                        &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                        return false;
                    }
                }
            }
        }
        *out_addr  = ws_off;
        *out_is_ws = true;
        return true;
    };

    uint64_t q_addr = 0, k_addr = 0;
    bool     q_ws   = false, k_ws = false;
    int64_t  qs[4], ks[4], vs[4], gs[4], bs[4], ss[4];
    if (!stage_qk(q, &q_addr, &q_ws, qs) || !stage_qk(k, &k_addr, &k_ws, ks)) {
        return false;
    }
    get_elem_strides(v, vs);
    get_elem_strides(g, gs);
    get_elem_strides(beta, bs);
    get_elem_strides(state, ss);

    const uint64_t attn_score_bytes =
        static_cast<uint64_t>(S_v * H_v * n_tokens * n_seqs) * sizeof(float);

    iluvatar_step_ctx ctx;
    ctx.src0                = q_addr;  ctx.src0_is_ws = q_ws;
    ctx.src1                = k_addr;  ctx.src1_is_ws = k_ws;
    ctx.src2                = tensor_addr(v);
    ctx.src3                = tensor_addr(g);
    ctx.gdn_beta_ptr        = tensor_addr(beta);
    ctx.gdn_state_ptr       = tensor_addr(state);
    ctx.dst                 = tensor_addr(node);
    ctx.gdn_final_state_ptr = tensor_addr(node) + attn_score_bytes;
    ctx.zero_ptr            = res->zero_addr;
    ctx.gdn_scale           = 1.0f / std::sqrt(static_cast<float>(S_v));
    ctx.gdn_t               = n_tokens;
    ctx.gdn_h               = H_v;  // Q/K staged to HV heads when H_k != H_v
    ctx.gdn_hv              = H_v;
    ctx.gdn_k               = S_v;
    ctx.gdn_v               = S_v;
    ctx.gdn_pool            = n_seqs;
    for (int ax = 0; ax < 4; ++ax) {
        ctx.src0_s[ax] = qs[ax];
        ctx.src1_s[ax] = ks[ax];
        ctx.src2_s[ax] = vs[ax];
        ctx.src3_s[ax] = gs[ax];
        ctx.gdn_bs[ax] = bs[ax];
        ctx.gdn_ss[ax] = ss[ax];
    }
    // Scalar beta has vector stride 0
    ctx.gdn_bs[0] = 0;

    if (!emit_step_from_selection(gdn_sel, ctx, node, can_tune_op, &ws, buffer_alignment,
                                  out_steps, out_args, out_meta, out_pending_tunes)) {
        return false;
    }
    *out_node_ws = ws;
    return true;
}

bool plan_ssm_conv(
    const std::vector<iluvatar_bound_kernel> & kernels,
    iluvatar_runtime_resources * res, const ggml_tensor * node, size_t buffer_alignment,
    size_t ws, int64_t ne, bool can_tune_op,
    std::vector<iluvatar_plan_step> & out_steps,
    std::vector<iluvatar_launch_arg> & out_args,
    std::vector<iluvatar_plan_step_meta> & out_meta,
    std::vector<iluvatar_pending_tune> & out_pending_tunes,
    size_t * out_node_ws, iluvatar_plan_build_state * plan_state) {
    (void) plan_state;
    const ggml_tensor * s0      = node->src[0];
    const ggml_tensor * s1      = node->src[1];
    const int64_t       d_conv  = s1->ne[0];
    const int64_t       d_inner = s1->ne[1];
    const int64_t       n_t     = node->ne[1];
    const int64_t       n_s     = node->ne[2];
    if (res == nullptr || res->zero_addr == 0) {
        return false;
    }

    kernel_query q;
    q.op         = GGML_OP_SSM_CONV;
    q.dtype_dst  = GGML_TYPE_F32;
    q.dtype_src  = { GGML_TYPE_F32, GGML_TYPE_F32 };
    q.conv_width = static_cast<int32_t>(d_conv);
    q.m          = n_s * n_t;
    q.n          = d_inner;
    q.k          = d_conv;
    q.ne         = ne;
    kernel_selection sel = select_kernels(kernels, res, q);
    if (sel.chosen == nullptr) {
        return false;
    }

    int64_t s0_s[4], s1_s[4], d_s[4];
    get_elem_strides(s0, s0_s);
    get_elem_strides(s1, s1_s);
    get_elem_strides(node, d_s);

    iluvatar_step_ctx ctx;
    ctx.src0       = tensor_addr(s0);
    ctx.src1       = tensor_addr(s1);
    ctx.dst        = tensor_addr(node);
    ctx.zero_ptr   = res->zero_addr;
    ctx.conv_n     = n_s;
    ctx.conv_in_w  = s0->ne[0];
    ctx.conv_c     = d_inner;
    ctx.conv_out_w = n_t;
    for (int ax = 0; ax < 4; ++ax) {
        ctx.src0_s[ax] = s0_s[ax];
        ctx.src1_s[ax] = s1_s[ax];
        ctx.dst_s[ax]  = d_s[ax];
    }
    if (!emit_step_from_selection(sel, ctx, node, can_tune_op, &ws, buffer_alignment,
                                  out_steps, out_args, out_meta, out_pending_tunes)) {
        return false;
    }
    *out_node_ws = ws;
    return true;
}

bool plan_l2_norm(
    const std::vector<iluvatar_bound_kernel> & kernels,
    iluvatar_runtime_resources * res, const ggml_tensor * node, size_t buffer_alignment,
    size_t ws, int64_t ne, bool can_tune_op,
    std::vector<iluvatar_plan_step> & out_steps,
    std::vector<iluvatar_launch_arg> & out_args,
    std::vector<iluvatar_plan_step_meta> & out_meta,
    std::vector<iluvatar_pending_tune> & out_pending_tunes,
    size_t * out_node_ws, iluvatar_plan_build_state * plan_state) {
    (void) plan_state;
    const ggml_tensor * s0    = node->src[0];
    const int64_t       nrows = ggml_nrows(node);
    const float         eps   = op_param_f32(node, 0);

    kernel_query qn;
    qn.op        = GGML_OP_L2_NORM;
    qn.dtype_dst = GGML_TYPE_F32;
    qn.dtype_src = { GGML_TYPE_F32 };
    qn.variant   = "norm";
    qn.k         = node->ne[0];
    qn.ne        = ne;
    kernel_selection norm_sel = select_kernels(kernels, res, qn);
    if (norm_sel.chosen == nullptr) {
        return false;
    }

    uint64_t in_addr = tensor_addr(s0);
    bool     in_ws   = false;
    int64_t  in_s[4];
    get_elem_strides(s0, in_s);
    if (!ggml_is_contiguous(s0)) {
        const size_t off = ws;
        ws               = align_up(ws + static_cast<size_t>(ne) * sizeof(float), buffer_alignment);
        int64_t cs[4];
        make_contig_strides(s0->ne, cs);
        if (!emit_copy_step(kernels, res, node, GGML_TYPE_F32, tensor_addr(s0), false, in_s,
                            GGML_TYPE_F32, off, true, cs, s0->ne, false,
                            &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
            return false;
        }
        in_addr = off;
        in_ws   = true;
        for (int ax = 0; ax < 4; ++ax) {
            in_s[ax] = cs[ax];
        }
    }

    // Step 1: norm[nrows] = sqrt(sum(x^2))
    const size_t ws_norm = ws;
    ws = align_up(ws + static_cast<size_t>(nrows) * sizeof(float), buffer_alignment);
    {
        iluvatar_step_ctx nctx;
        nctx.src0         = in_addr;
        nctx.src0_is_ws   = in_ws;
        nctx.ws_ptr       = ws_norm;
        nctx.ws_ptr_is_ws = true;
        nctx.nrows        = nrows;
        nctx.ne[0]        = node->ne[0];
        if (!emit_step_from_selection(norm_sel, nctx, node, false, &ws, buffer_alignment,
                                      out_steps, out_args, out_meta, out_pending_tunes)) {
            return false;
        }
    }

    // Step 2: denom[nrows] = clamp(norm, eps, +INFINITY)
    const size_t ws_denom = ws;
    ws = align_up(ws + static_cast<size_t>(nrows) * sizeof(float), buffer_alignment);
    {
        kernel_query qc;
        qc.op        = GGML_OP_CLAMP;
        qc.dtype_dst = GGML_TYPE_F32;
        qc.dtype_src = { GGML_TYPE_F32 };
        qc.variant   = "rank4";
        qc.ne        = nrows;
        kernel_selection csel = select_kernels(kernels, res, qc);
        if (csel.chosen == nullptr) {
            return false;
        }
        const int64_t nshape[4] = { 1, node->ne[1], node->ne[2], node->ne[3] };
        int64_t       ncs[4];
        make_contig_strides(nshape, ncs);
        iluvatar_step_ctx cctx;
        cctx.src0       = ws_norm;  cctx.src0_is_ws = true;
        cctx.dst        = ws_denom; cctx.dst_is_ws  = true;
        cctx.nelements  = nrows;
        cctx.op_f32_0   = eps;
        cctx.op_f32_1   = INFINITY;
        for (int ax = 0; ax < 4; ++ax) {
            cctx.ne[ax]     = nshape[ax];
            cctx.src0_s[ax] = ncs[ax];
            cctx.dst_s[ax]  = ncs[ax];
        }
        if (!emit_step_from_selection(csel, cctx, node, false, &ws, buffer_alignment,
                                      out_steps, out_args, out_meta, out_pending_tunes)) {
            return false;
        }
    }

    // Step 3: dst = src0 / broadcast(denom)
    {
        kernel_query qd;
        qd.op        = GGML_OP_DIV;
        qd.dtype_dst = GGML_TYPE_F32;
        qd.dtype_src = { GGML_TYPE_F32, GGML_TYPE_F32 };
        qd.variant   = "rank4";
        qd.ne        = ne;
        kernel_selection dsel = select_kernels(kernels, res, qd);
        if (dsel.chosen == nullptr) {
            return false;
        }
        const int64_t nshape[4] = { 1, node->ne[1], node->ne[2], node->ne[3] };
        int64_t       ncs[4];
        make_contig_strides(nshape, ncs);
        // Broadcast dim 0 (stride 0 across ne[0])
        const int64_t bcast_s[4] = { 0, ncs[1], ncs[2], ncs[3] };
        iluvatar_step_ctx dctx;
        dctx.src0       = in_addr;  dctx.src0_is_ws = in_ws;
        dctx.src1       = ws_denom; dctx.src1_is_ws = true;
        dctx.dst        = tensor_addr(node);
        dctx.nelements  = ne;
        for (int ax = 0; ax < 4; ++ax) {
            dctx.ne[ax]     = node->ne[ax];
            dctx.src0_s[ax] = in_s[ax];
            dctx.src1_s[ax] = bcast_s[ax];
        }
        get_elem_strides(node, dctx.dst_s);
        if (!emit_step_from_selection(dsel, dctx, node, false, &ws, buffer_alignment,
                                      out_steps, out_args, out_meta, out_pending_tunes)) {
            return false;
        }
    }

    *out_node_ws = ws;
    return true;
}

}  // namespace flagos_iluvatar_detail

using namespace flagos_iluvatar_detail;

bool iluvatar_get_or_create_rope_table(iluvatar_runtime_resources * res, const ggml_tensor * node,
                                       uint64_t * out_cos_addr, uint64_t * out_sin_addr, int64_t * out_stride_s) {
    if (res == nullptr || res->table == nullptr || res->dev == nullptr || node == nullptr) {
        return false;
    }

    const int32_t n_dims      = node->op_params[1];
    const bool    truncate    = (node->op_params[3] == 0);
    const int32_t n_ctx_orig  = node->op_params[4];
    const float   freq_base   = op_param_f32(node, 5);
    const float   freq_scale  = op_param_f32(node, 6);
    const float   ext_factor  = op_param_f32(node, 7);
    const float   attn_factor = op_param_f32(node, 8);
    const float   beta_fast   = op_param_f32(node, 9);
    const float   beta_slow   = op_param_f32(node, 10);

    iluvatar_rope_table_key key;
    key.n_dims        = n_dims;
    key.freq_base_b   = float_bits(freq_base);
    key.freq_scale_b  = float_bits(freq_scale);
    key.ext_factor_b  = float_bits(ext_factor);
    key.attn_factor_b = float_bits(attn_factor);
    key.beta_fast_b   = float_bits(beta_fast);
    key.beta_slow_b   = float_bits(beta_slow);
    key.n_ctx_orig    = n_ctx_orig;
    key.truncate      = truncate ? 1 : 0;

    std::lock_guard<std::mutex> lock(res->mu);
    auto                        it = res->rope_tables.find(key);
    if (it != res->rope_tables.end()) {
        *out_cos_addr = it->second.cos_addr;
        *out_sin_addr = it->second.sin_addr;
        *out_stride_s = it->second.half_dim;
        return true;
    }

    int32_t max_pos = res->default_max_pos > 0 ? res->default_max_pos : 4096;
    if (const char * env_mp = std::getenv("GGML_FLAGOS_ROPE_MAX_POS"); env_mp != nullptr && env_mp[0] != '\0') {
        char *     end    = nullptr;
        const long parsed = std::strtol(env_mp, &end, 10);
        if (end != env_mp && *end == '\0' && parsed >= 64 && parsed <= 131072) {
            max_pos = static_cast<int32_t>(parsed);
        } else {
            static std::string last_warned;
            if (last_warned != env_mp) {
                last_warned = env_mp;
                GGML_LOG_WARN("FlagOS Iluvatar: GGML_FLAGOS_ROPE_MAX_POS=%s is not an integer in 64..131072; using %d\n",
                              env_mp, max_pos);
            }
        }
    }
    if (max_pos > 131072) {
        max_pos = 131072;
    }

    const int32_t half_dim = n_dims / 2;
    const size_t  n_elems  = static_cast<size_t>(max_pos) * static_cast<size_t>(half_dim);
    const size_t  n_bytes  = n_elems * sizeof(float);

    std::vector<float> host_cos(n_elems);
    std::vector<float> host_sin(n_elems);

    float corr_dims[2] = { 0.0f, 0.0f };
    if (ext_factor != 0.0f) {
        rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, truncate, corr_dims);
    }
    float mscale = attn_factor;
    if (ext_factor != 0.0f) {
        mscale *= 1.0f + 0.1f * std::log(1.0f / freq_scale);
    }
    const float theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(n_dims));

    for (int32_t p = 0; p < max_pos; ++p) {
        float   theta = static_cast<float>(p);
        float * cr    = host_cos.data() + static_cast<size_t>(p) * static_cast<size_t>(half_dim);
        float * sr    = host_sin.data() + static_cast<size_t>(p) * static_cast<size_t>(half_dim);
        for (int32_t i = 0; i < half_dim; ++i) {
            const float theta_interp = freq_scale * theta;
            float       angle        = theta_interp;
            if (ext_factor != 0.0f) {
                const float ramp_mix = rope_yarn_ramp(corr_dims[0], corr_dims[1], 2 * i) * ext_factor;
                angle                = theta_interp * (1.0f - ramp_mix) + theta * ramp_mix;
            }
            cr[i] = std::cos(angle) * mscale;
            sr[i] = std::sin(angle) * mscale;
            theta *= theta_scale;
        }
    }

    iluvatar_plugin_buffer * cos_buf = nullptr;
    iluvatar_plugin_buffer * sin_buf = nullptr;
    if (res->table->buffer_alloc(res->dev, n_bytes, &cos_buf) != ILUVATAR_STATUS_SUCCESS || cos_buf == nullptr) {
        return false;
    }
    if (res->table->buffer_alloc(res->dev, n_bytes, &sin_buf) != ILUVATAR_STATUS_SUCCESS || sin_buf == nullptr) {
        res->table->buffer_free(cos_buf);
        return false;
    }
    if (res->table->mem_write(cos_buf, 0, host_cos.data(), n_bytes) != ILUVATAR_STATUS_SUCCESS ||
        res->table->mem_write(sin_buf, 0, host_sin.data(), n_bytes) != ILUVATAR_STATUS_SUCCESS) {
        res->table->buffer_free(cos_buf);
        res->table->buffer_free(sin_buf);
        return false;
    }

    iluvatar_rope_table_entry entry;
    entry.cos_buf  = cos_buf;
    entry.sin_buf  = sin_buf;
    entry.cos_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(res->table->buffer_base(cos_buf)));
    entry.sin_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(res->table->buffer_base(sin_buf)));
    entry.max_pos  = max_pos;
    entry.half_dim = half_dim;
    res->rope_tables[key] = entry;

    *out_cos_addr = entry.cos_addr;
    *out_sin_addr = entry.sin_addr;
    *out_stride_s = entry.half_dim;
    return true;
}

bool iluvatar_get_or_create_mrope_cache(iluvatar_runtime_resources * res, const ggml_tensor * node,
                                        uint64_t * out_cos_sin_addr) {
    uint64_t cos_addr = 0, sin_addr = 0;
    int64_t  stride_s = 0;
    if (!iluvatar_get_or_create_rope_table(res, node, &cos_addr, &sin_addr, &stride_s)) {
        return false;
    }

    const int32_t n_dims      = node->op_params[1];
    const bool    truncate    = (node->op_params[3] == 0);
    const int32_t n_ctx_orig  = node->op_params[4];
    const float   freq_base   = op_param_f32(node, 5);
    const float   freq_scale  = op_param_f32(node, 6);
    const float   ext_factor  = op_param_f32(node, 7);
    const float   attn_factor = op_param_f32(node, 8);
    const float   beta_fast   = op_param_f32(node, 9);
    const float   beta_slow   = op_param_f32(node, 10);

    iluvatar_rope_table_key key;
    key.n_dims        = n_dims;
    key.freq_base_b   = float_bits(freq_base);
    key.freq_scale_b  = float_bits(freq_scale);
    key.ext_factor_b  = float_bits(ext_factor);
    key.attn_factor_b = float_bits(attn_factor);
    key.beta_fast_b   = float_bits(beta_fast);
    key.beta_slow_b   = float_bits(beta_slow);
    key.n_ctx_orig    = n_ctx_orig;
    key.truncate      = truncate ? 1 : 0;

    std::lock_guard<std::mutex> lock(res->mu);
    auto                        it = res->rope_tables.find(key);
    if (it == res->rope_tables.end()) {
        return false;
    }
    if (it->second.cos_sin_buf != nullptr) {
        *out_cos_sin_addr = it->second.cos_sin_addr;
        return true;
    }

    const int32_t max_pos  = it->second.max_pos;
    const int32_t half_dim = it->second.half_dim;
    const size_t  n_elems  = static_cast<size_t>(max_pos) * static_cast<size_t>(n_dims);
    const size_t  n_bytes  = n_elems * sizeof(float);

    std::vector<float> host_cos_sin(n_elems);
    float              corr_dims[2] = { 0.0f, 0.0f };
    if (ext_factor != 0.0f) {
        rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, truncate, corr_dims);
    }
    float mscale = attn_factor;
    if (ext_factor != 0.0f) {
        mscale *= 1.0f + 0.1f * std::log(1.0f / freq_scale);
    }
    const float theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(n_dims));

    for (int32_t p = 0; p < max_pos; ++p) {
        float   theta = static_cast<float>(p);
        float * row   = host_cos_sin.data() + static_cast<size_t>(p) * static_cast<size_t>(n_dims);
        for (int32_t i = 0; i < half_dim; ++i) {
            const float theta_interp = freq_scale * theta;
            float       angle        = theta_interp;
            if (ext_factor != 0.0f) {
                const float ramp_mix = rope_yarn_ramp(corr_dims[0], corr_dims[1], 2 * i) * ext_factor;
                angle                = theta_interp * (1.0f - ramp_mix) + theta * ramp_mix;
            }
            row[i]            = std::cos(angle) * mscale;
            row[half_dim + i] = std::sin(angle) * mscale;
            theta *= theta_scale;
        }
    }

    iluvatar_plugin_buffer * cs_buf = nullptr;
    if (res->table->buffer_alloc(res->dev, n_bytes, &cs_buf) != ILUVATAR_STATUS_SUCCESS || cs_buf == nullptr) {
        return false;
    }
    if (res->table->mem_write(cs_buf, 0, host_cos_sin.data(), n_bytes) != ILUVATAR_STATUS_SUCCESS) {
        res->table->buffer_free(cs_buf);
        return false;
    }
    it->second.cos_sin_buf  = cs_buf;
    it->second.cos_sin_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(res->table->buffer_base(cs_buf)));
    *out_cos_sin_addr       = it->second.cos_sin_addr;
    return true;
}
