#pragma once

#include "flagos-iluvatar-ops.h"
#include "flagos-iluvatar-weights.h"
#include "ggml-impl.h"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace flagos_iluvatar_detail {

constexpr int64_t k_attn_splitk_max_q = 8;
constexpr int64_t k_w4_words_max_m    = 4;
constexpr int64_t k_q4_dequant_min_m  = 5;

inline size_t align_up(size_t value, size_t align) {
    if (align <= 1) {
        return value;
    }
    return ((value + align - 1) / align) * align;
}

inline uint32_t cdiv_u32(int64_t a, int64_t b) {
    if (a <= 0 || b <= 0) {
        return 0;
    }
    const int64_t q = (a + b - 1) / b;
    return q > static_cast<int64_t>(UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(q);
}

inline bool mul_fits_i32(int64_t a, int64_t b) {
    if (a < 0 || b < 0) {
        return false;
    }
    if (a == 0 || b == 0) {
        return true;
    }
    return a <= static_cast<int64_t>(INT32_MAX) / b;
}

inline uint64_t tensor_addr(const ggml_tensor * t) {
    return t != nullptr && t->data != nullptr ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(t->data)) : 0;
}

inline bool tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
        return false;
    }
    const uint64_t a0 = tensor_addr(a);
    const uint64_t a1 = a0 + ggml_nbytes(a);
    const uint64_t b0 = tensor_addr(b);
    const uint64_t b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

inline bool node_is_inplace(const ggml_tensor * node) {
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (node->src[i] != nullptr && tensors_overlap(node, node->src[i])) {
            return true;
        }
    }
    return false;
}

inline bool is_dense_float_type(enum ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16;
}

inline bool is_index_type(enum ggml_type t) {
    return t == GGML_TYPE_I32 || t == GGML_TYPE_I64;
}

inline bool is_quant_wna16_type(enum ggml_type t) {
    return t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q8_0;
}

inline bool node_layouts_ok(const ggml_tensor * op) {
    if (iluvatar_tensor_layout(op) != iluvatar_weight_layout::plain) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (op->src[i] == nullptr) {
            continue;
        }
        const bool allow_repacked =
            (i == 0 && (op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID));
        if (!allow_repacked && iluvatar_tensor_layout(op->src[i]) != iluvatar_weight_layout::plain) {
            return false;
        }
    }
    return true;
}

inline bool elem_strides_valid(const ggml_tensor * t) {
    if (t == nullptr) {
        return false;
    }
    const size_t es = ggml_type_size(t->type);
    if (es == 0 || ggml_blck_size(t->type) != 1) {
        return false;
    }
    for (int k = 0; k < 4; ++k) {
        if (t->nb[k] % es != 0) {
            return false;
        }
    }
    return true;
}

inline void get_elem_strides(const ggml_tensor * t, int64_t out[4]) {
    const size_t es = ggml_type_size(t->type);
    for (int k = 0; k < 4; ++k) {
        out[k] = static_cast<int64_t>(t->nb[k] / es);
    }
}

inline bool is_py_broadcastable(const ggml_tensor * src, const ggml_tensor * dst) {
    if (src == nullptr || dst == nullptr) {
        return false;
    }
    for (int k = 0; k < 4; ++k) {
        if (src->ne[k] != dst->ne[k] && src->ne[k] != 1) {
            return false;
        }
    }
    return true;
}

inline void get_broadcast_strides(const ggml_tensor * src, const ggml_tensor * dst, int64_t out[4]) {
    get_elem_strides(src, out);
    for (int k = 0; k < 4; ++k) {
        if (src->ne[k] == 1 && dst->ne[k] > 1) {
            out[k] = 0;
        }
    }
}

inline bool is_2d_row_flattenable(const ggml_tensor * t) {
    if (!elem_strides_valid(t)) {
        return false;
    }
    if (t->ne[2] == 1 && t->ne[3] == 1) {
        return true;
    }
    if (t->ne[3] == 1) {
        return t->nb[2] == static_cast<size_t>(t->ne[1]) * t->nb[1];
    }
    return t->nb[2] == static_cast<size_t>(t->ne[1]) * t->nb[1] &&
           t->nb[3] == static_cast<size_t>(t->ne[2]) * t->nb[2];
}

inline bool tensor_on_own_buffer(ggml_backend_buffer_type_t own_buft, const ggml_tensor * t) {
    if (t == nullptr || t->buffer == nullptr || own_buft == nullptr) {
        return true;  // Supports_op may be queried before buffer allocation.
    }
    return ggml_backend_buffer_get_type(t->buffer) == own_buft;
}

inline bool node_buffers_ok(ggml_backend_buffer_type_t own_buft, const ggml_tensor * op) {
    if (!tensor_on_own_buffer(own_buft, op)) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (op->src[i] != nullptr && !tensor_on_own_buffer(own_buft, op->src[i])) {
            return false;
        }
    }
    return true;
}

inline uint32_t float_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float op_param_f32(const ggml_tensor * t, int idx) {
    float v = 0.0f;
    std::memcpy(&v, &t->op_params[idx], sizeof(v));
    return v;
}

inline void make_contig_strides(const int64_t shape[4], int64_t out[4]) {
    out[0] = 1;
    out[1] = shape[0];
    out[2] = shape[0] * shape[1];
    out[3] = shape[0] * shape[1] * shape[2];
}

struct kernel_query {
    enum ggml_op                 op                 = GGML_OP_NONE;
    enum ggml_type               dtype_dst          = GGML_TYPE_F32;
    std::vector<enum ggml_type>  dtype_src;
    const char *                 variant            = nullptr;
    int32_t                      glu_op             = -1;
    int32_t                      unary_op           = -1;
    int32_t                      head_dim           = 0;
    int32_t                      group_head         = 0;
    int32_t                      split_k            = 0;
    int32_t                      n_heads            = 0;
    int32_t                      rotary_interleaved = -1;
    int32_t                      has_mask           = -1;
    int32_t                      even_k             = -1;
    int32_t                      top_k              = 0;
    int32_t                      quant_bits         = 0;
    int32_t                      group_size         = 0;
    int32_t                      descending         = -1;
    int32_t                      conv_width         = 0;
    int32_t                      mrope_interleaved  = -1;
    bool                         require_zero_bias_ok = true;
    int64_t                      m                  = 0;
    int64_t                      n                  = 0;
    int64_t                      k                  = 0;
    int64_t                      ne                 = 0;
};

struct kernel_selection {
    const iluvatar_bound_kernel *              chosen = nullptr;
    std::vector<const iluvatar_bound_kernel *> siblings;
    const iluvatar_runtime_resources *         res = nullptr;
    std::string                                cache_key;
};

struct iluvatar_step_ctx {
    uint64_t src0 = 0;          bool src0_is_ws = false;
    uint64_t src1 = 0;          bool src1_is_ws = false;
    uint64_t src2 = 0;          bool src2_is_ws = false;
    uint64_t src3 = 0;          bool src3_is_ws = false;
    uint64_t dst  = 0;          bool dst_is_ws  = false;
    uint64_t ws_ptr = 0;        bool ws_ptr_is_ws = false;
    uint64_t zero_ptr = 0;
    uint64_t inv_rms_ptr = 0;   bool inv_rms_is_ws = false;
    uint64_t ln_mean_ptr = 0;   bool ln_mean_is_ws = false;
    uint64_t ln_rstd_ptr = 0;   bool ln_rstd_is_ws = false;
    uint64_t rope_cos_ptr = 0;
    uint64_t rope_sin_ptr = 0;
    uint64_t attn_m_ptr = 0;    bool attn_m_is_ws = false;
    uint64_t attn_pout_ptr = 0; bool attn_pout_is_ws = false;
    uint64_t attn_pl_ptr = 0;   bool attn_pl_is_ws = false;
    uint64_t attn_pm_ptr = 0;   bool attn_pm_is_ws = false;
    uint64_t attn_tile_type = 0;
    uint64_t attn_zero_range = 0;
    uint64_t attn_partial_idx = 0;
    bool     attn_sched_in_ws = false;

    int64_t nelements = 0;
    int64_t nrows     = 0;
    int64_t ne[4]      = { 1, 1, 1, 1 };
    int64_t src0_ne[4] = { 1, 1, 1, 1 };
    int64_t src1_ne[4] = { 1, 1, 1, 1 };
    int64_t dst_s[4]   = { 1, 1, 1, 1 };
    int64_t src0_s[4]  = { 1, 1, 1, 1 };
    int64_t src1_s[4]  = { 1, 1, 1, 1 };
    int64_t src2_s[4]  = { 1, 1, 1, 1 };
    int64_t src3_s[4]  = { 1, 1, 1, 1 };

    float   op_f32_0 = 0.0f;
    float   op_f32_1 = 0.0f;
    int32_t op_i32_0 = 0;
    int32_t op_i32_1 = 0;

    int64_t mm_m     = 0;
    int64_t mm_n     = 0;
    int64_t mm_k     = 0;
    int64_t mm_batch = 1;

    int64_t attn_z        = 1;
    int64_t attn_q_heads  = 1;
    int64_t attn_kv_heads = 1;
    int64_t attn_q_ctx    = 1;
    int64_t attn_kv_ctx   = 1;
    float   attn_sm_scale = 1.0f;
    int64_t attn_op_sb       = 0;
    int64_t attn_op_sh       = 0;
    int64_t attn_op_ss       = 0;
    int64_t attn_op_sd       = 1;
    int64_t attn_n_kv_blocks = 0;

    int64_t rope_seq_len = 1;
    int64_t rope_cos_s   = 0;
    int64_t rope_sin_s   = 0;
    int64_t rope_pos_s   = 1;

    int64_t idx_dim_size = 0;
    int64_t idx_len      = 0;
    int64_t idx_inner    = 0;
    int64_t idx_outer    = 1;

    int64_t cat_L              = 0;
    int64_t cat_out_base       = 0;
    int64_t cat_out_row_stride = 0;
    int64_t cat_outer          = 1;
    int64_t cat_s[8]           = { 1, 1, 1, 1, 1, 1, 1, 1 };
    int64_t cat_k[8]           = { 0, 0, 0, 0, 0, 0, 0, 0 };

    // Phase 1: MoE & W4A16/W8A16
    uint64_t moe_b_scale_ptr     = 0; bool moe_b_scale_is_ws     = false;
    uint64_t moe_sorted_ids_ptr  = 0; bool moe_sorted_ids_is_ws  = false;
    uint64_t moe_expert_ids_ptr  = 0; bool moe_expert_ids_is_ws  = false;
    uint64_t moe_num_padded_ptr  = 0; bool moe_num_padded_is_ws  = false;
    uint64_t moe_tokens_cnts_ptr = 0; bool moe_tokens_cnts_is_ws = false;
    uint64_t moe_cumsum_ptr      = 0; bool moe_cumsum_is_ws      = false;
    int64_t  moe_em               = 0;
    int64_t  moe_num_valid_tokens = 0;
    int64_t  moe_num_experts      = 0;
    int64_t  moe_numel_sorted     = 0;
    int64_t  moe_numel_experts    = 0;
    int64_t  moe_b_scale_se       = 0;
    int64_t  moe_b_scale_sk       = 0;
    int64_t  moe_b_scale_sn       = 1;

    // Phase 2: Gated Delta Net
    uint64_t gdn_beta_ptr        = 0; bool gdn_beta_is_ws        = false;
    uint64_t gdn_state_ptr       = 0; bool gdn_state_is_ws       = false;
    uint64_t gdn_final_state_ptr = 0; bool gdn_final_state_is_ws = false;
    float    gdn_scale           = 1.0f;
    int64_t  gdn_t               = 1;
    int64_t  gdn_h               = 1;
    int64_t  gdn_hv              = 1;
    int64_t  gdn_k               = 1;
    int64_t  gdn_v               = 1;
    int64_t  gdn_pool            = 1;
    int64_t  gdn_bs[4]           = { 0, 0, 0, 0 };
    int64_t  gdn_ss[4]           = { 0, 0, 0, 1 };

    // Phase 2: SSM_CONV
    int64_t conv_n     = 1;
    int64_t conv_in_w  = 1;
    int64_t conv_c     = 1;
    int64_t conv_out_w = 1;

    // Phase 2: M-RoPE / IMRoPE
    int64_t mrope_n_heads   = 1;
    int64_t mrope_head_size = 0;
    int64_t mrope_st        = 0;
    int64_t mrope_sh        = 0;
    int64_t mrope_sw        = 0;
};

// Core kernel selection, launch emission, and staging helpers (flagos-iluvatar-ops.cpp)
bool matches_query(const iluvatar_bound_kernel & bk, const kernel_query & q);
size_t tensor_span_bytes(const ggml_tensor * t);
std::string make_shape_key(int64_t m, int64_t n, int64_t k, int64_t ne);
bool kernel_rank_less(const iluvatar_bound_kernel * a, const iluvatar_bound_kernel * b);
const std::vector<const iluvatar_bound_kernel *> * get_indexed_bucket(const iluvatar_runtime_resources * res,
                                                                      enum ggml_op op, const char * variant);
kernel_selection select_kernels(const std::vector<iluvatar_bound_kernel> & kernels,
                                const iluvatar_runtime_resources * res, const kernel_query & q,
                                bool use_autotune_cache = true);
const iluvatar_bound_kernel * find_any_kernel(const std::vector<iluvatar_bound_kernel> & kernels,
                                              const iluvatar_runtime_resources * res, const kernel_query & q);
bool emit_step_from_selection(const kernel_selection & sel, const iluvatar_step_ctx & ctx, const ggml_tensor * node,
                              bool allow_runtime_tune, size_t * io_ws, size_t buffer_alignment,
                              std::vector<iluvatar_plan_step> & out_steps,
                              std::vector<iluvatar_launch_arg> & out_args,
                              std::vector<iluvatar_plan_step_meta> & out_meta,
                              std::vector<iluvatar_pending_tune> & out_pending_tunes);
bool emit_copy_step(const std::vector<iluvatar_bound_kernel> & kernels, iluvatar_runtime_resources * res,
                    const ggml_tensor * node,
                    enum ggml_type src_dt, uint64_t src_addr, bool src_is_ws, const int64_t src_s[4],
                    enum ggml_type dst_dt, uint64_t dst_addr, bool dst_is_ws, const int64_t dst_s[4],
                    const int64_t shape[4], bool both_contig,
                    size_t * io_ws, size_t align,
                    std::vector<iluvatar_plan_step> & out_steps,
                    std::vector<iluvatar_launch_arg> & out_args,
                    std::vector<iluvatar_plan_step_meta> & out_meta,
                    std::vector<iluvatar_pending_tune> & out_pending_tunes);
bool has_copy_kernel(const std::vector<iluvatar_bound_kernel> & kernels, const iluvatar_runtime_resources * res,
                     enum ggml_type src_dt, enum ggml_type dst_dt, int64_t ne);
bool stage_activation_to_dtype(const std::vector<iluvatar_bound_kernel> & kernels, iluvatar_runtime_resources * res,
                               const ggml_tensor * node, const ggml_tensor * x, enum ggml_type target_dt,
                               bool require_contig, iluvatar_plan_build_state * plan_state,
                               size_t * io_ws, size_t align,
                               std::vector<iluvatar_plan_step> & out_steps,
                               std::vector<iluvatar_launch_arg> & out_args,
                               std::vector<iluvatar_plan_step_meta> & out_meta,
                               std::vector<iluvatar_pending_tune> & out_pending_tunes,
                               uint64_t * out_addr, bool * out_is_ws, int64_t out_s[4]);

// Attention op family (flagos-iluvatar-ops-attn.cpp)
bool supports_flash_attn(const std::vector<iluvatar_bound_kernel> & kernels,
                         const iluvatar_runtime_resources * res, const ggml_tensor * op);
bool plan_flash_attn(
    const std::vector<iluvatar_bound_kernel> & kernels,
    iluvatar_runtime_resources * res, const ggml_tensor * node, size_t buffer_alignment,
    size_t ws, int64_t ne, bool can_tune_op,
    std::vector<iluvatar_plan_step> & out_steps,
    std::vector<iluvatar_launch_arg> & out_args,
    std::vector<iluvatar_plan_step_meta> & out_meta,
    std::vector<iluvatar_pending_tune> & out_pending_tunes,
    size_t * out_node_ws, iluvatar_plan_build_state * plan_state);

// GEMM & MoE op family (flagos-iluvatar-ops-gemm.cpp)
bool supports_mul_mat(const std::vector<iluvatar_bound_kernel> & kernels,
                      const iluvatar_runtime_resources * res, const ggml_tensor * op);
bool supports_mul_mat_id(const std::vector<iluvatar_bound_kernel> & kernels,
                         const iluvatar_runtime_resources * res, const ggml_tensor * op);
bool plan_mul_mat(
    const std::vector<iluvatar_bound_kernel> & kernels,
    iluvatar_runtime_resources * res, const ggml_tensor * node, size_t buffer_alignment,
    size_t ws, int64_t ne, bool can_tune_op,
    std::vector<iluvatar_plan_step> & out_steps,
    std::vector<iluvatar_launch_arg> & out_args,
    std::vector<iluvatar_plan_step_meta> & out_meta,
    std::vector<iluvatar_pending_tune> & out_pending_tunes,
    size_t * out_node_ws, iluvatar_plan_build_state * plan_state);
bool plan_mul_mat_id(
    const std::vector<iluvatar_bound_kernel> & kernels,
    iluvatar_runtime_resources * res, const ggml_tensor * node, size_t buffer_alignment,
    size_t ws, int64_t ne, bool can_tune_op,
    std::vector<iluvatar_plan_step> & out_steps,
    std::vector<iluvatar_launch_arg> & out_args,
    std::vector<iluvatar_plan_step_meta> & out_meta,
    std::vector<iluvatar_pending_tune> & out_pending_tunes,
    size_t * out_node_ws, iluvatar_plan_build_state * plan_state);

// Hybrid / RoPE / Softmax op family (flagos-iluvatar-ops-hybrid.cpp)
bool supports_gated_delta_net(const std::vector<iluvatar_bound_kernel> & kernels,
                              const iluvatar_runtime_resources * res, const ggml_tensor * op);
bool supports_ssm_conv(const std::vector<iluvatar_bound_kernel> & kernels,
                       const iluvatar_runtime_resources * res, const ggml_tensor * op);
bool supports_l2_norm(const std::vector<iluvatar_bound_kernel> & kernels,
                      const iluvatar_runtime_resources * res, const ggml_tensor * op);
bool supports_rope(const std::vector<iluvatar_bound_kernel> & kernels,
                   const iluvatar_runtime_resources * res, const ggml_tensor * op);
bool supports_soft_max(const std::vector<iluvatar_bound_kernel> & kernels,
                       const iluvatar_runtime_resources * res, const ggml_tensor * op);
bool plan_soft_max(
    const std::vector<iluvatar_bound_kernel> & kernels,
    iluvatar_runtime_resources * res, const ggml_tensor * node, size_t buffer_alignment,
    size_t ws, int64_t ne, bool can_tune_op,
    std::vector<iluvatar_plan_step> & out_steps,
    std::vector<iluvatar_launch_arg> & out_args,
    std::vector<iluvatar_plan_step_meta> & out_meta,
    std::vector<iluvatar_pending_tune> & out_pending_tunes,
    size_t * out_node_ws, iluvatar_plan_build_state * plan_state);
bool plan_rope(
    const std::vector<iluvatar_bound_kernel> & kernels,
    iluvatar_runtime_resources * res, const ggml_tensor * node, size_t buffer_alignment,
    size_t ws, int64_t ne, bool can_tune_op,
    std::vector<iluvatar_plan_step> & out_steps,
    std::vector<iluvatar_launch_arg> & out_args,
    std::vector<iluvatar_plan_step_meta> & out_meta,
    std::vector<iluvatar_pending_tune> & out_pending_tunes,
    size_t * out_node_ws, iluvatar_plan_build_state * plan_state);
bool plan_gated_delta_net(
    const std::vector<iluvatar_bound_kernel> & kernels,
    iluvatar_runtime_resources * res, const ggml_tensor * node, size_t buffer_alignment,
    size_t ws, int64_t ne, bool can_tune_op,
    std::vector<iluvatar_plan_step> & out_steps,
    std::vector<iluvatar_launch_arg> & out_args,
    std::vector<iluvatar_plan_step_meta> & out_meta,
    std::vector<iluvatar_pending_tune> & out_pending_tunes,
    size_t * out_node_ws, iluvatar_plan_build_state * plan_state);
bool plan_ssm_conv(
    const std::vector<iluvatar_bound_kernel> & kernels,
    iluvatar_runtime_resources * res, const ggml_tensor * node, size_t buffer_alignment,
    size_t ws, int64_t ne, bool can_tune_op,
    std::vector<iluvatar_plan_step> & out_steps,
    std::vector<iluvatar_launch_arg> & out_args,
    std::vector<iluvatar_plan_step_meta> & out_meta,
    std::vector<iluvatar_pending_tune> & out_pending_tunes,
    size_t * out_node_ws, iluvatar_plan_build_state * plan_state);
bool plan_l2_norm(
    const std::vector<iluvatar_bound_kernel> & kernels,
    iluvatar_runtime_resources * res, const ggml_tensor * node, size_t buffer_alignment,
    size_t ws, int64_t ne, bool can_tune_op,
    std::vector<iluvatar_plan_step> & out_steps,
    std::vector<iluvatar_launch_arg> & out_args,
    std::vector<iluvatar_plan_step_meta> & out_meta,
    std::vector<iluvatar_pending_tune> & out_pending_tunes,
    size_t * out_node_ws, iluvatar_plan_build_state * plan_state);

}  // namespace flagos_iluvatar_detail
