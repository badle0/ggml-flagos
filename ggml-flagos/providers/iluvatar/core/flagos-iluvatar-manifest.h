#pragma once

#include "flagos-iluvatar-plugin.h"
#include "ggml.h"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

enum class iluvatar_grid_mode {
    flat_1d,         // (ceil(nelements / block_elems), 1, 1)
    tiles_1d,        // FlagGems _iluvatar pointwise_dynamic 1D tile grid (capped at 65536 with tiles_per_cta)
    rows_1d,         // (nrows, 1, 1)
    swiglu_2d,       // (ceil(nrows / tile_m), ceil(ne0 / tile_n), 1)
    linear_2d,       // (ceil(M / tile_m) * ceil(N / tile_n), 1, 1)
    mv_1d,           // (ceil(N / tile_n), 1, 1)
    bmm_3d,          // (ceil(M / tile_m), ceil(N / tile_n), batch)
    attn_prefill_2d, // (Z * q_head_num, ceil(Q_CTX / tile_m), 1)  [_iluvatar _attn_fwd_prefill]
    attn_fwd_2d,     // (ceil(Q_CTX / tile_m), Z * q_head_num, 1)  [flag_gems 5.4.0 ops.attention::_attn_fwd]
    attn_decode_2d,         // (split_k, Z * q_head_num, 1)
    attn_reduce_1d,         // (Z * q_head_num, 1, 1)
    attn_masked_decode_2d,     // (split_k, Q_CTX * Z * q_head_num, 1)
    attn_masked_decode_gqa_2d, // (split_k, Q_CTX * Z * kv_head_num, 1)
    attn_masked_reduce_1d,     // (Q_CTX * Z * q_head_num, 1, 1)
    attn_mask_classify_2d,     // (ceil(Q_CTX / tile_m), ceil(KV_CTX / tile_n), 1)
    attn_mask_schedule_1d,     // (ceil(Q_CTX / tile_m), 1, 1)
    index_2d,        // (ceil(M / tile_m), ceil(N / tile_n), 1)
    index_copy_3d,   // (ceil(inner / tile_n), ceil(L / tile_m), outer)
    cat_copy_1d,         // (outer * ceil(L / block_elems), 1, 1)
    cat_general_1d,      // (ceil(outer / tile_m) * ceil(L / tile_n), 1, 1)
    rope_1d,             // (seq_len, 1, 1)
    // Phase 1: MoE & quantized WNA16
    moe_gemm_1d,         // (ceil(EM / tile_m) * ceil(N / tile_n), 1, 1)
    moe_words_2d,        // (ceil(N / tile_n), num_valid_tokens, 1)
    dequant_q4_2d,       // (ceil(N / tile_n), ceil(K / tile_k), 1)
    moe_align_experts_1d,// (num_experts, 1, 1)
    moe_align_routes_1d, // (num_valid_tokens, 1, 1)
    single_cta_1d,       // (1, 1, 1)
    // Phase 2: Qwen3.5 hybrid (GDN, SSM_CONV, M-RoPE/IMRoPE, L2_NORM)
    gdn_recurrent_1d,    // (n_seqs * HV * ceil(V / tile_n), 1, 1)
    ssm_conv_2d,         // (ceil(n_s * n_t / tile_m), ceil(d_inner / tile_n), 1)
    mrope_2d,            // (n_tokens, n_heads, 1)
    l2_norm_1d,          // (ceil(nrows / tile_m), 1, 1)
};

enum class iluvatar_arg_role {
    // Device pointers
    src0,
    src1,
    src2,
    src3,
    dst,
    ws_ptr,
    zero_ptr,
    inv_rms_ptr,
    ln_mean_ptr,
    ln_rstd_ptr,
    rope_cos_ptr,
    rope_sin_ptr,
    attn_m_ptr,
    attn_partial_out_ptr,
    attn_partial_l_ptr,
    attn_partial_m_ptr,
    attn_tile_type,
    attn_zero_range,
    attn_partial_idx,
    global_scratch,
    profile_scratch,

    // Generic dimensions & counts
    nelements,
    nrows,
    tiles_per_cta,
    ne0,
    ne1,
    ne2,
    ne3,
    src0_ne0,
    src0_ne1,
    src0_ne2,
    src0_ne3,
    src1_ne0,
    src1_ne1,
    src1_ne2,
    src1_ne3,

    // Element strides
    dst_s0,
    dst_s1,
    dst_s2,
    dst_s3,
    src0_s0,
    src0_s1,
    src0_s2,
    src0_s3,
    src1_s0,
    src1_s1,
    src1_s2,
    src1_s3,
    src2_s0,
    src2_s1,
    src2_s2,
    src2_s3,
    src3_s0,
    src3_s1,
    src3_s2,
    src3_s3,

    // Constants & ggml op_params
    const_i32_0,
    const_i32_1,
    const_i64_0,
    const_i64_1,
    const_f32_0,
    const_f32_1,
    const_f32_20,
    op_param_f32_0,
    op_param_f32_1,
    op_param_i32_0,
    op_param_i32_1,

    // Matrix ops (linear_kernel / mv_kernel / bmm_kernel)
    mm_m,
    mm_n,
    mm_k,

    // Flash attention (_iluvatar/ops/attention.py)
    attn_z,
    attn_q_heads,
    attn_kv_heads,
    attn_q_ctx,
    attn_kv_ctx,
    attn_sm_scale,
    attn_op_sb,
    attn_op_sh,
    attn_op_ss,
    attn_op_sd,
    attn_n_kv_blocks,

    // Rotary embedding (fused/rotary_embedding.py)
    rope_seq_len,
    rope_cos_stride_s,
    rope_sin_stride_s,
    rope_pos_stride_s,

    // Index / index_copy_ (ops/index.py, _iluvatar/ops/index_copy_.py)
    idx_dim_size,
    idx_len,
    idx_inner,
    idx_outer,

    // Concatenate (_iluvatar/ops/concatenate.py)
    cat_L,
    cat_out_base,
    cat_out_row_stride,
    cat_outer,
    cat_s0,
    cat_s1,
    cat_s2,
    cat_s3,
    cat_s4,
    cat_s5,
    cat_s6,
    cat_s7,
    cat_k0,
    cat_k1,
    cat_k2,
    cat_k3,
    cat_k4,
    cat_k5,
    cat_k6,
    cat_k7,

    // Phase 1: MoE & W4A16/W8A16 (fused_moe_kernel_gptq_awq, fused_moe_kernel, moe_align_block_size)
    moe_b_scale_ptr,
    moe_sorted_ids_ptr,
    moe_expert_ids_ptr,
    moe_num_padded_ptr,
    moe_tokens_cnts_ptr,
    moe_cumsum_ptr,
    moe_em,
    moe_num_valid_tokens,
    moe_num_experts,
    moe_numel_sorted,
    moe_numel_experts,
    moe_b_scale_se,
    moe_b_scale_sk,
    moe_b_scale_sn,

    // Phase 2: Gated Delta Net (FLA _recurrent_gdn_kernel)
    gdn_beta_ptr,
    gdn_state_ptr,
    gdn_final_state_ptr,
    gdn_scale,
    gdn_t,
    gdn_h,
    gdn_hv,
    gdn_k,
    gdn_v,
    gdn_pool,
    gdn_bs0,
    gdn_bs1,
    gdn_bs2,
    gdn_bs3,
    gdn_ss0,
    gdn_ss1,
    gdn_ss2,
    gdn_ss3,

    // Phase 2: SSM_CONV (_iluvatar conv_depthwise2d_forward_kernel)
    conv_n,
    conv_in_w,
    conv_c,
    conv_out_w,

    // Phase 2: M-RoPE / IMRoPE (fused/mrope.py::_mrope_key_tail_kernel)
    mrope_n_heads,
    mrope_head_size,
    mrope_st,
    mrope_sh,
    mrope_sw,
};

struct iluvatar_manifest_arg {
    iluvatar_arg_role      role  = iluvatar_arg_role::src0;
    enum iluvatar_arg_kind kind  = ILUVATAR_ARG_PTR_DEVICE;
    uint32_t               bytes = 0;
};

struct iluvatar_shape_bucket {
    int64_t min_m  = 0;
    int64_t max_m  = INT64_MAX;
    int64_t min_n  = 0;
    int64_t max_n  = INT64_MAX;
    int64_t min_k  = 0;
    int64_t max_k  = INT64_MAX;
    int64_t min_ne = 0;
    int64_t max_ne = INT64_MAX;

    bool matches(int64_t m, int64_t n, int64_t k, int64_t ne) const {
        return m >= min_m && m <= max_m &&
               n >= min_n && n <= max_n &&
               k >= min_k && k <= max_k &&
               ne >= min_ne && ne <= max_ne;
    }
};

struct iluvatar_manifest_contract {
    enum ggml_type              dtype_dst          = GGML_TYPE_F32;
    std::vector<enum ggml_type> dtype_src;
    bool                        contiguous         = true;
    bool                        same_shape         = true;
    int64_t                     max_ne             = 2147483647LL;
    int32_t                     glu_op             = -1;  // -1 = unspecified, else enum ggml_glu_op
    int32_t                     unary_op           = -1;  // -1 = unspecified, else enum ggml_unary_op
    bool                        require_zero_bias  = false;
    int32_t                     head_dim           = 0;   // 0 = unspecified, else 64 / 128 / 256
    int32_t                     group_head         = 0;   // 0 = unspecified, else GQA ratio (1, 2, 4, 8)
    int32_t                     split_k            = 0;   // 0 = unspecified, else decode split-K count
    int32_t                     n_heads            = 0;   // 0 = unspecified, else RoPE NUM_Q_HEADS
    int32_t                     rotary_interleaved = -1;  // -1 = unspecified, 0 = NEOX, 1 = NORMAL
    int32_t                     has_mask           = -1;  // -1 = unspecified, 0 = unmasked, 1 = masked
    int32_t                     even_k             = -1;  // -1 = unspecified, 0 = general, 1 = K % BLOCK_K == 0
    int32_t                     top_k              = 0;   // 0 = unspecified, else MoE top_k (1 for dense WNA16)
    int32_t                     quant_bits         = 0;   // 0 = dense float, 4 = Q4_0 W4A16, 8 = Q8_0 W8A16
    int32_t                     group_size         = 0;   // 0 = unspecified, else quantization group size (32)
    int32_t                     descending         = -1;  // -1 = unspecified, 0 = asc, 1 = desc (ARGSORT)
    int32_t                     conv_width         = 0;   // 0 = unspecified, else SSM_CONV d_conv (2, 3, 4)
    int32_t                     mrope_interleaved  = -1;  // -1 = unspecified, 0 = MROPE, 1 = IMROPE
    std::string                 variant;                  // optional disambiguator ("rank1", "rank4", "linear", ...)
    iluvatar_shape_bucket       shape_bucket;
};

struct iluvatar_tune_meta {
    std::string group;            // shared group ID for sibling autotune configs
    std::string config_id;        // human-readable config label (e.g., "bm64_bn64_bk32_w4_s2")
    uint32_t    num_stages = 1;
    int64_t     bench_ns   = -1;  // offline benchmark latency in nanoseconds (-1 if unmeasured)
    bool        is_default = true;
};

struct iluvatar_manifest_launch {
    iluvatar_grid_mode grid_mode             = iluvatar_grid_mode::flat_1d;
    uint32_t           block_x               = 256;
    uint32_t           block_y               = 1;
    uint32_t           block_z               = 1;
    uint32_t           num_warps             = 4;
    uint32_t           num_ctas              = 1;
    uint32_t           block_elems           = 256;
    uint32_t           tile_m                = 1;
    uint32_t           tile_n                = 1;
    uint32_t           tile_k                = 1;
    uint32_t           shared_mem_bytes      = 0;
    size_t             global_scratch_bytes  = 0;
    size_t             global_scratch_align  = 1;
    size_t             profile_scratch_bytes = 0;
    size_t             profile_scratch_align = 1;
};

struct iluvatar_manifest_kernel {
    std::string                        id;
    enum ggml_op                       op = GGML_OP_NONE;
    std::string                        artifact;
    std::string                        format;
    std::string                        sha256;
    std::string                        symbol;
    std::string                        kernel_source;  // e.g. "flag_gems.runtime.backend._iluvatar.ops.linear::linear_kernel"
    iluvatar_manifest_contract         contract;
    iluvatar_tune_meta                 tune;
    iluvatar_manifest_launch           launch;
    std::vector<iluvatar_manifest_arg> args;
    std::vector<uint8_t>               artifact_bytes;
};

struct iluvatar_manifest {
    uint32_t                              schema_version = 0;
    std::string                           target_backend;
    std::string                           target_arch;
    uint32_t                              target_cc_major  = 0;
    uint32_t                              target_cc_minor  = 0;
    uint32_t                              target_warp_size = 0;
    std::string                           compiler_name;
    std::string                           compiler_version;
    std::string                           compiler_api;
    std::string                           flaggems_backend;
    std::string                           flaggems_commit;
    std::string                           flaggems_ext_commit;
    std::string                           runtime_dim_shim;
    std::string                           autotune_mode;
    std::string                           manifest_sha256;
    std::vector<iluvatar_manifest_kernel> kernels;
};

// Lowercase 64-character SHA-256 hex digest (self-contained, no OpenSSL link required).
std::string iluvatar_sha256_hex(const uint8_t * data, size_t size);

// Resolves manifest.json path using GGML_FLAGOS_KERNEL_DIR (strict override when set), else
// <lib_dir>/../share/ggml/flagos/iluvatar/<arch>/manifest.json or
// <lib_dir>/share/ggml/flagos/iluvatar/<arch>/manifest.json.
std::string iluvatar_resolve_manifest_path(const char * plugin_path, const char * arch);

// Loads, parses, and validates manifest.json (schema_version 2) + its referenced cubin artifacts.
bool iluvatar_manifest_load(const std::string & manifest_path, const char * expected_arch,
                            uint32_t expected_warp_size, iluvatar_manifest * out, std::string * detail);
