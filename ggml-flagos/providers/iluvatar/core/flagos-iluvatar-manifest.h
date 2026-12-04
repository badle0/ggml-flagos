#pragma once

#include "flagos-iluvatar-plugin.h"
#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

enum class iluvatar_grid_mode {
    flat_1d,        // (ceil(nelements / block_elems), 1, 1)
    rows_1d,        // (nrows, 1, 1)
    rows_2d,        // (nrows, ceil(ne0 / block_elems), 1)
    flash_attn_3d,  // (ceil(n_q / block_elems), n_head, n_stream)
    gdn_3d,         // (ceil(S_v / block_elems), H, n_seqs)
};

enum class iluvatar_arg_role {
    src0,
    src1,
    src2,
    src3,
    src4,
    src5,
    src6,
    src7,
    src8,
    src9,
    dst,
    nelements,
    nrows,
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
    src2_ne0,
    src2_ne1,
    src2_ne2,
    src2_ne3,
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
    src4_s1,
    src4_s2,
    src4_s3,
    src5_s3,
    src6_s1,
    src6_s2,
    src6_s3,
    src7_s1,
    src7_s2,
    src7_s3,
    src8_s1,
    src8_s2,
    src8_s3,
    src0_nb1,
    src0_nb2,
    src0_nb3,
    op_param_f32_0,
    op_param_f32_1,
    op_param_f32_2,
    op_param_i32_0,
    op_param_i32_1,
    op_param_i32_2,
    op_param_i32_3,
    op_param_i32_4,
    op_param_i32_5,
    op_param_i32_6,
    op_param_i32_7,
    has_src1,
    has_src2,
    has_src3,
    has_src4,
    has_src6,
    rope_n_dims,
    rope_mode,
    rope_sec0,
    rope_sec1,
    rope_sec2,
    rope_sec3,
    rope_freq_scale,
    rope_ext_factor,
    rope_mscale,
    rope_corr_dim0,
    rope_inv_corr_span,
    rope_log_freq_base,
    softmax_n_head_log2,
    softmax_m0_exp,
    softmax_m1_exp,
    fa_n_kv,
    fa_rk2,
    fa_rk3,
    fa_rv2,
    fa_rv3,
    fa_mask_ne2,
    fa_mask_ne3,
    fa_eff_scale,
    fa_max_bias,
    fa_logit_softcap,
    fa_n_head_log2,
    fa_m0_exp,
    fa_m1_exp,
    fa_n_splits,
    ws_ptr,
    gdn_rq3,
    gdn_rk3,
    gdn_kda,
    gdn_k_snaps,
    gdn_n_pend,
    gdn_keep,
    gdn_scale,
    global_scratch,
    profile_scratch,
};

struct iluvatar_manifest_arg {
    iluvatar_arg_role      role  = iluvatar_arg_role::src0;
    enum iluvatar_arg_kind kind  = ILUVATAR_ARG_PTR_DEVICE;
    uint32_t               bytes = 0;
};

struct iluvatar_manifest_contract {
    enum ggml_type              dtype_dst         = GGML_TYPE_F32;
    std::vector<enum ggml_type> dtype_src;
    bool                        contiguous        = true;
    bool                        same_shape        = true;
    int64_t                     max_ne            = 2147483647LL;
    int32_t                     glu_op            = -1;  // -1 = unspecified, else enum ggml_glu_op
    int32_t                     unary_op          = -1;  // -1 = unspecified, else enum ggml_unary_op
    bool                        require_zero_bias = false;
    int32_t                     head_dim          = 0;   // 0 = unspecified, else 64 / 128 / 256 for FLASH_ATTN_EXT
    std::string                 variant;                 // optional disambiguator ("contig", "bcast", "split", "single", ...)
};

struct iluvatar_manifest_launch {
    iluvatar_grid_mode grid_mode             = iluvatar_grid_mode::flat_1d;
    uint32_t           block_x               = 256;
    uint32_t           block_y               = 1;
    uint32_t           block_z               = 1;
    uint32_t           num_warps             = 4;
    uint32_t           num_ctas              = 1;
    uint32_t           block_elems           = 256;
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
    iluvatar_manifest_contract         contract;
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
    std::vector<iluvatar_manifest_kernel> kernels;
};

// Lowercase 64-character SHA-256 hex digest (self-contained, no OpenSSL link required).
std::string iluvatar_sha256_hex(const uint8_t * data, size_t size);

// Resolves manifest.json path using GGML_FLAGOS_KERNEL_DIR (strict override when set), else
// <lib_dir>/../share/ggml/flagos/iluvatar/<arch>/manifest.json or
// <lib_dir>/share/ggml/flagos/iluvatar/<arch>/manifest.json.
std::string iluvatar_resolve_manifest_path(const char * plugin_path, const char * arch);

// Loads, parses, and validates manifest.json + its referenced cubin artifacts.
bool iluvatar_manifest_load(const std::string & manifest_path, const char * expected_arch,
                            uint32_t expected_warp_size, iluvatar_manifest * out, std::string * detail);
