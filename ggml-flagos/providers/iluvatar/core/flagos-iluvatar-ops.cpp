#include "flagos-iluvatar-ops.h"
#include "flagos-iluvatar-weights.h"

#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

namespace {

size_t align_up(size_t value, size_t align) {
    if (align <= 1) {
        return value;
    }
    return ((value + align - 1) / align) * align;
}

uint32_t cdiv_u32(int64_t a, int64_t b) {
    if (a <= 0 || b <= 0) {
        return 0;
    }
    const int64_t q = (a + b - 1) / b;
    return q > static_cast<int64_t>(UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(q);
}

bool mul_fits_i32(int64_t a, int64_t b) {
    if (a < 0 || b < 0) {
        return false;
    }
    if (a == 0 || b == 0) {
        return true;
    }
    return a <= static_cast<int64_t>(INT32_MAX) / b;
}

uint64_t tensor_addr(const ggml_tensor * t) {
    return t != nullptr && t->data != nullptr ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(t->data)) : 0;
}

bool tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
        return false;
    }
    const uint64_t a0 = tensor_addr(a);
    const uint64_t a1 = a0 + ggml_nbytes(a);
    const uint64_t b0 = tensor_addr(b);
    const uint64_t b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

bool node_is_inplace(const ggml_tensor * node) {
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (node->src[i] != nullptr && tensors_overlap(node, node->src[i])) {
            return true;
        }
    }
    return false;
}

bool is_dense_float_type(enum ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16;
}

bool is_index_type(enum ggml_type t) {
    return t == GGML_TYPE_I32 || t == GGML_TYPE_I64;
}

bool is_quant_wna16_type(enum ggml_type t) {
    return t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q8_0;
}

bool node_layouts_ok(const ggml_tensor * op) {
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

bool elem_strides_valid(const ggml_tensor * t) {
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

void get_elem_strides(const ggml_tensor * t, int64_t out[4]) {
    const size_t es = ggml_type_size(t->type);
    for (int k = 0; k < 4; ++k) {
        out[k] = static_cast<int64_t>(t->nb[k] / es);
    }
}

bool is_py_broadcastable(const ggml_tensor * src, const ggml_tensor * dst) {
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

void get_broadcast_strides(const ggml_tensor * src, const ggml_tensor * dst, int64_t out[4]) {
    get_elem_strides(src, out);
    for (int k = 0; k < 4; ++k) {
        if (src->ne[k] == 1 && dst->ne[k] > 1) {
            out[k] = 0;
        }
    }
}

bool is_2d_row_flattenable(const ggml_tensor * t) {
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

bool is_op_disabled_by_env(enum ggml_op op) {
    const char * env = std::getenv("GGML_FLAGOS_DISABLE_OPS");
    if (env == nullptr || env[0] == '\0') {
        return false;
    }
    const char * name = ggml_op_name(op);
    if (name == nullptr) {
        return false;
    }
    const size_t nlen = std::strlen(name);
    const char * p    = env;
    while (*p != '\0') {
        while (*p == ',' || *p == ' ' || *p == '\t') {
            ++p;
        }
        const char * start = p;
        while (*p != '\0' && *p != ',' && *p != ' ' && *p != '\t') {
            ++p;
        }
        const size_t len = static_cast<size_t>(p - start);
        if (len == nlen && std::memcmp(start, name, nlen) == 0) {
            return true;
        }
    }
    return false;
}

bool tensor_on_own_buffer(ggml_backend_buffer_type_t own_buft, const ggml_tensor * t) {
    if (t == nullptr || t->buffer == nullptr || own_buft == nullptr) {
        return true;  // Supports_op may be queried before buffer allocation.
    }
    return ggml_backend_buffer_get_type(t->buffer) == own_buft;
}

bool node_buffers_ok(ggml_backend_buffer_type_t own_buft, const ggml_tensor * op) {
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

uint32_t float_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

float op_param_f32(const ggml_tensor * t, int idx) {
    float v = 0.0f;
    std::memcpy(&v, &t->op_params[idx], sizeof(v));
    return v;
}

//
// Kernel contract matching & shape-bucket / autotune candidate selection
//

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

bool matches_query(const iluvatar_bound_kernel & bk, const kernel_query & q) {
    const iluvatar_manifest_kernel &   s = bk.spec;
    const iluvatar_manifest_contract & c = s.contract;
    if (s.op != q.op || c.dtype_dst != q.dtype_dst) {
        return false;
    }
    if (c.dtype_src != q.dtype_src) {
        return false;
    }
    if (q.variant != nullptr && c.variant != q.variant) {
        return false;
    }
    if (q.glu_op >= 0 && c.glu_op != q.glu_op) {
        return false;
    }
    if (q.unary_op >= 0 && c.unary_op != q.unary_op) {
        return false;
    }
    if (q.head_dim > 0 && c.head_dim != q.head_dim) {
        return false;
    }
    if (q.group_head > 0 && c.group_head != q.group_head) {
        return false;
    }
    if (q.split_k > 0 && c.split_k != q.split_k) {
        return false;
    }
    if (q.n_heads > 0 && c.n_heads != q.n_heads) {
        return false;
    }
    if (q.rotary_interleaved >= 0 && c.rotary_interleaved != q.rotary_interleaved) {
        return false;
    }
    if (q.has_mask >= 0 && c.has_mask != q.has_mask) {
        return false;
    }
    if (q.even_k >= 0 && c.even_k != q.even_k) {
        return false;
    }
    if (q.top_k > 0 && c.top_k != q.top_k) {
        return false;
    }
    if (q.quant_bits > 0 && c.quant_bits != q.quant_bits) {
        return false;
    }
    if (q.group_size > 0 && c.group_size != q.group_size) {
        return false;
    }
    if (q.descending >= 0 && c.descending != q.descending) {
        return false;
    }
    if (q.conv_width > 0 && c.conv_width != q.conv_width) {
        return false;
    }
    if (q.mrope_interleaved >= 0 && c.mrope_interleaved != q.mrope_interleaved) {
        return false;
    }
    if (c.require_zero_bias && !q.require_zero_bias_ok) {
        return false;
    }
    if (q.ne > c.max_ne) {
        return false;
    }
    if (!c.shape_bucket.matches(q.m, q.n, q.k, q.ne)) {
        return false;
    }
    return true;
}

std::string make_shape_key(int64_t m, int64_t n, int64_t k, int64_t ne) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "m%lld_n%lld_k%lld_ne%lld",
                  static_cast<long long>(m), static_cast<long long>(n),
                  static_cast<long long>(k), static_cast<long long>(ne));
    return std::string(buf);
}

struct kernel_selection {
    const iluvatar_bound_kernel *              chosen = nullptr;
    std::vector<const iluvatar_bound_kernel *> siblings;
    std::string                                cache_key;
    bool                                       from_cache = false;
};

bool kernel_rank_less(const iluvatar_bound_kernel * a, const iluvatar_bound_kernel * b) {
    if (a->spec.tune.is_default != b->spec.tune.is_default) {
        return a->spec.tune.is_default && !b->spec.tune.is_default;
    }
    const int64_t an = a->spec.tune.bench_ns >= 0 ? a->spec.tune.bench_ns : INT64_MAX;
    const int64_t bn = b->spec.tune.bench_ns >= 0 ? b->spec.tune.bench_ns : INT64_MAX;
    if (an != bn) {
        return an < bn;
    }
    return a->id_num < b->id_num;
}

const std::vector<const iluvatar_bound_kernel *> * get_indexed_bucket(const iluvatar_runtime_resources * res,
                                                                      enum ggml_op op, const char * variant) {
    if (res == nullptr || !res->kernel_index_ready) {
        return nullptr;
    }
    if (op == GGML_OP_FLASH_ATTN_EXT && variant != nullptr && variant[0] != '\0') {
        auto it = res->attn_variant_kernels.find(variant);
        if (it != res->attn_variant_kernels.end()) {
            return &it->second;
        }
        static const std::vector<const iluvatar_bound_kernel *> k_empty;
        return &k_empty;
    }
    const int op_idx = static_cast<int>(op);
    if (op_idx >= 0 && op_idx < static_cast<int>(GGML_OP_COUNT)) {
        return &res->op_kernels[static_cast<size_t>(op_idx)];
    }
    return nullptr;
}

kernel_selection select_kernels(const std::vector<iluvatar_bound_kernel> & kernels,
                                const iluvatar_runtime_resources * res, const kernel_query & q,
                                bool use_autotune_cache = true) {
    kernel_selection                           sel;
    std::vector<const iluvatar_bound_kernel *> matched;
    const auto *                               bucket = get_indexed_bucket(res, q.op, q.variant);
    if (bucket != nullptr) {
        for (const iluvatar_bound_kernel * bk : *bucket) {
            if (matches_query(*bk, q)) {
                matched.push_back(bk);
            }
        }
    } else {
        for (const iluvatar_bound_kernel & bk : kernels) {
            if (matches_query(bk, q)) {
                matched.push_back(&bk);
            }
        }
    }
    if (matched.empty()) {
        return sel;
    }

    if (bucket == nullptr && matched.size() > 1) {
        std::sort(matched.begin(), matched.end(), kernel_rank_less);
    }

    sel.chosen = matched[0];
    const std::string & group = sel.chosen->spec.tune.group;
    if (!group.empty()) {
        for (const iluvatar_bound_kernel * bk : matched) {
            if (bk->spec.tune.group == group) {
                sel.siblings.push_back(bk);
            }
        }
        if (sel.siblings.size() > 1) {
            sel.cache_key = group + "|" + make_shape_key(q.m, q.n, q.k, q.ne);
            if (use_autotune_cache && res != nullptr) {
                std::lock_guard<std::mutex> lock(res->mu);
                auto                        it = res->autotune_cache.find(sel.cache_key);
                if (it != res->autotune_cache.end()) {
                    for (const iluvatar_bound_kernel * bk : sel.siblings) {
                        if (bk->spec.id == it->second) {
                            sel.chosen     = bk;
                            sel.from_cache = true;
                            break;
                        }
                    }
                }
            }
        }
    }
    if (sel.siblings.empty()) {
        sel.siblings.push_back(sel.chosen);
    }
    return sel;
}

const iluvatar_bound_kernel * find_any_kernel(const std::vector<iluvatar_bound_kernel> & kernels,
                                              const iluvatar_runtime_resources * res, const kernel_query & q) {
    const auto * bucket = get_indexed_bucket(res, q.op, q.variant);
    if (bucket != nullptr) {
        for (const iluvatar_bound_kernel * bk : *bucket) {
            if (matches_query(*bk, q)) {
                return bk;
            }
        }
        return nullptr;
    }
    const iluvatar_bound_kernel * best = nullptr;
    for (const iluvatar_bound_kernel & bk : kernels) {
        if (matches_query(bk, q) && (best == nullptr || kernel_rank_less(&bk, best))) {
            best = &bk;
        }
    }
    return best;
}

//
// Unified Manifest-Driven Argument & Grid Builder
//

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

bool compute_launch_grid(const iluvatar_manifest_kernel & spec, const iluvatar_step_ctx & ctx,
                         uint32_t * gx, uint32_t * gy, uint32_t * gz, int64_t * out_tiles_per_cta) {
    const iluvatar_manifest_launch & l = spec.launch;
    *gx                                = 1;
    *gy                                = 1;
    *gz                                = 1;
    *out_tiles_per_cta                 = 1;

    switch (l.grid_mode) {
        case iluvatar_grid_mode::flat_1d:
            *gx = cdiv_u32(ctx.nelements, l.block_elems);
            break;
        case iluvatar_grid_mode::tiles_1d: {
            const int64_t num_tiles = (ctx.nelements + static_cast<int64_t>(l.block_elems) - 1) /
                                      static_cast<int64_t>(l.block_elems);
            const int64_t max_grid  = 65536;
            const int64_t g         = num_tiles < max_grid ? num_tiles : max_grid;
            *gx                     = static_cast<uint32_t>(g);
            *out_tiles_per_cta      = g > 0 ? (num_tiles + g - 1) / g : 0;
            break;
        }
        case iluvatar_grid_mode::rows_1d:
            *gx = ctx.nrows > 0 ? static_cast<uint32_t>(ctx.nrows) : 0;
            break;
        case iluvatar_grid_mode::swiglu_2d:
            *gx = cdiv_u32(ctx.nrows, l.tile_m);
            *gy = cdiv_u32(ctx.ne[0], l.tile_n);
            break;
        case iluvatar_grid_mode::linear_2d: {
            const uint32_t gm = cdiv_u32(ctx.mm_m, l.tile_m);
            const uint32_t gn = cdiv_u32(ctx.mm_n, l.tile_n);
            *gx               = gm * gn;
            break;
        }
        case iluvatar_grid_mode::mv_1d:
            *gx = cdiv_u32(ctx.mm_n, l.tile_n);
            break;
        case iluvatar_grid_mode::bmm_3d:
            *gx = cdiv_u32(ctx.mm_m, l.tile_m);
            *gy = cdiv_u32(ctx.mm_n, l.tile_n);
            *gz = ctx.mm_batch > 0 ? static_cast<uint32_t>(ctx.mm_batch) : 0;
            break;
        case iluvatar_grid_mode::attn_prefill_2d:
            *gx = static_cast<uint32_t>(ctx.attn_z * ctx.attn_q_heads);
            *gy = cdiv_u32(ctx.attn_q_ctx, l.tile_m);
            break;
        case iluvatar_grid_mode::attn_fwd_2d:
            *gx = cdiv_u32(ctx.attn_q_ctx, l.tile_m);
            *gy = static_cast<uint32_t>(ctx.attn_z * ctx.attn_q_heads);
            break;
        case iluvatar_grid_mode::attn_decode_2d:
            *gx = spec.contract.split_k > 0 ? static_cast<uint32_t>(spec.contract.split_k) : 1;
            *gy = static_cast<uint32_t>(ctx.attn_z * ctx.attn_q_heads);
            break;
        case iluvatar_grid_mode::attn_reduce_1d:
            *gx = static_cast<uint32_t>(ctx.attn_z * ctx.attn_q_heads);
            break;
        case iluvatar_grid_mode::attn_masked_decode_2d: {
            const int64_t total_rows = ctx.attn_q_ctx * ctx.attn_z * ctx.attn_q_heads;
            *gx = spec.contract.split_k > 0 ? static_cast<uint32_t>(spec.contract.split_k) : 1;
            *gy = total_rows > 0 ? static_cast<uint32_t>(total_rows) : 0;
            *gz = 1;
            break;
        }
        case iluvatar_grid_mode::attn_masked_decode_gqa_2d: {
            const int64_t total_kv_rows = ctx.attn_q_ctx * ctx.attn_z * ctx.attn_kv_heads;
            *gx = spec.contract.split_k > 0 ? static_cast<uint32_t>(spec.contract.split_k) : 1;
            *gy = total_kv_rows > 0 ? static_cast<uint32_t>(total_kv_rows) : 0;
            *gz = 1;
            break;
        }
        case iluvatar_grid_mode::attn_masked_reduce_1d: {
            const int64_t total_rows = ctx.attn_q_ctx * ctx.attn_z * ctx.attn_q_heads;
            *gx = total_rows > 0 ? static_cast<uint32_t>(total_rows) : 0;
            *gy = 1;
            *gz = 1;
            break;
        }
        case iluvatar_grid_mode::attn_mask_classify_2d:
            *gx = cdiv_u32(ctx.attn_q_ctx, l.tile_m);
            *gy = cdiv_u32(ctx.attn_kv_ctx, l.tile_n);
            *gz = 1;
            break;
        case iluvatar_grid_mode::attn_mask_schedule_1d:
            *gx = cdiv_u32(ctx.attn_q_ctx, l.tile_m);
            *gy = 1;
            *gz = 1;
            break;
        case iluvatar_grid_mode::index_2d:
            *gx = cdiv_u32(ctx.idx_len, l.tile_m);
            *gy = cdiv_u32(ctx.idx_inner, l.tile_n);
            break;
        case iluvatar_grid_mode::index_copy_3d:
            *gx = cdiv_u32(ctx.idx_inner, l.tile_n);
            *gy = cdiv_u32(ctx.idx_len, l.tile_m);
            *gz = ctx.idx_outer > 0 ? static_cast<uint32_t>(ctx.idx_outer) : 0;
            break;
        case iluvatar_grid_mode::cat_copy_1d:
            *gx = static_cast<uint32_t>(ctx.cat_outer) * cdiv_u32(ctx.cat_L, l.block_elems);
            break;
        case iluvatar_grid_mode::cat_general_1d:
            *gx = cdiv_u32(ctx.cat_outer, l.tile_m) * cdiv_u32(ctx.cat_L, l.tile_n);
            break;
        case iluvatar_grid_mode::rope_1d:
            *gx = ctx.rope_seq_len > 0 ? static_cast<uint32_t>(ctx.rope_seq_len) : 0;
            break;
        case iluvatar_grid_mode::moe_gemm_1d: {
            const uint32_t gm = cdiv_u32(ctx.moe_em, l.tile_m);
            const uint32_t gn = cdiv_u32(ctx.mm_n, l.tile_n);
            *gx               = gm * gn;
            break;
        }
        case iluvatar_grid_mode::moe_words_2d:
            *gx = cdiv_u32(ctx.mm_n, l.tile_n);
            *gy = ctx.moe_num_valid_tokens > 0 ? static_cast<uint32_t>(ctx.moe_num_valid_tokens) : 0;
            *gz = 1;
            break;
        case iluvatar_grid_mode::dequant_q4_2d:
            *gx = cdiv_u32(ctx.mm_n, l.tile_n);
            *gy = cdiv_u32(ctx.mm_k, l.tile_k);
            *gz = 1;
            break;
        case iluvatar_grid_mode::moe_align_experts_1d:
            *gx = ctx.moe_num_experts > 0 ? static_cast<uint32_t>(ctx.moe_num_experts) : 0;
            break;
        case iluvatar_grid_mode::moe_align_routes_1d:
            *gx = ctx.moe_num_valid_tokens > 0 ? static_cast<uint32_t>(ctx.moe_num_valid_tokens) : 0;
            break;
        case iluvatar_grid_mode::single_cta_1d:
            *gx = 1;
            break;
        case iluvatar_grid_mode::gdn_recurrent_1d: {
            const uint32_t nv = cdiv_u32(ctx.gdn_v, l.tile_n);
            *gx               = static_cast<uint32_t>(ctx.gdn_pool * ctx.gdn_hv) * nv;
            break;
        }
        case iluvatar_grid_mode::ssm_conv_2d:
            *gx = cdiv_u32(ctx.conv_n * ctx.conv_out_w, l.tile_m);
            *gy = cdiv_u32(ctx.conv_c, l.tile_n);
            break;
        case iluvatar_grid_mode::mrope_2d:
            *gx = ctx.rope_seq_len > 0 ? static_cast<uint32_t>(ctx.rope_seq_len) : 0;
            *gy = ctx.mrope_n_heads > 0 ? static_cast<uint32_t>(ctx.mrope_n_heads) : 0;
            break;
        case iluvatar_grid_mode::l2_norm_1d:
            *gx = cdiv_u32(ctx.nrows, l.tile_m);
            break;
    }
    return *gx > 0 && *gy > 0 && *gz > 0;
}

bool set_scalar_arg(iluvatar_launch_arg * dst, enum iluvatar_arg_kind kind, int64_t ival, float fval) {
    dst->kind = kind;
    switch (kind) {
        case ILUVATAR_ARG_I32: dst->v.i32 = static_cast<int32_t>(ival); return true;
        case ILUVATAR_ARG_I64: dst->v.i64 = ival; return true;
        case ILUVATAR_ARG_I16: dst->v.i16 = static_cast<int16_t>(ival); return true;
        case ILUVATAR_ARG_I8:  dst->v.i8  = static_cast<int8_t>(ival); return true;
        case ILUVATAR_ARG_F32: dst->v.f32 = fval; return true;
        case ILUVATAR_ARG_F64: dst->v.f64 = static_cast<double>(fval); return true;
        default:               return false;
    }
}

bool build_candidate_plan(const iluvatar_bound_kernel * bk, const iluvatar_step_ctx & ctx,
                          size_t base_ws_off, size_t buffer_alignment,
                          iluvatar_tune_candidate_plan * out, size_t * out_end_ws) {
    uint32_t gx = 0, gy = 0, gz = 0;
    int64_t  tiles_per_cta = 1;
    if (!compute_launch_grid(bk->spec, ctx, &gx, &gy, &gz, &tiles_per_cta)) {
        return false;
    }

    size_t ws = base_ws_off;
    out->bound               = bk;
    out->n_ws_patches        = 0;
    out->global_scratch_idx  = -1;
    out->profile_scratch_idx = -1;
    out->global_scratch_off  = 0;
    out->profile_scratch_off = 0;
    out->args.clear();
    out->args.reserve(bk->spec.args.size());

    auto add_ws_patch = [&](int32_t idx, size_t off) -> bool {
        if (out->n_ws_patches >= ILUVATAR_MAX_WS_PATCHES) {
            return false;
        }
        out->ws_patches[out->n_ws_patches++] = { idx, off };
        return true;
    };

    auto bind_ptr = [&](int32_t idx, uint64_t val, bool is_ws, iluvatar_launch_arg * arg) -> bool {
        arg->kind = ILUVATAR_ARG_PTR_DEVICE;
        if (is_ws) {
            arg->v.ptr_addr = 0;
            return add_ws_patch(idx, static_cast<size_t>(val));
        }
        arg->v.ptr_addr = val;
        return true;
    };

    for (size_t i = 0; i < bk->spec.args.size(); ++i) {
        const iluvatar_manifest_arg & ma  = bk->spec.args[i];
        iluvatar_launch_arg           arg = {};
        const int32_t                 idx = static_cast<int32_t>(i);
        bool                          ok  = false;

        switch (ma.role) {
            case iluvatar_arg_role::src0:                 ok = bind_ptr(idx, ctx.src0, ctx.src0_is_ws, &arg); break;
            case iluvatar_arg_role::src1:                 ok = bind_ptr(idx, ctx.src1, ctx.src1_is_ws, &arg); break;
            case iluvatar_arg_role::src2:                 ok = bind_ptr(idx, ctx.src2, ctx.src2_is_ws, &arg); break;
            case iluvatar_arg_role::src3:                 ok = bind_ptr(idx, ctx.src3, ctx.src3_is_ws, &arg); break;
            case iluvatar_arg_role::dst:                  ok = bind_ptr(idx, ctx.dst, ctx.dst_is_ws, &arg); break;
            case iluvatar_arg_role::ws_ptr:               ok = bind_ptr(idx, ctx.ws_ptr, ctx.ws_ptr_is_ws, &arg); break;
            case iluvatar_arg_role::zero_ptr:             ok = bind_ptr(idx, ctx.zero_ptr, false, &arg); break;
            case iluvatar_arg_role::inv_rms_ptr:          ok = bind_ptr(idx, ctx.inv_rms_ptr, ctx.inv_rms_is_ws, &arg); break;
            case iluvatar_arg_role::ln_mean_ptr:          ok = bind_ptr(idx, ctx.ln_mean_ptr, ctx.ln_mean_is_ws, &arg); break;
            case iluvatar_arg_role::ln_rstd_ptr:          ok = bind_ptr(idx, ctx.ln_rstd_ptr, ctx.ln_rstd_is_ws, &arg); break;
            case iluvatar_arg_role::rope_cos_ptr:         ok = bind_ptr(idx, ctx.rope_cos_ptr, false, &arg); break;
            case iluvatar_arg_role::rope_sin_ptr:         ok = bind_ptr(idx, ctx.rope_sin_ptr, false, &arg); break;
            case iluvatar_arg_role::attn_m_ptr:           ok = bind_ptr(idx, ctx.attn_m_ptr, ctx.attn_m_is_ws, &arg); break;
            case iluvatar_arg_role::attn_partial_out_ptr: ok = bind_ptr(idx, ctx.attn_pout_ptr, ctx.attn_pout_is_ws, &arg); break;
            case iluvatar_arg_role::attn_partial_l_ptr:   ok = bind_ptr(idx, ctx.attn_pl_ptr, ctx.attn_pl_is_ws, &arg); break;
            case iluvatar_arg_role::attn_partial_m_ptr:   ok = bind_ptr(idx, ctx.attn_pm_ptr, ctx.attn_pm_is_ws, &arg); break;
            case iluvatar_arg_role::attn_tile_type:       ok = bind_ptr(idx, ctx.attn_tile_type, ctx.attn_sched_in_ws, &arg); break;
            case iluvatar_arg_role::attn_zero_range:      ok = bind_ptr(idx, ctx.attn_zero_range, ctx.attn_sched_in_ws, &arg); break;
            case iluvatar_arg_role::attn_partial_idx:     ok = bind_ptr(idx, ctx.attn_partial_idx, ctx.attn_sched_in_ws, &arg); break;
            case iluvatar_arg_role::global_scratch:
                arg.kind       = ILUVATAR_ARG_PTR_DEVICE;
                arg.v.ptr_addr = 0;
                out->global_scratch_idx = idx;
                if (bk->spec.launch.global_scratch_bytes > 0) {
                    const size_t al        = std::max(buffer_alignment, bk->spec.launch.global_scratch_align);
                    out->global_scratch_off = align_up(ws, al);
                    ws                     = align_up(out->global_scratch_off + bk->spec.launch.global_scratch_bytes,
                                                      buffer_alignment);
                }
                ok = true;
                break;
            case iluvatar_arg_role::profile_scratch:
                arg.kind       = ILUVATAR_ARG_PTR_DEVICE;
                arg.v.ptr_addr = 0;
                out->profile_scratch_idx = idx;
                if (bk->spec.launch.profile_scratch_bytes > 0) {
                    const size_t al         = std::max(buffer_alignment, bk->spec.launch.profile_scratch_align);
                    out->profile_scratch_off = align_up(ws, al);
                    ws                      = align_up(out->profile_scratch_off + bk->spec.launch.profile_scratch_bytes,
                                                       buffer_alignment);
                }
                ok = true;
                break;

            case iluvatar_arg_role::nelements:          ok = set_scalar_arg(&arg, ma.kind, ctx.nelements, 0.0f); break;
            case iluvatar_arg_role::nrows:              ok = set_scalar_arg(&arg, ma.kind, ctx.nrows, 0.0f); break;
            case iluvatar_arg_role::tiles_per_cta:      ok = set_scalar_arg(&arg, ma.kind, tiles_per_cta, 0.0f); break;
            case iluvatar_arg_role::ne0:                ok = set_scalar_arg(&arg, ma.kind, ctx.ne[0], 0.0f); break;
            case iluvatar_arg_role::ne1:                ok = set_scalar_arg(&arg, ma.kind, ctx.ne[1], 0.0f); break;
            case iluvatar_arg_role::ne2:                ok = set_scalar_arg(&arg, ma.kind, ctx.ne[2], 0.0f); break;
            case iluvatar_arg_role::ne3:                ok = set_scalar_arg(&arg, ma.kind, ctx.ne[3], 0.0f); break;
            case iluvatar_arg_role::src0_ne0:           ok = set_scalar_arg(&arg, ma.kind, ctx.src0_ne[0], 0.0f); break;
            case iluvatar_arg_role::src0_ne1:           ok = set_scalar_arg(&arg, ma.kind, ctx.src0_ne[1], 0.0f); break;
            case iluvatar_arg_role::src0_ne2:           ok = set_scalar_arg(&arg, ma.kind, ctx.src0_ne[2], 0.0f); break;
            case iluvatar_arg_role::src0_ne3:           ok = set_scalar_arg(&arg, ma.kind, ctx.src0_ne[3], 0.0f); break;
            case iluvatar_arg_role::src1_ne0:           ok = set_scalar_arg(&arg, ma.kind, ctx.src1_ne[0], 0.0f); break;
            case iluvatar_arg_role::src1_ne1:           ok = set_scalar_arg(&arg, ma.kind, ctx.src1_ne[1], 0.0f); break;
            case iluvatar_arg_role::src1_ne2:           ok = set_scalar_arg(&arg, ma.kind, ctx.src1_ne[2], 0.0f); break;
            case iluvatar_arg_role::src1_ne3:           ok = set_scalar_arg(&arg, ma.kind, ctx.src1_ne[3], 0.0f); break;
            case iluvatar_arg_role::dst_s0:             ok = set_scalar_arg(&arg, ma.kind, ctx.dst_s[0], 0.0f); break;
            case iluvatar_arg_role::dst_s1:             ok = set_scalar_arg(&arg, ma.kind, ctx.dst_s[1], 0.0f); break;
            case iluvatar_arg_role::dst_s2:             ok = set_scalar_arg(&arg, ma.kind, ctx.dst_s[2], 0.0f); break;
            case iluvatar_arg_role::dst_s3:             ok = set_scalar_arg(&arg, ma.kind, ctx.dst_s[3], 0.0f); break;
            case iluvatar_arg_role::src0_s0:            ok = set_scalar_arg(&arg, ma.kind, ctx.src0_s[0], 0.0f); break;
            case iluvatar_arg_role::src0_s1:            ok = set_scalar_arg(&arg, ma.kind, ctx.src0_s[1], 0.0f); break;
            case iluvatar_arg_role::src0_s2:            ok = set_scalar_arg(&arg, ma.kind, ctx.src0_s[2], 0.0f); break;
            case iluvatar_arg_role::src0_s3:            ok = set_scalar_arg(&arg, ma.kind, ctx.src0_s[3], 0.0f); break;
            case iluvatar_arg_role::src1_s0:            ok = set_scalar_arg(&arg, ma.kind, ctx.src1_s[0], 0.0f); break;
            case iluvatar_arg_role::src1_s1:            ok = set_scalar_arg(&arg, ma.kind, ctx.src1_s[1], 0.0f); break;
            case iluvatar_arg_role::src1_s2:            ok = set_scalar_arg(&arg, ma.kind, ctx.src1_s[2], 0.0f); break;
            case iluvatar_arg_role::src1_s3:            ok = set_scalar_arg(&arg, ma.kind, ctx.src1_s[3], 0.0f); break;
            case iluvatar_arg_role::src2_s0:            ok = set_scalar_arg(&arg, ma.kind, ctx.src2_s[0], 0.0f); break;
            case iluvatar_arg_role::src2_s1:            ok = set_scalar_arg(&arg, ma.kind, ctx.src2_s[1], 0.0f); break;
            case iluvatar_arg_role::src2_s2:            ok = set_scalar_arg(&arg, ma.kind, ctx.src2_s[2], 0.0f); break;
            case iluvatar_arg_role::src2_s3:            ok = set_scalar_arg(&arg, ma.kind, ctx.src2_s[3], 0.0f); break;
            case iluvatar_arg_role::src3_s0:            ok = set_scalar_arg(&arg, ma.kind, ctx.src3_s[0], 0.0f); break;
            case iluvatar_arg_role::src3_s1:            ok = set_scalar_arg(&arg, ma.kind, ctx.src3_s[1], 0.0f); break;
            case iluvatar_arg_role::src3_s2:            ok = set_scalar_arg(&arg, ma.kind, ctx.src3_s[2], 0.0f); break;
            case iluvatar_arg_role::src3_s3:            ok = set_scalar_arg(&arg, ma.kind, ctx.src3_s[3], 0.0f); break;

            case iluvatar_arg_role::const_i32_0:        ok = set_scalar_arg(&arg, ma.kind, 0, 0.0f); break;
            case iluvatar_arg_role::const_i32_1:        ok = set_scalar_arg(&arg, ma.kind, 1, 1.0f); break;
            case iluvatar_arg_role::const_i64_0:        ok = set_scalar_arg(&arg, ma.kind, 0, 0.0f); break;
            case iluvatar_arg_role::const_i64_1:        ok = set_scalar_arg(&arg, ma.kind, 1, 1.0f); break;
            case iluvatar_arg_role::const_f32_0:        ok = set_scalar_arg(&arg, ma.kind, 0, 0.0f); break;
            case iluvatar_arg_role::const_f32_1:        ok = set_scalar_arg(&arg, ma.kind, 1, 1.0f); break;
            case iluvatar_arg_role::const_f32_20:       ok = set_scalar_arg(&arg, ma.kind, 20, 20.0f); break;
            case iluvatar_arg_role::op_param_f32_0:     ok = set_scalar_arg(&arg, ma.kind, 0, ctx.op_f32_0); break;
            case iluvatar_arg_role::op_param_f32_1:     ok = set_scalar_arg(&arg, ma.kind, 0, ctx.op_f32_1); break;
            case iluvatar_arg_role::op_param_i32_0:     ok = set_scalar_arg(&arg, ma.kind, ctx.op_i32_0, 0.0f); break;
            case iluvatar_arg_role::op_param_i32_1:     ok = set_scalar_arg(&arg, ma.kind, ctx.op_i32_1, 0.0f); break;

            case iluvatar_arg_role::mm_m:               ok = set_scalar_arg(&arg, ma.kind, ctx.mm_m, 0.0f); break;
            case iluvatar_arg_role::mm_n:               ok = set_scalar_arg(&arg, ma.kind, ctx.mm_n, 0.0f); break;
            case iluvatar_arg_role::mm_k:               ok = set_scalar_arg(&arg, ma.kind, ctx.mm_k, 0.0f); break;

            case iluvatar_arg_role::attn_z:             ok = set_scalar_arg(&arg, ma.kind, ctx.attn_z, 0.0f); break;
            case iluvatar_arg_role::attn_q_heads:       ok = set_scalar_arg(&arg, ma.kind, ctx.attn_q_heads, 0.0f); break;
            case iluvatar_arg_role::attn_kv_heads:      ok = set_scalar_arg(&arg, ma.kind, ctx.attn_kv_heads, 0.0f); break;
            case iluvatar_arg_role::attn_q_ctx:         ok = set_scalar_arg(&arg, ma.kind, ctx.attn_q_ctx, 0.0f); break;
            case iluvatar_arg_role::attn_kv_ctx:        ok = set_scalar_arg(&arg, ma.kind, ctx.attn_kv_ctx, 0.0f); break;
            case iluvatar_arg_role::attn_sm_scale:      ok = set_scalar_arg(&arg, ma.kind, 0, ctx.attn_sm_scale); break;
            case iluvatar_arg_role::attn_op_sb:         ok = set_scalar_arg(&arg, ma.kind, ctx.attn_op_sb, 0.0f); break;
            case iluvatar_arg_role::attn_op_sh:         ok = set_scalar_arg(&arg, ma.kind, ctx.attn_op_sh, 0.0f); break;
            case iluvatar_arg_role::attn_op_ss:         ok = set_scalar_arg(&arg, ma.kind, ctx.attn_op_ss, 0.0f); break;
            case iluvatar_arg_role::attn_op_sd:         ok = set_scalar_arg(&arg, ma.kind, ctx.attn_op_sd, 0.0f); break;
            case iluvatar_arg_role::attn_n_kv_blocks:   ok = set_scalar_arg(&arg, ma.kind, ctx.attn_n_kv_blocks, 0.0f); break;

            case iluvatar_arg_role::rope_seq_len:       ok = set_scalar_arg(&arg, ma.kind, ctx.rope_seq_len, 0.0f); break;
            case iluvatar_arg_role::rope_cos_stride_s:  ok = set_scalar_arg(&arg, ma.kind, ctx.rope_cos_s, 0.0f); break;
            case iluvatar_arg_role::rope_sin_stride_s:  ok = set_scalar_arg(&arg, ma.kind, ctx.rope_sin_s, 0.0f); break;
            case iluvatar_arg_role::rope_pos_stride_s:  ok = set_scalar_arg(&arg, ma.kind, ctx.rope_pos_s, 0.0f); break;

            case iluvatar_arg_role::idx_dim_size:       ok = set_scalar_arg(&arg, ma.kind, ctx.idx_dim_size, 0.0f); break;
            case iluvatar_arg_role::idx_len:            ok = set_scalar_arg(&arg, ma.kind, ctx.idx_len, 0.0f); break;
            case iluvatar_arg_role::idx_inner:          ok = set_scalar_arg(&arg, ma.kind, ctx.idx_inner, 0.0f); break;
            case iluvatar_arg_role::idx_outer:          ok = set_scalar_arg(&arg, ma.kind, ctx.idx_outer, 0.0f); break;

            case iluvatar_arg_role::cat_L:              ok = set_scalar_arg(&arg, ma.kind, ctx.cat_L, 0.0f); break;
            case iluvatar_arg_role::cat_out_base:       ok = set_scalar_arg(&arg, ma.kind, ctx.cat_out_base, 0.0f); break;
            case iluvatar_arg_role::cat_out_row_stride: ok = set_scalar_arg(&arg, ma.kind, ctx.cat_out_row_stride, 0.0f); break;
            case iluvatar_arg_role::cat_outer:          ok = set_scalar_arg(&arg, ma.kind, ctx.cat_outer, 0.0f); break;
            case iluvatar_arg_role::cat_s0:             ok = set_scalar_arg(&arg, ma.kind, ctx.cat_s[0], 0.0f); break;
            case iluvatar_arg_role::cat_s1:             ok = set_scalar_arg(&arg, ma.kind, ctx.cat_s[1], 0.0f); break;
            case iluvatar_arg_role::cat_s2:             ok = set_scalar_arg(&arg, ma.kind, ctx.cat_s[2], 0.0f); break;
            case iluvatar_arg_role::cat_s3:             ok = set_scalar_arg(&arg, ma.kind, ctx.cat_s[3], 0.0f); break;
            case iluvatar_arg_role::cat_s4:             ok = set_scalar_arg(&arg, ma.kind, ctx.cat_s[4], 0.0f); break;
            case iluvatar_arg_role::cat_s5:             ok = set_scalar_arg(&arg, ma.kind, ctx.cat_s[5], 0.0f); break;
            case iluvatar_arg_role::cat_s6:             ok = set_scalar_arg(&arg, ma.kind, ctx.cat_s[6], 0.0f); break;
            case iluvatar_arg_role::cat_s7:             ok = set_scalar_arg(&arg, ma.kind, ctx.cat_s[7], 0.0f); break;
            case iluvatar_arg_role::cat_k0:             ok = set_scalar_arg(&arg, ma.kind, ctx.cat_k[0], 0.0f); break;
            case iluvatar_arg_role::cat_k1:             ok = set_scalar_arg(&arg, ma.kind, ctx.cat_k[1], 0.0f); break;
            case iluvatar_arg_role::cat_k2:             ok = set_scalar_arg(&arg, ma.kind, ctx.cat_k[2], 0.0f); break;
            case iluvatar_arg_role::cat_k3:             ok = set_scalar_arg(&arg, ma.kind, ctx.cat_k[3], 0.0f); break;
            case iluvatar_arg_role::cat_k4:             ok = set_scalar_arg(&arg, ma.kind, ctx.cat_k[4], 0.0f); break;
            case iluvatar_arg_role::cat_k5:             ok = set_scalar_arg(&arg, ma.kind, ctx.cat_k[5], 0.0f); break;
            case iluvatar_arg_role::cat_k6:             ok = set_scalar_arg(&arg, ma.kind, ctx.cat_k[6], 0.0f); break;
            case iluvatar_arg_role::cat_k7:             ok = set_scalar_arg(&arg, ma.kind, ctx.cat_k[7], 0.0f); break;

            // Phase 1: MoE & W4A16/W8A16
            case iluvatar_arg_role::moe_b_scale_ptr:      ok = bind_ptr(idx, ctx.moe_b_scale_ptr, ctx.moe_b_scale_is_ws, &arg); break;
            case iluvatar_arg_role::moe_sorted_ids_ptr:   ok = bind_ptr(idx, ctx.moe_sorted_ids_ptr, ctx.moe_sorted_ids_is_ws, &arg); break;
            case iluvatar_arg_role::moe_expert_ids_ptr:   ok = bind_ptr(idx, ctx.moe_expert_ids_ptr, ctx.moe_expert_ids_is_ws, &arg); break;
            case iluvatar_arg_role::moe_num_padded_ptr:   ok = bind_ptr(idx, ctx.moe_num_padded_ptr, ctx.moe_num_padded_is_ws, &arg); break;
            case iluvatar_arg_role::moe_tokens_cnts_ptr:  ok = bind_ptr(idx, ctx.moe_tokens_cnts_ptr, ctx.moe_tokens_cnts_is_ws, &arg); break;
            case iluvatar_arg_role::moe_cumsum_ptr:       ok = bind_ptr(idx, ctx.moe_cumsum_ptr, ctx.moe_cumsum_is_ws, &arg); break;
            case iluvatar_arg_role::moe_em:               ok = set_scalar_arg(&arg, ma.kind, ctx.moe_em, 0.0f); break;
            case iluvatar_arg_role::moe_num_valid_tokens: ok = set_scalar_arg(&arg, ma.kind, ctx.moe_num_valid_tokens, 0.0f); break;
            case iluvatar_arg_role::moe_num_experts:      ok = set_scalar_arg(&arg, ma.kind, ctx.moe_num_experts, 0.0f); break;
            case iluvatar_arg_role::moe_numel_sorted:     ok = set_scalar_arg(&arg, ma.kind, ctx.moe_numel_sorted, 0.0f); break;
            case iluvatar_arg_role::moe_numel_experts:    ok = set_scalar_arg(&arg, ma.kind, ctx.moe_numel_experts, 0.0f); break;
            case iluvatar_arg_role::moe_b_scale_se:       ok = set_scalar_arg(&arg, ma.kind, ctx.moe_b_scale_se, 0.0f); break;
            case iluvatar_arg_role::moe_b_scale_sk:       ok = set_scalar_arg(&arg, ma.kind, ctx.moe_b_scale_sk, 0.0f); break;
            case iluvatar_arg_role::moe_b_scale_sn:       ok = set_scalar_arg(&arg, ma.kind, ctx.moe_b_scale_sn, 0.0f); break;

            // Phase 2: Gated Delta Net
            case iluvatar_arg_role::gdn_beta_ptr:         ok = bind_ptr(idx, ctx.gdn_beta_ptr, ctx.gdn_beta_is_ws, &arg); break;
            case iluvatar_arg_role::gdn_state_ptr:        ok = bind_ptr(idx, ctx.gdn_state_ptr, ctx.gdn_state_is_ws, &arg); break;
            case iluvatar_arg_role::gdn_final_state_ptr:  ok = bind_ptr(idx, ctx.gdn_final_state_ptr, ctx.gdn_final_state_is_ws, &arg); break;
            case iluvatar_arg_role::gdn_scale:            ok = set_scalar_arg(&arg, ma.kind, 0, ctx.gdn_scale); break;
            case iluvatar_arg_role::gdn_t:                ok = set_scalar_arg(&arg, ma.kind, ctx.gdn_t, 0.0f); break;
            case iluvatar_arg_role::gdn_h:                ok = set_scalar_arg(&arg, ma.kind, ctx.gdn_h, 0.0f); break;
            case iluvatar_arg_role::gdn_hv:               ok = set_scalar_arg(&arg, ma.kind, ctx.gdn_hv, 0.0f); break;
            case iluvatar_arg_role::gdn_k:                ok = set_scalar_arg(&arg, ma.kind, ctx.gdn_k, 0.0f); break;
            case iluvatar_arg_role::gdn_v:                ok = set_scalar_arg(&arg, ma.kind, ctx.gdn_v, 0.0f); break;
            case iluvatar_arg_role::gdn_pool:             ok = set_scalar_arg(&arg, ma.kind, ctx.gdn_pool, 0.0f); break;
            case iluvatar_arg_role::gdn_bs0:              ok = set_scalar_arg(&arg, ma.kind, ctx.gdn_bs[0], 0.0f); break;
            case iluvatar_arg_role::gdn_bs1:              ok = set_scalar_arg(&arg, ma.kind, ctx.gdn_bs[1], 0.0f); break;
            case iluvatar_arg_role::gdn_bs2:              ok = set_scalar_arg(&arg, ma.kind, ctx.gdn_bs[2], 0.0f); break;
            case iluvatar_arg_role::gdn_bs3:              ok = set_scalar_arg(&arg, ma.kind, ctx.gdn_bs[3], 0.0f); break;
            case iluvatar_arg_role::gdn_ss0:              ok = set_scalar_arg(&arg, ma.kind, ctx.gdn_ss[0], 0.0f); break;
            case iluvatar_arg_role::gdn_ss1:              ok = set_scalar_arg(&arg, ma.kind, ctx.gdn_ss[1], 0.0f); break;
            case iluvatar_arg_role::gdn_ss2:              ok = set_scalar_arg(&arg, ma.kind, ctx.gdn_ss[2], 0.0f); break;
            case iluvatar_arg_role::gdn_ss3:              ok = set_scalar_arg(&arg, ma.kind, ctx.gdn_ss[3], 0.0f); break;

            // Phase 2: SSM_CONV
            case iluvatar_arg_role::conv_n:               ok = set_scalar_arg(&arg, ma.kind, ctx.conv_n, 0.0f); break;
            case iluvatar_arg_role::conv_in_w:            ok = set_scalar_arg(&arg, ma.kind, ctx.conv_in_w, 0.0f); break;
            case iluvatar_arg_role::conv_c:               ok = set_scalar_arg(&arg, ma.kind, ctx.conv_c, 0.0f); break;
            case iluvatar_arg_role::conv_out_w:           ok = set_scalar_arg(&arg, ma.kind, ctx.conv_out_w, 0.0f); break;

            // Phase 2: M-RoPE / IMRoPE
            case iluvatar_arg_role::mrope_n_heads:        ok = set_scalar_arg(&arg, ma.kind, ctx.mrope_n_heads, 0.0f); break;
            case iluvatar_arg_role::mrope_head_size:      ok = set_scalar_arg(&arg, ma.kind, ctx.mrope_head_size, 0.0f); break;
            case iluvatar_arg_role::mrope_st:             ok = set_scalar_arg(&arg, ma.kind, ctx.mrope_st, 0.0f); break;
            case iluvatar_arg_role::mrope_sh:             ok = set_scalar_arg(&arg, ma.kind, ctx.mrope_sh, 0.0f); break;
            case iluvatar_arg_role::mrope_sw:             ok = set_scalar_arg(&arg, ma.kind, ctx.mrope_sw, 0.0f); break;
        }
        if (!ok) {
            return false;
        }
        out->args.push_back(arg);
    }

    out->launch                  = {};
    out->launch.kernel           = bk->kernel;
    out->launch.grid_x           = gx;
    out->launch.grid_y           = gy;
    out->launch.grid_z           = gz;
    out->launch.block_x          = bk->spec.launch.block_x;
    out->launch.block_y          = bk->spec.launch.block_y;
    out->launch.block_z          = bk->spec.launch.block_z;
    out->launch.shared_mem_bytes = bk->spec.launch.shared_mem_bytes;
    out->launch.n_args           = static_cast<uint32_t>(out->args.size());
    *out_end_ws                  = ws;
    return true;
}

bool emit_step_from_selection(const kernel_selection & sel, const iluvatar_step_ctx & ctx, const ggml_tensor * node,
                              bool allow_runtime_tune, size_t * io_ws, size_t buffer_alignment,
                              std::vector<iluvatar_plan_step> & out_steps,
                              std::vector<iluvatar_launch_arg> & out_args,
                              std::vector<iluvatar_plan_step_meta> & out_meta,
                              std::vector<iluvatar_pending_tune> & out_pending_tunes) {
    if (sel.chosen == nullptr) {
        return false;
    }

    const size_t                 base_ws = *io_ws;
    iluvatar_tune_candidate_plan primary;
    size_t                       max_ws = base_ws;
    if (!build_candidate_plan(sel.chosen, ctx, base_ws, buffer_alignment, &primary, &max_ws)) {
        return false;
    }

    const size_t step_idx   = out_steps.size();
    const size_t arg_offset = out_args.size();
    out_args.insert(out_args.end(), primary.args.begin(), primary.args.end());

    iluvatar_plan_step step;
    step.launch      = primary.launch;
    step.launch.args = nullptr;  // Patched after plan vector finishes reallocating.
    out_steps.push_back(step);

    iluvatar_plan_step_meta meta;
    meta.node                = node;
    meta.bound               = sel.chosen;
    meta.label               = sel.chosen->spec.id.c_str();
    meta.id_num              = sel.chosen->id_num;
    meta.arg_offset          = arg_offset;
    meta.n_args              = static_cast<uint32_t>(primary.args.size());
    meta.n_ws_patches        = primary.n_ws_patches;
    for (uint32_t w = 0; w < primary.n_ws_patches; ++w) {
        meta.ws_patches[w] = primary.ws_patches[w];
    }
    meta.global_scratch_idx  = primary.global_scratch_idx;
    meta.profile_scratch_idx = primary.profile_scratch_idx;
    meta.global_scratch_off  = primary.global_scratch_off;
    meta.profile_scratch_off = primary.profile_scratch_off;
    out_meta.push_back(meta);

    // Register multi-config runtime cuEvent autotune candidates when enabled & idempotent.
    const iluvatar_autotune_mode at_mode = iluvatar_get_autotune_mode();
    if (allow_runtime_tune && !sel.from_cache && sel.siblings.size() > 1 &&
        at_mode != iluvatar_autotune_mode::off) {
        iluvatar_pending_tune pt;
        pt.step_idx  = step_idx;
        pt.cache_key = sel.cache_key;
        for (const iluvatar_bound_kernel * sib : sel.siblings) {
            iluvatar_tune_candidate_plan cp;
            size_t                       sib_ws = base_ws;
            if (build_candidate_plan(sib, ctx, base_ws, buffer_alignment, &cp, &sib_ws)) {
                if (sib_ws > max_ws) {
                    max_ws = sib_ws;
                }
                pt.candidates.push_back(std::move(cp));
            }
        }
        if (pt.candidates.size() > 1) {
            out_pending_tunes.push_back(std::move(pt));
        }
    }

    *io_ws = max_ws;
    return true;
}

bool get_contig_elemwise_enabled() {
    const char * v = std::getenv("FLAGOS_ILUVATAR_CONTIG_ELEMWISE");
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0);
}

bool get_plan_cache_reuse_enabled() {
    const char * v = std::getenv("FLAGOS_ILUVATAR_PLAN_CACHE_REUSE");
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0);
}

size_t tensor_span_bytes(const ggml_tensor * t) {
    if (t == nullptr || t->data == nullptr) {
        return 0;
    }
    if (ggml_is_contiguous(t) || ggml_blck_size(t->type) != 1) {
        return ggml_nbytes(t);
    }
    size_t span = ggml_type_size(t->type);
    for (int k = 0; k < 4; ++k) {
        if (t->ne[k] > 1) {
            span += static_cast<size_t>(t->ne[k] - 1) * t->nb[k];
        }
    }
    return std::max(span, ggml_nbytes(t));
}

bool addr_ranges_overlap(uint64_t a0, size_t a_bytes, uint64_t b0, size_t b_bytes) {
    if (a0 == 0 || b0 == 0 || a_bytes == 0 || b_bytes == 0) {
        return false;
    }
    const uint64_t a1 = a0 + static_cast<uint64_t>(a_bytes);
    const uint64_t b1 = b0 + static_cast<uint64_t>(b_bytes);
    return a0 < b1 && b0 < a1;
}

void invalidate_plan_state_on_write(iluvatar_plan_build_state * state, const ggml_tensor * node) {
    if (state == nullptr || node == nullptr || node->data == nullptr) {
        return;
    }
    const uint64_t dst_addr  = tensor_addr(node);
    const size_t   dst_bytes = tensor_span_bytes(node);
    if (state->has_cast &&
        addr_ranges_overlap(dst_addr, dst_bytes, state->cast_src_addr, state->cast_src_bytes)) {
        state->has_cast = false;
    }
    if (state->has_mask_sched &&
        addr_ranges_overlap(dst_addr, dst_bytes, state->mask_addr, state->mask_bytes)) {
        state->has_mask_sched = false;
    }
}

// Helper: emit FlagGems _copy_kernel (rank4) or contiguous 1D flat copy/cast step.
bool emit_copy_step(const std::vector<iluvatar_bound_kernel> & kernels, iluvatar_runtime_resources * res,
                    const ggml_tensor * node,
                    enum ggml_type src_dt, uint64_t src_addr, bool src_is_ws, const int64_t src_s[4],
                    enum ggml_type dst_dt, uint64_t dst_addr, bool dst_is_ws, const int64_t dst_s[4],
                    const int64_t shape[4], bool both_contig,
                    size_t * io_ws, size_t align,
                    std::vector<iluvatar_plan_step> & out_steps,
                    std::vector<iluvatar_launch_arg> & out_args,
                    std::vector<iluvatar_plan_step_meta> & out_meta,
                    std::vector<iluvatar_pending_tune> & out_pending_tunes) {
    const int64_t ne = shape[0] * shape[1] * shape[2] * shape[3];
    const bool    ptrs_aligned16 = (src_is_ws || (src_addr & 15) == 0) && (dst_is_ws || (dst_addr & 15) == 0);
    if (both_contig && ptrs_aligned16 && ne > 0 && ne <= INT32_MAX && get_contig_elemwise_enabled()) {
        kernel_query q;
        q.op        = GGML_OP_CPY;
        q.dtype_dst = dst_dt;
        q.dtype_src = { src_dt };
        q.variant   = "flat";
        q.ne        = ne;
        kernel_selection sel = select_kernels(kernels, res, q);
        if (sel.chosen != nullptr) {
            iluvatar_step_ctx ctx;
            ctx.src0       = src_addr;
            ctx.src0_is_ws = src_is_ws;
            ctx.dst        = dst_addr;
            ctx.dst_is_ws  = dst_is_ws;
            ctx.nelements  = ne;
            return emit_step_from_selection(sel, ctx, node, /*allow_runtime_tune=*/false, io_ws, align,
                                            out_steps, out_args, out_meta, out_pending_tunes);
        }
    }

    kernel_query q;
    q.op        = GGML_OP_CPY;
    q.dtype_dst = dst_dt;
    q.dtype_src = { src_dt };
    q.variant   = "rank4";
    q.ne        = ne;
    kernel_selection sel = select_kernels(kernels, res, q);
    if (sel.chosen == nullptr) {
        return false;
    }

    iluvatar_step_ctx ctx;
    ctx.src0       = src_addr;
    ctx.src0_is_ws = src_is_ws;
    ctx.dst        = dst_addr;
    ctx.dst_is_ws  = dst_is_ws;
    ctx.nelements  = ne;
    for (int k = 0; k < 4; ++k) {
        ctx.ne[k]     = shape[k];
        ctx.src0_s[k] = src_s[k];
        ctx.dst_s[k]  = dst_s[k];
    }
    return emit_step_from_selection(sel, ctx, node, /*allow_runtime_tune=*/false, io_ws, align,
                                    out_steps, out_args, out_meta, out_pending_tunes);
}

bool has_copy_kernel(const std::vector<iluvatar_bound_kernel> & kernels, const iluvatar_runtime_resources * res,
                     enum ggml_type src_dt, enum ggml_type dst_dt, int64_t ne) {
    kernel_query q;
    q.op        = GGML_OP_CPY;
    q.dtype_dst = dst_dt;
    q.dtype_src = { src_dt };
    q.variant   = "rank4";
    q.ne        = ne;
    return find_any_kernel(kernels, res, q) != nullptr;
}

void make_contig_strides(const int64_t shape[4], int64_t out[4]) {
    out[0] = 1;
    out[1] = shape[0];
    out[2] = shape[0] * shape[1];
    out[3] = shape[0] * shape[1] * shape[2];
}

// Stages `x` to `target_dt` in workspace (reusing cached contiguous F32->F16/BF16 slices across
// shared MUL_MAT inputs when `plan_state` and FLAGOS_ILUVATAR_PLAN_CACHE_REUSE are enabled).
bool stage_activation_to_dtype(const std::vector<iluvatar_bound_kernel> & kernels, iluvatar_runtime_resources * res,
                               const ggml_tensor * node, const ggml_tensor * x, enum ggml_type target_dt,
                               bool require_contig, iluvatar_plan_build_state * plan_state,
                               size_t * io_ws, size_t buffer_alignment,
                               std::vector<iluvatar_plan_step> & out_steps,
                               std::vector<iluvatar_launch_arg> & out_args,
                               std::vector<iluvatar_plan_step_meta> & out_meta,
                               std::vector<iluvatar_pending_tune> & out_pending_tunes,
                               uint64_t * out_addr, bool * out_is_ws, int64_t out_s[4]) {
    get_elem_strides(x, out_s);
    const bool x_contig = ggml_is_contiguous(x);
    if (x->type == target_dt && (!require_contig || x_contig)) {
        *out_addr  = tensor_addr(x);
        *out_is_ws = false;
        return true;
    }

    const int64_t x_ne       = ggml_nelements(x);
    const size_t  cast_bytes = static_cast<size_t>(x_ne) * ggml_type_size(target_dt);
    const bool    can_cache  = (plan_state != nullptr && get_plan_cache_reuse_enabled() && x_contig);
    make_contig_strides(x->ne, out_s);

    if (can_cache && plan_state->has_cast &&
        plan_state->cast_src_addr == tensor_addr(x) &&
        plan_state->cast_src_dt == x->type &&
        plan_state->cast_dst_dt == target_dt &&
        plan_state->cast_ne == x_ne) {
        *out_addr  = plan_state->cast_ws_off;
        *out_is_ws = true;
        return true;
    }

    int64_t raw_x_s[4];
    get_elem_strides(x, raw_x_s);
    size_t x_off = 0;
    if (can_cache) {
        if (plan_state->cast_ws_cap >= cast_bytes) {
            x_off = plan_state->cast_ws_off;
        } else {
            x_off                         = plan_state->persistent_ws_end;
            plan_state->cast_ws_off       = x_off;
            plan_state->cast_ws_cap       = cast_bytes;
            plan_state->persistent_ws_end = align_up(x_off + cast_bytes, buffer_alignment);
            if (*io_ws < plan_state->persistent_ws_end) {
                *io_ws = plan_state->persistent_ws_end;
            }
        }
    } else {
        x_off  = *io_ws;
        *io_ws = align_up(x_off + cast_bytes, buffer_alignment);
    }

    if (!emit_copy_step(kernels, res, node, x->type, tensor_addr(x), false, raw_x_s,
                        target_dt, x_off, true, out_s, x->ne, x_contig,
                        io_ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
        return false;
    }

    if (can_cache) {
        plan_state->has_cast       = true;
        plan_state->cast_src_addr  = tensor_addr(x);
        plan_state->cast_src_bytes = ggml_nbytes(x);
        plan_state->cast_src_dt    = x->type;
        plan_state->cast_dst_dt    = target_dt;
        plan_state->cast_ne        = x_ne;
    }
    *out_addr  = x_off;
    *out_is_ws = true;
    return true;
}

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

//
// Op Support & Planning Implementations
//

int64_t get_attn_splitk_max_q() {
    const char * v = std::getenv("FLAGOS_ILUVATAR_ATTN_SPLITK_MAX_Q");
    if (v == nullptr || v[0] == '\0') {
        return 8;
    }
    if (std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0) {
        return 0;
    }
    char *          end = nullptr;
    const long long val = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0') {
        return 8;
    }
    if (val <= 0) {
        return 0;
    }
    return val > 65536 ? 65536 : static_cast<int64_t>(val);
}

int32_t get_attn_splitk_force() {
    const char * v = std::getenv("FLAGOS_ILUVATAR_ATTN_SPLITK_FORCE");
    if (v == nullptr || v[0] == '\0' || std::strcmp(v, "auto") == 0 || std::strcmp(v, "0") == 0) {
        return 0;
    }
    char *          end = nullptr;
    const long long val = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0' || val <= 0 || val > 256) {
        return 0;
    }
    return static_cast<int32_t>(val);
}

bool get_attn_gqa_enabled() {
    const char * v = std::getenv("FLAGOS_ILUVATAR_ATTN_GQA");
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0);
}

bool get_attn_prefill_custom_enabled() {
    const char * v = std::getenv("FLAGOS_ILUVATAR_ATTN_PREFILL_CUSTOM");
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0);
}

bool get_attn_prefill_v2_enabled() {
    const char * v = std::getenv("FLAGOS_ILUVATAR_ATTN_PREFILL_V2");
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0);
}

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
    if (!get_attn_prefill_v2_enabled()) {
        return out;
    }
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
    if (!get_attn_prefill_custom_enabled()) {
        return out;
    }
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
    const int64_t max_q    = get_attn_splitk_max_q();
    if (max_q <= 0 || n_q <= 0 || n_q > max_q || n_kv <= 0 || n_head <= 0 || n_batch <= 0 ||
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

    const int32_t force_sk = get_attn_splitk_force();
    const int64_t ne       = ggml_nelements(node);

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
    const bool try_gqa = get_attn_gqa_enabled() && group_head > 1 &&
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
        if (force_sk > 0) {
            push_gqa(force_sk);
        }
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

    // Route 0b: Per-Q-head Stage 1 fallback (g == 1, F32 KV, per-head mask, FLAGOS_ILUVATAR_ATTN_GQA=0,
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
    if (force_sk > 0) {
        push_sk(force_sk);
    }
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
    if (q == nullptr || k == nullptr || v == nullptr || sink != nullptr) {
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
    const std::string & group = sel.chosen->spec.tune.group;
    if (!group.empty()) {
        for (const iluvatar_bound_kernel * bk : matched) {
            if (bk->spec.tune.group == group && bk->spec.launch.tile_m == sel.chosen->spec.launch.tile_m) {
                sel.siblings.push_back(bk);
            }
        }
        if (sel.siblings.size() > 1) {
            sel.cache_key = group + "|" + make_shape_key(q.m, q.n, q.k, q.ne);
            if (use_autotune_cache && res != nullptr) {
                std::lock_guard<std::mutex> lock(res->mu);
                auto                        it = res->autotune_cache.find(sel.cache_key);
                if (it != res->autotune_cache.end()) {
                    for (const iluvatar_bound_kernel * bk : sel.siblings) {
                        if (bk->spec.id == it->second) {
                            sel.chosen     = bk;
                            sel.from_cache = true;
                            break;
                        }
                    }
                }
            }
        }
    }
    if (sel.siblings.empty()) {
        sel.siblings.push_back(sel.chosen);
    }
    return sel;
}

int64_t get_w4_words_max_m() {
    const char * v = std::getenv("FLAGOS_ILUVATAR_W4_WORDS_MAX_M");
    if (v == nullptr || v[0] == '\0') {
        return 4;
    }
    if (std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0) {
        return 0;
    }
    char *          end = nullptr;
    const long long val = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0') {
        return 4;
    }
    if (val <= 0) {
        return 0;
    }
    return val > 65536 ? 65536 : static_cast<int64_t>(val);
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

bool use_w4_words_v2() {
    const char * v = std::getenv("FLAGOS_ILUVATAR_W4_WORDS_V2");
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0);
}

bool use_q4_dequant_prefill() {
    const char * v = std::getenv("FLAGOS_ILUVATAR_Q4_DEQUANT_PREFILL");
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0);
}

int64_t get_q4_dequant_min_m() {
    const char * v = std::getenv("FLAGOS_ILUVATAR_Q4_DEQUANT_MIN_M");
    if (v == nullptr || v[0] == '\0') {
        return 5;
    }
    char *          end = nullptr;
    const long long val = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0' || val < 1) {
        return 5;
    }
    return val > 65536 ? 65536 : static_cast<int64_t>(val);
}

bool use_mv_ws() {
    const char * v = std::getenv("FLAGOS_ILUVATAR_MV_WS");
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0);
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

const iluvatar_bound_kernel * find_argsort_kernel(const std::vector<iluvatar_bound_kernel> & kernels,
                                                  const iluvatar_runtime_resources * res,
                                                  int64_t ne0, int32_t descending, int64_t ne) {
    const iluvatar_bound_kernel * best   = nullptr;
    const auto *                  bucket = get_indexed_bucket(res, GGML_OP_ARGSORT, nullptr);
    auto                          check  = [&](const iluvatar_bound_kernel & bk) {
        if (bk.spec.op != GGML_OP_ARGSORT || bk.spec.contract.dtype_dst != GGML_TYPE_I32 ||
            bk.spec.contract.dtype_src != std::vector<enum ggml_type>{ GGML_TYPE_F32 } ||
            bk.spec.contract.descending != descending || ne > bk.spec.contract.max_ne) {
            return;
        }
        if (static_cast<int64_t>(bk.spec.launch.block_elems) < ne0) {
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
    if (w == nullptr || x == nullptr || ids == nullptr || op->src[3] != nullptr || op->type != GGML_TYPE_F32) {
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
    const int64_t words_max_m = get_w4_words_max_m();
    if (w->type == GGML_TYPE_Q4_0 && words_max_m > 0 && n_tokens <= words_max_m) {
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
        const int64_t ne          = ggml_nelements(op);
        const int64_t words_max_m = get_w4_words_max_m();
        // Q4_0 dense decode V2: FP16-VALU direct F32 -> w4a16_dense_fp16_valu_kernel -> F32 (M=1..4)
        // (internally narrows x to F16 for FP16 VALU FMA, so respect src1 precision hint)
        if (w->type == GGML_TYPE_Q4_0 && words_max_m > 0 && use_w4_words_v2() &&
            mul_mat_src1_cast_allowed(op, GGML_TYPE_F16) &&
            x->ne[1] >= 1 && x->ne[1] <= 4 && x->ne[1] <= words_max_m) {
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
        if (w->type == GGML_TYPE_Q4_0 && words_max_m > 0 && words_v1_res_ok &&
            x->ne[1] <= words_max_m && x->ne[1] <= words_v1_cap) {
            const bool x_ok = (x->type == GGML_TYPE_F32 && ggml_is_contiguous(x)) ||
                              has_copy_kernel(kernels, res, x->type, GGML_TYPE_F32, ggml_nelements(x));
            if (x_ok && select_w4_words_kernels(kernels, res, 1, x->ne[1], w->ne[1], w->ne[0], ne,
                                                /*use_autotune_cache=*/false).chosen != nullptr) {
                return true;
            }
        }
        // Q4_0 2-step prefill: dequant_q4_0_f16 -> linear F16 (does not need MoE align tables)
        if (w->type == GGML_TYPE_Q4_0 && use_q4_dequant_prefill() &&
            mul_mat_src1_cast_allowed(op, GGML_TYPE_F16) &&
            x->ne[1] >= get_q4_dequant_min_m() && q4_dequant_fits_ws(w->ne[1], w->ne[0])) {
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
    if (use_mv_ws() && b2 == 1 && b3 == 1 && (N_x == 1 || N_x == 2) &&
        (w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16) && x->type == GGML_TYPE_F32) {
        if (select_mv_ws_kernels(kernels, res, w->type, N_x, M_w, K, ggml_nelements(op),
                                 /*use_autotune_cache=*/false).chosen != nullptr) {
            return true;
        }
    }

    // 100% FlagGems _iluvatar Triton path (mv_kernel / linear_kernel / bmm_kernel)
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

}  // namespace

//
// Public Runtime Resource & Env Helpers
//

iluvatar_autotune_mode iluvatar_get_autotune_mode() {
    const char * v = std::getenv("GGML_FLAGOS_AUTOTUNE");
    if (v == nullptr || v[0] == '\0' || std::strcmp(v, "auto") == 0 || std::strcmp(v, "AUTO") == 0) {
        return iluvatar_autotune_mode::auto_mode;
    }
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0 ||
        std::strcmp(v, "false") == 0) {
        return iluvatar_autotune_mode::off;
    }
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0 ||
        std::strcmp(v, "true") == 0) {
        return iluvatar_autotune_mode::on;
    }
    return iluvatar_autotune_mode::auto_mode;
}

void iluvatar_runtime_resources_load_cache(iluvatar_runtime_resources * res) {
    if (res == nullptr) {
        return;
    }
    const char * path = std::getenv("GGML_FLAGOS_AUTOTUNE_CACHE");
    if (path == nullptr || path[0] == '\0') {
        return;
    }
    res->autotune_cache_path = path;
    std::ifstream ifs(res->autotune_cache_path);
    if (!ifs) {
        return;
    }
    std::lock_guard<std::mutex> lock(res->mu);
    std::string                 line;
    while (std::getline(ifs, line)) {
        std::istringstream iss(line);
        std::string        key, kid;
        if (iss >> key >> kid) {
            res->autotune_cache[key] = kid;
        }
    }
}

void iluvatar_runtime_resources_save_winner(iluvatar_runtime_resources * res, const std::string & cache_key,
                                            const std::string & kernel_id) {
    if (res == nullptr || cache_key.empty() || kernel_id.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(res->mu);
    res->autotune_cache[cache_key] = kernel_id;
    std::string save_path = res->autotune_cache_path;
    if (save_path.empty()) {
        const char * env_p = std::getenv("GGML_FLAGOS_AUTOTUNE_CACHE");
        if (env_p != nullptr && env_p[0] != '\0') {
            save_path = env_p;
        }
    }
    if (!save_path.empty()) {
        std::ofstream ofs(save_path, std::ios::app);
        if (ofs) {
            ofs << cache_key << " " << kernel_id << "\n";
        }
    }
}

void iluvatar_runtime_resources_build_index(iluvatar_runtime_resources * res,
                                            const std::vector<iluvatar_bound_kernel> & kernels) {
    if (res == nullptr) {
        return;
    }
    for (auto & v : res->op_kernels) {
        v.clear();
    }
    res->attn_variant_kernels.clear();
    for (const iluvatar_bound_kernel & bk : kernels) {
        const int op_idx = static_cast<int>(bk.spec.op);
        if (op_idx >= 0 && op_idx < static_cast<int>(GGML_OP_COUNT)) {
            res->op_kernels[static_cast<size_t>(op_idx)].push_back(&bk);
        }
        if (bk.spec.op == GGML_OP_FLASH_ATTN_EXT && !bk.spec.contract.variant.empty()) {
            res->attn_variant_kernels[bk.spec.contract.variant].push_back(&bk);
        }
    }
    for (auto & v : res->op_kernels) {
        if (v.size() > 1) {
            std::sort(v.begin(), v.end(), kernel_rank_less);
        }
    }
    for (auto & kv : res->attn_variant_kernels) {
        if (kv.second.size() > 1) {
            std::sort(kv.second.begin(), kv.second.end(), kernel_rank_less);
        }
    }
    res->kernel_index_ready = true;
}

void iluvatar_runtime_resources_destroy(iluvatar_runtime_resources * res) {
    if (res == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(res->mu);
    if (res->table != nullptr) {
        for (auto & kv : res->rope_tables) {
            if (kv.second.cos_buf != nullptr) {
                res->table->buffer_free(kv.second.cos_buf);
            }
            if (kv.second.sin_buf != nullptr) {
                res->table->buffer_free(kv.second.sin_buf);
            }
            if (kv.second.cos_sin_buf != nullptr) {
                res->table->buffer_free(kv.second.cos_sin_buf);
            }
        }
        if (res->zero_buf != nullptr) {
            res->table->buffer_free(res->zero_buf);
        }
        if (res->dense_sorted_ids_buf != nullptr) {
            res->table->buffer_free(res->dense_sorted_ids_buf);
        }
        if (res->dense_expert_ids_buf != nullptr) {
            res->table->buffer_free(res->dense_expert_ids_buf);
        }
        if (res->dense_num_padded_buf != nullptr) {
            res->table->buffer_free(res->dense_num_padded_buf);
        }
    }
    res->rope_tables.clear();
    res->autotune_cache.clear();
    for (auto & v : res->op_kernels) {
        v.clear();
    }
    res->attn_variant_kernels.clear();
    res->kernel_index_ready    = false;
    res->zero_buf              = nullptr;
    res->zero_addr             = 0;
    res->dense_sorted_ids_buf  = nullptr;
    res->dense_sorted_ids_addr = 0;
    res->dense_expert_ids_buf  = nullptr;
    res->dense_expert_ids_addr = 0;
    res->dense_num_padded_buf  = nullptr;
    res->dense_num_padded_addr = 0;
    res->dense_max_tokens      = 0;
}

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
        const int parsed = std::atoi(env_mp);
        if (parsed >= 64 && parsed <= 131072) {
            max_pos = parsed;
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

//
// Public iluvatar_supports_op (fail-closed)
//

bool iluvatar_supports_op(const std::vector<iluvatar_bound_kernel> & kernels,
                          ggml_backend_buffer_type_t own_buft, const ggml_tensor * op,
                          const iluvatar_runtime_resources * res) {
    if (op == nullptr) {
        return false;
    }
    if (ggml_op_is_empty(op->op) || ggml_is_empty(op)) {
        return true;
    }
    if (is_op_disabled_by_env(op->op)) {
        return false;
    }
    if (!node_buffers_ok(own_buft, op) || !node_layouts_ok(op)) {
        return false;
    }

    const int64_t ne = ggml_nelements(op);

    switch (op->op) {
        case GGML_OP_ADD:
        case GGML_OP_MUL: {
            const ggml_tensor * s0 = op->src[0];
            const ggml_tensor * s1 = op->src[1];
            if (s0 == nullptr || s1 == nullptr || !is_dense_float_type(op->type) ||
                s0->type != op->type || s1->type != op->type) {
                return false;
            }
            if (!ggml_are_same_shape(s0, op) || !is_py_broadcastable(s1, op) ||
                !elem_strides_valid(s0) || !elem_strides_valid(s1) || !elem_strides_valid(op)) {
                return false;
            }
            const bool contig_same = ggml_is_contiguous(s0) && ggml_is_contiguous(s1) && ggml_is_contiguous(op) &&
                                     ggml_are_same_shape(s1, op);
            kernel_query q;
            q.op        = op->op;
            q.dtype_dst = op->type;
            q.dtype_src = { op->type, op->type };
            q.ne        = ne;
            if (contig_same) {
                q.variant = (op->op == GGML_OP_ADD) ? "rank1" : "contig";
                if (find_any_kernel(kernels, res, q) != nullptr) {
                    return true;
                }
            }
            const bool row_bcast = !contig_same && get_contig_elemwise_enabled() &&
                                   ggml_is_contiguous(s0) && ggml_is_contiguous(s1) && ggml_is_contiguous(op) &&
                                   s1->ne[0] == op->ne[0] && s1->ne[1] == 1 && s1->ne[2] == 1 && s1->ne[3] == 1 &&
                                   ne > 0 && ne <= INT32_MAX && op->ne[0] > 0 && op->ne[0] <= INT32_MAX;
            if (row_bcast) {
                q.variant = "rowbcast";
                if (find_any_kernel(kernels, res, q) != nullptr) {
                    return true;
                }
            }
            q.variant = "rank4";
            return find_any_kernel(kernels, res, q) != nullptr;
        }

        case GGML_OP_SCALE: {
            const ggml_tensor * s0 = op->src[0];
            if (s0 == nullptr || !is_dense_float_type(op->type) || s0->type != op->type ||
                !ggml_are_same_shape(s0, op) || !elem_strides_valid(s0) || !elem_strides_valid(op)) {
                return false;
            }
            const float bias = op_param_f32(op, 1);
            kernel_query q;
            q.op                   = GGML_OP_SCALE;
            q.dtype_dst            = op->type;
            q.dtype_src            = { op->type };
            q.require_zero_bias_ok = (bias == 0.0f);
            q.ne                   = ne;
            if (bias == 0.0f && ggml_is_contiguous(s0) && ggml_is_contiguous(op)) {
                q.variant = "contig";
                if (find_any_kernel(kernels, res, q) != nullptr) {
                    return true;
                }
            }
            q.variant = "rank4";
            return find_any_kernel(kernels, res, q) != nullptr;
        }

        case GGML_OP_DIV: {
            const ggml_tensor * s0 = op->src[0];
            const ggml_tensor * s1 = op->src[1];
            if (s0 == nullptr || s1 == nullptr || op->type != GGML_TYPE_F32 ||
                s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32) {
                return false;
            }
            if (!ggml_are_same_shape(s0, op) || !is_py_broadcastable(s1, op) ||
                !elem_strides_valid(s0) || !elem_strides_valid(s1) || !elem_strides_valid(op)) {
                return false;
            }
            kernel_query q;
            q.op        = GGML_OP_DIV;
            q.dtype_dst = GGML_TYPE_F32;
            q.dtype_src = { GGML_TYPE_F32, GGML_TYPE_F32 };
            q.variant   = "rank4";
            q.ne        = ne;
            return find_any_kernel(kernels, res, q) != nullptr;
        }

        case GGML_OP_CLAMP: {
            const ggml_tensor * s0 = op->src[0];
            if (s0 == nullptr || op->type != GGML_TYPE_F32 || s0->type != GGML_TYPE_F32 ||
                !ggml_are_same_shape(s0, op) || !elem_strides_valid(s0) || !elem_strides_valid(op)) {
                return false;
            }
            kernel_query q;
            q.op        = GGML_OP_CLAMP;
            q.dtype_dst = GGML_TYPE_F32;
            q.dtype_src = { GGML_TYPE_F32 };
            q.variant   = "rank4";
            q.ne        = ne;
            return find_any_kernel(kernels, res, q) != nullptr;
        }

        case GGML_OP_SUM_ROWS: {
            const ggml_tensor * s0 = op->src[0];
            if (s0 == nullptr || op->type != GGML_TYPE_F32 || s0->type != GGML_TYPE_F32 ||
                op->ne[0] != 1 || op->ne[1] != s0->ne[1] || op->ne[2] != s0->ne[2] || op->ne[3] != s0->ne[3] ||
                !elem_strides_valid(s0) || !elem_strides_valid(op)) {
                return false;
            }
            const bool need_stage_in  = !ggml_is_contiguous(s0);
            const bool need_stage_out = !ggml_is_contiguous(op);
            if ((need_stage_in && !has_copy_kernel(kernels, res, GGML_TYPE_F32, GGML_TYPE_F32, ggml_nelements(s0))) ||
                (need_stage_out && !has_copy_kernel(kernels, res, GGML_TYPE_F32, GGML_TYPE_F32, ne))) {
                return false;
            }
            kernel_query q;
            q.op        = GGML_OP_SUM_ROWS;
            q.dtype_dst = GGML_TYPE_F32;
            q.dtype_src = { GGML_TYPE_F32 };
            q.k         = s0->ne[0];
            q.ne        = ggml_nelements(s0);
            if (s0->ne[0] <= 64) {
                q.variant = "one_tile";
                if (find_any_kernel(kernels, res, q) != nullptr) {
                    return true;
                }
            }
            q.variant = "multi_tile";
            return find_any_kernel(kernels, res, q) != nullptr;
        }

        case GGML_OP_ARGSORT: {
            const ggml_tensor * s0 = op->src[0];
            if (s0 == nullptr || s0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_I32 ||
                !ggml_are_same_shape(s0, op) || !elem_strides_valid(s0) || !elem_strides_valid(op)) {
                return false;
            }
            const int32_t order = op->op_params[0];
            if (order != GGML_SORT_ORDER_ASC && order != GGML_SORT_ORDER_DESC) {
                return false;
            }
            if ((!ggml_is_contiguous(s0) && !has_copy_kernel(kernels, res, GGML_TYPE_F32, GGML_TYPE_F32, ne)) ||
                (!ggml_is_contiguous(op) && !has_copy_kernel(kernels, res, GGML_TYPE_I32, GGML_TYPE_I32, ne))) {
                return false;
            }
            return find_argsort_kernel(kernels, res, op->ne[0], order == GGML_SORT_ORDER_DESC ? 1 : 0, ne) != nullptr;
        }

        case GGML_OP_FILL: {
            if ((op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_I32) ||
                !elem_strides_valid(op)) {
                return false;
            }
            kernel_query q;
            q.op        = GGML_OP_FILL;
            q.dtype_dst = op->type;
            q.dtype_src = { op->type };
            q.variant   = "rank4";
            q.ne        = ne;
            return find_any_kernel(kernels, res, q) != nullptr;
        }

        case GGML_OP_CPY:
        case GGML_OP_CONT:
        case GGML_OP_DUP: {
            const ggml_tensor * s0 = op->src[0];
            if (s0 == nullptr || ggml_nelements(s0) != ne || !elem_strides_valid(s0) || !elem_strides_valid(op)) {
                return false;
            }
            const bool both_float = is_dense_float_type(s0->type) && is_dense_float_type(op->type);
            const bool both_i32   = (s0->type == GGML_TYPE_I32 && op->type == GGML_TYPE_I32);
            if (!both_float && !both_i32) {
                return false;
            }
            if (!has_copy_kernel(kernels, res, s0->type, op->type, ne)) {
                return false;
            }
            if (!ggml_are_same_shape(s0, op) && (!ggml_is_contiguous(s0) || !ggml_is_contiguous(op))) {
                return has_copy_kernel(kernels, res, s0->type, s0->type, ne) &&
                       has_copy_kernel(kernels, res, op->type, op->type, ne);
            }
            return true;
        }

        case GGML_OP_UNARY: {
            const ggml_tensor * s0  = op->src[0];
            const ggml_unary_op uop = ggml_get_unary_op(op);
            if (s0 == nullptr || op->type != GGML_TYPE_F32 || s0->type != GGML_TYPE_F32 ||
                !ggml_are_same_shape(s0, op) || !elem_strides_valid(s0) || !elem_strides_valid(op)) {
                return false;
            }
            kernel_query q;
            q.op        = GGML_OP_UNARY;
            q.dtype_dst = GGML_TYPE_F32;
            q.dtype_src = { GGML_TYPE_F32 };
            q.unary_op  = static_cast<int32_t>(uop);
            q.variant   = "rank4";
            q.ne        = ne;
            return find_any_kernel(kernels, res, q) != nullptr;
        }

        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM: {
            const ggml_tensor * s0 = op->src[0];
            if (s0 == nullptr || op->type != GGML_TYPE_F32 || s0->type != GGML_TYPE_F32 ||
                !ggml_are_same_shape(s0, op) || !elem_strides_valid(s0) || !elem_strides_valid(op)) {
                return false;
            }
            kernel_query q;
            q.op        = op->op;
            q.dtype_dst = GGML_TYPE_F32;
            q.dtype_src = { GGML_TYPE_F32 };
            q.k         = op->ne[0];
            q.ne        = ne;
            if (find_any_kernel(kernels, res, q) == nullptr) {
                return false;
            }
            const bool need_stage = (op->op == GGML_OP_NORM)
                                        ? (!ggml_is_contiguous(s0) || !ggml_is_contiguous(op))
                                        : (!is_2d_row_flattenable(s0) || !is_2d_row_flattenable(op));
            return !need_stage || has_copy_kernel(kernels, res, GGML_TYPE_F32, GGML_TYPE_F32, ne);
        }

        case GGML_OP_GLU: {
            if (ggml_get_glu_op(op) != GGML_GLU_OP_SWIGLU || op->type != GGML_TYPE_F32) {
                return false;
            }
            const ggml_tensor * s0      = op->src[0];
            const ggml_tensor * s1      = op->src[1];
            const int32_t       swapped = op->op_params[1];
            if (s0 == nullptr || s0->type != GGML_TYPE_F32 || !elem_strides_valid(s0) || !elem_strides_valid(op)) {
                return false;
            }
            if (s1 != nullptr) {
                if (s1->type != GGML_TYPE_F32 || !ggml_are_same_shape(s0, op) || !ggml_are_same_shape(s1, op) ||
                    !elem_strides_valid(s1)) {
                    return false;
                }
                if (get_contig_elemwise_enabled() && ggml_is_contiguous(s0) && ggml_is_contiguous(s1) &&
                    ggml_is_contiguous(op) && ne > 0 && ne <= INT32_MAX) {
                    kernel_query qf;
                    qf.op        = GGML_OP_GLU;
                    qf.dtype_dst = GGML_TYPE_F32;
                    qf.dtype_src = { GGML_TYPE_F32, GGML_TYPE_F32 };
                    qf.glu_op    = static_cast<int32_t>(GGML_GLU_OP_SWIGLU);
                    qf.variant   = "split_flat";
                    qf.ne        = ne;
                    if (find_any_kernel(kernels, res, qf) != nullptr) {
                        return true;
                    }
                }
                kernel_query q;
                q.op        = GGML_OP_GLU;
                q.dtype_dst = GGML_TYPE_F32;
                q.dtype_src = { GGML_TYPE_F32, GGML_TYPE_F32 };
                q.glu_op    = static_cast<int32_t>(GGML_GLU_OP_SWIGLU);
                q.variant   = "split";
                q.ne        = ne;
                return find_any_kernel(kernels, res, q) != nullptr;
            }
            if (s0->ne[0] != 2 * op->ne[0] || s0->ne[1] != op->ne[1] || s0->ne[2] != op->ne[2] ||
                s0->ne[3] != op->ne[3]) {
                return false;
            }
            if (swapped == 0 && is_2d_row_flattenable(s0) && is_2d_row_flattenable(op)) {
                kernel_query q;
                q.op        = GGML_OP_GLU;
                q.dtype_dst = GGML_TYPE_F32;
                q.dtype_src = { GGML_TYPE_F32 };
                q.glu_op    = static_cast<int32_t>(GGML_GLU_OP_SWIGLU);
                q.variant   = "single";
                q.ne        = ne;
                if (find_any_kernel(kernels, res, q) != nullptr) {
                    return true;
                }
            }
            kernel_query qs;
            qs.op        = GGML_OP_GLU;
            qs.dtype_dst = GGML_TYPE_F32;
            qs.dtype_src = { GGML_TYPE_F32, GGML_TYPE_F32 };
            qs.glu_op    = static_cast<int32_t>(GGML_GLU_OP_SWIGLU);
            qs.variant   = "split";
            qs.ne        = ne;
            return find_any_kernel(kernels, res, qs) != nullptr;
        }

        case GGML_OP_GET_ROWS: {
            const ggml_tensor * s0 = op->src[0];
            const ggml_tensor * s1 = op->src[1];
            if (s0 == nullptr || s1 == nullptr || !is_dense_float_type(s0->type) || !is_index_type(s1->type) ||
                !is_dense_float_type(op->type) || !elem_strides_valid(s0) || !elem_strides_valid(s1) ||
                !elem_strides_valid(op)) {
                return false;
            }
            if (s0->ne[0] != op->ne[0] || s1->ne[0] != op->ne[1] || s1->ne[1] != op->ne[2] ||
                s1->ne[2] != op->ne[3] || s0->ne[2] <= 0 || s0->ne[3] <= 0 ||
                op->ne[2] % s0->ne[2] != 0 || op->ne[3] % s0->ne[3] != 0) {
                return false;
            }
            kernel_query q;
            q.op        = GGML_OP_GET_ROWS;
            q.dtype_dst = s0->type;
            q.dtype_src = { s0->type, s1->type };
            q.ne        = ne;
            if (find_any_kernel(kernels, res, q) == nullptr) {
                return false;
            }
            return s0->type == op->type || has_copy_kernel(kernels, res, s0->type, op->type, ne);
        }

        case GGML_OP_SET_ROWS: {
            const ggml_tensor * s0 = op->src[0];
            const ggml_tensor * s1 = op->src[1];
            if (s0 == nullptr || s1 == nullptr || !is_dense_float_type(s0->type) || !is_dense_float_type(op->type) ||
                !is_index_type(s1->type) || !elem_strides_valid(s0) || !elem_strides_valid(s1) ||
                !elem_strides_valid(op) || !ggml_is_contiguous(op) || !ggml_is_contiguous(s1)) {
                return false;
            }
            if (s0->ne[0] != op->ne[0] || s0->ne[2] != op->ne[2] || s0->ne[3] != op->ne[3] ||
                s1->ne[0] != s0->ne[1] || s1->ne[1] <= 0 || s1->ne[2] <= 0 ||
                op->ne[2] % s1->ne[1] != 0 || op->ne[3] % s1->ne[2] != 0) {
                return false;
            }
            kernel_query q;
            q.op        = GGML_OP_SET_ROWS;
            q.dtype_dst = op->type;
            q.dtype_src = { op->type, s1->type };
            q.ne        = ggml_nelements(s0);
            if (find_any_kernel(kernels, res, q) == nullptr) {
                return false;
            }
            const bool need_stage = !ggml_is_contiguous(s0) || s0->type != op->type;
            return !need_stage || has_copy_kernel(kernels, res, s0->type, op->type, ggml_nelements(s0));
        }

        case GGML_OP_CONCAT: {
            const ggml_tensor * s0  = op->src[0];
            const ggml_tensor * s1  = op->src[1];
            const int32_t       dim = op->op_params[0];
            if (s0 == nullptr || s1 == nullptr || dim < 0 || dim > 3 ||
                !is_dense_float_type(op->type) || s0->type != op->type || s1->type != op->type ||
                !ggml_is_contiguous(op) || !elem_strides_valid(s0) || !elem_strides_valid(s1)) {
                return false;
            }
            for (int k = 0; k < 4; ++k) {
                if (k == dim) {
                    if (s0->ne[k] + s1->ne[k] != op->ne[k]) {
                        return false;
                    }
                } else if (s0->ne[k] != op->ne[k] || s1->ne[k] != op->ne[k]) {
                    return false;
                }
            }
            auto check_part = [&](const ggml_tensor * p) {
                kernel_query q;
                q.op        = GGML_OP_CONCAT;
                q.dtype_dst = op->type;
                q.dtype_src = { op->type, op->type };
                q.variant   = ggml_is_contiguous(p) ? "copy" : "general";
                q.ne        = ne;
                if (find_any_kernel(kernels, res, q) != nullptr) {
                    return true;
                }
                return has_copy_kernel(kernels, res, p->type, op->type, ggml_nelements(p));
            };
            return check_part(s0) && check_part(s1);
        }

        case GGML_OP_ROPE:            return supports_rope(kernels, res, op);
        case GGML_OP_SOFT_MAX:        return supports_soft_max(kernels, res, op);
        case GGML_OP_MUL_MAT:         return supports_mul_mat(kernels, res, op);
        case GGML_OP_MUL_MAT_ID:      return supports_mul_mat_id(kernels, res, op);
        case GGML_OP_FLASH_ATTN_EXT:  return supports_flash_attn(kernels, res, op);
        case GGML_OP_GATED_DELTA_NET: return supports_gated_delta_net(kernels, res, op);
        case GGML_OP_SSM_CONV:        return supports_ssm_conv(kernels, res, op);
        case GGML_OP_L2_NORM:         return supports_l2_norm(kernels, res, op);

        default:
            return false;
    }
}

//
// Public iluvatar_plan_append_node
//

bool iluvatar_plan_append_node_impl(const std::vector<iluvatar_bound_kernel> & kernels,
                                    iluvatar_runtime_resources * res, ggml_backend_buffer_type_t own_buft,
                                    const ggml_tensor * node, size_t buffer_alignment,
                                    std::vector<iluvatar_plan_step> & out_steps,
                                    std::vector<iluvatar_launch_arg> & out_args,
                                    std::vector<iluvatar_plan_step_meta> & out_meta,
                                    std::vector<iluvatar_pending_tune> & out_pending_tunes, size_t * out_node_ws,
                                    iluvatar_plan_build_state * plan_state) {
    *out_node_ws = 0;
    if (!iluvatar_supports_op(kernels, own_buft, node, res)) {
        return false;
    }
    if (ggml_op_is_empty(node->op) || ggml_is_empty(node)) {
        return true;
    }

    size_t        ws           = plan_state != nullptr ? plan_state->persistent_ws_end : 0;
    const int64_t ne           = ggml_nelements(node);
    const bool    can_tune_op  = !node_is_inplace(node);

    switch (node->op) {
        case GGML_OP_ADD:
        case GGML_OP_MUL: {
            const ggml_tensor * s0 = node->src[0];
            const ggml_tensor * s1 = node->src[1];
            const bool contig_same = ggml_is_contiguous(s0) && ggml_is_contiguous(s1) && ggml_is_contiguous(node) &&
                                     ggml_are_same_shape(s1, node);
            const bool row_bcast = !contig_same && get_contig_elemwise_enabled() &&
                                   ggml_is_contiguous(s0) && ggml_is_contiguous(s1) && ggml_is_contiguous(node) &&
                                   s1->ne[0] == node->ne[0] && s1->ne[1] == 1 && s1->ne[2] == 1 && s1->ne[3] == 1 &&
                                   ne > 0 && ne <= INT32_MAX && node->ne[0] > 0 && node->ne[0] <= INT32_MAX &&
                                   (tensor_addr(s0) & 15) == 0 && (tensor_addr(s1) & 15) == 0 &&
                                   (tensor_addr(node) & 15) == 0;
            kernel_query q;
            q.op        = node->op;
            q.dtype_dst = node->type;
            q.dtype_src = { node->type, node->type };
            q.ne        = ne;
            kernel_selection sel;
            if (contig_same) {
                q.variant = (node->op == GGML_OP_ADD) ? "rank1" : "contig";
                sel       = select_kernels(kernels, res, q);
            } else if (row_bcast) {
                q.variant = "rowbcast";
                sel       = select_kernels(kernels, res, q);
            }
            if (sel.chosen == nullptr) {
                q.variant = "rank4";
                sel       = select_kernels(kernels, res, q);
            }
            if (sel.chosen == nullptr) {
                return false;
            }

            iluvatar_step_ctx ctx;
            ctx.src0      = tensor_addr(s0);
            ctx.src1      = tensor_addr(s1);
            ctx.dst       = tensor_addr(node);
            ctx.zero_ptr  = res != nullptr ? res->zero_addr : 0;
            ctx.nelements = ne;
            for (int k = 0; k < 4; ++k) {
                ctx.ne[k] = node->ne[k];
            }
            get_elem_strides(s0, ctx.src0_s);
            get_broadcast_strides(s1, node, ctx.src1_s);
            get_elem_strides(node, ctx.dst_s);
            if (sel.chosen->spec.contract.variant == "rank1") {
                // Contiguous tensors flattened to 1D always have element stride 1, even if a size-1
                // leading dimension carried a non-unit nb[0] from a permute/view.
                ctx.src0_s[0] = 1;
                ctx.src1_s[0] = 1;
                ctx.dst_s[0]  = 1;
            }

            if (node->op == GGML_OP_MUL && sel.chosen->spec.contract.variant == "rank4" && ctx.zero_ptr == 0) {
                return false;
            }
            if (!emit_step_from_selection(sel, ctx, node, can_tune_op, &ws, buffer_alignment,
                                          out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }
            *out_node_ws = ws;
            return true;
        }

        case GGML_OP_SCALE: {
            const ggml_tensor * s0    = node->src[0];
            const float         scale = op_param_f32(node, 0);
            const float         bias  = op_param_f32(node, 1);
            const bool          fast  = (bias == 0.0f) && ggml_is_contiguous(s0) && ggml_is_contiguous(node);

            kernel_query q;
            q.op                   = GGML_OP_SCALE;
            q.dtype_dst            = node->type;
            q.dtype_src            = { node->type };
            q.require_zero_bias_ok = (bias == 0.0f);
            q.ne                   = ne;
            q.variant              = fast ? "contig" : "rank4";
            kernel_selection sel   = select_kernels(kernels, res, q);
            if (sel.chosen == nullptr && fast) {
                q.variant = "rank4";
                sel       = select_kernels(kernels, res, q);
            }
            if (sel.chosen == nullptr) {
                return false;
            }

            iluvatar_step_ctx ctx;
            ctx.src0      = tensor_addr(s0);
            ctx.dst       = tensor_addr(node);
            ctx.nelements = ne;
            ctx.op_f32_0  = scale;
            ctx.op_f32_1  = bias;
            for (int k = 0; k < 4; ++k) {
                ctx.ne[k] = node->ne[k];
            }
            get_elem_strides(s0, ctx.src0_s);
            get_elem_strides(node, ctx.dst_s);

            if (!emit_step_from_selection(sel, ctx, node, can_tune_op, &ws, buffer_alignment,
                                          out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }
            *out_node_ws = ws;
            return true;
        }

        case GGML_OP_DIV: {
            const ggml_tensor * s0 = node->src[0];
            const ggml_tensor * s1 = node->src[1];
            kernel_query        q;
            q.op        = GGML_OP_DIV;
            q.dtype_dst = GGML_TYPE_F32;
            q.dtype_src = { GGML_TYPE_F32, GGML_TYPE_F32 };
            q.variant   = "rank4";
            q.ne        = ne;
            kernel_selection sel = select_kernels(kernels, res, q);
            if (sel.chosen == nullptr) {
                return false;
            }
            iluvatar_step_ctx ctx;
            ctx.src0      = tensor_addr(s0);
            ctx.src1      = tensor_addr(s1);
            ctx.dst       = tensor_addr(node);
            ctx.nelements = ne;
            for (int k = 0; k < 4; ++k) {
                ctx.ne[k] = node->ne[k];
            }
            get_elem_strides(s0, ctx.src0_s);
            get_broadcast_strides(s1, node, ctx.src1_s);
            get_elem_strides(node, ctx.dst_s);
            if (!emit_step_from_selection(sel, ctx, node, can_tune_op, &ws, buffer_alignment,
                                          out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }
            *out_node_ws = ws;
            return true;
        }

        case GGML_OP_CLAMP: {
            const ggml_tensor * s0 = node->src[0];
            kernel_query        q;
            q.op        = GGML_OP_CLAMP;
            q.dtype_dst = GGML_TYPE_F32;
            q.dtype_src = { GGML_TYPE_F32 };
            q.variant   = "rank4";
            q.ne        = ne;
            kernel_selection sel = select_kernels(kernels, res, q);
            if (sel.chosen == nullptr) {
                return false;
            }
            iluvatar_step_ctx ctx;
            ctx.src0      = tensor_addr(s0);
            ctx.dst       = tensor_addr(node);
            ctx.nelements = ne;
            ctx.op_f32_0  = op_param_f32(node, 0);
            ctx.op_f32_1  = op_param_f32(node, 1);
            for (int k = 0; k < 4; ++k) {
                ctx.ne[k] = node->ne[k];
            }
            get_elem_strides(s0, ctx.src0_s);
            get_elem_strides(node, ctx.dst_s);
            if (!emit_step_from_selection(sel, ctx, node, can_tune_op, &ws, buffer_alignment,
                                          out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }
            *out_node_ws = ws;
            return true;
        }

        case GGML_OP_SUM_ROWS: {
            const ggml_tensor * s0    = node->src[0];
            const int64_t       nrows = ggml_nrows(s0);
            const int64_t       row_n = s0->ne[0];

            kernel_query q;
            q.op        = GGML_OP_SUM_ROWS;
            q.dtype_dst = GGML_TYPE_F32;
            q.dtype_src = { GGML_TYPE_F32 };
            q.k         = row_n;
            q.ne        = ggml_nelements(s0);
            q.variant   = row_n <= 64 ? "one_tile" : "multi_tile";
            kernel_selection sel = select_kernels(kernels, res, q);
            if (sel.chosen == nullptr && row_n <= 64) {
                q.variant = "multi_tile";
                sel       = select_kernels(kernels, res, q);
            }
            if (sel.chosen == nullptr) {
                return false;
            }

            const bool stage_in  = !ggml_is_contiguous(s0);
            const bool stage_out = !ggml_is_contiguous(node);

            uint64_t in_addr = tensor_addr(s0);
            bool     in_ws   = false;
            if (stage_in) {
                const size_t off = ws;
                ws = align_up(ws + static_cast<size_t>(ggml_nelements(s0)) * sizeof(float), buffer_alignment);
                int64_t s0_s[4], cs[4];
                get_elem_strides(s0, s0_s);
                make_contig_strides(s0->ne, cs);
                if (!emit_copy_step(kernels, res, node, GGML_TYPE_F32, tensor_addr(s0), false, s0_s,
                                    GGML_TYPE_F32, off, true, cs, s0->ne, false,
                                    &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
                in_addr = off;
                in_ws   = true;
            }

            uint64_t out_addr = tensor_addr(node);
            bool     out_ws   = false;
            if (stage_out) {
                out_addr = ws;
                out_ws   = true;
                ws       = align_up(ws + static_cast<size_t>(ne) * sizeof(float), buffer_alignment);
            }

            iluvatar_step_ctx ctx;
            ctx.src0       = in_addr;
            ctx.src0_is_ws = in_ws;
            ctx.dst        = out_addr;
            ctx.dst_is_ws  = out_ws;
            ctx.nrows      = nrows;
            ctx.ne[0]      = row_n;
            if (!emit_step_from_selection(sel, ctx, node, can_tune_op && !stage_in && !stage_out, &ws, buffer_alignment,
                                          out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }

            if (stage_out) {
                int64_t cs[4], ds[4];
                make_contig_strides(node->ne, cs);
                get_elem_strides(node, ds);
                if (!emit_copy_step(kernels, res, node, GGML_TYPE_F32, out_addr, true, cs,
                                    GGML_TYPE_F32, tensor_addr(node), false, ds, node->ne, false,
                                    &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
            }
            *out_node_ws = ws;
            return true;
        }

        case GGML_OP_ARGSORT: {
            const ggml_tensor * s0         = node->src[0];
            const int32_t       descending = node->op_params[0] == GGML_SORT_ORDER_DESC ? 1 : 0;
            const iluvatar_bound_kernel * bk = find_argsort_kernel(kernels, res, node->ne[0], descending, ne);
            if (bk == nullptr) {
                return false;
            }
            kernel_selection sel;
            sel.chosen = bk;
            sel.siblings.push_back(bk);

            const bool stage_in  = !ggml_is_contiguous(s0);
            const bool stage_out = !ggml_is_contiguous(node);

            uint64_t in_addr = tensor_addr(s0);
            bool     in_ws   = false;
            if (stage_in) {
                const size_t off = ws;
                ws = align_up(ws + static_cast<size_t>(ne) * sizeof(float), buffer_alignment);
                int64_t s0_s[4], cs[4];
                get_elem_strides(s0, s0_s);
                make_contig_strides(s0->ne, cs);
                if (!emit_copy_step(kernels, res, node, GGML_TYPE_F32, tensor_addr(s0), false, s0_s,
                                    GGML_TYPE_F32, off, true, cs, s0->ne, false,
                                    &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
                in_addr = off;
                in_ws   = true;
            }

            uint64_t out_addr = tensor_addr(node);
            bool     out_ws   = false;
            if (stage_out) {
                out_addr = ws;
                out_ws   = true;
                ws       = align_up(ws + static_cast<size_t>(ne) * sizeof(int32_t), buffer_alignment);
            }

            const size_t vals_off = ws;
            ws = align_up(ws + static_cast<size_t>(ne) * sizeof(float), buffer_alignment);

            iluvatar_step_ctx ctx;
            ctx.src0         = in_addr;
            ctx.src0_is_ws   = in_ws;
            ctx.ws_ptr       = vals_off;
            ctx.ws_ptr_is_ws = true;
            ctx.dst          = out_addr;
            ctx.dst_is_ws    = out_ws;
            ctx.nrows        = ggml_nrows(node);
            ctx.ne[0]        = node->ne[0];
            if (!emit_step_from_selection(sel, ctx, node, /*allow_runtime_tune=*/false, &ws, buffer_alignment,
                                          out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }

            if (stage_out) {
                int64_t cs[4], ds[4];
                make_contig_strides(node->ne, cs);
                get_elem_strides(node, ds);
                if (!emit_copy_step(kernels, res, node, GGML_TYPE_I32, out_addr, true, cs,
                                    GGML_TYPE_I32, tensor_addr(node), false, ds, node->ne, false,
                                    &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
            }
            *out_node_ws = ws;
            return true;
        }

        case GGML_OP_FILL: {
            kernel_query q;
            q.op        = GGML_OP_FILL;
            q.dtype_dst = node->type;
            q.dtype_src = { node->type };
            q.variant   = "rank4";
            q.ne        = ne;
            kernel_selection sel = select_kernels(kernels, res, q);
            if (sel.chosen == nullptr) {
                return false;
            }

            iluvatar_step_ctx ctx;
            ctx.src0      = tensor_addr(node);
            ctx.dst       = tensor_addr(node);
            ctx.nelements = ne;
            ctx.op_f32_0  = op_param_f32(node, 0);
            ctx.op_i32_0  = node->op_params[0];
            for (int k = 0; k < 4; ++k) {
                ctx.ne[k] = node->ne[k];
            }
            get_elem_strides(node, ctx.src0_s);
            get_elem_strides(node, ctx.dst_s);

            if (!emit_step_from_selection(sel, ctx, node, /*allow_runtime_tune=*/false, &ws, buffer_alignment,
                                          out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }
            *out_node_ws = ws;
            return true;
        }

        case GGML_OP_CPY:
        case GGML_OP_CONT:
        case GGML_OP_DUP: {
            const ggml_tensor * s0 = node->src[0];
            int64_t             s0_s[4], d_s[4];
            get_elem_strides(s0, s0_s);
            get_elem_strides(node, d_s);

            if (ggml_is_contiguous(s0) && ggml_is_contiguous(node)) {
                const int64_t flat_shape[4]   = { ne, 1, 1, 1 };
                const int64_t flat_strides[4] = { 1, ne, ne, ne };
                if (!emit_copy_step(kernels, res, node, s0->type, tensor_addr(s0), false, flat_strides,
                                    node->type, tensor_addr(node), false, flat_strides, flat_shape, true,
                                    &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
            } else if (ggml_are_same_shape(s0, node)) {
                if (!emit_copy_step(kernels, res, node, s0->type, tensor_addr(s0), false, s0_s,
                                    node->type, tensor_addr(node), false, d_s, node->ne, false,
                                    &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
            } else {
                // Non-contiguous reshape copy: pack s0 into contiguous workspace, then copy/cast to dst.
                const size_t  ws_off = ws;
                ws = align_up(ws + static_cast<size_t>(ne) * ggml_type_size(s0->type), buffer_alignment);
                int64_t s0_contig[4], d_contig[4];
                make_contig_strides(s0->ne, s0_contig);
                make_contig_strides(node->ne, d_contig);
                if (!emit_copy_step(kernels, res, node, s0->type, tensor_addr(s0), false, s0_s,
                                    s0->type, ws_off, true, s0_contig, s0->ne, false,
                                    &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
                if (!emit_copy_step(kernels, res, node, s0->type, ws_off, true, d_contig,
                                    node->type, tensor_addr(node), false, d_s, node->ne, ggml_is_contiguous(node),
                                    &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
            }
            *out_node_ws = ws;
            return true;
        }

        case GGML_OP_UNARY: {
            const ggml_tensor * s0 = node->src[0];
            kernel_query q;
            q.op        = GGML_OP_UNARY;
            q.dtype_dst = GGML_TYPE_F32;
            q.dtype_src = { GGML_TYPE_F32 };
            q.unary_op  = static_cast<int32_t>(ggml_get_unary_op(node));
            q.variant   = "rank4";
            q.ne        = ne;
            kernel_selection sel = select_kernels(kernels, res, q);
            if (sel.chosen == nullptr) {
                return false;
            }

            iluvatar_step_ctx ctx;
            ctx.src0      = tensor_addr(s0);
            ctx.dst       = tensor_addr(node);
            ctx.nelements = ne;
            for (int k = 0; k < 4; ++k) {
                ctx.ne[k] = node->ne[k];
            }
            get_elem_strides(s0, ctx.src0_s);
            get_elem_strides(node, ctx.dst_s);

            if (!emit_step_from_selection(sel, ctx, node, can_tune_op, &ws, buffer_alignment,
                                          out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }
            *out_node_ws = ws;
            return true;
        }

        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM: {
            const ggml_tensor * s0    = node->src[0];
            const int64_t       nrows = ggml_nrows(node);
            const float         eps   = op_param_f32(node, 0);

            kernel_query q;
            q.op        = node->op;
            q.dtype_dst = GGML_TYPE_F32;
            q.dtype_src = { GGML_TYPE_F32 };
            q.k         = node->ne[0];
            q.ne        = ne;
            kernel_selection sel = select_kernels(kernels, res, q);
            if (sel.chosen == nullptr) {
                return false;
            }

            const bool stage_in = (node->op == GGML_OP_NORM) ? !ggml_is_contiguous(s0) : !is_2d_row_flattenable(s0);
            const bool stage_out =
                (node->op == GGML_OP_NORM) ? !ggml_is_contiguous(node) : !is_2d_row_flattenable(node);

            uint64_t in_addr  = tensor_addr(s0);
            bool     in_ws    = false;
            int64_t  in_s[4];
            get_elem_strides(s0, in_s);

            if (stage_in) {
                const size_t off = ws;
                ws               = align_up(ws + static_cast<size_t>(ne) * sizeof(float), buffer_alignment);
                int64_t cs[4];
                make_contig_strides(node->ne, cs);
                if (!emit_copy_step(kernels, res, node, GGML_TYPE_F32, tensor_addr(s0), false, in_s,
                                    GGML_TYPE_F32, off, true, cs, node->ne, false,
                                    &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
                in_addr = off;
                in_ws   = true;
                for (int k = 0; k < 4; ++k) {
                    in_s[k] = cs[k];
                }
            }

            uint64_t out_addr = tensor_addr(node);
            bool     out_ws   = false;
            int64_t  out_s[4];
            get_elem_strides(node, out_s);
            if (stage_out) {
                const size_t off = ws;
                ws               = align_up(ws + static_cast<size_t>(ne) * sizeof(float), buffer_alignment);
                out_addr         = off;
                out_ws           = true;
                make_contig_strides(node->ne, out_s);
            }

            iluvatar_step_ctx ctx;
            ctx.src0       = in_addr;
            ctx.src0_is_ws = in_ws;
            ctx.dst        = out_addr;
            ctx.dst_is_ws  = out_ws;
            ctx.nrows      = nrows;
            ctx.ne[0]      = node->ne[0];
            ctx.op_f32_0   = eps;
            for (int k = 0; k < 4; ++k) {
                ctx.src0_s[k] = in_s[k];
                ctx.dst_s[k]  = out_s[k];
            }

            if (node->op == GGML_OP_RMS_NORM) {
                ctx.inv_rms_ptr   = ws;
                ctx.inv_rms_is_ws = true;
                ws                = align_up(ws + static_cast<size_t>(nrows) * sizeof(float), buffer_alignment);
            } else {
                ctx.ln_mean_ptr   = ws;
                ctx.ln_mean_is_ws = true;
                ws                = align_up(ws + static_cast<size_t>(nrows) * sizeof(float), buffer_alignment);
                ctx.ln_rstd_ptr   = ws;
                ctx.ln_rstd_is_ws = true;
                ws                = align_up(ws + static_cast<size_t>(nrows) * sizeof(float), buffer_alignment);
            }

            if (!emit_step_from_selection(sel, ctx, node, can_tune_op && !stage_in && !stage_out, &ws, buffer_alignment,
                                          out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }

            if (stage_out) {
                int64_t dst_real_s[4];
                get_elem_strides(node, dst_real_s);
                if (!emit_copy_step(kernels, res, node, GGML_TYPE_F32, out_addr, true, out_s,
                                    GGML_TYPE_F32, tensor_addr(node), false, dst_real_s, node->ne, false,
                                    &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
            }
            *out_node_ws = ws;
            return true;
        }

        case GGML_OP_GLU: {
            const ggml_tensor * s0      = node->src[0];
            const ggml_tensor * s1      = node->src[1];
            const int32_t       swapped = node->op_params[1];

            if (s1 == nullptr && swapped == 0 && is_2d_row_flattenable(s0) && is_2d_row_flattenable(node)) {
                kernel_query q;
                q.op        = GGML_OP_GLU;
                q.dtype_dst = GGML_TYPE_F32;
                q.dtype_src = { GGML_TYPE_F32 };
                q.glu_op    = static_cast<int32_t>(GGML_GLU_OP_SWIGLU);
                q.variant   = "single";
                q.ne        = ne;
                kernel_selection sel = select_kernels(kernels, res, q);
                if (sel.chosen != nullptr) {
                    iluvatar_step_ctx ctx;
                    ctx.src0   = tensor_addr(s0);
                    ctx.dst    = tensor_addr(node);
                    ctx.nrows  = ggml_nrows(node);
                    ctx.ne[0]  = node->ne[0];
                    get_elem_strides(s0, ctx.src0_s);
                    get_elem_strides(node, ctx.dst_s);
                    if (!emit_step_from_selection(sel, ctx, node, can_tune_op, &ws, buffer_alignment,
                                                  out_steps, out_args, out_meta, out_pending_tunes)) {
                        return false;
                    }
                    *out_node_ws = ws;
                    return true;
                }
            }

            if (s1 != nullptr && get_contig_elemwise_enabled() && ggml_is_contiguous(s0) &&
                ggml_is_contiguous(s1) && ggml_is_contiguous(node) && ne > 0 && ne <= INT32_MAX &&
                (tensor_addr(s0) & 15) == 0 && (tensor_addr(s1) & 15) == 0 && (tensor_addr(node) & 15) == 0) {
                kernel_query qf;
                qf.op        = GGML_OP_GLU;
                qf.dtype_dst = GGML_TYPE_F32;
                qf.dtype_src = { GGML_TYPE_F32, GGML_TYPE_F32 };
                qf.glu_op    = static_cast<int32_t>(GGML_GLU_OP_SWIGLU);
                qf.variant   = "split_flat";
                qf.ne        = ne;
                kernel_selection sel = select_kernels(kernels, res, qf);
                if (sel.chosen != nullptr) {
                    iluvatar_step_ctx ctx;
                    ctx.src0      = tensor_addr(s0);
                    ctx.src1      = tensor_addr(s1);
                    ctx.dst       = tensor_addr(node);
                    ctx.nelements = ne;
                    if (!emit_step_from_selection(sel, ctx, node, can_tune_op, &ws, buffer_alignment,
                                                  out_steps, out_args, out_meta, out_pending_tunes)) {
                        return false;
                    }
                    *out_node_ws = ws;
                    return true;
                }
            }

            // Split form (or single-concat with swapped=1 / arbitrary 4D strides) -> silu_and_mul_kernel
            kernel_query q;
            q.op        = GGML_OP_GLU;
            q.dtype_dst = GGML_TYPE_F32;
            q.dtype_src = { GGML_TYPE_F32, GGML_TYPE_F32 };
            q.glu_op    = static_cast<int32_t>(GGML_GLU_OP_SWIGLU);
            q.variant   = "split";
            q.ne        = ne;
            kernel_selection sel = select_kernels(kernels, res, q);
            if (sel.chosen == nullptr) {
                return false;
            }

            iluvatar_step_ctx ctx;
            ctx.dst       = tensor_addr(node);
            ctx.nelements = ne;
            for (int k = 0; k < 4; ++k) {
                ctx.ne[k] = node->ne[k];
            }
            get_elem_strides(node, ctx.dst_s);

            if (s1 != nullptr) {
                ctx.src0 = tensor_addr(s0);
                ctx.src1 = tensor_addr(s1);
                get_elem_strides(s0, ctx.src0_s);
                get_elem_strides(s1, ctx.src1_s);
            } else {
                const uint64_t half_bytes = static_cast<uint64_t>(node->ne[0]) * s0->nb[0];
                ctx.src0                  = tensor_addr(s0) + (swapped ? half_bytes : 0);
                ctx.src1                  = tensor_addr(s0) + (swapped ? 0 : half_bytes);
                get_elem_strides(s0, ctx.src0_s);
                get_elem_strides(s0, ctx.src1_s);
            }

            if (!emit_step_from_selection(sel, ctx, node, can_tune_op, &ws, buffer_alignment,
                                          out_steps, out_args, out_meta, out_pending_tunes)) {
                return false;
            }
            *out_node_ws = ws;
            return true;
        }

        case GGML_OP_SOFT_MAX: {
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

        case GGML_OP_GET_ROWS: {
            const ggml_tensor * s0 = node->src[0];
            const ggml_tensor * s1 = node->src[1];

            kernel_query q;
            q.op        = GGML_OP_GET_ROWS;
            q.dtype_dst = s0->type;
            q.dtype_src = { s0->type, s1->type };
            q.ne        = ne;
            kernel_selection sel = select_kernels(kernels, res, q);
            if (sel.chosen == nullptr) {
                return false;
            }

            const bool   need_cast = (s0->type != node->type);
            const size_t es_s0     = ggml_type_size(s0->type);
            uint64_t     g_dst     = tensor_addr(node);
            bool         g_dst_ws  = false;
            int64_t      g_dst_s[4];
            if (need_cast) {
                g_dst    = ws;
                g_dst_ws = true;
                ws       = align_up(ws + static_cast<size_t>(ne) * es_s0, buffer_alignment);
                make_contig_strides(node->ne, g_dst_s);
            } else {
                get_elem_strides(node, g_dst_s);
            }

            int64_t s0_s[4], s1_s[4];
            get_elem_strides(s0, s0_s);
            get_elem_strides(s1, s1_s);

            for (int64_t i3 = 0; i3 < node->ne[3]; ++i3) {
                for (int64_t i2 = 0; i2 < node->ne[2]; ++i2) {
                    const int64_t  s0_i2 = i2 % s0->ne[2];
                    const int64_t  s0_i3 = i3 % s0->ne[3];
                    const uint64_t s0_off =
                        static_cast<uint64_t>(s0_i2) * s0->nb[2] + static_cast<uint64_t>(s0_i3) * s0->nb[3];
                    const uint64_t s1_off =
                        static_cast<uint64_t>(i2) * s1->nb[1] + static_cast<uint64_t>(i3) * s1->nb[2];
                    const uint64_t d_off =
                        (static_cast<uint64_t>(i2) * static_cast<uint64_t>(g_dst_s[2]) +
                         static_cast<uint64_t>(i3) * static_cast<uint64_t>(g_dst_s[3])) *
                        es_s0;

                    iluvatar_step_ctx ctx;
                    ctx.src0       = tensor_addr(s0) + s0_off;
                    ctx.src1       = tensor_addr(s1) + s1_off;
                    ctx.dst        = g_dst + d_off;
                    ctx.dst_is_ws  = g_dst_ws;
                    ctx.src0_ne[0] = s0->ne[0];
                    ctx.src0_ne[1] = s0->ne[1];
                    ctx.src1_ne[0] = s1->ne[0];
                    ctx.src0_s[0]  = s0_s[0];
                    ctx.src0_s[1]  = s0_s[1];
                    ctx.src1_s[0]  = s1_s[0];
                    ctx.dst_s[0]   = g_dst_s[0];
                    ctx.dst_s[1]   = g_dst_s[1];
                    ctx.idx_len    = s1->ne[0];
                    ctx.idx_inner  = s0->ne[0];

                    const bool tune_here = can_tune_op && !need_cast && node->ne[2] == 1 && node->ne[3] == 1;
                    if (!emit_step_from_selection(sel, ctx, node, tune_here, &ws, buffer_alignment,
                                                  out_steps, out_args, out_meta, out_pending_tunes)) {
                        return false;
                    }
                }
            }

            if (need_cast) {
                int64_t d_real_s[4];
                get_elem_strides(node, d_real_s);
                if (!emit_copy_step(kernels, res, node, s0->type, g_dst, true, g_dst_s,
                                    node->type, tensor_addr(node), false, d_real_s, node->ne, ggml_is_contiguous(node),
                                    &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
            }
            *out_node_ws = ws;
            return true;
        }

        case GGML_OP_SET_ROWS: {
            const ggml_tensor * s0 = node->src[0];
            const ggml_tensor * s1 = node->src[1];

            kernel_query q;
            q.op        = GGML_OP_SET_ROWS;
            q.dtype_dst = node->type;
            q.dtype_src = { node->type, s1->type };
            q.ne        = ggml_nelements(s0);
            kernel_selection sel = select_kernels(kernels, res, q);
            if (sel.chosen == nullptr) {
                return false;
            }

            const bool   need_stage = !ggml_is_contiguous(s0) || s0->type != node->type;
            const size_t es_dst     = ggml_type_size(node->type);
            uint64_t     s_addr     = tensor_addr(s0);
            bool         s_is_ws    = false;
            int64_t      s_cs[4];
            make_contig_strides(s0->ne, s_cs);
            if (need_stage) {
                s_addr  = ws;
                s_is_ws = true;
                ws      = align_up(ws + static_cast<size_t>(ggml_nelements(s0)) * es_dst, buffer_alignment);
                int64_t s0_s[4];
                get_elem_strides(s0, s0_s);
                if (!emit_copy_step(kernels, res, node, s0->type, tensor_addr(s0), false, s0_s,
                                    node->type, s_addr, true, s_cs, s0->ne, ggml_is_contiguous(s0),
                                    &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
            }

            if (sel.chosen->spec.contract.variant == "index_put") {
                int64_t d_s[4], idx_s[4];
                get_elem_strides(node, d_s);
                get_elem_strides(s1, idx_s);
                const uint64_t slice_src_bytes = static_cast<uint64_t>(s0->ne[0] * s0->ne[1]) * es_dst;
                for (int64_t i3 = 0; i3 < node->ne[3]; ++i3) {
                    for (int64_t i2 = 0; i2 < node->ne[2]; ++i2) {
                        const int64_t  s1_i1  = i2 % s1->ne[1];
                        const int64_t  s1_i2  = i3 % s1->ne[2];
                        const uint64_t d_off  = static_cast<uint64_t>(i2) * node->nb[2] + static_cast<uint64_t>(i3) * node->nb[3];
                        const uint64_t s_off  = static_cast<uint64_t>(i3 * node->ne[2] + i2) * slice_src_bytes;
                        const uint64_t i_off  = static_cast<uint64_t>(s1_i1) * s1->nb[1] + static_cast<uint64_t>(s1_i2) * s1->nb[2];

                        iluvatar_step_ctx ctx;
                        ctx.dst          = tensor_addr(node) + d_off;
                        ctx.src0         = s_addr + s_off;
                        ctx.src0_is_ws   = s_is_ws;
                        ctx.src1         = tensor_addr(s1) + i_off;
                        ctx.idx_dim_size = node->ne[1];
                        ctx.idx_len      = s0->ne[1];
                        ctx.idx_inner    = node->ne[0];
                        ctx.dst_s[0]     = d_s[0];
                        ctx.dst_s[1]     = d_s[1];
                        ctx.src0_s[0]    = s_cs[0];
                        ctx.src0_s[1]    = s_cs[1];
                        ctx.src1_s[0]    = idx_s[0];
                        if (!emit_step_from_selection(sel, ctx, node, false, &ws, buffer_alignment,
                                                      out_steps, out_args, out_meta, out_pending_tunes)) {
                            return false;
                        }
                    }
                }
            } else if (s1->ne[1] == 1 && s1->ne[2] == 1) {
                // Single 1D index vector broadcast across all (ne2, ne3) -> 1 launch (all llama.cpp KV writes!)
                iluvatar_step_ctx ctx;
                ctx.dst          = tensor_addr(node);
                ctx.src0         = s_addr;
                ctx.src0_is_ws   = s_is_ws;
                ctx.src1         = tensor_addr(s1);
                ctx.idx_dim_size = node->ne[1];
                ctx.idx_len      = s0->ne[1];
                ctx.idx_inner    = node->ne[0];
                ctx.idx_outer    = node->ne[2] * node->ne[3];
                if (!emit_step_from_selection(sel, ctx, node, /*allow_runtime_tune=*/false, &ws, buffer_alignment,
                                              out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
            } else {
                const uint64_t slice_src_bytes = static_cast<uint64_t>(s0->ne[0] * s0->ne[1]) * es_dst;
                for (int64_t i3 = 0; i3 < node->ne[3]; ++i3) {
                    for (int64_t i2 = 0; i2 < node->ne[2]; ++i2) {
                        const int64_t  s1_i1  = i2 % s1->ne[1];
                        const int64_t  s1_i2  = i3 % s1->ne[2];
                        const uint64_t d_off  = static_cast<uint64_t>(i2) * node->nb[2] + static_cast<uint64_t>(i3) * node->nb[3];
                        const uint64_t s_off  = static_cast<uint64_t>(i3 * node->ne[2] + i2) * slice_src_bytes;
                        const uint64_t i_off  = static_cast<uint64_t>(s1_i1) * s1->nb[1] + static_cast<uint64_t>(s1_i2) * s1->nb[2];

                        iluvatar_step_ctx ctx;
                        ctx.dst          = tensor_addr(node) + d_off;
                        ctx.src0         = s_addr + s_off;
                        ctx.src0_is_ws   = s_is_ws;
                        ctx.src1         = tensor_addr(s1) + i_off;
                        ctx.idx_dim_size = node->ne[1];
                        ctx.idx_len      = s0->ne[1];
                        ctx.idx_inner    = node->ne[0];
                        ctx.idx_outer    = 1;
                        if (!emit_step_from_selection(sel, ctx, node, false, &ws, buffer_alignment,
                                                      out_steps, out_args, out_meta, out_pending_tunes)) {
                            return false;
                        }
                    }
                }
            }
            *out_node_ws = ws;
            return true;
        }

        case GGML_OP_CONCAT: {
            const ggml_tensor * s0  = node->src[0];
            const ggml_tensor * s1  = node->src[1];
            const int32_t       dim = node->op_params[0];

            int64_t inner = 1;
            for (int k = 0; k < dim; ++k) {
                inner *= node->ne[k];
            }
            int64_t outer = 1;
            for (int k = dim + 1; k < 4; ++k) {
                outer *= node->ne[k];
            }
            const int64_t out_row_stride = node->ne[dim] * inner;

            auto emit_part = [&](const ggml_tensor * part, int64_t out_base) -> bool {
                const int64_t L = part->ne[dim] * inner;
                if (L <= 0 || outer <= 0) {
                    return true;
                }
                const bool contig = ggml_is_contiguous(part);
                kernel_query  q;
                q.op        = GGML_OP_CONCAT;
                q.dtype_dst = node->type;
                q.dtype_src = { node->type, node->type };
                q.variant   = contig ? "copy" : "general";
                q.ne        = ne;
                kernel_selection sel = select_kernels(kernels, res, q);
                if (sel.chosen == nullptr) {
                    // Fallback when _iluvatar concatenate kernels are absent (e.g. FlagGems release/mr100-w4a16-r2):
                    // copy each input tensor directly into its slice of dst via FlagGems _copy_kernel.
                    int64_t ps[4], ds[4];
                    get_elem_strides(part, ps);
                    get_elem_strides(node, ds);
                    const uint64_t dst_slice =
                        tensor_addr(node) + static_cast<uint64_t>(out_base) * ggml_type_size(node->type);
                    const bool both_contig = (dim == 3) && contig;
                    return emit_copy_step(kernels, res, node, part->type, tensor_addr(part), false, ps,
                                          node->type, dst_slice, false, ds, part->ne, both_contig,
                                          &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes);
                }

                iluvatar_step_ctx ctx;
                ctx.src0               = tensor_addr(part);
                ctx.dst                = tensor_addr(node);
                ctx.cat_L              = L;
                ctx.cat_out_base       = out_base;
                ctx.cat_out_row_stride = out_row_stride;
                ctx.cat_outer          = outer;
                if (!contig) {
                    int64_t ps[4];
                    get_elem_strides(part, ps);
                    // Pad 4D ggml dims to MAXD=8 in C-order: [1, 1, 1, 1, ne3, ne2, ne1, ne0]
                    ctx.cat_s[4] = part->ne[3]; ctx.cat_k[4] = ps[3];
                    ctx.cat_s[5] = part->ne[2]; ctx.cat_k[5] = ps[2];
                    ctx.cat_s[6] = part->ne[1]; ctx.cat_k[6] = ps[1];
                    ctx.cat_s[7] = part->ne[0]; ctx.cat_k[7] = ps[0];
                }
                return emit_step_from_selection(sel, ctx, node, false, &ws, buffer_alignment,
                                                out_steps, out_args, out_meta, out_pending_tunes);
            };

            if (!emit_part(s0, 0) || !emit_part(s1, s0->ne[dim] * inner)) {
                return false;
            }
            *out_node_ws = ws;
            return true;
        }

        case GGML_OP_ROPE: {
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

        case GGML_OP_MUL_MAT: {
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

                const int64_t words_max_m = get_w4_words_max_m();
                int64_t       dst_s_words[4];
                get_elem_strides(node, dst_s_words);

                // Path 1: Q4_0 dense decode V2 FP16-VALU (M=1..4, zero F32<->F16 casts, no MoE align tables).
                if (w->type == GGML_TYPE_Q4_0 && words_max_m > 0 && use_w4_words_v2() &&
                    mul_mat_src1_cast_allowed(node, GGML_TYPE_F16) &&
                    N_x >= 1 && N_x <= 4 && N_x <= words_max_m && dst_s_words[0] == 1 && b2 == 1 && b3 == 1) {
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
                if (w->type == GGML_TYPE_Q4_0 && words_max_m > 0 && N_x <= words_max_m &&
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
                if (w->type == GGML_TYPE_Q4_0 && use_q4_dequant_prefill() && b2 == 1 && b3 == 1 &&
                    N_x >= get_q4_dequant_min_m() && q4_dequant_fits_ws(M_w, K)) {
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
            if (use_mv_ws() && b2 == 1 && b3 == 1 && (N_x == 1 || N_x == 2) &&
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

        case GGML_OP_MUL_MAT_ID: {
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
            const int64_t words_max_m = get_w4_words_max_m();
            if (w->type == GGML_TYPE_Q4_0 && words_max_m > 0 && n_tokens <= words_max_m) {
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

        case GGML_OP_FLASH_ATTN_EXT: {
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

                    const bool can_cache_sched = (plan_state != nullptr && get_plan_cache_reuse_enabled() && mask != nullptr);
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

        case GGML_OP_GATED_DELTA_NET: {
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

        case GGML_OP_SSM_CONV: {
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

        case GGML_OP_L2_NORM: {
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

        default:
            return false;
    }
}

bool iluvatar_plan_append_node(const std::vector<iluvatar_bound_kernel> & kernels,
                               iluvatar_runtime_resources * res, ggml_backend_buffer_type_t own_buft,
                               const ggml_tensor * node, size_t buffer_alignment,
                               std::vector<iluvatar_plan_step> & out_steps,
                               std::vector<iluvatar_launch_arg> & out_args,
                               std::vector<iluvatar_plan_step_meta> & out_meta,
                               std::vector<iluvatar_pending_tune> & out_pending_tunes, size_t * out_node_ws,
                               iluvatar_plan_build_state * plan_state) {
    const bool ok = iluvatar_plan_append_node_impl(kernels, res, own_buft, node, buffer_alignment,
                                                   out_steps, out_args, out_meta, out_pending_tunes,
                                                   out_node_ws, plan_state);
    if (ok && plan_state != nullptr) {
        invalidate_plan_state_on_write(plan_state, node);
    }
    return ok;
}
