#include "flagos-iluvatar-ops.h"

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

kernel_selection select_kernels(const std::vector<iluvatar_bound_kernel> & kernels,
                                iluvatar_runtime_resources * res, const kernel_query & q) {
    kernel_selection                           sel;
    std::vector<const iluvatar_bound_kernel *> matched;
    for (const iluvatar_bound_kernel & bk : kernels) {
        if (matches_query(bk, q)) {
            matched.push_back(&bk);
        }
    }
    if (matched.empty()) {
        return sel;
    }

    auto rank_less = [](const iluvatar_bound_kernel * a, const iluvatar_bound_kernel * b) {
        if (a->spec.tune.is_default != b->spec.tune.is_default) {
            return a->spec.tune.is_default && !b->spec.tune.is_default;
        }
        const int64_t an = a->spec.tune.bench_ns >= 0 ? a->spec.tune.bench_ns : INT64_MAX;
        const int64_t bn = b->spec.tune.bench_ns >= 0 ? b->spec.tune.bench_ns : INT64_MAX;
        if (an != bn) {
            return an < bn;
        }
        return a->id_num < b->id_num;
    };
    std::sort(matched.begin(), matched.end(), rank_less);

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
            if (res != nullptr) {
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
                                              const kernel_query & q) {
    return select_kernels(kernels, nullptr, q).chosen;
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
    int64_t attn_op_sb    = 0;
    int64_t attn_op_sh    = 0;
    int64_t attn_op_ss    = 0;
    int64_t attn_op_sd    = 1;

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

// Helper: emit FlagGems _copy_kernel (rank4) or _flat_copy_kernel step.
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
    if (both_contig && src_dt == dst_dt) {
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

bool has_copy_kernel(const std::vector<iluvatar_bound_kernel> & kernels, enum ggml_type src_dt,
                     enum ggml_type dst_dt, int64_t ne) {
    kernel_query q;
    q.op        = GGML_OP_CPY;
    q.dtype_dst = dst_dt;
    q.dtype_src = { src_dt };
    q.variant   = "rank4";
    q.ne        = ne;
    return find_any_kernel(kernels, q) != nullptr;
}

void make_contig_strides(const int64_t shape[4], int64_t out[4]) {
    out[0] = 1;
    out[1] = shape[0];
    out[2] = shape[0] * shape[1];
    out[3] = shape[0] * shape[1] * shape[2];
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

bool supports_flash_attn(const std::vector<iluvatar_bound_kernel> & kernels, const ggml_tensor * op) {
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
            if (find_any_kernel(kernels, qd) != nullptr && find_any_kernel(kernels, qr) != nullptr) {
                return true;
            }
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
    qp.ne         = ggml_nelements(op);

    const iluvatar_bound_kernel * p_bk      = find_any_kernel(kernels, qp);
    bool                          is_log2e  = false;
    if (p_bk == nullptr) {
        qp.variant = "prefill_log2e";
        p_bk       = find_any_kernel(kernels, qp);
        is_log2e   = (p_bk != nullptr);
    }
    if (p_bk == nullptr) {
        return false;
    }
    if (q->type != k->type && !has_copy_kernel(kernels, q->type, k->type, ggml_nelements(q))) {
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
            if (find_any_kernel(kernels, qsc) == nullptr) {
                return false;
            }
        } else if (n_q > 1 && (n_q % static_cast<int64_t>(p_bk->spec.launch.tile_m) != 0)) {
            // Needs fill + copy to pad mask rows safely against _iluvatar _attn_fwd_inner mask load.
            kernel_query qf;
            qf.op        = GGML_OP_FILL;
            qf.dtype_dst = mask->type;
            qf.dtype_src = { mask->type };
            qf.variant   = "rank4";
            if (find_any_kernel(kernels, qf) == nullptr || !has_copy_kernel(kernels, mask->type, mask->type, ggml_nelements(mask))) {
                return false;
            }
        }
    }
    int64_t ks[4], vs[4];
    get_elem_strides(k, ks);
    get_elem_strides(v, vs);
    if ((ks[2] != vs[2] || ks[3] != vs[3]) && !has_copy_kernel(kernels, v->type, v->type, ggml_nelements(v))) {
        return false;
    }
    return true;
}

bool supports_mul_mat(const std::vector<iluvatar_bound_kernel> & kernels, const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    if (w == nullptr || x == nullptr || op->src[2] != nullptr || op->src[3] != nullptr || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (!is_dense_float_type(w->type) || !is_dense_float_type(x->type)) {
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
        return find_any_kernel(kernels, q) != nullptr;
    }

    if (b2 == 1 && b3 == 1 && N_x > 1) {
        if (x->type != w->type && !has_copy_kernel(kernels, x->type, w->type, ggml_nelements(x))) {
            return false;
        }
        // Check even_k fast path first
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
        const iluvatar_bound_kernel * bk_e = find_any_kernel(kernels, qe);
        if (bk_e != nullptr && (K % static_cast<int64_t>(bk_e->spec.launch.tile_k) == 0)) {
            return true;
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
        if (find_any_kernel(kernels, qg) == nullptr) {
            return false;
        }
        return w->type == GGML_TYPE_F32 || has_copy_kernel(kernels, w->type, GGML_TYPE_F32, ggml_nelements(op));
    }

    // Batched 3D/4D -> bmm_kernel
    if (x->type != w->type && !has_copy_kernel(kernels, x->type, w->type, ggml_nelements(x))) {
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
    return find_any_kernel(kernels, qb) != nullptr;
}

bool supports_rope(const std::vector<iluvatar_bound_kernel> & kernels, const ggml_tensor * op) {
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
    if ((mode & ~(GGML_ROPE_TYPE_NEOX)) != 0 || n_offs != 0) {
        return false;  // Fail-closed for MROPE / IMROPE / VISION / non-zero dim offset
    }
    if (n_dims <= 0 || n_dims > op->ne[0] || (n_dims & 1) != 0) {
        return false;
    }
    if (n_dims < op->ne[0] && !has_copy_kernel(kernels, src0->type, op->type, ggml_nelements(op))) {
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
            if (find_any_kernel(kernels, q) != nullptr) {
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

bool supports_soft_max(const std::vector<iluvatar_bound_kernel> & kernels, const ggml_tensor * op) {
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
        if (mask->type == GGML_TYPE_F16 && !has_copy_kernel(kernels, GGML_TYPE_F16, GGML_TYPE_F32, ggml_nelements(op))) {
            return false;
        }
        kernel_query qa;
        qa.op        = GGML_OP_ADD;
        qa.dtype_dst = GGML_TYPE_F32;
        qa.dtype_src = { GGML_TYPE_F32, GGML_TYPE_F32 };
        qa.variant   = "rank4";
        qa.ne        = ggml_nelements(op);
        if (find_any_kernel(kernels, qa) == nullptr) {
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
        if (find_any_kernel(kernels, qs) == nullptr) {
            return false;
        }
    }
    if ((!ggml_is_contiguous(src0) || !ggml_is_contiguous(op)) &&
        !has_copy_kernel(kernels, GGML_TYPE_F32, GGML_TYPE_F32, ggml_nelements(op))) {
        return false;
    }

    kernel_query q;
    q.op        = GGML_OP_SOFT_MAX;
    q.dtype_dst = GGML_TYPE_F32;
    q.dtype_src = { GGML_TYPE_F32 };
    q.k         = op->ne[0];
    q.ne        = ggml_nelements(op);
    return find_any_kernel(kernels, q) != nullptr;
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
        }
        if (res->zero_buf != nullptr) {
            res->table->buffer_free(res->zero_buf);
        }
    }
    res->rope_tables.clear();
    res->autotune_cache.clear();
    res->zero_buf  = nullptr;
    res->zero_addr = 0;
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

//
// Public iluvatar_supports_op (fail-closed)
//

bool iluvatar_supports_op(const std::vector<iluvatar_bound_kernel> & kernels,
                          ggml_backend_buffer_type_t own_buft, const ggml_tensor * op) {
    if (op == nullptr) {
        return false;
    }
    if (ggml_op_is_empty(op->op) || ggml_is_empty(op)) {
        return true;
    }
    if (is_op_disabled_by_env(op->op)) {
        return false;
    }
    if (!node_buffers_ok(own_buft, op)) {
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
                if (find_any_kernel(kernels, q) != nullptr) {
                    return true;
                }
            }
            q.variant = "rank4";
            return find_any_kernel(kernels, q) != nullptr;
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
                if (find_any_kernel(kernels, q) != nullptr) {
                    return true;
                }
            }
            q.variant = "rank4";
            return find_any_kernel(kernels, q) != nullptr;
        }

        case GGML_OP_FILL: {
            if ((op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16) || !elem_strides_valid(op)) {
                return false;
            }
            kernel_query q;
            q.op        = GGML_OP_FILL;
            q.dtype_dst = op->type;
            q.dtype_src = { op->type };
            q.variant   = "rank4";
            q.ne        = ne;
            return find_any_kernel(kernels, q) != nullptr;
        }

        case GGML_OP_CPY:
        case GGML_OP_CONT:
        case GGML_OP_DUP: {
            const ggml_tensor * s0 = op->src[0];
            if (s0 == nullptr || !is_dense_float_type(s0->type) || !is_dense_float_type(op->type) ||
                ggml_nelements(s0) != ne || !elem_strides_valid(s0) || !elem_strides_valid(op)) {
                return false;
            }
            if (!has_copy_kernel(kernels, s0->type, op->type, ne)) {
                return false;
            }
            if (!ggml_are_same_shape(s0, op) && (!ggml_is_contiguous(s0) || !ggml_is_contiguous(op))) {
                return has_copy_kernel(kernels, s0->type, s0->type, ne) &&
                       has_copy_kernel(kernels, op->type, op->type, ne);
            }
            return true;
        }

        case GGML_OP_UNARY: {
            const ggml_tensor * s0  = op->src[0];
            const ggml_unary_op uop = ggml_get_unary_op(op);
            // Upstream unmodified flag_gems/ops/softplus.py computes tl.log(1 + tl.exp(z)) rather
            // than log1p(exp(z)), losing mantissa precision for x <= -16 vs ggml's op_softplus.
            // Fail-closed SOFTPLUS to CPU so every supported op has 100% test-backend-ops parity.
            if (uop == GGML_UNARY_OP_SOFTPLUS) {
                return false;
            }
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
            return find_any_kernel(kernels, q) != nullptr;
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
            if (find_any_kernel(kernels, q) == nullptr) {
                return false;
            }
            const bool need_stage = (op->op == GGML_OP_NORM)
                                        ? (!ggml_is_contiguous(s0) || !ggml_is_contiguous(op))
                                        : (!is_2d_row_flattenable(s0) || !is_2d_row_flattenable(op));
            return !need_stage || has_copy_kernel(kernels, GGML_TYPE_F32, GGML_TYPE_F32, ne);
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
                kernel_query q;
                q.op        = GGML_OP_GLU;
                q.dtype_dst = GGML_TYPE_F32;
                q.dtype_src = { GGML_TYPE_F32, GGML_TYPE_F32 };
                q.glu_op    = static_cast<int32_t>(GGML_GLU_OP_SWIGLU);
                q.variant   = "split";
                q.ne        = ne;
                return find_any_kernel(kernels, q) != nullptr;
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
                if (find_any_kernel(kernels, q) != nullptr) {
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
            return find_any_kernel(kernels, qs) != nullptr;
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
            if (find_any_kernel(kernels, q) == nullptr) {
                return false;
            }
            return s0->type == op->type || has_copy_kernel(kernels, s0->type, op->type, ne);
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
            if (find_any_kernel(kernels, q) == nullptr) {
                return false;
            }
            const bool need_stage = !ggml_is_contiguous(s0) || s0->type != op->type;
            return !need_stage || has_copy_kernel(kernels, s0->type, op->type, ggml_nelements(s0));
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
                return find_any_kernel(kernels, q) != nullptr;
            };
            return check_part(s0) && check_part(s1);
        }

        case GGML_OP_ROPE:           return supports_rope(kernels, op);
        case GGML_OP_SOFT_MAX:       return supports_soft_max(kernels, op);
        case GGML_OP_MUL_MAT:        return supports_mul_mat(kernels, op);
        case GGML_OP_FLASH_ATTN_EXT: return supports_flash_attn(kernels, op);

        default:
            return false;
    }
}

//
// Public iluvatar_plan_append_node
//

bool iluvatar_plan_append_node(const std::vector<iluvatar_bound_kernel> & kernels,
                               iluvatar_runtime_resources * res, ggml_backend_buffer_type_t own_buft,
                               const ggml_tensor * node, size_t buffer_alignment,
                               std::vector<iluvatar_plan_step> & out_steps,
                               std::vector<iluvatar_launch_arg> & out_args,
                               std::vector<iluvatar_plan_step_meta> & out_meta,
                               std::vector<iluvatar_pending_tune> & out_pending_tunes, size_t * out_node_ws) {
    *out_node_ws = 0;
    if (!iluvatar_supports_op(kernels, own_buft, node)) {
        return false;
    }
    if (ggml_op_is_empty(node->op) || ggml_is_empty(node)) {
        return true;
    }

    size_t        ws           = 0;
    const int64_t ne           = ggml_nelements(node);
    const bool    can_tune_op  = !node_is_inplace(node);

    switch (node->op) {
        case GGML_OP_ADD:
        case GGML_OP_MUL: {
            const ggml_tensor * s0 = node->src[0];
            const ggml_tensor * s1 = node->src[1];
            const bool contig_same = ggml_is_contiguous(s0) && ggml_is_contiguous(s1) && ggml_is_contiguous(node) &&
                                     ggml_are_same_shape(s1, node);
            kernel_query q;
            q.op        = node->op;
            q.dtype_dst = node->type;
            q.dtype_src = { node->type, node->type };
            q.ne        = ne;
            q.variant   = contig_same ? ((node->op == GGML_OP_ADD) ? "rank1" : "contig") : "rank4";
            kernel_selection sel = select_kernels(kernels, res, q);
            if (sel.chosen == nullptr && contig_same) {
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
                const ggml_tensor * gate = swapped ? s1 : s0;
                const ggml_tensor * up   = swapped ? s0 : s1;
                ctx.src0                 = tensor_addr(gate);
                ctx.src1                 = tensor_addr(up);
                get_elem_strides(gate, ctx.src0_s);
                get_elem_strides(up, ctx.src1_s);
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
                    return false;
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

            uint64_t cos_addr = 0, sin_addr = 0;
            int64_t  cos_s = 0;
            if (!iluvatar_get_or_create_rope_table(res, node, &cos_addr, &sin_addr, &cos_s)) {
                return false;
            }

            // Partial RoPE: copy unrotated trailing dimensions first.
            if (n_dims < node->ne[0] && tensor_addr(s0) != tensor_addr(node)) {
                int64_t s0_s[4], d_s[4];
                get_elem_strides(s0, s0_s);
                get_elem_strides(node, d_s);
                if (!emit_copy_step(kernels, res, node, s0->type, tensor_addr(s0), false, s0_s,
                                    node->type, tensor_addr(node), false, d_s, node->ne,
                                    ggml_is_contiguous(s0) && ggml_is_contiguous(node),
                                    &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
            }

            int64_t s0_s[4], d_s[4], p_s[4];
            get_elem_strides(s0, s0_s);
            get_elem_strides(node, d_s);
            get_elem_strides(pos, p_s);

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

                    const uint64_t q_off  = static_cast<uint64_t>(i3) * s0->nb[3] + static_cast<uint64_t>(h_off) * s0->nb[1];
                    const uint64_t oq_off = static_cast<uint64_t>(i3) * node->nb[3] + static_cast<uint64_t>(h_off) * node->nb[1];

                    iluvatar_step_ctx ctx;
                    ctx.src0         = tensor_addr(s0) + q_off;
                    ctx.src1         = tensor_addr(pos);
                    ctx.dst          = tensor_addr(node) + oq_off;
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

            int64_t w_s[4], x_s[4], d_s[4];
            get_elem_strides(w, w_s);
            get_elem_strides(x, x_s);
            get_elem_strides(node, d_s);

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
            uint64_t x_addr  = tensor_addr(x);
            bool     x_is_ws = false;
            int64_t  x_eff_s[4];
            for (int k = 0; k < 4; ++k) {
                x_eff_s[k] = x_s[k];
            }
            if (x->type != w->type) {
                const size_t x_off = ws;
                ws                 = align_up(ws + static_cast<size_t>(ggml_nelements(x)) * ggml_type_size(w->type),
                                              buffer_alignment);
                make_contig_strides(x->ne, x_eff_s);
                if (!emit_copy_step(kernels, res, node, x->type, tensor_addr(x), false, x_s,
                                    w->type, x_off, true, x_eff_s, x->ne, ggml_is_contiguous(x),
                                    &ws, buffer_alignment, out_steps, out_args, out_meta, out_pending_tunes)) {
                    return false;
                }
                x_addr  = x_off;
                x_is_ws = true;
            }

            // Default Case B: 2D Prefill GEMM -> _iluvatar/ops/linear.py::linear_kernel
            if (b2 == 1 && b3 == 1 && N_x > 1) {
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
                kernel_selection sel = select_kernels(kernels, res, qe);
                // Ensure every sibling config in even_k group divides K; else use even_k=0 fallback.
                bool even_ok = (sel.chosen != nullptr);
                if (even_ok) {
                    for (const iluvatar_bound_kernel * sib : sel.siblings) {
                        if (K % static_cast<int64_t>(sib->spec.launch.tile_k) != 0) {
                            even_ok = false;
                            break;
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
            kernel_selection p_sel = select_kernels(kernels, res, qp);
            bool             is_log2e = false;
            if (p_sel.chosen == nullptr) {
                qp.variant = "prefill_log2e";
                p_sel      = select_kernels(kernels, res, qp);
                is_log2e   = (p_sel.chosen != nullptr);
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
            uint64_t mask_addr  = q_addr;
            bool     mask_is_ws = q_is_ws;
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

        default:
            return false;
    }
}
