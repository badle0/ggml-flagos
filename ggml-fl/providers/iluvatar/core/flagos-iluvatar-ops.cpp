#include "flagos-iluvatar-ops-internal.h"
#include "core/flagos-core-diagnostics.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

namespace flagos_iluvatar_detail {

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
                                bool use_autotune_cache) {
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
    sel.res    = use_autotune_cache ? res : nullptr;
    const std::string & group = sel.chosen->spec.tune.group;
    if (!group.empty()) {
        for (const iluvatar_bound_kernel * bk : matched) {
            if (bk->spec.tune.group == group) {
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

            // MoE & W4A16/W8A16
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

            // Gated Delta Net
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

            // SSM_CONV
            case iluvatar_arg_role::conv_n:               ok = set_scalar_arg(&arg, ma.kind, ctx.conv_n, 0.0f); break;
            case iluvatar_arg_role::conv_in_w:            ok = set_scalar_arg(&arg, ma.kind, ctx.conv_in_w, 0.0f); break;
            case iluvatar_arg_role::conv_c:               ok = set_scalar_arg(&arg, ma.kind, ctx.conv_c, 0.0f); break;
            case iluvatar_arg_role::conv_out_w:           ok = set_scalar_arg(&arg, ma.kind, ctx.conv_out_w, 0.0f); break;

            // M-RoPE / IMRoPE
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

std::string make_ctx_stride_tag(const iluvatar_step_ctx & ctx) {
    uint64_t h   = 1469598103934665603ULL;
    auto     mix = [&](int64_t v) {
        h ^= static_cast<uint64_t>(v);
        h *= 1099511628211ULL;
    };
    for (int i = 0; i < 4; ++i) {
        mix(ctx.dst_s[i]);
        mix(ctx.src0_s[i]);
        mix(ctx.src1_s[i]);
        mix(ctx.src2_s[i]);
        mix(ctx.src3_s[i]);
        mix(ctx.gdn_bs[i]);
        mix(ctx.gdn_ss[i]);
    }
    mix(ctx.attn_op_sb);
    mix(ctx.attn_op_sh);
    mix(ctx.attn_op_ss);
    mix(ctx.attn_op_sd);
    mix(ctx.moe_b_scale_se);
    mix(ctx.moe_b_scale_sk);
    mix(ctx.moe_b_scale_sn);
    char buf[24];
    std::snprintf(buf, sizeof(buf), "s%016llx", static_cast<unsigned long long>(h));
    return std::string(buf);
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

    const iluvatar_bound_kernel * chosen     = sel.chosen;
    bool                          from_cache = false;
    std::string                   full_key;
    if (sel.siblings.size() > 1 && !sel.cache_key.empty()) {
        const std::string arch_tag =
            (sel.res != nullptr && !sel.res->cache_arch.empty()) ? sel.res->cache_arch : "unknown";
        const std::string btag =
            (sel.res != nullptr && !sel.res->cache_bundle_tag.empty()) ? sel.res->cache_bundle_tag : "nobundle";
        full_key = "v2|" + arch_tag + "|" + btag + "|" + sel.cache_key + "|" + make_ctx_stride_tag(ctx);
        if (sel.res != nullptr) {
            std::lock_guard<std::mutex> lock(sel.res->mu);
            auto                        it = sel.res->autotune_cache.find(full_key);
            if (it != sel.res->autotune_cache.end()) {
                for (const iluvatar_bound_kernel * sib : sel.siblings) {
                    if (sib->spec.id == it->second) {
                        chosen     = sib;
                        from_cache = true;
                        break;
                    }
                }
            }
        }
    }

    const size_t                 base_ws = *io_ws;
    iluvatar_tune_candidate_plan primary;
    size_t                       max_ws = base_ws;
    if (!build_candidate_plan(chosen, ctx, base_ws, buffer_alignment, &primary, &max_ws)) {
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
    meta.bound               = chosen;
    meta.label               = chosen->spec.id.c_str();
    meta.id_num              = chosen->id_num;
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
    if (allow_runtime_tune && !from_cache && sel.siblings.size() > 1 &&
        at_mode != iluvatar_autotune_mode::off) {
        iluvatar_pending_tune pt;
        pt.step_idx  = step_idx;
        pt.cache_key = full_key;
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
    if (both_contig && ptrs_aligned16 && ne > 0 && ne <= INT32_MAX) {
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

// Stage x in the target type when a cast or contiguous copy is needed. With plan state and
// contiguous input, shared MUL_MAT inputs can reuse a cached cast if the source address,
// source and destination types, and element count all match.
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
    const bool    can_cache  = (plan_state != nullptr && x_contig);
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

}  // namespace flagos_iluvatar_detail

using namespace flagos_iluvatar_detail;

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
    static std::string last_warned;
    if (last_warned != v) {
        last_warned = v;
        GGML_LOG_WARN("FlagOS Iluvatar: GGML_FLAGOS_AUTOTUNE=%s is not auto, on, or off; using auto\n", v);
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
        if (iss >> key >> kid && key.rfind("v2|", 0) == 0) {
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
    if (flagos_core_op_disabled(op->op, "FlagOS Iluvatar")) {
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
            const bool row_bcast = !contig_same &&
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
                if (ggml_is_contiguous(s0) && ggml_is_contiguous(s1) &&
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
            const bool row_bcast = !contig_same &&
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

            if (s1 != nullptr && ggml_is_contiguous(s0) &&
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

        case GGML_OP_SOFT_MAX:
            return plan_soft_max(kernels, res, node, buffer_alignment, ws, ne, can_tune_op, out_steps, out_args, out_meta, out_pending_tunes, out_node_ws, plan_state);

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

        case GGML_OP_ROPE:
            return plan_rope(kernels, res, node, buffer_alignment, ws, ne, can_tune_op, out_steps, out_args, out_meta, out_pending_tunes, out_node_ws, plan_state);

        case GGML_OP_MUL_MAT:
            return plan_mul_mat(kernels, res, node, buffer_alignment, ws, ne, can_tune_op, out_steps, out_args, out_meta, out_pending_tunes, out_node_ws, plan_state);

        case GGML_OP_MUL_MAT_ID:
            return plan_mul_mat_id(kernels, res, node, buffer_alignment, ws, ne, can_tune_op, out_steps, out_args, out_meta, out_pending_tunes, out_node_ws, plan_state);

        case GGML_OP_FLASH_ATTN_EXT:
            return plan_flash_attn(kernels, res, node, buffer_alignment, ws, ne, can_tune_op, out_steps, out_args, out_meta, out_pending_tunes, out_node_ws, plan_state);

        case GGML_OP_GATED_DELTA_NET:
            return plan_gated_delta_net(kernels, res, node, buffer_alignment, ws, ne, can_tune_op, out_steps, out_args, out_meta, out_pending_tunes, out_node_ws, plan_state);

        case GGML_OP_SSM_CONV:
            return plan_ssm_conv(kernels, res, node, buffer_alignment, ws, ne, can_tune_op, out_steps, out_args, out_meta, out_pending_tunes, out_node_ws, plan_state);

        case GGML_OP_L2_NORM:
            return plan_l2_norm(kernels, res, node, buffer_alignment, ws, ne, can_tune_op, out_steps, out_args, out_meta, out_pending_tunes, out_node_ws, plan_state);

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
