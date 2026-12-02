#include "flagos-iluvatar-ops.h"

#include "core/flagos-core-backend.h"
#include "ggml-impl.h"

#include <algorithm>
#include <climits>
#include <cstring>

namespace {

constexpr uint64_t k_max_grid_x = 0x7fffffffULL;
constexpr uint64_t k_max_grid_y = 65535ULL;
constexpr uint64_t k_max_grid_z = 65535ULL;

size_t align_up(size_t value, size_t alignment, size_t min_alignment) {
    const size_t a = std::max(alignment, min_alignment);
    return ((value + a - 1) / a) * a;
}

void tensor_root_and_offset(const ggml_tensor * t, const ggml_tensor ** out_root, size_t * out_off) {
    size_t              off = 0;
    const ggml_tensor * cur = t;
    while (cur != nullptr && cur->view_src != nullptr) {
        off += cur->view_offs;
        cur = cur->view_src;
    }
    *out_root = cur;
    *out_off  = off;
}

bool has_any_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    const size_t na = ggml_nbytes(a);
    const size_t nb = ggml_nbytes(b);
    if (na == 0 || nb == 0) {
        return false;
    }

    const ggml_tensor * ra = nullptr;
    const ggml_tensor * rb = nullptr;
    size_t              oa = 0;
    size_t              ob = 0;
    tensor_root_and_offset(a, &ra, &oa);
    tensor_root_and_offset(b, &rb, &ob);
    if (ra != nullptr && ra == rb) {
        if (oa < ob + nb && ob < oa + na) {
            return true;
        }
    }

    if (a->data != nullptr && b->data != nullptr) {
        const uintptr_t pa = reinterpret_cast<uintptr_t>(a->data);
        const uintptr_t pb = reinterpret_cast<uintptr_t>(b->data);
        if (pa < pb + nb && pb < pa + na) {
            return true;
        }
    }
    return false;
}

bool has_partial_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    const size_t na = ggml_nbytes(a);
    const size_t nb = ggml_nbytes(b);
    if (na == 0 || nb == 0) {
        return false;
    }

    const ggml_tensor * ra = nullptr;
    const ggml_tensor * rb = nullptr;
    size_t              oa = 0;
    size_t              ob = 0;
    tensor_root_and_offset(a, &ra, &oa);
    tensor_root_and_offset(b, &rb, &ob);
    if (ra != nullptr && ra == rb && oa != ob) {
        if (oa < ob + nb && ob < oa + na) {
            return true;
        }
    }

    if (a->data != nullptr && b->data != nullptr && a->data != b->data) {
        const uintptr_t pa = reinterpret_cast<uintptr_t>(a->data);
        const uintptr_t pb = reinterpret_cast<uintptr_t>(b->data);
        if (pa < pb + nb && pb < pa + na) {
            return true;
        }
    }
    return false;
}

bool elem_strides_aligned(const ggml_tensor * t, bool require_unit_s0) {
    if (t == nullptr || ggml_is_quantized(t->type)) {
        return false;
    }
    const size_t es = ggml_type_size(t->type);
    if (es == 0) {
        return false;
    }
    if (require_unit_s0 && t->nb[0] != es) {
        return false;
    }
    return (t->nb[0] % es == 0) && (t->nb[1] % es == 0) && (t->nb[2] % es == 0) && (t->nb[3] % es == 0);
}

bool same_byte_strides(const ggml_tensor * a, const ggml_tensor * b) {
    return a->nb[0] == b->nb[0] && a->nb[1] == b->nb[1] && a->nb[2] == b->nb[2] && a->nb[3] == b->nb[3];
}

bool is_copy_family_op(enum ggml_op op) {
    return op == GGML_OP_CPY || op == GGML_OP_CONT || op == GGML_OP_DUP;
}

bool compute_grid(const iluvatar_manifest_launch & launch, const ggml_tensor * node, uint32_t * out_gx,
                  uint32_t * out_gy, uint32_t * out_gz) {
    uint64_t gx = 1;
    uint64_t gy = 1;
    uint64_t gz = 1;

    const ggml_tensor * shape_t = is_copy_family_op(node->op) && node->src[0] != nullptr ? node->src[0] : node;
    const int64_t       ne      = ggml_nelements(shape_t);
    const int64_t       nrows   = ggml_nrows(shape_t);
    const int64_t       ne0     = shape_t->ne[0];

    if (ne <= 0 || nrows <= 0 || ne0 <= 0) {
        return false;
    }

    switch (launch.grid_mode) {
        case iluvatar_grid_mode::flat_1d:
            gx = (static_cast<uint64_t>(ne) + launch.block_elems - 1) / launch.block_elems;
            gy = 1;
            gz = 1;
            break;
        case iluvatar_grid_mode::rows_1d:
            gx = static_cast<uint64_t>(nrows);
            gy = 1;
            gz = 1;
            break;
        case iluvatar_grid_mode::rows_2d:
            gx = static_cast<uint64_t>(nrows);
            gy = (static_cast<uint64_t>(ne0) + launch.block_elems - 1) / launch.block_elems;
            gz = 1;
            break;
        case iluvatar_grid_mode::flash_attn_3d:
            // Placeholder for Stage 2d
            return false;
    }

    if (gx == 0 || gy == 0 || gz == 0 || gx > k_max_grid_x || gy > k_max_grid_y || gz > k_max_grid_z) {
        return false;
    }
    *out_gx = static_cast<uint32_t>(gx);
    *out_gy = static_cast<uint32_t>(gy);
    *out_gz = static_cast<uint32_t>(gz);
    return true;
}

bool dims_fit_i32(const ggml_tensor * t) {
    if (t == nullptr) {
        return true;
    }
    return t->ne[0] > 0 && t->ne[0] <= INT32_MAX && t->ne[1] > 0 && t->ne[1] <= INT32_MAX && t->ne[2] > 0 &&
           t->ne[2] <= INT32_MAX && t->ne[3] > 0 && t->ne[3] <= INT32_MAX;
}

bool match_binary_f32(const iluvatar_bound_kernel & bk, const ggml_tensor * op, bool want_contig) {
    const iluvatar_manifest_kernel &   k = bk.spec;
    const iluvatar_manifest_contract & c = k.contract;
    if (k.op != op->op || c.dtype_dst != GGML_TYPE_F32 || c.dtype_src.size() != 2 ||
        c.dtype_src[0] != GGML_TYPE_F32 || c.dtype_src[1] != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * s0 = op->src[0];
    const ggml_tensor * s1 = op->src[1];
    if (s0 == nullptr || s1 == nullptr || op->type != GGML_TYPE_F32 || s0->type != GGML_TYPE_F32 ||
        s1->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(s0, op) || !ggml_can_repeat(s1, s0)) {
        return false;
    }
    if (!elem_strides_aligned(op, /*require_unit_s0=*/true) || !elem_strides_aligned(s0, /*require_unit_s0=*/true) ||
        !elem_strides_aligned(s1, /*require_unit_s0=*/false)) {
        return false;
    }
    if (has_partial_overlap(op, s0)) {
        return false;
    }
    if (ggml_are_same_shape(op, s1)) {
        if (has_partial_overlap(op, s1)) {
            return false;
        }
    } else if (has_any_overlap(op, s1)) {
        return false;
    }
    const int64_t ne = ggml_nelements(op);
    if (ne <= 0 || ne > c.max_ne || !dims_fit_i32(op) || !dims_fit_i32(s1)) {
        return false;
    }

    const bool is_contig_same =
        ggml_is_contiguous(op) && ggml_is_contiguous(s0) && ggml_is_contiguous(s1) && ggml_are_same_shape(s0, s1);
    if (want_contig) {
        if (!is_contig_same || !c.contiguous || !c.same_shape) {
            return false;
        }
    } else {
        if (c.contiguous && !is_contig_same) {
            return false;
        }
        if (c.same_shape && !ggml_are_same_shape(s0, s1)) {
            return false;
        }
    }

    uint32_t gx = 0, gy = 0, gz = 0;
    return compute_grid(k.launch, op, &gx, &gy, &gz);
}

bool match_rms_norm_f32(const iluvatar_bound_kernel & bk, const ggml_tensor * op) {
    const iluvatar_manifest_kernel &   k = bk.spec;
    const iluvatar_manifest_contract & c = k.contract;
    if (k.op != GGML_OP_RMS_NORM || c.dtype_dst != GGML_TYPE_F32 || c.dtype_src.size() != 1 ||
        c.dtype_src[0] != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * s0 = op->src[0];
    if (s0 == nullptr || op->type != GGML_TYPE_F32 || s0->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(s0, op) || !elem_strides_aligned(op, true) || !elem_strides_aligned(s0, true)) {
        return false;
    }
    if (has_partial_overlap(op, s0)) {
        return false;
    }
    float eps = 0.0f;
    std::memcpy(&eps, op->op_params, sizeof(float));
    if (!(eps >= 0.0f)) {
        return false;
    }
    const int64_t ne = ggml_nelements(op);
    if (ne <= 0 || ne > c.max_ne || !dims_fit_i32(op)) {
        return false;
    }
    uint32_t gx = 0, gy = 0, gz = 0;
    return compute_grid(k.launch, op, &gx, &gy, &gz);
}

bool match_glu_f32(const iluvatar_bound_kernel & bk, const ggml_tensor * op) {
    const iluvatar_manifest_kernel &   k = bk.spec;
    const iluvatar_manifest_contract & c = k.contract;
    if (k.op != GGML_OP_GLU || c.dtype_dst != GGML_TYPE_F32) {
        return false;
    }
    if (c.glu_op >= 0 && static_cast<int32_t>(ggml_get_glu_op(op)) != c.glu_op) {
        return false;
    }
    if (ggml_get_glu_op(op) != GGML_GLU_OP_SWIGLU) {
        return false;
    }
    const ggml_tensor * s0 = op->src[0];
    const ggml_tensor * s1 = op->src[1];
    if (s0 == nullptr || op->type != GGML_TYPE_F32 || s0->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous_1(s0) || !ggml_is_contiguous_1(op) || !elem_strides_aligned(s0, true) ||
        !elem_strides_aligned(op, true)) {
        return false;
    }
    if (s1 != nullptr) {
        if (c.dtype_src.size() != 2 || c.dtype_src[0] != GGML_TYPE_F32 || c.dtype_src[1] != GGML_TYPE_F32) {
            return false;
        }
        if (s1->type != GGML_TYPE_F32 || !ggml_is_contiguous_1(s1) || !elem_strides_aligned(s1, true) ||
            !ggml_are_same_shape(s0, s1) || !ggml_are_same_shape(s0, op)) {
            return false;
        }
        if (has_partial_overlap(op, s0) || has_partial_overlap(op, s1)) {
            return false;
        }
    } else {
        if (c.dtype_src.size() != 1 || c.dtype_src[0] != GGML_TYPE_F32) {
            return false;
        }
        if ((s0->ne[0] % 2) != 0 || op->ne[0] != s0->ne[0] / 2 || ggml_nrows(op) != ggml_nrows(s0)) {
            return false;
        }
        if (has_any_overlap(op, s0)) {
            return false;
        }
    }
    const int64_t ne = ggml_nelements(op);
    if (ne <= 0 || ne > c.max_ne || !dims_fit_i32(op)) {
        return false;
    }
    uint32_t gx = 0, gy = 0, gz = 0;
    return compute_grid(k.launch, op, &gx, &gy, &gz);
}

bool match_scale_f32(const iluvatar_bound_kernel & bk, const ggml_tensor * op) {
    const iluvatar_manifest_kernel &   k = bk.spec;
    const iluvatar_manifest_contract & c = k.contract;
    if (k.op != GGML_OP_SCALE || c.dtype_dst != GGML_TYPE_F32 || c.dtype_src.size() != 1 ||
        c.dtype_src[0] != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * s0 = op->src[0];
    if (s0 == nullptr || op->type != GGML_TYPE_F32 || s0->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(s0, op) || !elem_strides_aligned(op, true) || !elem_strides_aligned(s0, true)) {
        return false;
    }
    if (has_partial_overlap(op, s0)) {
        return false;
    }
    if (c.require_zero_bias) {
        float bias = 0.0f;
        std::memcpy(&bias, reinterpret_cast<const float *>(op->op_params) + 1, sizeof(float));
        if (bias != 0.0f) {
            return false;
        }
    }
    const int64_t ne = ggml_nelements(op);
    if (ne <= 0 || ne > c.max_ne || !dims_fit_i32(op)) {
        return false;
    }
    uint32_t gx = 0, gy = 0, gz = 0;
    return compute_grid(k.launch, op, &gx, &gy, &gz);
}

bool match_fill_f32(const iluvatar_bound_kernel & bk, const ggml_tensor * op) {
    const iluvatar_manifest_kernel &   k = bk.spec;
    const iluvatar_manifest_contract & c = k.contract;
    if (k.op != GGML_OP_FILL || c.dtype_dst != GGML_TYPE_F32 || c.dtype_src.size() != 1 ||
        c.dtype_src[0] != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * s0 = op->src[0];
    if (s0 == nullptr || op->type != GGML_TYPE_F32 || s0->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(s0, op) || !elem_strides_aligned(op, true)) {
        return false;
    }
    const int64_t ne = ggml_nelements(op);
    if (ne <= 0 || ne > c.max_ne || !dims_fit_i32(op)) {
        return false;
    }
    uint32_t gx = 0, gy = 0, gz = 0;
    return compute_grid(k.launch, op, &gx, &gy, &gz);
}

bool match_copy_family(const iluvatar_bound_kernel & bk, const ggml_tensor * op) {
    const iluvatar_manifest_kernel &   k = bk.spec;
    const iluvatar_manifest_contract & c = k.contract;
    if (k.op != GGML_OP_CPY && k.op != op->op) {
        return false;
    }
    const ggml_tensor * s0 = op->src[0];
    if (s0 == nullptr || c.dtype_src.size() != 1) {
        return false;
    }
    if (op->op == GGML_OP_DUP && op->view_src != nullptr) {
        return false;
    }
    if (s0->type != c.dtype_src[0] || op->type != c.dtype_dst) {
        return false;
    }
    if (!elem_strides_aligned(s0, /*require_unit_s0=*/false)) {
        return false;
    }
    const bool dst_contig = ggml_is_contiguous(op) && ggml_nelements(s0) == ggml_nelements(op);
    const bool dst_rows   = ggml_are_same_shape(s0, op) && elem_strides_aligned(op, /*require_unit_s0=*/true);
    if (!dst_contig && !dst_rows) {
        return false;
    }
    if (has_any_overlap(op, s0)) {
        const bool trivial_self =
            op->data == s0->data && op->type == s0->type && ggml_are_same_shape(s0, op) && same_byte_strides(s0, op);
        if (!trivial_self) {
            return false;
        }
    }
    const int64_t ne = ggml_nelements(s0);
    if (ne <= 0 || ne > c.max_ne || !dims_fit_i32(s0)) {
        return false;
    }
    uint32_t gx = 0, gy = 0, gz = 0;
    return compute_grid(k.launch, op, &gx, &gy, &gz);
}

bool pack_int_arg(const iluvatar_manifest_arg & ma, int64_t val, iluvatar_launch_arg * out) {
    if (ma.kind == ILUVATAR_ARG_I64) {
        out->v.i64 = val;
        return true;
    }
    if (ma.kind == ILUVATAR_ARG_I32) {
        if (val < INT32_MIN || val > INT32_MAX) {
            return false;
        }
        out->v.i32 = static_cast<int32_t>(val);
        return true;
    }
    return false;
}

int64_t elem_stride(const ggml_tensor * t, int dim) {
    const size_t es = ggml_type_size(t->type);
    return static_cast<int64_t>(t->nb[dim] / es);
}

}  // namespace

const iluvatar_bound_kernel * iluvatar_find_bound_kernel(const std::vector<iluvatar_bound_kernel> & kernels,
                                                         ggml_backend_buffer_type_t                 own_buft,
                                                         const ggml_tensor *                        op) {
    if (op == nullptr) {
        return nullptr;
    }
    if (!flagos_core_buffer_usable(op, own_buft, /*accepts_host_buffers=*/false)) {
        return nullptr;
    }
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (op->src[i] != nullptr && !flagos_core_buffer_usable(op->src[i], own_buft, /*accepts_host_buffers=*/false)) {
            return nullptr;
        }
    }

    switch (op->op) {
        case GGML_OP_ADD:
        case GGML_OP_MUL:
            for (const iluvatar_bound_kernel & bk : kernels) {
                if (match_binary_f32(bk, op, /*want_contig=*/true)) {
                    return &bk;
                }
            }
            for (const iluvatar_bound_kernel & bk : kernels) {
                if (match_binary_f32(bk, op, /*want_contig=*/false)) {
                    return &bk;
                }
            }
            return nullptr;
        case GGML_OP_RMS_NORM:
            for (const iluvatar_bound_kernel & bk : kernels) {
                if (match_rms_norm_f32(bk, op)) {
                    return &bk;
                }
            }
            return nullptr;
        case GGML_OP_GLU:
            for (const iluvatar_bound_kernel & bk : kernels) {
                if (match_glu_f32(bk, op)) {
                    return &bk;
                }
            }
            return nullptr;
        case GGML_OP_SCALE:
            for (const iluvatar_bound_kernel & bk : kernels) {
                if (match_scale_f32(bk, op)) {
                    return &bk;
                }
            }
            return nullptr;
        case GGML_OP_FILL:
            for (const iluvatar_bound_kernel & bk : kernels) {
                if (match_fill_f32(bk, op)) {
                    return &bk;
                }
            }
            return nullptr;
        case GGML_OP_CPY:
        case GGML_OP_CONT:
        case GGML_OP_DUP:
            for (const iluvatar_bound_kernel & bk : kernels) {
                if (match_copy_family(bk, op)) {
                    return &bk;
                }
            }
            return nullptr;
        default:
            return nullptr;
    }
}

bool iluvatar_build_launch_step(const iluvatar_bound_kernel * bk, const ggml_tensor * node, size_t buffer_alignment,
                                std::vector<iluvatar_launch_arg> & out_args, iluvatar_launch_desc * out_desc,
                                iluvatar_plan_step_meta * out_meta, size_t * out_step_ws) {
    if (bk == nullptr || node == nullptr || out_desc == nullptr || out_meta == nullptr || out_step_ws == nullptr) {
        return false;
    }

    const iluvatar_manifest_kernel & k  = bk->spec;
    uint32_t                         gx = 0, gy = 0, gz = 0;
    if (!compute_grid(k.launch, node, &gx, &gy, &gz)) {
        return false;
    }

    iluvatar_plan_step_meta meta = {};
    meta.node                    = node;
    meta.bound                   = bk;
    meta.arg_offset              = out_args.size();
    meta.n_args                  = static_cast<uint32_t>(k.args.size());

    const uint64_t total_ctas = static_cast<uint64_t>(gx) * static_cast<uint64_t>(gy) * static_cast<uint64_t>(gz) *
                                static_cast<uint64_t>(k.launch.num_ctas);
    size_t step_ws = 0;
    if (k.launch.global_scratch_bytes > 0) {
        meta.global_scratch_off = 0;
        step_ws                 = static_cast<size_t>(total_ctas) * k.launch.global_scratch_bytes;
    }
    if (k.launch.profile_scratch_bytes > 0) {
        meta.profile_scratch_off = align_up(step_ws, k.launch.profile_scratch_align, buffer_alignment);
        step_ws = meta.profile_scratch_off + static_cast<size_t>(total_ctas) * k.launch.profile_scratch_bytes;
    }

    const bool          is_copy_op = is_copy_family_op(node->op);
    const ggml_tensor * shape_t    = is_copy_op && node->src[0] != nullptr ? node->src[0] : node;
    const ggml_tensor * s0         = node->src[0];
    const ggml_tensor * s1         = node->src[1];
    const ggml_tensor * s2         = node->src[2];
    const ggml_tensor * s3         = node->src[3];

    // Effective dst strides: for contiguous reshaped CPY/CONT/DUP, pack rows sequentially matching src0's shape.
    const bool    use_synth_dst_strides = is_copy_op && ggml_is_contiguous(node);
    const int64_t eff_dst_s0            = use_synth_dst_strides ? 1 : elem_stride(node, 0);
    const int64_t eff_dst_s1            = use_synth_dst_strides ? shape_t->ne[0] : elem_stride(node, 1);
    const int64_t eff_dst_s2            = use_synth_dst_strides ? eff_dst_s1 * shape_t->ne[1] : elem_stride(node, 2);
    const int64_t eff_dst_s3            = use_synth_dst_strides ? eff_dst_s2 * shape_t->ne[2] : elem_stride(node, 3);

    for (size_t ai = 0; ai < k.args.size(); ++ai) {
        const iluvatar_manifest_arg & ma  = k.args[ai];
        iluvatar_launch_arg           arg = {};
        arg.kind                          = ma.kind;

        auto need_ptr = [&](const ggml_tensor * t, bool optional) -> bool {
            if (t == nullptr) {
                if (!optional) {
                    return false;
                }
                arg.v.ptr_addr = 0;
                return true;
            }
            arg.v.ptr_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(t->data));
            return true;
        };

        bool ok = true;
        switch (ma.role) {
            case iluvatar_arg_role::src0: ok = need_ptr(s0, false); break;
            case iluvatar_arg_role::src1: ok = need_ptr(s1, true); break;
            case iluvatar_arg_role::src2: ok = need_ptr(s2, true); break;
            case iluvatar_arg_role::src3: ok = need_ptr(s3, true); break;
            case iluvatar_arg_role::dst:  ok = need_ptr(node, false); break;

            case iluvatar_arg_role::nelements: ok = pack_int_arg(ma, ggml_nelements(shape_t), &arg); break;
            case iluvatar_arg_role::nrows:     ok = pack_int_arg(ma, ggml_nrows(shape_t), &arg); break;
            case iluvatar_arg_role::ne0:       ok = pack_int_arg(ma, shape_t->ne[0], &arg); break;
            case iluvatar_arg_role::ne1:       ok = pack_int_arg(ma, shape_t->ne[1], &arg); break;
            case iluvatar_arg_role::ne2:       ok = pack_int_arg(ma, shape_t->ne[2], &arg); break;
            case iluvatar_arg_role::ne3:       ok = pack_int_arg(ma, shape_t->ne[3], &arg); break;

            case iluvatar_arg_role::src0_ne0: ok = s0 != nullptr && pack_int_arg(ma, s0->ne[0], &arg); break;
            case iluvatar_arg_role::src0_ne1: ok = s0 != nullptr && pack_int_arg(ma, s0->ne[1], &arg); break;
            case iluvatar_arg_role::src0_ne2: ok = s0 != nullptr && pack_int_arg(ma, s0->ne[2], &arg); break;
            case iluvatar_arg_role::src0_ne3: ok = s0 != nullptr && pack_int_arg(ma, s0->ne[3], &arg); break;

            case iluvatar_arg_role::src1_ne0: ok = s1 != nullptr && pack_int_arg(ma, s1->ne[0], &arg); break;
            case iluvatar_arg_role::src1_ne1: ok = s1 != nullptr && pack_int_arg(ma, s1->ne[1], &arg); break;
            case iluvatar_arg_role::src1_ne2: ok = s1 != nullptr && pack_int_arg(ma, s1->ne[2], &arg); break;
            case iluvatar_arg_role::src1_ne3: ok = s1 != nullptr && pack_int_arg(ma, s1->ne[3], &arg); break;

            case iluvatar_arg_role::src2_ne0: ok = pack_int_arg(ma, s2 != nullptr ? s2->ne[0] : 0, &arg); break;
            case iluvatar_arg_role::src2_ne1: ok = pack_int_arg(ma, s2 != nullptr ? s2->ne[1] : 0, &arg); break;
            case iluvatar_arg_role::src2_ne2: ok = pack_int_arg(ma, s2 != nullptr ? s2->ne[2] : 0, &arg); break;
            case iluvatar_arg_role::src2_ne3: ok = pack_int_arg(ma, s2 != nullptr ? s2->ne[3] : 0, &arg); break;

            case iluvatar_arg_role::dst_s0: ok = pack_int_arg(ma, eff_dst_s0, &arg); break;
            case iluvatar_arg_role::dst_s1: ok = pack_int_arg(ma, eff_dst_s1, &arg); break;
            case iluvatar_arg_role::dst_s2: ok = pack_int_arg(ma, eff_dst_s2, &arg); break;
            case iluvatar_arg_role::dst_s3: ok = pack_int_arg(ma, eff_dst_s3, &arg); break;

            case iluvatar_arg_role::src0_s0: ok = s0 != nullptr && pack_int_arg(ma, elem_stride(s0, 0), &arg); break;
            case iluvatar_arg_role::src0_s1: ok = s0 != nullptr && pack_int_arg(ma, elem_stride(s0, 1), &arg); break;
            case iluvatar_arg_role::src0_s2: ok = s0 != nullptr && pack_int_arg(ma, elem_stride(s0, 2), &arg); break;
            case iluvatar_arg_role::src0_s3: ok = s0 != nullptr && pack_int_arg(ma, elem_stride(s0, 3), &arg); break;

            case iluvatar_arg_role::src1_s0: ok = s1 != nullptr && pack_int_arg(ma, elem_stride(s1, 0), &arg); break;
            case iluvatar_arg_role::src1_s1: ok = s1 != nullptr && pack_int_arg(ma, elem_stride(s1, 1), &arg); break;
            case iluvatar_arg_role::src1_s2: ok = s1 != nullptr && pack_int_arg(ma, elem_stride(s1, 2), &arg); break;
            case iluvatar_arg_role::src1_s3: ok = s1 != nullptr && pack_int_arg(ma, elem_stride(s1, 3), &arg); break;

            case iluvatar_arg_role::src2_s0:
                ok = pack_int_arg(ma, s2 != nullptr ? elem_stride(s2, 0) : 0, &arg);
                break;
            case iluvatar_arg_role::src2_s1:
                ok = pack_int_arg(ma, s2 != nullptr ? elem_stride(s2, 1) : 0, &arg);
                break;
            case iluvatar_arg_role::src2_s2:
                ok = pack_int_arg(ma, s2 != nullptr ? elem_stride(s2, 2) : 0, &arg);
                break;
            case iluvatar_arg_role::src2_s3:
                ok = pack_int_arg(ma, s2 != nullptr ? elem_stride(s2, 3) : 0, &arg);
                break;

            case iluvatar_arg_role::src3_s0:
                ok = pack_int_arg(ma, s3 != nullptr ? elem_stride(s3, 0) : 0, &arg);
                break;
            case iluvatar_arg_role::src3_s1:
                ok = pack_int_arg(ma, s3 != nullptr ? elem_stride(s3, 1) : 0, &arg);
                break;
            case iluvatar_arg_role::src3_s2:
                ok = pack_int_arg(ma, s3 != nullptr ? elem_stride(s3, 2) : 0, &arg);
                break;
            case iluvatar_arg_role::src3_s3:
                ok = pack_int_arg(ma, s3 != nullptr ? elem_stride(s3, 3) : 0, &arg);
                break;

            case iluvatar_arg_role::op_param_f32_0:
                ok        = ma.kind == ILUVATAR_ARG_F32;
                arg.v.f32 = ggml_get_op_params_f32(node, 0);
                break;
            case iluvatar_arg_role::op_param_f32_1:
                ok        = ma.kind == ILUVATAR_ARG_F32;
                arg.v.f32 = ggml_get_op_params_f32(node, 1);
                break;
            case iluvatar_arg_role::op_param_f32_2:
                ok        = ma.kind == ILUVATAR_ARG_F32;
                arg.v.f32 = ggml_get_op_params_f32(node, 2);
                break;

            case iluvatar_arg_role::op_param_i32_0: ok = pack_int_arg(ma, ggml_get_op_params_i32(node, 0), &arg); break;
            case iluvatar_arg_role::op_param_i32_1: ok = pack_int_arg(ma, ggml_get_op_params_i32(node, 1), &arg); break;
            case iluvatar_arg_role::op_param_i32_2: ok = pack_int_arg(ma, ggml_get_op_params_i32(node, 2), &arg); break;
            case iluvatar_arg_role::op_param_i32_3: ok = pack_int_arg(ma, ggml_get_op_params_i32(node, 3), &arg); break;
            case iluvatar_arg_role::op_param_i32_4: ok = pack_int_arg(ma, ggml_get_op_params_i32(node, 4), &arg); break;
            case iluvatar_arg_role::op_param_i32_5: ok = pack_int_arg(ma, ggml_get_op_params_i32(node, 5), &arg); break;
            case iluvatar_arg_role::op_param_i32_6: ok = pack_int_arg(ma, ggml_get_op_params_i32(node, 6), &arg); break;
            case iluvatar_arg_role::op_param_i32_7: ok = pack_int_arg(ma, ggml_get_op_params_i32(node, 7), &arg); break;

            case iluvatar_arg_role::has_src1: ok = pack_int_arg(ma, s1 != nullptr ? 1 : 0, &arg); break;
            case iluvatar_arg_role::has_src2: ok = pack_int_arg(ma, s2 != nullptr ? 1 : 0, &arg); break;
            case iluvatar_arg_role::has_src3: ok = pack_int_arg(ma, s3 != nullptr ? 1 : 0, &arg); break;

            case iluvatar_arg_role::global_scratch:
                arg.v.ptr_addr          = 0;
                meta.global_scratch_idx = static_cast<int32_t>(ai);
                break;
            case iluvatar_arg_role::profile_scratch:
                arg.v.ptr_addr           = 0;
                meta.profile_scratch_idx = static_cast<int32_t>(ai);
                break;
        }
        if (!ok) {
            return false;
        }
        out_args.push_back(arg);
    }

    iluvatar_launch_desc desc = {};
    desc.kernel               = bk->kernel;
    desc.grid_x               = gx;
    desc.grid_y               = gy;
    desc.grid_z               = gz;
    desc.block_x              = k.launch.block_x;
    desc.block_y              = k.launch.block_y;
    desc.block_z              = k.launch.block_z;
    desc.shared_mem_bytes     = k.launch.shared_mem_bytes;
    desc.n_args               = meta.n_args;

    *out_desc    = desc;
    *out_meta    = meta;
    *out_step_ws = step_ws;
    return true;
}
