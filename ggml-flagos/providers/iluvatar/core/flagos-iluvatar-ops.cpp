#include "flagos-iluvatar-ops.h"

#include "core/flagos-core-backend.h"
#include "ggml-impl.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>

namespace {

constexpr uint64_t k_max_grid_x         = 0x7fffffffULL;
constexpr uint64_t k_max_grid_y         = 65535ULL;
constexpr uint64_t k_max_grid_z         = 65535ULL;
constexpr size_t   k_mm_tile_ws_budget  = 32ULL * 1024ULL * 1024ULL;
constexpr size_t   k_mm_bcast_ws_budget = 256ULL * 1024ULL * 1024ULL;
constexpr uint64_t k_blas_step_id       = 0x80000000ULL;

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

bool uses_src0_shape(enum ggml_op op) {
    return is_copy_family_op(op) || op == GGML_OP_SET_ROWS;
}

bool compute_grid(const iluvatar_manifest_launch & launch, const ggml_tensor * node, uint32_t * out_gx,
                  uint32_t * out_gy, uint32_t * out_gz) {
    uint64_t gx = 1;
    uint64_t gy = 1;
    uint64_t gz = 1;

    const ggml_tensor * shape_t = uses_src0_shape(node->op) && node->src[0] != nullptr ? node->src[0] : node;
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
            if (node->src[0] == nullptr || node->src[0]->ne[1] <= 0 || node->src[0]->ne[2] <= 0 ||
                node->src[0]->ne[3] <= 0) {
                return false;
            }
            gx = (static_cast<uint64_t>(node->src[0]->ne[1]) + launch.block_elems - 1) / launch.block_elems;
            gy = static_cast<uint64_t>(node->src[0]->ne[2]);
            gz = static_cast<uint64_t>(node->src[0]->ne[3]);
            break;
        case iluvatar_grid_mode::gdn_3d:
            if (node->src[2] == nullptr || node->src[2]->ne[0] <= 0 || node->src[2]->ne[1] <= 0 ||
                node->src[2]->ne[3] <= 0) {
                return false;
            }
            gx = (static_cast<uint64_t>(node->src[2]->ne[0]) + launch.block_elems - 1) / launch.block_elems;
            gy = static_cast<uint64_t>(node->src[2]->ne[1]);
            gz = static_cast<uint64_t>(node->src[2]->ne[3]);
            break;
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
    if ((k.op != GGML_OP_RMS_NORM && k.op != GGML_OP_L2_NORM) || k.op != op->op || c.dtype_dst != GGML_TYPE_F32 ||
        c.dtype_src.size() != 1 || c.dtype_src[0] != GGML_TYPE_F32) {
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

bool match_get_rows(const iluvatar_bound_kernel & bk, const ggml_tensor * op) {
    const iluvatar_manifest_kernel &   k = bk.spec;
    const iluvatar_manifest_contract & c = k.contract;
    if (k.op != GGML_OP_GET_ROWS || c.dtype_dst != GGML_TYPE_F32 || c.dtype_src.size() != 2) {
        return false;
    }
    const ggml_tensor * s0 = op->src[0];
    const ggml_tensor * s1 = op->src[1];
    if (s0 == nullptr || s1 == nullptr || op->type != GGML_TYPE_F32 || s0->type != c.dtype_src[0] ||
        s1->type != c.dtype_src[1] || s1->type != GGML_TYPE_I32) {
        return false;
    }
    if (op->ne[0] != s0->ne[0] || s0->ne[2] != s1->ne[1] || s0->ne[3] != s1->ne[2] || s1->ne[3] != 1 ||
        ggml_nrows(op) != ggml_nelements(s1)) {
        return false;
    }
    if (!elem_strides_aligned(op, true) || !elem_strides_aligned(s1, false)) {
        return false;
    }
    if (ggml_is_quantized(s0->type)) {
        if (s0->nb[0] != ggml_type_size(s0->type) || (s0->ne[0] % ggml_blck_size(s0->type)) != 0) {
            return false;
        }
    } else if (!elem_strides_aligned(s0, true)) {
        return false;
    }
    if (has_any_overlap(op, s0) || has_any_overlap(op, s1)) {
        return false;
    }
    const int64_t ne = ggml_nelements(op);
    if (ne <= 0 || ne > c.max_ne || !dims_fit_i32(op) || !dims_fit_i32(s1)) {
        return false;
    }
    uint32_t gx = 0, gy = 0, gz = 0;
    return compute_grid(k.launch, op, &gx, &gy, &gz);
}

bool match_set_rows(const iluvatar_bound_kernel & bk, const ggml_tensor * op) {
    const iluvatar_manifest_kernel &   k = bk.spec;
    const iluvatar_manifest_contract & c = k.contract;
    if (k.op != GGML_OP_SET_ROWS || c.dtype_src.size() != 2) {
        return false;
    }
    const ggml_tensor * s0 = op->src[0];
    const ggml_tensor * s1 = op->src[1];
    if (s0 == nullptr || s1 == nullptr || op->type != c.dtype_dst || s0->type != c.dtype_src[0] ||
        s1->type != c.dtype_src[1]) {
        return false;
    }
    if (s1->type != GGML_TYPE_I64 && s1->type != GGML_TYPE_I32) {
        return false;
    }
    if (op->ne[0] != s0->ne[0] || op->ne[2] != s0->ne[2] || op->ne[3] != s0->ne[3] || s1->ne[0] != s0->ne[1] ||
        s1->ne[1] <= 0 || s1->ne[2] <= 0 || s1->ne[3] != 1 || (s0->ne[2] % s1->ne[1]) != 0 ||
        (s0->ne[3] % s1->ne[2]) != 0) {
        return false;
    }
    if (!elem_strides_aligned(op, true) || !elem_strides_aligned(s0, true) || !elem_strides_aligned(s1, false)) {
        return false;
    }
    if (has_any_overlap(op, s0) || has_any_overlap(op, s1)) {
        return false;
    }
    const int64_t ne = ggml_nelements(s0);
    if (ne <= 0 || ne > c.max_ne || !dims_fit_i32(s0) || !dims_fit_i32(s1)) {
        return false;
    }
    uint32_t gx = 0, gy = 0, gz = 0;
    return compute_grid(k.launch, op, &gx, &gy, &gz);
}

bool match_rope(const iluvatar_bound_kernel & bk, const ggml_tensor * op) {
    const iluvatar_manifest_kernel &   k = bk.spec;
    const iluvatar_manifest_contract & c = k.contract;
    if (k.op != GGML_OP_ROPE || c.dtype_src.size() < 2) {
        return false;
    }
    const ggml_tensor * s0 = op->src[0];
    const ggml_tensor * s1 = op->src[1];
    const ggml_tensor * s2 = op->src[2];
    if (s0 == nullptr || s1 == nullptr || op->type != c.dtype_dst || s0->type != c.dtype_src[0] ||
        s1->type != c.dtype_src[1] || s1->type != GGML_TYPE_I32) {
        return false;
    }
    if (op->type != s0->type || !ggml_are_same_shape(s0, op) || !elem_strides_aligned(op, true) ||
        !elem_strides_aligned(s0, true) || !ggml_is_contiguous(s1) || s1->ne[0] < s0->ne[2]) {
        return false;
    }
    const int32_t n_dims = ggml_get_op_params_i32(op, 1);
    const int32_t mode   = ggml_get_op_params_i32(op, 2);
    const int32_t n_offs = ggml_get_op_params_i32(op, 15);
    const bool    is_mrope = mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE;
    if (n_offs != 0 || (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX && !is_mrope)) {
        return false;
    }
    if (is_mrope) {
        if (s1->ne[0] < 4 * s0->ne[2]) {
            return false;
        }
        const int32_t sec0 = ggml_get_op_params_i32(op, 11);
        const int32_t sec1 = ggml_get_op_params_i32(op, 12);
        const int32_t sec2 = ggml_get_op_params_i32(op, 13);
        const int32_t sec3 = ggml_get_op_params_i32(op, 14);
        const int64_t sect_dims = static_cast<int64_t>(sec0) + sec1 + sec2 + sec3;
        if (sec0 < 0 || sec1 < 0 || sec2 < 0 || sec3 < 0 || (sec0 == 0 && sec1 == 0 && sec2 == 0) ||
            sect_dims <= 0 || sect_dims > s0->ne[0]) {
            return false;
        }
    }
    if (n_dims <= 0 || (n_dims % 2) != 0 || n_dims > s0->ne[0] || (s0->ne[0] % 2) != 0) {
        return false;
    }
    const float freq_base  = ggml_get_op_params_f32(op, 5);
    const float freq_scale = ggml_get_op_params_f32(op, 6);
    if (!(freq_base > 0.0f) || !(freq_scale > 0.0f)) {
        return false;
    }
    if (s2 != nullptr) {
        if (s2->type != GGML_TYPE_F32 || !ggml_is_contiguous(s2) || s2->ne[0] < n_dims / 2) {
            return false;
        }
    }
    if (has_partial_overlap(op, s0) || has_any_overlap(op, s1) || has_any_overlap(op, s2)) {
        return false;
    }
    const int64_t ne = ggml_nelements(op);
    if (ne <= 0 || ne > c.max_ne || !dims_fit_i32(op)) {
        return false;
    }
    uint32_t gx = 0, gy = 0, gz = 0;
    return compute_grid(k.launch, op, &gx, &gy, &gz);
}

bool match_soft_max(const iluvatar_bound_kernel & bk, const ggml_tensor * op) {
    const iluvatar_manifest_kernel &   k = bk.spec;
    const iluvatar_manifest_contract & c = k.contract;
    if (k.op != GGML_OP_SOFT_MAX || c.dtype_dst != GGML_TYPE_F32 || c.dtype_src.empty() ||
        c.dtype_src[0] != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * s0 = op->src[0];
    const ggml_tensor * s1 = op->src[1];
    const ggml_tensor * s2 = op->src[2];
    if (s0 == nullptr || op->type != GGML_TYPE_F32 || s0->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(op) || !ggml_are_same_shape(s0, op) || !elem_strides_aligned(s0, true)) {
        return false;
    }
    if (s1 != nullptr) {
        if (c.dtype_src.size() < 2 || s1->type != c.dtype_src[1]) {
            return false;
        }
        if ((s1->type != GGML_TYPE_F32 && s1->type != GGML_TYPE_F16) || !elem_strides_aligned(s1, true) ||
            s1->ne[0] < op->ne[0] || s1->ne[1] < op->ne[1] || s1->ne[2] <= 0 || s1->ne[3] <= 0 ||
            (op->ne[2] % s1->ne[2]) != 0 || (op->ne[3] % s1->ne[3]) != 0) {
            return false;
        }
    } else {
        // Without mask, use the F32-mask-capable kernel (dtype_src[1] == f32 or omitted).
        if (c.dtype_src.size() >= 2 && c.dtype_src[1] != GGML_TYPE_F32) {
            return false;
        }
    }
    if (s2 != nullptr) {
        if (s2->type != GGML_TYPE_F32 || !ggml_is_contiguous(s2) || s2->ne[0] != op->ne[2]) {
            return false;
        }
    }
    if (has_partial_overlap(op, s0) || has_any_overlap(op, s1) || has_any_overlap(op, s2)) {
        return false;
    }
    const int64_t ne = ggml_nelements(op);
    if (ne <= 0 || ne > c.max_ne || !dims_fit_i32(op) || !dims_fit_i32(s1)) {
        return false;
    }
    uint32_t gx = 0, gy = 0, gz = 0;
    return compute_grid(k.launch, op, &gx, &gy, &gz);
}

bool match_flash_attn_ext(const iluvatar_bound_kernel & bk, const ggml_tensor * op) {
    const iluvatar_manifest_kernel &   k = bk.spec;
    const iluvatar_manifest_contract & c = k.contract;
    if (k.op != GGML_OP_FLASH_ATTN_EXT || !c.variant.empty() || c.dtype_dst != GGML_TYPE_F32 ||
        c.dtype_src.size() < 3 || c.dtype_src[0] != GGML_TYPE_F32 || c.dtype_src[1] != GGML_TYPE_F16 ||
        c.dtype_src[2] != GGML_TYPE_F16 || c.head_dim <= 0) {
        return false;
    }
    if (op->src[5] != nullptr || op->src[6] != nullptr || op->src[7] != nullptr) {
        return false;
    }
    const ggml_tensor * q     = op->src[0];
    const ggml_tensor * kt    = op->src[1];
    const ggml_tensor * vt    = op->src[2];
    const ggml_tensor * mask  = op->src[3];
    const ggml_tensor * sinks = op->src[4];
    if (q == nullptr || kt == nullptr || vt == nullptr || op->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 ||
        kt->type != GGML_TYPE_F16 || vt->type != GGML_TYPE_F16) {
        return false;
    }
    if (q->ne[0] != c.head_dim || kt->ne[0] != c.head_dim || vt->ne[0] != c.head_dim || op->ne[0] != c.head_dim) {
        return false;
    }
    if (kt->ne[1] != vt->ne[1] || kt->ne[1] <= 0 || op->ne[1] != q->ne[2] || op->ne[2] != q->ne[1] ||
        op->ne[3] != q->ne[3] || kt->ne[2] <= 0 || kt->ne[3] <= 0 || vt->ne[2] <= 0 || vt->ne[3] <= 0 ||
        (q->ne[2] % kt->ne[2]) != 0 || (q->ne[3] % kt->ne[3]) != 0 || (q->ne[2] % vt->ne[2]) != 0 ||
        (q->ne[3] % vt->ne[3]) != 0) {
        return false;
    }
    if (!ggml_is_contiguous(op) || !elem_strides_aligned(q, true) || !elem_strides_aligned(kt, true) ||
        !elem_strides_aligned(vt, true)) {
        return false;
    }
    if (mask != nullptr) {
        if (mask->type != GGML_TYPE_F16 || !elem_strides_aligned(mask, true) || mask->ne[0] < kt->ne[1] ||
            mask->ne[1] < q->ne[1] || mask->ne[2] <= 0 || mask->ne[3] <= 0 || (q->ne[2] % mask->ne[2]) != 0 ||
            (q->ne[3] % mask->ne[3]) != 0) {
            return false;
        }
    }
    if (sinks != nullptr) {
        if (sinks->type != GGML_TYPE_F32 || !ggml_is_contiguous(sinks) || sinks->ne[0] != q->ne[2]) {
            return false;
        }
    }
    if (has_any_overlap(op, q) || has_any_overlap(op, kt) || has_any_overlap(op, vt) || has_any_overlap(op, mask) ||
        has_any_overlap(op, sinks)) {
        return false;
    }
    if (!dims_fit_i32(op) || !dims_fit_i32(q) || !dims_fit_i32(kt) || !dims_fit_i32(vt) || !dims_fit_i32(mask)) {
        return false;
    }
    uint32_t gx = 0, gy = 0, gz = 0;
    return compute_grid(k.launch, op, &gx, &gy, &gz);
}

bool match_unary_f32(const iluvatar_bound_kernel & bk, const ggml_tensor * op) {
    const iluvatar_manifest_kernel &   k = bk.spec;
    const iluvatar_manifest_contract & c = k.contract;
    if (k.op != GGML_OP_UNARY || c.dtype_dst != GGML_TYPE_F32 || c.dtype_src.size() != 1 ||
        c.dtype_src[0] != GGML_TYPE_F32) {
        return false;
    }
    const enum ggml_unary_op uop = ggml_get_unary_op(op);
    if (c.unary_op < 0 || static_cast<int32_t>(uop) != c.unary_op) {
        return false;
    }
    if (uop != GGML_UNARY_OP_SILU && uop != GGML_UNARY_OP_SIGMOID && uop != GGML_UNARY_OP_SOFTPLUS) {
        return false;
    }
    const ggml_tensor * s0 = op->src[0];
    if (s0 == nullptr || op->type != GGML_TYPE_F32 || s0->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(s0, op) || !elem_strides_aligned(op, true) || !elem_strides_aligned(s0, false)) {
        return false;
    }
    if (has_any_overlap(op, s0)) {
        const bool safe_inplace = op->data == s0->data && same_byte_strides(s0, op);
        if (!safe_inplace) {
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

bool match_concat(const iluvatar_bound_kernel & bk, const ggml_tensor * op) {
    const iluvatar_manifest_kernel &   k = bk.spec;
    const iluvatar_manifest_contract & c = k.contract;
    if (k.op != GGML_OP_CONCAT || c.dtype_src.size() != 2) {
        return false;
    }
    const ggml_tensor * s0 = op->src[0];
    const ggml_tensor * s1 = op->src[1];
    if (s0 == nullptr || s1 == nullptr || op->type != c.dtype_dst || s0->type != c.dtype_src[0] ||
        s1->type != c.dtype_src[1] || op->type != s0->type || op->type != s1->type) {
        return false;
    }
    if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16) {
        return false;
    }
    const int32_t dim = ggml_get_op_params_i32(op, 0);
    if (dim < 0 || dim > 3) {
        return false;
    }
    for (int d = 0; d < 4; ++d) {
        if (d == dim) {
            if (op->ne[d] != s0->ne[d] + s1->ne[d]) {
                return false;
            }
        } else {
            if (op->ne[d] != s0->ne[d] || op->ne[d] != s1->ne[d]) {
                return false;
            }
        }
    }
    if (!elem_strides_aligned(op, true) || !elem_strides_aligned(s0, false) || !elem_strides_aligned(s1, false)) {
        return false;
    }
    if (has_any_overlap(op, s0) || has_any_overlap(op, s1)) {
        return false;
    }
    const int64_t ne = ggml_nelements(op);
    if (ne <= 0 || ne > c.max_ne || !dims_fit_i32(op) || !dims_fit_i32(s0) || !dims_fit_i32(s1)) {
        return false;
    }
    uint32_t gx = 0, gy = 0, gz = 0;
    return compute_grid(k.launch, op, &gx, &gy, &gz);
}

bool match_ssm_conv_f32(const iluvatar_bound_kernel & bk, const ggml_tensor * op) {
    const iluvatar_manifest_kernel &   k = bk.spec;
    const iluvatar_manifest_contract & c = k.contract;
    if (k.op != GGML_OP_SSM_CONV || c.dtype_dst != GGML_TYPE_F32 || c.dtype_src.size() != 2 ||
        c.dtype_src[0] != GGML_TYPE_F32 || c.dtype_src[1] != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * s0 = op->src[0];  // [d_conv - 1 + n_t, d_inner, n_seqs, 1]
    const ggml_tensor * s1 = op->src[1];  // [d_conv, d_inner, 1, 1]
    if (s0 == nullptr || s1 == nullptr || op->src[2] != nullptr || op->type != GGML_TYPE_F32 ||
        s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t d_conv  = s1->ne[0];
    const int64_t d_inner = s0->ne[1];
    const int64_t n_t     = op->ne[1];
    const int64_t n_s     = op->ne[2];
    if (d_conv <= 0 || d_inner <= 0 || n_t <= 0 || n_s <= 0) {
        return false;
    }
    if (s1->ne[1] != d_inner || s1->ne[2] != 1 || s1->ne[3] != 1 || s0->ne[0] != d_conv - 1 + n_t ||
        s0->ne[2] != n_s || s0->ne[3] != 1 || op->ne[0] != d_inner || op->ne[3] != 1) {
        return false;
    }
    if (!elem_strides_aligned(op, true) || !elem_strides_aligned(s0, true) || !elem_strides_aligned(s1, true)) {
        return false;
    }
    if (has_any_overlap(op, s0) || has_any_overlap(op, s1)) {
        return false;
    }
    const int64_t ne = ggml_nelements(op);
    if (ne <= 0 || ne > c.max_ne || !dims_fit_i32(op) || !dims_fit_i32(s0) || !dims_fit_i32(s1)) {
        return false;
    }
    uint32_t gx = 0, gy = 0, gz = 0;
    return compute_grid(k.launch, op, &gx, &gy, &gz);
}

bool match_gated_delta_net_f32(const iluvatar_bound_kernel & bk, const ggml_tensor * op) {
    const iluvatar_manifest_kernel &   k = bk.spec;
    const iluvatar_manifest_contract & c = k.contract;
    if (k.op != GGML_OP_GATED_DELTA_NET || c.dtype_dst != GGML_TYPE_F32 || c.dtype_src.size() < 6) {
        return false;
    }
    const ggml_tensor * sq    = op->src[0];
    const ggml_tensor * sk    = op->src[1];
    const ggml_tensor * sv    = op->src[2];
    const ggml_tensor * sg    = op->src[3];
    const ggml_tensor * sbeta = op->src[4];
    const ggml_tensor * sst   = op->src[5];
    if (sq == nullptr || sk == nullptr || sv == nullptr || sg == nullptr || sbeta == nullptr || sst == nullptr) {
        return false;
    }
    if (op->type != GGML_TYPE_F32 || sq->type != GGML_TYPE_F32 || sk->type != GGML_TYPE_F32 ||
        sv->type != GGML_TYPE_F32 || sg->type != GGML_TYPE_F32 || sbeta->type != GGML_TYPE_F32 ||
        sst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t s_v      = sv->ne[0];
    const int64_t h_v      = sv->ne[1];
    const int64_t n_tokens = sv->ne[2];
    const int64_t n_seqs   = sv->ne[3];
    const int32_t k_snaps  = ggml_get_op_params_i32(op, 0);
    if (s_v <= 0 || s_v > 128 || h_v <= 0 || n_tokens <= 0 || n_seqs <= 0 || k_snaps < 1) {
        return false;
    }
    if (sq->ne[0] != s_v || sk->ne[0] != s_v || sq->ne[2] != n_tokens || sk->ne[2] != n_tokens ||
        sq->ne[1] <= 0 || sk->ne[1] <= 0 || (h_v % sq->ne[1]) != 0 || (h_v % sk->ne[1]) != 0 ||
        sq->ne[3] <= 0 || sk->ne[3] <= 0 || (n_seqs % sq->ne[3]) != 0 || (n_seqs % sk->ne[3]) != 0) {
        return false;
    }
    if ((sg->ne[0] != 1 && sg->ne[0] != s_v) || sg->ne[1] != h_v || sg->ne[2] != n_tokens || sg->ne[3] != n_seqs) {
        return false;
    }
    if (sbeta->ne[0] != 1 || sbeta->ne[1] != h_v || sbeta->ne[2] != n_tokens || sbeta->ne[3] != n_seqs) {
        return false;
    }
    if (sst->ne[0] != s_v || sst->ne[1] != s_v || sst->ne[2] != h_v || sst->ne[3] != n_seqs) {
        return false;
    }
    if (!ggml_is_contiguous(op) || !elem_strides_aligned(sq, true) || !elem_strides_aligned(sk, true) ||
        !elem_strides_aligned(sv, true) || !elem_strides_aligned(sg, true) || !elem_strides_aligned(sbeta, true) ||
        !elem_strides_aligned(sst, true)) {
        return false;
    }
    if (sst->nb[1] != static_cast<size_t>(s_v) * sizeof(float) ||
        sst->nb[2] != static_cast<size_t>(s_v * s_v) * sizeof(float)) {
        return false;
    }
    const int64_t expected_dst = s_v * h_v * n_tokens * n_seqs + s_v * s_v * h_v * n_seqs * k_snaps;
    if (ggml_nelements(op) != expected_dst) {
        return false;
    }
    for (int i = 0; i < 6; ++i) {
        if (has_any_overlap(op, op->src[i])) {
            return false;
        }
    }
    if (op->src[6] != nullptr) {
        const ggml_tensor * spk   = op->src[6];
        const ggml_tensor * spv   = op->src[7];
        const ggml_tensor * spgb  = op->src[8];
        const ggml_tensor * snrep = op->src[9];
        const int32_t       npend = ggml_get_op_params_i32(op, 1);
        if (spv == nullptr || spgb == nullptr || snrep == nullptr || npend < 0) {
            return false;
        }
        if (spk->type != GGML_TYPE_F32 || spv->type != GGML_TYPE_F32 || spgb->type != GGML_TYPE_F32 ||
            snrep->type != GGML_TYPE_I32) {
            return false;
        }
        if (!elem_strides_aligned(spk, true) || !elem_strides_aligned(spv, true) || !elem_strides_aligned(spgb, true) ||
            !ggml_is_contiguous(snrep) || snrep->ne[0] < n_seqs) {
            return false;
        }
        for (int i = 6; i < 10; ++i) {
            if (has_any_overlap(op, op->src[i])) {
                return false;
            }
        }
    }
    if (!dims_fit_i32(op) || !dims_fit_i32(sq) || !dims_fit_i32(sk) || !dims_fit_i32(sv) || !dims_fit_i32(sst)) {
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

const iluvatar_bound_kernel * find_kernel_by_id(const std::vector<iluvatar_bound_kernel> & kernels, const char * id) {
    for (const iluvatar_bound_kernel & bk : kernels) {
        if (bk.spec.id == id) {
            return &bk;
        }
    }
    return nullptr;
}

bool src1_allows_f16(const ggml_tensor * op) {
    const enum ggml_prec p = ggml_prec_get_src(op, 1);
    return p == GGML_PREC_UNDEFINED || p >= GGML_PREC_F16;
}

enum class mul_mat_route {
    none,
    gemv_f16,
    gemv_bf16,
    gemv_q8_0,
    gemv_q4_0,
    gemv_q4_1,
    gemv_q4_k,
    gemv_q5_k,
    gemv_q6_k,
    blas_f32_f32,
    blas_f16_f16,
    blas_f16_cast_b,
    blas_f16_cast_a_f32,
    blas_bf16_cast_a_f32,
    blas_q8_0_f16,
    blas_q8_0_f32,
    blas_q4_0_f16,
    blas_q4_0_f32,
    blas_q4_1_f16,
    blas_q4_1_f32,
    blas_q4_k_f16,
    blas_q4_k_f32,
    blas_q5_k_f16,
    blas_q5_k_f32,
    blas_q6_k_f16,
    blas_q6_k_f32,
};

mul_mat_route choose_mul_mat_route(const std::vector<iluvatar_bound_kernel> & kernels, const iluvatar_blas_v1 * blas,
                                   const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_MUL_MAT || op->type != GGML_TYPE_F32 || op->src[0] == nullptr ||
        op->src[1] == nullptr || op->src[2] != nullptr || op->src[3] != nullptr) {
        return mul_mat_route::none;
    }
    const ggml_tensor * s0 = op->src[0];
    const ggml_tensor * s1 = op->src[1];
    if (!dims_fit_i32(op) || !dims_fit_i32(s0) || !dims_fit_i32(s1)) {
        return mul_mat_route::none;
    }
    const int64_t K = s0->ne[0];
    const int64_t M = s0->ne[1];
    const int64_t N = s1->ne[1];
    if (K <= 0 || M <= 0 || N <= 0 || s1->ne[0] != K || op->ne[0] != M || op->ne[1] != N || op->ne[2] != s1->ne[2] ||
        op->ne[3] != s1->ne[3] || s0->ne[2] <= 0 || s0->ne[3] <= 0 || (s1->ne[2] % s0->ne[2]) != 0 ||
        (s1->ne[3] % s0->ne[3]) != 0) {
        return mul_mat_route::none;
    }
    if (!elem_strides_aligned(op, true) || elem_stride(op, 1) < M || elem_stride(op, 1) > INT32_MAX) {
        return mul_mat_route::none;
    }
    if ((s1->type != GGML_TYPE_F32 && s1->type != GGML_TYPE_F16) || !elem_strides_aligned(s1, true) ||
        elem_stride(s1, 1) < K || elem_stride(s1, 1) > INT32_MAX) {
        return mul_mat_route::none;
    }
    if (has_any_overlap(op, s0) || has_any_overlap(op, s1)) {
        return mul_mat_route::none;
    }

    const bool s0_quant = ggml_is_quantized(s0->type);
    if (s0_quant) {
        if (s0->type != GGML_TYPE_Q8_0 && s0->type != GGML_TYPE_Q4_0 && s0->type != GGML_TYPE_Q4_1 &&
            s0->type != GGML_TYPE_Q4_K && s0->type != GGML_TYPE_Q5_K && s0->type != GGML_TYPE_Q6_K) {
            return mul_mat_route::none;
        }
        if (s0->nb[0] != ggml_type_size(s0->type) || (K % ggml_blck_size(s0->type)) != 0 ||
            s0->nb[1] < ggml_row_size(s0->type, K)) {
            return mul_mat_route::none;
        }
    } else {
        if (s0->type != GGML_TYPE_F32 && s0->type != GGML_TYPE_F16 && s0->type != GGML_TYPE_BF16) {
            return mul_mat_route::none;
        }
        if (!elem_strides_aligned(s0, true) || elem_stride(s0, 1) < K || elem_stride(s0, 1) > INT32_MAX) {
            return mul_mat_route::none;
        }
    }

    // Fused decode GEMV (N == 1, 2D, F32 activations) — zero workspace, exact F32 accumulation.
    if (N == 1 && s1->ne[2] == 1 && s1->ne[3] == 1 && s1->type == GGML_TYPE_F32 &&
        static_cast<uint64_t>(M) <= k_max_grid_x) {
        if (s0->type == GGML_TYPE_F16 && find_kernel_by_id(kernels, "gemv_f16_f32_row") != nullptr) {
            return mul_mat_route::gemv_f16;
        }
        if (s0->type == GGML_TYPE_BF16 && find_kernel_by_id(kernels, "gemv_bf16_f32_row") != nullptr) {
            return mul_mat_route::gemv_bf16;
        }
        if (s0->type == GGML_TYPE_Q8_0 && find_kernel_by_id(kernels, "gemv_q8_0_f32_row") != nullptr) {
            return mul_mat_route::gemv_q8_0;
        }
        if (s0->type == GGML_TYPE_Q4_0 && find_kernel_by_id(kernels, "gemv_q4_0_f32_row") != nullptr) {
            return mul_mat_route::gemv_q4_0;
        }
        if (s0->type == GGML_TYPE_Q4_1 && find_kernel_by_id(kernels, "gemv_q4_1_f32_row") != nullptr) {
            return mul_mat_route::gemv_q4_1;
        }
        if (s0->type == GGML_TYPE_Q4_K && find_kernel_by_id(kernels, "gemv_q4_k_f32_row") != nullptr) {
            return mul_mat_route::gemv_q4_k;
        }
        if (s0->type == GGML_TYPE_Q5_K && find_kernel_by_id(kernels, "gemv_q5_k_f32_row") != nullptr) {
            return mul_mat_route::gemv_q5_k;
        }
        if (s0->type == GGML_TYPE_Q6_K && find_kernel_by_id(kernels, "gemv_q6_k_f32_row") != nullptr) {
            return mul_mat_route::gemv_q6_k;
        }
    }

    if (blas == nullptr) {
        return mul_mat_route::none;
    }

    if (s0->type == GGML_TYPE_F32 && s1->type == GGML_TYPE_F32) {
        return mul_mat_route::blas_f32_f32;
    }
    if (s0->type == GGML_TYPE_F16 && s1->type == GGML_TYPE_F16) {
        return mul_mat_route::blas_f16_f16;
    }
    if (s1->type != GGML_TYPE_F32) {
        return mul_mat_route::none;
    }

    const bool   allow_f16  = src1_allows_f16(op);
    const size_t b_f16_need = static_cast<size_t>(ggml_nelements(s1)) * sizeof(uint16_t);
    const bool   can_cast_b = allow_f16 && b_f16_need <= k_mm_bcast_ws_budget &&
                              find_kernel_by_id(kernels, "cpy_f32_to_f16_bs256") != nullptr &&
                              static_cast<uint64_t>(ggml_nrows(s1)) <= k_max_grid_x &&
                              static_cast<uint64_t>((K + 255) / 256) <= k_max_grid_y;
    const bool   k_fits_tile_f32 = static_cast<size_t>(K) * sizeof(float) <= k_mm_tile_ws_budget &&
                                   static_cast<uint64_t>((K + 255) / 256) <= k_max_grid_y;
    const bool   k_fits_tile_f16 = static_cast<size_t>(K) * sizeof(uint16_t) <= k_mm_tile_ws_budget &&
                                   static_cast<uint64_t>((K + 255) / 256) <= k_max_grid_y;

    if (s0->type == GGML_TYPE_F16) {
        if (can_cast_b) {
            return mul_mat_route::blas_f16_cast_b;
        }
        if (k_fits_tile_f32 && find_kernel_by_id(kernels, "dequant_f16_to_f32_bs256") != nullptr) {
            return mul_mat_route::blas_f16_cast_a_f32;
        }
        return mul_mat_route::none;
    }
    if (s0->type == GGML_TYPE_BF16) {
        if (k_fits_tile_f32 && find_kernel_by_id(kernels, "dequant_bf16_to_f32_bs256") != nullptr) {
            return mul_mat_route::blas_bf16_cast_a_f32;
        }
        return mul_mat_route::none;
    }
    if (s0->type == GGML_TYPE_Q8_0) {
        if (can_cast_b && k_fits_tile_f16 && find_kernel_by_id(kernels, "dequant_q8_0_to_f16_bs256") != nullptr) {
            return mul_mat_route::blas_q8_0_f16;
        }
        if (k_fits_tile_f32 && find_kernel_by_id(kernels, "dequant_q8_0_to_f32_bs256") != nullptr) {
            return mul_mat_route::blas_q8_0_f32;
        }
        return mul_mat_route::none;
    }
    if (s0->type == GGML_TYPE_Q4_0) {
        if (can_cast_b && k_fits_tile_f16 && find_kernel_by_id(kernels, "dequant_q4_0_to_f16_bs256") != nullptr) {
            return mul_mat_route::blas_q4_0_f16;
        }
        if (k_fits_tile_f32 && find_kernel_by_id(kernels, "dequant_q4_0_to_f32_bs256") != nullptr) {
            return mul_mat_route::blas_q4_0_f32;
        }
        return mul_mat_route::none;
    }
    if (s0->type == GGML_TYPE_Q4_1) {
        if (can_cast_b && k_fits_tile_f16 && find_kernel_by_id(kernels, "dequant_q4_1_to_f16_bs256") != nullptr) {
            return mul_mat_route::blas_q4_1_f16;
        }
        if (k_fits_tile_f32 && find_kernel_by_id(kernels, "dequant_q4_1_to_f32_bs256") != nullptr) {
            return mul_mat_route::blas_q4_1_f32;
        }
        return mul_mat_route::none;
    }
    if (s0->type == GGML_TYPE_Q4_K) {
        if (can_cast_b && k_fits_tile_f16 && find_kernel_by_id(kernels, "dequant_q4_k_to_f16_bs256") != nullptr) {
            return mul_mat_route::blas_q4_k_f16;
        }
        if (k_fits_tile_f32 && find_kernel_by_id(kernels, "dequant_q4_k_to_f32_bs256") != nullptr) {
            return mul_mat_route::blas_q4_k_f32;
        }
        return mul_mat_route::none;
    }
    if (s0->type == GGML_TYPE_Q5_K) {
        if (can_cast_b && k_fits_tile_f16 && find_kernel_by_id(kernels, "dequant_q5_k_to_f16_bs256") != nullptr) {
            return mul_mat_route::blas_q5_k_f16;
        }
        if (k_fits_tile_f32 && find_kernel_by_id(kernels, "dequant_q5_k_to_f32_bs256") != nullptr) {
            return mul_mat_route::blas_q5_k_f32;
        }
        return mul_mat_route::none;
    }
    if (s0->type == GGML_TYPE_Q6_K) {
        if (can_cast_b && k_fits_tile_f16 && find_kernel_by_id(kernels, "dequant_q6_k_to_f16_bs256") != nullptr) {
            return mul_mat_route::blas_q6_k_f16;
        }
        if (k_fits_tile_f32 && find_kernel_by_id(kernels, "dequant_q6_k_to_f32_bs256") != nullptr) {
            return mul_mat_route::blas_q6_k_f32;
        }
        return mul_mat_route::none;
    }
    return mul_mat_route::none;
}

const iluvatar_bound_kernel * find_bound_kernel_only(const std::vector<iluvatar_bound_kernel> & kernels,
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
        case GGML_OP_L2_NORM:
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
        case GGML_OP_GET_ROWS:
            for (const iluvatar_bound_kernel & bk : kernels) {
                if (match_get_rows(bk, op)) {
                    return &bk;
                }
            }
            return nullptr;
        case GGML_OP_SET_ROWS:
            for (const iluvatar_bound_kernel & bk : kernels) {
                if (match_set_rows(bk, op)) {
                    return &bk;
                }
            }
            return nullptr;
        case GGML_OP_ROPE:
            for (const iluvatar_bound_kernel & bk : kernels) {
                if (match_rope(bk, op)) {
                    return &bk;
                }
            }
            return nullptr;
        case GGML_OP_SOFT_MAX:
            for (const iluvatar_bound_kernel & bk : kernels) {
                if (match_soft_max(bk, op)) {
                    return &bk;
                }
            }
            return nullptr;
        case GGML_OP_FLASH_ATTN_EXT:
            for (const iluvatar_bound_kernel & bk : kernels) {
                if (match_flash_attn_ext(bk, op)) {
                    return &bk;
                }
            }
            return nullptr;
        case GGML_OP_UNARY:
            for (const iluvatar_bound_kernel & bk : kernels) {
                if (match_unary_f32(bk, op)) {
                    return &bk;
                }
            }
            return nullptr;
        case GGML_OP_CONCAT:
            for (const iluvatar_bound_kernel & bk : kernels) {
                if (match_concat(bk, op)) {
                    return &bk;
                }
            }
            return nullptr;
        case GGML_OP_SSM_CONV:
            for (const iluvatar_bound_kernel & bk : kernels) {
                if (match_ssm_conv_f32(bk, op)) {
                    return &bk;
                }
            }
            return nullptr;
        case GGML_OP_GATED_DELTA_NET:
            for (const iluvatar_bound_kernel & bk : kernels) {
                if (match_gated_delta_net_f32(bk, op)) {
                    return &bk;
                }
            }
            return nullptr;
        default:
            return nullptr;
    }
}

bool build_kernel_step_internal(const iluvatar_bound_kernel * bk, const ggml_tensor * node, size_t buffer_alignment,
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
    meta.node       = node;
    meta.bound      = bk;
    meta.label      = bk->spec.id.c_str();
    meta.id_num     = bk->id_num;
    meta.arg_offset = out_args.size();
    meta.n_args     = static_cast<uint32_t>(k.args.size());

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
    const ggml_tensor * shape_t    = uses_src0_shape(node->op) && node->src[0] != nullptr ? node->src[0] : node;
    const ggml_tensor * s0         = node->src[0];
    const ggml_tensor * s1         = node->src[1];
    const ggml_tensor * s2         = node->src[2];
    const ggml_tensor * s3         = node->src[3];
    const ggml_tensor * s4         = node->src[4];
    const ggml_tensor * s5         = node->src[5];
    const ggml_tensor * s6         = node->src[6];
    const ggml_tensor * s7         = node->src[7];
    const ggml_tensor * s8         = node->src[8];
    const ggml_tensor * s9         = node->src[9];

    // Effective dst strides: for contiguous reshaped CPY/CONT/DUP, pack rows sequentially matching src0's shape.
    const bool    use_synth_dst_strides = is_copy_op && ggml_is_contiguous(node);
    const int64_t eff_dst_s0            = use_synth_dst_strides ? 1 : elem_stride(node, 0);
    const int64_t eff_dst_s1            = use_synth_dst_strides ? shape_t->ne[0] : elem_stride(node, 1);
    const int64_t eff_dst_s2            = use_synth_dst_strides ? eff_dst_s1 * shape_t->ne[1] : elem_stride(node, 2);
    const int64_t eff_dst_s3            = use_synth_dst_strides ? eff_dst_s2 * shape_t->ne[2] : elem_stride(node, 3);

    // Host-derived RoPE / YaRN scalars (matching ggml_compute_forward_rope_flt).
    int32_t rope_n_dims_v        = 0;
    int32_t rope_mode_v          = 0;
    int32_t rope_sec0_v          = 0;
    int32_t rope_sec1_v          = 0;
    int32_t rope_sec2_v          = 0;
    int32_t rope_sec3_v          = 0;
    float   rope_freq_scale_v    = 1.0f;
    float   rope_ext_factor_v    = 0.0f;
    float   rope_mscale_v        = 1.0f;
    float   rope_corr_dim0_v     = 0.0f;
    float   rope_inv_corr_span_v = 1.0f;
    float   rope_log_freq_base_v = 0.0f;
    if (node->op == GGML_OP_ROPE) {
        rope_n_dims_v          = ggml_get_op_params_i32(node, 1);
        rope_mode_v            = ggml_get_op_params_i32(node, 2);
        if (rope_mode_v == GGML_ROPE_TYPE_MROPE || rope_mode_v == GGML_ROPE_TYPE_IMROPE) {
            rope_sec0_v = ggml_get_op_params_i32(node, 11);
            rope_sec1_v = ggml_get_op_params_i32(node, 12);
            rope_sec2_v = ggml_get_op_params_i32(node, 13);
            rope_sec3_v = ggml_get_op_params_i32(node, 14);
        }
        const int   n_ctx_orig = ggml_get_op_params_i32(node, 4);
        const bool  truncate   = ggml_rope_get_truncate(node);
        const float freq_base  = ggml_get_op_params_f32(node, 5);
        rope_freq_scale_v      = ggml_get_op_params_f32(node, 6);
        rope_ext_factor_v      = ggml_get_op_params_f32(node, 7);
        const float attn_fac   = ggml_get_op_params_f32(node, 8);
        const float beta_fast  = ggml_get_op_params_f32(node, 9);
        const float beta_slow  = ggml_get_op_params_f32(node, 10);
        float       corr[2]    = { 0.0f, 0.0f };
        ggml_rope_yarn_corr_dims(rope_n_dims_v, n_ctx_orig, freq_base, beta_fast, beta_slow, truncate, corr);
        rope_corr_dim0_v     = corr[0];
        rope_inv_corr_span_v = 1.0f / std::max(0.001f, corr[1] - corr[0]);
        rope_mscale_v        = attn_fac * (rope_ext_factor_v != 0.0f
                                               ? (1.0f + 0.1f * std::log(1.0f / rope_freq_scale_v))
                                               : 1.0f);
        rope_log_freq_base_v = std::log(freq_base);
    }

    // Host-derived Softmax ALiBi scalars (matching ggml_compute_forward_soft_max_f32).
    int32_t softmax_n_head_log2_v = 1;
    float   softmax_m0_exp_v      = 0.0f;
    float   softmax_m1_exp_v      = 0.0f;
    if (node->op == GGML_OP_SOFT_MAX) {
        const float    max_bias = ggml_get_op_params_f32(node, 1);
        const uint32_t n_head   = static_cast<uint32_t>(node->ne[2]);
        const uint32_t n_hl2    = 1u << static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(n_head))));
        softmax_n_head_log2_v   = static_cast<int32_t>(n_hl2);
        softmax_m0_exp_v        = -(max_bias) / static_cast<float>(n_hl2);
        softmax_m1_exp_v        = -(max_bias * 0.5f) / static_cast<float>(n_hl2);
    }

    // Host-derived FLASH_ATTN_EXT scalars (matching ggml_compute_forward_flash_attn_ext_f16_one_chunk).
    int32_t fa_n_kv_v         = 1;
    int32_t fa_rk2_v          = 1;
    int32_t fa_rk3_v          = 1;
    int32_t fa_rv2_v          = 1;
    int32_t fa_rv3_v          = 1;
    int32_t fa_mask_ne2_v     = 1;
    int32_t fa_mask_ne3_v     = 1;
    float   fa_eff_scale_v    = 1.0f;
    float   fa_max_bias_v     = 0.0f;
    float   fa_logit_softcap_v = 0.0f;
    int32_t fa_n_head_log2_v  = 1;
    float   fa_m0_exp_v       = 0.0f;
    float   fa_m1_exp_v       = 0.0f;
    if (node->op == GGML_OP_FLASH_ATTN_EXT && s0 != nullptr && s1 != nullptr && s2 != nullptr) {
        fa_n_kv_v          = static_cast<int32_t>(s1->ne[1]);
        fa_rk2_v           = static_cast<int32_t>(s0->ne[2] / s1->ne[2]);
        fa_rk3_v           = static_cast<int32_t>(s0->ne[3] / s1->ne[3]);
        fa_rv2_v           = static_cast<int32_t>(s0->ne[2] / s2->ne[2]);
        fa_rv3_v           = static_cast<int32_t>(s0->ne[3] / s2->ne[3]);
        fa_mask_ne2_v      = s3 != nullptr ? static_cast<int32_t>(s3->ne[2]) : 1;
        fa_mask_ne3_v      = s3 != nullptr ? static_cast<int32_t>(s3->ne[3]) : 1;
        const float scale  = ggml_get_op_params_f32(node, 0);
        fa_max_bias_v      = ggml_get_op_params_f32(node, 1);
        fa_logit_softcap_v = ggml_get_op_params_f32(node, 2);
        fa_eff_scale_v     = fa_logit_softcap_v != 0.0f ? (scale / fa_logit_softcap_v) : scale;
        const uint32_t nh  = static_cast<uint32_t>(s0->ne[2]);
        const uint32_t hl2 = 1u << static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(nh))));
        fa_n_head_log2_v   = static_cast<int32_t>(hl2);
        fa_m0_exp_v        = -(fa_max_bias_v) / static_cast<float>(hl2);
        fa_m1_exp_v        = -(fa_max_bias_v * 0.5f) / static_cast<float>(hl2);
    }

    // Host-derived GATED_DELTA_NET scalars (matching ggml_compute_forward_gated_delta_net_one_chunk).
    int32_t gdn_rq3_v     = 1;
    int32_t gdn_rk3_v     = 1;
    int32_t gdn_kda_v     = 0;
    int32_t gdn_k_snaps_v = 1;
    int32_t gdn_n_pend_v  = 0;
    int32_t gdn_keep_v    = 0;
    float   gdn_scale_v   = 1.0f;
    if (node->op == GGML_OP_GATED_DELTA_NET && s0 != nullptr && s1 != nullptr && s2 != nullptr && s3 != nullptr) {
        gdn_rq3_v     = static_cast<int32_t>(s2->ne[3] / s0->ne[3]);
        gdn_rk3_v     = static_cast<int32_t>(s2->ne[3] / s1->ne[3]);
        gdn_kda_v     = (s3->ne[0] == s2->ne[0]) ? 1 : 0;
        gdn_k_snaps_v = ggml_get_op_params_i32(node, 0);
        gdn_n_pend_v  = s6 != nullptr ? ggml_get_op_params_i32(node, 1) : 0;
        gdn_keep_v    = (s6 != nullptr && ggml_get_op_params_i32(node, 2) != 0) ? 1 : 0;
        gdn_scale_v   = 1.0f / std::sqrt(static_cast<float>(s2->ne[0]));
    }

    const uint64_t fallback_ptr = s0 != nullptr ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(s0->data)) : 0;

    for (size_t ai = 0; ai < k.args.size(); ++ai) {
        const iluvatar_manifest_arg & ma  = k.args[ai];
        iluvatar_launch_arg           arg = {};
        arg.kind                          = ma.kind;

        auto need_ptr = [&](const ggml_tensor * t, bool optional) -> bool {
            if (t == nullptr) {
                if (!optional) {
                    return false;
                }
                arg.v.ptr_addr = fallback_ptr;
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
            case iluvatar_arg_role::src4: ok = need_ptr(s4, true); break;
            case iluvatar_arg_role::src5: ok = need_ptr(s5, true); break;
            case iluvatar_arg_role::src6: ok = need_ptr(s6, true); break;
            case iluvatar_arg_role::src7: ok = need_ptr(s7, true); break;
            case iluvatar_arg_role::src8: ok = need_ptr(s8, true); break;
            case iluvatar_arg_role::src9: ok = need_ptr(s9, true); break;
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

            case iluvatar_arg_role::src1_ne0: ok = pack_int_arg(ma, s1 != nullptr ? s1->ne[0] : 1, &arg); break;
            case iluvatar_arg_role::src1_ne1: ok = pack_int_arg(ma, s1 != nullptr ? s1->ne[1] : 1, &arg); break;
            case iluvatar_arg_role::src1_ne2: ok = pack_int_arg(ma, s1 != nullptr ? s1->ne[2] : 1, &arg); break;
            case iluvatar_arg_role::src1_ne3: ok = pack_int_arg(ma, s1 != nullptr ? s1->ne[3] : 1, &arg); break;

            case iluvatar_arg_role::src2_ne0: ok = pack_int_arg(ma, s2 != nullptr ? s2->ne[0] : 1, &arg); break;
            case iluvatar_arg_role::src2_ne1: ok = pack_int_arg(ma, s2 != nullptr ? s2->ne[1] : 1, &arg); break;
            case iluvatar_arg_role::src2_ne2: ok = pack_int_arg(ma, s2 != nullptr ? s2->ne[2] : 1, &arg); break;
            case iluvatar_arg_role::src2_ne3: ok = pack_int_arg(ma, s2 != nullptr ? s2->ne[3] : 1, &arg); break;

            case iluvatar_arg_role::dst_s0: ok = pack_int_arg(ma, eff_dst_s0, &arg); break;
            case iluvatar_arg_role::dst_s1: ok = pack_int_arg(ma, eff_dst_s1, &arg); break;
            case iluvatar_arg_role::dst_s2: ok = pack_int_arg(ma, eff_dst_s2, &arg); break;
            case iluvatar_arg_role::dst_s3: ok = pack_int_arg(ma, eff_dst_s3, &arg); break;

            case iluvatar_arg_role::src0_s0: ok = s0 != nullptr && pack_int_arg(ma, elem_stride(s0, 0), &arg); break;
            case iluvatar_arg_role::src0_s1: ok = s0 != nullptr && pack_int_arg(ma, elem_stride(s0, 1), &arg); break;
            case iluvatar_arg_role::src0_s2: ok = s0 != nullptr && pack_int_arg(ma, elem_stride(s0, 2), &arg); break;
            case iluvatar_arg_role::src0_s3: ok = s0 != nullptr && pack_int_arg(ma, elem_stride(s0, 3), &arg); break;

            case iluvatar_arg_role::src1_s0:
                ok = pack_int_arg(ma, s1 != nullptr ? elem_stride(s1, 0) : 0, &arg);
                break;
            case iluvatar_arg_role::src1_s1:
                ok = pack_int_arg(ma, s1 != nullptr ? elem_stride(s1, 1) : 0, &arg);
                break;
            case iluvatar_arg_role::src1_s2:
                ok = pack_int_arg(ma, s1 != nullptr ? elem_stride(s1, 2) : 0, &arg);
                break;
            case iluvatar_arg_role::src1_s3:
                ok = pack_int_arg(ma, s1 != nullptr ? elem_stride(s1, 3) : 0, &arg);
                break;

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

            case iluvatar_arg_role::src4_s1:
                ok = pack_int_arg(ma, s4 != nullptr ? elem_stride(s4, 1) : 0, &arg);
                break;
            case iluvatar_arg_role::src4_s2:
                ok = pack_int_arg(ma, s4 != nullptr ? elem_stride(s4, 2) : 0, &arg);
                break;
            case iluvatar_arg_role::src4_s3:
                ok = pack_int_arg(ma, s4 != nullptr ? elem_stride(s4, 3) : 0, &arg);
                break;
            case iluvatar_arg_role::src5_s3:
                ok = pack_int_arg(ma, s5 != nullptr ? elem_stride(s5, 3) : 0, &arg);
                break;
            case iluvatar_arg_role::src6_s1:
                ok = pack_int_arg(ma, s6 != nullptr ? elem_stride(s6, 1) : 0, &arg);
                break;
            case iluvatar_arg_role::src6_s2:
                ok = pack_int_arg(ma, s6 != nullptr ? elem_stride(s6, 2) : 0, &arg);
                break;
            case iluvatar_arg_role::src6_s3:
                ok = pack_int_arg(ma, s6 != nullptr ? elem_stride(s6, 3) : 0, &arg);
                break;
            case iluvatar_arg_role::src7_s1:
                ok = pack_int_arg(ma, s7 != nullptr ? elem_stride(s7, 1) : 0, &arg);
                break;
            case iluvatar_arg_role::src7_s2:
                ok = pack_int_arg(ma, s7 != nullptr ? elem_stride(s7, 2) : 0, &arg);
                break;
            case iluvatar_arg_role::src7_s3:
                ok = pack_int_arg(ma, s7 != nullptr ? elem_stride(s7, 3) : 0, &arg);
                break;
            case iluvatar_arg_role::src8_s1:
                ok = pack_int_arg(ma, s8 != nullptr ? elem_stride(s8, 1) : 0, &arg);
                break;
            case iluvatar_arg_role::src8_s2:
                ok = pack_int_arg(ma, s8 != nullptr ? elem_stride(s8, 2) : 0, &arg);
                break;
            case iluvatar_arg_role::src8_s3:
                ok = pack_int_arg(ma, s8 != nullptr ? elem_stride(s8, 3) : 0, &arg);
                break;

            case iluvatar_arg_role::src0_nb1:
                ok = s0 != nullptr && pack_int_arg(ma, static_cast<int64_t>(s0->nb[1]), &arg);
                break;
            case iluvatar_arg_role::src0_nb2:
                ok = s0 != nullptr && pack_int_arg(ma, static_cast<int64_t>(s0->nb[2]), &arg);
                break;
            case iluvatar_arg_role::src0_nb3:
                ok = s0 != nullptr && pack_int_arg(ma, static_cast<int64_t>(s0->nb[3]), &arg);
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
            case iluvatar_arg_role::has_src4: ok = pack_int_arg(ma, s4 != nullptr ? 1 : 0, &arg); break;
            case iluvatar_arg_role::has_src6: ok = pack_int_arg(ma, s6 != nullptr ? 1 : 0, &arg); break;

            case iluvatar_arg_role::rope_n_dims:        ok = pack_int_arg(ma, rope_n_dims_v, &arg); break;
            case iluvatar_arg_role::rope_mode:          ok = pack_int_arg(ma, rope_mode_v, &arg); break;
            case iluvatar_arg_role::rope_sec0:          ok = pack_int_arg(ma, rope_sec0_v, &arg); break;
            case iluvatar_arg_role::rope_sec1:          ok = pack_int_arg(ma, rope_sec1_v, &arg); break;
            case iluvatar_arg_role::rope_sec2:          ok = pack_int_arg(ma, rope_sec2_v, &arg); break;
            case iluvatar_arg_role::rope_sec3:          ok = pack_int_arg(ma, rope_sec3_v, &arg); break;
            case iluvatar_arg_role::rope_freq_scale:    ok = ma.kind == ILUVATAR_ARG_F32; arg.v.f32 = rope_freq_scale_v; break;
            case iluvatar_arg_role::rope_ext_factor:    ok = ma.kind == ILUVATAR_ARG_F32; arg.v.f32 = rope_ext_factor_v; break;
            case iluvatar_arg_role::rope_mscale:        ok = ma.kind == ILUVATAR_ARG_F32; arg.v.f32 = rope_mscale_v; break;
            case iluvatar_arg_role::rope_corr_dim0:     ok = ma.kind == ILUVATAR_ARG_F32; arg.v.f32 = rope_corr_dim0_v; break;
            case iluvatar_arg_role::rope_inv_corr_span: ok = ma.kind == ILUVATAR_ARG_F32; arg.v.f32 = rope_inv_corr_span_v; break;
            case iluvatar_arg_role::rope_log_freq_base: ok = ma.kind == ILUVATAR_ARG_F32; arg.v.f32 = rope_log_freq_base_v; break;

            case iluvatar_arg_role::softmax_n_head_log2: ok = pack_int_arg(ma, softmax_n_head_log2_v, &arg); break;
            case iluvatar_arg_role::softmax_m0_exp:      ok = ma.kind == ILUVATAR_ARG_F32; arg.v.f32 = softmax_m0_exp_v; break;
            case iluvatar_arg_role::softmax_m1_exp:      ok = ma.kind == ILUVATAR_ARG_F32; arg.v.f32 = softmax_m1_exp_v; break;

            case iluvatar_arg_role::fa_n_kv:          ok = pack_int_arg(ma, fa_n_kv_v, &arg); break;
            case iluvatar_arg_role::fa_rk2:           ok = pack_int_arg(ma, fa_rk2_v, &arg); break;
            case iluvatar_arg_role::fa_rk3:           ok = pack_int_arg(ma, fa_rk3_v, &arg); break;
            case iluvatar_arg_role::fa_rv2:           ok = pack_int_arg(ma, fa_rv2_v, &arg); break;
            case iluvatar_arg_role::fa_rv3:           ok = pack_int_arg(ma, fa_rv3_v, &arg); break;
            case iluvatar_arg_role::fa_mask_ne2:      ok = pack_int_arg(ma, fa_mask_ne2_v, &arg); break;
            case iluvatar_arg_role::fa_mask_ne3:      ok = pack_int_arg(ma, fa_mask_ne3_v, &arg); break;
            case iluvatar_arg_role::fa_eff_scale:     ok = ma.kind == ILUVATAR_ARG_F32; arg.v.f32 = fa_eff_scale_v; break;
            case iluvatar_arg_role::fa_max_bias:      ok = ma.kind == ILUVATAR_ARG_F32; arg.v.f32 = fa_max_bias_v; break;
            case iluvatar_arg_role::fa_logit_softcap: ok = ma.kind == ILUVATAR_ARG_F32; arg.v.f32 = fa_logit_softcap_v; break;
            case iluvatar_arg_role::fa_n_head_log2:   ok = pack_int_arg(ma, fa_n_head_log2_v, &arg); break;
            case iluvatar_arg_role::fa_m0_exp:        ok = ma.kind == ILUVATAR_ARG_F32; arg.v.f32 = fa_m0_exp_v; break;
            case iluvatar_arg_role::fa_m1_exp:        ok = ma.kind == ILUVATAR_ARG_F32; arg.v.f32 = fa_m1_exp_v; break;
            case iluvatar_arg_role::fa_n_splits:      ok = false; break;  // custom multi-step route only
            case iluvatar_arg_role::ws_ptr:           ok = false; break;  // custom multi-step route only

            case iluvatar_arg_role::gdn_rq3:     ok = pack_int_arg(ma, gdn_rq3_v, &arg); break;
            case iluvatar_arg_role::gdn_rk3:     ok = pack_int_arg(ma, gdn_rk3_v, &arg); break;
            case iluvatar_arg_role::gdn_kda:     ok = pack_int_arg(ma, gdn_kda_v, &arg); break;
            case iluvatar_arg_role::gdn_k_snaps: ok = pack_int_arg(ma, gdn_k_snaps_v, &arg); break;
            case iluvatar_arg_role::gdn_n_pend:  ok = pack_int_arg(ma, gdn_n_pend_v, &arg); break;
            case iluvatar_arg_role::gdn_keep:    ok = pack_int_arg(ma, gdn_keep_v, &arg); break;
            case iluvatar_arg_role::gdn_scale:   ok = ma.kind == ILUVATAR_ARG_F32; arg.v.f32 = gdn_scale_v; break;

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

// Helper: append a custom FlagTree kernel step (used for MUL_MAT cast, dequant tile, and GEMV steps).
bool append_custom_kernel_step(const iluvatar_bound_kernel * bk, const ggml_tensor * node, uint32_t gx, uint32_t gy,
                               uint32_t gz, const std::vector<iluvatar_launch_arg> & fixed_args, int32_t ws_arg_idx,
                               size_t ws_arg_off, size_t buffer_alignment,
                               std::vector<iluvatar_plan_step> & out_steps,
                               std::vector<iluvatar_launch_arg> & out_args,
                               std::vector<iluvatar_plan_step_meta> & out_meta, size_t * io_max_ws) {
    if (bk == nullptr || gx == 0 || gy == 0 || gz == 0 || gx > k_max_grid_x || gy > k_max_grid_y || gz > k_max_grid_z) {
        return false;
    }
    const iluvatar_manifest_kernel & k = bk->spec;
    iluvatar_plan_step_meta          m = {};
    m.node                             = node;
    m.bound                            = bk;
    m.label                            = k.id.c_str();
    m.id_num                           = bk->id_num;
    m.arg_offset                       = out_args.size();
    m.ws_arg_idx                       = ws_arg_idx;
    m.ws_arg_off                       = ws_arg_off;

    // Copy fixed args and append trailing scratch pointers matching the manifest ABI.
    for (const iluvatar_launch_arg & a : fixed_args) {
        out_args.push_back(a);
    }
    const size_t base_count = fixed_args.size();
    for (size_t ai = base_count; ai < k.args.size(); ++ai) {
        iluvatar_launch_arg a = {};
        a.kind                = k.args[ai].kind;
        a.v.ptr_addr          = 0;
        if (k.args[ai].role == iluvatar_arg_role::global_scratch) {
            m.global_scratch_idx = static_cast<int32_t>(ai);
        } else if (k.args[ai].role == iluvatar_arg_role::profile_scratch) {
            m.profile_scratch_idx = static_cast<int32_t>(ai);
        } else {
            return false;
        }
        out_args.push_back(a);
    }
    if (out_args.size() - m.arg_offset != k.args.size()) {
        return false;
    }
    m.n_args = static_cast<uint32_t>(k.args.size());

    const uint64_t total_ctas = static_cast<uint64_t>(gx) * gy * gz * k.launch.num_ctas;
    size_t         scratch_ws = *io_max_ws;
    if (k.launch.global_scratch_bytes > 0) {
        m.global_scratch_off = align_up(scratch_ws, k.launch.global_scratch_align, buffer_alignment);
        scratch_ws           = m.global_scratch_off + static_cast<size_t>(total_ctas) * k.launch.global_scratch_bytes;
    }
    if (k.launch.profile_scratch_bytes > 0) {
        m.profile_scratch_off = align_up(scratch_ws, k.launch.profile_scratch_align, buffer_alignment);
        scratch_ws = m.profile_scratch_off + static_cast<size_t>(total_ctas) * k.launch.profile_scratch_bytes;
    }
    if (scratch_ws > *io_max_ws) {
        *io_max_ws = scratch_ws;
    }

    iluvatar_plan_step step   = {};
    step.kind                 = iluvatar_step_kind::kernel;
    step.launch.kernel        = bk->kernel;
    step.launch.grid_x        = gx;
    step.launch.grid_y        = gy;
    step.launch.grid_z        = gz;
    step.launch.block_x       = k.launch.block_x;
    step.launch.block_y       = k.launch.block_y;
    step.launch.block_z       = k.launch.block_z;
    step.launch.shared_mem_bytes = k.launch.shared_mem_bytes;
    step.launch.n_args        = m.n_args;

    out_steps.push_back(step);
    out_meta.push_back(m);
    return true;
}

iluvatar_launch_arg make_ptr_arg(uint64_t addr) {
    iluvatar_launch_arg a = {};
    a.kind                = ILUVATAR_ARG_PTR_DEVICE;
    a.v.ptr_addr          = addr;
    return a;
}

iluvatar_launch_arg make_i32_arg(int32_t v) {
    iluvatar_launch_arg a = {};
    a.kind                = ILUVATAR_ARG_I32;
    a.v.i32               = v;
    return a;
}

iluvatar_launch_arg make_i64_arg(int64_t v) {
    iluvatar_launch_arg a = {};
    a.kind                = ILUVATAR_ARG_I64;
    a.v.i64               = v;
    return a;
}

iluvatar_launch_arg make_f32_arg(float v) {
    iluvatar_launch_arg a = {};
    a.kind                = ILUVATAR_ARG_F32;
    a.v.f32               = v;
    return a;
}

bool append_mul_mat_steps(const std::vector<iluvatar_bound_kernel> & kernels, const iluvatar_blas_v1 * blas,
                          const ggml_tensor * node, size_t buffer_alignment,
                          std::vector<iluvatar_plan_step> & out_steps, std::vector<iluvatar_launch_arg> & out_args,
                          std::vector<iluvatar_plan_step_meta> & out_meta, size_t * out_node_ws) {
    const mul_mat_route route = choose_mul_mat_route(kernels, blas, node);
    if (route == mul_mat_route::none) {
        return false;
    }

    const ggml_tensor * s0     = node->src[0];
    const ggml_tensor * s1     = node->src[1];
    const int32_t       K      = static_cast<int32_t>(s0->ne[0]);
    const int32_t       M      = static_cast<int32_t>(s0->ne[1]);
    const int32_t       N      = static_cast<int32_t>(s1->ne[1]);
    const int32_t       ne02   = static_cast<int32_t>(s0->ne[2]);
    const int32_t       ne03   = static_cast<int32_t>(s0->ne[3]);
    const int32_t       ne12   = static_cast<int32_t>(s1->ne[2]);
    const int32_t       ne13   = static_cast<int32_t>(s1->ne[3]);
    const int32_t       r2     = ne12 / ne02;
    const int32_t       r3     = ne13 / ne03;
    const uint64_t      a_base = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(s0->data));
    const uint64_t      b_base = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(s1->data));
    const uint64_t      c_base = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(node->data));

    size_t node_ws = 0;

    // 1. Fused GEMV routes (N == 1, 2D) — prefer Wave64 multi-row (ROWS_PER_CTA=4) for M >= 32
    if (route == mul_mat_route::gemv_f16 || route == mul_mat_route::gemv_bf16 || route == mul_mat_route::gemv_q8_0 ||
        route == mul_mat_route::gemv_q4_0 || route == mul_mat_route::gemv_q4_1 || route == mul_mat_route::gemv_q4_k ||
        route == mul_mat_route::gemv_q5_k || route == mul_mat_route::gemv_q6_k) {
        const char * kid_mr4 = route == mul_mat_route::gemv_f16  ? "gemv_f16_f32_mr4" :
                               route == mul_mat_route::gemv_bf16 ? "gemv_bf16_f32_mr4" :
                               route == mul_mat_route::gemv_q8_0 ? "gemv_q8_0_f32_mr4" :
                               route == mul_mat_route::gemv_q4_0 ? "gemv_q4_0_f32_mr4" :
                               route == mul_mat_route::gemv_q4_1 ? "gemv_q4_1_f32_mr4" :
                               route == mul_mat_route::gemv_q4_k ? "gemv_q4_k_f32_mr4" :
                               route == mul_mat_route::gemv_q5_k ? "gemv_q5_k_f32_mr4" :
                                                                   "gemv_q6_k_f32_mr4";
        const char * kid_row = route == mul_mat_route::gemv_f16  ? "gemv_f16_f32_row" :
                               route == mul_mat_route::gemv_bf16 ? "gemv_bf16_f32_row" :
                               route == mul_mat_route::gemv_q8_0 ? "gemv_q8_0_f32_row" :
                               route == mul_mat_route::gemv_q4_0 ? "gemv_q4_0_f32_row" :
                               route == mul_mat_route::gemv_q4_1 ? "gemv_q4_1_f32_row" :
                               route == mul_mat_route::gemv_q4_k ? "gemv_q4_k_f32_row" :
                               route == mul_mat_route::gemv_q5_k ? "gemv_q5_k_f32_row" :
                                                                   "gemv_q6_k_f32_row";
        const int64_t                 st     = ggml_is_quantized(s0->type) ? static_cast<int64_t>(s0->nb[1])
                                                                           : elem_stride(s0, 1);
        const iluvatar_bound_kernel * bk_mr4 = M >= 32 ? find_kernel_by_id(kernels, kid_mr4) : nullptr;
        if (bk_mr4 != nullptr) {
            const uint32_t gx = static_cast<uint32_t>((M + 3) / 4);
            const std::vector<iluvatar_launch_arg> fixed = {
                make_ptr_arg(a_base), make_ptr_arg(b_base), make_ptr_arg(c_base),
                make_i32_arg(K), make_i32_arg(M), make_i64_arg(st),
            };
            if (!append_custom_kernel_step(bk_mr4, node, gx, 1, 1, fixed, -1, 0, buffer_alignment,
                                           out_steps, out_args, out_meta, &node_ws)) {
                return false;
            }
            *out_node_ws = node_ws;
            return true;
        }
        const iluvatar_bound_kernel * bk = find_kernel_by_id(kernels, kid_row);
        const std::vector<iluvatar_launch_arg> fixed = {
            make_ptr_arg(a_base), make_ptr_arg(b_base), make_ptr_arg(c_base), make_i32_arg(K), make_i64_arg(st),
        };
        if (!append_custom_kernel_step(bk, node, static_cast<uint32_t>(M), 1, 1, fixed, -1, 0, buffer_alignment,
                                       out_steps, out_args, out_meta, &node_ws)) {
            return false;
        }
        *out_node_ws = node_ws;
        return true;
    }

    // 2. Direct BLAS routes (F32xF32, F16xF16)
    if (route == mul_mat_route::blas_f32_f32 || route == mul_mat_route::blas_f16_f16) {
        const enum iluvatar_blas_dtype dt =
            route == mul_mat_route::blas_f32_f32 ? ILUVATAR_BLAS_F32 : ILUVATAR_BLAS_F16;
        iluvatar_plan_step step = {};
        step.kind               = iluvatar_step_kind::blas_gemm;
        step.gemm.a_addr        = a_base;
        step.gemm.b_addr        = b_base;
        step.gemm.c_addr        = c_base;
        step.gemm.a_type        = dt;
        step.gemm.b_type        = dt;
        step.gemm.c_type        = ILUVATAR_BLAS_F32;
        step.gemm.m             = M;
        step.gemm.n             = N;
        step.gemm.k             = K;
        step.gemm.lda           = static_cast<int32_t>(elem_stride(s0, 1));
        step.gemm.ldb           = static_cast<int32_t>(elem_stride(s1, 1));
        step.gemm.ldc           = static_cast<int32_t>(elem_stride(node, 1));
        step.gemm.stride_a2     = elem_stride(s0, 2);
        step.gemm.stride_a3     = elem_stride(s0, 3);
        step.gemm.stride_b2     = elem_stride(s1, 2);
        step.gemm.stride_b3     = elem_stride(s1, 3);
        step.gemm.stride_c2     = elem_stride(node, 2);
        step.gemm.stride_c3     = elem_stride(node, 3);
        step.gemm.batch_ne2     = ne12;
        step.gemm.batch_ne3     = ne13;
        step.gemm.r2            = r2;
        step.gemm.r3            = r3;
        step.gemm.alpha         = 1.0f;
        step.gemm.beta          = 0.0f;

        iluvatar_plan_step_meta meta = {};
        meta.node                    = node;
        meta.label = route == mul_mat_route::blas_f32_f32 ? "cublas_gemm_f32" : "cublas_gemm_f16";
        meta.id_num = k_blas_step_id;
        out_steps.push_back(step);
        out_meta.push_back(meta);
        *out_node_ws = 0;
        return true;
    }

    // 3. Optional cast of src1 (F32 -> F16) into workspace offset 0
    const bool use_f16_gemm = (route == mul_mat_route::blas_f16_cast_b || route == mul_mat_route::blas_q8_0_f16 ||
                               route == mul_mat_route::blas_q4_0_f16 || route == mul_mat_route::blas_q4_1_f16 ||
                               route == mul_mat_route::blas_q4_k_f16 || route == mul_mat_route::blas_q5_k_f16 ||
                               route == mul_mat_route::blas_q6_k_f16);
    size_t     tile_a_off   = 0;
    if (use_f16_gemm) {
        const iluvatar_bound_kernel * cast_b_k = find_kernel_by_id(kernels, "cpy_f32_to_f16_bs256");
        const uint32_t                b_rows   = static_cast<uint32_t>(ggml_nrows(s1));
        const uint32_t                b_gy     = static_cast<uint32_t>((K + 255) / 256);
        const int64_t                 b_d_s1   = K;
        const int64_t                 b_d_s2   = static_cast<int64_t>(K) * N;
        const int64_t                 b_d_s3   = b_d_s2 * ne12;
        const std::vector<iluvatar_launch_arg> fixed = {
            make_ptr_arg(b_base),
            make_ptr_arg(0),  // patched to ws + 0
            make_i32_arg(K),
            make_i32_arg(N),
            make_i32_arg(ne12),
            make_i64_arg(elem_stride(s1, 0)),
            make_i64_arg(elem_stride(s1, 1)),
            make_i64_arg(elem_stride(s1, 2)),
            make_i64_arg(elem_stride(s1, 3)),
            make_i64_arg(b_d_s1),
            make_i64_arg(b_d_s2),
            make_i64_arg(b_d_s3),
        };
        const size_t b_bytes = static_cast<size_t>(ggml_nelements(s1)) * sizeof(uint16_t);
        node_ws              = align_up(b_bytes, buffer_alignment, buffer_alignment);
        tile_a_off           = node_ws;
        if (!append_custom_kernel_step(cast_b_k, node, b_rows, b_gy, 1, fixed, /*ws_arg_idx=*/1, /*ws_arg_off=*/0,
                                       buffer_alignment, out_steps, out_args, out_meta, &node_ws)) {
            return false;
        }
    }

    // 4. F16 weight with cast B (single BLAS call, no weight dequant needed)
    if (route == mul_mat_route::blas_f16_cast_b) {
        iluvatar_plan_step step = {};
        step.kind               = iluvatar_step_kind::blas_gemm;
        step.gemm.a_addr        = a_base;
        step.gemm.b_addr        = 0;
        step.gemm.c_addr        = c_base;
        step.gemm.a_type        = ILUVATAR_BLAS_F16;
        step.gemm.b_type        = ILUVATAR_BLAS_F16;
        step.gemm.c_type        = ILUVATAR_BLAS_F32;
        step.gemm.m             = M;
        step.gemm.n             = N;
        step.gemm.k             = K;
        step.gemm.lda           = static_cast<int32_t>(elem_stride(s0, 1));
        step.gemm.ldb           = K;
        step.gemm.ldc           = static_cast<int32_t>(elem_stride(node, 1));
        step.gemm.stride_a2     = elem_stride(s0, 2);
        step.gemm.stride_a3     = elem_stride(s0, 3);
        step.gemm.stride_b2     = static_cast<int64_t>(K) * N;
        step.gemm.stride_b3     = static_cast<int64_t>(K) * N * ne12;
        step.gemm.stride_c2     = elem_stride(node, 2);
        step.gemm.stride_c3     = elem_stride(node, 3);
        step.gemm.batch_ne2     = ne12;
        step.gemm.batch_ne3     = ne13;
        step.gemm.r2            = r2;
        step.gemm.r3            = r3;
        step.gemm.alpha         = 1.0f;
        step.gemm.beta          = 0.0f;

        iluvatar_plan_step_meta meta = {};
        meta.node                    = node;
        meta.label                   = "cublas_gemm_f16";
        meta.id_num                  = k_blas_step_id;
        meta.gemm_b_uses_ws          = true;
        meta.gemm_b_ws_off           = 0;
        out_steps.push_back(step);
        out_meta.push_back(meta);
        *out_node_ws = node_ws;
        return true;
    }

    // 5. M-tiled weight cast/dequant into bounded workspace + BLAS GEMM (F16(PREC_F32), BF16, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K)
    const char * deq_id = route == mul_mat_route::blas_f16_cast_a_f32  ? "dequant_f16_to_f32_bs256" :
                          route == mul_mat_route::blas_bf16_cast_a_f32 ? "dequant_bf16_to_f32_bs256" :
                          route == mul_mat_route::blas_q8_0_f16        ? "dequant_q8_0_to_f16_bs256" :
                          route == mul_mat_route::blas_q8_0_f32        ? "dequant_q8_0_to_f32_bs256" :
                          route == mul_mat_route::blas_q4_0_f16        ? "dequant_q4_0_to_f16_bs256" :
                          route == mul_mat_route::blas_q4_0_f32        ? "dequant_q4_0_to_f32_bs256" :
                          route == mul_mat_route::blas_q4_1_f16        ? "dequant_q4_1_to_f16_bs256" :
                          route == mul_mat_route::blas_q4_1_f32        ? "dequant_q4_1_to_f32_bs256" :
                          route == mul_mat_route::blas_q4_k_f16        ? "dequant_q4_k_to_f16_bs256" :
                          route == mul_mat_route::blas_q4_k_f32        ? "dequant_q4_k_to_f32_bs256" :
                          route == mul_mat_route::blas_q5_k_f16        ? "dequant_q5_k_to_f16_bs256" :
                          route == mul_mat_route::blas_q5_k_f32        ? "dequant_q5_k_to_f32_bs256" :
                          route == mul_mat_route::blas_q6_k_f16        ? "dequant_q6_k_to_f16_bs256" :
                                                                         "dequant_q6_k_to_f32_bs256";
    const iluvatar_bound_kernel * deq_k     = find_kernel_by_id(kernels, deq_id);
    const size_t                  tile_es   = use_f16_gemm ? sizeof(uint16_t) : sizeof(float);
    const enum iluvatar_blas_dtype gemm_dt  = use_f16_gemm ? ILUVATAR_BLAS_F16 : ILUVATAR_BLAS_F32;
    const int32_t                 max_tm    = static_cast<int32_t>(
        std::max<size_t>(1, k_mm_tile_ws_budget / (static_cast<size_t>(K) * tile_es)));
    const int32_t                 tile_m    = std::min(M, max_tm);
    const size_t                  tile_sz   = static_cast<size_t>(tile_m) * static_cast<size_t>(K) * tile_es;
    node_ws = std::max(node_ws, tile_a_off + align_up(tile_sz, buffer_alignment, buffer_alignment));

    const int64_t a_row_st    = ggml_is_quantized(s0->type) ? static_cast<int64_t>(s0->nb[1]) : elem_stride(s0, 1);
    const int64_t b_s2_eff    = use_f16_gemm ? static_cast<int64_t>(K) * N : elem_stride(s1, 2);
    const int64_t b_s3_eff    = use_f16_gemm ? static_cast<int64_t>(K) * N * ne12 : elem_stride(s1, 3);
    const int32_t b_ldb_eff   = use_f16_gemm ? K : static_cast<int32_t>(elem_stride(s1, 1));
    const size_t  b_es_eff    = use_f16_gemm ? sizeof(uint16_t) : sizeof(float);
    const int64_t c_s2        = elem_stride(node, 2);
    const int64_t c_s3        = elem_stride(node, 3);
    const int32_t c_ldc       = static_cast<int32_t>(elem_stride(node, 1));
    const uint32_t deq_gy     = static_cast<uint32_t>((K + 255) / 256);

    for (int32_t i03 = 0; i03 < ne03; ++i03) {
        for (int32_t i02 = 0; i02 < ne02; ++i02) {
            const uint64_t a_slice = a_base + static_cast<uint64_t>(i03) * s0->nb[3] +
                                     static_cast<uint64_t>(i02) * s0->nb[2];
            const size_t   b_slice_bytes =
                static_cast<size_t>(static_cast<int64_t>(i03) * r3 * b_s3_eff +
                                    static_cast<int64_t>(i02) * r2 * b_s2_eff) *
                b_es_eff;
            const uint64_t c_slice =
                c_base + static_cast<uint64_t>(static_cast<int64_t>(i03) * r3 * c_s3 +
                                               static_cast<int64_t>(i02) * r2 * c_s2) *
                             sizeof(float);

            for (int32_t m0 = 0; m0 < M; m0 += tile_m) {
                const int32_t  tm     = std::min(tile_m, M - m0);
                const uint64_t a_tile = a_slice + static_cast<uint64_t>(m0) * s0->nb[1];
                const std::vector<iluvatar_launch_arg> fixed = {
                    make_ptr_arg(a_tile),
                    make_ptr_arg(0),  // patched to ws + tile_a_off
                    make_i32_arg(K),
                    make_i64_arg(a_row_st),
                    make_i64_arg(K),
                };
                if (!append_custom_kernel_step(deq_k, node, static_cast<uint32_t>(tm), deq_gy, 1, fixed,
                                               /*ws_arg_idx=*/1, tile_a_off, buffer_alignment, out_steps, out_args,
                                               out_meta, &node_ws)) {
                    return false;
                }

                iluvatar_plan_step step = {};
                step.kind               = iluvatar_step_kind::blas_gemm;
                step.gemm.a_addr        = 0;
                step.gemm.b_addr        = use_f16_gemm ? 0 : (b_base + b_slice_bytes);
                step.gemm.c_addr        = c_slice + static_cast<uint64_t>(m0) * sizeof(float);
                step.gemm.a_type        = gemm_dt;
                step.gemm.b_type        = gemm_dt;
                step.gemm.c_type        = ILUVATAR_BLAS_F32;
                step.gemm.m             = tm;
                step.gemm.n             = N;
                step.gemm.k             = K;
                step.gemm.lda           = K;
                step.gemm.ldb           = b_ldb_eff;
                step.gemm.ldc           = c_ldc;
                step.gemm.stride_a2     = 0;
                step.gemm.stride_a3     = 0;
                step.gemm.stride_b2     = b_s2_eff;
                step.gemm.stride_b3     = b_s3_eff;
                step.gemm.stride_c2     = c_s2;
                step.gemm.stride_c3     = c_s3;
                step.gemm.batch_ne2     = r2;
                step.gemm.batch_ne3     = r3;
                step.gemm.r2            = r2;
                step.gemm.r3            = r3;
                step.gemm.alpha         = 1.0f;
                step.gemm.beta          = 0.0f;

                iluvatar_plan_step_meta meta = {};
                meta.node                    = node;
                meta.label                   = use_f16_gemm ? "cublas_gemm_f16_tile" : "cublas_gemm_f32_tile";
                meta.id_num                  = k_blas_step_id;
                meta.gemm_a_uses_ws          = true;
                meta.gemm_a_ws_off           = tile_a_off;
                meta.gemm_b_uses_ws          = use_f16_gemm;
                meta.gemm_b_ws_off           = b_slice_bytes;
                out_steps.push_back(step);
                out_meta.push_back(meta);
            }
        }
    }

    *out_node_ws = node_ws;
    return true;
}

bool try_append_flash_attn_splitkv(const std::vector<iluvatar_bound_kernel> & kernels, const ggml_tensor * node,
                                   size_t buffer_alignment, std::vector<iluvatar_plan_step> & out_steps,
                                   std::vector<iluvatar_launch_arg> & out_args,
                                   std::vector<iluvatar_plan_step_meta> & out_meta, size_t * out_node_ws) {
    const ggml_tensor * q     = node->src[0];
    const ggml_tensor * kt    = node->src[1];
    const ggml_tensor * vt    = node->src[2];
    const ggml_tensor * mask  = node->src[3];
    const ggml_tensor * sinks = node->src[4];
    if (q == nullptr || kt == nullptr || vt == nullptr) {
        return false;
    }
    const int64_t head_dim = q->ne[0];
    const int64_t n_q      = q->ne[1];
    const int64_t n_head   = q->ne[2];
    const int64_t n_stream = q->ne[3];
    const int64_t n_kv     = kt->ne[1];
    if (n_q > 4 || n_kv < 512 || (head_dim != 64 && head_dim != 128 && head_dim != 256)) {
        return false;
    }

    const char * split_id = head_dim == 64 ? "flash_attn_splitkv_d64" :
                            head_dim == 128 ? "flash_attn_splitkv_d128" : "flash_attn_splitkv_d256";
    const char * comb_id  = head_dim == 64 ? "flash_attn_combine_d64" :
                            head_dim == 128 ? "flash_attn_combine_d128" : "flash_attn_combine_d256";
    const iluvatar_bound_kernel * split_k = find_kernel_by_id(kernels, split_id);
    const iluvatar_bound_kernel * comb_k  = find_kernel_by_id(kernels, comb_id);
    if (split_k == nullptr || comb_k == nullptr) {
        return false;
    }

    const int32_t target_splits = n_kv >= 2048 ? 16 : 8;
    const int32_t max_splits    = static_cast<int32_t>(std::min<int64_t>(16, n_kv / 64));
    const int32_t n_splits      = std::min(target_splits, max_splits);
    if (n_splits < 2) {
        return false;
    }

    constexpr size_t k_splitkv_ws_budget = 16u * 1024u * 1024u;
    const uint64_t   total_rows          = static_cast<uint64_t>(n_stream) * static_cast<uint64_t>(n_head) *
                                           static_cast<uint64_t>(n_q);
    const uint64_t   ws_floats           = total_rows * static_cast<uint64_t>(n_splits) *
                                           static_cast<uint64_t>(head_dim + 2);
    const size_t     ws_bytes            = static_cast<size_t>(ws_floats * sizeof(float));
    if (ws_bytes == 0 || ws_bytes > k_splitkv_ws_budget) {
        return false;
    }

    const uint64_t q_ptr     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(q->data));
    const uint64_t k_ptr     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kt->data));
    const uint64_t v_ptr     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vt->data));
    const uint64_t m_ptr     = mask != nullptr ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(mask->data)) : q_ptr;
    const uint64_t s_ptr     = sinks != nullptr ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(sinks->data)) : q_ptr;
    const uint64_t d_ptr     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(node->data));
    const float    scale     = ggml_get_op_params_f32(node, 0);
    const float    max_bias  = ggml_get_op_params_f32(node, 1);
    const float    softcap   = ggml_get_op_params_f32(node, 2);
    const float    eff_scale = softcap != 0.0f ? (scale / softcap) : scale;
    const uint32_t hl2       = 1u << static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(n_head))));
    const float    m0_exp    = -(max_bias) / static_cast<float>(hl2);
    const float    m1_exp    = -(max_bias * 0.5f) / static_cast<float>(hl2);

    size_t node_ws = align_up(ws_bytes, buffer_alignment, buffer_alignment);

    const std::vector<iluvatar_launch_arg> split_args = {
        make_ptr_arg(q_ptr),
        make_ptr_arg(k_ptr),
        make_ptr_arg(v_ptr),
        make_ptr_arg(m_ptr),
        make_ptr_arg(0),  // ws_ptr patched to ws + 0
        make_i32_arg(static_cast<int32_t>(n_q)),
        make_i32_arg(static_cast<int32_t>(n_head)),
        make_i32_arg(static_cast<int32_t>(n_stream)),
        make_i32_arg(static_cast<int32_t>(n_kv)),
        make_i32_arg(n_splits),
        make_i32_arg(static_cast<int32_t>(n_head / kt->ne[2])),
        make_i32_arg(static_cast<int32_t>(n_stream / kt->ne[3])),
        make_i32_arg(static_cast<int32_t>(n_head / vt->ne[2])),
        make_i32_arg(static_cast<int32_t>(n_stream / vt->ne[3])),
        make_i32_arg(mask != nullptr ? static_cast<int32_t>(mask->ne[2]) : 1),
        make_i32_arg(mask != nullptr ? static_cast<int32_t>(mask->ne[3]) : 1),
        make_i64_arg(elem_stride(q, 1)),
        make_i64_arg(elem_stride(q, 2)),
        make_i64_arg(elem_stride(q, 3)),
        make_i64_arg(elem_stride(kt, 1)),
        make_i64_arg(elem_stride(kt, 2)),
        make_i64_arg(elem_stride(kt, 3)),
        make_i64_arg(elem_stride(vt, 1)),
        make_i64_arg(elem_stride(vt, 2)),
        make_i64_arg(elem_stride(vt, 3)),
        make_i64_arg(mask != nullptr ? elem_stride(mask, 1) : 0),
        make_i64_arg(mask != nullptr ? elem_stride(mask, 2) : 0),
        make_i64_arg(mask != nullptr ? elem_stride(mask, 3) : 0),
        make_i32_arg(mask != nullptr ? 1 : 0),
        make_f32_arg(eff_scale),
        make_f32_arg(max_bias),
        make_f32_arg(softcap),
        make_i32_arg(static_cast<int32_t>(hl2)),
        make_f32_arg(m0_exp),
        make_f32_arg(m1_exp),
    };
    const std::vector<iluvatar_launch_arg> comb_args = {
        make_ptr_arg(0),  // ws_ptr patched to ws + 0
        make_ptr_arg(s_ptr),
        make_ptr_arg(d_ptr),
        make_i32_arg(static_cast<int32_t>(n_q)),
        make_i32_arg(static_cast<int32_t>(n_head)),
        make_i32_arg(static_cast<int32_t>(n_stream)),
        make_i32_arg(n_splits),
        make_i64_arg(elem_stride(node, 1)),
        make_i64_arg(elem_stride(node, 2)),
        make_i64_arg(elem_stride(node, 3)),
        make_i32_arg(sinks != nullptr ? 1 : 0),
    };

    const size_t saved_steps = out_steps.size();
    const size_t saved_args  = out_args.size();
    const size_t saved_meta  = out_meta.size();

    if (!append_custom_kernel_step(split_k, node, static_cast<uint32_t>(n_splits), static_cast<uint32_t>(n_head),
                                   static_cast<uint32_t>(n_stream), split_args, /*ws_arg_idx=*/4, /*ws_arg_off=*/0,
                                   buffer_alignment, out_steps, out_args, out_meta, &node_ws) ||
        !append_custom_kernel_step(comb_k, node, static_cast<uint32_t>(n_q), static_cast<uint32_t>(n_head),
                                   static_cast<uint32_t>(n_stream), comb_args, /*ws_arg_idx=*/0, /*ws_arg_off=*/0,
                                   buffer_alignment, out_steps, out_args, out_meta, &node_ws)) {
        out_steps.resize(saved_steps);
        out_args.resize(saved_args);
        out_meta.resize(saved_meta);
        return false;
    }

    *out_node_ws = node_ws;
    return true;
}

}  // namespace

bool iluvatar_supports_op(const std::vector<iluvatar_bound_kernel> & kernels, const iluvatar_blas_v1 * blas,
                          ggml_backend_buffer_type_t own_buft, const ggml_tensor * op) {
    if (op == nullptr) {
        return false;
    }
    if (ggml_op_is_empty(op->op) || ggml_is_empty(op)) {
        return true;
    }
    if (!flagos_core_buffer_usable(op, own_buft, /*accepts_host_buffers=*/false)) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (op->src[i] != nullptr && !flagos_core_buffer_usable(op->src[i], own_buft, /*accepts_host_buffers=*/false)) {
            return false;
        }
    }
    if (op->op == GGML_OP_MUL_MAT) {
        return choose_mul_mat_route(kernels, blas, op) != mul_mat_route::none;
    }
    return find_bound_kernel_only(kernels, own_buft, op) != nullptr;
}

bool iluvatar_plan_append_node(const std::vector<iluvatar_bound_kernel> & kernels, const iluvatar_blas_v1 * blas,
                               ggml_backend_buffer_type_t own_buft, const ggml_tensor * node, size_t buffer_alignment,
                               std::vector<iluvatar_plan_step> & out_steps,
                               std::vector<iluvatar_launch_arg> & out_args,
                               std::vector<iluvatar_plan_step_meta> & out_meta, size_t * out_node_ws) {
    if (node == nullptr || out_node_ws == nullptr) {
        return false;
    }
    if (!flagos_core_buffer_usable(node, own_buft, /*accepts_host_buffers=*/false)) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (node->src[i] != nullptr &&
            !flagos_core_buffer_usable(node->src[i], own_buft, /*accepts_host_buffers=*/false)) {
            return false;
        }
    }
    if (node->op == GGML_OP_MUL_MAT) {
        return append_mul_mat_steps(kernels, blas, node, buffer_alignment, out_steps, out_args, out_meta, out_node_ws);
    }

    const iluvatar_bound_kernel * bk = find_bound_kernel_only(kernels, own_buft, node);
    if (bk == nullptr) {
        return false;
    }
    if (node->op == GGML_OP_FLASH_ATTN_EXT &&
        try_append_flash_attn_splitkv(kernels, node, buffer_alignment, out_steps, out_args, out_meta, out_node_ws)) {
        return true;
    }
    iluvatar_plan_step      step = {};
    step.kind                    = iluvatar_step_kind::kernel;
    iluvatar_plan_step_meta meta = {};
    size_t                  ws   = 0;
    if (!build_kernel_step_internal(bk, node, buffer_alignment, out_args, &step.launch, &meta, &ws)) {
        return false;
    }
    out_steps.push_back(step);
    out_meta.push_back(meta);
    *out_node_ws = ws;
    return true;
}
