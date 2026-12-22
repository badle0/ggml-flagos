// The MoE router's kernels (Qwen3.6-35B-A3B, build_moe_ffn in src/llama-graph.cpp): the contracts soft_max.f32,
// argsort.f32, sum_rows.f32, clamp.f32 and div.f32 (core/flagos-spacemit-ops.cpp).
//
// The references follow ggml-cpu's own code (ggml/src/ggml-cpu/ops.cpp, binary-ops.cpp, vec.h), with the rows split
// over the tiles as ggml-cpu splits them over its threads; each output row comes from one source row on one tile, so
// the result does not depend on the number of tiles. ARGSORT, CLAMP and DIV are ggml-cpu's bits; SUM_ROWS is where
// ggml-cpu sums in double (not with Accelerate, vDSP_sve); SOFT_MAX is ggml-cpu's scalar loop, whose exp and sum
// ggml-cpu vectorizes on most hosts (ggml_vec_soft_max_f32), so it is close but not its bits.
// In the reference implementation, one row is one tile's work: a single token's softmax or sort (one row of 256
// experts) runs on one tile.
//
// The earlier RVV variants are SpacemiT's ggml-spacemit (branch mtmd-backend @ ddfb41ddc,
// ggml/src/ggml-spacemit/rvv_kernels.cpp): forward_soft_max_plain_f32 (4467-4545) with rvv_softmax_exp_inplace_f32
// (232-245), reduce_sum_f32m2_vlen1024 (136-140) and rvv_expf_approx_f32m2 (143-180), the last three in
// flagos-spacemit-rvv-math.h; forward_sum_rows<float> (3128-3208). DIV runs flagos-spacemit-rvv-kernels.cpp's
// forward_binary (4e782bc), as ADD and MUL do. ARGSORT ports SpacemiT's 256-expert RVV e32m8 rank-sort
// (branch mtmd-backend @ a6d4a241, ggml/src/ggml-spacemit/scalar_kernels.cpp forward_argsort_f32) for single-row
// descending [256, 1] across 8 tiles on VLEN=1024, preserving exact std::sort fallback on ties, signed-zero pairs,
// duplicate infinities, or any NaN, and propagating collective spacemit_tile_sync() failures cleanly. Changes, each
// marked "flagos": the row range comes from the tile; SOFT_MAX takes the maximum of the scaled row (the fork scaled the
// source's maximum, wrong for a negative scale); SUM_ROWS accumulates tail-undisturbed (_tu), since its last pass of
// fewer than VLMAX elements left the other lanes undefined and the reduction reads every lane. CLAMP has no RVV body in
// the fork (scalar_kernels.cpp: std::min and std::max, which keeps a NaN where ggml-cpu's macros give the upper bound),
// so the reference runs there.

#include "flagos-spacemit-moe.h"

#include "flagos-spacemit-kernels.h"  // spacemit_use_reference

#if defined(GGML_FLAGOS_SPACEMIT_RVV)
#    include "flagos-spacemit-rvv-kernels.h"  // forward_binary

#    include <riscv_vector.h>

#    include "flagos-spacemit-rvv-math.h"  // the exp, sum and softmax helpers
#endif

#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

namespace {

// FLAGOS_SPACEMIT_ARGSORT_STATS=<path|stderr|1> (diagnostic/test, opt-in): when set and non-empty, counts argsort.f32
// calls on tile 0 in process-global counters shared across streams and flushes a summary line on stream destroy
// (stderr for "1", "stderr", "-"; otherwise appended to <path>). When unset, the disabled path still performs a cached
// switch check on tile 0 per invocation and an atomic exchange on stream teardown; keep unset during throughput runs.
struct argsort_stats_path_state {
    std::mutex  mutex;
    std::string path;
};

argsort_stats_path_state & argsort_stats_path_store() {
    static auto * s = new argsort_stats_path_state;  // never destroyed: a stream may be destroyed during exit
    return *s;
}

int parse_argsort_stats() {
    const char *                v  = std::getenv("FLAGOS_SPACEMIT_ARGSORT_STATS");
    auto &                      ps = argsort_stats_path_store();
    std::lock_guard<std::mutex> lock(ps.mutex);
    ps.path = v != nullptr ? v : "";
    return ps.path.empty() ? 0 : 1;
}

struct argsort_stats_counters {
    std::atomic<uint64_t> total{ 0 };
    std::atomic<uint64_t> eligible{ 0 };
    std::atomic<uint64_t> fast_completed{ 0 };
    std::atomic<uint64_t> tie_nan_fallback{ 0 };
    std::atomic<uint64_t> sync_ref_fallback{ 0 };
    std::atomic<uint64_t> sync_error{ 0 };
    std::atomic<uint64_t> non_eligible{ 0 };
};

argsort_stats_counters g_argsort_stats;

// row ir of a tensor with ne[1..3] rows, as ggml-cpu numbers them
void row_index(int64_t ir, const ggml_tensor * t, int64_t & i1, int64_t & i2, int64_t & i3) {
    i3 = ir / (t->ne[2] * t->ne[1]);
    i2 = (ir - i3 * t->ne[2] * t->ne[1]) / t->ne[1];
    i1 = ir - i3 * t->ne[2] * t->ne[1] - i2 * t->ne[1];
}

// ops.cpp ggml_compute_forward_soft_max_f32 without a mask or sinks: the row copied and scaled (ggml_vec_cpy_f32,
// ggml_vec_scale_f32), its maximum (ggml_vec_max_f32), exp(x - max) summed in double (ggml_float) (the scalar tail of
// ggml_vec_soft_max_f32), then one multiply by 1/sum as a float (ggml_vec_scale_f32)
void soft_max_f32_ref(const spacemit_tile & tile, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_TENSOR_UNARY_OP_LOCALS

    float scale;
    std::memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    int64_t ir0, ir1;
    tile_range(ne01 * ne02 * ne03, tile, ir0, ir1);
    for (int64_t ir = ir0; ir < ir1; ++ir) {
        int64_t i1, i2, i3;
        row_index(ir, src0, i1, i2, i3);
        const float * sp = (const float *) ((const char *) src0->data + i1 * nb01 + i2 * nb02 + i3 * nb03);
        float *       dp = (float *) ((char *) dst->data + i1 * nb1 + i2 * nb2 + i3 * nb3);

        for (int64_t i = 0; i < ne00; ++i) {
            dp[i] = sp[i] * scale;
        }
        float max = -INFINITY;
        for (int64_t i = 0; i < ne00; ++i) {
            max = MAX(max, dp[i]);
        }
        double     sum = 0.0;
        for (int64_t i = 0; i < ne00; ++i) {
            const float val = expf(dp[i] - max);
            sum += (double) val;
            dp[i] = val;
        }
        sum             = 1.0 / sum;
        const float inv = (float) sum;
        for (int64_t i = 0; i < ne00; ++i) {
            dp[i] *= inv;
        }
    }
}

// ops.cpp ggml_compute_forward_argsort_f32: the indices sorted by std::sort with ggml-cpu's comparator, so ties and
// NaNs come out in ggml-cpu's order (the same library sort on the same comparisons)
struct argsort_cmp {
    const float * data;
    bool          desc;

    bool operator()(int32_t a, int32_t b) const { return desc ? data[a] > data[b] : data[a] < data[b]; }
};

void argsort_f32_ref(const spacemit_tile & tile, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_TENSOR_UNARY_OP_LOCALS

    const bool desc = ggml_get_op_params_i32(dst, 0) == GGML_SORT_ORDER_DESC;

    int64_t ir0, ir1;
    tile_range(ne01 * ne02 * ne03, tile, ir0, ir1);
    for (int64_t ir = ir0; ir < ir1; ++ir) {
        int64_t i1, i2, i3;
        row_index(ir, src0, i1, i2, i3);
        const float * x = (const float *) ((const char *) src0->data + i1 * nb01 + i2 * nb02 + i3 * nb03);
        int32_t *     y = (int32_t *) ((char *) dst->data + i1 * nb1 + i2 * nb2 + i3 * nb3);
        for (int64_t j = 0; j < ne0; j++) {
            y[j] = (int32_t) j;
        }
        if (desc) {
            std::sort(y, y + ne0, argsort_cmp{ x, true });
        } else {
            std::sort(y, y + ne0, argsort_cmp{ x, false });
        }
    }
}

#if (defined(GGML_FLAGOS_SPACEMIT_RVV) && defined(__riscv_v) && defined(__riscv_v_intrinsic) && \
     defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64) ||                                  \
    defined(GGML_FLAGOS_SPACEMIT_HOST_TEST_DEVICE)

enum class argsort_rank_result {
    completed,
    fallback,
    sync_error,
};

// flagos: 256-expert single-row descending rank-sort across 8 concurrent tiles (ported from SpacemiT's
// scalar_kernels.cpp forward_argsort_f32). Each tile computes 32 ranks and whether any of its 32 elements has
// eq_count != 1 (ties, -0.0f/+0.0f pair, duplicate +-inf, or any NaN). Two collective barriers exchange the
// per-tile tie flags via y[0..7] before either scattering the unique permutation or falling back to tile-0 std::sort.
template <typename ComputeRanks>
inline argsort_rank_result argsort_256_desc_8tile(spacemit_tile & tile, const float * x, int32_t * y,
                                                  ComputeRanks && compute_ranks) {
    int32_t    ranks[32];
    const int  first = static_cast<int>(tile.ith) * 32;
    const bool tied  = compute_ranks(x, first, ranks);

    // Preserve std::sort's tie ordering when the ranks are not unique.
    y[tile.ith] = tied ? 1 : 0;
    if (!spacemit_tile_sync(tile)) {
        return argsort_rank_result::sync_error;
    }
    bool fallback = false;
    for (int j = 0; j < 8; ++j) {
        fallback |= (y[j] != 0);
    }
    if (!spacemit_tile_sync(tile)) {
        return argsort_rank_result::sync_error;
    }
    if (!fallback) {
        for (int j = 0; j < 32; ++j) {
            y[ranks[j]] = first + j;
        }
        return argsort_rank_result::completed;
    }
    return argsort_rank_result::fallback;
}

#    if defined(GGML_FLAGOS_SPACEMIT_RVV) && defined(__riscv_v) && defined(__riscv_v_intrinsic) && \
        defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
inline bool compute_ranks_rvv_256(const float * x, int first, int32_t (&ranks)[32]) {
    const vfloat32m8_t scores = __riscv_vle32_v_f32m8(x, 256);
    bool               tied   = false;
    for (int i = 0; i < 32; ++i) {
        const vbool4_t gt = __riscv_vmfgt_vf_f32m8_b4(scores, x[first + i], 256);
        const vbool4_t eq = __riscv_vmfeq_vf_f32m8_b4(scores, x[first + i], 256);
        ranks[i]          = static_cast<int32_t>(__riscv_vcpop_m_b4(gt, 256));
        tied |= __riscv_vcpop_m_b4(eq, 256) != 1;
    }
    return tied;
}
#    elif defined(GGML_FLAGOS_SPACEMIT_HOST_TEST_DEVICE)
// Host-test-only switch honoring GGML_FLAGOS_KERNEL_VARIANTS=0 (spacemit_use_reference() always returns true off RVV).
bool argsort_host_use_reference() {
    static std::atomic<int>      value{ 0 };
    static std::atomic<uint32_t> seen{ 0 };
    return spacemit_cached_switch(value, seen, []() {
               const char * v = std::getenv("GGML_FLAGOS_KERNEL_VARIANTS");
               return (v != nullptr && std::strcmp(v, "0") == 0) ? 1 : 0;
           }) != 0;
}

// Host-test-only IEEE-754 equivalent of compute_ranks_rvv_256 so non-RISC-V hosts exercise the exact
// 8-tile barrier, tie/NaN/signed-zero/inf fallback, and collective sync-failure logic.
inline bool compute_ranks_scalar_256(const float * x, int first, int32_t (&ranks)[32]) {
    bool tied = false;
    for (int i = 0; i < 32; ++i) {
        const float val = x[first + i];
        int32_t     gt  = 0;
        int32_t     eq  = 0;
        for (int k = 0; k < 256; ++k) {
            gt += (x[k] > val) ? 1 : 0;
            eq += (x[k] == val) ? 1 : 0;
        }
        ranks[i] = gt;
        tied |= (eq != 1);
    }
    return tied;
}
#    endif

#endif

// ops.cpp ggml_compute_forward_sum_rows_f32 with vec.h's ggml_vec_sum_f32: the row summed in double (ggml_float) in order
void sum_rows_f32_ref(const spacemit_tile & tile, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_TENSOR_UNARY_OP_LOCALS

    int64_t ir0, ir1;
    tile_range(ne01 * ne02 * ne03, tile, ir0, ir1);
    for (int64_t ir = ir0; ir < ir1; ++ir) {
        int64_t i1, i2, i3;
        row_index(ir, src0, i1, i2, i3);
        const float * x   = (const float *) ((const char *) src0->data + i1 * nb01 + i2 * nb02 + i3 * nb03);
        double        sum = 0.0;
        for (int64_t i = 0; i < ne00; ++i) {
            sum += (double) x[i];
        }
        *(float *) ((char *) dst->data + i1 * nb1 + i2 * nb2 + i3 * nb3) = (float) sum;
    }
}

// ops.cpp ggml_compute_forward_clamp_f32: MAX(MIN(x, max), min) with ggml's macros, so a NaN gives max
void clamp_f32_ref(const spacemit_tile & tile, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_TENSOR_UNARY_OP_LOCALS

    float mn;
    float mx;
    std::memcpy(&mn, (const float *) dst->op_params + 0, sizeof(float));
    std::memcpy(&mx, (const float *) dst->op_params + 1, sizeof(float));

    int64_t ir0, ir1;
    tile_range(ne01 * ne02 * ne03, tile, ir0, ir1);
    for (int64_t ir = ir0; ir < ir1; ++ir) {
        int64_t i1, i2, i3;
        row_index(ir, src0, i1, i2, i3);
        const float * x = (const float *) ((const char *) src0->data + i1 * nb01 + i2 * nb02 + i3 * nb03);
        float *       y = (float *) ((char *) dst->data + i1 * nb1 + i2 * nb2 + i3 * nb3);
        for (int64_t i = 0; i < ne00; ++i) {
            y[i] = MAX(MIN(x[i], mx), mn);
        }
    }
}

// binary-ops.cpp apply_binary_op with op_div, F32: src1 repeats over src0 in every dimension (the loop of
// flagos-spacemit-kernels.cpp's binary_f32_ref). One IEEE division per element, so ggml-cpu's bits on every path
void div_f32_ref(const spacemit_tile & tile, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    GGML_TENSOR_BINARY_OP_LOCALS

    const bool src1_contiguous_rows = ggml_is_contiguous_rows(src1);
    int64_t    ir0, ir1;
    tile_range(ne01 * ne02 * ne03, tile, ir0, ir1);
    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir / (ne02 * ne01);
        const int64_t i02 = (ir - i03 * ne02 * ne01) / ne01;
        const int64_t i01 = ir - i03 * ne02 * ne01 - i02 * ne01;
        const int64_t i13 = i03 % ne13;
        const int64_t i12 = i02 % ne12;
        const int64_t i11 = i01 % ne11;

        float *       z = (float *) ((char *) dst->data + i03 * nb3 + i02 * nb2 + i01 * nb1);
        const float * x = (const float *) ((const char *) src0->data + i03 * nb03 + i02 * nb02 + i01 * nb01);
        const char *  y = (const char *) src1->data + i13 * nb13 + i12 * nb12 + i11 * nb11;
        if (src1_contiguous_rows) {
            for (int64_t r = 0; r < ne00 / ne10; ++r) {
                for (int64_t i = 0; i < ne10; ++i) {
                    z[r * ne10 + i] = x[r * ne10 + i] / ((const float *) y)[i];
                }
            }
        } else {
            for (int64_t i = 0; i < ne0; ++i) {
                z[i] = x[i] / *(const float *) (y + (i % ne10) * nb10);
            }
        }
    }
}

#if defined(GGML_FLAGOS_SPACEMIT_RVV)

// forward_soft_max_plain_f32
void soft_max_f32_rvv(const spacemit_tile & tile, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    ggml_tensor *       dst  = op;

    GGML_TENSOR_UNARY_OP_LOCALS

    float scale;
    std::memcpy(&scale, (const float *) op->op_params + 0, sizeof(float));

    const int64_t ncols = ne00;
    int64_t       row0, row1;
    tile_range(ne01 * ne02 * ne03, tile, row0, row1);  // flagos: the tile's rows

    for (int64_t row = row0; row < row1; row++) {
        const int64_t i03 = row / (ne02 * ne01);
        const int64_t i02 = (row - i03 * ne02 * ne01) / ne01;
        const int64_t i01 = row - i03 * ne02 * ne01 - i02 * ne01;

        const float * src_row = (const float *) ((const char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03);
        float *       dst_row = (float *) ((char *) dst->data + i01 * nb1 + i02 * nb2 + i03 * nb3);

        // copy src*scale into dst
        {
            int64_t       n  = ncols;
            const float * sp = src_row;
            float *       dp = dst_row;
            while (n > 0) {
                const size_t vl = __riscv_vsetvl_e32m4(n);
                vfloat32m4_t v  = __riscv_vle32_v_f32m4(sp, vl);
                v               = __riscv_vfmul_vf_f32m4(v, scale, vl);
                __riscv_vse32_v_f32m4(dp, v, vl);
                sp += vl;
                dp += vl;
                n -= vl;
            }
        }
        // flagos: the maximum of the scaled row, after the copy (the fork took the source's and scaled it)
        float max_val = -INFINITY;
        {
            int64_t       n = ncols;
            const float * p = dst_row;
            while (n > 0) {
                const size_t vl      = __riscv_vsetvl_e32m4(n);
                vfloat32m4_t v       = __riscv_vle32_v_f32m4(p, vl);
                vfloat32m1_t red     = __riscv_vfredmax_vs_f32m4_f32m1(v, __riscv_vfmv_v_f_f32m1(-INFINITY, 1), vl);
                float        cur_max = __riscv_vfmv_f_s_f32m1_f32(red);
                if (cur_max > max_val) {
                    max_val = cur_max;
                }
                p += vl;
                n -= vl;
            }
        }
        const float sum = rvv_softmax_exp_inplace_f32(dst_row, ncols, max_val);

        // normalize
        const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        {
            int64_t n  = ncols;
            float * dp = dst_row;
            while (n > 0) {
                const size_t vl = __riscv_vsetvl_e32m4(n);
                vfloat32m4_t v  = __riscv_vle32_v_f32m4(dp, vl);
                v               = __riscv_vfmul_vf_f32m4(v, inv_sum, vl);
                __riscv_vse32_v_f32m4(dp, v, vl);
                dp += vl;
                n -= vl;
            }
        }
    }
}

// forward_sum_rows<float>
void sum_rows_f32_rvv(const spacemit_tile & tile, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    ggml_tensor *       dst  = op;

    GGML_TENSOR_UNARY_OP_LOCALS

    int64_t ir_start, ir_end;
    tile_range(ne01 * ne02 * ne03, tile, ir_start, ir_end);  // flagos: the tile's rows

    for (int64_t ir = ir_start; ir < ir_end; ir++) {
        const int64_t i3 = ir / (ne02 * ne01);
        const int64_t i2 = (ir - i3 * ne02 * ne01) / ne01;
        const int64_t i1 = (ir - i3 * ne02 * ne01 - i2 * ne01);

        const float * src_row = (const float *) ((const char *) src0->data + i1 * nb01 + i2 * nb02 + i3 * nb03);
        float *       dst_row = (float *) ((char *) op->data + i1 * nb1 + i2 * nb2 + i3 * nb3);

        size_t        gvl     = __riscv_vsetvlmax_e32m4();
        vfloat32m4_t  acc_vec = __riscv_vfmv_v_f_f32m4(0.0f, gvl);
        int64_t       length  = ne00;
        const float * p_data  = src_row;

        while (length > 0) {
            size_t       vl  = __riscv_vsetvl_e32m4(length);
            vfloat32m4_t vec = __riscv_vle32_v_f32m4(p_data, vl);
            acc_vec          = __riscv_vfadd_vv_f32m4_tu(acc_vec, acc_vec, vec, vl);  // flagos: tail-undisturbed
            p_data += vl;
            length -= vl;
        }

        gvl                 = __riscv_vsetvlmax_e32m1();
        vfloat32m1_t zero_v = __riscv_vfmv_v_f_f32m1(0.0f, gvl);
        vfloat32m1_t sum_v  = __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m4_f32m1(acc_vec, 0),
                                                     __riscv_vget_v_f32m4_f32m1(acc_vec, 1), gvl);
        sum_v               = __riscv_vfadd_vv_f32m1(sum_v, __riscv_vget_v_f32m4_f32m1(acc_vec, 2), gvl);
        sum_v               = __riscv_vfadd_vv_f32m1(sum_v, __riscv_vget_v_f32m4_f32m1(acc_vec, 3), gvl);
        sum_v               = __riscv_vfredusum_vs_f32m1_f32m1(sum_v, zero_v, gvl);
        dst_row[0]          = __riscv_vfmv_f_s_f32m1_f32(sum_v);
    }
}

#endif  // GGML_FLAGOS_SPACEMIT_RVV

}  // namespace

bool spacemit_kernel_soft_max_f32(spacemit_tile * tile_p, ggml_tensor * dst) {
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
    if (!spacemit_use_reference()) {
        soft_max_f32_rvv(*tile_p, dst);
        return true;
    }
#endif
    soft_max_f32_ref(*tile_p, dst);
    return true;
}

bool spacemit_kernel_argsort_f32(spacemit_tile * tile_p, ggml_tensor * dst) {
    if (tile_p == nullptr) {
        return false;
    }
    spacemit_tile &       tile     = *tile_p;
    const ggml_tensor *   src0     = dst->src[0];
    const int64_t         ne0      = src0->ne[0];
    const int64_t         nr       = ggml_nrows(src0);
    const ggml_sort_order order    = (ggml_sort_order) ggml_get_op_params_i32(dst, 0);
    const bool            record   = tile.ith == 0 && spacemit_argsort_stats_on() != 0;
    const bool            eligible = nr == 1 && ne0 == 256 && order == GGML_SORT_ORDER_DESC &&
                          src0->nb[0] == sizeof(float) && dst->nb[0] == sizeof(int32_t);

    if (record) {
        g_argsort_stats.total.fetch_add(1, std::memory_order_relaxed);
        if (eligible) {
            g_argsort_stats.eligible.fetch_add(1, std::memory_order_relaxed);
        } else {
            g_argsort_stats.non_eligible.fetch_add(1, std::memory_order_relaxed);
        }
    }

    if (eligible) {
#if defined(GGML_FLAGOS_SPACEMIT_RVV) && defined(__riscv_v) && defined(__riscv_v_intrinsic) && \
    defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
        const bool can_fast =
            tile.nth == 8 && tile.sync != nullptr && !spacemit_use_reference() && __riscv_vlenb() == 128;
        if (can_fast) {
            const auto * x   = static_cast<const float *>(src0->data);
            auto *       y   = static_cast<int32_t *>(dst->data);
            const auto   res = argsort_256_desc_8tile(tile, x, y, compute_ranks_rvv_256);
            if (res == argsort_rank_result::completed) {
                if (record) {
                    g_argsort_stats.fast_completed.fetch_add(1, std::memory_order_relaxed);
                }
                return true;
            }
            if (res == argsort_rank_result::sync_error) {
                if (record) {
                    g_argsort_stats.sync_error.fetch_add(1, std::memory_order_relaxed);
                }
                return false;
            }
            if (record) {
                g_argsort_stats.tie_nan_fallback.fetch_add(1, std::memory_order_relaxed);
            }
        } else if (record) {
            g_argsort_stats.sync_ref_fallback.fetch_add(1, std::memory_order_relaxed);
        }
#elif defined(GGML_FLAGOS_SPACEMIT_HOST_TEST_DEVICE)
        const bool can_fast = tile.nth == 8 && tile.sync != nullptr && !argsort_host_use_reference();
        if (can_fast) {
            const auto * x   = static_cast<const float *>(src0->data);
            auto *       y   = static_cast<int32_t *>(dst->data);
            const auto   res = argsort_256_desc_8tile(tile, x, y, compute_ranks_scalar_256);
            if (res == argsort_rank_result::completed) {
                if (record) {
                    g_argsort_stats.fast_completed.fetch_add(1, std::memory_order_relaxed);
                }
                return true;
            }
            if (res == argsort_rank_result::sync_error) {
                if (record) {
                    g_argsort_stats.sync_error.fetch_add(1, std::memory_order_relaxed);
                }
                return false;
            }
            if (record) {
                g_argsort_stats.tie_nan_fallback.fetch_add(1, std::memory_order_relaxed);
            }
        } else if (record) {
            g_argsort_stats.sync_ref_fallback.fetch_add(1, std::memory_order_relaxed);
        }
#else
        if (record) {
            g_argsort_stats.sync_ref_fallback.fetch_add(1, std::memory_order_relaxed);
        }
#endif
    }

    argsort_f32_ref(tile, dst);
    return true;
}

uint32_t spacemit_argsort_stats_on() {
    static std::atomic<int>      value{ 0 };
    static std::atomic<uint32_t> seen{ 0 };
    return (uint32_t) spacemit_cached_switch(value, seen, parse_argsort_stats);
}

void spacemit_argsort_stats_flush() {
    const uint64_t total = g_argsort_stats.total.exchange(0, std::memory_order_relaxed);
    if (total == 0) {
        return;
    }
    const uint64_t eligible          = g_argsort_stats.eligible.exchange(0, std::memory_order_relaxed);
    const uint64_t fast_completed    = g_argsort_stats.fast_completed.exchange(0, std::memory_order_relaxed);
    const uint64_t tie_nan_fallback  = g_argsort_stats.tie_nan_fallback.exchange(0, std::memory_order_relaxed);
    const uint64_t sync_ref_fallback = g_argsort_stats.sync_ref_fallback.exchange(0, std::memory_order_relaxed);
    const uint64_t sync_error        = g_argsort_stats.sync_error.exchange(0, std::memory_order_relaxed);
    const uint64_t non_eligible      = g_argsort_stats.non_eligible.exchange(0, std::memory_order_relaxed);

    std::string path;
    if (spacemit_argsort_stats_on() != 0) {
        auto &                      ps = argsort_stats_path_store();
        std::lock_guard<std::mutex> lock(ps.mutex);
        path = ps.path;
    }
    if (path.empty()) {
        return;
    }
    const auto write_line = [&](FILE * f) {
        std::fprintf(f,
                     "argsort.f32: total %llu eligible %llu fast_completed %llu tie_nan_fallback %llu "
                     "sync_ref_fallback %llu sync_error %llu non_eligible %llu\n",
                     (unsigned long long) total, (unsigned long long) eligible, (unsigned long long) fast_completed,
                     (unsigned long long) tie_nan_fallback, (unsigned long long) sync_ref_fallback,
                     (unsigned long long) sync_error, (unsigned long long) non_eligible);
    };
    if (path == "stderr" || path == "-" || path == "1") {
        write_line(stderr);
    } else if (FILE * f = std::fopen(path.c_str(), "a")) {
        write_line(f);
        std::fclose(f);
    } else {
        GGML_LOG_WARN("argsort.f32: cannot append the stats to %s\n", path.c_str());
    }
}

void spacemit_argsort_stats_take(uint64_t * total, uint64_t * eligible, uint64_t * fast_completed,
                                 uint64_t * tie_nan_fallback, uint64_t * sync_ref_fallback, uint64_t * sync_error,
                                 uint64_t * non_eligible) {
    const uint64_t v_total = g_argsort_stats.total.exchange(0, std::memory_order_relaxed);
    const uint64_t v_elig  = g_argsort_stats.eligible.exchange(0, std::memory_order_relaxed);
    const uint64_t v_fast  = g_argsort_stats.fast_completed.exchange(0, std::memory_order_relaxed);
    const uint64_t v_tie   = g_argsort_stats.tie_nan_fallback.exchange(0, std::memory_order_relaxed);
    const uint64_t v_ref   = g_argsort_stats.sync_ref_fallback.exchange(0, std::memory_order_relaxed);
    const uint64_t v_err   = g_argsort_stats.sync_error.exchange(0, std::memory_order_relaxed);
    const uint64_t v_non   = g_argsort_stats.non_eligible.exchange(0, std::memory_order_relaxed);
    if (total != nullptr) {
        *total = v_total;
    }
    if (eligible != nullptr) {
        *eligible = v_elig;
    }
    if (fast_completed != nullptr) {
        *fast_completed = v_fast;
    }
    if (tie_nan_fallback != nullptr) {
        *tie_nan_fallback = v_tie;
    }
    if (sync_ref_fallback != nullptr) {
        *sync_ref_fallback = v_ref;
    }
    if (sync_error != nullptr) {
        *sync_error = v_err;
    }
    if (non_eligible != nullptr) {
        *non_eligible = v_non;
    }
}

bool spacemit_kernel_sum_rows_f32(spacemit_tile * tile_p, ggml_tensor * dst) {
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
    if (!spacemit_use_reference()) {
        sum_rows_f32_rvv(*tile_p, dst);
        return true;
    }
#endif
    sum_rows_f32_ref(*tile_p, dst);
    return true;
}

bool spacemit_kernel_clamp_f32(spacemit_tile * tile_p, ggml_tensor * dst) {
    clamp_f32_ref(*tile_p, dst);
    return true;
}

bool spacemit_kernel_div_f32(spacemit_tile * tile_p, ggml_tensor * dst) {
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
    if (!spacemit_use_reference() && spacemit_rvv::binary_applies(dst)) {
        auto ctx = rvv_context(*tile_p);
        spacemit_rvv::forward_binary<GGML_OP_DIV, float>(ctx, dst);
        return true;
    }
#endif
    div_f32_ref(*tile_p, dst);
    return true;
}
