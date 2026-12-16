#include "flagos-spacemit-qwen4.h"

#include "flagos-spacemit-ime-kernels.h"
#include "flagos-spacemit-kernels.h"
#include "flagos-spacemit-weights.h"

#include "ggml-backend.h"
#include "ggml-impl.h"

#if defined(GGML_FLAGOS_SPACEMIT_RVV)
#    include "flagos-spacemit-rvv-math.h"
#    include <riscv_vector.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

inline bool is_plain_storage(const ggml_tensor * t) {
    const ggml_backend_buffer_t buffer = t->view_src != nullptr ? t->view_src->buffer : t->buffer;
    return (buffer != nullptr && ggml_backend_buffer_is_host(buffer)) ||
           spacemit_storage_layout(t) == spacemit_layout::plain;
}

inline bool is_f32_rows(const ggml_tensor * t) {
    return t != nullptr && t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float);
}

inline float bf16_bits_to_f32(uint16_t bits) {
    const uint32_t u = (uint32_t) bits << 16;
    float          f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float read_knl_f32(const char * base, int64_t idx, ggml_type type) {
    if (type == GGML_TYPE_F32) {
        return reinterpret_cast<const float *>(base)[idx];
    }
    if (type == GGML_TYPE_F16) {
        ggml_fp16_t h;
        std::memcpy(&h, base + idx * (int64_t) sizeof(ggml_fp16_t), sizeof(h));
        return GGML_FP16_TO_FP32(h);
    }
    uint16_t b = 0;
    std::memcpy(&b, base + idx * (int64_t) sizeof(uint16_t), sizeof(b));
    return bf16_bits_to_f32(b);
}

// ============================================================================
// 1. REPEAT (F32, I32, F16, BF16, I16)
// ============================================================================

template <typename T> SPACEMIT_SCALAR_REF void repeat_ref(const spacemit_tile & tile, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_TENSOR_UNARY_OP_LOCALS

    const int64_t total_rows = ggml_nelements(dst) == 0 ? 0 : ne1 * ne2 * ne3;
    int64_t       ir0 = 0, ir1 = 0;
    tile_range(total_rows, tile, ir0, ir1);

    const int64_t nr0 = ne0 / ne00;
    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i3 = ir / (ne2 * ne1);
        const int64_t i2 = (ir / ne1) % ne2;
        const int64_t i1 = ir % ne1;

        const int64_t k3 = i3 % ne03;
        const int64_t k2 = i2 % ne02;
        const int64_t k1 = i1 % ne01;

        const T * src_row = reinterpret_cast<const T *>(static_cast<const char *>(src0->data) + k1 * nb01 + k2 * nb02 +
                                                        k3 * nb03);
        T *       dst_row = reinterpret_cast<T *>(static_cast<char *>(dst->data) + i1 * nb1 + i2 * nb2 + i3 * nb3);

        if (ne00 == 1) {
            std::fill_n(dst_row, ne0, src_row[0]);
        } else {
            for (int64_t r0 = 0; r0 < nr0; ++r0) {
                std::memcpy(dst_row + r0 * ne00, src_row, (size_t) ne00 * sizeof(T));
            }
        }
    }
}

#if defined(GGML_FLAGOS_SPACEMIT_RVV)
template <typename T> void repeat_rvv(const spacemit_tile & tile, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_TENSOR_UNARY_OP_LOCALS

    const int64_t total_rows = ggml_nelements(dst) == 0 ? 0 : ne1 * ne2 * ne3;
    int64_t       ir0 = 0, ir1 = 0;
    tile_range(total_rows, tile, ir0, ir1);

    const int64_t nr0 = ne0 / ne00;
    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i3 = ir / (ne2 * ne1);
        const int64_t i2 = (ir / ne1) % ne2;
        const int64_t i1 = ir % ne1;

        const int64_t k3 = i3 % ne03;
        const int64_t k2 = i2 % ne02;
        const int64_t k1 = i1 % ne01;

        const T * src_row = reinterpret_cast<const T *>(static_cast<const char *>(src0->data) + k1 * nb01 + k2 * nb02 +
                                                        k3 * nb03);
        T *       dst_row = reinterpret_cast<T *>(static_cast<char *>(dst->data) + i1 * nb1 + i2 * nb2 + i3 * nb3);

        if (ne00 == 1) {
            const T val = src_row[0];
            for (int64_t i = 0; i < ne0;) {
                if constexpr (sizeof(T) == 4) {
                    const size_t vl = __riscv_vsetvl_e32m4((size_t) (ne0 - i));
                    __riscv_vse32_v_u32m4(dst_row + i, __riscv_vmv_v_x_u32m4(val, vl), vl);
                    i += (int64_t) vl;
                } else {
                    const size_t vl = __riscv_vsetvl_e16m4((size_t) (ne0 - i));
                    __riscv_vse16_v_u16m4(dst_row + i, __riscv_vmv_v_x_u16m4(val, vl), vl);
                    i += (int64_t) vl;
                }
            }
        } else {
            for (int64_t r0 = 0; r0 < nr0; ++r0) {
                T * out = dst_row + r0 * ne00;
                for (int64_t i = 0; i < ne00;) {
                    if constexpr (sizeof(T) == 4) {
                        const size_t vl = __riscv_vsetvl_e32m4((size_t) (ne00 - i));
                        __riscv_vse32_v_u32m4(out + i, __riscv_vle32_v_u32m4(src_row + i, vl), vl);
                        i += (int64_t) vl;
                    } else {
                        const size_t vl = __riscv_vsetvl_e16m4((size_t) (ne00 - i));
                        __riscv_vse16_v_u16m4(out + i, __riscv_vle16_v_u16m4(src_row + i, vl), vl);
                        i += (int64_t) vl;
                    }
                }
            }
        }
    }
}
#endif

// ============================================================================
// 2. UNARY F32: ABS, SQRT, SGN
// ============================================================================

inline float scalar_abs(float x) {
    return fabsf(x);
}

inline float scalar_sqrt(float x) {
    return sqrtf(x);
}

inline float scalar_sgn(float x) {
    return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
}

template <float (*op)(float)> SPACEMIT_SCALAR_REF void unary_f32_ref(const spacemit_tile & tile, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_TENSOR_UNARY_OP_LOCALS

    const int64_t nr = ggml_nelements(dst) == 0 ? 0 : ne01 * ne02 * ne03;
    int64_t       ir0 = 0, ir1 = 0;
    tile_range(nr, tile, ir0, ir1);
    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir / (ne02 * ne01);
        const int64_t i02 = (ir - i03 * ne02 * ne01) / ne01;
        const int64_t i01 = ir - i03 * ne02 * ne01 - i02 * ne01;

        const float * x = reinterpret_cast<const float *>(static_cast<const char *>(src0->data) + i03 * nb03 +
                                                          i02 * nb02 + i01 * nb01);
        float *       y = reinterpret_cast<float *>(static_cast<char *>(dst->data) + i03 * nb3 + i02 * nb2 + i01 * nb1);
        for (int64_t i = 0; i < ne0; ++i) {
            y[i] = op(x[i]);
        }
    }
}

#if defined(GGML_FLAGOS_SPACEMIT_RVV)
struct rvv_abs_op {
    static vfloat32m4_t apply(vfloat32m4_t v, size_t vl) { return __riscv_vfabs_v_f32m4(v, vl); }
};

struct rvv_sqrt_op {
    static vfloat32m4_t apply(vfloat32m4_t v, size_t vl) { return __riscv_vfsqrt_v_f32m4(v, vl); }
};

struct rvv_sgn_op {
    static vfloat32m4_t apply(vfloat32m4_t v, size_t vl) {
        vfloat32m4_t  res = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        const vbool8_t gt = __riscv_vmfgt_vf_f32m4_b8(v, 0.0f, vl);
        const vbool8_t lt = __riscv_vmflt_vf_f32m4_b8(v, 0.0f, vl);
        res               = __riscv_vfmerge_vfm_f32m4(res, 1.0f, gt, vl);
        res               = __riscv_vfmerge_vfm_f32m4(res, -1.0f, lt, vl);
        return res;
    }
};

template <typename Op> void unary_f32_rvv(const spacemit_tile & tile, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_TENSOR_UNARY_OP_LOCALS

    const int64_t nr = ggml_nelements(dst) == 0 ? 0 : ne01 * ne02 * ne03;
    int64_t       ir0 = 0, ir1 = 0;
    tile_range(nr, tile, ir0, ir1);
    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir / (ne02 * ne01);
        const int64_t i02 = (ir - i03 * ne02 * ne01) / ne01;
        const int64_t i01 = ir - i03 * ne02 * ne01 - i02 * ne01;

        const float * x = reinterpret_cast<const float *>(static_cast<const char *>(src0->data) + i03 * nb03 +
                                                          i02 * nb02 + i01 * nb01);
        float *       y = reinterpret_cast<float *>(static_cast<char *>(dst->data) + i03 * nb3 + i02 * nb2 + i01 * nb1);
        for (int64_t i = 0; i < ne0;) {
            const size_t vl = __riscv_vsetvl_e32m4((size_t) (ne0 - i));
            __riscv_vse32_v_f32m4(y + i, Op::apply(__riscv_vle32_v_f32m4(x + i, vl), vl), vl);
            i += (int64_t) vl;
        }
    }
}
#endif

// ============================================================================
// 3. CONV_2D_DW (WHCN contiguous F32 img, F32/F16/BF16 kernel)
// ============================================================================

SPACEMIT_SCALAR_REF void conv_2d_dw_whcn_ref(const spacemit_tile & tile, ggml_tensor * dst) {
    const ggml_tensor * kernel = dst->src[0];
    const ggml_tensor * src    = dst->src[1];

    const int64_t channels   = src->ne[2];
    const int64_t batch      = src->ne[3];
    const int64_t src_w      = src->ne[0];
    const int64_t src_h      = src->ne[1];
    const int64_t dst_w      = dst->ne[0];
    const int64_t dst_h      = dst->ne[1];
    const int64_t knl_w      = kernel->ne[0];
    const int64_t knl_h      = kernel->ne[1];
    const int64_t stride_x   = ggml_get_op_params_i32(dst, 0);
    const int64_t stride_y   = ggml_get_op_params_i32(dst, 1);
    const int64_t pad_x      = ggml_get_op_params_i32(dst, 2);
    const int64_t pad_y      = ggml_get_op_params_i32(dst, 3);
    const int64_t dilation_x = ggml_get_op_params_i32(dst, 4);
    const int64_t dilation_y = ggml_get_op_params_i32(dst, 5);

    const int64_t   n        = channels * batch;
    const char *    knl_base = static_cast<const char *>(kernel->data);
    const ggml_type knl_type = kernel->type;

    int64_t start = 0, end = 0;
    tile_range(n, tile, start, end);

    for (int64_t i = start; i < end; ++i) {
        const int64_t knl_offset = (i % channels) * knl_w * knl_h;
        const float * src_data   = static_cast<const float *>(src->data) + i * src_w * src_h;
        float *       dst_data   = static_cast<float *>(dst->data) + i * dst_w * dst_h;

        for (int64_t dst_y = 0; dst_y < dst_h; ++dst_y) {
            for (int64_t dst_x = 0; dst_x < dst_w; ++dst_x) {
                float sum = 0.0f;
                for (int64_t knl_y = 0; knl_y < knl_h; ++knl_y) {
                    const int64_t src_y = dst_y * stride_y + knl_y * dilation_y - pad_y;
                    if (src_y < 0 || src_y >= src_h) {
                        continue;
                    }
                    for (int64_t knl_x = 0; knl_x < knl_w; ++knl_x) {
                        const int64_t src_x = dst_x * stride_x + knl_x * dilation_x - pad_x;
                        if (src_x < 0 || src_x >= src_w) {
                            continue;
                        }
                        sum += read_knl_f32(knl_base, knl_offset + knl_y * knl_w + knl_x, knl_type) *
                               src_data[src_y * src_w + src_x];
                    }
                }
                dst_data[dst_y * dst_w + dst_x] = sum;
            }
        }
    }
}

#if defined(GGML_FLAGOS_SPACEMIT_RVV)
void conv_2d_dw_whcn_rvv(const spacemit_tile & tile, ggml_tensor * dst) {
    const ggml_tensor * kernel     = dst->src[0];
    const ggml_tensor * src        = dst->src[1];
    const int64_t       channels   = src->ne[2];
    const int64_t       batch      = src->ne[3];
    const int64_t       src_w      = src->ne[0];
    const int64_t       src_h      = src->ne[1];
    const int64_t       dst_w      = dst->ne[0];
    const int64_t       dst_h      = dst->ne[1];
    const int64_t       knl_w      = kernel->ne[0];
    const int64_t       knl_h      = kernel->ne[1];
    const int64_t       stride_x   = ggml_get_op_params_i32(dst, 0);
    const int64_t       pad_x      = ggml_get_op_params_i32(dst, 2);
    const int64_t       pad_y      = ggml_get_op_params_i32(dst, 3);
    const int64_t       dilation_x = ggml_get_op_params_i32(dst, 4);

    // Fast path for Qwen4 PLE causal 1-D dilated depthwise conv: H=1, KH=1, stride=1, pad=0, arbitrary dilation.
    const bool ple_1d = src_h == 1 && dst_h == 1 && knl_h == 1 && stride_x == 1 && pad_x == 0 && pad_y == 0 &&
                        knl_w > 0 && (dst_w == 0 || (dst_w - 1) + (knl_w - 1) * dilation_x < src_w);
    if (!ple_1d) {
        conv_2d_dw_whcn_ref(tile, dst);
        return;
    }

    const int64_t   n        = channels * batch;
    const char *    knl_base = static_cast<const char *>(kernel->data);
    const ggml_type knl_type = kernel->type;

    int64_t start = 0, end = 0;
    tile_range(n, tile, start, end);

    if (dst_w == 1 && knl_type == GGML_TYPE_F32 && batch == 1) {
        // Decode fast path (dst_w == 1, channels = 8192): vectorize across channels with strided loads.
        const float *   src_all    = static_cast<const float *>(src->data);
        const float *   knl_all    = static_cast<const float *>(kernel->data);
        float *         dst_all    = static_cast<float *>(dst->data);
        const ptrdiff_t src_stride = (ptrdiff_t) (src_w * (int64_t) sizeof(float));
        const ptrdiff_t knl_stride = (ptrdiff_t) (knl_w * (int64_t) sizeof(float));
        for (int64_t c = start; c < end;) {
            const size_t vl  = __riscv_vsetvl_e32m4((size_t) (end - c));
            vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            for (int64_t kx = 0; kx < knl_w; ++kx) {
                const vfloat32m4_t vk = __riscv_vlse32_v_f32m4(knl_all + c * knl_w + kx, knl_stride, vl);
                const vfloat32m4_t vs = __riscv_vlse32_v_f32m4(src_all + c * src_w + kx * dilation_x, src_stride, vl);
                acc                   = __riscv_vfmacc_vv_f32m4(acc, vk, vs, vl);
            }
            __riscv_vse32_v_f32m4(dst_all + c, acc, vl);
            c += (int64_t) vl;
        }
        return;
    }

    for (int64_t i = start; i < end; ++i) {
        const int64_t knl_offset = (i % channels) * knl_w;
        const float * src_data   = static_cast<const float *>(src->data) + i * src_w;
        float *       dst_data   = static_cast<float *>(dst->data) + i * dst_w;

        for (int64_t x = 0; x < dst_w;) {
            const size_t vl  = __riscv_vsetvl_e32m4((size_t) (dst_w - x));
            vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            for (int64_t kx = 0; kx < knl_w; ++kx) {
                const float        w  = read_knl_f32(knl_base, knl_offset + kx, knl_type);
                const vfloat32m4_t vs = __riscv_vle32_v_f32m4(src_data + x + kx * dilation_x, vl);
                acc                   = __riscv_vfmacc_vf_f32m4(acc, w, vs, vl);
            }
            __riscv_vse32_v_f32m4(dst_data + x, acc, vl);
            x += (int64_t) vl;
        }
    }
}
#endif

// ============================================================================
// 4. DSV4_HC_PRE (F32, gated & ungated)
// ============================================================================

constexpr int64_t k_hc_chunk = 64;  // matches e32m2 vlmax on VLEN=1024; gives 32 chunks for D=2048 at nt=1

SPACEMIT_SCALAR_REF void dsv4_hc_pre_f32_ref(const spacemit_tile & tile, ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];
    const float   scale    = ggml_get_op_params_f32(dst, 0);
    const bool    gated    = ggml_get_op_params_i32(dst, 1) != 0;

    if (n_embd == 0 || n_tokens == 0) {
        return;
    }
    const int64_t n_chunks = div_up(n_embd, k_hc_chunk);
    int64_t       t0 = 0, t1 = 0;
    tile_range(n_tokens * n_chunks, tile, t0, t1);

    for (int64_t task = t0; task < t1; ++task) {
        const int64_t it = task / n_chunks;
        const int64_t d0 = (task % n_chunks) * k_hc_chunk;
        const int64_t d1 = std::min(n_embd, d0 + k_hc_chunk);

        const char * x_tok = static_cast<const char *>(x->data) + it * x->nb[2];
        float *      d_tok = reinterpret_cast<float *>(static_cast<char *>(dst->data) + it * dst->nb[1]);

        if (gated) {
            const char * w_tok = static_cast<const char *>(weights->data) + it * weights->nb[2];
            for (int64_t d = d0; d < d1; ++d) {
                float sum = 0.0f;
                for (int64_t ih = 0; ih < hc; ++ih) {
                    const float xv = reinterpret_cast<const float *>(x_tok + ih * x->nb[1])[d];
                    const float gv = reinterpret_cast<const float *>(w_tok + ih * weights->nb[1])[d];
                    const float wv = 1.0f / (1.0f + expf(-gv));
                    sum += xv * wv;
                }
                d_tok[d] = scale * sum;
            }
        } else {
            const float * w_tok = reinterpret_cast<const float *>(static_cast<const char *>(weights->data) +
                                                                  it * weights->nb[1]);
            for (int64_t d = d0; d < d1; ++d) {
                float sum = 0.0f;
                for (int64_t ih = 0; ih < hc; ++ih) {
                    const float xv = reinterpret_cast<const float *>(x_tok + ih * x->nb[1])[d];
                    sum += xv * w_tok[ih];
                }
                d_tok[d] = scale * sum;
            }
        }
    }
}

#if defined(GGML_FLAGOS_SPACEMIT_RVV)
void dsv4_hc_pre_f32_rvv(const spacemit_tile & tile, ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];
    const float   scale    = ggml_get_op_params_f32(dst, 0);
    const bool    gated    = ggml_get_op_params_i32(dst, 1) != 0;

    if (n_embd == 0 || n_tokens == 0) {
        return;
    }
    const int64_t n_chunks = div_up(n_embd, k_hc_chunk);
    int64_t       t0 = 0, t1 = 0;
    tile_range(n_tokens * n_chunks, tile, t0, t1);

    for (int64_t task = t0; task < t1; ++task) {
        const int64_t it = task / n_chunks;
        const int64_t d0 = (task % n_chunks) * k_hc_chunk;
        const int64_t d1 = std::min(n_embd, d0 + k_hc_chunk);

        const char * x_tok = static_cast<const char *>(x->data) + it * x->nb[2];
        float *      d_tok = reinterpret_cast<float *>(static_cast<char *>(dst->data) + it * dst->nb[1]);

        if (gated) {
            const char * w_tok = static_cast<const char *>(weights->data) + it * weights->nb[2];
            for (int64_t d = d0; d < d1;) {
                const size_t       vl  = __riscv_vsetvl_e32m2((size_t) (d1 - d));
                const vfloat32m2_t one = __riscv_vfmv_v_f_f32m2(1.0f, vl);
                vfloat32m2_t       acc = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                for (int64_t ih = 0; ih < hc; ++ih) {
                    const float *      xp = reinterpret_cast<const float *>(x_tok + ih * x->nb[1]) + d;
                    const float *      gp = reinterpret_cast<const float *>(w_tok + ih * weights->nb[1]) + d;
                    const vfloat32m2_t vx = __riscv_vle32_v_f32m2(xp, vl);
                    const vfloat32m2_t vg = __riscv_vle32_v_f32m2(gp, vl);
                    const vfloat32m2_t ex = rvv_expf_approx_f32m2(__riscv_vfneg_v_f32m2(vg, vl), vl);
                    const vfloat32m2_t sg = __riscv_vfdiv_vv_f32m2(one, __riscv_vfadd_vf_f32m2(ex, 1.0f, vl), vl);
                    acc                   = __riscv_vfmacc_vv_f32m2(acc, vx, sg, vl);
                }
                __riscv_vse32_v_f32m2(d_tok + d, __riscv_vfmul_vf_f32m2(acc, scale, vl), vl);
                d += (int64_t) vl;
            }
        } else {
            const float * w_tok = reinterpret_cast<const float *>(static_cast<const char *>(weights->data) +
                                                                  it * weights->nb[1]);
            for (int64_t d = d0; d < d1;) {
                const size_t vl  = __riscv_vsetvl_e32m2((size_t) (d1 - d));
                vfloat32m2_t acc = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                for (int64_t ih = 0; ih < hc; ++ih) {
                    const float *      xp = reinterpret_cast<const float *>(x_tok + ih * x->nb[1]) + d;
                    const vfloat32m2_t vx = __riscv_vle32_v_f32m2(xp, vl);
                    acc                   = __riscv_vfmacc_vf_f32m2(acc, w_tok[ih], vx, vl);
                }
                __riscv_vse32_v_f32m2(d_tok + d, __riscv_vfmul_vf_f32m2(acc, scale, vl), vl);
                d += (int64_t) vl;
            }
        }
    }
}
#endif

// ============================================================================
// 5. DSV4_HC_POST (F32, comb == nullptr identity fast path & full comb)
// ============================================================================

SPACEMIT_SCALAR_REF void dsv4_hc_post_f32_ref(const spacemit_tile & tile, ggml_tensor * dst) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * post     = dst->src[2];
    const ggml_tensor * comb     = dst->src[3];

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    if (n_embd == 0 || n_tokens == 0 || hc == 0) {
        return;
    }
    const int64_t n_chunks = div_up(n_embd, k_hc_chunk);
    int64_t       t0 = 0, t1 = 0;
    tile_range(n_tokens * hc * n_chunks, tile, t0, t1);

    for (int64_t task = t0; task < t1; ++task) {
        const int64_t d0   = (task % n_chunks) * k_hc_chunk;
        const int64_t d1   = std::min(n_embd, d0 + k_hc_chunk);
        const int64_t rem  = task / n_chunks;
        const int64_t idst = rem % hc;
        const int64_t it   = rem / hc;

        const float * xp = reinterpret_cast<const float *>(static_cast<const char *>(x->data) + it * x->nb[1]);
        const float   pv =
            reinterpret_cast<const float *>(static_cast<const char *>(post->data) + it * post->nb[1])[idst];
        const char * r_tok = static_cast<const char *>(residual->data) + it * residual->nb[2];
        float *      dp =
            reinterpret_cast<float *>(static_cast<char *>(dst->data) + idst * dst->nb[1] + it * dst->nb[2]);

        if (comb == nullptr) {
            const float * rp = reinterpret_cast<const float *>(r_tok + idst * residual->nb[1]);
            for (int64_t d = d0; d < d1; ++d) {
                dp[d] = xp[d] * pv + rp[d];
            }
        } else {
            const char * c_tok = static_cast<const char *>(comb->data) + it * comb->nb[2];
            for (int64_t d = d0; d < d1; ++d) {
                float sum = xp[d] * pv;
                for (int64_t isrc = 0; isrc < hc; ++isrc) {
                    const float rv = reinterpret_cast<const float *>(r_tok + isrc * residual->nb[1])[d];
                    const float cv = reinterpret_cast<const float *>(c_tok + isrc * comb->nb[1])[idst];
                    sum += rv * cv;
                }
                dp[d] = sum;
            }
        }
    }
}

#if defined(GGML_FLAGOS_SPACEMIT_RVV)
void dsv4_hc_post_f32_rvv(const spacemit_tile & tile, ggml_tensor * dst) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * post     = dst->src[2];
    const ggml_tensor * comb     = dst->src[3];

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    if (n_embd == 0 || n_tokens == 0 || hc == 0) {
        return;
    }
    const int64_t n_chunks = div_up(n_embd, k_hc_chunk);
    int64_t       t0 = 0, t1 = 0;
    tile_range(n_tokens * hc * n_chunks, tile, t0, t1);

    for (int64_t task = t0; task < t1; ++task) {
        const int64_t d0   = (task % n_chunks) * k_hc_chunk;
        const int64_t d1   = std::min(n_embd, d0 + k_hc_chunk);
        const int64_t rem  = task / n_chunks;
        const int64_t idst = rem % hc;
        const int64_t it   = rem / hc;

        const float * xp = reinterpret_cast<const float *>(static_cast<const char *>(x->data) + it * x->nb[1]);
        const float   pv =
            reinterpret_cast<const float *>(static_cast<const char *>(post->data) + it * post->nb[1])[idst];
        const char * r_tok = static_cast<const char *>(residual->data) + it * residual->nb[2];
        float *      dp =
            reinterpret_cast<float *>(static_cast<char *>(dst->data) + idst * dst->nb[1] + it * dst->nb[2]);

        if (comb == nullptr) {
            const float * rp = reinterpret_cast<const float *>(r_tok + idst * residual->nb[1]);
            for (int64_t d = d0; d < d1;) {
                const size_t       vl = __riscv_vsetvl_e32m4((size_t) (d1 - d));
                const vfloat32m4_t vx = __riscv_vle32_v_f32m4(xp + d, vl);
                const vfloat32m4_t vr = __riscv_vle32_v_f32m4(rp + d, vl);
                __riscv_vse32_v_f32m4(dp + d, __riscv_vfmacc_vf_f32m4(vr, pv, vx, vl), vl);
                d += (int64_t) vl;
            }
        } else {
            const char * c_tok = static_cast<const char *>(comb->data) + it * comb->nb[2];
            for (int64_t d = d0; d < d1;) {
                const size_t vl  = __riscv_vsetvl_e32m4((size_t) (d1 - d));
                vfloat32m4_t acc = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(xp + d, vl), pv, vl);
                for (int64_t isrc = 0; isrc < hc; ++isrc) {
                    const float        cv = reinterpret_cast<const float *>(c_tok + isrc * comb->nb[1])[idst];
                    const float *      rp = reinterpret_cast<const float *>(r_tok + isrc * residual->nb[1]) + d;
                    const vfloat32m4_t vr = __riscv_vle32_v_f32m4(rp, vl);
                    acc                   = __riscv_vfmacc_vf_f32m4(acc, cv, vr, vl);
                }
                __riscv_vse32_v_f32m4(dp + d, acc, vl);
                d += (int64_t) vl;
            }
        }
    }
}
#endif

// ============================================================================
// 6. LIGHTNING_INDEXER (F32 q/w, F32/F16/quant K, F16 mask)
// ============================================================================

SPACEMIT_SCALAR_REF float dot_f32_ref(const float * a, const float * b, int64_t n) {
    float s = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

#if defined(GGML_FLAGOS_SPACEMIT_RVV)
inline float dot_f32_rvv(const float * a, const float * b, int64_t n) {
    const size_t vlmax = __riscv_vsetvlmax_e32m4();
    if ((size_t) n <= vlmax) {
        const size_t       vl   = __riscv_vsetvl_e32m4((size_t) n);
        const vfloat32m4_t prod = __riscv_vfmul_vv_f32m4(__riscv_vle32_v_f32m4(a, vl), __riscv_vle32_v_f32m4(b, vl), vl);
        const vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(prod, zero, vl));
    }
    vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
    int64_t      i   = 0;
    for (; i + (int64_t) vlmax <= n; i += (int64_t) vlmax) {
        acc = __riscv_vfmacc_vv_f32m4(acc, __riscv_vle32_v_f32m4(a + i, vlmax), __riscv_vle32_v_f32m4(b + i, vlmax),
                                      vlmax);
    }
    vfloat32m1_t sum = __riscv_vfredusum_vs_f32m4_f32m1(acc, __riscv_vfmv_v_f_f32m1(0.0f, 1), vlmax);
    if (i < n) {
        const size_t       vl   = __riscv_vsetvl_e32m4((size_t) (n - i));
        const vfloat32m4_t prod = __riscv_vfmul_vv_f32m4(__riscv_vle32_v_f32m4(a + i, vl),
                                                         __riscv_vle32_v_f32m4(b + i, vl), vl);
        sum                     = __riscv_vfredusum_vs_f32m4_f32m1(prod, sum, vl);
    }
    return __riscv_vfmv_f_s_f32m1_f32(sum);
}
#endif

// ============================================================================
// 7. TOP_K (F32 -> I32)
// ============================================================================

struct top_k_cmp {
    const float * data;
    bool          operator()(int32_t a, int32_t b) const {
        const float va = data[a];
        const float vb = data[b];
        if (va != vb) {
            if (va != va) {
                return false;  // NaN sorts last
            }
            if (vb != vb) {
                return true;
            }
            return va > vb;
        }
        return a < b;
    }
};

// ============================================================================
// 8. MUL_MAT BF16 (blocked bf16_128 + plain BF16, F64 ordered accumulation)
// ============================================================================

SPACEMIT_SCALAR_REF void fp32_to_bf16_ref(const float * src, uint16_t * dst, int64_t n) {
    ggml_get_type_traits(GGML_TYPE_BF16)->from_float_ref(src, dst, n);
}

SPACEMIT_SCALAR_REF void mul_mat_bf16_128_tile_ref(int64_t k, const uint16_t * tile_w, const uint16_t * rhs,
                                                   float * out) {
    double acc[spacemit_ime::bf16_row_tile] = {};
    for (int64_t i = 0; i < k; ++i) {
        const float      xv  = bf16_bits_to_f32(rhs[i]);
        const uint16_t * wk  = tile_w + (size_t) i * spacemit_ime::bf16_row_tile;
        for (size_t lane = 0; lane < spacemit_ime::bf16_row_tile; ++lane) {
            acc[lane] += (double) (bf16_bits_to_f32(wk[lane]) * xv);
        }
    }
    for (size_t lane = 0; lane < spacemit_ime::bf16_row_tile; ++lane) {
        out[lane] = (float) acc[lane];
    }
}

SPACEMIT_SCALAR_REF float dot_bf16_ref(int64_t k, const uint16_t * w, const uint16_t * x) {
    double sum = 0.0;
    for (int64_t i = 0; i < k; ++i) {
        sum += (double) (bf16_bits_to_f32(w[i]) * bf16_bits_to_f32(x[i]));
    }
    return (float) sum;
}

#if defined(GGML_FLAGOS_SPACEMIT_RVV) && defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
__attribute__((noinline)) void vec_dot_bf16_columns_rvv(size_t k, const uint16_t * packed_weights,
                                                        const uint16_t * rhs, float * out) {
    constexpr size_t cols = spacemit_ime::bf16_row_tile;
    for (size_t off = 0; off < cols;) {
        const size_t vl  = __riscv_vsetvl_e32m4(cols - off);
        vfloat64m8_t sum = __riscv_vfmv_v_f_f64m8(0.0, vl);
        for (size_t i = 0; i < k; ++i) {
            const vuint16m2_t  packed  = __riscv_vle16_v_u16m2(packed_weights + i * cols + off, vl);
            const vuint32m4_t  bits    = __riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(packed, vl), 16, vl);
            const vfloat32m4_t weight  = __riscv_vreinterpret_v_u32m4_f32m4(bits);
            const vfloat32m4_t product = __riscv_vfmul_vf_f32m4(weight, bf16_bits_to_f32(rhs[i]), vl);
            sum                        = __riscv_vfwadd_wv_f64m8(sum, product, vl);
        }
        __riscv_vse32_v_f32m4(out + off, __riscv_vfncvt_f_f_w_f32m4(sum, vl), vl);
        off += vl;
    }
}

__attribute__((noinline)) float vec_dot_bf16_rvv_ordered(int64_t k, const uint16_t * x, const uint16_t * y) {
    vfloat64m1_t sum = __riscv_vfmv_v_f_f64m1(0.0, 1);
    for (int64_t i = 0; i < k;) {
        const size_t       vl = __riscv_vsetvl_e32m4((size_t) (k - i));
        const vuint32m4_t  xb = __riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(__riscv_vle16_v_u16m2(x + i, vl), vl), 16, vl);
        const vuint32m4_t  yb = __riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(__riscv_vle16_v_u16m2(y + i, vl), vl), 16, vl);
        const vfloat32m4_t pr = __riscv_vfmul_vv_f32m4(__riscv_vreinterpret_v_u32m4_f32m4(xb),
                                                       __riscv_vreinterpret_v_u32m4_f32m4(yb), vl);
        sum                   = __riscv_vfwredosum_vs_f32m4_f64m1(pr, sum, vl);
        i += (int64_t) vl;
    }
    return (float) __riscv_vfmv_f_s_f64m1_f64(sum);
}

__attribute__((noinline)) void vec_dot_bf16_rvv_ordered_x2(int64_t k, float * out, const uint16_t * x0,
                                                           const uint16_t * x1, const uint16_t * y) {
    vfloat64m1_t sum0 = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t sum1 = __riscv_vfmv_v_f_f64m1(0.0, 1);
    for (int64_t i = 0; i < k;) {
        const size_t       vl  = __riscv_vsetvl_e32m4((size_t) (k - i));
        const vuint32m4_t  yb  = __riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(__riscv_vle16_v_u16m2(y + i, vl), vl), 16, vl);
        const vfloat32m4_t yf  = __riscv_vreinterpret_v_u32m4_f32m4(yb);
        const vuint32m4_t  xb0 = __riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(__riscv_vle16_v_u16m2(x0 + i, vl), vl), 16, vl);
        sum0                   = __riscv_vfwredosum_vs_f32m4_f64m1(
            __riscv_vfmul_vv_f32m4(__riscv_vreinterpret_v_u32m4_f32m4(xb0), yf, vl), sum0, vl);
        const vuint32m4_t xb1  = __riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(__riscv_vle16_v_u16m2(x1 + i, vl), vl), 16, vl);
        sum1                   = __riscv_vfwredosum_vs_f32m4_f64m1(
            __riscv_vfmul_vv_f32m4(__riscv_vreinterpret_v_u32m4_f32m4(xb1), yf, vl), sum1, vl);
        i += (int64_t) vl;
    }
    out[0] = (float) __riscv_vfmv_f_s_f64m1_f64(sum0);
    out[1] = (float) __riscv_vfmv_f_s_f64m1_f64(sum1);
}

template <int NR>
__attribute__((noinline)) void mul_mat_bf16_blocked_dot_rvv(int64_t k, size_t vl, const float * GGML_RESTRICT packed,
                                                            const uint16_t * const rhs[4], float * const out[4]) {
    vfloat64m2_t sum0 = __riscv_vfmv_v_f_f64m2(0.0, vl);
    vfloat64m2_t sum1 = sum0;
    vfloat64m2_t sum2 = sum0;
    vfloat64m2_t sum3 = sum0;
    (void) sum1;
    (void) sum2;
    (void) sum3;
    for (int64_t i = 0; i < k; ++i) {
        const vfloat32m1_t weight = __riscv_vle32_v_f32m1(packed + i * 32, vl);
        sum0                      = __riscv_vfwadd_wv_f64m2(sum0, __riscv_vfmul_vf_f32m1(weight, bf16_bits_to_f32(rhs[0][i]), vl), vl);
        if constexpr (NR > 1) {
            sum1 = __riscv_vfwadd_wv_f64m2(sum1, __riscv_vfmul_vf_f32m1(weight, bf16_bits_to_f32(rhs[1][i]), vl), vl);
        }
        if constexpr (NR > 2) {
            sum2 = __riscv_vfwadd_wv_f64m2(sum2, __riscv_vfmul_vf_f32m1(weight, bf16_bits_to_f32(rhs[2][i]), vl), vl);
        }
        if constexpr (NR > 3) {
            sum3 = __riscv_vfwadd_wv_f64m2(sum3, __riscv_vfmul_vf_f32m1(weight, bf16_bits_to_f32(rhs[3][i]), vl), vl);
        }
    }
    __riscv_vse32_v_f32m1(out[0], __riscv_vfncvt_f_f_w_f32m1(sum0, vl), vl);
    if constexpr (NR > 1) {
        __riscv_vse32_v_f32m1(out[1], __riscv_vfncvt_f_f_w_f32m1(sum1, vl), vl);
    }
    if constexpr (NR > 2) {
        __riscv_vse32_v_f32m1(out[2], __riscv_vfncvt_f_f_w_f32m1(sum2, vl), vl);
    }
    if constexpr (NR > 3) {
        __riscv_vse32_v_f32m1(out[3], __riscv_vfncvt_f_f_w_f32m1(sum3, vl), vl);
    }
}
#endif

constexpr int64_t k_bf16_panel_max_k = 16384;
constexpr int64_t k_bf16_panel_cols  = 32;

// ============================================================================
// 9. CONT (strided/transposed F32/I32/F16/BF16/I16 -> contiguous)
// ============================================================================

template <typename T> SPACEMIT_SCALAR_REF void cont_strided_ref(const spacemit_tile & tile, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const int64_t       ne00 = src0->ne[0];
    const int64_t       ne01 = src0->ne[1];
    const int64_t       ne02 = src0->ne[2];
    const int64_t       ne03 = src0->ne[3];
    const size_t        nb00 = src0->nb[0];
    const size_t        nb01 = src0->nb[1];
    const size_t        nb02 = src0->nb[2];
    const size_t        nb03 = src0->nb[3];

    if (ggml_nelements(src0) == 0) {
        return;
    }
    const int64_t nr = ne01 * ne02 * ne03;
    T *           d  = static_cast<T *>(dst->data);

    if (nr == 1 && ne00 >= 64) {
        int64_t c0 = 0, c1 = 0;
        tile_range(ne00, tile, c0, c1);
        const char * base = static_cast<const char *>(src0->data);
        for (int64_t i0 = c0; i0 < c1; ++i0) {
            std::memcpy(d + i0, base + (size_t) i0 * nb00, sizeof(T));
        }
        return;
    }

    int64_t r0 = 0, r1 = 0;
    tile_range(nr, tile, r0, r1);
    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i3   = r / (ne02 * ne01);
        const int64_t rem  = r - i3 * ne02 * ne01;
        const int64_t i2   = rem / ne01;
        const int64_t i1   = rem - i2 * ne01;
        const char *  base = static_cast<const char *>(src0->data) + i1 * nb01 + i2 * nb02 + i3 * nb03;
        T *           out  = d + r * ne00;
        if (nb00 == sizeof(T)) {
            std::memcpy(out, base, (size_t) ne00 * sizeof(T));
        } else {
            for (int64_t i0 = 0; i0 < ne00; ++i0) {
                std::memcpy(out + i0, base + (size_t) i0 * nb00, sizeof(T));
            }
        }
    }
}

#if defined(GGML_FLAGOS_SPACEMIT_RVV)
template <typename T> void cont_strided_rvv(const spacemit_tile & tile, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const int64_t       ne00 = src0->ne[0];
    const int64_t       ne01 = src0->ne[1];
    const int64_t       ne02 = src0->ne[2];
    const int64_t       ne03 = src0->ne[3];
    const size_t        nb00 = src0->nb[0];
    const size_t        nb01 = src0->nb[1];
    const size_t        nb02 = src0->nb[2];
    const size_t        nb03 = src0->nb[3];

    if (ggml_nelements(src0) == 0) {
        return;
    }
    const int64_t   nr     = ne01 * ne02 * ne03;
    T *             d      = static_cast<T *>(dst->data);
    const ptrdiff_t stride = (ptrdiff_t) nb00;

    const auto copy_span = [&](const char * base, T * out, int64_t count) {
        if (nb00 == sizeof(T)) {
            std::memcpy(out, base, (size_t) count * sizeof(T));
            return;
        }
        for (int64_t i = 0; i < count;) {
            if constexpr (sizeof(T) == 4) {
                const size_t      vl = __riscv_vsetvl_e32m4((size_t) (count - i));
                const vuint32m4_t v  = __riscv_vlse32_v_u32m4(reinterpret_cast<const uint32_t *>(base + (size_t) i * nb00),
                                                              stride, vl);
                __riscv_vse32_v_u32m4(out + i, v, vl);
                i += (int64_t) vl;
            } else {
                const size_t      vl = __riscv_vsetvl_e16m4((size_t) (count - i));
                const vuint16m4_t v  = __riscv_vlse16_v_u16m4(reinterpret_cast<const uint16_t *>(base + (size_t) i * nb00),
                                                              stride, vl);
                __riscv_vse16_v_u16m4(out + i, v, vl);
                i += (int64_t) vl;
            }
        }
    };

    if (nr == 1 && ne00 >= 64) {
        int64_t c0 = 0, c1 = 0;
        tile_range(ne00, tile, c0, c1);
        if (c1 > c0) {
            copy_span(static_cast<const char *>(src0->data) + (size_t) c0 * nb00, d + c0, c1 - c0);
        }
        return;
    }

    int64_t r0 = 0, r1 = 0;
    tile_range(nr, tile, r0, r1);
    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i3   = r / (ne02 * ne01);
        const int64_t rem  = r - i3 * ne02 * ne01;
        const int64_t i2   = rem / ne01;
        const int64_t i1   = rem - i2 * ne01;
        const char *  base = static_cast<const char *>(src0->data) + i1 * nb01 + i2 * nb02 + i3 * nb03;
        copy_span(base, d + r * ne00, ne00);
    }
}
#endif

}  // namespace

// ============================================================================
// Public kernel entry points & support predicates
// ============================================================================

bool spacemit_repeat_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_REPEAT || op->src[0] == nullptr) {
        return false;
    }
    const ggml_tensor * src = op->src[0];
    if (src->type != op->type) {
        return false;
    }
    switch (src->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_I32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_I16:
            break;
        default:
            return false;
    }
    const size_t ts = ggml_type_size(src->type);
    return src->nb[0] == ts && op->nb[0] == ts && ggml_can_repeat(src, op) && is_plain_storage(src) &&
           is_plain_storage(op);
}

bool spacemit_kernel_repeat(spacemit_tile * tile_p, ggml_tensor * dst) {
    const spacemit_tile & tile = *tile_p;
    const size_t          ts   = ggml_type_size(dst->type);
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
    if (!spacemit_use_reference()) {
        if (ts == 4) {
            repeat_rvv<uint32_t>(tile, dst);
        } else {
            repeat_rvv<uint16_t>(tile, dst);
        }
        return true;
    }
#endif
    if (ts == 4) {
        repeat_ref<uint32_t>(tile, dst);
    } else {
        repeat_ref<uint16_t>(tile, dst);
    }
    return true;
}

static bool unary_f32_supported_kind(const ggml_tensor * op, ggml_unary_op kind) {
    if (op == nullptr || op->op != GGML_OP_UNARY || op->src[0] == nullptr || ggml_get_unary_op(op) != kind) {
        return false;
    }
    return is_f32_rows(op) && is_f32_rows(op->src[0]) && ggml_are_same_shape(op->src[0], op) &&
           is_plain_storage(op->src[0]) && is_plain_storage(op);
}

bool spacemit_abs_f32_supported(const ggml_tensor * op) {
    return unary_f32_supported_kind(op, GGML_UNARY_OP_ABS);
}

bool spacemit_kernel_abs_f32(spacemit_tile * tile_p, ggml_tensor * dst) {
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
    if (!spacemit_use_reference()) {
        unary_f32_rvv<rvv_abs_op>(*tile_p, dst);
        return true;
    }
#endif
    unary_f32_ref<scalar_abs>(*tile_p, dst);
    return true;
}

bool spacemit_sqrt_f32_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_SQRT || op->src[0] == nullptr) {
        return false;
    }
    return is_f32_rows(op) && is_f32_rows(op->src[0]) && ggml_are_same_shape(op->src[0], op) &&
           is_plain_storage(op->src[0]) && is_plain_storage(op);
}

bool spacemit_kernel_sqrt_f32(spacemit_tile * tile_p, ggml_tensor * dst) {
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
    if (!spacemit_use_reference()) {
        unary_f32_rvv<rvv_sqrt_op>(*tile_p, dst);
        return true;
    }
#endif
    unary_f32_ref<scalar_sqrt>(*tile_p, dst);
    return true;
}

bool spacemit_sgn_f32_supported(const ggml_tensor * op) {
    return unary_f32_supported_kind(op, GGML_UNARY_OP_SGN);
}

bool spacemit_kernel_sgn_f32(spacemit_tile * tile_p, ggml_tensor * dst) {
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
    if (!spacemit_use_reference()) {
        unary_f32_rvv<rvv_sgn_op>(*tile_p, dst);
        return true;
    }
#endif
    unary_f32_ref<scalar_sgn>(*tile_p, dst);
    return true;
}

bool spacemit_conv_2d_dw_f32_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_CONV_2D_DW || op->src[0] == nullptr || op->src[1] == nullptr) {
        return false;
    }
    const ggml_tensor * knl = op->src[0];
    const ggml_tensor * src = op->src[1];
    if (op->type != GGML_TYPE_F32 || src->type != GGML_TYPE_F32) {
        return false;
    }
    if (knl->type != GGML_TYPE_F32 && knl->type != GGML_TYPE_F16 && knl->type != GGML_TYPE_BF16) {
        return false;
    }
    if (!ggml_is_contiguous(op) || !ggml_is_contiguous(src) || !ggml_is_contiguous(knl)) {
        return false;
    }
    if (!is_plain_storage(knl) || !is_plain_storage(src) || !is_plain_storage(op)) {
        return false;
    }
    if (knl->ne[2] != 1 || knl->ne[3] != src->ne[2] || op->ne[2] != src->ne[2] || op->ne[3] != src->ne[3]) {
        return false;
    }
    const int32_t sx = ggml_get_op_params_i32(op, 0);
    const int32_t sy = ggml_get_op_params_i32(op, 1);
    const int32_t px = ggml_get_op_params_i32(op, 2);
    const int32_t py = ggml_get_op_params_i32(op, 3);
    const int32_t dx = ggml_get_op_params_i32(op, 4);
    const int32_t dy = ggml_get_op_params_i32(op, 5);
    return sx > 0 && sy > 0 && px >= 0 && py >= 0 && dx > 0 && dy > 0;
}

bool spacemit_kernel_conv_2d_dw_f32(spacemit_tile * tile_p, ggml_tensor * dst) {
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
    if (!spacemit_use_reference()) {
        conv_2d_dw_whcn_rvv(*tile_p, dst);
        return true;
    }
#endif
    conv_2d_dw_whcn_ref(*tile_p, dst);
    return true;
}

bool spacemit_dsv4_hc_pre_f32_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_DSV4_HC_PRE || op->src[0] == nullptr || op->src[1] == nullptr) {
        return false;
    }
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * w = op->src[1];
    if (!is_f32_rows(op) || !is_f32_rows(x) || !is_f32_rows(w) || !is_plain_storage(op) || !is_plain_storage(x) ||
        !is_plain_storage(w)) {
        return false;
    }
    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];
    if (x->ne[3] != 1 || op->ne[0] != n_embd || op->ne[1] != n_tokens || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    const bool gated = ggml_get_op_params_i32(op, 1) != 0;
    if (gated) {
        return w->ne[0] == n_embd && w->ne[1] == hc && w->ne[2] == n_tokens && w->ne[3] == 1;
    }
    return w->ne[0] == hc && w->ne[1] == n_tokens && w->ne[2] == 1 && w->ne[3] == 1;
}

bool spacemit_kernel_dsv4_hc_pre_f32(spacemit_tile * tile_p, ggml_tensor * dst) {
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
    if (!spacemit_use_reference()) {
        dsv4_hc_pre_f32_rvv(*tile_p, dst);
        return true;
    }
#endif
    dsv4_hc_pre_f32_ref(*tile_p, dst);
    return true;
}

bool spacemit_dsv4_hc_post_f32_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_DSV4_HC_POST || op->src[0] == nullptr || op->src[1] == nullptr ||
        op->src[2] == nullptr) {
        return false;
    }
    const ggml_tensor * x        = op->src[0];
    const ggml_tensor * residual = op->src[1];
    const ggml_tensor * post     = op->src[2];
    const ggml_tensor * comb     = op->src[3];
    if (!is_f32_rows(op) || !is_f32_rows(x) || !is_f32_rows(residual) || !is_f32_rows(post) ||
        !is_plain_storage(op) || !is_plain_storage(x) || !is_plain_storage(residual) || !is_plain_storage(post)) {
        return false;
    }
    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];
    if (x->ne[2] != 1 || x->ne[3] != 1 || residual->ne[0] != n_embd || residual->ne[2] != n_tokens ||
        residual->ne[3] != 1 || post->ne[0] != hc || post->ne[1] != n_tokens || post->ne[2] != 1 || post->ne[3] != 1 ||
        op->ne[0] != n_embd || op->ne[1] != hc || op->ne[2] != n_tokens || op->ne[3] != 1) {
        return false;
    }
    if (comb != nullptr) {
        if (!is_f32_rows(comb) || !is_plain_storage(comb) || comb->ne[0] != hc || comb->ne[1] != hc ||
            comb->ne[2] != n_tokens || comb->ne[3] != 1) {
            return false;
        }
    }
    return true;
}

bool spacemit_kernel_dsv4_hc_post_f32(spacemit_tile * tile_p, ggml_tensor * dst) {
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
    if (!spacemit_use_reference()) {
        dsv4_hc_post_f32_rvv(*tile_p, dst);
        return true;
    }
#endif
    dsv4_hc_post_f32_ref(*tile_p, dst);
    return true;
}

bool spacemit_lightning_indexer_f32_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_LIGHTNING_INDEXER || op->src[0] == nullptr || op->src[1] == nullptr ||
        op->src[2] == nullptr || op->src[3] == nullptr) {
        return false;
    }
    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];
    const ggml_tensor * w = op->src[2];
    const ggml_tensor * m = op->src[3];
    if (!is_f32_rows(op) || !is_f32_rows(q) || !is_f32_rows(w) || m->type != GGML_TYPE_F16 ||
        m->nb[0] != sizeof(ggml_fp16_t) || !is_plain_storage(op) || !is_plain_storage(q) || !is_plain_storage(w) ||
        !is_plain_storage(m)) {
        return false;
    }
    if (k->type != GGML_TYPE_F32 && ggml_get_type_traits(k->type)->to_float == nullptr) {
        return false;
    }
    if (k->nb[0] != ggml_type_size(k->type) || k->ne[0] % ggml_blck_size(k->type) != 0 || !is_plain_storage(k)) {
        return false;
    }
    return q->ne[0] == k->ne[0] && k->ne[1] == 1 && q->ne[1] == w->ne[0] && q->ne[2] == w->ne[1] && w->ne[2] == 1 &&
           m->ne[0] == k->ne[2] && m->ne[1] == q->ne[2] && m->ne[2] == 1 && q->ne[3] == k->ne[3] &&
           k->ne[3] == w->ne[3] && m->ne[3] > 0 && w->ne[3] % m->ne[3] == 0 && op->ne[0] == k->ne[2] &&
           op->ne[1] == q->ne[2] && op->ne[2] == 1 && op->ne[3] == q->ne[3];
}

size_t spacemit_lightning_indexer_f32_workspace(const ggml_tensor * node, uint32_t n_tiles) {
    const ggml_tensor * k = node->src[1];
    if (k->type == GGML_TYPE_F32) {
        return 0;
    }
    const uint32_t tiles = std::max<uint32_t>(1, n_tiles);
    return (size_t) tiles * GGML_PAD((size_t) k->ne[0] * sizeof(float), 64);
}

bool spacemit_kernel_lightning_indexer_f32(spacemit_tile * tile_p, ggml_tensor * dst) {
    const spacemit_tile & tile     = *tile_p;
    const ggml_tensor *   q        = dst->src[0];
    const ggml_tensor *   k        = dst->src[1];
    const ggml_tensor *   w        = dst->src[2];
    const ggml_tensor *   m        = dst->src[3];
    const int64_t         n_embd   = q->ne[0];
    const int64_t         n_head   = q->ne[1];
    const int64_t         n_tokens = q->ne[2];
    const int64_t         n_stream = q->ne[3];
    const int64_t         n_kv     = k->ne[2];
    const int64_t         nem3     = m->ne[3];

    if (n_kv == 0 || n_tokens == 0 || n_stream == 0) {
        return true;
    }

    const ggml_to_float_t k_to_float = k->type == GGML_TYPE_F32 ? nullptr : ggml_get_type_traits(k->type)->to_float;
    const size_t          per_tile   = GGML_PAD((size_t) n_embd * sizeof(float), 64);
    float *               k_scratch =
        k_to_float != nullptr ? reinterpret_cast<float *>(static_cast<char *>(tile.workspace) + tile.ith * per_tile) :
                                nullptr;

#if defined(GGML_FLAGOS_SPACEMIT_RVV)
    const bool use_rvv = !spacemit_use_reference();
#else
    const bool use_rvv = false;
#endif

    const auto score_one = [&](int64_t s, int64_t t, int64_t ik, const float * k_f32) {
        const float * w_row = reinterpret_cast<const float *>(static_cast<const char *>(w->data) + t * w->nb[1] +
                                                              s * w->nb[3]);
        const ggml_fp16_t * m_row = reinterpret_cast<const ggml_fp16_t *>(static_cast<const char *>(m->data) +
                                                                          t * m->nb[1] + (s % nem3) * m->nb[3]);
        float * dst_row = reinterpret_cast<float *>(static_cast<char *>(dst->data) + t * dst->nb[1] + s * dst->nb[3]);
        const char * q_tok = static_cast<const char *>(q->data) + t * q->nb[2] + s * q->nb[3];

        float score = 0.0f;
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
        if (use_rvv) {
            const size_t vlmax = __riscv_vsetvlmax_e32m4();
            if ((size_t) n_embd <= vlmax) {
                const size_t       vl   = __riscv_vsetvl_e32m4((size_t) n_embd);
                const vfloat32m4_t vk   = __riscv_vle32_v_f32m4(k_f32, vl);
                const vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
                for (int64_t h = 0; h < n_head; ++h) {
                    const float *      q_row = reinterpret_cast<const float *>(q_tok + h * q->nb[1]);
                    const vfloat32m4_t prod  = __riscv_vfmul_vv_f32m4(__riscv_vle32_v_f32m4(q_row, vl), vk, vl);
                    const float        qk    = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(prod, zero, vl));
                    if (qk > 0.0f) {
                        score += qk * w_row[h];
                    }
                }
            } else {
                for (int64_t h = 0; h < n_head; ++h) {
                    const float * q_row = reinterpret_cast<const float *>(q_tok + h * q->nb[1]);
                    const float   qk    = dot_f32_rvv(q_row, k_f32, n_embd);
                    if (qk > 0.0f) {
                        score += qk * w_row[h];
                    }
                }
            }
            dst_row[ik] = score + GGML_FP16_TO_FP32(m_row[ik]);
            return;
        }
#endif
        (void) use_rvv;
        for (int64_t h = 0; h < n_head; ++h) {
            const float * q_row = reinterpret_cast<const float *>(q_tok + h * q->nb[1]);
            const float   qk    = dot_f32_ref(q_row, k_f32, n_embd);
            if (qk > 0.0f) {
                score += qk * w_row[h];
            }
        }
        dst_row[ik] = score + GGML_FP16_TO_FP32(m_row[ik]);
    };

    if (n_stream * n_kv >= (int64_t) tile.nth) {
        // Split over (s, ik): dequantizes each K row once across all tokens in the batch.
        int64_t j0 = 0, j1 = 0;
        tile_range(n_stream * n_kv, tile, j0, j1);
        for (int64_t j = j0; j < j1; ++j) {
            const int64_t s     = j / n_kv;
            const int64_t ik    = j % n_kv;
            const char *  k_row = static_cast<const char *>(k->data) + ik * k->nb[2] + s * k->nb[3];
            const float * k_f32 = k_to_float != nullptr ? (k_to_float(k_row, k_scratch, n_embd), k_scratch) :
                                                          reinterpret_cast<const float *>(k_row);
            for (int64_t t = 0; t < n_tokens; ++t) {
                score_one(s, t, ik, k_f32);
            }
        }
    } else {
        // Short KV cache: split over (s, t, ik) so prefill tokens still fan out across all tiles.
        int64_t j0 = 0, j1 = 0;
        tile_range(n_stream * n_tokens * n_kv, tile, j0, j1);
        for (int64_t j = j0; j < j1; ++j) {
            const int64_t ik    = j % n_kv;
            const int64_t rem   = j / n_kv;
            const int64_t t     = rem % n_tokens;
            const int64_t s     = rem / n_tokens;
            const char *  k_row = static_cast<const char *>(k->data) + ik * k->nb[2] + s * k->nb[3];
            const float * k_f32 = k_to_float != nullptr ? (k_to_float(k_row, k_scratch, n_embd), k_scratch) :
                                                          reinterpret_cast<const float *>(k_row);
            score_one(s, t, ik, k_f32);
        }
    }
    return true;
}

bool spacemit_top_k_f32_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_TOP_K || op->src[0] == nullptr) {
        return false;
    }
    const ggml_tensor * src = op->src[0];
    return op->type == GGML_TYPE_I32 && op->nb[0] == sizeof(int32_t) && is_f32_rows(src) && is_plain_storage(src) &&
           is_plain_storage(op) && src->ne[0] <= INT32_MAX && op->ne[0] >= 0 && op->ne[0] <= src->ne[0] &&
           op->ne[1] == src->ne[1] && op->ne[2] == src->ne[2] && op->ne[3] == src->ne[3];
}

size_t spacemit_top_k_f32_workspace(const ggml_tensor * node, uint32_t n_tiles) {
    const ggml_tensor * src = node->src[0];
    if (src->ne[0] == 0) {
        return 0;
    }
    const int64_t  nr     = ggml_nrows(src);
    const uint32_t active = (uint32_t) std::min<int64_t>((int64_t) std::max<uint32_t>(1, n_tiles),
                                                         std::max<int64_t>(1, nr));
    return (size_t) active * GGML_PAD((size_t) src->ne[0] * sizeof(int32_t), 64);
}

bool spacemit_kernel_top_k_f32(spacemit_tile * tile_p, ggml_tensor * dst) {
    const spacemit_tile & tile  = *tile_p;
    const ggml_tensor *   src0  = dst->src[0];
    const int64_t         ne00  = src0->ne[0];
    const int64_t         ne01  = src0->ne[1];
    const int64_t         ne02  = src0->ne[2];
    const int64_t         ne03  = src0->ne[3];
    const int64_t         top_k = dst->ne[0];
    const int64_t         nr    = ne01 * ne02 * ne03;

    if (nr == 0 || top_k == 0 || (int64_t) tile.ith >= nr) {
        return true;
    }

    const size_t per_tile = GGML_PAD((size_t) ne00 * sizeof(int32_t), 64);
    int32_t *    tmp      = reinterpret_cast<int32_t *>(static_cast<char *>(tile.workspace) + tile.ith * per_tile);

    for (int64_t ir = tile.ith; ir < nr; ir += tile.nth) {
        const int64_t i3 = ir / (ne02 * ne01);
        const int64_t i2 = (ir / ne01) % ne02;
        const int64_t i1 = ir % ne01;

        const float * src_data = reinterpret_cast<const float *>(static_cast<const char *>(src0->data) +
                                                                 i1 * src0->nb[1] + i2 * src0->nb[2] + i3 * src0->nb[3]);
        int32_t *     dst_data = reinterpret_cast<int32_t *>(static_cast<char *>(dst->data) + i1 * dst->nb[1] +
                                                             i2 * dst->nb[2] + i3 * dst->nb[3]);

        if (top_k == ne00) {
            for (int64_t j = 0; j < ne00; ++j) {
                dst_data[j] = (int32_t) j;
            }
            continue;
        }

#if defined(GGML_FLAGOS_SPACEMIT_RVV)
        if (!spacemit_use_reference()) {
            for (int64_t j = 0; j < ne00;) {
                const size_t      vl  = __riscv_vsetvl_e32m4((size_t) (ne00 - j));
                const vuint32m4_t ids = __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(vl), (uint32_t) j, vl);
                __riscv_vse32_v_u32m4(reinterpret_cast<uint32_t *>(tmp + j), ids, vl);
                j += (int64_t) vl;
            }
        } else
#endif
        {
            for (int64_t j = 0; j < ne00; ++j) {
                tmp[j] = (int32_t) j;
            }
        }

        std::nth_element(tmp, tmp + top_k, tmp + ne00, top_k_cmp{ src_data });
        std::memcpy(dst_data, tmp, (size_t) top_k * sizeof(int32_t));
    }
    return true;
}

bool spacemit_top_k_mask_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_TOP_K_MASK || op->src[0] == nullptr || op->src[1] == nullptr) {
        return false;
    }
    const ggml_tensor * mask   = op->src[0];
    const ggml_tensor * top_k  = op->src[1];
    const ggml_tensor * score  = op->src[2];
    const ggml_tensor * blocks = op->src[3];
    const ggml_tensor * extra  = op->src[4];

    if (op->type != mask->type || (op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_F32)) {
        return false;
    }
    const size_t ts = ggml_type_size(op->type);
    if (op->nb[0] != ts || mask->nb[0] != ts || !is_plain_storage(op) || !is_plain_storage(mask)) {
        return false;
    }
    if (top_k->type != GGML_TYPE_I32 || !is_plain_storage(top_k) || op->ne[0] != mask->ne[0] ||
        op->ne[1] != top_k->ne[1] || op->ne[2] != top_k->ne[2] || op->ne[3] != top_k->ne[3]) {
        return false;
    }
    if (mask->ne[1] <= 0 || mask->ne[2] <= 0 || mask->ne[3] <= 0 || op->ne[1] % mask->ne[1] != 0 ||
        op->ne[2] % mask->ne[2] != 0 || op->ne[3] % mask->ne[3] != 0) {
        return false;
    }
    if (score != nullptr &&
        (score->type != GGML_TYPE_F32 || !is_plain_storage(score) || score->ne[1] != op->ne[1] ||
         score->ne[2] != op->ne[2] || score->ne[3] != op->ne[3])) {
        return false;
    }
    if (blocks != nullptr &&
        (blocks->type != GGML_TYPE_I32 || !is_plain_storage(blocks) || blocks->ne[2] != 1 || blocks->ne[3] != 1)) {
        return false;
    }
    if (extra != nullptr &&
        (extra->type != GGML_TYPE_I32 || !is_plain_storage(extra) || extra->ne[1] != op->ne[1] ||
         extra->ne[2] != op->ne[2] || extra->ne[3] != op->ne[3])) {
        return false;
    }
    return true;
}

bool spacemit_kernel_top_k_mask(spacemit_tile * tile_p, ggml_tensor * dst) {
    const spacemit_tile & tile   = *tile_p;
    const ggml_tensor *   mask   = dst->src[0];
    const ggml_tensor *   top_k  = dst->src[1];
    const ggml_tensor *   score  = dst->src[2];
    const ggml_tensor *   blocks = dst->src[3];
    const ggml_tensor *   extra  = dst->src[4];

    const int64_t n_kv    = mask->ne[0];
    const int64_t ne1     = dst->ne[1];
    const int64_t ne2     = dst->ne[2];
    const int64_t n_rows  = ggml_nelements(dst) == 0 ? 0 : ggml_nrows(dst);
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks != nullptr ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks != nullptr ? blocks->ne[1] : score != nullptr ? score->ne[0] : n_kv;
    const int64_t n_extra = extra != nullptr ? extra->ne[0] : 0;
    const size_t  ts      = ggml_type_size(dst->type);

    int64_t ir0 = 0, ir1 = 0;
    tile_range(n_rows, tile, ir0, ir1);

    const ggml_fp16_t ninf_f16 = GGML_FP32_TO_FP16(-INFINITY);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i1 = ir % ne1;
        const int64_t i2 = (ir / ne1) % ne2;
        const int64_t i3 = ir / (ne1 * ne2);

        const char * mask_row = static_cast<const char *>(mask->data) + (i1 % mask->ne[1]) * mask->nb[1] +
                                (i2 % mask->ne[2]) * mask->nb[2] + (i3 % mask->ne[3]) * mask->nb[3];
        char * dst_row = static_cast<char *>(dst->data) + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3];

        if (dst->type == GGML_TYPE_F16) {
            auto * out16 = reinterpret_cast<uint16_t *>(dst_row);
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
            if (!spacemit_use_reference()) {
                for (int64_t c = 0; c < n_kv;) {
                    const size_t vl = __riscv_vsetvl_e16m4((size_t) (n_kv - c));
                    __riscv_vse16_v_u16m4(out16 + c, __riscv_vmv_v_x_u16m4(ninf_f16, vl), vl);
                    c += (int64_t) vl;
                }
            } else
#endif
            {
                std::fill_n(out16, n_kv, ninf_f16);
            }
        } else {
            auto * out32 = reinterpret_cast<float *>(dst_row);
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
            if (!spacemit_use_reference()) {
                for (int64_t c = 0; c < n_kv;) {
                    const size_t vl = __riscv_vsetvl_e32m4((size_t) (n_kv - c));
                    __riscv_vse32_v_f32m4(out32 + c, __riscv_vfmv_v_f_f32m4(-INFINITY, vl), vl);
                    c += (int64_t) vl;
                }
            } else
#endif
            {
                std::fill_n(out32, n_kv, -INFINITY);
            }
        }

        const auto keep = [&](int32_t c) {
            if (c >= 0 && c < n_kv) {
                std::memcpy(dst_row + (size_t) c * ts, mask_row + (size_t) c * ts, ts);
            }
        };

        const char * top_k_row = static_cast<const char *>(top_k->data) + i1 * top_k->nb[1] + i2 * top_k->nb[2] +
                                 i3 * top_k->nb[3];
        const char * score_row = score != nullptr ?
                                     static_cast<const char *>(score->data) + i1 * score->nb[1] + i2 * score->nb[2] +
                                         i3 * score->nb[3] :
                                     nullptr;

        for (int64_t j = 0; j < n_top; ++j) {
            int32_t p = 0;
            std::memcpy(&p, top_k_row + (size_t) j * top_k->nb[0], sizeof(p));
            if (p < 0 || p >= n_pick) {
                continue;
            }
            if (score_row != nullptr) {
                float s = 0.0f;
                std::memcpy(&s, score_row + (size_t) p * score->nb[0], sizeof(s));
                if (!(s > -INFINITY)) {
                    continue;
                }
            }
            if (blocks == nullptr) {
                keep(p);
                continue;
            }
            const char * blk_row = static_cast<const char *>(blocks->data) + (size_t) p * blocks->nb[1];
            for (int64_t k = 0; k < n_blk; ++k) {
                int32_t cell = 0;
                std::memcpy(&cell, blk_row + (size_t) k * blocks->nb[0], sizeof(cell));
                keep(cell);
            }
        }

        if (extra != nullptr) {
            const char * extra_row = static_cast<const char *>(extra->data) + i1 * extra->nb[1] + i2 * extra->nb[2] +
                                     i3 * extra->nb[3];
            for (int64_t j = 0; j < n_extra; ++j) {
                int32_t cell = 0;
                std::memcpy(&cell, extra_row + (size_t) j * extra->nb[0], sizeof(cell));
                keep(cell);
            }
        }
    }
    return true;
}

bool spacemit_mul_mat_bf16_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_MUL_MAT || op->src[0] == nullptr || op->src[1] == nullptr ||
        op->src[2] != nullptr || op->src[3] != nullptr) {
        return false;
    }
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    if (w->type != GGML_TYPE_BF16 || op->type != GGML_TYPE_F32 ||
        (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_BF16)) {
        return false;
    }
    if (w->nb[0] != sizeof(uint16_t) || x->nb[0] != ggml_type_size(x->type) || op->nb[0] != sizeof(float)) {
        return false;
    }
    if (op->nb[0] > op->nb[1] || op->nb[1] > op->nb[2] || op->nb[2] > op->nb[3]) {
        return false;
    }
    if (x->ne[0] != w->ne[0] || op->ne[0] != w->ne[1] || op->ne[1] != x->ne[1] || op->ne[2] != x->ne[2] ||
        op->ne[3] != x->ne[3] || w->ne[2] <= 0 || w->ne[3] <= 0 || x->ne[2] % w->ne[2] != 0 ||
        x->ne[3] % w->ne[3] != 0) {
        return false;
    }
    const spacemit_layout lay = spacemit_storage_layout(w);
    if (lay == spacemit_layout::bf16_128 && (w->view_src != nullptr || w->ne[2] != 1 || w->ne[3] != 1)) {
        return false;
    }
    if (lay != spacemit_layout::bf16_128 && lay != spacemit_layout::plain) {
        return false;
    }
    if (x->type == GGML_TYPE_F32) {
        const ggml_prec p1 = ggml_prec_get_src(op, 1);
        if (p1 != GGML_PREC_UNDEFINED && p1 < GGML_PREC_BF16) {
            return false;
        }
    }
    return true;
}

size_t spacemit_mul_mat_bf16_workspace(const ggml_tensor * node, uint32_t n_tiles) {
    const ggml_tensor * w            = node->src[0];
    const ggml_tensor * x            = node->src[1];
    const int64_t       k            = x->ne[0];
    const int64_t       m            = x->ne[1] * x->ne[2] * x->ne[3];
    const bool          need_convert = x->type != GGML_TYPE_BF16 || !ggml_is_contiguous(x);
    const size_t        rhs_bytes    = need_convert ? GGML_PAD((size_t) m * (size_t) k * sizeof(uint16_t), 64) : 0;
    const bool          is_plain     = spacemit_storage_layout(w) == spacemit_layout::plain;
    const size_t        panel_bytes  = (is_plain && x->ne[1] >= 2 && k > 0 && k <= k_bf16_panel_max_k) ?
                                           (size_t) std::max<uint32_t>(1, n_tiles) *
                                                   GGML_PAD((size_t) k * (size_t) k_bf16_panel_cols * sizeof(float), 64) +
                                               64 :
                                           0;
    return rhs_bytes + panel_bytes;
}

bool spacemit_kernel_mul_mat_bf16(spacemit_tile * tile_p, ggml_tensor * dst) {
    spacemit_tile &     tile = *tile_p;
    const ggml_tensor *   w    = dst->src[0];
    const ggml_tensor *   x    = dst->src[1];
    const int64_t         k    = x->ne[0];
    const int64_t         n    = w->ne[1];
    const int64_t         ne11 = x->ne[1];
    const int64_t         ne12 = x->ne[2];
    const int64_t         ne13 = x->ne[3];
    const int64_t         m    = ne11 * ne12 * ne13;

    if (n == 0 || m == 0) {
        return true;
    }

    const bool      need_convert = x->type != GGML_TYPE_BF16 || !ggml_is_contiguous(x);
    const size_t    rhs_bytes    = need_convert ? GGML_PAD((size_t) m * (size_t) k * sizeof(uint16_t), 64) : 0;
    const uint16_t * rhs         = nullptr;

    if (need_convert) {
        auto * rhs_w = static_cast<uint16_t *>(tile.workspace);
        const auto convert_rows = [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                const int64_t i13 = r / (ne12 * ne11);
                const int64_t rem = r - i13 * ne12 * ne11;
                const int64_t i12 = rem / ne11;
                const int64_t i11 = rem - i12 * ne11;
                const char *  src_row =
                    static_cast<const char *>(x->data) + i11 * x->nb[1] + i12 * x->nb[2] + i13 * x->nb[3];
                uint16_t * dst_row = rhs_w + (size_t) r * (size_t) k;
                if (x->type == GGML_TYPE_F32) {
                    fp32_to_bf16_ref(reinterpret_cast<const float *>(src_row), dst_row, k);
                } else {
                    std::memcpy(dst_row, src_row, (size_t) k * sizeof(uint16_t));
                }
            }
        };

        if (tile.sync != nullptr) {
            if (m == 1) {
                int64_t c0 = 0, c1 = 0;
                tile_range(k, tile, c0, c1);
                if (c1 > c0) {
                    if (x->type == GGML_TYPE_F32) {
                        fp32_to_bf16_ref(static_cast<const float *>(x->data) + c0, rhs_w + c0, c1 - c0);
                    } else {
                        std::memcpy(rhs_w + c0, static_cast<const uint16_t *>(x->data) + c0,
                                    (size_t) (c1 - c0) * sizeof(uint16_t));
                    }
                }
            } else {
                int64_t r0 = 0, r1 = 0;
                tile_range(m, tile, r0, r1);
                convert_rows(r0, r1);
            }
            if (!spacemit_tile_sync(tile)) {
                return false;
            }
        } else if (tile.ith == 0) {
            convert_rows(0, m);
        }
        rhs = rhs_w;
    } else {
        rhs = static_cast<const uint16_t *>(x->data);
    }

    const spacemit_layout lay = spacemit_storage_layout(w);
    if (lay == spacemit_layout::bf16_128 && w->buffer != nullptr && !ggml_backend_buffer_is_host(w->buffer)) {
        const auto *  packed = static_cast<const uint16_t *>(w->data);
        const int64_t tiles  = n / (int64_t) spacemit_ime::bf16_row_tile;
        const int64_t jobs   = tiles * m;

        for (int64_t job = tile.ith; job < jobs; job += tile.nth) {
            const int64_t    col     = (job % tiles) * (int64_t) spacemit_ime::bf16_row_tile;
            const int64_t    r       = job / tiles;
            const int64_t    i13     = r / (ne12 * ne11);
            const int64_t    rem     = r - i13 * ne12 * ne11;
            const int64_t    i12     = rem / ne11;
            const int64_t    i11     = rem - i12 * ne11;
            const uint16_t * rhs_row = rhs + (size_t) r * (size_t) k;
            float *          dst_row = reinterpret_cast<float *>(static_cast<char *>(dst->data) + i11 * dst->nb[1] +
                                                                 i12 * dst->nb[2] + i13 * dst->nb[3]) +
                              col;
#if defined(GGML_FLAGOS_SPACEMIT_RVV) && defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
            if (!spacemit_use_reference()) {
                vec_dot_bf16_columns_rvv((size_t) k, packed + (size_t) col * (size_t) k, rhs_row, dst_row);
                continue;
            }
#endif
            mul_mat_bf16_128_tile_ref(k, packed + (size_t) col * (size_t) k, rhs_row, dst_row);
        }
        return true;
    }

    // Plain BF16 weight path (N % 128 != 0 such as Qwen4 N = 260, host-buffer weights, or batched 3-D/4-D).
    const int64_t r2 = ne12 / w->ne[2];
    const int64_t r3 = ne13 / w->ne[3];

#if defined(GGML_FLAGOS_SPACEMIT_RVV) && defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
    if (!spacemit_use_reference()) {
        const size_t panel_stride = GGML_PAD((size_t) k * (size_t) k_bf16_panel_cols * sizeof(float), 64);
        if (ne11 >= 2 && k > 0 && k <= k_bf16_panel_max_k && __riscv_vlenb() == 128 && tile.workspace != nullptr &&
            tile.workspace_size >= rhs_bytes + 64 + (size_t) tile.nth * panel_stride) {
            const uintptr_t scratch_base = GGML_PAD(reinterpret_cast<uintptr_t>(tile.workspace) + rhs_bytes, 64);
            auto *          packed       = reinterpret_cast<float *>(scratch_base + tile.ith * panel_stride);
            const int64_t   n_blocks     = div_up(n, k_bf16_panel_cols);
            const int64_t   total_blocks = n_blocks * ne12 * ne13;
            for (int64_t block = tile.ith; block < total_blocks; block += tile.nth) {
                const int64_t batch  = block / n_blocks;
                const int64_t i12    = batch % ne12;
                const int64_t i13    = batch / ne12;
                const int64_t col    = (block % n_blocks) * k_bf16_panel_cols;
                const size_t  vl     = __riscv_vsetvl_e32m1((size_t) std::min(k_bf16_panel_cols, n - col));
                const char *  weight = static_cast<const char *>(w->data) + (i12 / r2) * w->nb[2] +
                                       (i13 / r3) * w->nb[3] + col * w->nb[1];
                for (int64_t i = 0; i < k; ++i) {
                    const vuint16mf2_t bf16 =
                        __riscv_vlse16_v_u16mf2(reinterpret_cast<const uint16_t *>(weight + (size_t) i * w->nb[0]),
                                                (ptrdiff_t) w->nb[1], vl);
                    const vuint32m1_t bits = __riscv_vsll_vx_u32m1(__riscv_vzext_vf2_u32m1(bf16, vl), 16, vl);
                    __riscv_vse32_v_f32m1(packed + i * k_bf16_panel_cols, __riscv_vreinterpret_v_u32m1_f32m1(bits), vl);
                }
                const uint16_t * rhs_batch = rhs + (size_t) (batch * ne11) * (size_t) k;
                char *           out_batch =
                    static_cast<char *>(dst->data) + i12 * dst->nb[2] + i13 * dst->nb[3] + col * dst->nb[0];
                for (int64_t tok = 0; tok < ne11; tok += 4) {
                    const int        nr      = (int) std::min<int64_t>(4, ne11 - tok);
                    const uint16_t * rows[4] = {};
                    float *          outs[4] = {};
                    for (int j = 0; j < nr; ++j) {
                        rows[j] = rhs_batch + (size_t) (tok + j) * (size_t) k;
                        outs[j] = reinterpret_cast<float *>(out_batch + (tok + j) * dst->nb[1]);
                    }
                    switch (nr) {
                        case 4: mul_mat_bf16_blocked_dot_rvv<4>(k, vl, packed, rows, outs); break;
                        case 3: mul_mat_bf16_blocked_dot_rvv<3>(k, vl, packed, rows, outs); break;
                        case 2: mul_mat_bf16_blocked_dot_rvv<2>(k, vl, packed, rows, outs); break;
                        case 1: mul_mat_bf16_blocked_dot_rvv<1>(k, vl, packed, rows, outs); break;
                    }
                }
            }
            return true;
        }

        // Single-row / large-K RVV path: pair adjacent columns to share RHS loads.
        const int64_t n_pairs = div_up(n, 2);
        const int64_t jobs    = m * n_pairs;
        int64_t       j0 = 0, j1 = 0;
        tile_range(jobs, tile, j0, j1);
        for (int64_t job = j0; job < j1; ++job) {
            const int64_t    col     = (job % n_pairs) * 2;
            const int64_t    r       = job / n_pairs;
            const int64_t    i13     = r / (ne12 * ne11);
            const int64_t    rem     = r - i13 * ne12 * ne11;
            const int64_t    i12     = rem / ne11;
            const int64_t    i11     = rem - i12 * ne11;
            const char *     w_base  = static_cast<const char *>(w->data) + (i12 / r2) * w->nb[2] + (i13 / r3) * w->nb[3];
            const uint16_t * rhs_row = rhs + (size_t) r * (size_t) k;
            float *          dst_row = reinterpret_cast<float *>(static_cast<char *>(dst->data) + i11 * dst->nb[1] +
                                                                 i12 * dst->nb[2] + i13 * dst->nb[3]);
            const auto *     w0      = reinterpret_cast<const uint16_t *>(w_base + col * w->nb[1]);
            if (col + 1 < n) {
                const auto * w1 = reinterpret_cast<const uint16_t *>(w_base + (col + 1) * w->nb[1]);
                vec_dot_bf16_rvv_ordered_x2(k, dst_row + col, w0, w1, rhs_row);
            } else {
                dst_row[col] = vec_dot_bf16_rvv_ordered(k, w0, rhs_row);
            }
        }
        return true;
    }
#endif
    (void) rhs_bytes;

    // Portable scalar reference (host tests & GGML_FLAGOS_KERNEL_VARIANTS=0).
    const int64_t jobs = m * n;
    int64_t       j0 = 0, j1 = 0;
    tile_range(jobs, tile, j0, j1);
    for (int64_t job = j0; job < j1; ++job) {
        const int64_t    col     = job % n;
        const int64_t    r       = job / n;
        const int64_t    i13     = r / (ne12 * ne11);
        const int64_t    rem     = r - i13 * ne12 * ne11;
        const int64_t    i12     = rem / ne11;
        const int64_t    i11     = rem - i12 * ne11;
        const auto *     w_row   = reinterpret_cast<const uint16_t *>(static_cast<const char *>(w->data) +
                                                                      col * w->nb[1] + (i12 / r2) * w->nb[2] +
                                                                      (i13 / r3) * w->nb[3]);
        const uint16_t * rhs_row = rhs + (size_t) r * (size_t) k;
        float *          dst_row = reinterpret_cast<float *>(static_cast<char *>(dst->data) + i11 * dst->nb[1] +
                                                             i12 * dst->nb[2] + i13 * dst->nb[3]);
        dst_row[col]             = dot_bf16_ref(k, w_row, rhs_row);
    }
    return true;
}

bool spacemit_get_rows_f16_bf16_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_GET_ROWS || op->src[0] == nullptr || op->src[1] == nullptr) {
        return false;
    }
    const ggml_tensor * src = op->src[0];
    const ggml_tensor * idx = op->src[1];
    if (!is_f32_rows(op) || idx->type != GGML_TYPE_I32) {
        return false;
    }
    if ((src->type != GGML_TYPE_F16 && src->type != GGML_TYPE_BF16) || src->nb[0] != sizeof(uint16_t)) {
        return false;
    }
    if (op->ne[0] != src->ne[0] || idx->ne[3] != 1 || op->ne[1] != idx->ne[0] || op->ne[2] != idx->ne[1] ||
        op->ne[3] != idx->ne[2] || src->ne[2] != idx->ne[1] || src->ne[3] != idx->ne[2] ||
        ggml_nrows(op) != ggml_nelements(idx)) {
        return false;
    }
    return is_plain_storage(src) && is_plain_storage(idx) && is_plain_storage(op);
}

bool spacemit_kernel_get_rows_f16_bf16(spacemit_tile * tile_p, ggml_tensor * dst) {
    const spacemit_tile & tile = *tile_p;
    const ggml_tensor *   src0 = dst->src[0];
    const ggml_tensor *   src1 = dst->src[1];
    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);
    if (nr == 0 || nc == 0) {
        return true;
    }

    int64_t ir0 = 0, ir1 = 0;
    tile_range(nr, tile, ir0, ir1);
    const bool is_f16 = src0->type == GGML_TYPE_F16;

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i / (ne11 * ne10);
        const int64_t i11 = (i - i12 * ne11 * ne10) / ne10;
        const int64_t i10 = i - i12 * ne11 * ne10 - i11 * ne10;
        int32_t       row = 0;
        std::memcpy(&row, static_cast<const char *>(src1->data) + i10 * nb10 + i11 * nb11 + i12 * nb12, sizeof(row));
        if (row < 0 || row >= ne01) {
            GGML_LOG_ERROR("FlagOS SpacemiT: get_rows.f16_bf16: row %d out of [0, %lld)\n", row, (long long) ne01);
            return false;
        }
        const auto * src_row = reinterpret_cast<const uint16_t *>(
            static_cast<const char *>(src0->data) + (size_t) row * nb01 + i11 * nb02 + i12 * nb03);
        auto * dst_row =
            reinterpret_cast<float *>(static_cast<char *>(dst->data) + i10 * nb1 + i11 * nb2 + i12 * nb3);

#if defined(GGML_FLAGOS_SPACEMIT_RVV)
        if (!spacemit_use_reference()) {
            if (is_f16) {
                const auto * s16 = reinterpret_cast<const _Float16 *>(src_row);
                for (int64_t c = 0; c < nc;) {
                    const size_t vl = __riscv_vsetvl_e16m2((size_t) (nc - c));
                    __riscv_vse32_v_f32m4(dst_row + c, __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(s16 + c, vl), vl),
                                          vl);
                    c += (int64_t) vl;
                }
            } else {
                for (int64_t c = 0; c < nc;) {
                    const size_t      vl   = __riscv_vsetvl_e16m2((size_t) (nc - c));
                    const vuint32m4_t bits = __riscv_vsll_vx_u32m4(
                        __riscv_vzext_vf2_u32m4(__riscv_vle16_v_u16m2(src_row + c, vl), vl), 16, vl);
                    __riscv_vse32_v_f32m4(dst_row + c, __riscv_vreinterpret_v_u32m4_f32m4(bits), vl);
                    c += (int64_t) vl;
                }
            }
            continue;
        }
#endif
        if (is_f16) {
            for (int64_t c = 0; c < nc; ++c) {
                dst_row[c] = GGML_FP16_TO_FP32(src_row[c]);
            }
        } else {
            for (int64_t c = 0; c < nc; ++c) {
                dst_row[c] = bf16_bits_to_f32(src_row[c]);
            }
        }
    }
    return true;
}

bool spacemit_get_rows_iq4_nl_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_GET_ROWS || op->src[0] == nullptr || op->src[1] == nullptr) {
        return false;
    }
    const ggml_tensor * src = op->src[0];
    const ggml_tensor * idx = op->src[1];
    if (!is_f32_rows(op) || idx->type != GGML_TYPE_I32 || src->type != GGML_TYPE_IQ4_NL) {
        return false;
    }
    if (!ggml_is_contiguous(src) || src->nb[0] != ggml_type_size(src->type) ||
        src->ne[0] % ggml_blck_size(src->type) != 0 || op->ne[0] != src->ne[0] || idx->ne[3] != 1 ||
        op->ne[1] != idx->ne[0] || op->ne[2] != idx->ne[1] || op->ne[3] != idx->ne[2] || src->ne[2] != idx->ne[1] ||
        src->ne[3] != idx->ne[2] || ggml_nrows(op) != ggml_nelements(idx)) {
        return false;
    }
    return is_plain_storage(src) && is_plain_storage(idx) && is_plain_storage(op);
}

bool spacemit_kernel_get_rows_iq4_nl(spacemit_tile * tile_p, ggml_tensor * dst) {
    const spacemit_tile & tile = *tile_p;
    const ggml_tensor *   src0 = dst->src[0];
    const ggml_tensor *   src1 = dst->src[1];
    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t         nc       = ne00;
    const int64_t         nr       = ggml_nelements(src1);
    const ggml_to_float_t to_float = ggml_get_type_traits(GGML_TYPE_IQ4_NL)->to_float;
    if (nr == 0 || nc == 0) {
        return true;
    }

    int64_t ir0 = 0, ir1 = 0;
    tile_range(nr, tile, ir0, ir1);
    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i / (ne11 * ne10);
        const int64_t i11 = (i - i12 * ne11 * ne10) / ne10;
        const int64_t i10 = i - i12 * ne11 * ne10 - i11 * ne10;
        int32_t       row = 0;
        std::memcpy(&row, static_cast<const char *>(src1->data) + i10 * nb10 + i11 * nb11 + i12 * nb12, sizeof(row));
        if (row < 0 || row >= ne01) {
            GGML_LOG_ERROR("FlagOS SpacemiT: get_rows.iq4_nl: row %d out of [0, %lld)\n", row, (long long) ne01);
            return false;
        }
        const char * src_row = static_cast<const char *>(src0->data) + (size_t) row * nb01 + i11 * nb02 + i12 * nb03;
        auto *       dst_row =
            reinterpret_cast<float *>(static_cast<char *>(dst->data) + i10 * nb1 + i11 * nb2 + i12 * nb3);
        to_float(src_row, dst_row, nc);
    }
    return true;
}

bool spacemit_cont_strided_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_CONT || op->src[0] == nullptr) {
        return false;
    }
    const ggml_tensor * src = op->src[0];
    if (src->type != op->type) {
        return false;
    }
    switch (src->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_I32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_I16:
            break;
        default:
            return false;
    }
    return ggml_is_contiguous(op) && ggml_nelements(src) == ggml_nelements(op) && is_plain_storage(src) &&
           is_plain_storage(op);
}

bool spacemit_kernel_cont_strided(spacemit_tile * tile_p, ggml_tensor * dst) {
    const spacemit_tile & tile = *tile_p;
    const size_t          ts   = ggml_type_size(dst->type);
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
    if (!spacemit_use_reference()) {
        if (ts == 4) {
            cont_strided_rvv<uint32_t>(tile, dst);
        } else {
            cont_strided_rvv<uint16_t>(tile, dst);
        }
        return true;
    }
#endif
    if (ts == 4) {
        cont_strided_ref<uint32_t>(tile, dst);
    } else {
        cont_strided_ref<uint16_t>(tile, dst);
    }
    return true;
}

bool spacemit_fill_f16_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_FILL || op->src[0] == nullptr) {
        return false;
    }
    const ggml_tensor * src = op->src[0];
    return op->type == GGML_TYPE_F16 && src->type == GGML_TYPE_F16 && op->nb[0] == sizeof(ggml_fp16_t) &&
           ggml_are_same_shape(src, op) && is_plain_storage(op);
}

bool spacemit_kernel_fill_f16(spacemit_tile * tile_p, ggml_tensor * dst) {
    const spacemit_tile & tile = *tile_p;
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t, nb, dst, nb)

    if (ggml_nelements(dst) == 0) {
        return true;
    }

    float cf = 0.0f;
    std::memcpy(&cf, dst->op_params, sizeof(cf));
    const ggml_fp16_t val = GGML_FP32_TO_FP16(cf);
    const int64_t     nr  = ggml_nrows(dst);

    const auto fill_span = [&](uint16_t * out, int64_t count) {
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
        if (!spacemit_use_reference()) {
            for (int64_t i = 0; i < count;) {
                const size_t vl = __riscv_vsetvl_e16m4((size_t) (count - i));
                __riscv_vse16_v_u16m4(out + i, __riscv_vmv_v_x_u16m4(val, vl), vl);
                i += (int64_t) vl;
            }
            return;
        }
#endif
        std::fill_n(out, count, val);
    };

    if (nr == 1) {
        int64_t c0 = 0, c1 = 0;
        tile_range(ne0, tile, c0, c1);
        if (c1 > c0) {
            fill_span(static_cast<uint16_t *>(dst->data) + c0, c1 - c0);
        }
        return true;
    }

    int64_t ir0 = 0, ir1 = 0;
    tile_range(nr, tile, ir0, ir1);
    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i3 = ir / (ne2 * ne1);
        const int64_t i2 = (ir / ne1) % ne2;
        const int64_t i1 = ir % ne1;
        auto *        y  = reinterpret_cast<uint16_t *>(static_cast<char *>(dst->data) + i1 * nb1 + i2 * nb2 + i3 * nb3);
        fill_span(y, ne0);
    }
    return true;
}
