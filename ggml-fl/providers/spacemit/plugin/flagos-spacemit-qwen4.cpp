#include "flagos-spacemit-qwen4.h"

#include "flagos-spacemit-ime-attn.h"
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
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>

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
    if (nr == 1 && ne0 >= 256) {
        int64_t b0 = 0, b1 = 0;
        tile_range((ne0 + 15) / 16, tile, b0, b1);
        const int64_t c0 = std::min(ne0, b0 * 16);
        const int64_t c1 = std::min(ne0, b1 * 16);
        const float * x = reinterpret_cast<const float *>(src0->data);
        float *       y = reinterpret_cast<float *>(dst->data);
        for (int64_t i = c0; i < c1; ++i) {
            y[i] = op(x[i]);
        }
        return;
    }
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
    if (nr == 1 && ne0 >= 256) {
        int64_t b0 = 0, b1 = 0;
        tile_range((ne0 + 15) / 16, tile, b0, b1);
        const int64_t c0 = std::min(ne0, b0 * 16);
        const int64_t c1 = std::min(ne0, b1 * 16);
        const float * x = reinterpret_cast<const float *>(src0->data);
        float *       y = reinterpret_cast<float *>(dst->data);
        for (int64_t i = c0; i < c1;) {
            const size_t vl = __riscv_vsetvl_e32m4((size_t) (c1 - i));
            __riscv_vse32_v_f32m4(y + i, Op::apply(__riscv_vle32_v_f32m4(x + i, vl), vl), vl);
            i += (int64_t) vl;
        }
        return;
    }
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
enum hc_exec_mode : int {
    hc_mode_legacy = 0,
    hc_mode_opt    = 1,  // chunk=128, e32m4 HC_POST, 4-stream unrolled HC_PRE + vfrec7 2-NR sigmoid
    hc_mode_opt256 = 2,  // chunk=256, e32m8 HC_POST
};

int hc_mode_from_env() {
    static std::atomic<int>      cached{ hc_mode_opt };
    static std::atomic<uint32_t> seen{ 0 };
    return spacemit_cached_switch(cached, seen, []() -> int {
        const char * v = std::getenv("FLAGOS_SPACEMIT_HC");
        if (v == nullptr || v[0] == '\0' || std::strcmp(v, "opt") == 0 || std::strcmp(v, "128") == 0) {
            return hc_mode_opt;
        }
        if (std::strcmp(v, "opt256") == 0 || std::strcmp(v, "256") == 0) {
            return hc_mode_opt256;
        }
        if (std::strcmp(v, "legacy") == 0 || std::strcmp(v, "64") == 0) {
            return hc_mode_legacy;
        }
        return hc_mode_opt;
    });
}

// NaN/subnormal-safe sigmoid: e = exp(-|g|) in [0, 1], denom = 1 + e in [1, 2], r = vfrec7 + 2 NR steps,
// result = (g < 0) ? e * r : r. Avoids vfmax maxNum NaN-swallowing and overflow/subnormal reciprocal issues.
static inline vfloat32m2_t rvv_sigmoid_f32m2(vfloat32m2_t g, size_t vl) {
    const vfloat32m2_t neg_abs = __riscv_vfsgnjn_vf_f32m2(g, 0.0f, vl);
    const vfloat32m2_t e       = rvv_expf_approx_f32m2(neg_abs, vl);
    const vfloat32m2_t denom   = __riscv_vfadd_vf_f32m2(e, 1.0f, vl);
    const vfloat32m2_t two     = __riscv_vfmv_v_f_f32m2(2.0f, vl);
    vfloat32m2_t       r       = __riscv_vfrec7_v_f32m2(denom, vl);
    r                          = __riscv_vfmul_vv_f32m2(r, __riscv_vfnmsac_vv_f32m2(two, denom, r, vl), vl);
    r                          = __riscv_vfmul_vv_f32m2(r, __riscv_vfnmsac_vv_f32m2(two, denom, r, vl), vl);
    const vbool16_t    neg_m   = __riscv_vmflt_vf_f32m2_b16(g, 0.0f, vl);
    return __riscv_vfmul_vv_f32m2_mu(neg_m, r, r, e, vl);
}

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
    const int     mode     = hc_mode_from_env();
    const int64_t chunk    = mode == hc_mode_opt256 ? 256 : (mode == hc_mode_opt ? 128 : k_hc_chunk);
    const int64_t n_chunks = div_up(n_embd, chunk);
    int64_t       t0 = 0, t1 = 0;
    tile_range(n_tokens * n_chunks, tile, t0, t1);

    for (int64_t task = t0; task < t1; ++task) {
        const int64_t it = task / n_chunks;
        const int64_t d0 = (task % n_chunks) * chunk;
        const int64_t d1 = std::min(n_embd, d0 + chunk);

        const char * x_tok = static_cast<const char *>(x->data) + it * x->nb[2];
        float *      d_tok = reinterpret_cast<float *>(static_cast<char *>(dst->data) + it * dst->nb[1]);

        if (gated) {
            const char * w_tok = static_cast<const char *>(weights->data) + it * weights->nb[2];
            if (mode == hc_mode_legacy) {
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
            } else if (hc == 4) {
                const float * xp0 = reinterpret_cast<const float *>(x_tok + 0 * x->nb[1]);
                const float * xp1 = reinterpret_cast<const float *>(x_tok + 1 * x->nb[1]);
                const float * xp2 = reinterpret_cast<const float *>(x_tok + 2 * x->nb[1]);
                const float * xp3 = reinterpret_cast<const float *>(x_tok + 3 * x->nb[1]);
                const float * gp0 = reinterpret_cast<const float *>(w_tok + 0 * weights->nb[1]);
                const float * gp1 = reinterpret_cast<const float *>(w_tok + 1 * weights->nb[1]);
                const float * gp2 = reinterpret_cast<const float *>(w_tok + 2 * weights->nb[1]);
                const float * gp3 = reinterpret_cast<const float *>(w_tok + 3 * weights->nb[1]);
                for (int64_t d = d0; d < d1;) {
                    const size_t       vl   = __riscv_vsetvl_e32m2((size_t) (d1 - d));
                    const vfloat32m2_t sg0  = rvv_sigmoid_f32m2(__riscv_vle32_v_f32m2(gp0 + d, vl), vl);
                    vfloat32m2_t       acc0 = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(xp0 + d, vl), sg0, vl);
                    const vfloat32m2_t sg1  = rvv_sigmoid_f32m2(__riscv_vle32_v_f32m2(gp1 + d, vl), vl);
                    vfloat32m2_t       acc1 = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(xp1 + d, vl), sg1, vl);
                    const vfloat32m2_t sg2  = rvv_sigmoid_f32m2(__riscv_vle32_v_f32m2(gp2 + d, vl), vl);
                    acc0                    = __riscv_vfmacc_vv_f32m2(acc0, __riscv_vle32_v_f32m2(xp2 + d, vl), sg2, vl);
                    const vfloat32m2_t sg3  = rvv_sigmoid_f32m2(__riscv_vle32_v_f32m2(gp3 + d, vl), vl);
                    acc1                    = __riscv_vfmacc_vv_f32m2(acc1, __riscv_vle32_v_f32m2(xp3 + d, vl), sg3, vl);
                    const vfloat32m2_t acc  = __riscv_vfadd_vv_f32m2(acc0, acc1, vl);
                    __riscv_vse32_v_f32m2(d_tok + d, __riscv_vfmul_vf_f32m2(acc, scale, vl), vl);
                    d += (int64_t) vl;
                }
            } else {
                for (int64_t d = d0; d < d1;) {
                    const size_t vl  = __riscv_vsetvl_e32m2((size_t) (d1 - d));
                    vfloat32m2_t acc = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                    for (int64_t ih = 0; ih < hc; ++ih) {
                        const float *      xp = reinterpret_cast<const float *>(x_tok + ih * x->nb[1]) + d;
                        const float *      gp = reinterpret_cast<const float *>(w_tok + ih * weights->nb[1]) + d;
                        const vfloat32m2_t vx = __riscv_vle32_v_f32m2(xp, vl);
                        const vfloat32m2_t sg = rvv_sigmoid_f32m2(__riscv_vle32_v_f32m2(gp, vl), vl);
                        acc                   = __riscv_vfmacc_vv_f32m2(acc, vx, sg, vl);
                    }
                    __riscv_vse32_v_f32m2(d_tok + d, __riscv_vfmul_vf_f32m2(acc, scale, vl), vl);
                    d += (int64_t) vl;
                }
            }
        } else {
            const float * w_tok = reinterpret_cast<const float *>(static_cast<const char *>(weights->data) +
                                                                  it * weights->nb[1]);
            if (mode != hc_mode_legacy && hc == 4) {
                const float * xp0 = reinterpret_cast<const float *>(x_tok + 0 * x->nb[1]);
                const float * xp1 = reinterpret_cast<const float *>(x_tok + 1 * x->nb[1]);
                const float * xp2 = reinterpret_cast<const float *>(x_tok + 2 * x->nb[1]);
                const float * xp3 = reinterpret_cast<const float *>(x_tok + 3 * x->nb[1]);
                const float   w0 = w_tok[0], w1 = w_tok[1], w2 = w_tok[2], w3 = w_tok[3];
                for (int64_t d = d0; d < d1;) {
                    const size_t vl  = __riscv_vsetvl_e32m4((size_t) (d1 - d));
                    vfloat32m4_t acc = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(xp0 + d, vl), w0, vl);
                    acc              = __riscv_vfmacc_vf_f32m4(acc, w1, __riscv_vle32_v_f32m4(xp1 + d, vl), vl);
                    acc              = __riscv_vfmacc_vf_f32m4(acc, w2, __riscv_vle32_v_f32m4(xp2 + d, vl), vl);
                    acc              = __riscv_vfmacc_vf_f32m4(acc, w3, __riscv_vle32_v_f32m4(xp3 + d, vl), vl);
                    __riscv_vse32_v_f32m4(d_tok + d, __riscv_vfmul_vf_f32m4(acc, scale, vl), vl);
                    d += (int64_t) vl;
                }
            } else {
                for (int64_t d = d0; d < d1;) {
                    const size_t vl  = __riscv_vsetvl_e32m4((size_t) (d1 - d));
                    vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                    for (int64_t ih = 0; ih < hc; ++ih) {
                        const float *      xp = reinterpret_cast<const float *>(x_tok + ih * x->nb[1]) + d;
                        const vfloat32m4_t vx = __riscv_vle32_v_f32m4(xp, vl);
                        acc                   = __riscv_vfmacc_vf_f32m4(acc, w_tok[ih], vx, vl);
                    }
                    __riscv_vse32_v_f32m4(d_tok + d, __riscv_vfmul_vf_f32m4(acc, scale, vl), vl);
                    d += (int64_t) vl;
                }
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
    const int mode = hc_mode_from_env();
    if (mode == hc_mode_legacy) {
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
        return;
    }

    // Decompose by (token, chunk) so block_out (x) is loaded once and reused across all hc streams.
    const int64_t chunk    = mode == hc_mode_opt256 ? 256 : 128;
    const int64_t n_chunks = div_up(n_embd, chunk);
    int64_t       t0 = 0, t1 = 0;
    tile_range(n_tokens * n_chunks, tile, t0, t1);

    for (int64_t task = t0; task < t1; ++task) {
        const int64_t it    = task / n_chunks;
        const int64_t d0    = (task % n_chunks) * chunk;
        const int64_t d1    = std::min(n_embd, d0 + chunk);
        const float * xp    = reinterpret_cast<const float *>(static_cast<const char *>(x->data) + it * x->nb[1]);
        const float * p_tok = reinterpret_cast<const float *>(static_cast<const char *>(post->data) + it * post->nb[1]);
        const char *  r_tok = static_cast<const char *>(residual->data) + it * residual->nb[2];
        char *        d_tok = static_cast<char *>(dst->data) + it * dst->nb[2];

        if (comb == nullptr) {
            if (mode == hc_mode_opt256) {
                if (hc == 4) {
                    const float   p0 = p_tok[0], p1 = p_tok[1], p2 = p_tok[2], p3 = p_tok[3];
                    const float * r0 = reinterpret_cast<const float *>(r_tok + 0 * residual->nb[1]);
                    const float * r1 = reinterpret_cast<const float *>(r_tok + 1 * residual->nb[1]);
                    const float * r2 = reinterpret_cast<const float *>(r_tok + 2 * residual->nb[1]);
                    const float * r3 = reinterpret_cast<const float *>(r_tok + 3 * residual->nb[1]);
                    float *       o0 = reinterpret_cast<float *>(d_tok + 0 * dst->nb[1]);
                    float *       o1 = reinterpret_cast<float *>(d_tok + 1 * dst->nb[1]);
                    float *       o2 = reinterpret_cast<float *>(d_tok + 2 * dst->nb[1]);
                    float *       o3 = reinterpret_cast<float *>(d_tok + 3 * dst->nb[1]);
                    for (int64_t d = d0; d < d1;) {
                        const size_t       vl = __riscv_vsetvl_e32m8((size_t) (d1 - d));
                        const vfloat32m8_t vx = __riscv_vle32_v_f32m8(xp + d, vl);
                        __riscv_vse32_v_f32m8(o0 + d, __riscv_vfmacc_vf_f32m8(__riscv_vle32_v_f32m8(r0 + d, vl), p0, vx, vl), vl);
                        __riscv_vse32_v_f32m8(o1 + d, __riscv_vfmacc_vf_f32m8(__riscv_vle32_v_f32m8(r1 + d, vl), p1, vx, vl), vl);
                        __riscv_vse32_v_f32m8(o2 + d, __riscv_vfmacc_vf_f32m8(__riscv_vle32_v_f32m8(r2 + d, vl), p2, vx, vl), vl);
                        __riscv_vse32_v_f32m8(o3 + d, __riscv_vfmacc_vf_f32m8(__riscv_vle32_v_f32m8(r3 + d, vl), p3, vx, vl), vl);
                        d += (int64_t) vl;
                    }
                } else {
                    for (int64_t d = d0; d < d1;) {
                        const size_t       vl = __riscv_vsetvl_e32m8((size_t) (d1 - d));
                        const vfloat32m8_t vx = __riscv_vle32_v_f32m8(xp + d, vl);
                        for (int64_t idst = 0; idst < hc; ++idst) {
                            const float * rp = reinterpret_cast<const float *>(r_tok + idst * residual->nb[1]) + d;
                            float *       dp = reinterpret_cast<float *>(d_tok + idst * dst->nb[1]) + d;
                            __riscv_vse32_v_f32m8(dp, __riscv_vfmacc_vf_f32m8(__riscv_vle32_v_f32m8(rp, vl), p_tok[idst], vx, vl), vl);
                        }
                        d += (int64_t) vl;
                    }
                }
            } else {
                if (hc == 4) {
                    const float   p0 = p_tok[0], p1 = p_tok[1], p2 = p_tok[2], p3 = p_tok[3];
                    const float * r0 = reinterpret_cast<const float *>(r_tok + 0 * residual->nb[1]);
                    const float * r1 = reinterpret_cast<const float *>(r_tok + 1 * residual->nb[1]);
                    const float * r2 = reinterpret_cast<const float *>(r_tok + 2 * residual->nb[1]);
                    const float * r3 = reinterpret_cast<const float *>(r_tok + 3 * residual->nb[1]);
                    float *       o0 = reinterpret_cast<float *>(d_tok + 0 * dst->nb[1]);
                    float *       o1 = reinterpret_cast<float *>(d_tok + 1 * dst->nb[1]);
                    float *       o2 = reinterpret_cast<float *>(d_tok + 2 * dst->nb[1]);
                    float *       o3 = reinterpret_cast<float *>(d_tok + 3 * dst->nb[1]);
                    for (int64_t d = d0; d < d1;) {
                        const size_t       vl = __riscv_vsetvl_e32m4((size_t) (d1 - d));
                        const vfloat32m4_t vx = __riscv_vle32_v_f32m4(xp + d, vl);
                        __riscv_vse32_v_f32m4(o0 + d, __riscv_vfmacc_vf_f32m4(__riscv_vle32_v_f32m4(r0 + d, vl), p0, vx, vl), vl);
                        __riscv_vse32_v_f32m4(o1 + d, __riscv_vfmacc_vf_f32m4(__riscv_vle32_v_f32m4(r1 + d, vl), p1, vx, vl), vl);
                        __riscv_vse32_v_f32m4(o2 + d, __riscv_vfmacc_vf_f32m4(__riscv_vle32_v_f32m4(r2 + d, vl), p2, vx, vl), vl);
                        __riscv_vse32_v_f32m4(o3 + d, __riscv_vfmacc_vf_f32m4(__riscv_vle32_v_f32m4(r3 + d, vl), p3, vx, vl), vl);
                        d += (int64_t) vl;
                    }
                } else {
                    for (int64_t d = d0; d < d1;) {
                        const size_t       vl = __riscv_vsetvl_e32m4((size_t) (d1 - d));
                        const vfloat32m4_t vx = __riscv_vle32_v_f32m4(xp + d, vl);
                        for (int64_t idst = 0; idst < hc; ++idst) {
                            const float * rp = reinterpret_cast<const float *>(r_tok + idst * residual->nb[1]) + d;
                            float *       dp = reinterpret_cast<float *>(d_tok + idst * dst->nb[1]) + d;
                            __riscv_vse32_v_f32m4(dp, __riscv_vfmacc_vf_f32m4(__riscv_vle32_v_f32m4(rp, vl), p_tok[idst], vx, vl), vl);
                        }
                        d += (int64_t) vl;
                    }
                }
            }
        } else {
            const char * c_tok = static_cast<const char *>(comb->data) + it * comb->nb[2];
            if (hc == 4) {
                const float * c0 = reinterpret_cast<const float *>(c_tok + 0 * comb->nb[1]);
                const float * c1 = reinterpret_cast<const float *>(c_tok + 1 * comb->nb[1]);
                const float * c2 = reinterpret_cast<const float *>(c_tok + 2 * comb->nb[1]);
                const float * c3 = reinterpret_cast<const float *>(c_tok + 3 * comb->nb[1]);
                const float * r0 = reinterpret_cast<const float *>(r_tok + 0 * residual->nb[1]);
                const float * r1 = reinterpret_cast<const float *>(r_tok + 1 * residual->nb[1]);
                const float * r2 = reinterpret_cast<const float *>(r_tok + 2 * residual->nb[1]);
                const float * r3 = reinterpret_cast<const float *>(r_tok + 3 * residual->nb[1]);
                float *       o0 = reinterpret_cast<float *>(d_tok + 0 * dst->nb[1]);
                float *       o1 = reinterpret_cast<float *>(d_tok + 1 * dst->nb[1]);
                float *       o2 = reinterpret_cast<float *>(d_tok + 2 * dst->nb[1]);
                float *       o3 = reinterpret_cast<float *>(d_tok + 3 * dst->nb[1]);
                for (int64_t d = d0; d < d1;) {
                    const size_t       vl  = __riscv_vsetvl_e32m4((size_t) (d1 - d));
                    const vfloat32m4_t vx  = __riscv_vle32_v_f32m4(xp + d, vl);
                    const vfloat32m4_t vr0 = __riscv_vle32_v_f32m4(r0 + d, vl);
                    const vfloat32m4_t vr1 = __riscv_vle32_v_f32m4(r1 + d, vl);
                    const vfloat32m4_t vr2 = __riscv_vle32_v_f32m4(r2 + d, vl);
                    const vfloat32m4_t vr3 = __riscv_vle32_v_f32m4(r3 + d, vl);
                    float * const      outs[4] = { o0, o1, o2, o3 };
                    for (int64_t idst = 0; idst < 4; ++idst) {
                        vfloat32m4_t acc = __riscv_vfmul_vf_f32m4(vx, p_tok[idst], vl);
                        acc              = __riscv_vfmacc_vf_f32m4(acc, c0[idst], vr0, vl);
                        acc              = __riscv_vfmacc_vf_f32m4(acc, c1[idst], vr1, vl);
                        acc              = __riscv_vfmacc_vf_f32m4(acc, c2[idst], vr2, vl);
                        acc              = __riscv_vfmacc_vf_f32m4(acc, c3[idst], vr3, vl);
                        __riscv_vse32_v_f32m4(outs[idst] + d, acc, vl);
                    }
                    d += (int64_t) vl;
                }
            } else {
                for (int64_t d = d0; d < d1;) {
                    const size_t       vl = __riscv_vsetvl_e32m4((size_t) (d1 - d));
                    const vfloat32m4_t vx = __riscv_vle32_v_f32m4(xp + d, vl);
                    for (int64_t idst = 0; idst < hc; ++idst) {
                        vfloat32m4_t acc = __riscv_vfmul_vf_f32m4(vx, p_tok[idst], vl);
                        for (int64_t isrc = 0; isrc < hc; ++isrc) {
                            const float        cv = reinterpret_cast<const float *>(c_tok + isrc * comb->nb[1])[idst];
                            const float *      rp = reinterpret_cast<const float *>(r_tok + isrc * residual->nb[1]) + d;
                            acc                   = __riscv_vfmacc_vf_f32m4(acc, cv, __riscv_vle32_v_f32m4(rp, vl), vl);
                        }
                        float * dp = reinterpret_cast<float *>(d_tok + idst * dst->nb[1]) + d;
                        __riscv_vse32_v_f32m4(dp, acc, vl);
                    }
                    d += (int64_t) vl;
                }
            }
        }
    }
}
#endif

// ============================================================================
// 6. LIGHTNING_INDEXER (F32 q/w, F32/F16/quant K, F16 mask)
// ============================================================================

std::atomic<uint64_t> g_idx_path_ime2{ 0 };
std::atomic<uint64_t> g_idx_path_rvv{ 0 };
std::atomic<uint64_t> g_idx_path_ref{ 0 };

#if defined(GGML_FLAGOS_SPACEMIT_IME2) && defined(GGML_FLAGOS_SPACEMIT_RVV)
enum indexer_exec_mode : int {
    indexer_mode_ref  = 0,
    indexer_mode_rvv  = 1,
    indexer_mode_ime2 = 2,
};

// FLAGOS_SPACEMIT_INDEXER: ime2 (unset/empty, default: head-folded F16 vfwmadot on F32/F16 K with RVV F32 overflow
// fallback), rvv (RVV F32 dot), ref (portable scalar reference). Parsed once per switch generation.
int parse_indexer_mode() {
    const char * v = std::getenv("FLAGOS_SPACEMIT_INDEXER");
    if (v == nullptr || *v == '\0' || std::strcmp(v, "ime2") == 0) {
        return indexer_mode_ime2;
    }
    if (std::strcmp(v, "rvv") == 0) {
        return indexer_mode_rvv;
    }
    if (std::strcmp(v, "ref") == 0) {
        return indexer_mode_ref;
    }
    static std::atomic<uint32_t> warned_in{ 0 };
    const uint32_t               generation = spacemit_switches_generation();
    if (warned_in.exchange(generation) != generation) {
        GGML_LOG_WARN("%s: FLAGOS_SPACEMIT_INDEXER=%s: not ime2, rvv or ref, the default (ime2) kept\n", __func__, v);
    }
    return indexer_mode_ime2;
}

int indexer_mode_from_env() {
    static std::atomic<int>      value{ indexer_mode_ime2 };
    static std::atomic<uint32_t> seen{ 0 };
    return spacemit_cached_switch(value, seen, parse_indexer_mode);
}

// Pack one F32 row [0, depth) into IME2 [depth/8][panel_rows][8] at slot r_slot.
// Returns true if any element has |x| >= 65520.0f or is non-finite (overflow/inf/NaN).
inline bool pack_f32_row_to_f16_k8_rvv(uint16_t * GGML_RESTRICT dst, const float * GGML_RESTRICT src, int64_t depth,
                                       int64_t r_slot, int64_t panel_rows) {
    using rvv_u64_t        = unsigned long;
    auto *            out  = reinterpret_cast<_Float16 *>(dst) + (size_t) r_slot * 8;
    const auto *      su   = reinterpret_cast<const uint32_t *>(src);
    const vuint64m1_t even = __riscv_vsll_vx_u64m1(__riscv_vid_v_u64m1(8), 1, 8);
    const vuint64m1_t odd  = __riscv_vadd_vx_u64m1(even, 1, 8);
    vuint32m2_t       mx   = __riscv_vmv_v_x_u32m2(0, 64);

    for (int64_t k = 0; k < depth; k += 64) {
        const size_t       vl    = __riscv_vsetvl_e32m2((size_t) std::min<int64_t>(64, depth - k));
        const vuint32m2_t  u     = __riscv_vle32_v_u32m2(su + k, vl);
        const vuint32m2_t  abs_u = __riscv_vand_vx_u32m2(u, 0x7fffffffu, vl);
        mx                       = __riscv_vmaxu_vv_u32m2_tu(mx, mx, abs_u, vl);
        const vfloat16m1_t h     = __riscv_vfncvt_f_f_w_f16m1(__riscv_vreinterpret_v_u32m2_f32m2(u), vl);
        const vuint64m1_t  words = __riscv_vreinterpret_v_u16m1_u64m1(__riscv_vreinterpret_v_f16m1_u16m1(h));
        const size_t       n8    = vl / 8;
        const auto         pk    = __riscv_vcreate_v_u64m1x2(__riscv_vrgather_vv_u64m1(words, even, n8),
                                                             __riscv_vrgather_vv_u64m1(words, odd, n8));
        __riscv_vssseg2e64_v_u64m1x2(reinterpret_cast<rvv_u64_t *>(out + (size_t) k * (size_t) panel_rows),
                                     (ptrdiff_t) ((size_t) panel_rows * 16), pk, n8);
    }
    const vuint32m1_t z0  = __riscv_vmv_s_x_u32m1(0, 1);
    const uint32_t    max = __riscv_vmv_x_s_u32m1_u32(__riscv_vredmaxu_vs_u32m2_u32m1(mx, z0, 64));
    return max >= 0x477ff000u;
}

// Pack one F16 row [0, depth) into IME2 [depth/8][panel_rows][8] at slot r_slot.
// Returns true if any element is +-inf or NaN.
inline bool pack_f16_row_to_f16_k8_rvv(uint16_t * GGML_RESTRICT dst, const uint16_t * GGML_RESTRICT src, int64_t depth,
                                       int64_t r_slot, int64_t panel_rows) {
    using rvv_u64_t        = unsigned long;
    auto *            out  = reinterpret_cast<_Float16 *>(dst) + (size_t) r_slot * 8;
    const vuint64m1_t even = __riscv_vsll_vx_u64m1(__riscv_vid_v_u64m1(8), 1, 8);
    const vuint64m1_t odd  = __riscv_vadd_vx_u64m1(even, 1, 8);
    vuint16m1_t       mx   = __riscv_vmv_v_x_u16m1(0, 64);

    for (int64_t k = 0; k < depth; k += 64) {
        const size_t      vl    = __riscv_vsetvl_e16m1((size_t) std::min<int64_t>(64, depth - k));
        const vuint16m1_t hu    = __riscv_vle16_v_u16m1(src + k, vl);
        mx                      = __riscv_vmaxu_vv_u16m1_tu(mx, mx, __riscv_vand_vx_u16m1(hu, 0x7fffu, vl), vl);
        const vuint64m1_t words = __riscv_vreinterpret_v_u16m1_u64m1(hu);
        const size_t      n8    = vl / 8;
        const auto        pk    = __riscv_vcreate_v_u64m1x2(__riscv_vrgather_vv_u64m1(words, even, n8),
                                                            __riscv_vrgather_vv_u64m1(words, odd, n8));
        __riscv_vssseg2e64_v_u64m1x2(reinterpret_cast<rvv_u64_t *>(out + (size_t) k * (size_t) panel_rows),
                                     (ptrdiff_t) ((size_t) panel_rows * 16), pk, n8);
    }
    const vuint16m1_t z0  = __riscv_vmv_s_x_u16m1(0, 1);
    const uint16_t    max = __riscv_vmv_x_s_u16m1_u16(__riscv_vredmaxu_vs_u16m1_u16m1(mx, z0, 64));
    return max >= 0x7c00u;
}

inline void zero_k8_trailing_rows_rvv(uint16_t * dst, int64_t depth, int64_t valid_rows, int64_t panel_rows) {
    if (valid_rows >= panel_rows) {
        return;
    }
    const vuint16m1_t z = __riscv_vmv_v_x_u16m1(0, 8);
    for (int64_t k = 0; k < depth; k += 8) {
        uint16_t * blk = dst + (size_t) k * (size_t) panel_rows;
        for (int64_t r = valid_rows; r < panel_rows; ++r) {
            __riscv_vse16_v_u16m1(blk + (size_t) r * 8, z, 8);
        }
    }
}
#endif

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
        const bool  na = (va != va);
        const bool  nb = (vb != vb);
        if (na != nb) {
            return !na;  // NaN sorts last
        }
        if (na) {
            return a < b;
        }
        if (va != vb) {
            return va > vb;
        }
        return a < b;
    }
};

#if defined(GGML_FLAGOS_SPACEMIT_RVV)
bool top_k_rvv_from_env() {
    static std::atomic<bool>     cached{ true };
    static std::atomic<uint32_t> seen{ 0 };
    return spacemit_cached_switch(cached, seen, []() {
        const char * v = std::getenv("FLAGOS_SPACEMIT_TOP_K");
        if (v == nullptr || v[0] == '\0' || std::strcmp(v, "rvv") == 0 || std::strcmp(v, "on") == 0) {
            return true;
        }
        if (std::strcmp(v, "ref") == 0 || std::strcmp(v, "off") == 0) {
            return false;
        }
        return true;
    });
}

// Order-preserving float -> int32_t mapping:
//   -0.0f -> +0.0f (key 0), finite/inf -> u ^ (-(u >> 31) & 0x7fffffff), NaN -> INT32_MIN (< -inf = -2139095041).
inline vint32m8_t top_k_f32_to_key_i32m8(const float * src, size_t vl) {
    const vuint32m8_t raw   = __riscv_vle32_v_u32m8(reinterpret_cast<const uint32_t *>(src), vl);
    const vuint32m8_t abs_u = __riscv_vand_vx_u32m8(raw, 0x7fffffffu, vl);
    const vbool4_t    m_z   = __riscv_vmseq_vx_u32m8_b4(abs_u, 0u, vl);
    const vbool4_t    m_nan = __riscv_vmsgtu_vx_u32m8_b4(abs_u, 0x7f800000u, vl);
    const vuint32m8_t u     = __riscv_vmerge_vxm_u32m8(raw, 0u, m_z, vl);
    const vuint32m8_t smask = __riscv_vand_vx_u32m8(
        __riscv_vreinterpret_v_i32m8_u32m8(__riscv_vsra_vx_i32m8(__riscv_vreinterpret_v_u32m8_i32m8(u), 31, vl)),
        0x7fffffffu, vl);
    const vint32m8_t key = __riscv_vreinterpret_v_u32m8_i32m8(__riscv_vxor_vv_u32m8(u, smask, vl));
    return __riscv_vmerge_vxm_i32m8(key, INT32_MIN, m_nan, vl);
}

inline int32_t median3_i32(int32_t a, int32_t b, int32_t c) {
    if (a < b) {
        std::swap(a, b);
    }
    if (b < c) {
        std::swap(b, c);
        if (a < b) {
            std::swap(a, b);
        }
    }
    return b;
}

// Single-tile RVV e32m8 ordered-i32 quickselect on keys in TCM + in-order rescan (smaller index wins ties).
void top_k_row_rvv_tcm(const float * src_data, int32_t * dst_data, int64_t n, int64_t top_k, int32_t * buf_a,
                       int32_t * buf_b) {
    for (int64_t j = 0; j < n;) {
        const size_t vl = __riscv_vsetvl_e32m8((size_t) (n - j));
        __riscv_vse32_v_i32m8(buf_a + j, top_k_f32_to_key_i32m8(src_data + j, vl), vl);
        j += (int64_t) vl;
    }

    int32_t * cur   = buf_a;
    int32_t * nxt   = buf_b;
    int64_t   len   = n;
    int64_t   rem_k = top_k;  // 1-indexed kth largest
    int32_t   pivot = 0;
    bool      found = false;

    for (int round = 0; round < 8; ++round) {
        if (len <= 64) {
            std::nth_element(cur, cur + (rem_k - 1), cur + len, std::greater<int32_t>());
            pivot = cur[rem_k - 1];
            found = true;
            break;
        }
        const int32_t cand = median3_i32(cur[0], cur[len / 2], cur[len - 1]);
        int64_t       n_gt = 0;
        int64_t       n_eq = 0;
        for (int64_t j = 0; j < len;) {
            const size_t     vl   = __riscv_vsetvl_e32m8((size_t) (len - j));
            const vint32m8_t vk   = __riscv_vle32_v_i32m8(cur + j, vl);
            const vbool4_t   m_gt = __riscv_vmsgt_vx_i32m8_b4(vk, cand, vl);
            const vbool4_t   m_eq = __riscv_vmseq_vx_i32m8_b4(vk, cand, vl);
            const size_t     c_gt = __riscv_vcpop_m_b4(m_gt, vl);
            const size_t     c_eq = __riscv_vcpop_m_b4(m_eq, vl);
            if (c_gt > 0) {
                __riscv_vse32_v_i32m8(nxt + n_gt, __riscv_vcompress_vm_i32m8(vk, m_gt, vl), c_gt);
                n_gt += (int64_t) c_gt;
            }
            n_eq += (int64_t) c_eq;
            j += (int64_t) vl;
        }
        if (n_gt >= rem_k) {
            std::swap(cur, nxt);
            len = n_gt;
        } else if (n_gt + n_eq >= rem_k) {
            pivot = cand;
            found = true;
            break;
        } else {
            int64_t n_lt = 0;
            for (int64_t j = 0; j < len;) {
                const size_t     vl   = __riscv_vsetvl_e32m8((size_t) (len - j));
                const vint32m8_t vk   = __riscv_vle32_v_i32m8(cur + j, vl);
                const vbool4_t   m_lt = __riscv_vmslt_vx_i32m8_b4(vk, cand, vl);
                const size_t     c_lt = __riscv_vcpop_m_b4(m_lt, vl);
                if (c_lt > 0) {
                    __riscv_vse32_v_i32m8(nxt + n_lt, __riscv_vcompress_vm_i32m8(vk, m_lt, vl), c_lt);
                    n_lt += (int64_t) c_lt;
                }
                j += (int64_t) vl;
            }
            rem_k -= (n_gt + n_eq);
            std::swap(cur, nxt);
            len = n_lt;
        }
    }
    if (!found) {
        std::nth_element(cur, cur + (rem_k - 1), cur + len, std::greater<int32_t>());
        pivot = cur[rem_k - 1];
    }

    // In-order rescan over 0..n-1: emit key > pivot directly to dst_data, collect key == pivot into buf_a.
    int64_t out_pos = 0;
    int64_t eq_pos  = 0;
    for (int64_t j = 0; j < n;) {
        const size_t      vl   = __riscv_vsetvl_e32m8((size_t) (n - j));
        const vint32m8_t  vkey = top_k_f32_to_key_i32m8(src_data + j, vl);
        const vint32m8_t  vids =
            __riscv_vreinterpret_v_u32m8_i32m8(__riscv_vadd_vx_u32m8(__riscv_vid_v_u32m8(vl), (uint32_t) j, vl));
        const vbool4_t    m_gt = __riscv_vmsgt_vx_i32m8_b4(vkey, pivot, vl);
        const size_t      c_gt = __riscv_vcpop_m_b4(m_gt, vl);
        if (c_gt > 0) {
            __riscv_vse32_v_i32m8(dst_data + out_pos, __riscv_vcompress_vm_i32m8(vids, m_gt, vl), c_gt);
            out_pos += (int64_t) c_gt;
        }
        if (eq_pos < top_k) {
            const vbool4_t m_eq = __riscv_vmseq_vx_i32m8_b4(vkey, pivot, vl);
            const size_t   c_eq = __riscv_vcpop_m_b4(m_eq, vl);
            if (c_eq > 0) {
                const size_t take = std::min<size_t>(c_eq, (size_t) (top_k - eq_pos));
                __riscv_vse32_v_i32m8(buf_a + eq_pos, __riscv_vcompress_vm_i32m8(vids, m_eq, vl), take);
                eq_pos += (int64_t) take;
            }
        }
        j += (int64_t) vl;
    }
    const int64_t need_eq = top_k - out_pos;
    if (need_eq > 0) {
        std::memcpy(dst_data + out_pos, buf_a, (size_t) need_eq * sizeof(int32_t));
    }
}
#endif

// ============================================================================
// 8. MUL_MAT BF16 (lossless K8 N32 bf16_32x8 + IME2/RVV + plain BF16)
// ============================================================================

constexpr size_t  k_bf16_partials_cap   = size_t(16) * 1024 * 1024;
constexpr int64_t k_bf16_bounded_m_pass = 128;
constexpr size_t  k_bf16_slice_pad_f32  = 64;  // 256 B skew to avoid 4 KiB set-aliasing across K slices
constexpr int64_t k_bf16_panel_max_k    = 16384;
constexpr int64_t k_bf16_panel_cols     = 32;

#if defined(GGML_FLAGOS_SPACEMIT_IME2) && defined(GGML_FLAGOS_SPACEMIT_RVV)
enum bf16_exec_mode : int {
    bf16_mode_ref  = 0,
    bf16_mode_rvv  = 1,
    bf16_mode_ime2 = 2,
};

// FLAGOS_SPACEMIT_BF16: ime2 (unset/empty, default: vfwmadot on bf16_32x8 with RVV F32 overflow/GGML_PREC_BF16
// fallback), rvv (unit-stride RVV F32 on bf16_32x8), ref (portable FP64 reference). Parsed once per switch generation.
int parse_bf16_mode() {
    const char * v = std::getenv("FLAGOS_SPACEMIT_BF16");
    if (v == nullptr || *v == '\0' || std::strcmp(v, "ime2") == 0) {
        return bf16_mode_ime2;
    }
    if (std::strcmp(v, "rvv") == 0) {
        return bf16_mode_rvv;
    }
    if (std::strcmp(v, "ref") == 0) {
        return bf16_mode_ref;
    }
    static std::atomic<uint32_t> warned_in{ 0 };
    const uint32_t               generation = spacemit_switches_generation();
    if (warned_in.exchange(generation) != generation) {
        GGML_LOG_WARN("%s: FLAGOS_SPACEMIT_BF16=%s: not ime2, rvv or ref, the default (ime2) kept\n", __func__, v);
    }
    return bf16_mode_ime2;
}

int bf16_mode_from_env() {
    static std::atomic<int>      value{ bf16_mode_ime2 };
    static std::atomic<uint32_t> seen{ 0 };
    return spacemit_cached_switch(value, seen, parse_bf16_mode);
}
#endif

SPACEMIT_SCALAR_REF void fp32_to_bf16_ref(const float * src, uint16_t * dst, int64_t n) {
    ggml_get_type_traits(GGML_TYPE_BF16)->from_float_ref(src, dst, n);
}

SPACEMIT_SCALAR_REF float dot_bf16_ref(int64_t k, const uint16_t * w, const uint16_t * x) {
    double sum = 0.0;
    for (int64_t i = 0; i < k; ++i) {
        sum += (double) (bf16_bits_to_f32(w[i]) * bf16_bits_to_f32(x[i]));
    }
    return (float) sum;
}

inline const char * flat_row_ptr_c(const ggml_tensor * t, int64_t r, int64_t ne11, int64_t ne12) {
    if (ne12 == 1 && t->ne[3] == 1) {
        return static_cast<const char *>(t->data) + (size_t) r * t->nb[1];
    }
    const int64_t i13 = r / (ne12 * ne11);
    const int64_t rem = r - i13 * ne12 * ne11;
    const int64_t i12 = rem / ne11;
    const int64_t i11 = rem - i12 * ne11;
    return static_cast<const char *>(t->data) + (size_t) i11 * t->nb[1] + (size_t) i12 * t->nb[2] +
           (size_t) i13 * t->nb[3];
}

inline float * flat_dst_row_ptr(ggml_tensor * dst, int64_t r, int64_t ne11, int64_t ne12) {
    if (ne12 == 1 && dst->ne[3] == 1) {
        return reinterpret_cast<float *>(static_cast<char *>(dst->data) + (size_t) r * dst->nb[1]);
    }
    const int64_t i13 = r / (ne12 * ne11);
    const int64_t rem = r - i13 * ne12 * ne11;
    const int64_t i12 = rem / ne11;
    const int64_t i11 = rem - i12 * ne11;
    return reinterpret_cast<float *>(static_cast<char *>(dst->data) + (size_t) i11 * dst->nb[1] +
                                     (size_t) i12 * dst->nb[2] + (size_t) i13 * dst->nb[3]);
}

struct bf16_split_plan {
    uint32_t n_k            = 1;
    uint32_t n_g            = 1;
    int64_t  m_tile         = 16;
    int64_t  m_buf          = 0;
    size_t   k_slice_floats = 0;  // stride between consecutive ik slices in a group's panel-major partial buffer
    size_t   total_bytes    = 0;
};

// Pure, overflow-safe 2-D split planner shared between spacemit_mul_mat_bf16_workspace and
// spacemit_kernel_mul_mat_bf16. Picks (n_k, n_g) with n_k * n_g == nth (falling back to n_k = 1 when sync is
// unavailable or even one m_tile partial pass exceeds workspace_cap).
bf16_split_plan make_bf16_split_plan(int64_t m, int64_t n, int64_t k, size_t x_elem_bytes, uint32_t nth, bool has_sync,
                                     size_t workspace_cap) {
    bf16_split_plan plan{};
    const uint32_t  tiles    = std::max<uint32_t>(1, nth);
    const int64_t   n_panels = div_up(n, (int64_t) spacemit_ime::row_tile);
    const int64_t   k8_total = k / (int64_t) spacemit_ime::bf16_k_block;
    plan.m_tile              = m <= 8 ? 8 : 16;
    plan.n_g                 = tiles;
    plan.n_k                 = 1;

    if (!has_sync || tiles <= 1 || m <= 0 || n_panels <= 0 || k8_total < 2 || workspace_cap <= 128) {
        return plan;
    }

    uint32_t best_nk = 1;
    uint32_t best_ng = tiles;
    if (m <= 8) {
        // K3 m8n32 decode measurements: keep balanced split-N (0 sync) when panels divide tiles evenly at M<=2 or
        // K<1024, or when panels >= 4 * tiles (e.g. hc_ffn_up [256, 8192]); otherwise split K across all tiles.
        const bool keep_split_n = (n_panels % (int64_t) tiles == 0 && (m <= 2 || k < 1024)) ||
                                  n_panels >= 4 * (int64_t) tiles;
        if (!keep_split_n) {
            for (uint32_t ng = 1; ng <= tiles; ++ng) {
                if (tiles % ng != 0) {
                    continue;
                }
                const uint32_t nk = tiles / ng;
                if (k8_total >= (int64_t) nk && (int64_t) ng <= n_panels) {
                    best_nk = nk;
                    best_ng = ng;
                    break;
                }
            }
        }
    } else if (k >= 1024 || n_panels < (int64_t) tiles) {
        // Minimize per-row DRAM traffic: n_g groups each read K * x_elem_bytes of A, and n_k > 1 writes+reads
        // 2 * n_k * N_pad * sizeof(float) of FP32 partials. Prefer smaller n_k on ties (less barrier/reduce work).
        const uint64_t n_pad_u   = (uint64_t) n_panels * (uint64_t) spacemit_ime::row_tile;
        const uint64_t k_bytes_u = (uint64_t) k * (uint64_t) x_elem_bytes;
        uint64_t       best_cost = UINT64_MAX;
        for (uint32_t ng = 1; ng <= tiles; ++ng) {
            if (tiles % ng != 0) {
                continue;
            }
            const uint32_t nk = tiles / ng;
            if (k8_total < (int64_t) nk) {
                continue;
            }
            if (nk > 1 && (int64_t) ng > n_panels) {
                continue;
            }
            const uint64_t a_cost = (k_bytes_u <= UINT64_MAX / ng) ? k_bytes_u * ng : UINT64_MAX;
            uint64_t       p_cost = 0;
            if (nk > 1) {
                const uint64_t mult = uint64_t(8) * nk;
                p_cost              = (n_pad_u <= UINT64_MAX / mult) ? n_pad_u * mult : UINT64_MAX;
            }
            uint64_t cost = (a_cost <= UINT64_MAX - p_cost) ? a_cost + p_cost : UINT64_MAX;
            if (nk == 1 && n_panels % (int64_t) ng != 0 && cost < UINT64_MAX / 2) {
                cost += cost / 4;
            }
            if (cost < best_cost || (cost == best_cost && nk < best_nk)) {
                best_cost = cost;
                best_nk   = nk;
                best_ng   = ng;
            }
        }
    }

    if (best_nk <= 1) {
        return plan;
    }

    // Size panel-major partial buffer [n_g][n_k][max_np * m_buf_pad * 32 (+ optional skew pad)], capped at
    // workspace_cap. Exact byte calculation ensures idempotence when tile.workspace_size == plan.total_bytes.
    const size_t  cap_floats   = (workspace_cap - 128) / sizeof(float);
    const int64_t max_np       = div_up(n_panels, (int64_t) best_ng);
    const size_t  per_tile_col = (size_t) best_ng * (size_t) best_nk;
    const size_t  m_tile_u     = (size_t) plan.m_tile;
    const auto    slice_for_rows = [&](size_t rows_pad) -> size_t {
        if ((size_t) max_np > SIZE_MAX / spacemit_ime::row_tile) {
            return 0;
        }
        const size_t pan_row = (size_t) max_np * spacemit_ime::row_tile;
        if (rows_pad > SIZE_MAX / pan_row) {
            return 0;
        }
        const size_t base = rows_pad * pan_row;
        const bool   skew = (base % (4096 / sizeof(float))) == 0;
        if (skew && base > SIZE_MAX - k_bf16_slice_pad_f32) {
            return 0;
        }
        return skew ? base + k_bf16_slice_pad_f32 : base;
    };
    const auto rows_fit = [&](size_t rows_pad, size_t & out_slice) -> bool {
        const size_t sf = slice_for_rows(rows_pad);
        if (sf == 0 || sf > cap_floats / per_tile_col) {
            return false;
        }
        out_slice = sf;
        return true;
    };

    const size_t m_pad_u   = (size_t) (((m + plan.m_tile - 1) / plan.m_tile) * plan.m_tile);
    size_t       slice_f32 = 0;
    int64_t      m_buf     = 0;
    if (rows_fit(m_pad_u, slice_f32)) {
        m_buf = m;  // full-M: single barrier
    } else {
        const size_t per_row_floats = ((size_t) max_np <= cap_floats / (per_tile_col * spacemit_ime::row_tile)) ?
                                          per_tile_col * (size_t) max_np * spacemit_ime::row_tile :
                                          0;
        if (per_row_floats == 0) {
            return plan;
        }
        size_t cand = std::min<size_t>((cap_floats / per_row_floats / m_tile_u) * m_tile_u,
                                       (size_t) k_bf16_bounded_m_pass);
        cand        = (cand / m_tile_u) * m_tile_u;
        while (cand >= m_tile_u && !rows_fit(cand, slice_f32)) {
            cand -= m_tile_u;
        }
        if (cand < m_tile_u) {
            return plan;
        }
        m_buf = (int64_t) cand;
    }
    plan.n_k            = best_nk;
    plan.n_g            = best_ng;
    plan.m_buf          = m_buf;
    plan.k_slice_floats = slice_f32;
    plan.total_bytes    = per_tile_col * slice_f32 * sizeof(float) + 128;
    return plan;
}

// Portable FP64-accumulated scalar reference for one 32-row bf16_32x8 panel over [k0, k0 + kl) and [r0, r0 + cm).
// Writes directly to dst when partial_out == nullptr, else to contiguous panel-major partial_out [cm][32].
SPACEMIT_SCALAR_REF void mul_mat_bf16_32x8_panel_ref(const uint16_t * panel_w, const ggml_tensor * x, int64_t r0,
                                                     int64_t cm, int64_t k0, int64_t kl, int64_t ne11, int64_t ne12,
                                                     int64_t col0, int64_t cn, bool accumulate, float * partial_out,
                                                     ggml_tensor * dst) {
    const int64_t k8_beg   = k0 / 8;
    const int64_t k8_count = kl / 8;
    const bool    x_is_f32 = x->type == GGML_TYPE_F32;

    for (int64_t r = 0; r < cm; ++r) {
        double       acc[32] = {};
        const char * x_row   = flat_row_ptr_c(x, r0 + r, ne11, ne12);
        for (int64_t kb = 0; kb < k8_count; ++kb) {
            const uint16_t * wb    = panel_w + (size_t) (k8_beg + kb) * 256;
            const int64_t    k_off = k0 + kb * 8;
            float            xv[8];
            if (x_is_f32) {
                const auto * xf = reinterpret_cast<const float *>(x_row) + k_off;
                for (int j = 0; j < 8; ++j) {
                    xv[j] = bf16_bits_to_f32(GGML_FP32_TO_BF16(xf[j]).bits);
                }
            } else {
                const auto * xb = reinterpret_cast<const uint16_t *>(x_row) + k_off;
                for (int j = 0; j < 8; ++j) {
                    xv[j] = bf16_bits_to_f32(xb[j]);
                }
            }
            for (int64_t c = 0; c < cn; ++c) {
                const uint16_t * wc = wb + (size_t) c * 8;
                double           s  = acc[c];
                for (int j = 0; j < 8; ++j) {
                    s += (double) (bf16_bits_to_f32(wc[j]) * xv[j]);
                }
                acc[c] = s;
            }
        }
        float * out = partial_out != nullptr ? (partial_out + (size_t) r * 32) :
                                               (flat_dst_row_ptr(dst, r0 + r, ne11, ne12) + col0);
        for (int64_t c = 0; c < cn; ++c) {
            out[c] = accumulate ? out[c] + (float) acc[c] : (float) acc[c];
        }
    }
}

#if defined(GGML_FLAGOS_SPACEMIT_RVV)
// Round F32 -> BF16 (matching ggml_compute_fp32_to_bf16: RNE + quiet NaN) widened back to F32.
inline void round_f32_to_bf16_as_f32_rvv(float * GGML_RESTRICT dst, const float * GGML_RESTRICT src, int64_t count) {
    const auto * su = reinterpret_cast<const uint32_t *>(src);
    auto *       du = reinterpret_cast<uint32_t *>(dst);
    for (int64_t i = 0; i < count;) {
        const size_t      vl     = __riscv_vsetvl_e32m4((size_t) (count - i));
        const vuint32m4_t u      = __riscv_vle32_v_u32m4(su + i, vl);
        const vuint32m4_t abs_u  = __riscv_vand_vx_u32m4(u, 0x7fffffffu, vl);
        const vbool8_t    is_nan = __riscv_vmsgtu_vx_u32m4_b8(abs_u, 0x7f800000u, vl);
        const vuint32m4_t lsb    = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(u, 16, vl), 1u, vl);
        const vuint32m4_t rnd    = __riscv_vand_vx_u32m4(
            __riscv_vadd_vv_u32m4(u, __riscv_vadd_vx_u32m4(lsb, 0x7fffu, vl), vl), 0xffff0000u, vl);
        const vuint32m4_t qnan = __riscv_vor_vx_u32m4(__riscv_vand_vx_u32m4(u, 0xffff0000u, vl), 0x00400000u, vl);
        __riscv_vse32_v_u32m4(du + i, __riscv_vmerge_vvm_u32m4(rnd, qnan, is_nan, vl), vl);
        i += (int64_t) vl;
    }
}

inline void load_x_bf16_as_f32_rvv(float * GGML_RESTRICT dst, const char * x_row, int64_t k_off, int64_t count,
                                   bool x_is_f32) {
    if (x_is_f32) {
        round_f32_to_bf16_as_f32_rvv(dst, reinterpret_cast<const float *>(x_row) + k_off, count);
        return;
    }
    const auto * sb = reinterpret_cast<const uint16_t *>(x_row) + k_off;
    for (int64_t i = 0; i < count;) {
        const size_t      vl   = __riscv_vsetvl_e16m2((size_t) (count - i));
        const vuint32m4_t bits = __riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(__riscv_vle16_v_u16m2(sb + i, vl), vl),
                                                       16, vl);
        __riscv_vse32_v_f32m4(dst + i, __riscv_vreinterpret_v_u32m4_f32m4(bits), vl);
        i += (int64_t) vl;
    }
}

// Horizontal sum of 8 consecutive lanes in a 64-lane f32m2 register (VLEN=1024), producing 8 row sums.
inline vfloat32m1_t reduce_8x8_f32m2_v1024(vfloat32m2_t a, vuint32m2_t gather_idx) {
    vfloat32m2_t s = __riscv_vfadd_vv_f32m2(a, __riscv_vslidedown_vx_f32m2(a, 4, 64), 64);
    s              = __riscv_vfadd_vv_f32m2(s, __riscv_vslidedown_vx_f32m2(s, 2, 64), 64);
    s              = __riscv_vfadd_vv_f32m2(s, __riscv_vslidedown_vx_f32m2(s, 1, 64), 64);
    s              = __riscv_vrgather_vv_f32m2(s, gather_idx, 8);
    return __riscv_vget_v_f32m2_f32m1(s, 0);
}

// Unit-stride RVV F32 fallback for one 32-row bf16_32x8 panel (VLEN=1024; avoids slow vlseg8e16 on K3 A100).
// Pairs adjacent activation rows (2-row unroll) to reuse BF16 weight loads while keeping accumulators in registers.
__attribute__((noinline)) void mul_mat_bf16_32x8_panel_rvv(const uint16_t * GGML_RESTRICT panel_w,
                                                           const ggml_tensor * x, int64_t r0, int64_t cm, int64_t k0,
                                                           int64_t kl, int64_t ne11, int64_t ne12, int64_t col0,
                                                           int64_t cn, bool accumulate, float * partial_out,
                                                           ggml_tensor * dst) {
    const vuint32m2_t idx8       = __riscv_vand_vx_u32m2(__riscv_vid_v_u32m2(64), 7u, 64);
    const vuint32m2_t gather_idx = __riscv_vsll_vx_u32m2(__riscv_vid_v_u32m2(8), 3, 8);
    const bool        x_is_f32   = x->type == GGML_TYPE_F32;
    alignas(128) float xb[2][64];
    alignas(128) float res[32];

    const auto store_row = [&](int64_t r, vfloat32m2_t a0, vfloat32m2_t a1, vfloat32m2_t a2, vfloat32m2_t a3) {
        __riscv_vse32_v_f32m1(res + 0, reduce_8x8_f32m2_v1024(a0, gather_idx), 8);
        __riscv_vse32_v_f32m1(res + 8, reduce_8x8_f32m2_v1024(a1, gather_idx), 8);
        __riscv_vse32_v_f32m1(res + 16, reduce_8x8_f32m2_v1024(a2, gather_idx), 8);
        __riscv_vse32_v_f32m1(res + 24, reduce_8x8_f32m2_v1024(a3, gather_idx), 8);
        const size_t vl  = (size_t) cn;
        float *      out = partial_out != nullptr ? (partial_out + (size_t) r * 32) :
                                                    (flat_dst_row_ptr(dst, r0 + r, ne11, ne12) + col0);
        vfloat32m1_t v   = __riscv_vle32_v_f32m1(res, vl);
        if (accumulate) {
            v = __riscv_vfadd_vv_f32m1(__riscv_vle32_v_f32m1(out, vl), v, vl);
        }
        __riscv_vse32_v_f32m1(out, v, vl);
    };

    const auto load_w64 = [](const uint16_t * ptr) -> vfloat32m2_t {
        const vuint32m2_t u = __riscv_vsll_vx_u32m2(__riscv_vzext_vf2_u32m2(__riscv_vle16_v_u16m1(ptr, 64), 64), 16,
                                                    64);
        return __riscv_vreinterpret_v_u32m2_f32m2(u);
    };

    int64_t r = 0;
    for (; r + 1 < cm; r += 2) {
        const char * xr0 = flat_row_ptr_c(x, r0 + r, ne11, ne12);
        const char * xr1 = flat_row_ptr_c(x, r0 + r + 1, ne11, ne12);
        vfloat32m2_t a00 = __riscv_vfmv_v_f_f32m2(0.0f, 64);
        vfloat32m2_t a01 = a00, a02 = a00, a03 = a00;
        vfloat32m2_t a10 = a00, a11 = a00, a12 = a00, a13 = a00;
        for (int64_t kc = 0; kc < kl; kc += 64) {
            const int64_t len = std::min<int64_t>(64, kl - kc);
            load_x_bf16_as_f32_rvv(xb[0], xr0, k0 + kc, len, x_is_f32);
            load_x_bf16_as_f32_rvv(xb[1], xr1, k0 + kc, len, x_is_f32);
            for (int64_t j = 0; j < len; j += 8) {
                const vfloat32m2_t xv0 = __riscv_vrgather_vv_f32m2(__riscv_vle32_v_f32m2(xb[0] + j, 8), idx8, 64);
                const vfloat32m2_t xv1 = __riscv_vrgather_vv_f32m2(__riscv_vle32_v_f32m2(xb[1] + j, 8), idx8, 64);
                const uint16_t *   wb  = panel_w + (size_t) ((k0 + kc + j) / 8) * 256;
                vfloat32m2_t       w0  = load_w64(wb + 0);
                a00                    = __riscv_vfmacc_vv_f32m2(a00, w0, xv0, 64);
                a10                    = __riscv_vfmacc_vv_f32m2(a10, w0, xv1, 64);
                vfloat32m2_t w1        = load_w64(wb + 64);
                a01                    = __riscv_vfmacc_vv_f32m2(a01, w1, xv0, 64);
                a11                    = __riscv_vfmacc_vv_f32m2(a11, w1, xv1, 64);
                vfloat32m2_t w2        = load_w64(wb + 128);
                a02                    = __riscv_vfmacc_vv_f32m2(a02, w2, xv0, 64);
                a12                    = __riscv_vfmacc_vv_f32m2(a12, w2, xv1, 64);
                vfloat32m2_t w3        = load_w64(wb + 192);
                a03                    = __riscv_vfmacc_vv_f32m2(a03, w3, xv0, 64);
                a13                    = __riscv_vfmacc_vv_f32m2(a13, w3, xv1, 64);
            }
        }
        store_row(r, a00, a01, a02, a03);
        store_row(r + 1, a10, a11, a12, a13);
    }
    if (r < cm) {
        const char * xr0 = flat_row_ptr_c(x, r0 + r, ne11, ne12);
        vfloat32m2_t a00 = __riscv_vfmv_v_f_f32m2(0.0f, 64);
        vfloat32m2_t a01 = a00, a02 = a00, a03 = a00;
        for (int64_t kc = 0; kc < kl; kc += 64) {
            const int64_t len = std::min<int64_t>(64, kl - kc);
            load_x_bf16_as_f32_rvv(xb[0], xr0, k0 + kc, len, x_is_f32);
            for (int64_t j = 0; j < len; j += 8) {
                const vfloat32m2_t xv0 = __riscv_vrgather_vv_f32m2(__riscv_vle32_v_f32m2(xb[0] + j, 8), idx8, 64);
                const uint16_t *   wb  = panel_w + (size_t) ((k0 + kc + j) / 8) * 256;
                a00                    = __riscv_vfmacc_vv_f32m2(a00, load_w64(wb + 0), xv0, 64);
                a01                    = __riscv_vfmacc_vv_f32m2(a01, load_w64(wb + 64), xv0, 64);
                a02                    = __riscv_vfmacc_vv_f32m2(a02, load_w64(wb + 128), xv0, 64);
                a03                    = __riscv_vfmacc_vv_f32m2(a03, load_w64(wb + 192), xv0, 64);
            }
        }
        store_row(r, a00, a01, a02, a03);
    }
}

#    if defined(GGML_FLAGOS_SPACEMIT_IME2)
// Pack one block of up to panel_rows (8 or 16) activation rows [r0, r0 + cm) x [k0, k0 + kl) into IME2
// [kl/8][panel_rows][8] F16, applying ggml-matching RNE BF16 rounding when x is F32 and checking for any BF16
// magnitude >= 0x4780 (|v| >= 65536, +-inf, or NaN). Trailing rows [cm, panel_rows) are zero-filled.
bool pack_act_k8_block_rvv(uint16_t * GGML_RESTRICT dst, const ggml_tensor * x, int64_t r0, int64_t cm, int64_t k0,
                           int64_t kl, int64_t ne11, int64_t ne12, int64_t panel_rows) {
    using rvv_u64_t        = unsigned long;
    auto *            out  = reinterpret_cast<_Float16 *>(dst);
    const vuint64m1_t even = __riscv_vsll_vx_u64m1(__riscv_vid_v_u64m1(8), 1, 8);
    const vuint64m1_t odd  = __riscv_vadd_vx_u64m1(even, 1, 8);
    vuint16m1_t       mx   = __riscv_vmv_v_x_u16m1(0, 64);
    const bool        is32 = x->type == GGML_TYPE_F32;

    for (int64_t r = 0; r < cm; ++r) {
        const char * x_row = flat_row_ptr_c(x, r0 + r, ne11, ne12);
        _Float16 *   out_r = out + (size_t) r * 8;
        if (is32) {
            const auto * row_u = reinterpret_cast<const uint32_t *>(x_row) + k0;
            for (int64_t k = 0; k < kl; k += 64) {
                const size_t      vl     = __riscv_vsetvl_e32m2((size_t) std::min<int64_t>(64, kl - k));
                const vuint32m2_t u      = __riscv_vle32_v_u32m2(row_u + k, vl);
                const vuint32m2_t abs_u  = __riscv_vand_vx_u32m2(u, 0x7fffffffu, vl);
                const vbool16_t   is_nan = __riscv_vmsgtu_vx_u32m2_b16(abs_u, 0x7f800000u, vl);
                const vuint32m2_t lsb    = __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(u, 16, vl), 1u, vl);
                const vuint32m2_t rnd    = __riscv_vadd_vv_u32m2(u, __riscv_vadd_vx_u32m2(lsb, 0x7fffu, vl), vl);
                vuint16m1_t       bf     = __riscv_vnsrl_wx_u16m1(rnd, 16, vl);
                const vuint16m1_t qnan   = __riscv_vor_vx_u16m1(__riscv_vnsrl_wx_u16m1(u, 16, vl), 64u, vl);
                bf                       = __riscv_vmerge_vvm_u16m1(bf, qnan, is_nan, vl);
                mx                       = __riscv_vmaxu_vv_u16m1_tu(mx, mx, __riscv_vand_vx_u16m1(bf, 0x7fffu, vl), vl);
                const vuint32m2_t  bf_u  = __riscv_vsll_vx_u32m2(__riscv_vzext_vf2_u32m2(bf, vl), 16, vl);
                const vfloat16m1_t h     = __riscv_vfncvt_f_f_w_f16m1(__riscv_vreinterpret_v_u32m2_f32m2(bf_u), vl);
                const vuint64m1_t  words = __riscv_vreinterpret_v_u16m1_u64m1(__riscv_vreinterpret_v_f16m1_u16m1(h));
                const size_t       n8    = vl / 8;
                const auto         pk    = __riscv_vcreate_v_u64m1x2(__riscv_vrgather_vv_u64m1(words, even, n8),
                                                                     __riscv_vrgather_vv_u64m1(words, odd, n8));
                __riscv_vssseg2e64_v_u64m1x2(reinterpret_cast<rvv_u64_t *>(out_r + (size_t) k * (size_t) panel_rows),
                                             (ptrdiff_t) ((size_t) panel_rows * 16), pk, n8);
            }
        } else {
            const auto * row_b = reinterpret_cast<const uint16_t *>(x_row) + k0;
            for (int64_t k = 0; k < kl; k += 64) {
                const size_t       vl    = __riscv_vsetvl_e16m1((size_t) std::min<int64_t>(64, kl - k));
                const vuint16m1_t  bf    = __riscv_vle16_v_u16m1(row_b + k, vl);
                mx                       = __riscv_vmaxu_vv_u16m1_tu(mx, mx, __riscv_vand_vx_u16m1(bf, 0x7fffu, vl), vl);
                const vuint32m2_t  bf_u  = __riscv_vsll_vx_u32m2(__riscv_vzext_vf2_u32m2(bf, vl), 16, vl);
                const vfloat16m1_t h     = __riscv_vfncvt_f_f_w_f16m1(__riscv_vreinterpret_v_u32m2_f32m2(bf_u), vl);
                const vuint64m1_t  words = __riscv_vreinterpret_v_u16m1_u64m1(__riscv_vreinterpret_v_f16m1_u16m1(h));
                const size_t       n8    = vl / 8;
                const auto         pk    = __riscv_vcreate_v_u64m1x2(__riscv_vrgather_vv_u64m1(words, even, n8),
                                                                     __riscv_vrgather_vv_u64m1(words, odd, n8));
                __riscv_vssseg2e64_v_u64m1x2(reinterpret_cast<rvv_u64_t *>(out_r + (size_t) k * (size_t) panel_rows),
                                             (ptrdiff_t) ((size_t) panel_rows * 16), pk, n8);
            }
        }
    }
    if (cm < panel_rows) {
        const vuint16m1_t z = __riscv_vmv_v_x_u16m1(0, 8);
        for (int64_t k = 0; k < kl; k += 8) {
            uint16_t * blk = dst + (size_t) k * (size_t) panel_rows;
            for (int64_t r = cm; r < panel_rows; ++r) {
                __riscv_vse16_v_u16m1(blk + (size_t) r * 8, z, 8);
            }
        }
    }
    const vuint16m1_t z0  = __riscv_vmv_s_x_u16m1(0, 1);
    const uint16_t    max = __riscv_vmv_x_s_u16m1_u16(__riscv_vredmaxu_vs_u16m1_u16m1(mx, z0, 64));
    return max >= 0x4780u;
}

inline void cvt_bf16_panel_to_f16_rvv(uint16_t * GGML_RESTRICT dst, const uint16_t * GGML_RESTRICT src, size_t count,
                                      uint8_t shift, float scale) {
    auto * out = reinterpret_cast<_Float16 *>(dst);
    if (shift == 0) {
        for (size_t i = 0; i < count;) {
            const size_t      vl = __riscv_vsetvl_e16m2(count - i);
            const vuint32m4_t u  = __riscv_vsll_vx_u32m4(
                __riscv_vzext_vf2_u32m4(__riscv_vle16_v_u16m2(src + i, vl), vl), 16, vl);
            __riscv_vse16_v_f16m2(out + i, __riscv_vfncvt_f_f_w_f16m2(__riscv_vreinterpret_v_u32m4_f32m4(u), vl), vl);
            i += vl;
        }
    } else {
        for (size_t i = 0; i < count;) {
            const size_t       vl = __riscv_vsetvl_e16m2(count - i);
            const vuint32m4_t  u  = __riscv_vsll_vx_u32m4(
                __riscv_vzext_vf2_u32m4(__riscv_vle16_v_u16m2(src + i, vl), vl), 16, vl);
            const vfloat32m4_t f = __riscv_vfmul_vf_f32m4(__riscv_vreinterpret_v_u32m4_f32m4(u), scale, vl);
            __riscv_vse16_v_f16m2(out + i, __riscv_vfncvt_f_f_w_f16m2(f, vl), vl);
            i += vl;
        }
    }
}
#    endif  // GGML_FLAGOS_SPACEMIT_IME2
#endif      // GGML_FLAGOS_SPACEMIT_RVV

#if defined(GGML_FLAGOS_SPACEMIT_RVV) && defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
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

void spacemit_indexer_paths_take(uint64_t * ime2, uint64_t * rvv, uint64_t * ref) {
    if (ime2 != nullptr) {
        *ime2 = g_idx_path_ime2.exchange(0, std::memory_order_relaxed);
    }
    if (rvv != nullptr) {
        *rvv = g_idx_path_rvv.exchange(0, std::memory_order_relaxed);
    }
    if (ref != nullptr) {
        *ref = g_idx_path_ref.exchange(0, std::memory_order_relaxed);
    }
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
    float *               k_scratch  = k_to_float != nullptr ?
                                           reinterpret_cast<float *>(static_cast<char *>(tile.workspace) + tile.ith * per_tile) :
                                           nullptr;

#if defined(GGML_FLAGOS_SPACEMIT_IME2) && defined(GGML_FLAGOS_SPACEMIT_RVV)
    const int  mode     = spacemit_use_reference() ? indexer_mode_ref : indexer_mode_from_env();
    const bool use_rvv  = mode >= indexer_mode_rvv;
    const bool try_ime2 = mode == indexer_mode_ime2 && __riscv_vlenb() == 128 && n_embd > 0 && n_embd <= 1024 &&
                          n_embd % 8 == 0 && (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16) &&
                          tile.tcm != nullptr;
#elif defined(GGML_FLAGOS_SPACEMIT_RVV)
    const bool use_rvv  = !spacemit_use_reference();
#else
    const bool use_rvv  = false;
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
                    score += (qk > 0.0f ? qk : 0.0f) * w_row[h];
                }
            } else {
                for (int64_t h = 0; h < n_head; ++h) {
                    const float * q_row = reinterpret_cast<const float *>(q_tok + h * q->nb[1]);
                    const float   qk    = dot_f32_rvv(q_row, k_f32, n_embd);
                    score += (qk > 0.0f ? qk : 0.0f) * w_row[h];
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
            score += (qk > 0.0f ? qk : 0.0f) * w_row[h];
        }
        dst_row[ik] = score + GGML_FP16_TO_FP32(m_row[ik]);
    };

#if defined(GGML_FLAGOS_SPACEMIT_IME2) && defined(GGML_FLAGOS_SPACEMIT_RVV)
    if (try_ime2) {
        const uintptr_t tcm_raw     = reinterpret_cast<uintptr_t>(tile.tcm);
        const uintptr_t tcm_aligned = GGML_PAD(tcm_raw, 128);
        const size_t    tcm_slack   = (size_t) (tcm_aligned - tcm_raw);
        const size_t    tcm_avail   = tile.tcm_size > tcm_slack ? tile.tcm_size - tcm_slack : 0;
        const size_t    b_bytes     = GGML_PAD((size_t) 32 * (size_t) n_embd * sizeof(uint16_t), 128);
        const size_t    c_bytes     = 16 * 32 * sizeof(float);  // 2 KiB
        const size_t    min_a_bytes = GGML_PAD((size_t) 16 * (size_t) n_embd * sizeof(uint16_t), 128);

        if (tcm_avail >= b_bytes + c_bytes + min_a_bytes) {
            const size_t  a_budget   = std::min<size_t>(tcm_avail - b_bytes - c_bytes, size_t(256) * 1024) & ~size_t(127);
            const size_t  max_a_rows = (a_budget / ((size_t) n_embd * sizeof(uint16_t))) & ~size_t(15);
            const int64_t t_chunk    = std::min<int64_t>({ n_tokens, int64_t(256), (int64_t) (max_a_rows / (size_t) n_head) });

            if (t_chunk >= 1 && a_budget >= min_a_bytes) {
                g_idx_path_ime2.fetch_add(1, std::memory_order_relaxed);
                auto * a_tcm = reinterpret_cast<uint16_t *>(tcm_aligned);
                auto * b_tcm = reinterpret_cast<uint16_t *>(tcm_aligned + a_budget);
                auto * c_tcm = reinterpret_cast<float *>(reinterpret_cast<uintptr_t>(b_tcm) + b_bytes);

                bool tok_q_unsafe[256];
                bool tok_w_finite[256];
                bool tok_all_ninf[256];

                // Pack Q for [t0, t0 + tc) of stream s into a_tcm: n_full16 blocks of [D/8][16][8] plus optional
                // trailing block of [D/8][8][8] (1..8 rows) or [D/8][16][8] (9..15 rows).
                const auto pack_q_chunk = [&](int64_t s, int64_t t0, int64_t tc) {
                    const int64_t total_m   = tc * n_head;
                    const int64_t n_full16  = total_m / 16;
                    const int64_t rem_m     = total_m % 16;
                    const int64_t rem_panel = rem_m == 0 ? 0 : (rem_m <= 8 ? 8 : 16);
                    for (int64_t tl = 0; tl < tc; ++tl) {
                        tok_q_unsafe[tl] = false;
                        const auto * wr  = reinterpret_cast<const float *>(static_cast<const char *>(w->data) +
                                                                           (t0 + tl) * w->nb[1] + s * w->nb[3]);
                        bool wf          = true;
                        for (int64_t h = 0; h < n_head; ++h) {
                            if (!std::isfinite(wr[h]) || std::fabs(wr[h]) > 1.0e20f) {
                                wf = false;
                                break;
                            }
                        }
                        tok_w_finite[tl] = wf;
                    }
                    for (int64_t bi = 0; bi < n_full16; ++bi) {
                        uint16_t * blk = a_tcm + (size_t) bi * 16 * (size_t) n_embd;
                        for (int64_t r = 0; r < 16; ++r) {
                            const int64_t mr = bi * 16 + r;
                            const int64_t tl = mr / n_head;
                            const int64_t h  = mr % n_head;
                            const auto *  qr = reinterpret_cast<const float *>(
                                static_cast<const char *>(q->data) + h * q->nb[1] + (t0 + tl) * q->nb[2] + s * q->nb[3]);
                            if (pack_f32_row_to_f16_k8_rvv(blk, qr, n_embd, r, 16)) {
                                tok_q_unsafe[tl] = true;
                            }
                        }
                    }
                    if (rem_m > 0) {
                        uint16_t * blk = a_tcm + (size_t) n_full16 * 16 * (size_t) n_embd;
                        for (int64_t r = 0; r < rem_m; ++r) {
                            const int64_t mr = n_full16 * 16 + r;
                            const int64_t tl = mr / n_head;
                            const int64_t h  = mr % n_head;
                            const auto *  qr = reinterpret_cast<const float *>(
                                static_cast<const char *>(q->data) + h * q->nb[1] + (t0 + tl) * q->nb[2] + s * q->nb[3]);
                            if (pack_f32_row_to_f16_k8_rvv(blk, qr, n_embd, r, rem_panel)) {
                                tok_q_unsafe[tl] = true;
                            }
                        }
                        zero_k8_trailing_rows_rvv(blk, n_embd, rem_m, rem_panel);
                    }
                };

                // Run one N32 pool panel p against the already-packed Q chunk [t0, t0 + tc).
                const auto eval_panel = [&](int64_t s, int64_t p, int64_t t0, int64_t tc) {
                    const int64_t p0        = p * 32;
                    const int64_t pn        = std::min<int64_t>(32, n_kv - p0);
                    const size_t  vl        = (size_t) pn;
                    const int64_t total_m   = tc * n_head;
                    const int64_t n_full16  = total_m / 16;
                    const int64_t rem_m     = total_m % 16;
                    const int64_t n_blocks  = n_full16 + (rem_m > 0 ? 1 : 0);

                    // Pack K panel [p0, p0 + pn) into b_tcm and check finite / FP16 range.
                    bool k_unsafe = false;
                    if (k->type == GGML_TYPE_F32) {
                        for (int64_t j = 0; j < pn; ++j) {
                            const auto * kr = reinterpret_cast<const float *>(
                                static_cast<const char *>(k->data) + (p0 + j) * k->nb[2] + s * k->nb[3]);
                            if (pack_f32_row_to_f16_k8_rvv(b_tcm, kr, n_embd, j, 32)) {
                                k_unsafe = true;
                            }
                        }
                    } else {
                        for (int64_t j = 0; j < pn; ++j) {
                            const auto * kr = reinterpret_cast<const uint16_t *>(
                                static_cast<const char *>(k->data) + (p0 + j) * k->nb[2] + s * k->nb[3]);
                            if (pack_f16_row_to_f16_k8_rvv(b_tcm, kr, n_embd, j, 32)) {
                                k_unsafe = true;
                            }
                        }
                    }
                    zero_k8_trailing_rows_rvv(b_tcm, n_embd, pn, 32);

                    if (k_unsafe) {
                        for (int64_t j = 0; j < pn; ++j) {
                            const int64_t ik    = p0 + j;
                            const char *  k_row = static_cast<const char *>(k->data) + ik * k->nb[2] + s * k->nb[3];
                            const float * k_f32 = k_to_float != nullptr ? (k_to_float(k_row, k_scratch, n_embd), k_scratch) :
                                                                          reinterpret_cast<const float *>(k_row);
                            for (int64_t tl = 0; tl < tc; ++tl) {
                                score_one(s, t0 + tl, ik, k_f32);
                            }
                        }
                        return;
                    }

                    // Pre-check all-(-INFINITY) mask per token for this panel (only skippable when Q and w are finite).
                    for (int64_t tl = 0; tl < tc; ++tl) {
                        if (tok_q_unsafe[tl] || !tok_w_finite[tl]) {
                            tok_all_ninf[tl] = false;
                            continue;
                        }
                        const auto * m_u16 = reinterpret_cast<const uint16_t *>(
                            static_cast<const char *>(m->data) + (t0 + tl) * m->nb[1] + (s % nem3) * m->nb[3]);
                        const vuint16mf2_t mv = __riscv_vle16_v_u16mf2(m_u16 + p0, vl);
                        tok_all_ninf[tl]      = __riscv_vfirst_m_b32(__riscv_vmsne_vx_u16mf2_b32(mv, 0xfc00u, vl), vl) < 0;
                    }

                    const vfloat32m1_t v_ninf  = __riscv_vfmv_v_f_f32m1(-INFINITY, vl);
                    vfloat32m1_t       score_v = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                    bool               any_q_fallback = false;

                    for (int64_t bi = 0; bi < n_blocks; ++bi) {
                        const int64_t mb     = bi * 16;
                        const int64_t cm     = bi < n_full16 ? 16 : rem_m;
                        const int64_t tl_beg = mb / n_head;
                        const int64_t tl_end = (mb + cm - 1) / n_head;

                        bool blk_all_skip = true;
                        for (int64_t tl = tl_beg; tl <= tl_end; ++tl) {
                            if (tok_q_unsafe[tl]) {
                                any_q_fallback = true;
                            }
                            if (!tok_all_ninf[tl] && !tok_q_unsafe[tl]) {
                                blk_all_skip = false;
                            }
                        }
                        if (blk_all_skip) {
                            for (int64_t r = 0; r < cm; ++r) {
                                const int64_t mr = mb + r;
                                const int64_t tl = mr / n_head;
                                const int64_t h  = mr % n_head;
                                if (h == n_head - 1 && tok_all_ninf[tl]) {
                                    auto * dst_row = reinterpret_cast<float *>(
                                        static_cast<char *>(dst->data) + (t0 + tl) * dst->nb[1] + s * dst->nb[3]);
                                    __riscv_vse32_v_f32m1(dst_row + p0, v_ninf, vl);
                                }
                            }
                            continue;
                        }

                        const uint16_t * ap = a_tcm + (size_t) bi * 16 * (size_t) n_embd;
                        if (bi == n_full16 && rem_m <= 8) {
                            spacemit_ime_attn::fa_qk_f16f16f32_m8n32((size_t) n_embd, b_tcm, ap, c_tcm, 32);
                        } else {
                            spacemit_ime_attn::gemm_f16f16f32_m16((size_t) n_embd, b_tcm, ap, c_tcm, 16, 32, 32, false);
                        }

                        for (int64_t r = 0; r < cm; ++r) {
                            const int64_t mr = mb + r;
                            const int64_t tl = mr / n_head;
                            const int64_t h  = mr % n_head;
                            if (tok_q_unsafe[tl]) {
                                continue;
                            }
                            if (tok_all_ninf[tl]) {
                                if (h == n_head - 1) {
                                    auto * dst_row = reinterpret_cast<float *>(
                                        static_cast<char *>(dst->data) + (t0 + tl) * dst->nb[1] + s * dst->nb[3]);
                                    __riscv_vse32_v_f32m1(dst_row + p0, v_ninf, vl);
                                }
                                continue;
                            }
                            if (h == 0) {
                                score_v = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                            }
                            const auto *       w_row = reinterpret_cast<const float *>(
                                static_cast<const char *>(w->data) + (t0 + tl) * w->nb[1] + s * w->nb[3]);
                            const vfloat32m1_t dot   = __riscv_vle32_v_f32m1(c_tcm + (size_t) r * 32, vl);
                            const vfloat32m1_t pos   = __riscv_vfmax_vf_f32m1(dot, 0.0f, vl);
                            score_v                  = __riscv_vfmacc_vf_f32m1(score_v, w_row[h], pos, vl);
                            if (h == n_head - 1) {
                                const auto * m_row = reinterpret_cast<const _Float16 *>(
                                    static_cast<const char *>(m->data) + (t0 + tl) * m->nb[1] + (s % nem3) * m->nb[3]);
                                const vfloat32m1_t mf = __riscv_vfwcvt_f_f_v_f32m1(__riscv_vle16_v_f16mf2(m_row + p0, vl),
                                                                                   vl);
                                auto * dst_row = reinterpret_cast<float *>(
                                    static_cast<char *>(dst->data) + (t0 + tl) * dst->nb[1] + s * dst->nb[3]);
                                __riscv_vse32_v_f32m1(dst_row + p0, __riscv_vfadd_vv_f32m1(score_v, mf, vl), vl);
                            }
                        }
                    }

                    if (any_q_fallback) {
                        for (int64_t j = 0; j < pn; ++j) {
                            const int64_t ik    = p0 + j;
                            const char *  k_row = static_cast<const char *>(k->data) + ik * k->nb[2] + s * k->nb[3];
                            const float * k_f32 = k_to_float != nullptr ? (k_to_float(k_row, k_scratch, n_embd), k_scratch) :
                                                                          reinterpret_cast<const float *>(k_row);
                            for (int64_t tl = 0; tl < tc; ++tl) {
                                if (tok_q_unsafe[tl]) {
                                    score_one(s, t0 + tl, ik, k_f32);
                                }
                            }
                        }
                    }
                };

                const int64_t n_panels = div_up(n_kv, 32);
                if (n_stream * n_panels >= (int64_t) tile.nth) {
                    // Strided N32-panel assignment balances causal -inf skip work evenly across tiles.
                    // Outer T_chunk loop packs Q once per tile and reuses it across all assigned panels.
                    if (n_panels >= (int64_t) tile.nth) {
                        for (int64_t s = 0; s < n_stream; ++s) {
                            for (int64_t t0 = 0; t0 < n_tokens; t0 += t_chunk) {
                                const int64_t tc = std::min<int64_t>(t_chunk, n_tokens - t0);
                                pack_q_chunk(s, t0, tc);
                                for (int64_t p = (int64_t) tile.ith; p < n_panels; p += (int64_t) tile.nth) {
                                    eval_panel(s, p, t0, tc);
                                }
                            }
                        }
                    } else {
                        const int64_t total_sp = n_stream * n_panels;
                        for (int64_t t0 = 0; t0 < n_tokens; t0 += t_chunk) {
                            const int64_t tc    = std::min<int64_t>(t_chunk, n_tokens - t0);
                            int64_t       cur_s = -1;
                            for (int64_t j = (int64_t) tile.ith; j < total_sp; j += (int64_t) tile.nth) {
                                const int64_t s = j / n_panels;
                                const int64_t p = j % n_panels;
                                if (s != cur_s) {
                                    pack_q_chunk(s, t0, tc);
                                    cur_s = s;
                                }
                                eval_panel(s, p, t0, tc);
                            }
                        }
                    }
                } else {
                    // Few panels (n_stream * n_panels < nth): split (stream, panel, token_tile).
                    const int64_t want_tb  = div_up((int64_t) tile.nth, n_stream * n_panels);
                    const int64_t t_blk_sz = std::max<int64_t>(
                        1, std::min<int64_t>(t_chunk, div_up(n_tokens, want_tb)));
                    const int64_t n_tb     = div_up(n_tokens, t_blk_sz);
                    const int64_t total    = n_stream * n_panels * n_tb;
                    for (int64_t j = (int64_t) tile.ith; j < total; j += (int64_t) tile.nth) {
                        const int64_t tb = j % n_tb;
                        const int64_t rm = j / n_tb;
                        const int64_t p  = rm % n_panels;
                        const int64_t s  = rm / n_panels;
                        const int64_t t0 = tb * t_blk_sz;
                        const int64_t tc = std::min<int64_t>(t_blk_sz, n_tokens - t0);
                        pack_q_chunk(s, t0, tc);
                        eval_panel(s, p, t0, tc);
                    }
                }
                return true;
            }
        }
    }
#endif

    if (use_rvv) {
        g_idx_path_rvv.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_idx_path_ref.fetch_add(1, std::memory_order_relaxed);
    }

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

#if defined(GGML_FLAGOS_SPACEMIT_RVV)
    constexpr int64_t k_topk_max_tcm_n = 49152;
    const uintptr_t   tcm_raw          = reinterpret_cast<uintptr_t>(tile.tcm);
    const uintptr_t   tcm_aligned      = GGML_PAD(tcm_raw, 64);
    const size_t      tcm_slack        = (size_t) (tcm_aligned - tcm_raw);
    const size_t      tcm_avail        = (tile.tcm != nullptr && tile.tcm_size > tcm_slack) ? (tile.tcm_size - tcm_slack) : 0;
    const size_t      need_tcm_bytes   = ne00 <= k_topk_max_tcm_n ? 2 * GGML_PAD((size_t) ne00 * sizeof(int32_t), 64) : SIZE_MAX;
    const bool        use_rvv_tcm      = !spacemit_use_reference() && top_k_rvv_from_env() && ne00 > 64 &&
                                  ne00 <= k_topk_max_tcm_n && tcm_avail >= need_tcm_bytes;
    int32_t * tcm_buf_a = use_rvv_tcm ? reinterpret_cast<int32_t *>(tcm_aligned) : nullptr;
    int32_t * tcm_buf_b = use_rvv_tcm ? reinterpret_cast<int32_t *>(tcm_aligned + GGML_PAD((size_t) ne00 * sizeof(int32_t), 64)) : nullptr;
#endif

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
        if (use_rvv_tcm) {
            top_k_row_rvv_tcm(src_data, dst_data, ne00, top_k, tcm_buf_a, tcm_buf_b);
            continue;
        }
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
    if (lay == spacemit_layout::bf16_32x8 && (w->view_src != nullptr || w->ne[2] != 1 || w->ne[3] != 1)) {
        return false;
    }
    if (lay != spacemit_layout::bf16_32x8 && lay != spacemit_layout::plain) {
        return false;
    }
    if (x->type == GGML_TYPE_BF16 && !is_plain_storage(x)) {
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
    const ggml_tensor * w         = node->src[0];
    const ggml_tensor * x         = node->src[1];
    const int64_t       k         = x->ne[0];
    const int64_t       n         = w->ne[1];
    const int64_t       m         = x->ne[1] * x->ne[2] * x->ne[3];
    const bool          is_packed = spacemit_storage_layout(w) == spacemit_layout::bf16_32x8 &&
                           (w->buffer == nullptr || !ggml_backend_buffer_is_host(w->buffer));
    if (is_packed) {
        const bf16_split_plan plan = make_bf16_split_plan(m, n, k, ggml_type_size(x->type), n_tiles, true,
                                                          k_bf16_partials_cap + 128);
        return plan.total_bytes;
    }
    const bool   need_convert = x->type != GGML_TYPE_BF16 || !ggml_is_contiguous(x);
    const size_t rhs_bytes    = need_convert ? GGML_PAD((size_t) m * (size_t) k * sizeof(uint16_t), 64) : 0;
    const size_t panel_bytes  = (x->ne[1] >= 2 && k > 0 && k <= k_bf16_panel_max_k) ?
                                    (size_t) std::max<uint32_t>(1, n_tiles) *
                                            GGML_PAD((size_t) k * (size_t) k_bf16_panel_cols * sizeof(float), 64) +
                                        64 :
                                    0;
    return rhs_bytes + panel_bytes;
}

bool spacemit_kernel_mul_mat_bf16(spacemit_tile * tile_p, ggml_tensor * dst) {
    spacemit_tile &     tile = *tile_p;
    const ggml_tensor * w    = dst->src[0];
    const ggml_tensor * x    = dst->src[1];
    const int64_t       k    = x->ne[0];
    const int64_t       n    = w->ne[1];
    const int64_t       ne11 = x->ne[1];
    const int64_t       ne12 = x->ne[2];
    const int64_t       ne13 = x->ne[3];
    const int64_t       m    = ne11 * ne12 * ne13;

    if (n == 0 || m == 0) {
        return true;
    }

    const spacemit_layout lay = spacemit_storage_layout(w);
    if (lay == spacemit_layout::bf16_32x8 && w->buffer != nullptr && !ggml_backend_buffer_is_host(w->buffer)) {
        const auto *  w_bytes    = static_cast<const uint8_t *>(w->data);
        const size_t  data_bytes = spacemit_ime::bf16_32x8_panel_data_bytes((size_t) k);
        (void) data_bytes;
        const size_t  pan_bytes  = spacemit_ime::bf16_32x8_panel_bytes((size_t) k);
        const int64_t n_panels   = div_up(n, (int64_t) spacemit_ime::row_tile);
        const int64_t k8_total   = k / (int64_t) spacemit_ime::bf16_k_block;
        const bool    has_sync   = tile.sync != nullptr && tile.workspace != nullptr && tile.workspace_size > 128;
        bf16_split_plan plan = make_bf16_split_plan(m, n, k, ggml_type_size(x->type), tile.nth, has_sync,
                                                    std::min(tile.workspace_size, k_bf16_partials_cap + 128));
        if (plan.n_k > 1 && plan.total_bytes > tile.workspace_size) {
            plan = make_bf16_split_plan(m, n, k, ggml_type_size(x->type), tile.nth, false, 0);
        }

        const uint32_t ig    = tile.ith / plan.n_k;
        const uint32_t ik    = tile.ith % plan.n_k;
        const int64_t  p0    = (n_panels * (int64_t) ig) / (int64_t) plan.n_g;
        const int64_t  p1    = (n_panels * (int64_t) (ig + 1)) / (int64_t) plan.n_g;
        const int64_t  n_p   = p1 - p0;
        const int64_t  k0    = ((k8_total * (int64_t) ik) / (int64_t) plan.n_k) * 8;
        const int64_t  k1    = ((k8_total * (int64_t) (ik + 1)) / (int64_t) plan.n_k) * 8;
        const int64_t  k_per = k1 - k0;

        float * g_partials = nullptr;
        float * my_p       = nullptr;
        if (plan.n_k > 1) {
            const uintptr_t aligned = GGML_PAD(reinterpret_cast<uintptr_t>(tile.workspace), 128);
            auto *          base    = reinterpret_cast<float *>(aligned);
            g_partials              = base + (size_t) ig * (size_t) plan.n_k * plan.k_slice_floats;
            my_p                    = g_partials + (size_t) ik * plan.k_slice_floats;
        }

        const int64_t m_step = plan.n_k > 1 ? plan.m_buf : m;

#if defined(GGML_FLAGOS_SPACEMIT_IME2) && defined(GGML_FLAGOS_SPACEMIT_RVV)
        const int       mode      = spacemit_use_reference() ? bf16_mode_ref : bf16_mode_from_env();
        const bool      v1024     = __riscv_vlenb() == 128;
        const ggml_prec p1_prec   = ggml_prec_get_src(dst, 1);
        const bool      prec_f16  = p1_prec == GGML_PREC_UNDEFINED || p1_prec >= GGML_PREC_F16;
        const bool      try_ime2  = mode == bf16_mode_ime2 && v1024 && prec_f16 && tile.tcm != nullptr &&
                                   tile.tcm_size >= size_t(16) * 1024;
        const bool      use_rvv   = mode >= bf16_mode_rvv && v1024;
#endif

        for (int64_t mp = 0; mp < m; mp += m_step) {
            const int64_t mr     = std::min<int64_t>(m_step, m - mp);
            const int64_t mr_pad = ((mr + plan.m_tile - 1) / plan.m_tile) * plan.m_tile;

            bool ran_ime2 = false;
#if defined(GGML_FLAGOS_SPACEMIT_IME2) && defined(GGML_FLAGOS_SPACEMIT_RVV)
            if (try_ime2 && tile.tcm != nullptr && n_p > 0 && k_per > 0) {
                // Re-read tile.tcm on every pass (refreshed by spacemit_tile_sync after every barrier).
                const uintptr_t tcm_raw     = reinterpret_cast<uintptr_t>(tile.tcm);
                const uintptr_t tcm_aligned = GGML_PAD(tcm_raw, 128);
                const size_t    tcm_slack   = (size_t) (tcm_aligned - tcm_raw);
                const size_t    tcm_avail   = tile.tcm_size > tcm_slack ? tile.tcm_size - tcm_slack : 0;
                const size_t    c_bytes     = 16 * 32 * sizeof(float);  // 2 KiB

                if (plan.m_tile == 8) {
                    // Decode (M <= 8): fa_qk_f16f16f32_m8n32 + [8][32] TCM scratch.
                    int64_t k_slice = std::min<int64_t>(k_per, 1024);
                    while (k_slice >= 64 &&
                           GGML_PAD((size_t) 8 * (size_t) k_slice * sizeof(uint16_t), 128) +
                                   GGML_PAD((size_t) 32 * (size_t) k_slice * sizeof(uint16_t), 128) + c_bytes >
                               tcm_avail) {
                        k_slice /= 2;
                        k_slice = (k_slice / 8) * 8;
                    }
                    if (k_slice >= 8 &&
                        GGML_PAD((size_t) 8 * (size_t) k_slice * sizeof(uint16_t), 128) +
                                GGML_PAD((size_t) 32 * (size_t) k_slice * sizeof(uint16_t), 128) + c_bytes <=
                            tcm_avail) {
                        ran_ime2         = true;
                        auto * a_tcm     = reinterpret_cast<uint16_t *>(tcm_aligned);
                        auto * b_tcm     = reinterpret_cast<uint16_t *>(
                            tcm_aligned + GGML_PAD((size_t) 8 * (size_t) k_slice * sizeof(uint16_t), 128));
                        auto * c_tcm     = reinterpret_cast<float *>(
                            reinterpret_cast<uintptr_t>(b_tcm) +
                            GGML_PAD((size_t) 32 * (size_t) k_slice * sizeof(uint16_t), 128));

                        for (int64_t ks = 0; ks < k_per; ks += k_slice) {
                            const int64_t kl       = std::min<int64_t>(k_slice, k_per - ks);
                            const bool    acc      = ks > 0;
                            const bool    a_unsafe = pack_act_k8_block_rvv(a_tcm, x, mp, mr, k0 + ks, kl, ne11, ne12, 8);
                            for (int64_t lp = 0; lp < n_p; ++lp) {
                                const int64_t   p         = p0 + lp;
                                const int64_t   col0      = p * 32;
                                const int64_t   cn        = std::min<int64_t>(32, n - col0);
                                const uint8_t * panel_ptr = w_bytes + (size_t) p * pan_bytes;
                                const auto *    panel_w   = reinterpret_cast<const uint16_t *>(panel_ptr);
                                spacemit_ime::bf16_panel_meta meta{};
                                std::memcpy(&meta, panel_ptr + data_bytes, sizeof(meta));
                                float * p_out = plan.n_k > 1 ? (my_p + (size_t) lp * (size_t) mr_pad * 32) : nullptr;
                                if (a_unsafe ||
                                    (meta.flags & (spacemit_ime::bf16_panel_flag_unsafe |
                                                   spacemit_ime::bf16_panel_flag_sub_residual)) != 0) {
                                    mul_mat_bf16_32x8_panel_rvv(panel_w, x, mp, mr, k0 + ks, kl, ne11, ne12, col0, cn,
                                                                acc, p_out, dst);
                                    continue;
                                }
                                cvt_bf16_panel_to_f16_rvv(b_tcm, panel_w + (size_t) ((k0 + ks) / 8) * 256,
                                                          (size_t) kl * 32, meta.shift, meta.scale);
                                spacemit_ime_attn::fa_qk_f16f16f32_m8n32((size_t) kl, b_tcm, a_tcm, c_tcm, 32);
                                const size_t vl = (size_t) cn;
                                for (int64_t r = 0; r < mr; ++r) {
                                    float *      out_r = p_out != nullptr ? (p_out + (size_t) r * 32) :
                                                                            (flat_dst_row_ptr(dst, mp + r, ne11, ne12) + col0);
                                    vfloat32m1_t v     = __riscv_vle32_v_f32m1(c_tcm + (size_t) r * 32, vl);
                                    if (meta.shift != 0) {
                                        v = __riscv_vfmul_vf_f32m1(v, meta.inv_scale, vl);
                                    }
                                    if (acc) {
                                        v = __riscv_vfadd_vv_f32m1(__riscv_vle32_v_f32m1(out_r, vl), v, vl);
                                    }
                                    __riscv_vse32_v_f32m1(out_r, v, vl);
                                }
                            }
                        }
                    }
                } else {
                    // Prefill (M > 8): gemm_f16f16f32_m16 with resident A pass and TCM-staged inv_scale.
                    int64_t k_slice = std::min<int64_t>(k_per, 1024);
                    while (k_slice >= 64 &&
                           GGML_PAD((size_t) 16 * (size_t) k_slice * sizeof(uint16_t), 128) +
                                   GGML_PAD((size_t) 32 * (size_t) k_slice * sizeof(uint16_t), 128) + c_bytes >
                               tcm_avail) {
                        k_slice /= 2;
                        k_slice = (k_slice / 8) * 8;
                    }
                    const int64_t m_pass_cap = k_slice <= 256 ? 512 : 128;
                    int64_t       m_pass     = std::min<int64_t>(mr_pad, m_pass_cap);
                    while (m_pass > 16 &&
                           GGML_PAD((size_t) m_pass * (size_t) k_slice * sizeof(uint16_t), 128) +
                                   GGML_PAD((size_t) 32 * (size_t) k_slice * sizeof(uint16_t), 128) + c_bytes >
                               tcm_avail) {
                        m_pass -= 16;
                    }
                    if (k_slice >= 8 && m_pass >= 16 &&
                        GGML_PAD((size_t) m_pass * (size_t) k_slice * sizeof(uint16_t), 128) +
                                GGML_PAD((size_t) 32 * (size_t) k_slice * sizeof(uint16_t), 128) + c_bytes <=
                            tcm_avail) {
                        ran_ime2     = true;
                        auto * a_tcm = reinterpret_cast<uint16_t *>(tcm_aligned);
                        auto * b_tcm = reinterpret_cast<uint16_t *>(
                            tcm_aligned + GGML_PAD((size_t) m_pass * (size_t) k_slice * sizeof(uint16_t), 128));
                        auto * c_tcm = reinterpret_cast<float *>(
                            reinterpret_cast<uintptr_t>(b_tcm) +
                            GGML_PAD((size_t) 32 * (size_t) k_slice * sizeof(uint16_t), 128));
                        bool a_unsafe[32];  // max m_pass = 512 -> 32 blocks of 16

                        for (int64_t m0 = 0; m0 < mr; m0 += m_pass) {
                            const int64_t m_sub = std::min<int64_t>(m_pass, mr - m0);
                            const int64_t n_mb  = div_up(m_sub, 16);
                            for (int64_t ks = 0; ks < k_per; ks += k_slice) {
                                const int64_t kl  = std::min<int64_t>(k_slice, k_per - ks);
                                const bool    acc = ks > 0;
                                for (int64_t bi = 0; bi < n_mb; ++bi) {
                                    const int64_t mb = bi * 16;
                                    const int64_t cm = std::min<int64_t>(16, m_sub - mb);
                                    a_unsafe[bi] = pack_act_k8_block_rvv(a_tcm + (size_t) mb * (size_t) kl, x,
                                                                         mp + m0 + mb, cm, k0 + ks, kl, ne11, ne12, 16);
                                }
                                for (int64_t lp = 0; lp < n_p; ++lp) {
                                    const int64_t   p         = p0 + lp;
                                    const int64_t   col0      = p * 32;
                                    const int64_t   cn        = std::min<int64_t>(32, n - col0);
                                    const uint8_t * panel_ptr = w_bytes + (size_t) p * pan_bytes;
                                    const auto *    panel_w   = reinterpret_cast<const uint16_t *>(panel_ptr);
                                    spacemit_ime::bf16_panel_meta meta{};
                                    std::memcpy(&meta, panel_ptr + data_bytes, sizeof(meta));
                                    const bool b_unsafe =
                                        (meta.flags & (spacemit_ime::bf16_panel_flag_unsafe |
                                                       spacemit_ime::bf16_panel_flag_sub_residual)) != 0;
                                    float *    p_base = plan.n_k > 1 ? (my_p + (size_t) lp * (size_t) mr_pad * 32) :
                                                                       nullptr;
                                    if (b_unsafe) {
                                        mul_mat_bf16_32x8_panel_rvv(panel_w, x, mp + m0, m_sub, k0 + ks, kl, ne11, ne12,
                                                                    col0, cn, acc,
                                                                    p_base != nullptr ? (p_base + (size_t) m0 * 32) :
                                                                                        nullptr,
                                                                    dst);
                                        continue;
                                    }
                                    cvt_bf16_panel_to_f16_rvv(b_tcm, panel_w + (size_t) ((k0 + ks) / 8) * 256,
                                                              (size_t) kl * 32, meta.shift, meta.scale);
                                    for (int64_t bi = 0; bi < n_mb; ++bi) {
                                        const int64_t mb      = bi * 16;
                                        const int64_t cm      = std::min<int64_t>(16, m_sub - mb);
                                        const int64_t r_start = mp + m0 + mb;
                                        float *       p_out   = p_base != nullptr ? (p_base + (size_t) (m0 + mb) * 32) :
                                                                                    nullptr;
                                        if (a_unsafe[bi]) {
                                            mul_mat_bf16_32x8_panel_rvv(panel_w, x, r_start, cm, k0 + ks, kl, ne11,
                                                                        ne12, col0, cn, acc, p_out, dst);
                                            continue;
                                        }
                                        const uint16_t * ap = a_tcm + (size_t) mb * (size_t) kl;
                                        if (meta.shift == 0) {
                                            if (p_out != nullptr) {
                                                if (!acc) {
                                                    spacemit_ime_attn::gemm_f16f16f32_m16((size_t) kl, b_tcm, ap, p_out,
                                                                                          16, 32, 32, false);
                                                } else {
                                                    spacemit_ime_attn::gemm_f16f16f32_m16_accumulate(
                                                        (size_t) kl, b_tcm, ap, p_out, (size_t) cm, 32, 32);
                                                }
                                                continue;
                                            }
                                            const bool dst_contig = (r_start / ne11) == ((r_start + cm - 1) / ne11) &&
                                                                    (dst->nb[1] % sizeof(float) == 0);
                                            if (dst_contig && (acc || cm == 16)) {
                                                float *      cp  = flat_dst_row_ptr(dst, r_start, ne11, ne12) + col0;
                                                const size_t ldc = dst->nb[1] / sizeof(float);
                                                if (!acc) {
                                                    spacemit_ime_attn::gemm_f16f16f32_m16(
                                                        (size_t) kl, b_tcm, ap, cp, 16, (size_t) cn, ldc, false);
                                                } else {
                                                    spacemit_ime_attn::gemm_f16f16f32_m16_accumulate(
                                                        (size_t) kl, b_tcm, ap, cp, (size_t) cm, (size_t) cn, ldc);
                                                }
                                                continue;
                                            }
                                        }
                                        // Staged store through c_tcm (2 KiB, hits vs8r.v): applies inv_scale without
                                        // DRAM read-modify-write, clips cm < 16 without via_tile, and handles strided
                                        // 3-D/4-D dst boundaries.
                                        spacemit_ime_attn::gemm_f16f16f32_m16((size_t) kl, b_tcm, ap, c_tcm, 16, 32, 32,
                                                                              false);
                                        if (p_out != nullptr) {
                                            const size_t tot = (size_t) cm * 32;
                                            for (size_t i = 0; i < tot;) {
                                                const size_t vl = __riscv_vsetvl_e32m4(tot - i);
                                                vfloat32m4_t v  = __riscv_vle32_v_f32m4(c_tcm + i, vl);
                                                if (meta.shift != 0) {
                                                    v = __riscv_vfmul_vf_f32m4(v, meta.inv_scale, vl);
                                                }
                                                if (acc) {
                                                    v = __riscv_vfadd_vv_f32m4(__riscv_vle32_v_f32m4(p_out + i, vl), v,
                                                                               vl);
                                                }
                                                __riscv_vse32_v_f32m4(p_out + i, v, vl);
                                                i += vl;
                                            }
                                        } else {
                                            const size_t vl = (size_t) cn;
                                            for (int64_t r = 0; r < cm; ++r) {
                                                float * out_r =
                                                    flat_dst_row_ptr(dst, r_start + r, ne11, ne12) + col0;
                                                vfloat32m1_t v = __riscv_vle32_v_f32m1(c_tcm + (size_t) r * 32, vl);
                                                if (meta.shift != 0) {
                                                    v = __riscv_vfmul_vf_f32m1(v, meta.inv_scale, vl);
                                                }
                                                if (acc) {
                                                    v = __riscv_vfadd_vv_f32m1(__riscv_vle32_v_f32m1(out_r, vl), v, vl);
                                                }
                                                __riscv_vse32_v_f32m1(out_r, v, vl);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
#endif
            if (!ran_ime2 && n_p > 0 && k_per > 0) {
                for (int64_t lp = 0; lp < n_p; ++lp) {
                    const int64_t p       = p0 + lp;
                    const int64_t col0    = p * 32;
                    const int64_t cn      = std::min<int64_t>(32, n - col0);
                    const auto *  panel_w = reinterpret_cast<const uint16_t *>(w_bytes + (size_t) p * pan_bytes);
                    float *       p_out   = plan.n_k > 1 ? (my_p + (size_t) lp * (size_t) mr_pad * 32) : nullptr;
#if defined(GGML_FLAGOS_SPACEMIT_IME2) && defined(GGML_FLAGOS_SPACEMIT_RVV)
                    if (use_rvv) {
                        mul_mat_bf16_32x8_panel_rvv(panel_w, x, mp, mr, k0, k_per, ne11, ne12, col0, cn, false, p_out,
                                                    dst);
                        continue;
                    }
#endif
                    mul_mat_bf16_32x8_panel_ref(panel_w, x, mp, mr, k0, k_per, ne11, ne12, col0, cn, false, p_out, dst);
                }
            }

            if (plan.n_k > 1) {
                if (!spacemit_tile_sync(tile)) {
                    return false;
                }
                const int64_t total_rows = n_p * mr;
                for (int64_t job = (int64_t) ik; job < total_rows; job += (int64_t) plan.n_k) {
                    const int64_t lp    = job / mr;
                    const int64_t r     = job % mr;
                    const int64_t p     = p0 + lp;
                    const int64_t col0  = p * 32;
                    const int64_t cn    = std::min<int64_t>(32, n - col0);
                    const float * base  = g_partials + (size_t) lp * (size_t) mr_pad * 32 + (size_t) r * 32;
                    float *       out_r = flat_dst_row_ptr(dst, mp + r, ne11, ne12) + col0;
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
                    if (!spacemit_use_reference()) {
                        const size_t vl = __riscv_vsetvl_e32m1((size_t) cn);
                        vfloat32m1_t s  = __riscv_vle32_v_f32m1(base, vl);
                        for (uint32_t ks = 1; ks < plan.n_k; ++ks) {
                            s = __riscv_vfadd_vv_f32m1(s, __riscv_vle32_v_f32m1(base + (size_t) ks * plan.k_slice_floats,
                                                                                vl),
                                                       vl);
                        }
                        __riscv_vse32_v_f32m1(out_r, s, vl);
                        continue;
                    }
#endif
                    for (int64_t c = 0; c < cn; ++c) {
                        float s = base[c];
                        for (uint32_t ks = 1; ks < plan.n_k; ++ks) {
                            s += base[(size_t) ks * plan.k_slice_floats + (size_t) c];
                        }
                        out_r[c] = s;
                    }
                }
                if (mp + m_step < m && !spacemit_tile_sync(tile)) {
                    return false;
                }
            }
        }
        return true;
    }

    // Plain BF16 weight path (K % 8 != 0, N < 32, host-buffer weights, or batched 3-D/4-D).
    const bool       need_convert = x->type != GGML_TYPE_BF16 || !ggml_is_contiguous(x);
    const size_t     rhs_bytes    = need_convert ? GGML_PAD((size_t) m * (size_t) k * sizeof(uint16_t), 64) : 0;
    const uint16_t * rhs          = nullptr;

    if (need_convert) {
        auto * rhs_w        = static_cast<uint16_t *>(tile.workspace);
        const auto convert_rows = [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                const char * src_row = flat_row_ptr_c(x, r, ne11, ne12);
                uint16_t *   dst_row = rhs_w + (size_t) r * (size_t) k;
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

bool spacemit_concat_f32_dim1_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_CONCAT || op->src[0] == nullptr || op->src[1] == nullptr) {
        return false;
    }
    const int32_t dim = ggml_get_op_params_i32(op, 0);
    if (dim != 1) {
        return false;
    }
    const ggml_tensor * s0 = op->src[0];
    const ggml_tensor * s1 = op->src[1];
    if (!is_f32_rows(op) || !is_f32_rows(s0) || !is_f32_rows(s1)) {
        return false;
    }
    if (op->ne[0] != s0->ne[0] || op->ne[0] != s1->ne[0] || op->ne[1] != s0->ne[1] + s1->ne[1] ||
        op->ne[2] != s0->ne[2] || op->ne[2] != s1->ne[2] || op->ne[3] != s0->ne[3] || op->ne[3] != s1->ne[3]) {
        return false;
    }
    return is_plain_storage(s0) && is_plain_storage(s1) && is_plain_storage(op);
}

bool spacemit_kernel_concat_f32_dim1(spacemit_tile * tile_p, ggml_tensor * dst) {
    const spacemit_tile & tile = *tile_p;
    const ggml_tensor *   src0 = dst->src[0];
    const ggml_tensor *   src1 = dst->src[1];
    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nr = ne1 * ne2 * ne3;
    if (nr == 0 || ne0 == 0) {
        return true;
    }
    int64_t ir0 = 0, ir1 = 0;
    tile_range(nr, tile, ir0, ir1);
    const size_t row_bytes = (size_t) ne0 * sizeof(float);
    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i3  = ir / (ne2 * ne1);
        const int64_t i2  = (ir / ne1) % ne2;
        const int64_t i1  = ir % ne1;
        char *        out = static_cast<char *>(dst->data) + i1 * nb1 + i2 * nb2 + i3 * nb3;
        const char *  in  = i1 < ne01 ? (static_cast<const char *>(src0->data) + i1 * nb01 + i2 * nb02 + i3 * nb03) :
                                        (static_cast<const char *>(src1->data) + (i1 - ne01) * nb11 + i2 * nb12 + i3 * nb13);
        std::memcpy(out, in, row_bytes);
    }
    return true;
}
