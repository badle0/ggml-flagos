// IME2 matrix multiplication pieces for the SpacemiT provider (plan.md §2.5, D6: copy per milestone): Q4_0 in the
// layout q4_0 32x256 (M2b), Q8_0, and Q4_1 and Q6_K requantized to Q8_0, in the layout q8_0 32x32 (M2c.2).
//
// Copied from ggml/src/ggml-cpu/spacemit @ ba360ef; identical in ggml-spacemit (spacemit-com/llama.cpp 4e782bc and
// mtmd-backend 64316cd; again at mtmd-backend 855a53b, 2026-10-28) and in upstream llama.cpp master (Q4_0: 2026-10-08;
// Q8_0 and Q6_K: 2026-10-10; all again at 8ca4060b, 2026-10-28):
//   ime2_kernels.cpp  Q4_0: gemm_kernel_i8i4_hp_mrow_ref (324-436), gemm_kernel_i8i4_hp_m1 (2883-3005),
//                     gemm_kernel_i8i4_hp_m4 (3360-3741)
//                     Q8_0, Q6_K: gemm_kernel_i8i8_mrow_ref (679-735), gemm_kernel_i8i8_m1 (4773-4892),
//                     gemm_kernel_i8i8_m4 (4894-5004)
//   rvv_kernels.cpp   memcpy1d (1013-1113)
//                     Q4_0: quantize_a_nrow_i8_hp_ref (1739-1795), quantize_a_row_i8_hp (1989-2098),
//                     quantize_a_4row_i8_hp (2100-2303)
//                     Q8_0, Q6_K: quantize_a_nrow_i8_ref (1708-1737), quantize_a_row_i8 (1848-1914),
//                     quantize_a_4row_i8 (1916-1987)
//   repack.cpp        QK_0, block (40-53), block_q4_0x32, block_q4_0x32x256 (76-82), make_block_q4_0x32 (292-320),
//                     repack_q4_0_to_q4_0_256_32_bl_ref (592-628)
//                     block_q8_0x32 (78), make_block_q8_0x32 (357-371), repack_q8_0_to_q8_0_32_bl_ref (1271-1309),
//                     repack_q6_k_to_q8_0_32_bl_ref (985-1084)
// Bodies are unchanged except, marked "flagos": two zero guards in quantize_a_nrow_i8_hp_ref, one in
// quantize_a_nrow_i8_ref and one in repack_q6_k_to_q8_0_32_bl_ref; unaligned fp32 scales read and written with memcpy
// in the references quantize_a_nrow_i8_ref and gemm_kernel_i8i8_mrow_ref. Everything below the copies (dispatch,
// unpack, the Q4_1 requantization, the Q5_0 conversion after SpacemiT's fork) is new. When upstream changes these
// functions, take the fix by hand (plan.md R11).
// Not taken (2026-10-28, build.md §7): SpacemiT's stable factor for the Q4_0 quantizers (spacemit-com/llama.cpp
// mtmd-backend 27acf9d, PR #30), which on Qwen3-0.6B raised the one-token KLD at every factor below 1; the overflow it
// guards against was met by none of our runs (question 8's report). The in-tree Q4_1 layout (q4_1 32x32, an integer
// zero point) was replaced by the requantization to Q8_0 on 2026-10-23 (+5.5% perplexity on Llama-3.2-1B) and removed
// on 2026-11-02 with its kernels.
// The q4_0s layout (3-D Q4_0 experts, the default; FLAGOS_SPACEMIT_EXPERT_Q4_0=plain keeps q4_0 32x256; plan.md "The
// Q4_0 experts: the fork's signed layout and 8-row kernel") is copied from SpacemiT's fork (spacemit-com/llama.cpp
// mtmd-backend b847bf396, ggml/src/ggml-spacemit):
//   ime2_kernels.cpp  HP_AL_MM8, HP_AL_LOAD_Y, HP_AL_LOAD_X_NEXT, HP_AL_COMPUTE (2393-2436),
//                     gemm_kernel_i8i4_hp_al_m4 (2438-2561), M8_SCALE, M8_MM, M8_LOAD (2570-2596),
//                     gemm_kernel_i8i4_hp_al_m8 (2598-2721), gemm_kernel_i8i4_hp_al_m1 (2727-2827)
//   rvv_kernels.cpp   quantize_a_i8_r4_hp_al (5462-5540), quantize_a_i8_r8_hp (5542-5593)
//   repack.cpp        the nibble bytes ^ 0x88 on the 32x256 layout (1761-1779)
// Its 1-row pack, quantize_a_i8_r1_hp (rvv_kernels.cpp 2274-2383), is quantize_a_row_i8_hp but for its name, so it is
// not copied again. Changes, marked "flagos": BLOCK_QNK_LEN spelled q4_0_k_block; quantize_a_i8_r4_hp_al's fallback
// below VLEN 1024 calls quantize_a_4row_i8_hp, the fork's quantize_a_i8_r4_hp under our name; the 4-row and 8-row packs
// do not take the fork's stable factor 0.1 (scales scale / avg, the average avg, as the plain 4-row pack): on the K3 on
// 2026-11-22 (Qwen3.6-35B-A3B, m8, 2 chunks) the mean KLD was 0.007111 at 0.1 and 0.005115 at 1, maximum 0.250 and
// 0.089 (plan.md "The Q4_0 experts: the fork's signed layout and 8-row kernel"). Their scalar references are new.
//
// The IME and RVV code is built only with GGML_FLAGOS_SPACEMIT_IME2 (riscv64, GCC >= 15); the scalar references
// (*_ref, plain C++) are built everywhere, so hosts without the AI cores can run the whole path.

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-impl.h"
#include "flagos-spacemit-ime-kernels.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(GGML_FLAGOS_SPACEMIT_IME2)
#    include <riscv_vector.h>
#endif

#if defined(__GNUC__)
#    pragma GCC diagnostic ignored "-Woverlength-strings"
#    pragma GCC diagnostic ignored "-Wcast-qual"
#    pragma GCC diagnostic ignored "-Wunused-parameter"
#endif

namespace spacemit_ime {

//
// copied: weight layout and repack (repack.cpp)
//

template <int K> constexpr int QK_0() {
    if constexpr (K == 4) {
        return QK4_0;
    }
    if constexpr (K == 8) {
        return QK8_0;
    }
    return -1;
}

template <int K, int N> struct block {
    ggml_half d[N];                         // deltas for N qK_0 blocks
    uint8_t   qs[(QK_0<K>() * N * K) / 8];  // quants for N qK_0 blocks
};

using block_q4_0x32 = block<4, 32>;
using block_q8_0x32 = block<8, 32>;

struct block_q4_0x32x256 {
    block_q4_0x32 blocks[8];  // [f16 * 32 | i4 * 32 * 32] * 8
};

static block_q4_0x32 make_block_q4_0x32(block_q4_0 * in, unsigned int blck_size_interleave) {
    block_q4_0x32 out;
    assert(QK4_0 / blck_size_interleave == 1);
    GGML_UNUSED(blck_size_interleave);

    for (int i = 0; i < 32; i++) {
        out.d[i] = in[i].d;
    }

    for (int i = 0; i < 32; i++) {
        // [0, 15], in.d & 0x0F
        for (int j = 0; j < QK4_0 / 4; j++) {
            //src [b0 b16] ......... [b8 b24] ......... [b15 b31]
            //dst [b0 b1] .........  [b14 b15]
            out.qs[i * QK4_0 / 2 + j] = (in[i].qs[j * 2] & 0x0F) | ((in[i].qs[j * 2 + 1] & 0x0F) << 4);
        }
    }

    for (int i = 0; i < 32; i++) {
        // [16, 31], in.d & 0xF0
        for (int j = 0; j < QK4_0 / 4; j++) {
            //src [b0 b16] ......... [b8 b24] ......... [b15 b31]
            //dst [b16 b17] ......... [b30 b31]
            out.qs[i * QK4_0 / 2 + QK4_0 / 4 + j] = ((in[i].qs[j * 2] & 0xF0) >> 4) | (in[i].qs[j * 2 + 1] & 0xF0);
        }
    }

    return out;
}

static int repack_q4_0_to_q4_0_256_32_bl_ref(ggml_tensor *              t,
                                             int                        interleave_block,
                                             const void * GGML_RESTRICT data,
                                             size_t                     data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q4_0);
    GGML_ASSERT(interleave_block == 32);  // unused

    constexpr int nrows_interleaved = 32;

    block_q4_0x32x256 * dst = (block_q4_0x32x256 *) t->data;
    const block_q4_0 *  src = (const block_q4_0 *) data;
    block_q4_0          dst_tmp[32];
    int                 nrow    = ggml_nrows(t);
    int                 nblocks = t->ne[0] / QK4_0;

    GGML_ASSERT(data_size == (size_t) nrow * (size_t) nblocks * sizeof(block_q4_0));
    GGML_ASSERT(nblocks % 8 == 0);  // for 256-block interleaving
    if (t->ne[0] % QK4_0 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        const int nr = std::min(nrows_interleaved, nrow - b);
        for (int64_t x = 0; x < nblocks; x += 8) {
            for (int j = 0; j < 8; j++) {
                int i = 0;
                for (; i < nr; i++) {
                    dst_tmp[i] = src[x + j + i * nblocks];
                }
                for (; i < nrows_interleaved; i++) {
                    std::memset(&dst_tmp[i], 0, sizeof(block_q4_0));
                }
                dst->blocks[j] = make_block_q4_0x32(dst_tmp, interleave_block);
            }
            dst++;
        }
        src += nr * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

// Pack block_q8_0x32 directly in mtmd-backend's q8_0x32_lane_arrange order: four 256B register pairs (8 rows each),
// where pair p holds rows [8p..8p+7] bytes 0..15 in the first 128B and bytes 16..31 in the second 128B. Eliminates
// runtime vupack.vv in gemm_kernel_i8i8_{m1,m4} and matches spacemit-com/llama.cpp@v0.2.6 binary layout 1:1.
static block_q8_0x32 make_block_q8_0x32(block_q8_0 * in, unsigned int blck_size_interleave) {
    block_q8_0x32 out;
    GGML_ASSERT(QK8_0 / blck_size_interleave == 1);
    GGML_UNUSED(blck_size_interleave);

    for (int i = 0; i < 32; i++) {
        out.d[i] = in[i].d;
    }

    static_assert(sizeof(out.qs) == 4 * 256, "q8_0x32 data is four 256B register pairs");
    for (int p = 0; p < 4; p++) {
        uint8_t * pair = out.qs + p * 256;
        for (int rr = 0; rr < 8; rr++) {
            std::memcpy(pair + rr * 16, in[8 * p + rr].qs, 16);
            std::memcpy(pair + (8 + rr) * 16, in[8 * p + rr].qs + 16, 16);
        }
    }

    return out;
}

// Inverse of make_block_q8_0x32's lane arrangement for row i in [0, 32).
static inline void read_q8_0x32_row(const uint8_t * qs, size_t i, int8_t out[QK8_0]) {
    const uint8_t * pair = qs + (i / 8) * 256;
    const size_t    rr   = i % 8;
    std::memcpy(out, pair + rr * 16, 16);
    std::memcpy(out + 16, pair + (8 + rr) * 16, 16);
}

static int repack_q8_0_to_q8_0_32_bl_ref(ggml_tensor *              t,
                                         int                        interleave_block,
                                         const void * GGML_RESTRICT data,
                                         size_t                     data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(interleave_block == 32);  // unused

    constexpr int nrows_interleaved = 32;

    block_q8_0x32 *    dst = (block_q8_0x32 *) t->data;
    const block_q8_0 * src = (const block_q8_0 *) data;
    block_q8_0         dst_tmp[32];
    int                nrow    = ggml_nrows(t);
    int                nblocks = t->ne[0] / QK8_0;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q8_0));

    if (t->ne[0] % QK8_0 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        int64_t nrows_real = std::min((int64_t) nrow - b, (int64_t) nrows_interleaved);
        for (int64_t x = 0; x < nblocks; x++) {
            int i = 0;
            for (; i < nrows_real; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            for (; i < nrows_interleaved; i++) {
                memset(&dst_tmp[i], 0, sizeof(block_q8_0));
            }
            *dst++ = make_block_q8_0x32(dst_tmp, interleave_block);
        }
        src += nrows_real * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

static int repack_q6_k_to_q8_0_32_bl_ref(ggml_tensor *              t,
                                         int                        interleave_block,
                                         const void * GGML_RESTRICT data,
                                         size_t                     data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q6_K);
    GGML_ASSERT(interleave_block == 32);
    GGML_ASSERT(QK_K / QK4_1 == 8);

    constexpr int nrows_interleaved = 32;

    block_q8_0x32 *    dst = (block_q8_0x32 *) t->data;
    const block_q6_K * src = (const block_q6_K *) data;
    block_q8_0         dst_tmp[32];
    int8_t             aux8[QK4_1];
    int                nrow    = ggml_nrows(t);
    int                nblocks = t->ne[0] / QK_K;

    if (t->ne[0] % QK_K != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        int64_t nrow_real = std::min((int64_t) nrow - b, (int64_t) nrows_interleaved);
        for (int64_t x = 0; x < nblocks; x++) {
            for (int bi = 0; bi < 8; bi++) {
                int i = 0;
                for (; i < nrow_real; i++) {
                    const uint8_t * q4     = src[x + i * nblocks].ql;
                    const uint8_t * qh     = src[x + i * nblocks].qh;
                    const int8_t *  scales = src[x + i * nblocks].scales;
                    float           d      = GGML_FP16_TO_FP32(src[x + i * nblocks].d);

                    q4 += 64 * (bi / 4);
                    qh += 32 * (bi / 4);
                    int8_t * GGML_RESTRICT a = aux8;

                    int8_t bi_idx = bi % 4;

                    if (bi_idx == 0) {
                        for (int l = 0; l < 32; ++l) {
                            a[l] = (int8_t) ((q4[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        }
                    } else if (bi_idx == 1) {
                        for (int l = 0; l < 32; ++l) {
                            a[l] = (int8_t) ((q4[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        }
                    } else if (bi_idx == 2) {
                        for (int l = 0; l < 32; ++l) {
                            a[l] = (int8_t) ((q4[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        }
                    } else if (bi_idx == 3) {
                        for (int l = 0; l < 32; ++l) {
                            a[l] = (int8_t) ((q4[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        }
                    }
                    a = aux8;

                    float a_max_abs = 0.0f;
                    float scale_0   = scales[bi * 2 + 0] * d;
                    float scale_1   = scales[bi * 2 + 1] * d;
                    for (int l = 0; l < 16; ++l) {
                        a_max_abs = std::max(a_max_abs, std::abs(a[l] * scale_0));
                    }

                    for (int l = 16; l < 32; ++l) {
                        a_max_abs = std::max(a_max_abs, std::abs(a[l] * scale_1));
                    }

                    float reflect_scale   = a_max_abs / ((1 << 7) - 1);
                    // flagos: zero guard; a block of zeros (e.g. unused vocabulary rows) divided by 0, and its NaN
                    // quants were cast to int8 (UB)
                    float reflect_scale_0 = reflect_scale ? scale_0 / reflect_scale : 0.0f;
                    float reflect_scale_1 = reflect_scale ? scale_1 / reflect_scale : 0.0f;

                    for (int l = 0; l < 16; ++l) {
                        float a_temp = std::clamp(std::nearbyintf(a[l] * reflect_scale_0), -128.0f, 127.0f);
                        a[l]         = (int8_t) (a_temp);
                    }

                    for (int l = 16; l < 32; ++l) {
                        float a_temp = std::clamp(std::nearbyintf(a[l] * reflect_scale_1), -128.0f, 127.0f);
                        a[l]         = (int8_t) (a_temp);
                    }

                    dst_tmp[i].d = GGML_FP32_TO_FP16(reflect_scale);

                    memcpy(dst_tmp[i].qs, a, 32 * sizeof(int8_t));
                }

                for (; i < nrows_interleaved; i++) {
                    memset(&dst_tmp[i], 0, sizeof(block_q8_0));
                }

                *dst++ = make_block_q8_0x32(dst_tmp, interleave_block);
            }
        }
        src += nrow_real * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

//
// copied: scalar references (ime2_kernels.cpp, rvv_kernels.cpp)
//

template <size_t MB_ROWS, size_t NB_COLS>
void gemm_kernel_i8i4_hp_mrow_ref(size_t          blk_len,
                                  const uint8_t * quant_a_ptr,
                                  const uint8_t * quant_b_data,
                                  const uint8_t * quant_b_zp,
                                  float *         c_ptr,
                                  size_t          count_m,
                                  size_t          count_n,
                                  size_t          k_blks,
                                  size_t          ldc) {
    constexpr size_t k_subblks_per_superblk = 8;

    struct block_q4_0x32_layout {
        _Float16 d[NB_COLS];
        uint8_t  qs[16 * NB_COLS];
    };

    GGML_ASSERT(blk_len == 256);

    const size_t b_superblk_stride = sizeof(block_q4_0x32_layout) * k_subblks_per_superblk +
                                     (quant_b_zp ? NB_COLS * k_subblks_per_superblk * sizeof(uint8_t) : 0);
    const size_t b_tile_stride = k_blks * b_superblk_stride;

    const size_t a_nrow_block_stride = q8_hp_blk_size(blk_len, true, true) * MB_ROWS;
    const size_t a_subblk_stride     = q8_hp_blk_size(32, false, false) * MB_ROWS;

    float output[MB_ROWS * NB_COLS] = { 0 };
    for (size_t ni = 0; ni < count_n; ni += NB_COLS, c_ptr += NB_COLS) {
        size_t          nb_real     = std::min<size_t>(NB_COLS, count_n - ni);
        const uint8_t * b_tile_base = quant_b_data + (ni / NB_COLS) * b_tile_stride;
        int8_t *        a_data      = (int8_t *) quant_a_ptr;

        for (size_t mi = 0; mi < MB_ROWS; mi++) {
            for (size_t ci = 0; ci < NB_COLS; ci++) {
                output[ci + mi * NB_COLS] = 0.0f;
            }
        }

        for (size_t ki = 0; ki < k_blks; ki++, a_data += a_nrow_block_stride) {
            _Float16 output_f16[MB_ROWS * NB_COLS] = { 0 };

            const uint8_t *              b_superblk_ptr = b_tile_base + ki * b_superblk_stride;
            const block_q4_0x32_layout * b_blocks = reinterpret_cast<const block_q4_0x32_layout *>(b_superblk_ptr);
            const uint8_t *              b_zps =
                quant_b_zp ? b_superblk_ptr + sizeof(block_q4_0x32_layout) * k_subblks_per_superblk : nullptr;

            _Float16 * a_sum_row       = (_Float16 *) (a_data + a_subblk_stride * k_subblks_per_superblk);
            _Float16 * a_scale_avg_row = (_Float16 *) (a_data + a_nrow_block_stride - sizeof(_Float16) * MB_ROWS);
            _Float16   scale_factor    = a_scale_avg_row[0];

            for (size_t ksi = 0; ksi < k_subblks_per_superblk; ++ksi) {
                const _Float16 * a_scale_row = reinterpret_cast<const _Float16 *>(a_data + a_subblk_stride * ksi);
                int8_t *         a_subblk    = a_data + a_subblk_stride * ksi + MB_ROWS * sizeof(_Float16);
                const _Float16   a_scale     = a_scale_row[0];
                const block_q4_0x32_layout & b_block = b_blocks[ksi];

                for (size_t mi = 0; mi < MB_ROWS; mi++) {
                    for (size_t ci = 0; ci < NB_COLS; ci++) {
                        const uint8_t * b_qs    = b_block.qs + ci * 16;
                        _Float16        b_scale = b_block.d[ci] * a_scale;

                        int16_t acc = 0;
                        for (size_t bi = 0; bi < 16; bi++) {
                            uint8_t b  = b_qs[bi];
                            int8_t  b0 = static_cast<int8_t>(b & 0x0F);
                            int8_t  b1 = static_cast<int8_t>((b & 0xF0) >> 4);

                            acc += static_cast<int16_t>(a_subblk[mi * 32 + 2 * bi]) * static_cast<int16_t>(b0) +
                                   static_cast<int16_t>(a_subblk[mi * 32 + 2 * bi + 1]) * static_cast<int16_t>(b1);
                        }

                        const _Float16 scaled_acc = static_cast<_Float16>(acc) * b_scale;
                        output_f16[ci + mi * NB_COLS] += scaled_acc;
                    }
                }
            }

            for (size_t ksi = 0; ksi < k_subblks_per_superblk; ++ksi) {
                const _Float16 * a_scale_row = reinterpret_cast<const _Float16 *>(a_data + a_subblk_stride * ksi);
                const block_q4_0x32_layout & b_block  = b_blocks[ksi];
                const uint8_t *              b_zp_row = b_zps ? b_zps + ksi * NB_COLS : nullptr;
                const _Float16               a_scale  = a_scale_row[0];

                for (size_t mi = 0; mi < MB_ROWS; mi++) {
                    const _Float16 a_sum = a_sum_row[mi * k_subblks_per_superblk + ksi];
                    for (size_t ci = 0; ci < NB_COLS; ci++) {
                        _Float16 b_scale   = b_block.d[ci] * a_scale;
                        _Float16 a_sum_bzp = a_sum;
                        if (b_zp_row) {
                            a_sum_bzp = a_sum * static_cast<_Float16>(0.125f) * static_cast<_Float16>(b_zp_row[ci]);
                        }

                        const _Float16 scaled_acc = a_sum_bzp * b_scale;
                        output[ci + mi * NB_COLS] += scaled_acc * scale_factor;
                    }
                }
            }

            for (size_t mi = 0; mi < MB_ROWS; mi++) {
                for (size_t ci = 0; ci < NB_COLS; ci++) {
                    auto val = static_cast<float>(output_f16[ci + mi * NB_COLS]) * static_cast<float>(scale_factor);
                    output[ci + mi * NB_COLS] += val;
                }
            }
        }

        for (size_t mi = 0; mi < MB_ROWS; mi++) {
            for (size_t ci = 0; ci < nb_real; ci++) {
                c_ptr[mi * ldc + ci] = output[mi * NB_COLS + ci];
            }
        }
    }
}

template <size_t MB_ROWS>
void quantize_a_nrow_i8_hp_ref(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    constexpr size_t k_subblk_len = 32;
    const size_t     subblk_count = blk_len / k_subblk_len;

    GGML_ASSERT(blk_len == 256);

    float   scale_temp[8]       = { 0.0f };
    int64_t a_blk_stride        = q8_hp_blk_size(blk_len, true, true);
    int64_t a_nrow_block_stride = a_blk_stride * MB_ROWS;
    int64_t a_subblk_stride     = q8_hp_blk_size(k_subblk_len, false, false) * MB_ROWS;

    for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += a_nrow_block_stride) {
        _Float16 * a_sum_ptr = reinterpret_cast<_Float16 *>(quant_a_ptr + a_subblk_stride * subblk_count);

        float scale_avg = 0.0f;
        for (size_t kk = 0; kk < subblk_count; kk++) {
            float max_abs_a = 0.0f;
            for (size_t row = 0; row < MB_ROWS; row++) {
                for (size_t bk = 0; bk < k_subblk_len; bk++) {
                    max_abs_a = std::max(max_abs_a, std::abs(a_ptr[row * count_k + k + bk + kk * k_subblk_len]));
                }
            }
            scale_temp[kk] = max_abs_a / ((1 << 7) - 1);
            scale_avg += scale_temp[kk];
        }

        scale_avg /= subblk_count;
        float scale_factor = scale_avg ? 1.0f / scale_avg : 0.0f;  // flagos: zero guard from the RVV version

        _Float16 * scale_avg_ptr =
            reinterpret_cast<_Float16 *>(quant_a_ptr + a_nrow_block_stride - sizeof(_Float16) * MB_ROWS);
        scale_avg_ptr[0] = static_cast<_Float16>(scale_avg);

        for (size_t kk = 0; kk < subblk_count; kk++) {
            uint8_t *  a_subblk_base = quant_a_ptr + kk * a_subblk_stride;
            _Float16 * scale_a_ptr   = reinterpret_cast<_Float16 *>(a_subblk_base);
            int8_t *   quant_a_blk   = reinterpret_cast<int8_t *>(a_subblk_base + sizeof(_Float16) * MB_ROWS);

            scale_a_ptr[0] = static_cast<_Float16>(scale_temp[kk] * scale_factor);

            const float rep_scale_a = scale_temp[kk] ? 1.0f / scale_temp[kk] : 0.0f;  // flagos: zero guard

            for (size_t row = 0; row < MB_ROWS; row++) {
                int16_t a_sum = 0;
                for (size_t bk = 0; bk < k_subblk_len; bk++) {
                    const int8_t quantized = static_cast<int8_t>(
                        std::clamp(std::nearbyintf(a_ptr[row * count_k + k + bk + kk * k_subblk_len] * rep_scale_a),
                                   -128.0f, 127.0f));
                    quant_a_blk[row * k_subblk_len + bk] = quantized;
                    a_sum += quantized;
                }
                a_sum_ptr[row * subblk_count + kk] = static_cast<_Float16>(-a_sum) * static_cast<_Float16>(8.0f);
            }
        }
    }
}

template <size_t MB_ROWS>
void quantize_a_nrow_i8_ref(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    static_assert(MB_ROWS == 1 || MB_ROWS == 4, "MB_ROWS must be 1 or 4");
    const size_t  hdr_size = MB_ROWS == 4 ? q8_m4al_hdr_size : sizeof(float) * MB_ROWS + sizeof(int16_t) * MB_ROWS;
    const int64_t a_nrow_block_stride =
        MB_ROWS == 4 ? (int64_t) q8_m4al_blk_size : (int64_t) (q8_blk_size(blk_len, true) * MB_ROWS);
    for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += a_nrow_block_stride) {
        if constexpr (MB_ROWS == 4) {
            std::memset(quant_a_ptr + sizeof(float) * 4 + sizeof(int16_t) * 4, 0,
                        q8_m4al_hdr_size - sizeof(float) * 4 - sizeof(int16_t) * 4);
        }
        uint8_t * scale_a_ptr = quant_a_ptr;
        int16_t * a_sum_ptr   = reinterpret_cast<int16_t *>(quant_a_ptr + sizeof(float) * MB_ROWS);
        int8_t *  quant_a_blk = reinterpret_cast<int8_t *>(quant_a_ptr + hdr_size);

        for (size_t row = 0; row < MB_ROWS; row++) {
            float max_abs_a = 0.0f;
            for (size_t bk = 0; bk < blk_len; bk++) {
                max_abs_a = std::max(max_abs_a, std::abs(a_ptr[row * count_k + k + bk]));
            }

            float rep_scale_a = max_abs_a ? ((1 << 7) - 1) / max_abs_a : 0.0f;  // flagos: zero guard from the RVV version
            const float scale_a = rep_scale_a ? 1 / rep_scale_a : 0.0f;        // flagos: zero guard; memcpy, as 1-row
            std::memcpy(scale_a_ptr + row * sizeof(float), &scale_a, sizeof(float));  // blocks (38 bytes) are unaligned

            int16_t a_sum = 0;
            for (size_t bk = 0; bk < blk_len; bk++) {
                const int8_t quantized = static_cast<int8_t>(
                    std::clamp(std::nearbyintf(a_ptr[row * count_k + k + bk] * rep_scale_a), -128.0f, 127.0f));
                quant_a_blk[row * blk_len + bk] = quantized;
                a_sum += quantized;
            }
            a_sum_ptr[row] = -a_sum;
        }
    }
}

template <size_t MB_ROWS, size_t NB_COLS>
void gemm_kernel_i8i8_mrow_ref(size_t          blk_len,
                               const uint8_t * quant_a_ptr,
                               const uint8_t * quant_b_data,
                               const uint8_t * quant_b_zp,
                               float *         c_ptr,
                               size_t          count_m,
                               size_t          count_n,
                               size_t          k_blks,
                               size_t          ldc) {
    GGML_UNUSED(quant_b_zp);
    GGML_UNUSED(count_m);
    static_assert(MB_ROWS == 1 || MB_ROWS == 4, "MB_ROWS must be 1 or 4");
    static_assert(NB_COLS == 32, "NB_COLS must be 32");
    const size_t  hdr_size            = MB_ROWS == 4 ? q8_m4al_hdr_size : sizeof(float) * MB_ROWS + sizeof(int16_t) * MB_ROWS;
    const int64_t b_blk_stride        = (sizeof(ggml_fp16_t) + blk_len);
    const int64_t b_stride            = k_blks * b_blk_stride;
    const int64_t a_nrow_block_stride =
        MB_ROWS == 4 ? (int64_t) q8_m4al_blk_size : (int64_t) (q8_blk_size(blk_len, true) * MB_ROWS);
    const int64_t b_ncol_block_stride = b_blk_stride * NB_COLS;

    float output[MB_ROWS * NB_COLS] = { 0 };

    for (size_t ni = 0; ni < count_n; ni += NB_COLS, c_ptr += NB_COLS) {
        size_t          nb_real = std::min<size_t>(NB_COLS, count_n - ni);
        const uint8_t * b_data  = quant_b_data + ni * b_stride + NB_COLS * sizeof(ggml_fp16_t);
        const int8_t *  a_data  = reinterpret_cast<const int8_t *>(quant_a_ptr + hdr_size);

        for (size_t mi = 0; mi < MB_ROWS; mi++) {
            for (size_t ci = 0; ci < NB_COLS; ci++) {
                output[ci + mi * NB_COLS] = 0;
            }
        }

        for (size_t ki = 0; ki < k_blks; ki++, a_data += a_nrow_block_stride, b_data += b_ncol_block_stride) {
            const ggml_fp16_t * b_scale_fp16 =
                reinterpret_cast<const ggml_fp16_t *>(b_data - NB_COLS * sizeof(ggml_fp16_t));
            const uint8_t * a_scale_row = reinterpret_cast<const uint8_t *>(a_data) - hdr_size;

            int8_t b_rows[NB_COLS][QK8_0];
            for (size_t ci = 0; ci < NB_COLS; ci++) {
                read_q8_0x32_row(b_data, ci, b_rows[ci]);
            }

            for (size_t mi = 0; mi < MB_ROWS; mi++) {
                float a_scale;  // flagos: memcpy, as 1-row blocks (38 bytes) are unaligned
                std::memcpy(&a_scale, a_scale_row + mi * sizeof(float), sizeof(float));
                for (size_t ci = 0; ci < NB_COLS; ci++) {
                    float   b_scale = ggml_fp16_to_fp32(b_scale_fp16[ci]);
                    int32_t acc     = 0;
                    for (size_t bi = 0; bi < blk_len; bi++) {
                        int8_t a0 = a_data[mi * blk_len + bi];
                        int8_t b0 = b_rows[ci][bi];
                        acc += static_cast<int32_t>(a0) * static_cast<int32_t>(b0);
                    }
                    output[ci + mi * NB_COLS] += static_cast<float>(acc) * a_scale * b_scale;
                }
            }
        }

        for (size_t mi = 0; mi < MB_ROWS; mi++) {
            for (size_t ci = 0; ci < nb_real; ci++) {
                c_ptr[mi * ldc + ci] = output[mi * NB_COLS + ci];
            }
        }
    }
}

//
// flagos: scalar references of the q4_0s layout's packs and kernels (the fork's RVV and IME code below)
//

// as quantize_a_i8_r8_hp: 8 rows (row stride count_k) per 256 values into q8_hp_m8_blk_size bytes. Per 32-value
// subblock kk one scale for the 8 rows (their largest magnitude / 127), the subblock's int8 values of row r split into
// a lane of low nibbles at kk * 256 + r * 16 and one of high nibbles 128 bytes on (byte j: values 2j and 2j + 1, the
// even one low); then the 8 fp16 scales (scale / average) at 2048 and the fp16 average after them. No sums
static void quantize_a_r8_hp_ref(const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    constexpr size_t k_subblk_len  = 32;
    constexpr size_t subblk_count  = q4_0_k_block / k_subblk_len;
    constexpr size_t a_scale_off   = 8 * 8 * k_subblk_len;

    for (size_t k = 0; k < count_k; k += q4_0_k_block, quant_a_ptr += q8_hp_m8_blk_size) {
        float scale_temp[subblk_count];
        float scale_avg = 0.0f;
        for (size_t kk = 0; kk < subblk_count; kk++) {
            float max_abs_a = 0.0f;
            for (size_t r = 0; r < 8; r++) {
                for (size_t i = 0; i < k_subblk_len; i++) {
                    max_abs_a = std::max(max_abs_a, std::abs(a_ptr[r * count_k + k + kk * k_subblk_len + i]));
                }
            }
            scale_temp[kk] = max_abs_a / ((1 << 7) - 1);
            scale_avg += scale_temp[kk];
        }
        scale_avg /= subblk_count;
        const float scale_factor = scale_avg ? 1.0f / scale_avg : 0.0f;
        _Float16    scale[subblk_count + 1];
        scale[subblk_count] = static_cast<_Float16>(scale_avg);

        for (size_t kk = 0; kk < subblk_count; kk++) {
            const float rep_scale_a = scale_temp[kk] ? 1.0f / scale_temp[kk] : 0.0f;
            scale[kk]               = static_cast<_Float16>(scale_temp[kk] * scale_factor);
            uint8_t * lo            = quant_a_ptr + kk * 256;
            uint8_t * hi            = lo + 128;
            for (size_t r = 0; r < 8; r++) {
                const float * a = a_ptr + r * count_k + k + kk * k_subblk_len;
                uint8_t       q[k_subblk_len];
                for (size_t i = 0; i < k_subblk_len; i++) {
                    q[i] = (uint8_t) (int8_t) std::clamp(std::nearbyintf(a[i] * rep_scale_a), -128.0f, 127.0f);
                }
                for (size_t j = 0; j < k_subblk_len / 2; j++) {
                    lo[r * 16 + j] = (uint8_t) ((q[2 * j] & 0x0F) | ((q[2 * j + 1] & 0x0F) << 4));
                    hi[r * 16 + j] = (uint8_t) ((q[2 * j] >> 4) | (q[2 * j + 1] & 0xF0));
                }
            }
        }
        std::memcpy(quant_a_ptr + a_scale_off, scale, sizeof(scale));
    }
}

// as quantize_a_i8_r4_hp_al at VLEN 1024: 4 rows per 256 values into q8_hp_m4al_blk_size bytes. Per subblock kk the
// 4 rows' int8 values at kk * 128 + r * 32 and one fp16 scale for the 4 at 1024 + kk * 8 (scale / average); the
// sums fp16(-sum(qa)) * 8 at 1088, [row][subblock] (the signed kernels do not read them); the fp16 average at
// 1152. The other bytes are not written
static void quantize_a_r4_hp_al_ref(const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    constexpr size_t k_subblk_len  = 32;
    constexpr size_t subblk_count  = q4_0_k_block / k_subblk_len;
    constexpr size_t data_bytes    = subblk_count * 4 * k_subblk_len;
    constexpr size_t old_stride    = q8_hp_blk_size(q4_0_k_block, true, true) * 4;
    constexpr size_t old_subblk    = q8_hp_blk_size(k_subblk_len, false, false) * 4;

    for (size_t k = 0; k < count_k; k += q4_0_k_block, quant_a_ptr += q8_hp_m4al_blk_size) {
        float scale_temp[subblk_count];
        float scale_avg = 0.0f;
        for (size_t kk = 0; kk < subblk_count; kk++) {
            float max_abs_a = 0.0f;
            for (size_t r = 0; r < 4; r++) {
                for (size_t i = 0; i < k_subblk_len; i++) {
                    max_abs_a = std::max(max_abs_a, std::abs(a_ptr[r * count_k + k + kk * k_subblk_len + i]));
                }
            }
            scale_temp[kk] = max_abs_a / ((1 << 7) - 1);
            scale_avg += scale_temp[kk];
        }
        scale_avg /= subblk_count;
        const float    scale_factor = scale_avg ? 1.0f / scale_avg : 0.0f;
        const _Float16 avg          = static_cast<_Float16>(scale_avg);
        std::memcpy(quant_a_ptr + old_stride - sizeof(_Float16) * 4, &avg, sizeof(avg));

        for (size_t kk = 0; kk < subblk_count; kk++) {
            const float    rep_scale_a = scale_temp[kk] ? 1.0f / scale_temp[kk] : 0.0f;
            const _Float16 scale       = static_cast<_Float16>(scale_temp[kk] * scale_factor);
            std::memcpy(quant_a_ptr + data_bytes + kk * 8, &scale, sizeof(scale));
            int8_t * quant_a_blk = reinterpret_cast<int8_t *>(quant_a_ptr + kk * 4 * k_subblk_len);
            for (size_t r = 0; r < 4; r++) {
                int16_t a_sum = 0;
                for (size_t i = 0; i < k_subblk_len; i++) {
                    const int8_t quantized = static_cast<int8_t>(std::clamp(
                        std::nearbyintf(a_ptr[r * count_k + k + kk * k_subblk_len + i] * rep_scale_a), -128.0f, 127.0f));
                    quant_a_blk[r * k_subblk_len + i] = quantized;
                    a_sum += quantized;
                }
                const _Float16 sum = static_cast<_Float16>(-a_sum) * static_cast<_Float16>(8.0f);
                std::memcpy(quant_a_ptr + subblk_count * old_subblk + (r * subblk_count + kk) * sizeof(_Float16), &sum,
                            sizeof(sum));
            }
        }
    }
}

// the arithmetic of gemm_kernel_i8i4_hp_al_m8, _m4 and _m1 on a group of ROWS (8, 4, 1) rows in its pack, as
// gemm_kernel_i8i4_hp_mrow_ref models the unsigned kernels: per 256 values and 32 columns, each 32-value subblock's
// exact integer dot of the int8 activations and the signed nibbles (stored n = q ^ 8, so (n ^ 8) - 8 = q - 8) times the
// fp16 product of the column's d and the subblock's activation scale, summed in fp16, then times the pack's fp16
// average into fp32. No sum(a) term: the nibbles carry the - 8. count_n is a multiple of row_tile
template <size_t ROWS>
static void gemm_kernel_i8i4_hp_al_ref(const uint8_t * quant_a_ptr, const uint8_t * quant_b_data, float * c_ptr,
                                       size_t count_n, size_t k_blks, size_t ldc) {
    static_assert(ROWS == 8 || ROWS == 4 || ROWS == 1, "a q4_0s group has 8, 4 or 1 rows");
    constexpr size_t NB_COLS      = row_tile;
    constexpr size_t subblk_count = q4_0_k_block / 32;
    constexpr size_t a_blk_stride = q4_0s_group_blk_bytes(ROWS);
    // the int8 activation j of row r in subblock kk, its subblock's scale and the block's average, from the pack
    const auto act = [](const uint8_t * a, size_t kk, size_t r, size_t j) -> int {
        if constexpr (ROWS == 8) {
            const uint8_t lo = a[kk * 256 + r * 16 + j / 2];
            const uint8_t hi = a[kk * 256 + 128 + r * 16 + j / 2];
            const int     l  = j % 2 == 0 ? lo & 0x0F : lo >> 4;
            const int     h  = j % 2 == 0 ? hi & 0x0F : hi >> 4;
            return (int8_t) (uint8_t) ((h << 4) | l);
        } else if constexpr (ROWS == 4) {
            return (int8_t) a[kk * 128 + r * 32 + j];
        } else {
            return (int8_t) a[kk * 34 + 2 + j];
        }
    };
    const auto f16_at = [](const uint8_t * p) {
        _Float16 v;
        std::memcpy(&v, p, sizeof(v));
        return v;
    };
    const auto scale_of = [&](const uint8_t * a, size_t kk) {
        return f16_at(a + (ROWS == 8 ? 2048 + kk * 2 : ROWS == 4 ? 1024 + kk * 8 : kk * 34));
    };
    const auto avg_of = [&](const uint8_t * a) { return f16_at(a + (ROWS == 8 ? 2048 + 16 : ROWS == 4 ? 1152 : 288)); };

    for (size_t ni = 0; ni < count_n; ni += NB_COLS) {
        const auto * b_tile = reinterpret_cast<const block_q4_0x32x256 *>(quant_b_data) + (ni / NB_COLS) * k_blks;
        float        output[ROWS][NB_COLS] = {};
        for (size_t ki = 0; ki < k_blks; ki++) {
            const uint8_t * a                           = quant_a_ptr + ki * a_blk_stride;
            _Float16        output_f16[ROWS][NB_COLS]   = {};
            for (size_t kk = 0; kk < subblk_count; kk++) {
                const block_q4_0x32 & b_block = b_tile[ki].blocks[kk];
                const _Float16        a_scale = scale_of(a, kk);
                for (size_t r = 0; r < ROWS; r++) {
                    for (size_t ci = 0; ci < NB_COLS; ci++) {
                        const uint8_t * b_qs    = b_block.qs + ci * 16;
                        _Float16        b_scale = f16_at(reinterpret_cast<const uint8_t *>(&b_block.d[ci])) * a_scale;
                        int32_t         acc     = 0;
                        for (size_t bi = 0; bi < 16; bi++) {
                            const int b0 = ((b_qs[bi] & 0x0F) ^ 8) - 8;
                            const int b1 = ((b_qs[bi] >> 4) ^ 8) - 8;
                            acc += act(a, kk, r, 2 * bi) * b0 + act(a, kk, r, 2 * bi + 1) * b1;
                        }
                        output_f16[r][ci] += static_cast<_Float16>(acc) * b_scale;
                    }
                }
            }
            const float avg = (float) avg_of(a);
            for (size_t r = 0; r < ROWS; r++) {
                for (size_t ci = 0; ci < NB_COLS; ci++) {
                    output[r][ci] += static_cast<float>(output_f16[r][ci]) * avg;
                }
            }
        }
        for (size_t r = 0; r < ROWS; r++) {
            for (size_t ci = 0; ci < NB_COLS; ci++) {
                c_ptr[r * ldc + ni + ci] = output[r][ci];
            }
        }
    }
}

#if defined(GGML_FLAGOS_SPACEMIT_IME2)

//
// copied: IME2 kernels (ime2_kernels.cpp) and RVV helpers (rvv_kernels.cpp); they need VLEN 1024 (the A100 cores)
//

namespace {  // upstream declares these in ime_kernels.h and rvv_kernels.h; here they are local to this file

void gemm_kernel_i8i4_hp_m1(size_t          blk_len,
                            const uint8_t * quant_a_ptr,
                            const uint8_t * quant_b_data,
                            const uint8_t * quant_b_zp,
                            float *         c_ptr,
                            size_t          count_m,
                            size_t          count_n,
                            size_t          k_blks,
                            size_t          ldc) {
    constexpr size_t NB_COLS                = 32;
    constexpr size_t k_subblks_per_superblk = 8;

    struct block_q4_0x32_layout {
        _Float16 d[NB_COLS];
        uint8_t  qs[16 * NB_COLS];
    };

    GGML_ASSERT(blk_len == 256);

    const size_t b_superblk_stride = sizeof(block_q4_0x32_layout) * k_subblks_per_superblk +
                                     (quant_b_zp ? NB_COLS * k_subblks_per_superblk * sizeof(uint8_t) : 0);
    const size_t b_tile_stride = k_blks * b_superblk_stride;

    if (quant_b_zp == NULL) {
        for (size_t ni = 0; ni < count_n; ni += 32) {
            const size_t nb_real = std::min<size_t>(NB_COLS, count_n - ni);
            uint8_t *    b_data  = (uint8_t *) quant_b_data + (ni / NB_COLS) * b_tile_stride;
            int8_t *     a_data  = (int8_t *) quant_a_ptr;
            float *      dst_c   = c_ptr + ni;

            asm volatile(
                "vsetvli        t0, x0, e16, m1         \n\t"
                "vxor.vv        v31, v31, v31           \n\t"  // init acc to zero
                "mv             t4, %[BK]               \n\t"
                "li             t0, 0x4c00              \n\t"  // 16 in fp16
                "fmv.h.x        fa0, t0                 \n\t"

                ".align 4                               \n\t"
                "BLK_LOOP%=:                            \n\t"
                "li             t5, 8                   \n\t"
                "addi           t6, %[A], 288           \n\t"  // point to blk scale
                "flh            ft1, (t6)               \n\t"
                "addi           t6, %[A], 272           \n\t"  // point to asum

                // init the acc fp16
                "vsetvli        t0, x0, e16, m1         \n\t"
                "vxor.vv        v16, v18, v18           \n\t"
                "vxor.vv        v17, v18, v18           \n\t"
                "vxor.vv        v18, v18, v18           \n\t"
                "vxor.vv        v19, v18, v18           \n\t"

                "INNER_BLK_LOOP%=:                      \n\t"
                // load a sum and scale
                "flh            fa1, (t6)               \n\t"
                "addi           t6, t6, 2               \n\t"
                "flh            ft0, (%[A])             \n\t"
                "addi           %[A], %[A], 2           \n\t"
                // load A
                "vsetvli        t0, x0, e8, mf4         \n\t"
                "vle8.v         v3, (%[A])              \n\t"  // 1x32@i8
                "addi           %[A], %[A], 32          \n\t"

                // load scale B and B
                "vsetvli        t0, x0, e16, mf2        \n\t"
                "vle16.v        v8, (%[B])              \n\t"  // b_scale fp16
                "addi           %[B], %[B], 64          \n\t"
                "vl4r.v         v4, (%[B])              \n\t"  // 32*32@i4
                "addi           %[B], %[B], 512         \n\t"
                "vfmul.vf       v8, v8, ft0             \n\t"  // scale b * scale a
                "vfmul.vf       v9, v8, fa0             \n\t"
                "vfmul.vf       v10, v8, fa1            \n\t"  // scale b * scale a * asm
                "vfwmacc.vf     v31, ft1, v10           \n\t"  // asum * scale a * scale b * blk scale

                "vsetvli        t0, x0, e8, m1          \n\t"
                "vpack.vv       v0, v8, v9, 3           \n\t"
                "vsrl.vi        v28, v3, 4              \n\t"

                "vsetvli        t0, x0, e16, m1         \n\t"
                "vnpack4.vv     v2, v3, v3, 3           \n\t"  // lo4 of A
                "vnpack4.vv     v3, v28, v28, 3         \n\t"  // hi4 of A

                // i4 * i4 vmadot
                "vsetvli        t0, x0, e16, m1         \n\t"
                "vmadotsu.hp    v16, v3, v4, v0, 4, i4  \n\t"  // high 4
                "vmadotsu.hp    v17, v3, v5, v0, 5, i4  \n\t"
                "vmadotsu.hp    v18, v3, v6, v0, 6, i4  \n\t"
                "vmadotsu.hp    v19, v3, v7, v0, 7, i4  \n\t"
                "vmadotu.hp     v16, v2, v4, v0, 0, i4  \n\t"  // low 4
                "vmadotu.hp     v17, v2, v5, v0, 1, i4  \n\t"
                "vmadotu.hp     v18, v2, v6, v0, 2, i4  \n\t"
                "vmadotu.hp     v19, v2, v7, v0, 3, i4  \n\t"

                "addi           t5, t5, -1              \n\t"
                "bgtz           t5, INNER_BLK_LOOP%=    \n\t"

                "vpack.vv       v8, v16, v17, 1         \n\t"
                "vpack.vv       v12, v18, v19, 1        \n\t"
                "vpack.vv       v20, v8, v12, 2         \n\t"

                "vsetvli        t0, x0, e16, mf2        \n\t"
                "addi           t4, t4, -1              \n\t"
                "vfwmacc.vf     v31, ft1, v20           \n\t"
                //"vsetvli        t0, x0, e32, m1         \n\t"
                //"vfmul.vf       v31, v31, ft1           \n\t"  // blk scale

                // update A ptr
                "addi           %[A], t6, 2             \n\t"

                "bgtz           t4, BLK_LOOP%=          \n\t"

                // save
                "vsetvli        t0, %[NBLKS], e32, m1   \n\t"
                "vse32.v        v31, (%[DST])           \n\t"
                : [A] "+r"(a_data), [B] "+r"(b_data)
                : [DST] "r"(dst_c), [BK] "r"(k_blks), [NBLKS] "r"(nb_real)
                : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9",
                  "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
                  "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "fa0", "fa1", "ft0", "ft1", "memory");
        }
    } else {
        // TODO: support quant_b_zp for i8i4 hp kernel
        GGML_ABORT("gemm_kernel_i8i4_hp_m1 with quant_b_zp is not supported yet");
    }
}

void gemm_kernel_i8i4_hp_m4(size_t          blk_len,
                            const uint8_t * quant_a_ptr,
                            const uint8_t * quant_b_data,
                            const uint8_t * quant_b_zp,
                            float *         c_ptr,
                            size_t          count_m,
                            size_t          count_n,
                            size_t          k_blks,
                            size_t          ldc) {
    constexpr size_t NB_COLS                = 32;
    constexpr size_t K_SUBBLKS_PER_SUPERBLK = 8;
    constexpr size_t K_SUBBLK_LEN           = 32;

    struct block_q4_0x32_layout {
        _Float16 d[NB_COLS];
        uint8_t  qs[16 * NB_COLS];
    };

    GGML_ASSERT(blk_len == 256);
    GGML_ASSERT(count_m >= 4);

    // Contract:
    // - computes a 4-row x 32-col tile per inner invocation
    // - A is q8 HP packed in m4 layout, one logical K256 block at a time
    // - B is q4 HP packed in N32 tiles, optionally with a separate zp area
    // - tail-N is currently not handled here; the caller must provide full N32 tiles

    const size_t b_superblk_stride = sizeof(block_q4_0x32_layout) * K_SUBBLKS_PER_SUPERBLK +
                                     (quant_b_zp ? NB_COLS * K_SUBBLKS_PER_SUPERBLK * sizeof(uint8_t) : 0);
    const size_t b_tile_stride       = k_blks * b_superblk_stride;
    const size_t a_nrow_block_stride = q8_hp_blk_size(blk_len, true, true) * 4;
    const size_t a_subblk_stride     = q8_hp_blk_size(K_SUBBLK_LEN, false, false) * 4;

    if (quant_b_zp != nullptr) {
        for (size_t ni = 0; ni < count_n; ni += NB_COLS) {
            const size_t nb_real = std::min<size_t>(NB_COLS, count_n - ni);

            uint8_t * b_tile_base = (uint8_t *) quant_b_data + (ni / NB_COLS) * b_tile_stride;
            uint8_t * a_block     = (uint8_t *) quant_a_ptr;
            float *   dst_c       = c_ptr + ni;

            // Data layout summary for the with-zp path.
            //
            // A: M4 x K256 q8 HP block
            //   - split into 8 x K32 subblocks
            //   - each K32 subblock is 136B:
            //       8B   = 4 x fp16 row scales
            //       128B = 4 x int8[32] row payloads
            //   - trailer after 8 subblocks is 72B:
            //       4 rows x fp16[8] a_sum values, indexed as [row][ksi]
            //       4 rows x fp16 scale_avg tail
            //
            // B: N32 x K256 q4 HP block with explicit zp area
            //   - each K32 subblock is 576B:
            //       64B  = fp16 scale[32]
            //       512B = packed q4 payload for 32 columns x 32 k-elements
            //   - zp is stored separately, not interleaved with the 576B payload block
            //   - one K256 superblock is laid out as:
            //       8 x (scale + qs) blocks = 4608B
            //       8 x zp[32]              =  256B
            //
            // C: 4 rows x 32 fp32 outputs
            //
            // ASM pointer convention:
            //   - t6: current A K32 subblock base
            //   - t2: current A a_sum base for this ksi
            //         row1/row2/row3 are at +16/+32/+48 bytes
            //   - s5: current B (scale + qs) K32 subblock base
            //   - s6: current B zp[32] base for this ksi
            //
            // Loop progression:
            //   - per ksi: A += 136, a_sum += 2, B_data += 576, B_zp += 32
            //   - per ki : skip the 72B A trailer and advance B to the next 4864B superblock

            const _Float16 hp_scale_16   = (_Float16) 16.0f;
            const _Float16 hp_scale_1    = (_Float16) 1.0f;
            const _Float16 hp_scale_0125 = (_Float16) 0.125f;

            // VPR grouping used below:
            // - v4-v7   : B q4 payload for N32 split as 4 x N8 groups
            // - v8/v10  : zp u8 / widened fp16
            // - v12     : B fp16 scale[32]
            // - v14-v15 : packed (Bscale * Ascale) for rows [0,1] / [2,3]
            // - v16-v19 : temporary per-row scaled B scales
            // - v28-v31 : final fp32 accumulators for rows 0..3

            asm volatile(
                "mv             t5, %[BK]                 \n\t"
                "mv             t6, %[A]                  \n\t"
                "mv             s5, %[B]                  \n\t"
                "vsetvli        t0, x0, e32, m1           \n\t"
                "vxor.vv        v28, v28, v28             \n\t"
                "vxor.vv        v29, v29, v29             \n\t"
                "vxor.vv        v30, v30, v30             \n\t"
                "vxor.vv        v31, v31, v31             \n\t"
                "li             t4, 8                     \n\t"
                "li             t1, 4608                  \n\t"
                "addi           t2, t6, 1088              \n\t"  // 8 * 136B A K32 subblocks, a_sum trailer starts here
                "add            s6, s5, t1                \n\t"  // 8 * 576B B(scale+qs), zp area starts here

                ".align 4                                 \n\t"
                "_BLK_LPST%=:                             \n\t"
                "flh            fa1, 64(t2)               \n\t"  // a_scale_avg_row[0]
                "vsetvli        t0, x0, e32, m1           \n\t"
                "vxor.vv        v18, v30, v30             \n\t"
                "vxor.vv        v19, v31, v31             \n\t"
                "vxor.vv        v20, v30, v30             \n\t"
                "vxor.vv        v21, v31, v31             \n\t"
                "_KsubBLK_LPST%=:                         \n\t"
                // load first subblock scales for 4 rows
                "flh            fa0,   0(t6)              \n\t"  // ascale_fp16

                // load B fp16 scales[32]
                "vsetvli        t0, x0, e16, mf2          \n\t"
                "vle16.v        v12, (s5)                 \n\t"

                // load Bzp[32] for the current ksi from the dedicated zp area
                "vsetvli        t0, x0, e8, mf4           \n\t"
                "vle8.v         v8, (s6)                  \n\t"

                "fmul.h         fa2, fa0, %[HP16]         \n\t"
                "vfwcvt.f.xu.v  v10, v8                   \n\t"  // uint8 -> fp16

                "vsetvli        t0, x0, e16, mf2          \n\t"
                "vfmul.vf       v16, v12, fa0             \n\t"  // row0: Bscale * Ascale
                "vfmul.vf       v17, v12, fa2             \n\t"

                // load a_sum[row][ksi] from the trailer; t2 points to row0[ksi]
                "flh            ft1, 0(t2)                \n\t"
                "flh            ft2, 16(t2)               \n\t"
                "flh            ft3, 32(t2)               \n\t"
                "flh            ft4, 48(t2)               \n\t"

                "fmul.h         ft1, ft1, %[HP0125]       \n\t"
                "fmul.h         ft2, ft2, %[HP0125]       \n\t"
                "fmul.h         ft3, ft3, %[HP0125]       \n\t"
                "fmul.h         ft4, ft4, %[HP0125]       \n\t"

                // load A payload from current K32 subblock and B q4 payload from current 576B block
                "addi           t3, t6, 8                 \n\t"
                "vsetvli        t0, x0, e8, m1            \n\t"
                "vl1r.v         v0, (t3)                  \n\t"  //A
                "addi           t3, s5, 64                \n\t"
                "vl4r.v         v4, (t3)                  \n\t"  //B

                "vsetvli        t0, x0, e8, m1            \n\t"
                "vsrl.vi        v1, v0, 4                 \n\t"
                "vnpack4.vv     v12, v0, v1, 3            \n\t"
                "vpack.vv       v0, v17, v16, 3           \n\t"
                "vupack.vv      v2, v12, v12, 2           \n\t"

                "vsetvli        t0, x0, e16, mf2          \n\t"  // mf2 -> mf2
                "vfmul.vv       v10, v10, v16             \n\t"  // zp * ascale * bscale; fp16*fp16

                "vsetvli        t0, x0, e16, mf2          \n\t"  // mf2 -> m1
                "vfmul.vf       v12, v10, ft1             \n\t"  // zp(1:n)* abscale * asum_m0; fp16*fp16
                "vfmul.vf       v13, v10, ft2             \n\t"  // zp(1:n)* abscale * asum_m1; fp16*fp16
                "vfmul.vf       v24, v10, ft3             \n\t"  // zp(1:n)* abscale * asum_m2; fp16*fp16
                "vfmul.vf       v25, v10, ft4             \n\t"  // zp(1:n)* abscale * asum_m3; fp16*fp16

                "vsetvli        t0, x0, e16, mf2           \n\t"
                "vfwmacc.vf     v28, fa1, v12             \n\t"  // row0/1 accum += dot * packed scale
                "vfwmacc.vf     v29, fa1, v13             \n\t"
                "vfwmacc.vf     v30, fa1, v24             \n\t"
                "vfwmacc.vf     v31, fa1, v25             \n\t"

                "vsetvli        t0, x0, e32, m1           \n\t"
                "vmadotsu.hp    v18, v3, v4, v0, 0, i4    \n\t"  //lo4;n0n7
                "vmadotsu.hp    v19, v3, v5, v0, 1, i4    \n\t"  //lo4;n8n15
                "vmadotsu.hp    v20, v3, v6, v0, 2, i4    \n\t"  //lo4;n16n23
                "vmadotsu.hp    v21, v3, v7, v0, 3, i4    \n\t"  //lo4;n24n31
                "vmadotu.hp     v18, v2, v4, v0, 4, i4    \n\t"  //hi4;n0n7
                "vmadotu.hp     v19, v2, v5, v0, 5, i4    \n\t"  //hi4;n8n15
                "vmadotu.hp     v20, v2, v6, v0, 6, i4    \n\t"  //hi4;n16n23
                "vmadotu.hp     v21, v2, v7, v0, 7, i4    \n\t"  //hi4;n24n31

                "addi           t4, t4, -1                \n\t"
                "addi           t6, t6, 8+128             \n\t"  // next A K32 subblock
                "addi           t2, t2, 2                 \n\t"  // next ksi entry in each a_sum row
                "addi           s5, s5, 64+512            \n\t"  // next B (scale + qs) K32 block
                "addi           s6, s6, 32                \n\t"  // next zp[32]
                "bgtz           t4, _KsubBLK_LPST%=       \n\t"

                "vsetvli        t0, x0, e16, m1           \n\t"
                "vpack.vv       v8, v18, v19, 1           \n\t"  // 128(16*8)->256(16*16)
                "vpack.vv       v12, v20, v21, 1          \n\t"
                "vpack.vv       v26, v8, v12, 2           \n\t"  // 256(16*16)->512(16*32)

                "vsetvli        t0, x0, e16, m1           \n\t"
                "vfwmacc.vf     v28, fa1, v26             \n\t"  // row0/1 accum += dot * packed scale
                "vfwmacc.vf     v30, fa1, v27             \n\t"

                "li             t4, 8                     \n\t"
                "addi           t5, t5, -1                \n\t"
                "addi           t6, t6, 72                \n\t"  // skip A trailer after 8 subblocks and scale_avg tail
                "mv             s5, s6                    \n\t"  // s6 already points to next B superblock base
                "addi           t2, t6, 1088              \n\t"  // 8 * 136B A K32 subblocks, a_sum trailer starts here
                "add            s6, s5, t1                \n\t"  // 8 * 576B B(scale+qs), zp area starts here
                "bgtz           t5, _BLK_LPST%=           \n\t"

                "_BLK_LPND%=:                             \n\t"
                "vsetvli        t0, %[NBLKS], e32, m1     \n\t"
                "add            t2, %[LDC], %[DST]        \n\t"
                "vse32.v        v28, (%[DST])             \n\t"
                "add            t3, %[LDC], t2            \n\t"
                "vse32.v        v29, (t2)                 \n\t"
                "add            t2, %[LDC], t3            \n\t"
                "vse32.v        v30, (t3)                 \n\t"
                "vse32.v        v31, (t2)                 \n\t"
                : [A] "+r"(a_block), [B] "+r"(b_tile_base)
                : [DST] "r"(dst_c), [LDC] "r"(ldc * 4), [BK] "r"(k_blks), [NBLKS] "r"(nb_real),
                  [HP16] "f"(hp_scale_16), [HP1] "f"(hp_scale_1), [HP0125] "f"(hp_scale_0125)
                : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s5", "s6", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                  "v8", "v10", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v24",
                  "v25", "v26", "v27", "v28", "v29", "v30", "v31", "fa0", "fa1", "fa2", "ft1", "ft2", "ft3", "ft4",
                  "memory");
        }
        return;
    } else {
        for (size_t ni = 0; ni < count_n; ni += NB_COLS) {
            const size_t nb_real = std::min<size_t>(NB_COLS, count_n - ni);

            uint8_t * b_tile_base = (uint8_t *) quant_b_data + (ni / NB_COLS) * b_tile_stride;
            uint8_t * a_block     = (uint8_t *) quant_a_ptr;
            float *   dst_c       = c_ptr + ni;

            // Data layout summary for the no-zp path.
            //
            // A layout is identical to the with-zp branch.
            //
            // B: N32 x K256 q4 HP block without explicit zp storage
            //   - each K32 subblock is still 576B:
            //       64B  = fp16 scale[32]
            //       512B = packed q4 payload
            //   - zp is implicit and treated as a constant value 8 in the kernel
            //   - one K256 superblock therefore contains only:
            //       8 x (scale + qs) blocks = 4608B
            //
            // C: 4 rows x 32 fp32 outputs
            //
            // ASM pointer convention:
            //   - t6: current A K32 subblock base
            //   - t2: current A a_sum base for this ksi
            //   - s5: current B (scale + qs) K32 subblock base
            //
            // Loop progression:
            //   - per ksi: A += 136, a_sum += 2, B_data += 576
            //   - per ki : skip the 72B A trailer and advance B to the next 4608B superblock

            const _Float16 hp_scale_16 = (_Float16) 16.0f;
            const _Float16 hp_scale_1  = (_Float16) 1.0f;

            // VPR grouping used below matches the with-zp path:
            // - v4-v7   : B q4 payload for N32 split as 4 x N8 groups
            // - v8/v10  : implicit zp lane / widened fp16
            // - v12     : B fp16 scale[32]
            // - v14-v15 : packed (Bscale * Ascale) for rows [0,1] / [2,3]
            // - v16-v19 : temporary per-row scaled B scales
            // - v28-v31 : final fp32 accumulators for rows 0..3

            asm volatile(
                "mv             t5, %[BK]                 \n\t"
                "mv             t6, %[A]                  \n\t"
                "mv             s5, %[B]                  \n\t"
                "vsetvli        t0, x0, e32, m1           \n\t"
                "vxor.vv        v28, v28, v28             \n\t"
                "vxor.vv        v29, v29, v29             \n\t"
                "vxor.vv        v30, v30, v30             \n\t"
                "vxor.vv        v31, v31, v31             \n\t"
                "li             t4, 8                     \n\t"
                "addi           t2, t6, 1088              \n\t"  // 8 * 136B A K32 subblocks, a_sum trailer starts here

                ".align 4                                 \n\t"
                "_BLK_LPST%=:                             \n\t"
                "flh            fa1, 64(t2)               \n\t"  // a_scale_avg_row[0]
                "vsetvli        t0, x0, e32, m1           \n\t"
                "vxor.vv        v18, v30, v30             \n\t"
                "vxor.vv        v19, v31, v31             \n\t"
                "vxor.vv        v20, v30, v30             \n\t"
                "vxor.vv        v21, v31, v31             \n\t"
                "_KsubBLK_LPST%=:                         \n\t"
                // load first subblock scales for 4 rows
                "flh            fa0,   0(t6)              \n\t"  // ascale_fp16

                // load B fp16 scales[32]
                "vsetvli        t0, x0, e16, mf2          \n\t"
                "vle16.v        v12, (s5)                 \n\t"

                "fmul.h         fa2, fa0, %[HP16]         \n\t"

                "vsetvli        t0, x0, e16, mf2          \n\t"
                "vfmul.vf       v16, v12, fa0             \n\t"  // row0: Bscale * Ascale
                "vfmul.vf       v17, v12, fa2             \n\t"

                // load a_sum[row][ksi] from the trailer; t2 points to row0[ksi]
                "flh            ft1, 0(t2)                \n\t"
                "flh            ft2, 16(t2)               \n\t"
                "flh            ft3, 32(t2)               \n\t"
                "flh            ft4, 48(t2)               \n\t"

                // load A payload from current K32 subblock and B q4 payload from current 576B block
                "addi           t3, t6, 8                 \n\t"
                "vsetvli        t0, x0, e8, m1            \n\t"
                "vl1r.v         v0, (t3)                  \n\t"  //A
                "addi           t3, s5, 64                \n\t"
                "vl4r.v         v4, (t3)                  \n\t"  //B

                "vsetvli        t0, x0, e8, m1            \n\t"
                "vsrl.vi        v1, v0, 4                 \n\t"
                "vnpack4.vv     v12, v0, v1, 3            \n\t"
                "vpack.vv       v0, v17, v16, 3           \n\t"
                "vupack.vv      v2, v12, v12, 2           \n\t"

                "vsetvli        t0, x0, e16, mf2          \n\t"  // mf2 -> m1
                "vfmul.vf       v12, v16, ft1             \n\t"  // zp(1:n)* abscale * asum_m0; fp16*fp16
                "vfmul.vf       v13, v16, ft2             \n\t"  // zp(1:n)* abscale * asum_m1; fp16*fp16
                "vfmul.vf       v24, v16, ft3             \n\t"  // zp(1:n)* abscale * asum_m2; fp16*fp16
                "vfmul.vf       v25, v16, ft4             \n\t"  // zp(1:n)* abscale * asum_m3; fp16*fp16

                "vsetvli        t0, x0, e16, mf2          \n\t"
                "vfwmacc.vf     v28, fa1, v12             \n\t"
                "vfwmacc.vf     v29, fa1, v13             \n\t"
                "vfwmacc.vf     v30, fa1, v24             \n\t"
                "vfwmacc.vf     v31, fa1, v25             \n\t"

                "vsetvli        t0, x0, e32, m1           \n\t"
                "vmadotsu.hp    v18, v3, v4, v0, 0, i4    \n\t"  //lo4;n0n7
                "vmadotsu.hp    v19, v3, v5, v0, 1, i4    \n\t"  //lo4;n8n15
                "vmadotsu.hp    v20, v3, v6, v0, 2, i4    \n\t"  //lo4;n16n23
                "vmadotsu.hp    v21, v3, v7, v0, 3, i4    \n\t"  //lo4;n24n31
                "vmadotu.hp     v18, v2, v4, v0, 4, i4    \n\t"  //hi4;n0n7
                "vmadotu.hp     v19, v2, v5, v0, 5, i4    \n\t"  //hi4;n8n15
                "vmadotu.hp     v20, v2, v6, v0, 6, i4    \n\t"  //hi4;n16n23
                "vmadotu.hp     v21, v2, v7, v0, 7, i4    \n\t"  //hi4;n24n31

                "addi           t4, t4, -1                \n\t"

                "addi           t6, t6, 8+128             \n\t"  // next A K32 subblock
                "addi           t2, t2, 2                 \n\t"  // next ksi entry in each a_sum row
                "addi           s5, s5, 64+512            \n\t"  // next B (scale + qs) K32 block
                "bgtz           t4, _KsubBLK_LPST%=       \n\t"

                "vsetvli        t0, x0, e16, m1           \n\t"  //N32in1register
                "vpack.vv       v8, v18, v19, 1           \n\t"  // 128(16*8)->256(16*16)
                "vpack.vv       v12, v20, v21, 1          \n\t"
                "vpack.vv       v26, v8, v12, 2           \n\t"  // 256(16*16)->512(16*32)

                "vsetvli        t0, x0, e16, m1           \n\t"
                "vfwmacc.vf     v28, fa1, v26             \n\t"  // row0/1 accum += dot * packed scale
                "vfwmacc.vf     v30, fa1, v27             \n\t"

                "li             t4, 8                     \n\t"
                "addi           t5, t5, -1                \n\t"
                "addi           t6, t6, 72                \n\t"  // skip A trailer after 8 subblocks and scale_avg tail
                // s5 already points to next B superblock base
                "addi           t2, t6, 1088              \n\t"  // 8 * 136B A K32 subblocks, a_sum trailer starts here
                "bgtz           t5, _BLK_LPST%=           \n\t"

                "_BLK_LPND%=:                             \n\t"
                "vsetvli        t0, %[NBLKS], e32, m1     \n\t"
                "add            t2, %[LDC], %[DST]        \n\t"
                "vse32.v        v28, (%[DST])             \n\t"
                "add            t3, %[LDC], t2            \n\t"
                "vse32.v        v29, (t2)                 \n\t"
                "add            t2, %[LDC], t3            \n\t"
                "vse32.v        v30, (t3)                 \n\t"
                "vse32.v        v31, (t2)                 \n\t"
                : [A] "+r"(a_block), [B] "+r"(b_tile_base)
                : [DST] "r"(dst_c), [LDC] "r"(ldc * 4), [BK] "r"(k_blks), [NBLKS] "r"(nb_real),
                  [HP16] "f"(hp_scale_16), [HP1] "f"(hp_scale_1)
                : "t0", "t2", "t3", "t4", "t5", "t6", "s5", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v10",
                  "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v24", "v25", "v26",
                  "v27", "v28", "v29", "v30", "v31", "fa0", "fa1", "fa2", "ft1", "ft2", "ft3", "ft4", "memory");
        }
        return;
    }
}

void memcpy1d(void * dst, const void * src, int64_t size) {
    size_t byte_size_all = size;
    size_t vlen          = __riscv_vlenb() * 8;
    if (vlen == 256) {
        // 1024 bytes
        __asm__ volatile(
            //
            "srli           t0, %[size], 10             \n\t"
            "blez           t0, memcpy_tail%=           \n\t"
            "vsetvli        t1, x0, e8, m8, tu, mu      \n\t"
            "memcpy_main_loop%=:                        \n\t"
            "addi           t0, t0, -1                  \n\t"
            "vle8.v         v0, (%[s])                  \n\t"
            "addi           %[s], %[s], 256             \n\t"
            "vle8.v         v8, (%[s])                  \n\t"
            "addi           %[s], %[s], 256             \n\t"
            "vle8.v         v16, (%[s])                 \n\t"
            "addi           %[s], %[s], 256             \n\t"
            "vle8.v         v24, (%[s])                 \n\t"
            "addi           %[s], %[s], 256             \n\t"
            //
            "vse8.v         v0, (%[d])                  \n\t"
            "addi           %[d], %[d], 256             \n\t"
            "vse8.v         v8, (%[d])                  \n\t"
            "addi           %[d], %[d], 256             \n\t"
            "vse8.v         v16, (%[d])                 \n\t"
            "addi           %[d], %[d], 256             \n\t"
            "vse8.v         v24, (%[d])                 \n\t"
            "addi           %[d], %[d], 256             \n\t"
            //
            "bnez           t0, memcpy_main_loop%=      \n\t"
            "memcpy_tail%=:                             \n\t"
            "andi           t1, %[size], 1023           \n\t"
            "blez           t1, out%=                   \n\t"
            "memcpy_tail_loop%=:                        \n\t"
            "vsetvli        t0, t1, e8, m8, tu, mu      \n\t"
            "sub            t1, t1, t0                  \n\t"
            "vle8.v         v0, (%[s])                  \n\t"
            "add            %[s], %[s], t0              \n\t"
            "vse8.v         v0, (%[d])                  \n\t"
            "add            %[d], %[d], t0              \n\t"
            "bnez           t1, memcpy_tail_loop%=      \n\t"
            "out%=:                                     \n\t"
            : [s] "+r"(src), [d] "+r"(dst)
            : [size] "r"(byte_size_all)
            : "cc", "t0", "t1");
    } else if (vlen == 1024) {
        // 2048 bytes
        __asm__ volatile(
            //
            "srli           t0, %[size], 11             \n\t"
            "blez           t0, memcpy_tail%=           \n\t"
            "vsetvli        t1, x0, e8, m8, tu, mu      \n\t"
            "addi           t2, %[s], 1024              \n\t"
            "addi           t3, %[d], 1024              \n\t"
            "li             t5, 2048                    \n\t"
            "memcpy_main_loop%=:                        \n\t"
            "addi           t0, t0, -1                  \n\t"
            "vle8.v         v0, (%[s])                  \n\t"
            "add            %[s], %[s], t5              \n\t"
            "vle8.v         v8, (t2)                    \n\t"
            "add            t2, t2, t5                  \n\t"
            //
            "vse8.v         v0, (%[d])                  \n\t"
            "add            %[d], %[d], t5              \n\t"
            "vse8.v         v8, (t3)                    \n\t"
            "add            t3, t3, t5                  \n\t"
            //
            "bnez           t0, memcpy_main_loop%=      \n\t"
            "memcpy_tail%=:                             \n\t"
            "andi           t1, %[size], 2047           \n\t"
            "blez           t1, out%=                   \n\t"
            "memcpy_tail_loop%=:                        \n\t"
            "vsetvli        t0, t1, e8, m2, tu, mu      \n\t"
            "sub            t1, t1, t0                  \n\t"
            "vle8.v         v0, (%[s])                  \n\t"
            "add            %[s], %[s], t0              \n\t"
            "vse8.v         v0, (%[d])                  \n\t"
            "add            %[d], %[d], t0              \n\t"
            "bnez           t1, memcpy_tail_loop%=      \n\t"
            "out%=:                                     \n\t"
            : [s] "+r"(src), [d] "+r"(dst)
            : [size] "r"(byte_size_all)
            : "cc", "t0", "t1", "t2", "t3", "t5");
    } else {
        __asm__ volatile(
            //
            "add            t1, %[size], zero           \n\t"
            "memcpy_tail_loop%=:                        \n\t"
            "vsetvli        t0, t1, e8, m8, tu, mu      \n\t"
            "sub            t1, t1, t0                  \n\t"
            "vle8.v         v0, (%[s])                  \n\t"
            "add            %[s], %[s], t0              \n\t"
            "vse8.v         v0, (%[d])                  \n\t"
            "add            %[d], %[d], t0              \n\t"
            "bnez           t1, memcpy_tail_loop%=      \n\t"
            : [s] "+r"(src), [d] "+r"(dst)
            : [size] "r"(byte_size_all)
            : "cc", "t0", "t1", "t2", "t4", "t3");
    }
}

void quantize_a_row_i8_hp(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    constexpr size_t k_subblk_len = 32;
    GGML_ASSERT(blk_len == 256);

    constexpr size_t subblk_count             = 256 / k_subblk_len;
    int64_t          a_blk_stride             = q8_hp_blk_size(blk_len, true, true);
    int64_t          a_subblk_stride          = q8_hp_blk_size(k_subblk_len, false, false);
    size_t           vlenb                    = __riscv_vlenb();
    float            scale_temp[subblk_count] = { 0.0f };

    if (vlenb == 128) {
        for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += a_blk_stride) {
            _Float16 * a_sum_ptr     = reinterpret_cast<_Float16 *>(quant_a_ptr + a_subblk_stride * subblk_count);
            _Float16 * scale_avg_ptr = reinterpret_cast<_Float16 *>(quant_a_ptr + a_blk_stride - sizeof(_Float16));
            float      scale_avg     = 0.0f;

            for (size_t kk = 0; kk < subblk_count; ++kk) {
                const float * a_src_ptr = a_ptr + k + kk * k_subblk_len;

                size_t       vl      = __riscv_vsetvl_e32m1(k_subblk_len);
                vfloat32m1_t v_a     = __riscv_vle32_v_f32m1(a_src_ptr, vl);
                vfloat32m1_t v_a_abs = __riscv_vfabs_v_f32m1(v_a, vl);

                vfloat32m1_t tmp       = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                vfloat32m1_t v_a_max   = __riscv_vfredmax_vs_f32m1_f32m1(v_a_abs, tmp, vl);
                float        max_abs_a = __riscv_vfmv_f_s_f32m1_f32(v_a_max);

                scale_temp[kk] = max_abs_a / ((1 << 7) - 1);
                scale_avg += scale_temp[kk];
            }

            scale_avg /= subblk_count;
            const float scale_factor = scale_avg ? 1.0f / scale_avg : 0.0f;
            scale_avg_ptr[0]         = static_cast<_Float16>(scale_avg);

            for (size_t kk = 0; kk < subblk_count; ++kk) {
                uint8_t *     a_subblk_base = quant_a_ptr + kk * a_subblk_stride;
                _Float16 *    scale_a_ptr   = reinterpret_cast<_Float16 *>(a_subblk_base);
                int8_t *      quant_a_blk   = reinterpret_cast<int8_t *>(a_subblk_base + sizeof(_Float16));
                const float * a_src_ptr     = a_ptr + k + kk * k_subblk_len;

                size_t       vl          = __riscv_vsetvl_e32m1(k_subblk_len);
                vfloat32m1_t v_a         = __riscv_vle32_v_f32m1(a_src_ptr, vl);
                float        rep_scale_a = scale_temp[kk] ? 1.0f / scale_temp[kk] : 0.0f;
                scale_a_ptr[0]           = static_cast<_Float16>(scale_temp[kk] * scale_factor);

                vfloat32m1_t v_a_scale    = __riscv_vfmul_vf_f32m1(v_a, rep_scale_a, vl);
                vint16mf2_t  v_a_quant    = __riscv_vfncvt_x_f_w_i16mf2(v_a_scale, vl);
                vint8mf4_t   v_a_quant_i8 = __riscv_vncvt_x_x_w_i8mf4(v_a_quant, vl);

                vint16m1_t tmp_sum = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t v_a_sum = __riscv_vwredsum_vs_i8mf4_i16m1(v_a_quant_i8, tmp_sum, vl);
                int16_t    a_sum   = __riscv_vmv_x_s_i16m1_i16(v_a_sum);
                a_sum_ptr[kk]      = static_cast<_Float16>(-a_sum) * static_cast<_Float16>(8.0f);

                __riscv_vse8_v_i8mf4(quant_a_blk, v_a_quant_i8, vl);
            }
        }
    } else if (vlenb == 32) {
        for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += a_blk_stride) {
            _Float16 * a_sum_ptr     = reinterpret_cast<_Float16 *>(quant_a_ptr + a_subblk_stride * subblk_count);
            _Float16 * scale_avg_ptr = reinterpret_cast<_Float16 *>(quant_a_ptr + a_blk_stride - sizeof(_Float16));
            float      scale_avg     = 0.0f;

            for (size_t kk = 0; kk < subblk_count; ++kk) {
                const float * a_src_ptr = a_ptr + k + kk * k_subblk_len;

                size_t       vl      = __riscv_vsetvl_e32m4(k_subblk_len);
                vfloat32m4_t v_a     = __riscv_vle32_v_f32m4(a_src_ptr, vl);
                vfloat32m4_t v_a_abs = __riscv_vfabs_v_f32m4(v_a, vl);

                vfloat32m1_t tmp       = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                vfloat32m1_t v_a_max   = __riscv_vfredmax_vs_f32m4_f32m1(v_a_abs, tmp, vl);
                float        max_abs_a = __riscv_vfmv_f_s_f32m1_f32(v_a_max);

                scale_temp[kk] = max_abs_a / ((1 << 7) - 1);
                scale_avg += scale_temp[kk];
            }

            scale_avg /= subblk_count;
            const float scale_factor = scale_avg ? 1.0f / scale_avg : 0.0f;
            scale_avg_ptr[0]         = static_cast<_Float16>(scale_avg);

            for (size_t kk = 0; kk < subblk_count; ++kk) {
                uint8_t *     a_subblk_base = quant_a_ptr + kk * a_subblk_stride;
                _Float16 *    scale_a_ptr   = reinterpret_cast<_Float16 *>(a_subblk_base);
                int8_t *      quant_a_blk   = reinterpret_cast<int8_t *>(a_subblk_base + sizeof(_Float16));
                const float * a_src_ptr     = a_ptr + k + kk * k_subblk_len;

                size_t       vl          = __riscv_vsetvl_e32m4(k_subblk_len);
                vfloat32m4_t v_a         = __riscv_vle32_v_f32m4(a_src_ptr, vl);
                float        rep_scale_a = scale_temp[kk] ? 1.0f / scale_temp[kk] : 0.0f;
                scale_a_ptr[0]           = static_cast<_Float16>(scale_temp[kk] * scale_factor);

                vfloat32m4_t v_a_scale    = __riscv_vfmul_vf_f32m4(v_a, rep_scale_a, vl);
                vint16m2_t   v_a_quant    = __riscv_vfncvt_x_f_w_i16m2(v_a_scale, vl);
                vint8m1_t    v_a_quant_i8 = __riscv_vncvt_x_x_w_i8m1(v_a_quant, vl);

                vint16m1_t tmp_sum = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t v_a_sum = __riscv_vwredsum_vs_i8m1_i16m1(v_a_quant_i8, tmp_sum, vl);
                int16_t    a_sum   = __riscv_vmv_x_s_i16m1_i16(v_a_sum);
                a_sum_ptr[kk]      = static_cast<_Float16>(-a_sum) * static_cast<_Float16>(8.0f);

                __riscv_vse8_v_i8m1(quant_a_blk, v_a_quant_i8, vl);
            }
        }
    } else {
        quantize_a_nrow_i8_hp_ref<1>(blk_len, a_ptr, count_k, quant_a_ptr);
    }
}

void quantize_a_4row_i8_hp(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    constexpr size_t k_subblk_len = 32;
    GGML_ASSERT(blk_len == 256);

    constexpr size_t subblk_count             = 256 / k_subblk_len;
    int64_t          a_blk_stride             = q8_hp_blk_size(blk_len, true, true);
    int64_t          a_nrow_block_stride      = a_blk_stride * 4;
    int64_t          a_subblk_stride          = q8_hp_blk_size(k_subblk_len, false, false) * 4;
    size_t           vlenb                    = __riscv_vlenb();
    float            scale_temp[subblk_count] = { 0.0f };

    if (vlenb == 128) {
        for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += a_nrow_block_stride) {
            _Float16 * a_sum_ptr = reinterpret_cast<_Float16 *>(quant_a_ptr + a_subblk_stride * subblk_count);
            _Float16 * scale_avg_ptr =
                reinterpret_cast<_Float16 *>(quant_a_ptr + a_nrow_block_stride - sizeof(_Float16) * 4);
            float scale_avg = 0.0f;

            for (size_t kk = 0; kk < subblk_count; ++kk) {
                const float * a_src_ptr0 = a_ptr + 0 * count_k + k + kk * k_subblk_len;
                const float * a_src_ptr1 = a_ptr + 1 * count_k + k + kk * k_subblk_len;
                const float * a_src_ptr2 = a_ptr + 2 * count_k + k + kk * k_subblk_len;
                const float * a_src_ptr3 = a_ptr + 3 * count_k + k + kk * k_subblk_len;

                size_t       vl       = __riscv_vsetvl_e32m1(k_subblk_len);
                vfloat32m1_t v_a0     = __riscv_vle32_v_f32m1(a_src_ptr0, vl);
                vfloat32m1_t v_a1     = __riscv_vle32_v_f32m1(a_src_ptr1, vl);
                vfloat32m1_t v_a2     = __riscv_vle32_v_f32m1(a_src_ptr2, vl);
                vfloat32m1_t v_a3     = __riscv_vle32_v_f32m1(a_src_ptr3, vl);
                vfloat32m1_t v_a0_abs = __riscv_vfabs_v_f32m1(v_a0, vl);
                vfloat32m1_t v_a1_abs = __riscv_vfabs_v_f32m1(v_a1, vl);
                vfloat32m1_t v_a2_abs = __riscv_vfabs_v_f32m1(v_a2, vl);
                vfloat32m1_t v_a3_abs = __riscv_vfabs_v_f32m1(v_a3, vl);

                vfloat32m1_t v_max_abs = __riscv_vfmax_vv_f32m1(v_a0_abs, v_a1_abs, vl);
                v_max_abs              = __riscv_vfmax_vv_f32m1(v_max_abs, v_a2_abs, vl);
                v_max_abs              = __riscv_vfmax_vv_f32m1(v_max_abs, v_a3_abs, vl);

                vfloat32m1_t tmp       = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                vfloat32m1_t v_a_max   = __riscv_vfredmax_vs_f32m1_f32m1(v_max_abs, tmp, vl);
                float        max_abs_a = __riscv_vfmv_f_s_f32m1_f32(v_a_max);

                scale_temp[kk] = max_abs_a / ((1 << 7) - 1);
                scale_avg += scale_temp[kk];
            }

            scale_avg /= subblk_count;
            const float scale_factor = scale_avg ? 1.0f / scale_avg : 0.0f;
            scale_avg_ptr[0]         = static_cast<_Float16>(scale_avg);

            for (size_t kk = 0; kk < subblk_count; ++kk) {
                uint8_t *     a_subblk_base = quant_a_ptr + kk * a_subblk_stride;
                _Float16 *    scale_a_ptr   = reinterpret_cast<_Float16 *>(a_subblk_base);
                int8_t *      quant_a_blk   = reinterpret_cast<int8_t *>(a_subblk_base + sizeof(_Float16) * 4);
                const float * a_src_ptr0    = a_ptr + 0 * count_k + k + kk * k_subblk_len;
                const float * a_src_ptr1    = a_ptr + 1 * count_k + k + kk * k_subblk_len;
                const float * a_src_ptr2    = a_ptr + 2 * count_k + k + kk * k_subblk_len;
                const float * a_src_ptr3    = a_ptr + 3 * count_k + k + kk * k_subblk_len;

                size_t       vl   = __riscv_vsetvl_e32m1(k_subblk_len);
                vfloat32m1_t v_a0 = __riscv_vle32_v_f32m1(a_src_ptr0, vl);
                vfloat32m1_t v_a1 = __riscv_vle32_v_f32m1(a_src_ptr1, vl);
                vfloat32m1_t v_a2 = __riscv_vle32_v_f32m1(a_src_ptr2, vl);
                vfloat32m1_t v_a3 = __riscv_vle32_v_f32m1(a_src_ptr3, vl);

                float rep_scale_a = scale_temp[kk] ? 1.0f / scale_temp[kk] : 0.0f;
                scale_a_ptr[0]    = static_cast<_Float16>(scale_temp[kk] * scale_factor);

                vfloat32m1_t v_a0_scale    = __riscv_vfmul_vf_f32m1(v_a0, rep_scale_a, vl);
                vfloat32m1_t v_a1_scale    = __riscv_vfmul_vf_f32m1(v_a1, rep_scale_a, vl);
                vfloat32m1_t v_a2_scale    = __riscv_vfmul_vf_f32m1(v_a2, rep_scale_a, vl);
                vfloat32m1_t v_a3_scale    = __riscv_vfmul_vf_f32m1(v_a3, rep_scale_a, vl);
                vint16mf2_t  v_a0_quant    = __riscv_vfncvt_x_f_w_i16mf2(v_a0_scale, vl);
                vint16mf2_t  v_a1_quant    = __riscv_vfncvt_x_f_w_i16mf2(v_a1_scale, vl);
                vint16mf2_t  v_a2_quant    = __riscv_vfncvt_x_f_w_i16mf2(v_a2_scale, vl);
                vint16mf2_t  v_a3_quant    = __riscv_vfncvt_x_f_w_i16mf2(v_a3_scale, vl);
                vint8mf4_t   v_a0_quant_i8 = __riscv_vncvt_x_x_w_i8mf4(v_a0_quant, vl);
                vint8mf4_t   v_a1_quant_i8 = __riscv_vncvt_x_x_w_i8mf4(v_a1_quant, vl);
                vint8mf4_t   v_a2_quant_i8 = __riscv_vncvt_x_x_w_i8mf4(v_a2_quant, vl);
                vint8mf4_t   v_a3_quant_i8 = __riscv_vncvt_x_x_w_i8mf4(v_a3_quant, vl);

                vint16m1_t tmp_sum0 = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t tmp_sum1 = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t tmp_sum2 = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t tmp_sum3 = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t v_a0_sum = __riscv_vwredsum_vs_i8mf4_i16m1(v_a0_quant_i8, tmp_sum0, vl);
                vint16m1_t v_a1_sum = __riscv_vwredsum_vs_i8mf4_i16m1(v_a1_quant_i8, tmp_sum1, vl);
                vint16m1_t v_a2_sum = __riscv_vwredsum_vs_i8mf4_i16m1(v_a2_quant_i8, tmp_sum2, vl);
                vint16m1_t v_a3_sum = __riscv_vwredsum_vs_i8mf4_i16m1(v_a3_quant_i8, tmp_sum3, vl);

                a_sum_ptr[0 * subblk_count + kk] =
                    static_cast<_Float16>(-__riscv_vmv_x_s_i16m1_i16(v_a0_sum)) * static_cast<_Float16>(8.0f);
                a_sum_ptr[1 * subblk_count + kk] =
                    static_cast<_Float16>(-__riscv_vmv_x_s_i16m1_i16(v_a1_sum)) * static_cast<_Float16>(8.0f);
                a_sum_ptr[2 * subblk_count + kk] =
                    static_cast<_Float16>(-__riscv_vmv_x_s_i16m1_i16(v_a2_sum)) * static_cast<_Float16>(8.0f);
                a_sum_ptr[3 * subblk_count + kk] =
                    static_cast<_Float16>(-__riscv_vmv_x_s_i16m1_i16(v_a3_sum)) * static_cast<_Float16>(8.0f);

                __riscv_vse8_v_i8mf4(quant_a_blk + 0 * k_subblk_len, v_a0_quant_i8, vl);
                __riscv_vse8_v_i8mf4(quant_a_blk + 1 * k_subblk_len, v_a1_quant_i8, vl);
                __riscv_vse8_v_i8mf4(quant_a_blk + 2 * k_subblk_len, v_a2_quant_i8, vl);
                __riscv_vse8_v_i8mf4(quant_a_blk + 3 * k_subblk_len, v_a3_quant_i8, vl);
            }
        }
    } else if (vlenb == 32) {
        for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += a_nrow_block_stride) {
            _Float16 * a_sum_ptr = reinterpret_cast<_Float16 *>(quant_a_ptr + a_subblk_stride * subblk_count);
            _Float16 * scale_avg_ptr =
                reinterpret_cast<_Float16 *>(quant_a_ptr + a_nrow_block_stride - sizeof(_Float16) * 4);
            float scale_avg = 0.0f;

            for (size_t kk = 0; kk < subblk_count; ++kk) {
                const float * a_src_ptr0 = a_ptr + 0 * count_k + k + kk * k_subblk_len;
                const float * a_src_ptr1 = a_ptr + 1 * count_k + k + kk * k_subblk_len;
                const float * a_src_ptr2 = a_ptr + 2 * count_k + k + kk * k_subblk_len;
                const float * a_src_ptr3 = a_ptr + 3 * count_k + k + kk * k_subblk_len;

                size_t       vl   = __riscv_vsetvl_e32m4(k_subblk_len);
                vfloat32m4_t v_a0 = __riscv_vle32_v_f32m4(a_src_ptr0, vl);
                vfloat32m4_t v_a1 = __riscv_vle32_v_f32m4(a_src_ptr1, vl);
                vfloat32m4_t v_a2 = __riscv_vle32_v_f32m4(a_src_ptr2, vl);
                vfloat32m4_t v_a3 = __riscv_vle32_v_f32m4(a_src_ptr3, vl);

                vfloat32m4_t v_a0_abs = __riscv_vfabs_v_f32m4(v_a0, vl);
                vfloat32m4_t v_a1_abs = __riscv_vfabs_v_f32m4(v_a1, vl);
                vfloat32m4_t v_a2_abs = __riscv_vfabs_v_f32m4(v_a2, vl);
                vfloat32m4_t v_a3_abs = __riscv_vfabs_v_f32m4(v_a3, vl);

                vfloat32m4_t v_max_abs = __riscv_vfmax_vv_f32m4(v_a0_abs, v_a1_abs, vl);
                v_max_abs              = __riscv_vfmax_vv_f32m4(v_max_abs, v_a2_abs, vl);
                v_max_abs              = __riscv_vfmax_vv_f32m4(v_max_abs, v_a3_abs, vl);

                vfloat32m1_t tmp       = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                vfloat32m1_t v_a_max   = __riscv_vfredmax_vs_f32m4_f32m1(v_max_abs, tmp, vl);
                float        max_abs_a = __riscv_vfmv_f_s_f32m1_f32(v_a_max);

                scale_temp[kk] = max_abs_a / ((1 << 7) - 1);
                scale_avg += scale_temp[kk];
            }

            scale_avg /= subblk_count;
            const float scale_factor = scale_avg ? 1.0f / scale_avg : 0.0f;
            scale_avg_ptr[0]         = static_cast<_Float16>(scale_avg);

            for (size_t kk = 0; kk < subblk_count; ++kk) {
                uint8_t *     a_subblk_base = quant_a_ptr + kk * a_subblk_stride;
                _Float16 *    scale_a_ptr   = reinterpret_cast<_Float16 *>(a_subblk_base);
                int8_t *      quant_a_blk   = reinterpret_cast<int8_t *>(a_subblk_base + sizeof(_Float16) * 4);
                const float * a_src_ptr0    = a_ptr + 0 * count_k + k + kk * k_subblk_len;
                const float * a_src_ptr1    = a_ptr + 1 * count_k + k + kk * k_subblk_len;
                const float * a_src_ptr2    = a_ptr + 2 * count_k + k + kk * k_subblk_len;
                const float * a_src_ptr3    = a_ptr + 3 * count_k + k + kk * k_subblk_len;

                size_t       vl   = __riscv_vsetvl_e32m4(k_subblk_len);
                vfloat32m4_t v_a0 = __riscv_vle32_v_f32m4(a_src_ptr0, vl);
                vfloat32m4_t v_a1 = __riscv_vle32_v_f32m4(a_src_ptr1, vl);
                vfloat32m4_t v_a2 = __riscv_vle32_v_f32m4(a_src_ptr2, vl);
                vfloat32m4_t v_a3 = __riscv_vle32_v_f32m4(a_src_ptr3, vl);

                float rep_scale_a = scale_temp[kk] ? 1.0f / scale_temp[kk] : 0.0f;
                scale_a_ptr[0]    = static_cast<_Float16>(scale_temp[kk] * scale_factor);

                vfloat32m4_t v_a0_scale    = __riscv_vfmul_vf_f32m4(v_a0, rep_scale_a, vl);
                vfloat32m4_t v_a1_scale    = __riscv_vfmul_vf_f32m4(v_a1, rep_scale_a, vl);
                vfloat32m4_t v_a2_scale    = __riscv_vfmul_vf_f32m4(v_a2, rep_scale_a, vl);
                vfloat32m4_t v_a3_scale    = __riscv_vfmul_vf_f32m4(v_a3, rep_scale_a, vl);
                vint16m2_t   v_a0_quant    = __riscv_vfncvt_x_f_w_i16m2(v_a0_scale, vl);
                vint16m2_t   v_a1_quant    = __riscv_vfncvt_x_f_w_i16m2(v_a1_scale, vl);
                vint16m2_t   v_a2_quant    = __riscv_vfncvt_x_f_w_i16m2(v_a2_scale, vl);
                vint16m2_t   v_a3_quant    = __riscv_vfncvt_x_f_w_i16m2(v_a3_scale, vl);
                vint8m1_t    v_a0_quant_i8 = __riscv_vncvt_x_x_w_i8m1(v_a0_quant, vl);
                vint8m1_t    v_a1_quant_i8 = __riscv_vncvt_x_x_w_i8m1(v_a1_quant, vl);
                vint8m1_t    v_a2_quant_i8 = __riscv_vncvt_x_x_w_i8m1(v_a2_quant, vl);
                vint8m1_t    v_a3_quant_i8 = __riscv_vncvt_x_x_w_i8m1(v_a3_quant, vl);

                vint16m1_t tmp_sum0 = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t tmp_sum1 = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t tmp_sum2 = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t tmp_sum3 = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t v_a0_sum = __riscv_vwredsum_vs_i8m1_i16m1(v_a0_quant_i8, tmp_sum0, vl);
                vint16m1_t v_a1_sum = __riscv_vwredsum_vs_i8m1_i16m1(v_a1_quant_i8, tmp_sum1, vl);
                vint16m1_t v_a2_sum = __riscv_vwredsum_vs_i8m1_i16m1(v_a2_quant_i8, tmp_sum2, vl);
                vint16m1_t v_a3_sum = __riscv_vwredsum_vs_i8m1_i16m1(v_a3_quant_i8, tmp_sum3, vl);

                a_sum_ptr[0 * subblk_count + kk] =
                    static_cast<_Float16>(-__riscv_vmv_x_s_i16m1_i16(v_a0_sum)) * static_cast<_Float16>(8.0f);
                a_sum_ptr[1 * subblk_count + kk] =
                    static_cast<_Float16>(-__riscv_vmv_x_s_i16m1_i16(v_a1_sum)) * static_cast<_Float16>(8.0f);
                a_sum_ptr[2 * subblk_count + kk] =
                    static_cast<_Float16>(-__riscv_vmv_x_s_i16m1_i16(v_a2_sum)) * static_cast<_Float16>(8.0f);
                a_sum_ptr[3 * subblk_count + kk] =
                    static_cast<_Float16>(-__riscv_vmv_x_s_i16m1_i16(v_a3_sum)) * static_cast<_Float16>(8.0f);

                __riscv_vse8_v_i8m1(quant_a_blk + 0 * k_subblk_len, v_a0_quant_i8, vl);
                __riscv_vse8_v_i8m1(quant_a_blk + 1 * k_subblk_len, v_a1_quant_i8, vl);
                __riscv_vse8_v_i8m1(quant_a_blk + 2 * k_subblk_len, v_a2_quant_i8, vl);
                __riscv_vse8_v_i8m1(quant_a_blk + 3 * k_subblk_len, v_a3_quant_i8, vl);
            }
        }
    } else {
        quantize_a_nrow_i8_hp_ref<4>(blk_len, a_ptr, count_k, quant_a_ptr);
    }
}

// Ported verbatim from spacemit-com/llama.cpp@v0.2.6 (ime2_kernels.cpp:4246-4330): reads pre-arranged q8_0x32 lanes
// directly with zero runtime vupack.vv and complete vector clobbers.
void gemm_kernel_i8i8_m1(size_t          blk_len,
                         const uint8_t * quant_a_ptr,
                         const uint8_t * quant_b_data,
                         const uint8_t * quant_b_zp,
                         float *         c_ptr,
                         size_t          count_m,
                         size_t          count_n,
                         size_t          k_blks,
                         size_t          ldc) {
    GGML_UNUSED(quant_b_zp);
    GGML_UNUSED(count_m);
    GGML_UNUSED(ldc);
    GGML_ASSERT(blk_len == 32);
    for (size_t n = 0; n < count_n; n += 32) {
        size_t    nblks         = (count_n - n) > 32 ? 32 : count_n - n;
        uint8_t * QuantBDataPtr = (uint8_t *) quant_b_data + n * k_blks * blk_len + n * k_blks * sizeof(_Float16);
        float *   CPtr          = c_ptr + n;
        size_t    cnt           = k_blks;

        __asm__ volatile(
            "mv           t3, %[BCK]              \n\t"
            "mv           t4, %[NBLKS]            \n\t"
            "mv           s2, %[pA]               \n\t"
            "addi         s3, %[pA], 4+2          \n\t"
            "mv           s4, %[pB]               \n\t"
            "addi         s5, %[pB], 32*2         \n\t"
            "mv           s6, %[pC]               \n\t"

            "vsetvli      t0, x0, e32, m1         \n\t"
            "vxor.vv      v2, v0, v0              \n\t"

            ".align 4                             \n\t"
            "_K_LPST%=:                           \n\t"

            "vsetvli      t0, x0, e8, m1          \n\t"
            "vl4r.v       v24, (s5)               \n\t"
            "addi         s5, s5, 128*4           \n\t"
            "vl4r.v       v28, (s5)               \n\t"
            "addi         s5, s5, 128*4+64        \n\t"

            "vsetvli      t0, x0, e8, mf2         \n\t"
            "vle8.v       v0, (s4)                \n\t"
            "addi         s4, s4, 64+128*8        \n\t"

            "vsetvli      t0, x0, e8, mf4         \n\t"
            "vle8.v       v3, (s3)                \n\t"
            "addi         s3, s3, 32+6            \n\t"

            "flw          f0, (s2)                \n\t"
            "addi         s2, s2, 6+32            \n\t"

            "vsetvli      t0, zero, e32, m1       \n\t"
            "vslidedown.vi  v4, v3, 4             \n\t"

            "vxor.vv      v16, v16, v16           \n\t"
            "vxor.vv      v18, v16, v16           \n\t"
            "vxor.vv      v20, v16, v16           \n\t"
            "vxor.vv      v22, v16, v16           \n\t"

            "vmadot       v16, v3, v24, i8         \n\t"
            "vmadot       v18, v3, v26, i8         \n\t"
            "vmadot       v20, v3, v28, i8         \n\t"
            "vmadot       v22, v3, v30, i8         \n\t"

            "vmadot       v16, v4, v25, i8         \n\t"
            "vmadot       v18, v4, v27, i8         \n\t"
            "vmadot       v20, v4, v29, i8         \n\t"
            "vmadot       v22, v4, v31, i8         \n\t"

            "vpack.vv     v24, v16, v18, 2        \n\t"
            "vpack.vv     v26, v20, v22, 2        \n\t"
            "vpack.vv     v16, v24, v26, 3        \n\t"

            "vsetvli      t0, x0, e16, mf2        \n\t"
            "vfwcvt.f.f.v v24, v0                 \n\t"
            "vsetvli      t0, x0, e32, m1         \n\t"
            "vfcvt.f.x.v  v26, v16                \n\t"
            "vfmul.vf     v1, v24, f0             \n\t"
            "vfmacc.vv    v2, v1, v26             \n\t"

            "addi         t3, t3, -1              \n\t"
            "bgtz         t3, _K_LPST%=           \n\t"

            "vsetvli      t0, t4, e32, m1         \n\t"
            "vse32.v      v2, (s6)                \n\t"
            :
            : [BCK] "r"(cnt), [NBLKS] "r"(nblks), [pA] "r"(quant_a_ptr), [pB] "r"(QuantBDataPtr), [pC] "r"(CPtr)
            : "cc", "t0", "t3", "t4", "f0", "s2", "s3", "s4", "s5", "s6", "v0", "v1", "v2", "v3", "v4", "v16", "v17",
              "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
              "memory");
    }
}

// Ported verbatim from spacemit-com/llama.cpp@v0.2.6 (ime2_kernels.cpp:4068-4165): consumes r4_al 192B A blocks and
// pre-arranged q8_0x32 B blocks with zero runtime B vupack.vv and read-write %[BK] (eliminating plan.md R13).
void gemm_kernel_i8i8_m4(size_t          blk_len,
                         const uint8_t * quant_a_ptr,
                         const uint8_t * quant_b_data,
                         const uint8_t * quant_b_zp,
                         float *         c_ptr,
                         size_t          count_m,
                         size_t          count_n,
                         size_t          k_blks,
                         size_t          ldc) {
    GGML_UNUSED(quant_b_zp);
    GGML_UNUSED(count_m);
    GGML_ASSERT(blk_len == 32);
    int64_t b_data_stride = k_blks * sizeof(ggml_fp16_t) + k_blks * blk_len;
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const size_t nb_real = std::min<size_t>(count_n - ni, 32);
        uint8_t *    b_data  = (uint8_t *) quant_b_data + ni * b_data_stride;
        int8_t *     a_data  = (int8_t *) quant_a_ptr;
        float *      dst_c   = c_ptr + ni;
        size_t       bk      = k_blks;

        __asm__ volatile(
            "vsetvli        t0, x0, e32, m1       \n\t"
            "vxor.vv        v28, v28, v28         \n\t"
            "vxor.vv        v29, v29, v29         \n\t"
            "vxor.vv        v30, v30, v30         \n\t"
            "vxor.vv        v31, v31, v31         \n\t"

            ".align 4                             \n\t"
            "BLK_LOOP%=:                          \n\t"
            "flw            fa0, (%[A])           \n\t"
            "flw            fa1, 4(%[A])          \n\t"
            "flw            fa2, 8(%[A])          \n\t"
            "flw            fa3, 12(%[A])         \n\t"
            "addi           %[A], %[A], %[AHDR]   \n\t"

            "vsetvli        t0, x0, e16, mf2      \n\t"
            "vle16.v        v12, (%[B])           \n\t"
            "addi           %[B], %[B], 64        \n\t"
            "vfwcvt.f.f.v   v14, v12              \n\t"

            "vsetvli        t0, x0, e8, m1        \n\t"
            "vl1r.v         v0, (%[A])            \n\t"
            "addi           %[A], %[A], 128       \n\t"
            "vl4r.v         v24, (%[B])           \n\t"
            "addi           %[B], %[B], 512       \n\t"
            "vl4r.v         v4, (%[B])            \n\t"
            "addi           %[B], %[B], 512       \n\t"

            "vsetvli        t0, zero, e32, m1     \n\t"
            "vupack.vv      v2, v0, v0, 1         \n\t"

            "vxor.vv        v16, v16, v16         \n\t"
            "vxor.vv        v18, v16, v16         \n\t"
            "vxor.vv        v20, v16, v16         \n\t"
            "vxor.vv        v22, v16, v16         \n\t"

            "vmadot         v16, v2, v24, i8      \n\t"
            "vmadot         v18, v2, v26, i8      \n\t"
            "vmadot         v20, v2, v4, i8       \n\t"
            "vmadot         v22, v2, v6, i8       \n\t"
            "vmadot         v16, v3, v25, i8      \n\t"
            "vmadot         v18, v3, v27, i8      \n\t"
            "vmadot         v20, v3, v5, i8       \n\t"
            "vmadot         v22, v3, v7, i8       \n\t"

            "vpack.vv       v0, v16, v18, 2       \n\t"
            "vpack.vv       v2, v20, v22, 2       \n\t"
            "vpack.vv       v16, v0, v2, 3        \n\t"
            "vpack.vv       v18, v1, v3, 3        \n\t"

            "vfcvt.f.x.v    v16, v16              \n\t"
            "vfcvt.f.x.v    v17, v17              \n\t"
            "vfcvt.f.x.v    v18, v18              \n\t"
            "vfcvt.f.x.v    v19, v19              \n\t"

            "vfmul.vv       v16, v16, v14         \n\t"
            "vfmul.vv       v17, v17, v14         \n\t"
            "vfmul.vv       v18, v18, v14         \n\t"
            "vfmul.vv       v19, v19, v14         \n\t"

            "addi           %[BK], %[BK], -1      \n\t"
            "vfmacc.vf      v28, fa0, v16         \n\t"
            "vfmacc.vf      v29, fa1, v17         \n\t"
            "vfmacc.vf      v30, fa2, v18         \n\t"
            "vfmacc.vf      v31, fa3, v19         \n\t"

            "bgtz           %[BK], BLK_LOOP%=     \n\t"

            "vsetvli        t0, %[NBLKS], e32, m1 \n\t"
            "add            t2, %[LDC], %[DST]    \n\t"
            "vse32.v        v28, (%[DST])         \n\t"
            "add            t3, %[LDC], t2        \n\t"
            "vse32.v        v29, (t2)             \n\t"
            "add            t2, %[LDC], t3        \n\t"
            "vse32.v        v30, (t3)             \n\t"
            "vse32.v        v31, (t2)             \n\t"
            : [A] "+r"(a_data), [B] "+r"(b_data), [BK] "+r"(bk)
            : [DST] "r"(dst_c), [LDC] "r"(ldc * 4), [AHDR] "i"(q8_m4al_hdr_size), [NBLKS] "r"(nb_real)
            : "t0", "t1", "t2", "t3", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
              "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
              "v28", "v29", "v30", "v31", "fa0", "fa1", "fa2", "fa3", "memory");
    }
}

// Ported verbatim from spacemit-com/llama.cpp@a6d4a241 (v0.2.7, ime2_kernels.cpp:4801-4937): pairs two contiguous
// r4_al 192B M4 activation packs against pre-arranged q8_0x32 weight panels.
void gemm_i8i8_m8_k32(const uint8_t * quant_a_ptr,
                      const uint8_t * quant_b_data,
                      float *         c_ptr,
                      size_t          count_n,
                      size_t          k_blks,
                      size_t          ldc) {
    const size_t b_stride = k_blks * (sizeof(ggml_fp16_t) + 32);
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const size_t    nb_real = std::min<size_t>(count_n - ni, 32);
        const uint8_t * b_data  = quant_b_data + ni * b_stride;
        const uint8_t * a_data  = quant_a_ptr;
        const uint8_t * a_data2 = a_data + q8_m4al_blk_size * k_blks;
        float *         dst_c   = c_ptr + ni;
        size_t          bk      = k_blks;

        // Pair two packed M4 groups. Each vmadot produces both halves of an 8x8 tile in adjacent registers.
        asm volatile(
            "vsetvli        t0, zero, e32, m8, ta, ma\n\t"
            "vmv.v.i        v24, 0                 \n\t"
            "vsetvli        t0, zero, e32, m1, ta, ma\n\t"
            "vmv.v.i        v12, 0                 \n\t"
            "vmv.v.i        v13, 0                 \n\t"

            ".align         4                      \n\t"
            "1:                                    \n\t"
            "vle16.v        v15, (%[B])            \n\t"
            "addi           t1, %[A], %[AHDR]      \n\t"
            "addi           t2, %[A2], %[AHDR]     \n\t"
            "vl1r.v         v0, (t1)               \n\t"
            "vl1r.v         v1, (t2)               \n\t"
            "vupack.vv      v2, v0, v1, 1          \n\t"
            "addi           t1, %[B], 64           \n\t"
            "addi           t2, %[B], 576          \n\t"
            "vl4r.v         v4, (t1)               \n\t"
            "vl4r.v         v8, (t2)               \n\t"
            "flw            fa0, 0(%[A])           \n\t"
            "flw            fa1, 4(%[A])           \n\t"
            "flw            fa2, 8(%[A])           \n\t"
            "flw            fa3, 12(%[A])          \n\t"

            "vmv2r.v        v16, v12               \n\t"
            "vmv2r.v        v18, v12               \n\t"
            "vmv2r.v        v20, v12               \n\t"
            "vmv2r.v        v22, v12               \n\t"
            "vmadot         v16, v2, v4, i8        \n\t"
            "vmadot         v18, v2, v6, i8        \n\t"
            "vmadot         v20, v2, v8, i8        \n\t"
            "vmadot         v22, v2, v10, i8       \n\t"
            "flw            fa4, 0(%[A2])          \n\t"
            "flw            fa5, 4(%[A2])          \n\t"
            "flw            fa6, 8(%[A2])          \n\t"
            "flw            fa7, 12(%[A2])         \n\t"
            "vmadot         v16, v3, v5, i8        \n\t"
            "vmadot         v18, v3, v7, i8        \n\t"
            "vmadot         v20, v3, v9, i8        \n\t"
            "vmadot         v22, v3, v11, i8       \n\t"

            "vsetvli        t0, zero, e16, mf2, ta, ma\n\t"
            "vfwcvt.f.f.v   v14, v15               \n\t"
            "vsetvli        t0, zero, e32, m1, ta, ma\n\t"

            "vpack.vv       v0, v16, v18, 2        \n\t"
            "vpack.vv       v2, v20, v22, 2        \n\t"
            "vpack.vv       v4, v17, v19, 2        \n\t"
            "vpack.vv       v6, v21, v23, 2        \n\t"
            "vpack.vv       v16, v0, v2, 3         \n\t"
            "vpack.vv       v18, v1, v3, 3         \n\t"
            "vpack.vv       v20, v4, v6, 3         \n\t"
            "vpack.vv       v22, v5, v7, 3         \n\t"

            "vfcvt.f.x.v    v16, v16               \n\t"
            "vfcvt.f.x.v    v17, v17               \n\t"
            "vfcvt.f.x.v    v18, v18               \n\t"
            "vfcvt.f.x.v    v19, v19               \n\t"
            "vfcvt.f.x.v    v20, v20               \n\t"
            "vfcvt.f.x.v    v21, v21               \n\t"
            "vfcvt.f.x.v    v22, v22               \n\t"
            "vfcvt.f.x.v    v23, v23               \n\t"
            "addi           %[A], %[A], %[ASTEP]   \n\t"
            "addi           %[B], %[B], 1088       \n\t"
            "addi           %[A2], %[A2], %[ASTEP] \n\t"
            "addi           %[BK], %[BK], -1       \n\t"

            // Reuse v0-v7 after packing to round the combined scales before the FMA, as in M4.
            "vfmul.vf       v0, v14, fa0           \n\t"
            "vfmul.vf       v1, v14, fa1           \n\t"
            "vfmul.vf       v2, v14, fa2           \n\t"
            "vfmul.vf       v3, v14, fa3           \n\t"
            "vfmul.vf       v4, v14, fa4           \n\t"
            "vfmul.vf       v5, v14, fa5           \n\t"
            "vfmul.vf       v6, v14, fa6           \n\t"
            "vfmul.vf       v7, v14, fa7           \n\t"

            "vfmacc.vv      v24, v0, v16           \n\t"
            "vfmacc.vv      v25, v1, v17           \n\t"
            "vfmacc.vv      v26, v2, v18           \n\t"
            "vfmacc.vv      v27, v3, v19           \n\t"
            "vfmacc.vv      v28, v4, v20           \n\t"
            "vfmacc.vv      v29, v5, v21           \n\t"
            "vfmacc.vv      v30, v6, v22           \n\t"
            "vfmacc.vv      v31, v7, v23           \n\t"
            "bnez           %[BK], 1b              \n\t"

            "vsetvli        t0, %[NBLKS], e32, m1, ta, ma\n\t"
            "vse32.v        v24, (%[DST])          \n\t"
            "add            t2, %[DST], %[LDC]     \n\t"
            "vse32.v        v25, (t2)              \n\t"
            "add            t2, t2, %[LDC]         \n\t"
            "vse32.v        v26, (t2)              \n\t"
            "add            t2, t2, %[LDC]         \n\t"
            "vse32.v        v27, (t2)              \n\t"
            "add            t2, t2, %[LDC]         \n\t"
            "vse32.v        v28, (t2)              \n\t"
            "add            t2, t2, %[LDC]         \n\t"
            "vse32.v        v29, (t2)              \n\t"
            "add            t2, t2, %[LDC]         \n\t"
            "vse32.v        v30, (t2)              \n\t"
            "add            t2, t2, %[LDC]         \n\t"
            "vse32.v        v31, (t2)              \n\t"
            : [A] "+&r"(a_data), [A2] "+&r"(a_data2), [B] "+&r"(b_data), [BK] "+&r"(bk)
            : [DST] "r"(dst_c), [LDC] "r"(ldc * sizeof(float)), [NBLKS] "r"(nb_real),
              [AHDR] "i"(q8_m4al_hdr_size), [ASTEP] "i"(q8_m4al_blk_size)
            : "t0", "t1", "t2", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
              "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
              "v28", "v29", "v30", "v31", "fa0", "fa1", "fa2", "fa3", "fa4", "fa5", "fa6", "fa7", "memory");
    }
}

void quantize_a_row_i8(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    GGML_ASSERT(blk_len == 32);
    int64_t a_blk_stride = q8_blk_size(blk_len, true);
    size_t  vlenb        = __riscv_vlenb();

    if (vlenb == 128) {
        for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += a_blk_stride) {
            float *   scale_a_ptr = reinterpret_cast<float *>(quant_a_ptr);
            int16_t * a_sum_ptr   = reinterpret_cast<int16_t *>(quant_a_ptr + sizeof(float));
            int8_t *  quant_a_blk = reinterpret_cast<int8_t *>(quant_a_ptr + sizeof(float) + sizeof(int16_t));

            size_t       vl      = __riscv_vsetvl_e32m1(blk_len);
            vfloat32m1_t v_a     = __riscv_vle32_v_f32m1(a_ptr + k, vl);
            vfloat32m1_t v_a_abs = __riscv_vfabs_v_f32m1(v_a, vl);

            vfloat32m1_t tmp       = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vfloat32m1_t v_a_max   = __riscv_vfredmax_vs_f32m1_f32m1(v_a_abs, tmp, vl);
            float        max_abs_a = __riscv_vfmv_f_s_f32m1_f32(v_a_max);

            float scale_a     = max_abs_a / ((1 << 7) - 1);
            float rep_scale_a = scale_a ? 1.0f / scale_a : 0.0f;
            scale_a_ptr[0]    = scale_a;

            vfloat32m1_t v_a_scale    = __riscv_vfmul_vf_f32m1(v_a, rep_scale_a, vl);
            vint16mf2_t  v_a_quant    = __riscv_vfncvt_x_f_w_i16mf2(v_a_scale, vl);
            vint8mf4_t   v_a_quant_i8 = __riscv_vncvt_x_x_w_i8mf4(v_a_quant, vl);

            vint16m1_t tmp_sum = __riscv_vmv_v_x_i16m1(0, vl);
            vint16m1_t v_a_sum = __riscv_vwredsum_vs_i8mf4_i16m1(v_a_quant_i8, tmp_sum, vl);
            int16_t    a_sum   = __riscv_vmv_x_s_i16m1_i16(v_a_sum);
            a_sum_ptr[0]       = -a_sum;

            __riscv_vse8_v_i8mf4(quant_a_blk, v_a_quant_i8, vl);
        }
    } else if (vlenb == 32) {
        for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += a_blk_stride) {
            float *   scale_a_ptr = reinterpret_cast<float *>(quant_a_ptr);
            int16_t * a_sum_ptr   = reinterpret_cast<int16_t *>(quant_a_ptr + sizeof(float));
            int8_t *  quant_a_blk = reinterpret_cast<int8_t *>(quant_a_ptr + sizeof(float) + sizeof(int16_t));

            size_t       vl      = __riscv_vsetvl_e32m4(blk_len);
            vfloat32m4_t v_a     = __riscv_vle32_v_f32m4(a_ptr + k, vl);
            vfloat32m4_t v_a_abs = __riscv_vfabs_v_f32m4(v_a, vl);

            vfloat32m1_t tmp       = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vfloat32m1_t v_a_max   = __riscv_vfredmax_vs_f32m4_f32m1(v_a_abs, tmp, vl);
            float        max_abs_a = __riscv_vfmv_f_s_f32m1_f32(v_a_max);

            float scale_a     = max_abs_a / ((1 << 7) - 1);
            float rep_scale_a = scale_a ? 1.0f / scale_a : 0.0f;
            scale_a_ptr[0]    = scale_a;

            vfloat32m4_t v_a_scale    = __riscv_vfmul_vf_f32m4(v_a, rep_scale_a, vl);
            vint16m2_t   v_a_quant    = __riscv_vfncvt_x_f_w_i16m2(v_a_scale, vl);
            vint8m1_t    v_a_quant_i8 = __riscv_vncvt_x_x_w_i8m1(v_a_quant, vl);

            vint16m1_t tmp_sum = __riscv_vmv_v_x_i16m1(0, vl);
            vint16m1_t v_a_sum = __riscv_vwredsum_vs_i8m1_i16m1(v_a_quant_i8, tmp_sum, vl);
            int16_t    a_sum   = __riscv_vmv_x_s_i16m1_i16(v_a_sum);
            a_sum_ptr[0]       = -a_sum;

            __riscv_vse8_v_i8m1(quant_a_blk, v_a_quant_i8, vl);
        }
    } else {
        quantize_a_nrow_i8_ref<1>(blk_len, a_ptr, count_k, quant_a_ptr);
    }
}

// Ported from spacemit-com/llama.cpp@v0.2.6 (rvv_kernels.cpp:6143-6174): packs 4 rows into r4_al 192B blocks (64B
// header + 4 x 32B payloads).
void quantize_a_4row_i8(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    GGML_ASSERT(blk_len == 32);
    const size_t vlenb = __riscv_vlenb();

    if (vlenb == 128) {
        for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += q8_m4al_blk_size) {
            float *   scale_a_ptr = reinterpret_cast<float *>(quant_a_ptr);
            int16_t * a_sum_ptr   = reinterpret_cast<int16_t *>(quant_a_ptr + sizeof(float) * 4);
            int8_t *  quant_a_blk = reinterpret_cast<int8_t *>(quant_a_ptr + q8_m4al_hdr_size);

            for (size_t mi = 0; mi < 4; mi++) {
                size_t       vl      = __riscv_vsetvl_e32m1(blk_len);
                vfloat32m1_t v_a     = __riscv_vle32_v_f32m1(a_ptr + mi * count_k + k, vl);
                vfloat32m1_t v_a_abs = __riscv_vfabs_v_f32m1(v_a, vl);

                vfloat32m1_t tmp       = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                vfloat32m1_t v_a_max   = __riscv_vfredmax_vs_f32m1_f32m1(v_a_abs, tmp, vl);
                float        max_abs_a = __riscv_vfmv_f_s_f32m1_f32(v_a_max);

                float scale_a     = max_abs_a / ((1 << 7) - 1);
                float rep_scale_a = scale_a ? 1.0f / scale_a : 0.0f;
                scale_a_ptr[mi]   = scale_a;

                vfloat32m1_t v_a_scale    = __riscv_vfmul_vf_f32m1(v_a, rep_scale_a, vl);
                vint16mf2_t  v_a_quant    = __riscv_vfncvt_x_f_w_i16mf2(v_a_scale, vl);
                vint8mf4_t   v_a_quant_i8 = __riscv_vncvt_x_x_w_i8mf4(v_a_quant, vl);

                vint16m1_t tmp_sum = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t v_a_sum = __riscv_vwredsum_vs_i8mf4_i16m1(v_a_quant_i8, tmp_sum, vl);
                int16_t    a_sum   = __riscv_vmv_x_s_i16m1_i16(v_a_sum);
                a_sum_ptr[mi]      = -a_sum;

                __riscv_vse8_v_i8mf4(quant_a_blk + mi * blk_len, v_a_quant_i8, vl);
            }
        }
    } else if (vlenb == 32) {
        for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += q8_m4al_blk_size) {
            float *   scale_a_ptr = reinterpret_cast<float *>(quant_a_ptr);
            int16_t * a_sum_ptr   = reinterpret_cast<int16_t *>(quant_a_ptr + sizeof(float) * 4);
            int8_t *  quant_a_blk = reinterpret_cast<int8_t *>(quant_a_ptr + q8_m4al_hdr_size);

            for (size_t mi = 0; mi < 4; mi++) {
                size_t       vl      = __riscv_vsetvl_e32m4(blk_len);
                vfloat32m4_t v_a     = __riscv_vle32_v_f32m4(a_ptr + mi * count_k + k, vl);
                vfloat32m4_t v_a_abs = __riscv_vfabs_v_f32m4(v_a, vl);

                vfloat32m1_t tmp       = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                vfloat32m1_t v_a_max   = __riscv_vfredmax_vs_f32m4_f32m1(v_a_abs, tmp, vl);
                float        max_abs_a = __riscv_vfmv_f_s_f32m1_f32(v_a_max);

                float scale_a     = max_abs_a / ((1 << 7) - 1);
                float rep_scale_a = scale_a ? 1.0f / scale_a : 0.0f;
                scale_a_ptr[mi]   = scale_a;

                vfloat32m4_t v_a_scale    = __riscv_vfmul_vf_f32m4(v_a, rep_scale_a, vl);
                vint16m2_t   v_a_quant    = __riscv_vfncvt_x_f_w_i16m2(v_a_scale, vl);
                vint8m1_t    v_a_quant_i8 = __riscv_vncvt_x_x_w_i8m1(v_a_quant, vl);

                vint16m1_t tmp_sum = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t v_a_sum = __riscv_vwredsum_vs_i8m1_i16m1(v_a_quant_i8, tmp_sum, vl);
                int16_t    a_sum   = __riscv_vmv_x_s_i16m1_i16(v_a_sum);
                a_sum_ptr[mi]      = -a_sum;

                __riscv_vse8_v_i8m1(quant_a_blk + mi * blk_len, v_a_quant_i8, vl);
            }
        }
    } else {
        quantize_a_nrow_i8_ref<4>(blk_len, a_ptr, count_k, quant_a_ptr);
    }
}

// Ported verbatim from spacemit-com/llama.cpp@a6d4a241 (v0.2.7, rvv_kernels.cpp:6633-6673): symmetric 4-row Q8_0
// activation quantizer for vlenb == 128; keeps four independent row reductions in flight and omits unused row sums.
void quantize_q8_0_m4(const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    constexpr size_t vl   = 32;
    const auto       zero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    auto             scale = [&](vfloat32m1_t x) {
        const auto peak = __riscv_vfredmax_vs_f32m1_f32m1(__riscv_vfabs_v_f32m1(x, vl), zero, vl);
        return __riscv_vfmv_f_s_f32m1_f32(peak) / 127.0f;
    };
    auto pack = [&](int8_t * dst, vfloat32m1_t x, float inv) {
        const auto scaled = __riscv_vfmul_vf_f32m1(x, inv, vl);
        const auto quant  = __riscv_vfncvt_x_f_w_i16mf2(scaled, vl);
        __riscv_vse8_v_i8mf4(dst, __riscv_vncvt_x_x_w_i8mf4(quant, vl), vl);
    };

    for (size_t k = 0; k < count_k; k += vl, quant_a_ptr += q8_m4al_blk_size) {
        auto *      scales = reinterpret_cast<float *>(quant_a_ptr);
        auto *      values = reinterpret_cast<int8_t *>(quant_a_ptr + q8_m4al_hdr_size);
        const auto  x0     = __riscv_vle32_v_f32m1(a_ptr + k, vl);
        const auto  x1     = __riscv_vle32_v_f32m1(a_ptr + k + count_k, vl);
        const auto  x2     = __riscv_vle32_v_f32m1(a_ptr + k + 2 * count_k, vl);
        const auto  x3     = __riscv_vle32_v_f32m1(a_ptr + k + 3 * count_k, vl);
        const float d0     = scale(x0);
        const float d1     = scale(x1);
        const float d2     = scale(x2);
        const float d3     = scale(x3);
        scales[0]          = d0;
        scales[1]          = d1;
        scales[2]          = d2;
        scales[3]          = d3;
        const float i0     = d0 ? 1.0f / d0 : 0.0f;
        const float i1     = d1 ? 1.0f / d1 : 0.0f;
        const float i2     = d2 ? 1.0f / d2 : 0.0f;
        const float i3     = d3 ? 1.0f / d3 : 0.0f;
        pack(values, x0, i0);
        pack(values + vl, x1, i1);
        pack(values + 2 * vl, x2, i2);
        pack(values + 3 * vl, x3, i3);
    }
}

// copied: the q4_0s layout's kernels and packs (SpacemiT's fork, mtmd-backend b847bf396; origin and changes: the
// file's head). The m8 kernel leaves the vector state at e32, m2: its accumulators are copied out by the fork's
// volatile scalar loop

#define HP_AL_MM8(H0, H1, H2, H3, L0, L1, L2, L3, AH, AL, B0, B1, B2, B3, S) \
    "vmadot.hp      " H0 ", " AH ", " B0 ", " S ", 0, i4 \n\t"             \
    "vmadot.hp      " H1 ", " AH ", " B1 ", " S ", 1, i4 \n\t"             \
    "vmadot.hp      " H2 ", " AH ", " B2 ", " S ", 2, i4 \n\t"             \
    "vmadot.hp      " H3 ", " AH ", " B3 ", " S ", 3, i4 \n\t"             \
    "vmadotus.hp    " L0 ", " AL ", " B0 ", " S ", 4, i4 \n\t"             \
    "vmadotus.hp    " L1 ", " AL ", " B1 ", " S ", 5, i4 \n\t"             \
    "vmadotus.hp    " L2 ", " AL ", " B2 ", " S ", 6, i4 \n\t"             \
    "vmadotus.hp    " L3 ", " AL ", " B3 ", " S ", 7, i4 \n\t"

#define HP_AL_LOAD_Y                                   \
    "flh            fa3, 8(t2)                \n\t"    \
    "addi           t3, s5, %[B_SUBBLK_STRIDE]            \n\t"    \
    "vsetvli        t0, x0, e16, mf2          \n\t"    \
    "vle16.v        v13, (t3)                 \n\t"    \
    "addi           t3, t6, %[A_SUBBLK_STRIDE]            \n\t"   \
    "vl1r.v         v25, (t3)                 \n\t"    \
    "addi           t3, s5, %[B_N1_PAYLOAD]  \n\t"    \
    "vl4r.v         v8, (t3)                  \n\t"

#define HP_AL_LOAD_X_NEXT                              \
    "flh            fa0, 16(t2)               \n\t"    \
    "addi           t3, s5, %[B_2SUBBLK_STRIDE] \n\t"  \
    "vsetvli        t0, x0, e16, mf2          \n\t"    \
    "vle16.v        v12, (t3)                 \n\t"    \
    "addi           t3, t6, %[A_LOOP_STEP] \n\t"  \
    "vl1r.v         v24, (t3)                 \n\t"    \
    "addi           t3, s5, %[B_N3_PAYLOAD]   \n\t"    \
    "vl4r.v         v4, (t3)                  \n\t"

#define HP_AL_COMPUTE(FA, FT, BS, AR, NP, NL, NH, B0, B1, B2, B3)                                            \
    "fmul.h         " FT ", " FA ", %[HP16]   \n\t"                                                          \
    "vfmul.vf       v16, " BS ", " FA "       \n\t"                                                          \
    "vfmul.vf       v17, " BS ", " FT "       \n\t"                                                          \
    "vsetvli        t0, x0, e8, m1            \n\t"                                                          \
    "vsrl.vi        v1, " AR ", 4             \n\t"                                                          \
    "vnpack4.vv     " NP ", " AR ", v1, 3     \n\t"                                                          \
    "vpack.vv       v0, v17, v16, 3           \n\t"                                                          \
    "vupack.vv      " NL ", " NP ", " NP ", 2 \n\t"                                                          \
    "vsetvli        t0, x0, e32, m1           \n\t"                                                          \
    HP_AL_MM8("v18", "v19", "v20", "v21", "v22", "v23", "v26", "v27", NH, NL, B0, B1, B2, B3, "v0")

#define HP_AL_COMPUTE_X HP_AL_COMPUTE("fa0", "fa2", "v12", "v24", "v12", "v2", "v3", "v4", "v5", "v6", "v7")
#define HP_AL_COMPUTE_Y HP_AL_COMPUTE("fa3", "fa4", "v13", "v25", "v13", "v14", "v15", "v8", "v9", "v10", "v11")

void gemm_kernel_i8i4_hp_al_m4(const uint8_t * quant_a_ptr,
                               const uint8_t * quant_b_data,
                               float *         c_ptr,
                               size_t          count_n,
                               size_t          k_blks,
                               size_t          ldc) {
    constexpr size_t NB_COLS                = 32;
    constexpr size_t NB_ROWS                = 4;
    constexpr size_t k_subblk_len           = 32;
    constexpr size_t K_SUBBLKS_PER_SUPERBLK = q4_0_k_block / k_subblk_len;  // flagos: BLOCK_QNK_LEN
    constexpr size_t b_scale_bytes          = NB_COLS * sizeof(_Float16);
    constexpr size_t b_subblk_payload       = NB_COLS * k_subblk_len / 2 * sizeof(uint8_t);
    constexpr size_t b_subblk_stride        = b_scale_bytes + b_subblk_payload;
    constexpr size_t b_superblk_stride      = b_subblk_stride * K_SUBBLKS_PER_SUPERBLK;
    // A group order: K32 data lanes, subblock scales, a_sum[row][subblock], average scales.
    constexpr size_t a_data_bytes           = K_SUBBLKS_PER_SUPERBLK * NB_ROWS * k_subblk_len * sizeof(int8_t);
    constexpr size_t a_scale_bytes          = K_SUBBLKS_PER_SUPERBLK * NB_ROWS * sizeof(_Float16);
    constexpr size_t a_sum_bytes            = NB_ROWS * K_SUBBLKS_PER_SUPERBLK * sizeof(_Float16);
    constexpr size_t a_scale_avg_bytes      = NB_ROWS * sizeof(_Float16);
    constexpr size_t a_scale_off            = a_data_bytes;
    constexpr size_t a_sum_off              = a_scale_off + a_scale_bytes;
    constexpr size_t a_scale_avg_off        = a_sum_off + a_sum_bytes - a_scale_off;
    constexpr size_t a_group_alignment      = 64;
    constexpr size_t a_group_bytes          = a_data_bytes + a_scale_bytes + a_sum_bytes + a_scale_avg_bytes;
    static_assert(q8_hp_m4al_blk_size ==
                  (a_group_bytes + a_group_alignment - 1) / a_group_alignment * a_group_alignment,
                  "A payload, scales/sums and average scales with alignment padding");
    constexpr size_t b_2subblk_stride       = 2 * b_subblk_stride;
    constexpr size_t b_next_payload         = b_subblk_stride + b_scale_bytes;
    constexpr size_t b_3rd_payload          = 2 * b_subblk_stride + b_scale_bytes;
    constexpr size_t a_subblk_stride        = NB_ROWS * k_subblk_len * sizeof(int8_t);
    constexpr size_t a_loop_step            = 2 * a_subblk_stride;
    constexpr size_t a_grp_tail_step        = q8_hp_m4al_blk_size - (K_SUBBLKS_PER_SUPERBLK / 2 - 1) * a_loop_step;

    const size_t   b_tile_stride = k_blks * b_superblk_stride;
    const _Float16 hp_scale_16   = (_Float16) 16.0f;

    for (size_t ni = 0; ni + NB_COLS <= count_n; ni += NB_COLS) {
        const uint8_t * b_tile = quant_b_data + (ni / NB_COLS) * b_tile_stride;
        float *         dst_c  = c_ptr + ni;

        asm volatile(
            "mv             t5, %[BK]                 \n\t"
            "mv             t6, %[A]                  \n\t"
            "mv             s5, %[B]                  \n\t"
            "vsetvli        t0, x0, e32, m1           \n\t"
            "vmv.v.i        v28, 0                    \n\t"
            "vmv.v.i        v29, 0                    \n\t"
            "vmv.v.i        v30, 0                    \n\t"
            "vmv.v.i        v31, 0                    \n\t"

            ".align 4                                 \n\t"
            "_HPAL_BLK%=:                             \n\t"
            "addi           t2, t6, %[A_SCALE_OFF]       \n\t"
            "flh            fa1, %[A_SCALE_AVG_OFF](t2) \n\t"
            "vsetvli        t0, x0, e32, m1           \n\t"
            "vmv.v.i        v18, 0                    \n\t"
            "vmv.v.i        v19, 0                    \n\t"
            "vmv.v.i        v20, 0                    \n\t"
            "vmv.v.i        v21, 0                    \n\t"
            "vmv.v.i        v22, 0                    \n\t"
            "vmv.v.i        v23, 0                    \n\t"
            "vmv.v.i        v26, 0                    \n\t"
            "vmv.v.i        v27, 0                    \n\t"
            "li             t4, 3                     \n\t"
            "flh            fa0, 0(t2)                \n\t"
            "vsetvli        t0, x0, e16, mf2          \n\t"
            "vle16.v        v12, (s5)                 \n\t"
            "vl1r.v         v24, (t6)                 \n\t"
            "addi           t3, s5, %[B_SCALE_BYTES]  \n\t"
            "vl4r.v         v4, (t3)                  \n\t"

            "_HPAL_SUB%=:                             \n\t"
            HP_AL_LOAD_Y
            HP_AL_COMPUTE_X
            HP_AL_LOAD_X_NEXT
            HP_AL_COMPUTE_Y
            "addi           t6, t6, 256               \n\t"
            "addi           t2, t2, 16                \n\t"
            "addi           s5, s5, %[B_2SUBBLK_STRIDE] \n\t"
            "addi           t4, t4, -1                \n\t"
            "bgtz           t4, _HPAL_SUB%=           \n\t"

            HP_AL_LOAD_Y
            HP_AL_COMPUTE_X
            "vsetvli        t0, x0, e16, mf2          \n\t"
            HP_AL_COMPUTE_Y
            "addi           t6, t6, %[A_GRP_TAIL_STEP] \n\t"
            "addi           s5, s5, %[B_2SUBBLK_STRIDE] \n\t"

            "vsetvli        t0, x0, e16, m1           \n\t"
            "vfadd.vv       v18, v18, v22             \n\t"
            "vfadd.vv       v19, v19, v23             \n\t"
            "vfadd.vv       v20, v20, v26             \n\t"
            "vfadd.vv       v21, v21, v27             \n\t"
            "vpack.vv       v8, v18, v19, 1           \n\t"
            "vpack.vv       v12, v20, v21, 1          \n\t"
            "vpack.vv       v26, v8, v12, 2           \n\t"
            "vfwmacc.vf     v28, fa1, v26             \n\t"
            "vfwmacc.vf     v30, fa1, v27             \n\t"

            "addi           t5, t5, -1                \n\t"
            "bgtz           t5, _HPAL_BLK%=           \n\t"

            "vsetvli        t0, x0, e32, m1           \n\t"
            "add            t2, %[LDC], %[DST]        \n\t"
            "vse32.v        v28, (%[DST])             \n\t"
            "add            t3, %[LDC], t2            \n\t"
            "vse32.v        v29, (t2)                 \n\t"
            "add            t2, %[LDC], t3            \n\t"
            "vse32.v        v30, (t3)                 \n\t"
            "vse32.v        v31, (t2)                 \n\t"
            :
            : [A] "r"(quant_a_ptr), [B] "r"(b_tile), [DST] "r"(dst_c), [LDC] "r"(ldc * 4), [BK] "r"(k_blks),
              [HP16] "f"(hp_scale_16), [A_SCALE_OFF] "i"(a_scale_off), [A_SCALE_AVG_OFF] "i"(a_scale_avg_off),
              [B_SCALE_BYTES] "i"(b_scale_bytes), [B_SUBBLK_STRIDE] "i"(b_subblk_stride),
              [B_2SUBBLK_STRIDE] "i"(b_2subblk_stride), [B_N1_PAYLOAD] "i"(b_next_payload),
              [B_N3_PAYLOAD] "i"(b_3rd_payload), [A_SUBBLK_STRIDE] "i"(a_subblk_stride),
              [A_LOOP_STEP] "i"(a_loop_step), [A_GRP_TAIL_STEP] "i"(a_grp_tail_step)
            : "t0", "t2", "t3", "t4", "t5", "t6", "s5", "fa0", "fa1", "fa2", "fa3", "fa4", "v0", "v1", "v2", "v3",
              "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18",
              "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory");
    }
}

#undef HP_AL_COMPUTE_Y
#undef HP_AL_COMPUTE_X
#undef HP_AL_COMPUTE
#undef HP_AL_LOAD_X_NEXT
#undef HP_AL_LOAD_Y
#undef HP_AL_MM8

#define M8_SCALE(OFF_T2, OFF_S5)                              \
    "flh            fa0, " OFF_T2 "(t2)       \n\t"           \
    "fmul.h         fa2, fa0, %[HP16]         \n\t"           \
    "addi           t3, s5, " OFF_S5 "        \n\t"           \
    "vsetvli        t0, x0, e16, mf2          \n\t"           \
    "vle16.v        v1, (t3)                  \n\t"           \
    "vfmul.vf       v2, v1, fa0               \n\t"           \
    "vfmul.vf       v3, v1, fa2               \n\t"           \
    "vsetvli        t0, x0, e8, m1            \n\t"           \
    "vpack.vv       v0, v3, v2, 3             \n\t"           \
    "vsetvli        t0, x0, e32, m1           \n\t"
#define M8_MM(AL, AH, B0, B1, B2, B3)                         \
    "vmadot.hp      v16, " AH ", " B0 ", v0, 0, i4 \n\t"      \
    "vmadot.hp      v17, " AH ", " B1 ", v0, 1, i4 \n\t"      \
    "vmadot.hp      v18, " AH ", " B2 ", v0, 2, i4 \n\t"      \
    "vmadot.hp      v19, " AH ", " B3 ", v0, 3, i4 \n\t"      \
    "vmadotus.hp    v20, " AL ", " B0 ", v0, 4, i4 \n\t"      \
    "vmadotus.hp    v21, " AL ", " B1 ", v0, 5, i4 \n\t"      \
    "vmadotus.hp    v22, " AL ", " B2 ", v0, 6, i4 \n\t"      \
    "vmadotus.hp    v23, " AL ", " B3 ", v0, 7, i4 \n\t"
#define M8_LOAD(OA, OA2, OB, AL, AH, B0)                      \
    "addi           t3, t6, " OA "            \n\t"           \
    "vl1r.v         " AL ", (t3)              \n\t"           \
    "addi           t3, t6, " OA2 "           \n\t"           \
    "vl1r.v         " AH ", (t3)              \n\t"           \
    "addi           t3, s5, " OB "            \n\t"           \
    "vl4r.v         " B0 ", (t3)              \n\t"

void gemm_kernel_i8i4_hp_al_m8(const uint8_t * quant_a_ptr,
                               const uint8_t * quant_b_data,
                               float *         c_ptr,
                               size_t          count_n,
                               size_t          k_blks,
                               size_t          ldc) {
    constexpr size_t NB_COLS                 = 32;
    constexpr size_t NB_ROWS                 = 8;
    constexpr size_t k_subblk_len            = 32;
    constexpr size_t K_SUBBLKS_PER_SUPERBLK  = q4_0_k_block / k_subblk_len;  // flagos: BLOCK_QNK_LEN
    constexpr size_t b_scale_bytes           = NB_COLS * sizeof(_Float16);
    constexpr size_t b_subblk_payload        = NB_COLS * k_subblk_len / 2 * sizeof(uint8_t);
    constexpr size_t b_subblk_stride         = b_scale_bytes + b_subblk_payload;
    constexpr size_t b_superblk_stride       = b_subblk_stride * K_SUBBLKS_PER_SUPERBLK;
    constexpr size_t a_data_bytes            = K_SUBBLKS_PER_SUPERBLK * NB_ROWS * k_subblk_len * sizeof(int8_t);
    constexpr size_t a_scale_bytes           = K_SUBBLKS_PER_SUPERBLK * sizeof(_Float16);
    constexpr size_t a_scale_avg_bytes       = sizeof(_Float16);
    constexpr size_t a_scale_off             = a_data_bytes;
    constexpr size_t b_2subblk_stride        = 2 * b_subblk_stride;
    constexpr size_t b_next_payload          = b_subblk_stride + b_scale_bytes;
    constexpr size_t b_3rd_payload           = 2 * b_subblk_stride + b_scale_bytes;
    // A stores eight 16-byte low-nibble lanes, then eight high-nibble lanes per K32 block.
    constexpr size_t a_hi_lane_off           = NB_ROWS * (k_subblk_len / 2) * sizeof(uint8_t);
    constexpr size_t a_subblk_stride         = 2 * a_hi_lane_off;
    constexpr size_t a_subblk_stride_plus_hi = a_subblk_stride + a_hi_lane_off;
    constexpr size_t a_loop_step             = 2 * a_subblk_stride;
    constexpr size_t a_grp_tail_step         = q8_hp_m8_blk_size - (K_SUBBLKS_PER_SUPERBLK / 2 - 1) * a_loop_step;
    constexpr size_t a_loop_step_plus_hi     = a_loop_step + a_hi_lane_off;
    constexpr size_t a_group_alignment       = 128;
    constexpr size_t a_group_bytes           = a_data_bytes + a_scale_bytes + a_scale_avg_bytes;
    static_assert(q8_hp_m8_blk_size ==
                  (a_group_bytes + a_group_alignment - 1) / a_group_alignment * a_group_alignment,
                  "A payload, shared subblock scales and average scale with alignment padding");

    const size_t   b_tile_stride = k_blks * b_superblk_stride;
    const _Float16 hp_scale_16   = (_Float16) 16.0f;
    alignas(128) float acc[4][64];

    for (size_t ni = 0; ni + NB_COLS <= count_n; ni += NB_COLS) {
        const uint8_t * b_tile = quant_b_data + (ni / NB_COLS) * b_tile_stride;

        asm volatile(
            "mv             t5, %[BK]                 \n\t"
            "mv             t6, %[A]                  \n\t"
            "mv             s5, %[B]                  \n\t"
            "vsetvli        t0, x0, e32, m2           \n\t"
            "vmv.v.i        v8, 0                     \n\t"
            "vmv.v.i        v10, 0                    \n\t"
            "vmv.v.i        v12, 0                    \n\t"
            "vmv.v.i        v14, 0                    \n\t"
            ".align 4                                 \n\t"
            "_HPM8_BLK%=:                             \n\t"
            "addi           t2, t6, %[A_SCALE_OFF] - 1   \n\t"  // Split +2048 to fit signed 12-bit immediates.
            "addi           t2, t2, 1                 \n\t"
            "flh            fa1, 16(t2)               \n\t"  // scale[8]: group average.
            "vsetvli        t0, x0, e16, m1           \n\t"
            "vmv.v.i        v16, 0                    \n\t"
            "vmv.v.i        v17, 0                    \n\t"
            "vmv.v.i        v18, 0                    \n\t"
            "vmv.v.i        v19, 0                    \n\t"
            "vmv.v.i        v20, 0                    \n\t"
            "vmv.v.i        v21, 0                    \n\t"
            "vmv.v.i        v22, 0                    \n\t"
            "vmv.v.i        v23, 0                    \n\t"
            "li             t4, 3                     \n\t"
            M8_LOAD("0", "%[A_HI_LANE_OFF]", "%[B_SCALE_BYTES]", "v24", "v25", "v4")
            "_HPM8_SUB%=:                             \n\t"
            M8_LOAD("%[A_SUBBLK_STRIDE]", "%[A_SUBBLK_STRIDE_PLUS_HI]", "%[B_NEXT_PAYLOAD]", "v26", "v27", "v28")
            M8_SCALE("0", "0")
            M8_MM("v24", "v25", "v4", "v5", "v6", "v7")
            M8_LOAD("%[A_LOOP_STEP]", "%[A_LOOP_STEP_PLUS_HI]", "%[B_3RD_PAYLOAD]", "v24", "v25", "v4")
            M8_SCALE("2", "%[B_SUBBLK_STRIDE]")
            M8_MM("v26", "v27", "v28", "v29", "v30", "v31")
            "addi           t6, t6, %[A_LOOP_STEP]   \n\t"
            "addi           t2, t2, 4                 \n\t"
            "addi           s5, s5, %[B_2SUBBLK_STRIDE] \n\t"
            "addi           t4, t4, -1                \n\t"
            "bgtz           t4, _HPM8_SUB%=           \n\t"
            M8_LOAD("%[A_SUBBLK_STRIDE]", "%[A_SUBBLK_STRIDE_PLUS_HI]", "%[B_NEXT_PAYLOAD]", "v26", "v27", "v28")
            M8_SCALE("0", "0")
            M8_MM("v24", "v25", "v4", "v5", "v6", "v7")
            M8_SCALE("2", "%[B_SUBBLK_STRIDE]")
            M8_MM("v26", "v27", "v28", "v29", "v30", "v31")
            "addi           t6, t6, %[A_GRP_TAIL_STEP] \n\t"
            "addi           s5, s5, %[B_2SUBBLK_STRIDE] \n\t"
            "vsetvli        t0, x0, e16, m1           \n\t"
            "vfadd.vv       v16, v16, v20             \n\t"
            "vfadd.vv       v17, v17, v21             \n\t"
            "vfadd.vv       v18, v18, v22             \n\t"
            "vfadd.vv       v19, v19, v23             \n\t"
            "vfwmacc.vf     v8, fa1, v16              \n\t"
            "vfwmacc.vf     v10, fa1, v17             \n\t"
            "vfwmacc.vf     v12, fa1, v18             \n\t"
            "vfwmacc.vf     v14, fa1, v19             \n\t"
            "addi           t5, t5, -1                \n\t"
            "bgtz           t5, _HPM8_BLK%=           \n\t"
            "vsetvli        t0, x0, e32, m2           \n\t"
            "vse32.v        v8, (%[ACC])              \n\t"
            "addi           t3, %[ACC], 256           \n\t"
            "vse32.v        v10, (t3)                 \n\t"
            "addi           t3, %[ACC], 512           \n\t"
            "vse32.v        v12, (t3)                 \n\t"
            "addi           t3, %[ACC], 768           \n\t"
            "vse32.v        v14, (t3)                 \n\t"
            :
            : [A] "r"(quant_a_ptr), [B] "r"(b_tile), [BK] "r"(k_blks), [HP16] "f"(hp_scale_16), [ACC] "r"(&acc[0][0]),
              [A_SCALE_OFF] "i"(a_scale_off), [A_HI_LANE_OFF] "i"(a_hi_lane_off), [A_GRP_TAIL_STEP] "i"(a_grp_tail_step),
              [A_LOOP_STEP] "i"(a_loop_step), [A_LOOP_STEP_PLUS_HI] "i"(a_loop_step_plus_hi),
              [A_SUBBLK_STRIDE] "i"(a_subblk_stride), [A_SUBBLK_STRIDE_PLUS_HI] "i"(a_subblk_stride_plus_hi),
              [B_SCALE_BYTES] "i"(b_scale_bytes), [B_SUBBLK_STRIDE] "i"(b_subblk_stride),
              [B_NEXT_PAYLOAD] "i"(b_next_payload), [B_3RD_PAYLOAD] "i"(b_3rd_payload),
              [B_2SUBBLK_STRIDE] "i"(b_2subblk_stride)
            : "t0", "t2", "t3", "t4", "t5", "t6", "s5", "fa0", "fa1", "fa2", "v0", "v1", "v2", "v3", "v4", "v5",
              "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20",
              "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory");

        for (size_t r = 0; r < 8; ++r) {
            float * c_row = c_ptr + r * ldc + ni;
            for (size_t g = 0; g < 4; ++g)
                for (size_t i = 0; i < 8; ++i)
                    c_row[g * 8 + i] = *(const volatile float *) &acc[g][r * 8 + i];
        }
    }
}

#undef M8_LOAD
#undef M8_MM
#undef M8_SCALE

void gemm_kernel_i8i4_hp_al_m1(const uint8_t * quant_a_ptr,
                               const uint8_t * quant_b_data,
                               float *         c_ptr,
                               size_t          count_n,
                               size_t          k_blks) {
    constexpr size_t NB_COLS                = 32;
    constexpr size_t k_subblk_len           = 32;
    constexpr size_t K_SUBBLKS_PER_SUPERBLK = q4_0_k_block / k_subblk_len;  // flagos: BLOCK_QNK_LEN
    constexpr size_t b_scale_bytes          = NB_COLS * sizeof(_Float16);
    constexpr size_t b_subblk_payload       = NB_COLS * k_subblk_len / 2 * sizeof(uint8_t);
    constexpr size_t b_subblk_stride        = b_scale_bytes + b_subblk_payload;
    constexpr size_t b_superblk_stride      = b_subblk_stride * K_SUBBLKS_PER_SUPERBLK;
    // A K256 row: 8 x [FP16 scale, 32-byte data], FP16 a_sum[8], FP16 average scale.
    constexpr size_t a_sum_off              = K_SUBBLKS_PER_SUPERBLK * (sizeof(_Float16) + k_subblk_len * sizeof(int8_t));
    constexpr size_t a_scale_avg_off        = a_sum_off + K_SUBBLKS_PER_SUPERBLK * sizeof(_Float16);
    constexpr size_t a_row_blk_stride       = a_scale_avg_off + sizeof(_Float16);

    const size_t b_tile_stride = k_blks * b_superblk_stride;

    for (size_t ni = 0; ni < count_n; ni += 32) {
        uint8_t * b_data = (uint8_t *) quant_b_data + (ni / NB_COLS) * b_tile_stride;
        int8_t *  a_data = (int8_t *) quant_a_ptr;
        float *   dst_c  = c_ptr + ni;

        asm volatile(
            "vsetvli        t0, x0, e16, m1         \n\t"
            "vxor.vv        v31, v31, v31           \n\t"
            "mv             t4, %[BK]               \n\t"
            "li             t0, 0x4c00              \n\t"
            "fmv.h.x        fa0, t0                 \n\t"

            ".align 4                               \n\t"
            "BLK_LOOP%=:                            \n\t"
            "li             t5, 8                   \n\t"
            "flh            ft1, %[A_SCALE_AVG_OFF](%[A])          \n\t"

            "vsetvli        t0, x0, e16, m1         \n\t"
            "vxor.vv        v16, v18, v18           \n\t"
            "vxor.vv        v17, v18, v18           \n\t"
            "vxor.vv        v18, v18, v18           \n\t"
            "vxor.vv        v19, v18, v18           \n\t"

            "INNER_BLK_LOOP%=:                      \n\t"
            "flh            ft0, (%[A])             \n\t"
            "addi           %[A], %[A], 2           \n\t"
            "vsetvli        t0, x0, e8, mf4         \n\t"
            "vle8.v         v3, (%[A])              \n\t"
            "addi           %[A], %[A], 32          \n\t"

            "vsetvli        t0, x0, e16, mf2        \n\t"
            "vle16.v        v8, (%[B])              \n\t"
            "addi           %[B], %[B], %[B_SCALE_BYTES] \n\t"
            "vl4r.v         v4, (%[B])              \n\t"
            "addi           %[B], %[B], %[B_PAYLOAD] \n\t"
            "vfmul.vf       v8, v8, ft0             \n\t"
            "vfmul.vf       v9, v8, fa0             \n\t"

            "vsetvli        t0, x0, e8, m1          \n\t"
            "vpack.vv       v0, v8, v9, 3           \n\t"
            "vsrl.vi        v28, v3, 4              \n\t"

            "vsetvli        t0, x0, e16, m1         \n\t"
            "vnpack4.vv     v2, v3, v3, 3           \n\t"
            "vnpack4.vv     v3, v28, v28, 3         \n\t"

            "vsetvli        t0, x0, e16, m1         \n\t"
            "vmadot.hp      v16, v3, v4, v0, 4, i4  \n\t"
            "vmadot.hp      v17, v3, v5, v0, 5, i4  \n\t"
            "vmadot.hp      v18, v3, v6, v0, 6, i4  \n\t"
            "vmadot.hp      v19, v3, v7, v0, 7, i4  \n\t"
            "vmadotus.hp    v16, v2, v4, v0, 0, i4  \n\t"
            "vmadotus.hp    v17, v2, v5, v0, 1, i4  \n\t"
            "vmadotus.hp    v18, v2, v6, v0, 2, i4  \n\t"
            "vmadotus.hp    v19, v2, v7, v0, 3, i4  \n\t"

            "addi           t5, t5, -1              \n\t"
            "bgtz           t5, INNER_BLK_LOOP%=    \n\t"

            "vpack.vv       v8, v16, v17, 1         \n\t"
            "vpack.vv       v12, v18, v19, 1        \n\t"
            "vpack.vv       v20, v8, v12, 2         \n\t"

            "vsetvli        t0, x0, e16, mf2        \n\t"
            "addi           t4, t4, -1              \n\t"
            "vfwmacc.vf     v31, ft1, v20           \n\t"

            "addi           %[A], %[A], %[A_ROW_TAIL] \n\t"

            "bgtz           t4, BLK_LOOP%=          \n\t"

            "vsetvli        t0, x0, e32, m1         \n\t"
            "vse32.v        v31, (%[DST])           \n\t"
            : [A] "+r"(a_data), [B] "+r"(b_data)
            : [DST] "r"(dst_c), [BK] "r"(k_blks), [A_SCALE_AVG_OFF] "i"(a_scale_avg_off),
              [B_SCALE_BYTES] "i"(b_scale_bytes), [B_PAYLOAD] "i"(b_subblk_payload),
              [A_ROW_TAIL] "i"(a_row_blk_stride - a_sum_off)
            : "t0", "t4", "t5", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
              "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
              "v29", "v30", "v31", "fa0", "ft0", "ft1", "memory");
    }
}

void quantize_a_i8_r4_hp_al(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    constexpr size_t k_subblk_len = 32;
    constexpr size_t subblk_count = 256 / k_subblk_len;
    constexpr size_t data_bytes   = subblk_count * 4 * k_subblk_len;
    constexpr size_t old_stride   = q8_hp_blk_size(256, true, true) * 4;
    constexpr size_t old_subblk   = q8_hp_blk_size(k_subblk_len, false, false) * 4;
    constexpr size_t trailer      = old_stride - subblk_count * old_subblk;
    static_assert(data_bytes + subblk_count * 8 == subblk_count * old_subblk, "trailer offset must not move");
    GGML_ASSERT(blk_len == 256);

    // flagos: the fork's stable factor 0.1 not taken: scale / avg and avg stored (the file's head)

    if (__riscv_vlenb() == 128) {
        float scale_temp[subblk_count];
        for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += q8_hp_m4al_blk_size) {
            _Float16 * a_sum_ptr     = reinterpret_cast<_Float16 *>(quant_a_ptr + subblk_count * old_subblk);
            _Float16 * scale_avg_ptr = reinterpret_cast<_Float16 *>(quant_a_ptr + old_stride - sizeof(_Float16) * 4);
            float      scale_avg     = 0.0f;

            for (size_t kk = 0; kk < subblk_count; ++kk) {
                size_t       vl = __riscv_vsetvl_e32m1(k_subblk_len);
                vfloat32m1_t v_max_abs =
                    __riscv_vfabs_v_f32m1(__riscv_vle32_v_f32m1(a_ptr + k + kk * k_subblk_len, vl), vl);
                for (size_t r = 1; r < 4; ++r) {
                    vfloat32m1_t v = __riscv_vle32_v_f32m1(a_ptr + r * count_k + k + kk * k_subblk_len, vl);
                    v_max_abs      = __riscv_vfmax_vv_f32m1(v_max_abs, __riscv_vfabs_v_f32m1(v, vl), vl);
                }
                vfloat32m1_t tmp       = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                vfloat32m1_t v_a_max   = __riscv_vfredmax_vs_f32m1_f32m1(v_max_abs, tmp, vl);
                float        max_abs_a = __riscv_vfmv_f_s_f32m1_f32(v_a_max);

                scale_temp[kk] = max_abs_a / ((1 << 7) - 1);
                scale_avg += scale_temp[kk];
            }

            scale_avg /= subblk_count;
            const float scale_factor = scale_avg ? 1.0f / scale_avg : 0.0f;
            scale_avg_ptr[0]         = static_cast<_Float16>(scale_avg);

            for (size_t kk = 0; kk < subblk_count; ++kk) {
                _Float16 * scale_a_ptr = reinterpret_cast<_Float16 *>(quant_a_ptr + data_bytes + kk * 8);
                int8_t *   quant_a_blk = reinterpret_cast<int8_t *>(quant_a_ptr + kk * 4 * k_subblk_len);

                const float rep_scale_a = scale_temp[kk] ? 1.0f / scale_temp[kk] : 0.0f;
                scale_a_ptr[0]          = static_cast<_Float16>(scale_temp[kk] * scale_factor);

                for (size_t r = 0; r < 4; ++r) {
                    size_t       vl = __riscv_vsetvl_e32m1(k_subblk_len);
                    vfloat32m1_t v_a =
                        __riscv_vle32_v_f32m1(a_ptr + r * count_k + k + kk * k_subblk_len, vl);
                    vfloat32m1_t v_a_scale    = __riscv_vfmul_vf_f32m1(v_a, rep_scale_a, vl);
                    vint16mf2_t  v_a_quant    = __riscv_vfncvt_x_f_w_i16mf2(v_a_scale, vl);
                    vint8mf4_t   v_a_quant_i8 = __riscv_vncvt_x_x_w_i8mf4(v_a_quant, vl);

                    vint16m1_t tmp_sum = __riscv_vmv_v_x_i16m1(0, vl);
                    vint16m1_t v_a_sum = __riscv_vwredsum_vs_i8mf4_i16m1(v_a_quant_i8, tmp_sum, vl);
                    a_sum_ptr[r * subblk_count + kk] =
                        static_cast<_Float16>(-__riscv_vmv_x_s_i16m1_i16(v_a_sum)) * static_cast<_Float16>(8.0f);

                    __riscv_vse8_v_i8mf4(quant_a_blk + r * k_subblk_len, v_a_quant_i8, vl);
                }
            }
        }
    } else {
        uint8_t tmp[old_stride];
        for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += q8_hp_m4al_blk_size) {
            float a_blk[4 * 256];
            for (size_t r = 0; r < 4; ++r) {
                memcpy(a_blk + r * 256, a_ptr + r * count_k + k, 256 * sizeof(float));
            }
            quantize_a_4row_i8_hp(blk_len, a_blk, 256, tmp);  // flagos: the fork's quantize_a_i8_r4_hp
            for (size_t kk = 0; kk < subblk_count; ++kk) {
                memcpy(quant_a_ptr + kk * 128, tmp + kk * old_subblk + 8, 128);
                memcpy(quant_a_ptr + data_bytes + kk * 8, tmp + kk * old_subblk, 8);
            }
            memcpy(quant_a_ptr + subblk_count * old_subblk, tmp + subblk_count * old_subblk, trailer);
        }
    }
}

void quantize_a_i8_r8_hp(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    constexpr size_t k_subblk_len = 32;
    constexpr size_t subblk_count = 256 / k_subblk_len;
    constexpr size_t a_scale_off  = 8 * 8 * k_subblk_len;  // FP16 scales follow all eight K32 payloads.
    GGML_ASSERT(blk_len == 256);

    // flagos: the fork's stable factor 0.1 not taken: scale / avg and avg stored (the file's head)
    float       scale_temp[subblk_count];

    for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += q8_hp_m8_blk_size) {
        _Float16 * scale_ptr = reinterpret_cast<_Float16 *>(quant_a_ptr + a_scale_off);
        float      scale_avg = 0.0f;

        for (size_t kk = 0; kk < subblk_count; ++kk) {
            const size_t vl        = __riscv_vsetvl_e32m1(k_subblk_len);
            vfloat32m1_t v_max_abs = __riscv_vfabs_v_f32m1(__riscv_vle32_v_f32m1(a_ptr + k + kk * k_subblk_len, vl), vl);
            for (size_t r = 1; r < 8; ++r) {
                vfloat32m1_t v = __riscv_vle32_v_f32m1(a_ptr + r * count_k + k + kk * k_subblk_len, vl);
                v_max_abs      = __riscv_vfmax_vv_f32m1(v_max_abs, __riscv_vfabs_v_f32m1(v, vl), vl);
            }
            vfloat32m1_t v_a_max = __riscv_vfredmax_vs_f32m1_f32m1(v_max_abs, __riscv_vfmv_v_f_f32m1(0.0f, vl), vl);
            scale_temp[kk]       = __riscv_vfmv_f_s_f32m1_f32(v_a_max) / ((1 << 7) - 1);
            scale_avg += scale_temp[kk];
        }

        scale_avg /= subblk_count;
        const float scale_factor = scale_avg ? 1.0f / scale_avg : 0.0f;
        scale_ptr[8]             = static_cast<_Float16>(scale_avg);

        for (size_t kk = 0; kk < subblk_count; ++kk) {
            const float rep_scale_a = scale_temp[kk] ? 1.0f / scale_temp[kk] : 0.0f;
            scale_ptr[kk]           = static_cast<_Float16>(scale_temp[kk] * scale_factor);
            uint8_t * lo            = quant_a_ptr + kk * 256;
            uint8_t * hi            = lo + 128;

            for (size_t r = 0; r < 8; ++r) {
                size_t       vl  = __riscv_vsetvl_e32m1(k_subblk_len);
                vfloat32m1_t v_a = __riscv_vfmul_vf_f32m1(
                    __riscv_vle32_v_f32m1(a_ptr + r * count_k + k + kk * k_subblk_len, vl), rep_scale_a, vl);
                vuint32mf2_t x = __riscv_vreinterpret_v_u16mf2_u32mf2(
                    __riscv_vreinterpret_v_i16mf2_u16mf2(__riscv_vfncvt_x_f_w_i16mf2(v_a, vl)));
                vl             = __riscv_vsetvl_e32mf2(k_subblk_len / 2);
                vuint32mf2_t l = __riscv_vor_vv_u32mf2(__riscv_vand_vx_u32mf2(x, 0xF, vl),
                                                       __riscv_vand_vx_u32mf2(__riscv_vsrl_vx_u32mf2(x, 12, vl), 0xF0, vl), vl);
                vuint32mf2_t h = __riscv_vor_vv_u32mf2(__riscv_vand_vx_u32mf2(__riscv_vsrl_vx_u32mf2(x, 4, vl), 0xF, vl),
                                                       __riscv_vand_vx_u32mf2(__riscv_vsrl_vx_u32mf2(x, 16, vl), 0xF0, vl), vl);
                __riscv_vse8_v_u8mf8(lo + r * 16, __riscv_vnsrl_wx_u8mf8(__riscv_vnsrl_wx_u16mf4(l, 0, vl), 0, vl), vl);
                __riscv_vse8_v_u8mf8(hi + r * 16, __riscv_vnsrl_wx_u8mf8(__riscv_vnsrl_wx_u16mf4(h, 0, vl), 0, vl), vl);
            }
        }
    }
}

}  // namespace

#endif  // GGML_FLAGOS_SPACEMIT_IME2

//
// new: dispatch and the inverse repack
//

bool have_ime() {
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    return true;
#else
    return false;
#endif
}

void q4_0_quantize_row(const float * a, size_t count_k, uint8_t * qa, bool reference) {
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    if (!reference) {
        quantize_a_row_i8_hp(q4_0_k_block, a, count_k, qa);
        return;
    }
#endif
    quantize_a_nrow_i8_hp_ref<1>(q4_0_k_block, a, count_k, qa);
}

void q4_0_quantize_4rows(const float * a, size_t count_k, uint8_t * qa, bool reference) {
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    if (!reference) {
        quantize_a_4row_i8_hp(q4_0_k_block, a, count_k, qa);
        return;
    }
#endif
    quantize_a_nrow_i8_hp_ref<4>(q4_0_k_block, a, count_k, qa);
}

// same contract as gemm_kernel_i8i4_hp (ime2_kernels.cpp:5611): 4 rows when at least 4 remain, else 1
size_t q4_0_gemm(const uint8_t * qa, const uint8_t * qb, float * c, size_t count_m, size_t count_n, size_t k_blocks,
                 size_t ldc, bool reference) {
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    if (!reference) {
        if (count_m >= 4) {
            gemm_kernel_i8i4_hp_m4(q4_0_k_block, qa, qb, nullptr, c, count_m, count_n, k_blocks, ldc);
            return 4;
        }
        gemm_kernel_i8i4_hp_m1(q4_0_k_block, qa, qb, nullptr, c, count_m, count_n, k_blocks, ldc);
        return 1;
    }
#endif
    if (count_m >= 4) {
        gemm_kernel_i8i4_hp_mrow_ref<4, row_tile>(q4_0_k_block, qa, qb, nullptr, c, count_m, count_n, k_blocks, ldc);
        return 4;
    }
    gemm_kernel_i8i4_hp_mrow_ref<1, row_tile>(q4_0_k_block, qa, qb, nullptr, c, count_m, count_n, k_blocks, ldc);
    return 1;
}

// flagos: the q4_1 min layout. One tile's q4_0 part through the q4_0 kernels, behind a call of its own: the 1-row
// kernel's asm writes c but declares no "memory" clobber, so its writes and the correction's reads of c must not
// share a function body
static __attribute__((noinline)) size_t q4_1_min_q4_0_part(const uint8_t * qa, const uint8_t * tile, float * c,
                                                           size_t count_m, size_t cols, size_t k_blocks, size_t ldc,
                                                           bool reference) {
    return q4_0_gemm(qa, tile, c, count_m, cols, k_blocks, ldc, reference);
}

// flagos: adds sum_b (m_b + 8 d_b) S_b to rows (1 or 4) rows of one tile's cols (<= 32) columns of c, in float. S_b is
// the sum of the row's activations over 32-value subblock b as the hp pack holds it (quantize_a_nrow_i8_hp_ref and the
// RVV quantizers): a_sum = fp16(-sum(qa)) * 8, the subblock's a_scale = fp16(scale / avg) and the block's avg in fp16,
// so S_b = -a_sum / 8 * a_scale * avg, the dequantized int8 values' sum. It is the sum the kernel's -8 offset multiplies,
// so the two 8 d terms cancel but for the kernel's fp16 rounding; a_sum is exact for |sum(qa)| <= 2048, else rounded
// to 11 bits. 4 rows: the pack of 4 rows a block, one a_scale and avg for the 4, an a_sum per row
static __attribute__((noinline)) void q4_1_min_correct(const uint8_t * qa, const uint8_t * tile, float * c,
                                                       size_t rows, size_t cols, size_t k_blocks, size_t ldc,
                                                       bool reference) {
    constexpr size_t n_sub      = q4_0_k_block / 32;
    const size_t     blk_stride = q8_hp_blk_size(q4_0_k_block, true, true) * rows;
    const size_t     sub_stride = q8_hp_blk_size(32) * rows;
    const auto *     q4         = reinterpret_cast<const block_q4_0x32x256 *>(tile);
    const uint8_t *  mins       = tile + k_blocks * sizeof(block_q4_0x32x256);

#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    // one f32m4 register holds up to 32 columns when VLEN >= 256
    if (!reference && __riscv_vsetvl_e32m4(row_tile) == row_tile) {
        const size_t vl   = cols;
        vfloat32m4_t acc0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        vfloat32m4_t acc1 = acc0;
        vfloat32m4_t acc2 = acc0;
        vfloat32m4_t acc3 = acc0;
        for (size_t kb = 0; kb < k_blocks; kb++) {
            const uint8_t * a = qa + kb * blk_stride;
            _Float16        avg;
            std::memcpy(&avg, a + blk_stride - sizeof(_Float16) * rows, sizeof(avg));
            for (size_t b = 0; b < n_sub; b++) {
                _Float16 a_scale;
                std::memcpy(&a_scale, a + b * sub_stride, sizeof(a_scale));
                const float unit = -0.125f * (float) a_scale * (float) avg;
                float       s[4];
                for (size_t r = 0; r < rows; r++) {
                    _Float16 a_sum;
                    std::memcpy(&a_sum, a + n_sub * sub_stride + (r * n_sub + b) * sizeof(_Float16), sizeof(a_sum));
                    s[r] = (float) a_sum * unit;
                }
                const uint8_t *    m_ptr = mins + (kb * n_sub + b) * row_tile * sizeof(_Float16);
                const vfloat16m2_t d16   = __riscv_vle16_v_f16m2((const _Float16 *) q4[kb].blocks[b].d, vl);
                const vfloat16m2_t m16   = __riscv_vle16_v_f16m2((const _Float16 *) m_ptr, vl);
                const vfloat32m4_t d32   = __riscv_vfwcvt_f_f_v_f32m4(d16, vl);
                const vfloat32m4_t w     = __riscv_vfmacc_vf_f32m4(__riscv_vfwcvt_f_f_v_f32m4(m16, vl), 8.0f, d32, vl);
                acc0                     = __riscv_vfmacc_vf_f32m4(acc0, s[0], w, vl);
                if (rows > 1) {
                    acc1 = __riscv_vfmacc_vf_f32m4(acc1, s[1], w, vl);
                }
                if (rows > 2) {
                    acc2 = __riscv_vfmacc_vf_f32m4(acc2, s[2], w, vl);
                }
                if (rows > 3) {
                    acc3 = __riscv_vfmacc_vf_f32m4(acc3, s[3], w, vl);
                }
            }
        }
        for (size_t r = 0; r < rows; r++) {
            const vfloat32m4_t acc = r == 0 ? acc0 : r == 1 ? acc1 : r == 2 ? acc2 : acc3;
            float *            cr  = c + r * ldc;
            __riscv_vse32_v_f32m4(cr, __riscv_vfadd_vv_f32m4(__riscv_vle32_v_f32m4(cr, vl), acc, vl), vl);
        }
        return;
    }
#endif

    float acc[4][row_tile] = {};

    for (size_t kb = 0; kb < k_blocks; kb++) {
        const uint8_t * a = qa + kb * blk_stride;
        _Float16        avg;
        std::memcpy(&avg, a + blk_stride - sizeof(_Float16) * rows, sizeof(avg));
        for (size_t b = 0; b < n_sub; b++) {
            _Float16 a_scale;
            std::memcpy(&a_scale, a + b * sub_stride, sizeof(a_scale));
            const float unit = -0.125f * (float) a_scale * (float) avg;
            float       s[4];
            for (size_t r = 0; r < rows; r++) {
                _Float16 a_sum;
                std::memcpy(&a_sum, a + n_sub * sub_stride + (r * n_sub + b) * sizeof(_Float16), sizeof(a_sum));
                s[r] = (float) a_sum * unit;
            }
            _Float16 d[row_tile], m[row_tile];
            std::memcpy(d, q4[kb].blocks[b].d, sizeof(d));
            std::memcpy(m, mins + (kb * n_sub + b) * row_tile * sizeof(_Float16), sizeof(m));
            float w[row_tile];
            for (size_t col = 0; col < cols; col++) {
                w[col] = (float) m[col] + 8.0f * (float) d[col];
            }
            for (size_t r = 0; r < rows; r++) {
                for (size_t col = 0; col < cols; col++) {
                    acc[r][col] += w[col] * s[r];
                }
            }
        }
    }
    for (size_t r = 0; r < rows; r++) {
        for (size_t col = 0; col < cols; col++) {
            c[r * ldc + col] += acc[r][col];
        }
    }
}

// the q4_1 min layout: per 32-column tile the q4_0 kernel, then the correction for the rows it did (the reference
// flag picks the variant of both); the same contract as q4_0_gemm
size_t q4_1_min_gemm(const uint8_t * qa, const uint8_t * qb, float * c, size_t count_m, size_t count_n,
                     size_t k_blocks, size_t ldc, bool reference) {
    GGML_ASSERT(count_n > 0);
    const size_t tile_bytes = row_tile * q4_1_min_weight_row_bytes(k_blocks * q4_0_k_block);
    size_t       done       = 0;
    for (size_t n0 = 0; n0 < count_n; n0 += row_tile) {
        const size_t    cols = std::min<size_t>(row_tile, count_n - n0);
        const uint8_t * tile = qb + n0 / row_tile * tile_bytes;
        done                 = q4_1_min_q4_0_part(qa, tile, c + n0, count_m, cols, k_blocks, ldc, reference);
        q4_1_min_correct(qa, tile, c + n0, done, cols, k_blocks, ldc, reference);
    }
    return done;
}

void q4_0s_quantize_8rows(const float * a, size_t count_k, uint8_t * qa, bool reference) {
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    if (!reference) {
        quantize_a_i8_r8_hp(q4_0_k_block, a, count_k, qa);
        return;
    }
#endif
    quantize_a_r8_hp_ref(a, count_k, qa);
}

void q4_0s_quantize_4rows(const float * a, size_t count_k, uint8_t * qa, bool reference) {
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    if (!reference) {
        quantize_a_i8_r4_hp_al(q4_0_k_block, a, count_k, qa);
        return;
    }
#endif
    quantize_a_r4_hp_al_ref(a, count_k, qa);
}

// gemm_i8i4_k256's Q4_0 branch (ime2_kernels.cpp 4675-4687) with the group size given, not derived from count_m
size_t q4_0s_gemm(const uint8_t * qa, const uint8_t * qb, float * c, size_t rows, size_t count_n, size_t k_blocks,
                  size_t ldc, bool reference) {
    GGML_ASSERT((rows == 8 || rows == 4 || rows == 1) && count_n > 0 && count_n % row_tile == 0);
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    if (!reference) {
        if (rows == 8) {
            gemm_kernel_i8i4_hp_al_m8(qa, qb, c, count_n, k_blocks, ldc);
        } else if (rows == 4) {
            gemm_kernel_i8i4_hp_al_m4(qa, qb, c, count_n, k_blocks, ldc);
        } else {
            gemm_kernel_i8i4_hp_al_m1(qa, qb, c, count_n, k_blocks);
        }
        return rows;
    }
#endif
    if (rows == 8) {
        gemm_kernel_i8i4_hp_al_ref<8>(qa, qb, c, count_n, k_blocks, ldc);
    } else if (rows == 4) {
        gemm_kernel_i8i4_hp_al_ref<4>(qa, qb, c, count_n, k_blocks, ldc);
    } else {
        gemm_kernel_i8i4_hp_al_ref<1>(qa, qb, c, count_n, k_blocks, ldc);
    }
    return rows;
}

void i8_quantize_row(const float * a, size_t count_k, uint8_t * qa, bool reference) {
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    if (!reference) {
        quantize_a_row_i8(i8_k_block, a, count_k, qa);
        return;
    }
#endif
    quantize_a_nrow_i8_ref<1>(i8_k_block, a, count_k, qa);
}

void i8_quantize_4rows(const float * a, size_t count_k, uint8_t * qa, bool reference) {
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    if (!reference) {
        quantize_a_4row_i8(i8_k_block, a, count_k, qa);
        return;
    }
#endif
    quantize_a_nrow_i8_ref<4>(i8_k_block, a, count_k, qa);
}

void q8_0_quantize_4rows_sym(const float * a, size_t count_k, uint8_t * qa, bool reference) {
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    if (!reference && __riscv_vlenb() == 128) {
        quantize_q8_0_m4(a, count_k, qa);
        return;
    }
#endif
    i8_quantize_4rows(a, count_k, qa, reference);
}

// same contract as gemm_kernel_i8i8 (ime2_kernels.cpp:5652); the weight blocks have no zero points.
// gemm_kernel_i8i8_m4 decrements its input-only asm operand %[BK] inside its loop over 32-column groups, so in a call
// with more than 32 columns later groups would depend on the register allocation (plan.md R13). Calling it per 32
// columns from a loop here would not avoid that: inlined (it has one caller) or with interprocedural register
// allocation, k_blocks can stay in that register from one call to the next. Every 4-row call gets at most 32 columns
// instead, as upstream's do (flagos-spacemit-ime.cpp: path A, and path C with more than one row, pass at most 32),
// and the assert keeps it so. gemm_kernel_i8i8_m1 copies its counter into t3 and may take all columns, but its asm
// does not declare the vector registers it uses: call it only from functions like this one, which hold no vector
// values (as copy() does for memcpy1d)
void q8_0_gemm_m8(const uint8_t * qa, const uint8_t * qb, float * c, size_t count_n, size_t k_blocks, size_t ldc,
                  bool reference) {
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    if (!reference) {
        gemm_i8i8_m8_k32(qa, qb, c, count_n, k_blocks, ldc);
        return;
    }
#endif
    (void) reference;
    gemm_kernel_i8i8_mrow_ref<4, row_tile>(q8_0_k_block, qa, qb, nullptr, c, 4, count_n, k_blocks, ldc);
    gemm_kernel_i8i8_mrow_ref<4, row_tile>(q8_0_k_block, qa + q8_m4al_blk_size * k_blocks, qb, nullptr, c + 4 * ldc, 4,
                                           count_n, k_blocks, ldc);
}

size_t q8_0_gemm(const uint8_t * qa, const uint8_t * qb, float * c, size_t count_m, size_t count_n, size_t k_blocks,
                 size_t ldc, bool reference) {
    if (count_m >= 8) {
        q8_0_gemm_m8(qa, qb, c, count_n, k_blocks, ldc, reference);
        return 8;
    }
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    if (!reference) {
        if (count_m >= 4) {
            gemm_kernel_i8i8_m4(q8_0_k_block, qa, qb, nullptr, c, count_m, count_n, k_blocks, ldc);
            return 4;
        }
        gemm_kernel_i8i8_m1(q8_0_k_block, qa, qb, nullptr, c, count_m, count_n, k_blocks, ldc);
        return 1;
    }
#endif
    if (count_m >= 4) {
        gemm_kernel_i8i8_mrow_ref<4, row_tile>(q8_0_k_block, qa, qb, nullptr, c, count_m, count_n, k_blocks, ldc);
        return 4;
    }
    gemm_kernel_i8i8_mrow_ref<1, row_tile>(q8_0_k_block, qa, qb, nullptr, c, count_m, count_n, k_blocks, ldc);
    return 1;
}

// Q4_K in mtmd-backend's 608-byte Q41Block<32, 32, 2> layout: 32 rows x K32.
struct block_q41_32x32 {
    uint8_t     data[32 * 16];  // offset 0..511: low nibble = even K, high nibble = odd K
    uint8_t     zp[32];         // offset 512..543: per-row uint8 zero point
    ggml_fp16_t scale[32];      // offset 544..607: per-row fp16 scale
};
static_assert(sizeof(block_q41_32x32) == q4_k_q41_block_bytes, "Q41Block<32,32,2> size changed");
static_assert(offsetof(block_q41_32x32, zp) == 512 && offsetof(block_q41_32x32, scale) == 544,
              "Q41Block<32,32,2> field offsets changed");

static inline void q4_k_get_scale_min(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t) ((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static inline uint8_t q41_zero_point(float scale, float offset) {
    if (scale == 0.0f) {
        return 0;
    }
    const float zp = std::round(-offset / scale);
    if (!(zp > 0.0f)) {
        return 0;
    }
    return zp >= 255.0f ? 255 : static_cast<uint8_t>(zp);
}

template <size_t MB_ROWS>
static void gemm_kernel_i8i4_q41_mrow_ref(const uint8_t * quant_a_ptr,
                                          const uint8_t * quant_b_data,
                                          float *         c_ptr,
                                          size_t          count_n,
                                          size_t          k_blks,
                                          size_t          ldc) {
    static_assert(MB_ROWS == 1 || MB_ROWS == 4, "MB_ROWS must be 1 or 4");
    constexpr size_t NB_COLS          = row_tile;
    constexpr size_t hdr_size         = MB_ROWS == 4 ? q8_m4al_hdr_size : sizeof(float) + sizeof(int16_t);
    constexpr size_t a_blk_stride     = MB_ROWS == 4 ? q8_m4al_blk_size : q8_blk_size(q4_k_q41_k_block, true);
    const auto *     b_blocks         = reinterpret_cast<const block_q41_32x32 *>(quant_b_data);

    for (size_t ni = 0; ni < count_n; ni += NB_COLS) {
        const size_t            nb_real = std::min<size_t>(count_n - ni, NB_COLS);
        const block_q41_32x32 * b_tile  = b_blocks + (ni / NB_COLS) * k_blks;
        float                   output[MB_ROWS][NB_COLS] = {};

        for (size_t ki = 0; ki < k_blks; ++ki) {
            const uint8_t *         a_blk  = quant_a_ptr + ki * a_blk_stride;
            const int8_t *          a_data = reinterpret_cast<const int8_t *>(a_blk + hdr_size);
            const block_q41_32x32 & blk    = b_tile[ki];

            float   a_scale[MB_ROWS];
            int16_t a_neg_sum[MB_ROWS];
            for (size_t mi = 0; mi < MB_ROWS; ++mi) {
                std::memcpy(&a_scale[mi], a_blk + mi * sizeof(float), sizeof(float));
                std::memcpy(&a_neg_sum[mi], a_blk + MB_ROWS * sizeof(float) + mi * sizeof(int16_t), sizeof(int16_t));
            }

            for (size_t ci = 0; ci < nb_real; ++ci) {
                const uint8_t * b_row   = blk.data + ci * 16;
                const int32_t   zp      = blk.zp[ci];
                const float     b_scale = GGML_FP16_TO_FP32(blk.scale[ci]);
                for (size_t mi = 0; mi < MB_ROWS; ++mi) {
                    const int8_t * a_row = a_data + mi * 32;
                    int32_t        dot   = 0;
                    for (size_t p = 0; p < 16; ++p) {
                        const int32_t q0 = b_row[p] & 0x0F;
                        const int32_t q1 = (b_row[p] >> 4) & 0x0F;
                        dot += static_cast<int32_t>(a_row[2 * p]) * q0 + static_cast<int32_t>(a_row[2 * p + 1]) * q1;
                    }
                    dot += static_cast<int32_t>(a_neg_sum[mi]) * zp;
                    output[mi][ci] += (static_cast<float>(dot) * b_scale) * a_scale[mi];
                }
            }
        }

        for (size_t mi = 0; mi < MB_ROWS; ++mi) {
            for (size_t ci = 0; ci < nb_real; ++ci) {
                c_ptr[mi * ldc + ni + ci] = output[mi][ci];
            }
        }
    }
}

#if defined(GGML_FLAGOS_SPACEMIT_IME2)
// Ported from spacemit-com/llama.cpp@v0.2.6 (ime2_kernels.cpp:1952-2057, fixed_8 = false) with full vector clobbers.
static void gemm_kernel_i8i4_m1_q41(const uint8_t * quant_a_ptr,
                                    const uint8_t * quant_b_data,
                                    float *         c_ptr,
                                    size_t          count_n,
                                    size_t          k_blks) {
    GGML_ASSERT(k_blks > 0);
    constexpr size_t a_sum_off     = sizeof(float);
    constexpr size_t a_data_off    = a_sum_off + sizeof(int16_t);
    constexpr size_t a_block_bytes = a_data_off + 32 * sizeof(int8_t);
    for (size_t n = 0; n < count_n; n += 32) {
        const size_t    nblks = std::min<size_t>(count_n - n, 32);
        const uint8_t * b     = quant_b_data + (n / 32) * k_blks * sizeof(block_q41_32x32);
        float *         c     = c_ptr + n;
        // clang-format off
        __asm__ volatile(
            "mv t3, %[BCK]\n\t"
            "mv t4, %[NBLKS]\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "mv s2, %[pA]\n\t"
            "addi s3, %[pA], %[a_data_off]\n\t"
            "mv s5, %[pB]\n\t"
            "mv s6, %[pC]\n\t"
            "vxor.vv v2, v2, v2\n\t"
            ".align 4\n\t"
            "Q41_M1_K%=:\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vl4r.v v4, (s5)\n\t"
            "vsetvli t0, x0, e8, mf4\n\t"
            "vle8.v v3, (s3)\n\t"
            "addi s3, s3, %[a_block_bytes]\n\t"
            "flw f0, (s2)\n\t"
            "lh t2, %[a_sum_off](s2)\n\t"
            "addi s2, s2, %[a_block_bytes]\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vsrl.vi v24, v3, 4\n\t"
            "vnpack4.vv v8, v3, v3, 3\n\t"
            "vnpack4.vv v10, v24, v24, 3\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vxor.vv v16, v16, v16\n\t"
            "vxor.vv v18, v18, v18\n\t"
            "vxor.vv v20, v20, v20\n\t"
            "vxor.vv v22, v22, v22\n\t"
            "vmadotsu v16, v10, v4, i4\n\t"
            "vmadotsu v18, v10, v5, i4\n\t"
            "vmadotsu v20, v10, v6, i4\n\t"
            "vmadotsu v22, v10, v7, i4\n\t"
            "vsll.vi v16, v16, 4\n\t"
            "vsll.vi v18, v18, 4\n\t"
            "vsll.vi v20, v20, 4\n\t"
            "vsll.vi v22, v22, 4\n\t"
            "vmadotu v16, v8, v4, i4\n\t"
            "vmadotu v18, v8, v5, i4\n\t"
            "vmadotu v20, v8, v6, i4\n\t"
            "vmadotu v22, v8, v7, i4\n\t"
            "vsetvli t0, x0, e16, m1\n\t"
            "vpack.vv v24, v16, v18, 2\n\t"
            "vpack.vv v26, v20, v22, 2\n\t"
            "vpack.vv v16, v24, v26, 3\n\t"
            "vsetvli t0, x0, e16, mf2\n\t"
            "addi s4, s5, %[b_zp_off]\n\t"
            "vle8.v v28, (s4)\n\t"
            "vzext.vf2 v26, v28\n\t"
            "vwmacc.vx v16, t2, v26\n\t"
            "addi s4, s5, %[b_scale_off]\n\t"
            "vle16.v v30, (s4)\n\t"
            "vfwcvt.f.f.v v22, v30\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vfcvt.f.x.v v20, v16\n\t"
            "vfmul.vv v20, v20, v22\n\t"
            "vfmacc.vf v2, f0, v20\n\t"
            "addi s5, s5, %[block_bytes]\n\t"
            "addi t3, t3, -1\n\t"
            "bgtz t3, Q41_M1_K%=\n\t"
            "vsetvli t0, t4, e32, m1\n\t"
            "vse32.v v2, (s6)\n\t"
            :
            : [BCK] "r"(k_blks), [NBLKS] "r"(nblks), [pA] "r"(quant_a_ptr), [pB] "r"(b), [pC] "r"(c),
              [block_bytes] "i"(sizeof(block_q41_32x32)), [b_zp_off] "i"(offsetof(block_q41_32x32, zp)),
              [b_scale_off] "i"(offsetof(block_q41_32x32, scale)), [a_sum_off] "i"(a_sum_off),
              [a_data_off] "i"(a_data_off), [a_block_bytes] "i"(a_block_bytes)
            : "cc", "memory", "t0", "t2", "t3", "t4", "f0", "s2", "s3", "s4", "s5", "s6",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
              "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
              "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
        // clang-format on
    }
}

// Derived from spacemit-com/llama.cpp@v0.2.6 gemm_kernel_i8i4_m4_q40 (ime2_kernels.cpp:2115-2233): reads our r4_al
// 192B 4-row activation blocks (64B header + 128B payload) and loads per-row uint8 zp[32] into v24/v26 (keeping
// FP32 accumulators v28..v31 untouched).
static void gemm_kernel_i8i4_m4_q41(const uint8_t * quant_a_ptr,
                                    const uint8_t * quant_b_data,
                                    float *         c_ptr,
                                    size_t          count_m,
                                    size_t          count_n,
                                    size_t          k_blks,
                                    size_t          ldc) {
    GGML_ASSERT(count_m >= 1 && count_m <= 4);
    GGML_ASSERT(k_blks > 0);
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const uint8_t * b       = quant_b_data + (ni / 32) * k_blks * sizeof(block_q41_32x32);
        float *         c       = c_ptr + ni;
        const size_t    nb_real = std::min<size_t>(32, count_n - ni);
        // clang-format off
        __asm__ volatile(
            "mv s1, %[BK]\n\t"
            "mv s2, %[A]\n\t"
            "mv s5, %[B]\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vxor.vv v28, v28, v28\n\t"
            "vxor.vv v29, v29, v29\n\t"
            "vxor.vv v30, v30, v30\n\t"
            "vxor.vv v31, v31, v31\n\t"
            ".align 4\n\t"
            "Q41_M4_K%=:\n\t"
            "flw fa0, 0(s2)\n\t"
            "flw fa1, 4(s2)\n\t"
            "flw fa2, 8(s2)\n\t"
            "flw fa3, 12(s2)\n\t"
            "lh t1, 16(s2)\n\t"
            "lh t2, 18(s2)\n\t"
            "lh t3, 20(s2)\n\t"
            "lh t4, 22(s2)\n\t"
            "addi s3, s2, %[a_hdr_size]\n\t"
            "addi s2, s2, %[a_blk_bytes]\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vl1r.v v0, (s3)\n\t"
            "vl4r.v v4, (s5)\n\t"
            "vsrl.vi v1, v0, 4\n\t"
            "vnpack4.vv v12, v0, v1, 3\n\t"
            "vupack.vv v2, v12, v12, 2\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vxor.vv v16, v16, v16\n\t"
            "vxor.vv v18, v18, v18\n\t"
            "vxor.vv v20, v20, v20\n\t"
            "vxor.vv v22, v22, v22\n\t"
            "vmadotsu v16, v3, v4, i4\n\t"
            "vmadotsu v18, v3, v5, i4\n\t"
            "vmadotsu v20, v3, v6, i4\n\t"
            "vmadotsu v22, v3, v7, i4\n\t"
            "vsll.vi v16, v16, 4\n\t"
            "vsll.vi v18, v18, 4\n\t"
            "vsll.vi v20, v20, 4\n\t"
            "vsll.vi v22, v22, 4\n\t"
            "vmadotu v16, v2, v4, i4\n\t"
            "vmadotu v18, v2, v5, i4\n\t"
            "vmadotu v20, v2, v6, i4\n\t"
            "vmadotu v22, v2, v7, i4\n\t"
            "vpack.vv v0, v16, v18, 2\n\t"
            "vpack.vv v2, v20, v22, 2\n\t"
            "vpack.vv v16, v0, v2, 3\n\t"
            "vpack.vv v18, v1, v3, 3\n\t"
            "vsetvli t0, x0, e16, mf2\n\t"
            "addi s4, s5, %[zp_off]\n\t"
            "vle8.v v24, (s4)\n\t"
            "vzext.vf2 v26, v24\n\t"
            "vwmacc.vx v16, t1, v26\n\t"
            "vwmacc.vx v17, t2, v26\n\t"
            "vwmacc.vx v18, t3, v26\n\t"
            "vwmacc.vx v19, t4, v26\n\t"
            "addi s4, s5, %[scale_off]\n\t"
            "vle16.v v12, (s4)\n\t"
            "vfwcvt.f.f.v v14, v12\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vfcvt.f.x.v v16, v16\n\t"
            "vfcvt.f.x.v v17, v17\n\t"
            "vfcvt.f.x.v v18, v18\n\t"
            "vfcvt.f.x.v v19, v19\n\t"
            "vfmul.vv v16, v16, v14\n\t"
            "vfmul.vv v17, v17, v14\n\t"
            "vfmul.vv v18, v18, v14\n\t"
            "vfmul.vv v19, v19, v14\n\t"
            "vfmacc.vf v28, fa0, v16\n\t"
            "vfmacc.vf v29, fa1, v17\n\t"
            "vfmacc.vf v30, fa2, v18\n\t"
            "vfmacc.vf v31, fa3, v19\n\t"
            "addi s5, s5, %[block_bytes]\n\t"
            "addi s1, s1, -1\n\t"
            "bgtz s1, Q41_M4_K%=\n\t"
            "mv s6, %[C]\n\t"
            "mv t5, %[M]\n\t"
            "vsetvli t0, %[N], e32, m1\n\t"
            "vse32.v v28, (s6)\n\t"
            "addi t5, t5, -1\n\t"
            "beqz t5, Q41_M4_END%=\n\t"
            "add s6, s6, %[LDC]\n\t"
            "vse32.v v29, (s6)\n\t"
            "addi t5, t5, -1\n\t"
            "beqz t5, Q41_M4_END%=\n\t"
            "add s6, s6, %[LDC]\n\t"
            "vse32.v v30, (s6)\n\t"
            "addi t5, t5, -1\n\t"
            "beqz t5, Q41_M4_END%=\n\t"
            "add s6, s6, %[LDC]\n\t"
            "vse32.v v31, (s6)\n\t"
            "Q41_M4_END%=:\n\t"
            :
            : [A] "r"(quant_a_ptr), [B] "r"(b), [C] "r"(c), [BK] "r"(k_blks),
              [M] "r"(count_m), [N] "r"(nb_real), [LDC] "r"(ldc * sizeof(float)),
              [a_hdr_size] "i"(q8_m4al_hdr_size), [a_blk_bytes] "i"(q8_m4al_blk_size),
              [zp_off] "i"(offsetof(block_q41_32x32, zp)), [scale_off] "i"(offsetof(block_q41_32x32, scale)),
              [block_bytes] "i"(sizeof(block_q41_32x32))
            : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "t5", "s1", "s2", "s3", "s4", "s5", "s6",
              "fa0", "fa1", "fa2", "fa3",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
              "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
              "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
        // clang-format on
    }
}
#endif

size_t q4_k_q41_gemm(const uint8_t * qa, const uint8_t * qb, float * c, size_t count_m, size_t count_n, size_t k_blocks,
                     size_t ldc, bool reference) {
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    if (!reference) {
        if (count_m >= 4) {
            gemm_kernel_i8i4_m4_q41(qa, qb, c, 4, count_n, k_blocks, ldc);
            return 4;
        }
        gemm_kernel_i8i4_m1_q41(qa, qb, c, count_n, k_blocks);
        return 1;
    }
#endif
    if (count_m >= 4) {
        gemm_kernel_i8i4_q41_mrow_ref<4>(qa, qb, c, count_n, k_blocks, ldc);
        return 4;
    }
    gemm_kernel_i8i4_q41_mrow_ref<1>(qa, qb, c, count_n, k_blocks, ldc);
    return 1;
}

// ============================================================================
// Lossless native Q4_K N32/K256 (4736 B/tile = 148 B/row/256w)
// ============================================================================

struct block_q4k_native_32x256 {
    ggml_half d[32];        //   0..  63: superblock scale
    ggml_half dmin[32];     //  64.. 127: superblock min
    uint8_t   sc[8][32];    // 128.. 383: 6-bit subblock scale (0..63)
    uint8_t   m[8][32];     // 384.. 639: 6-bit subblock min (0..63)
    uint8_t   qs[8][512];   // 640..4735: 8 subblocks of 32x32 4-bit nibbles (same nibble layout as block_q41_32x32)
};
static_assert(sizeof(block_q4k_native_32x256) == q4_k_native_tile_bytes, "block_q4k_native_32x256 size mismatch");

template <size_t MB_ROWS>
static void gemm_kernel_i8i4_q4k_native_mrow_ref(const uint8_t * quant_a_ptr,
                                                 const uint8_t * quant_b_data,
                                                 float *         c_ptr,
                                                 size_t          count_n,
                                                 size_t          k_sblks,
                                                 size_t          ldc) {
    static_assert(MB_ROWS == 1 || MB_ROWS == 4, "MB_ROWS must be 1 or 4");
    constexpr size_t a_blk_stride     = MB_ROWS == 4 ? q8_m4al_blk_size : q8_blk_size(i8_k_block, true);
    constexpr size_t a_m1_sum_off     = sizeof(float);
    constexpr size_t a_m1_data_off    = a_m1_sum_off + sizeof(int16_t);
    constexpr size_t a_m4_neg_sum_off = 4 * sizeof(float);

    for (size_t n0 = 0; n0 < count_n; n0 += 32) {
        const size_t nblks = std::min<size_t>(32, count_n - n0);
        const auto * b_col =
            reinterpret_cast<const block_q4k_native_32x256 *>(quant_b_data) + (n0 / 32) * k_sblks;
        float acc[MB_ROWS][32] = {};

        for (size_t sb = 0; sb < k_sblks; ++sb) {
            const block_q4k_native_32x256 & blk = b_col[sb];
            float                           d_f[32], dm_f[32];
            for (size_t j = 0; j < nblks; ++j) {
                d_f[j]  = GGML_FP16_TO_FP32(blk.d[j]);
                dm_f[j] = GGML_FP16_TO_FP32(blk.dmin[j]);
            }
            for (size_t sub = 0; sub < 8; ++sub) {
                const uint8_t * a_blk = quant_a_ptr + (sb * 8 + sub) * a_blk_stride;
                float           a_scale[MB_ROWS];
                int16_t         a_neg_sum[MB_ROWS];
                const int8_t *  a_q[MB_ROWS];
                if constexpr (MB_ROWS == 1) {
                    std::memcpy(&a_scale[0], a_blk, sizeof(float));
                    std::memcpy(&a_neg_sum[0], a_blk + a_m1_sum_off, sizeof(int16_t));
                    a_q[0] = reinterpret_cast<const int8_t *>(a_blk + a_m1_data_off);
                } else {
                    std::memcpy(a_scale, a_blk, 4 * sizeof(float));
                    std::memcpy(a_neg_sum, a_blk + a_m4_neg_sum_off, 4 * sizeof(int16_t));
                    for (size_t m = 0; m < 4; ++m) {
                        a_q[m] = reinterpret_cast<const int8_t *>(a_blk + q8_m4al_hdr_size + m * 32);
                    }
                }
                const uint8_t * qs_sub = blk.qs[sub];
                for (size_t j = 0; j < nblks; ++j) {
                    const uint8_t * w_row = qs_sub + j * 16;
                    const float     ds    = d_f[j] * (float) blk.sc[sub][j];
                    const float     dm    = dm_f[j] * (float) blk.m[sub][j];
                    for (size_t m = 0; m < MB_ROWS; ++m) {
                        int32_t dot = 0;
                        for (size_t p = 0; p < 16; ++p) {
                            const uint8_t byte = w_row[p];
                            dot += (int32_t) a_q[m][2 * p] * (int32_t) (byte & 0x0F);
                            dot += (int32_t) a_q[m][2 * p + 1] * (int32_t) (byte >> 4);
                        }
                        acc[m][j] += a_scale[m] * (ds * (float) dot + dm * (float) a_neg_sum[m]);
                    }
                }
            }
        }
        for (size_t m = 0; m < MB_ROWS; ++m) {
            for (size_t j = 0; j < nblks; ++j) {
                c_ptr[m * ldc + n0 + j] = acc[m][j];
            }
        }
    }
}

#if defined(GGML_FLAGOS_SPACEMIT_IME2)
static void gemm_kernel_i8i4_m1_q4k_native(const uint8_t * quant_a_ptr,
                                           const uint8_t * quant_b_data,
                                           float *         c_ptr,
                                           size_t          count_n,
                                           size_t          k_sblks) {
    GGML_ASSERT(k_sblks > 0);
    constexpr size_t a_sum_off     = sizeof(float);
    constexpr size_t a_data_off    = a_sum_off + sizeof(int16_t);
    constexpr size_t a_block_bytes = a_data_off + 32 * sizeof(int8_t);
    const size_t     tile_bytes    = sizeof(block_q4k_native_32x256);
    for (size_t n = 0; n < count_n; n += 32) {
        const size_t    nblks = std::min<size_t>(count_n - n, 32);
        const uint8_t * b     = quant_b_data + (n / 32) * k_sblks * tile_bytes;
        float *         c     = c_ptr + n;
        // clang-format off
        __asm__ volatile(
            "mv t5, %[SBLKS]\n\t"
            "mv t4, %[NBLKS]\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "mv s2, %[pA]\n\t"
            "addi s3, %[pA], %[a_data_off]\n\t"
            "mv s5, %[pB]\n\t"
            "mv s6, %[pC]\n\t"
            "vxor.vv v2, v2, v2\n\t"
            ".align 4\n\t"
            "Q4KN_M1_SB%=:\n\t"
            "vsetvli t0, x0, e16, mf2\n\t"
            "vle16.v v28, (s5)\n\t"
            "vfwcvt.f.f.v v12, v28\n\t"
            "addi s4, s5, %[dmin_off]\n\t"
            "vle16.v v28, (s4)\n\t"
            "vfwcvt.f.f.v v14, v28\n\t"
            "addi s7, s5, %[sc_off]\n\t"
            "addi s8, s5, %[m_off]\n\t"
            "addi s9, s5, %[qs_off]\n\t"
            "li t3, 8\n\t"
            ".align 4\n\t"
            "Q4KN_M1_SUB%=:\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vl4r.v v4, (s9)\n\t"
            "addi s9, s9, 512\n\t"
            "vsetvli t0, x0, e8, mf4\n\t"
            "vle8.v v3, (s3)\n\t"
            "addi s3, s3, %[a_block_bytes]\n\t"
            "flw f0, (s2)\n\t"
            "lh t2, %[a_sum_off](s2)\n\t"
            "addi s2, s2, %[a_block_bytes]\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vsrl.vi v24, v3, 4\n\t"
            "vnpack4.vv v8, v3, v3, 3\n\t"
            "vnpack4.vv v10, v24, v24, 3\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vxor.vv v16, v16, v16\n\t"
            "vxor.vv v18, v18, v18\n\t"
            "vxor.vv v20, v20, v20\n\t"
            "vxor.vv v22, v22, v22\n\t"
            "vmadotsu v16, v10, v4, i4\n\t"
            "vmadotsu v18, v10, v5, i4\n\t"
            "vmadotsu v20, v10, v6, i4\n\t"
            "vmadotsu v22, v10, v7, i4\n\t"
            "vsll.vi v16, v16, 4\n\t"
            "vsll.vi v18, v18, 4\n\t"
            "vsll.vi v20, v20, 4\n\t"
            "vsll.vi v22, v22, 4\n\t"
            "vmadotu v16, v8, v4, i4\n\t"
            "vmadotu v18, v8, v5, i4\n\t"
            "vmadotu v20, v8, v6, i4\n\t"
            "vmadotu v22, v8, v7, i4\n\t"
            "vsetvli t0, x0, e16, m1\n\t"
            "vpack.vv v24, v16, v18, 2\n\t"
            "vpack.vv v26, v20, v22, 2\n\t"
            "vpack.vv v16, v24, v26, 3\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vfcvt.f.x.v v20, v16\n\t"
            "vle8.v v28, (s7)\n\t"
            "vzext.vf4 v22, v28\n\t"
            "vfcvt.f.xu.v v22, v22\n\t"
            "vfmul.vv v22, v22, v12\n\t"
            "vfmul.vv v20, v20, v22\n\t"
            "vle8.v v28, (s8)\n\t"
            "vzext.vf4 v24, v28\n\t"
            "vfcvt.f.xu.v v24, v24\n\t"
            "vfmul.vv v24, v24, v14\n\t"
            "fcvt.s.w f1, t2\n\t"
            "vfmacc.vf v20, f1, v24\n\t"
            "vfmacc.vf v2, f0, v20\n\t"
            "addi s7, s7, 32\n\t"
            "addi s8, s8, 32\n\t"
            "addi t3, t3, -1\n\t"
            "bgtz t3, Q4KN_M1_SUB%=\n\t"
            "add s5, s5, %[tile_bytes]\n\t"
            "addi t5, t5, -1\n\t"
            "bgtz t5, Q4KN_M1_SB%=\n\t"
            "vsetvli t0, t4, e32, m1\n\t"
            "vse32.v v2, (s6)\n\t"
            :
            : [SBLKS] "r"(k_sblks), [NBLKS] "r"(nblks), [pA] "r"(quant_a_ptr), [pB] "r"(b), [pC] "r"(c),
              [tile_bytes] "r"(tile_bytes), [dmin_off] "i"(offsetof(block_q4k_native_32x256, dmin)),
              [sc_off] "i"(offsetof(block_q4k_native_32x256, sc)), [m_off] "i"(offsetof(block_q4k_native_32x256, m)),
              [qs_off] "i"(offsetof(block_q4k_native_32x256, qs)), [a_sum_off] "i"(a_sum_off),
              [a_data_off] "i"(a_data_off), [a_block_bytes] "i"(a_block_bytes)
            : "cc", "memory", "t0", "t2", "t3", "t4", "t5", "f0", "f1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
              "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
              "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
        // clang-format on
    }
}

static void gemm_kernel_i8i4_m2_q4k_native(const uint8_t * quant_a0,
                                           const uint8_t * quant_a1,
                                           const uint8_t * quant_b_data,
                                           float *         c0_ptr,
                                           float *         c1_ptr,
                                           size_t          count_n,
                                           size_t          k_sblks) {
    GGML_ASSERT(k_sblks > 0);
    constexpr size_t a_sum_off     = sizeof(float);
    constexpr size_t a_data_off    = a_sum_off + sizeof(int16_t);
    constexpr size_t a_block_bytes = a_data_off + 32 * sizeof(int8_t);
    const size_t     tile_bytes    = sizeof(block_q4k_native_32x256);
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const size_t    nb_real = std::min<size_t>(32, count_n - ni);
        const uint8_t * b       = quant_b_data + (ni / 32) * k_sblks * tile_bytes;
        float *         c0      = c0_ptr + ni;
        float *         c1      = c1_ptr + ni;
        // Pair two 1-row 38B i8 activation rows into rows 0..1 of one 4-row IME2 tile so each 512B Q4_K
        // weight subblock and its d/dmin/sc/m FP32 vectors are loaded once for both rows.
        // clang-format off
        __asm__ volatile(
            "mv t5, %[SBLKS]\n\t"
            "mv s2, %[A0]\n\t"
            "mv s3, %[A1]\n\t"
            "mv s5, %[B]\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vxor.vv v28, v28, v28\n\t"
            "vxor.vv v29, v29, v29\n\t"
            ".align 4\n\t"
            "Q4KN_M2_SB%=:\n\t"
            "vsetvli t0, x0, e16, mf2\n\t"
            "vle16.v v24, (s5)\n\t"
            "vfwcvt.f.f.v v8, v24\n\t"
            "addi s4, s5, %[dmin_off]\n\t"
            "vle16.v v24, (s4)\n\t"
            "vfwcvt.f.f.v v9, v24\n\t"
            "addi s7, s5, %[sc_off]\n\t"
            "addi s8, s5, %[m_off]\n\t"
            "addi s9, s5, %[qs_off]\n\t"
            "li t3, 8\n\t"
            ".align 4\n\t"
            "Q4KN_M2_SUB%=:\n\t"
            "flw fa0, 0(s2)\n\t"
            "lh t1, %[a_sum_off](s2)\n\t"
            "flw fa1, 0(s3)\n\t"
            "lh t2, %[a_sum_off](s3)\n\t"
            "addi s4, s2, %[a_data_off]\n\t"
            "addi s6, s3, %[a_data_off]\n\t"
            "addi s2, s2, %[a_block_bytes]\n\t"
            "addi s3, s3, %[a_block_bytes]\n\t"
            "vsetvli t0, x0, e8, mf4\n\t"
            "vle8.v v0, (s4)\n\t"
            "vle8.v v1, (s6)\n\t"
            "vsetvli t0, x0, e32, m1, tu, mu\n\t"
            "vslideup.vi v0, v1, 8\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vl4r.v v4, (s9)\n\t"
            "addi s9, s9, 512\n\t"
            "vsrl.vi v1, v0, 4\n\t"
            "vnpack4.vv v12, v0, v1, 3\n\t"
            "vupack.vv v2, v12, v12, 2\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vxor.vv v16, v16, v16\n\t"
            "vxor.vv v18, v18, v18\n\t"
            "vxor.vv v20, v20, v20\n\t"
            "vxor.vv v22, v22, v22\n\t"
            "vmadotsu v16, v3, v4, i4\n\t"
            "vmadotsu v18, v3, v5, i4\n\t"
            "vmadotsu v20, v3, v6, i4\n\t"
            "vmadotsu v22, v3, v7, i4\n\t"
            "vsll.vi v16, v16, 4\n\t"
            "vsll.vi v18, v18, 4\n\t"
            "vsll.vi v20, v20, 4\n\t"
            "vsll.vi v22, v22, 4\n\t"
            "vmadotu v16, v2, v4, i4\n\t"
            "vmadotu v18, v2, v5, i4\n\t"
            "vmadotu v20, v2, v6, i4\n\t"
            "vmadotu v22, v2, v7, i4\n\t"
            "vpack.vv v0, v16, v18, 2\n\t"
            "vpack.vv v2, v20, v22, 2\n\t"
            "vpack.vv v16, v0, v2, 3\n\t"
            "vle8.v v24, (s7)\n\t"
            "vzext.vf4 v20, v24\n\t"
            "vfcvt.f.xu.v v20, v20\n\t"
            "vfmul.vv v20, v20, v8\n\t"
            "vle8.v v24, (s8)\n\t"
            "vzext.vf4 v21, v24\n\t"
            "vfcvt.f.xu.v v21, v21\n\t"
            "vfmul.vv v21, v21, v9\n\t"
            "fcvt.s.w ft0, t1\n\t"
            "fcvt.s.w ft1, t2\n\t"
            "vfcvt.f.x.v v16, v16\n\t"
            "vfcvt.f.x.v v17, v17\n\t"
            "vfmul.vv v16, v16, v20\n\t"
            "vfmul.vv v17, v17, v20\n\t"
            "vfmacc.vf v16, ft0, v21\n\t"
            "vfmacc.vf v17, ft1, v21\n\t"
            "vfmacc.vf v28, fa0, v16\n\t"
            "vfmacc.vf v29, fa1, v17\n\t"
            "addi s7, s7, 32\n\t"
            "addi s8, s8, 32\n\t"
            "addi t3, t3, -1\n\t"
            "bgtz t3, Q4KN_M2_SUB%=\n\t"
            "add s5, s5, %[tile_bytes]\n\t"
            "addi t5, t5, -1\n\t"
            "bgtz t5, Q4KN_M2_SB%=\n\t"
            "vsetvli t0, %[NBLKS], e32, m1\n\t"
            "vse32.v v28, (%[C0])\n\t"
            "vse32.v v29, (%[C1])\n\t"
            :
            : [A0] "r"(quant_a0), [A1] "r"(quant_a1), [B] "r"(b), [C0] "r"(c0), [C1] "r"(c1),
              [SBLKS] "r"(k_sblks), [NBLKS] "r"(nb_real), [tile_bytes] "r"(tile_bytes),
              [dmin_off] "i"(offsetof(block_q4k_native_32x256, dmin)),
              [sc_off] "i"(offsetof(block_q4k_native_32x256, sc)), [m_off] "i"(offsetof(block_q4k_native_32x256, m)),
              [qs_off] "i"(offsetof(block_q4k_native_32x256, qs)), [a_sum_off] "i"(a_sum_off),
              [a_data_off] "i"(a_data_off), [a_block_bytes] "i"(a_block_bytes)
            : "cc", "memory", "t0", "t1", "t2", "t3", "t5", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9",
              "fa0", "fa1", "ft0", "ft1",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
              "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
              "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
        // clang-format on
    }
}

static void gemm_kernel_i8i4_m4_q4k_native(const uint8_t * quant_a_ptr,
                                           const uint8_t * quant_b_data,
                                           float *         c_ptr,
                                           size_t          count_m,
                                           size_t          count_n,
                                           size_t          k_sblks,
                                           size_t          ldc) {
    GGML_ASSERT(count_m >= 1 && count_m <= 4);
    GGML_ASSERT(k_sblks > 0);
    const size_t tile_bytes = sizeof(block_q4k_native_32x256);
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const uint8_t * b       = quant_b_data + (ni / 32) * k_sblks * tile_bytes;
        float *         c       = c_ptr + ni;
        const size_t    nb_real = std::min<size_t>(32, count_n - ni);
        // clang-format off
        __asm__ volatile(
            "mv s1, %[SBLKS]\n\t"
            "mv s2, %[A]\n\t"
            "mv s5, %[B]\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vxor.vv v28, v28, v28\n\t"
            "vxor.vv v29, v29, v29\n\t"
            "vxor.vv v30, v30, v30\n\t"
            "vxor.vv v31, v31, v31\n\t"
            ".align 4\n\t"
            "Q4KN_M4_SB%=:\n\t"
            "vsetvli t0, x0, e16, mf2\n\t"
            "vle16.v v24, (s5)\n\t"
            "vfwcvt.f.f.v v8, v24\n\t"
            "addi s4, s5, %[dmin_off]\n\t"
            "vle16.v v24, (s4)\n\t"
            "vfwcvt.f.f.v v9, v24\n\t"
            "addi s7, s5, %[sc_off]\n\t"
            "addi s8, s5, %[m_off]\n\t"
            "addi s9, s5, %[qs_off]\n\t"
            "li t5, 8\n\t"
            ".align 4\n\t"
            "Q4KN_M4_SUB%=:\n\t"
            "flw fa0, 0(s2)\n\t"
            "flw fa1, 4(s2)\n\t"
            "flw fa2, 8(s2)\n\t"
            "flw fa3, 12(s2)\n\t"
            "lh t1, 16(s2)\n\t"
            "lh t2, 18(s2)\n\t"
            "lh t3, 20(s2)\n\t"
            "lh t4, 22(s2)\n\t"
            "addi s3, s2, %[a_hdr_size]\n\t"
            "addi s2, s2, %[a_blk_bytes]\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vl1r.v v0, (s3)\n\t"
            "vl4r.v v4, (s9)\n\t"
            "addi s9, s9, 512\n\t"
            "vsrl.vi v1, v0, 4\n\t"
            "vnpack4.vv v12, v0, v1, 3\n\t"
            "vupack.vv v2, v12, v12, 2\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vxor.vv v16, v16, v16\n\t"
            "vxor.vv v18, v18, v18\n\t"
            "vxor.vv v20, v20, v20\n\t"
            "vxor.vv v22, v22, v22\n\t"
            "vmadotsu v16, v3, v4, i4\n\t"
            "vmadotsu v18, v3, v5, i4\n\t"
            "vmadotsu v20, v3, v6, i4\n\t"
            "vmadotsu v22, v3, v7, i4\n\t"
            "vsll.vi v16, v16, 4\n\t"
            "vsll.vi v18, v18, 4\n\t"
            "vsll.vi v20, v20, 4\n\t"
            "vsll.vi v22, v22, 4\n\t"
            "vmadotu v16, v2, v4, i4\n\t"
            "vmadotu v18, v2, v5, i4\n\t"
            "vmadotu v20, v2, v6, i4\n\t"
            "vmadotu v22, v2, v7, i4\n\t"
            "vpack.vv v0, v16, v18, 2\n\t"
            "vpack.vv v2, v20, v22, 2\n\t"
            "vpack.vv v16, v0, v2, 3\n\t"
            "vpack.vv v18, v1, v3, 3\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vle8.v v24, (s7)\n\t"
            "vzext.vf4 v20, v24\n\t"
            "vfcvt.f.xu.v v20, v20\n\t"
            "vfmul.vv v20, v20, v8\n\t"
            "vle8.v v24, (s8)\n\t"
            "vzext.vf4 v21, v24\n\t"
            "vfcvt.f.xu.v v21, v21\n\t"
            "vfmul.vv v21, v21, v9\n\t"
            "fcvt.s.w ft0, t1\n\t"
            "fcvt.s.w ft1, t2\n\t"
            "fcvt.s.w ft2, t3\n\t"
            "fcvt.s.w ft3, t4\n\t"
            "vfcvt.f.x.v v16, v16\n\t"
            "vfcvt.f.x.v v17, v17\n\t"
            "vfcvt.f.x.v v18, v18\n\t"
            "vfcvt.f.x.v v19, v19\n\t"
            "vfmul.vv v16, v16, v20\n\t"
            "vfmul.vv v17, v17, v20\n\t"
            "vfmul.vv v18, v18, v20\n\t"
            "vfmul.vv v19, v19, v20\n\t"
            "vfmacc.vf v16, ft0, v21\n\t"
            "vfmacc.vf v17, ft1, v21\n\t"
            "vfmacc.vf v18, ft2, v21\n\t"
            "vfmacc.vf v19, ft3, v21\n\t"
            "vfmacc.vf v28, fa0, v16\n\t"
            "vfmacc.vf v29, fa1, v17\n\t"
            "vfmacc.vf v30, fa2, v18\n\t"
            "vfmacc.vf v31, fa3, v19\n\t"
            "addi s7, s7, 32\n\t"
            "addi s8, s8, 32\n\t"
            "addi t5, t5, -1\n\t"
            "bgtz t5, Q4KN_M4_SUB%=\n\t"
            "add s5, s5, %[tile_bytes]\n\t"
            "addi s1, s1, -1\n\t"
            "bgtz s1, Q4KN_M4_SB%=\n\t"
            "mv s6, %[C]\n\t"
            "mv t5, %[M]\n\t"
            "vsetvli t0, %[N], e32, m1\n\t"
            "vse32.v v28, (s6)\n\t"
            "addi t5, t5, -1\n\t"
            "beqz t5, Q4KN_M4_END%=\n\t"
            "add s6, s6, %[LDC]\n\t"
            "vse32.v v29, (s6)\n\t"
            "addi t5, t5, -1\n\t"
            "beqz t5, Q4KN_M4_END%=\n\t"
            "add s6, s6, %[LDC]\n\t"
            "vse32.v v30, (s6)\n\t"
            "addi t5, t5, -1\n\t"
            "beqz t5, Q4KN_M4_END%=\n\t"
            "add s6, s6, %[LDC]\n\t"
            "vse32.v v31, (s6)\n\t"
            "Q4KN_M4_END%=:\n\t"
            :
            : [A] "r"(quant_a_ptr), [B] "r"(b), [C] "r"(c), [SBLKS] "r"(k_sblks),
              [M] "r"(count_m), [N] "r"(nb_real), [LDC] "r"(ldc * sizeof(float)),
              [tile_bytes] "r"(tile_bytes), [a_hdr_size] "i"(q8_m4al_hdr_size),
              [a_blk_bytes] "i"(q8_m4al_blk_size), [dmin_off] "i"(offsetof(block_q4k_native_32x256, dmin)),
              [sc_off] "i"(offsetof(block_q4k_native_32x256, sc)), [m_off] "i"(offsetof(block_q4k_native_32x256, m)),
              [qs_off] "i"(offsetof(block_q4k_native_32x256, qs))
            : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "t5", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9",
              "fa0", "fa1", "fa2", "fa3", "ft0", "ft1", "ft2", "ft3",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
              "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
              "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
        // clang-format on
    }
}
static void gemm_kernel_i8i4_m8_q4k_native(const uint8_t * quant_a0_ptr,
                                           const uint8_t * quant_a1_ptr,
                                           const uint8_t * quant_b_data,
                                           float *         c_ptr,
                                           size_t          count_n,
                                           size_t          k_sblks,
                                           size_t          ldc) {
    GGML_ASSERT(k_sblks > 0);
    const size_t tile_bytes = sizeof(block_q4k_native_32x256);
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const uint8_t * b       = quant_b_data + (ni / 32) * k_sblks * tile_bytes;
        float *         c       = c_ptr + ni;
        const size_t    nb_real = std::min<size_t>(32, count_n - ni);
        // Loads each 512B weight subblock, d, dmin, sc, and m once across two existing 4-row q8_m4al packs
        // (quant_a0_ptr for rows 0..3 -> v24..v27; quant_a1_ptr for rows 4..7 -> v28..v31). Overlaps dual activation
        // unpack, scalar header loads/conversions, sc/m FP32 setup, and Half 1 IME dot products with Half 0's FP32
        // epilogue while preserving the exact arithmetic order of gemm_kernel_i8i4_m4_q4k_native for bit-exact parity.
        // clang-format off
        __asm__ volatile(
            "mv s1, %[SBLKS]\n\t"
            "mv s2, %[A0]\n\t"
            "mv t6, %[A1]\n\t"
            "mv s5, %[B]\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vxor.vv v24, v24, v24\n\t"
            "vxor.vv v25, v25, v25\n\t"
            "vxor.vv v26, v26, v26\n\t"
            "vxor.vv v27, v27, v27\n\t"
            "vxor.vv v28, v28, v28\n\t"
            "vxor.vv v29, v29, v29\n\t"
            "vxor.vv v30, v30, v30\n\t"
            "vxor.vv v31, v31, v31\n\t"
            ".align 4\n\t"
            "Q4KN_M8_SB%=:\n\t"
            "vsetvli t0, x0, e16, mf2\n\t"
            "vle16.v v12, (s5)\n\t"
            "vfwcvt.f.f.v v8, v12\n\t"
            "addi s4, s5, %[dmin_off]\n\t"
            "vle16.v v12, (s4)\n\t"
            "vfwcvt.f.f.v v9, v12\n\t"
            "addi s7, s5, %[sc_off]\n\t"
            "addi s8, s5, %[m_off]\n\t"
            "addi s9, s5, %[qs_off]\n\t"
            "li t5, 8\n\t"
            // Prolog: preload subblock 0 weights, activation packs, sc/m bytes, and Half 0 headers
            "vl4r.v v4, (s9)\n\t"
            "addi s3, s2, %[a_hdr_size]\n\t"
            "addi s4, t6, %[a_hdr_size]\n\t"
            "vl1r.v v0, (s3)\n\t"
            "vl1r.v v12, (s4)\n\t"
            "addi s9, s9, 512\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vle8.v v20, (s7)\n\t"
            "vle8.v v21, (s8)\n\t"
            "addi s7, s7, 32\n\t"
            "addi s8, s8, 32\n\t"
            "flw fa0, 0(s2)\n\t"
            "flw fa1, 4(s2)\n\t"
            "flw fa2, 8(s2)\n\t"
            "flw fa3, 12(s2)\n\t"
            "lh t1, 16(s2)\n\t"
            "lh t2, 18(s2)\n\t"
            "lh t3, 20(s2)\n\t"
            "lh t4, 22(s2)\n\t"
            "addi s2, s2, %[a_blk_bytes]\n\t"
            "fcvt.s.w ft0, t1\n\t"
            "fcvt.s.w ft1, t2\n\t"
            "fcvt.s.w ft2, t3\n\t"
            "fcvt.s.w ft3, t4\n\t"
            ".align 4\n\t"
            "Q4KN_M8_SUB%=:\n\t"
            // Phase 1: unpack preloaded a0 (v0) -> (v2,v3) and a1 (v12) -> (v14,v15); load Half 1 headers
            "vsetvli t0, x0, e8, m1\n\t"
            "vsrl.vi v1, v0, 4\n\t"
            "vsrl.vi v13, v12, 4\n\t"
            "flw fa4, 0(t6)\n\t"
            "flw fa5, 4(t6)\n\t"
            "flw fa6, 8(t6)\n\t"
            "flw fa7, 12(t6)\n\t"
            "lh t1, 16(t6)\n\t"
            "lh t2, 18(t6)\n\t"
            "lh t3, 20(t6)\n\t"
            "lh t4, 22(t6)\n\t"
            "addi t6, t6, %[a_blk_bytes]\n\t"
            "vnpack4.vv v16, v0, v1, 3\n\t"
            "vnpack4.vv v18, v12, v13, 3\n\t"
            "fcvt.s.w ft4, t1\n\t"
            "fcvt.s.w ft5, t2\n\t"
            "fcvt.s.w ft6, t3\n\t"
            "fcvt.s.w ft7, t4\n\t"
            "vupack.vv v2, v16, v16, 2\n\t"
            "vupack.vv v14, v18, v18, 2\n\t"
            // Phase 2: single e32,m1 block; consume preloaded sc/m (v20,v21) first, then overlap Half 0 & Half 1
            "vsetvli t0, x0, e32, m1\n\t"
            "vzext.vf4 v10, v20\n\t"
            "vzext.vf4 v11, v21\n\t"
            "vxor.vv v16, v16, v16\n\t"
            "vxor.vv v18, v18, v18\n\t"
            "vxor.vv v20, v20, v20\n\t"
            "vxor.vv v22, v22, v22\n\t"
            "vmadotsu v16, v3, v4, i4\n\t"
            "vfcvt.f.xu.v v10, v10\n\t"
            "vmadotsu v18, v3, v5, i4\n\t"
            "vfcvt.f.xu.v v11, v11\n\t"
            "vmadotsu v20, v3, v6, i4\n\t"
            "vfmul.vv v10, v10, v8\n\t"
            "vmadotsu v22, v3, v7, i4\n\t"
            "vfmul.vv v11, v11, v9\n\t"
            "vsll.vi v16, v16, 4\n\t"
            "vsll.vi v18, v18, 4\n\t"
            "vsll.vi v20, v20, 4\n\t"
            "vsll.vi v22, v22, 4\n\t"
            "vmadotu v16, v2, v4, i4\n\t"
            "vmadotu v18, v2, v5, i4\n\t"
            "vmadotu v20, v2, v6, i4\n\t"
            "vmadotu v22, v2, v7, i4\n\t"
            "vpack.vv v0, v16, v18, 2\n\t"
            "vpack.vv v2, v20, v22, 2\n\t"
            "vpack.vv v12, v0, v2, 3\n\t"
            // Overlap Half 1 vxor+vmadotsu (v16,v18,v20,v22) with Half 0 rows 0..1 FP32 epilogue (v12,v13)
            "vxor.vv v16, v16, v16\n\t"
            "vfcvt.f.x.v v12, v12\n\t"
            "vxor.vv v18, v18, v18\n\t"
            "vfcvt.f.x.v v13, v13\n\t"
            "vxor.vv v20, v20, v20\n\t"
            "vfmul.vv v12, v12, v10\n\t"
            "vxor.vv v22, v22, v22\n\t"
            "vfmul.vv v13, v13, v10\n\t"
            "vmadotsu v16, v15, v4, i4\n\t"
            "vfmacc.vf v12, ft0, v11\n\t"
            "vmadotsu v18, v15, v5, i4\n\t"
            "vfmacc.vf v13, ft1, v11\n\t"
            "vmadotsu v20, v15, v6, i4\n\t"
            "vfmacc.vf v24, fa0, v12\n\t"
            "vmadotsu v22, v15, v7, i4\n\t"
            "vfmacc.vf v25, fa1, v13\n\t"
            // Overlap Half 1 vsll+vmadotu with Half 0 rows 2..3 FP32 epilogue (reusing v12,v13)
            "vpack.vv v12, v1, v3, 3\n\t"
            "vsll.vi v16, v16, 4\n\t"
            "vsll.vi v18, v18, 4\n\t"
            "vfcvt.f.x.v v12, v12\n\t"
            "vsll.vi v20, v20, 4\n\t"
            "vfcvt.f.x.v v13, v13\n\t"
            "vsll.vi v22, v22, 4\n\t"
            "vfmul.vv v12, v12, v10\n\t"
            "vmadotu v16, v14, v4, i4\n\t"
            "vfmul.vv v13, v13, v10\n\t"
            "vmadotu v18, v14, v5, i4\n\t"
            "vfmacc.vf v12, ft2, v11\n\t"
            "vmadotu v20, v14, v6, i4\n\t"
            "vfmacc.vf v13, ft3, v11\n\t"
            "vmadotu v22, v14, v7, i4\n\t"
            "vfmacc.vf v26, fa2, v12\n\t"
            "vfmacc.vf v27, fa3, v13\n\t"
            // Half 1 pack into v16..v19 (v4..v7, v0, v12, v20, v21, fa0..fa3, ft0..ft3 are now free)
            "vpack.vv v0, v16, v18, 2\n\t"
            "vpack.vv v2, v20, v22, 2\n\t"
            "vpack.vv v16, v0, v2, 3\n\t"
            "vpack.vv v18, v1, v3, 3\n\t"
            "addi t5, t5, -1\n\t"
            "beqz t5, Q4KN_M8_SUB_LAST%=\n\t"
            // Software-pipelined Half 1 FP32 epilogue interleaved with next subblock's loads
            "vfcvt.f.x.v v16, v16\n\t"
            "vl4r.v v4, (s9)\n\t"
            "vfcvt.f.x.v v17, v17\n\t"
            "addi s3, s2, %[a_hdr_size]\n\t"
            "addi s4, t6, %[a_hdr_size]\n\t"
            "vfcvt.f.x.v v18, v18\n\t"
            "vl1r.v v0, (s3)\n\t"
            "vfcvt.f.x.v v19, v19\n\t"
            "vl1r.v v12, (s4)\n\t"
            "addi s9, s9, 512\n\t"
            "vfmul.vv v16, v16, v10\n\t"
            "vle8.v v20, (s7)\n\t"
            "vfmul.vv v17, v17, v10\n\t"
            "vle8.v v21, (s8)\n\t"
            "addi s7, s7, 32\n\t"
            "addi s8, s8, 32\n\t"
            "vfmul.vv v18, v18, v10\n\t"
            "flw fa0, 0(s2)\n\t"
            "flw fa1, 4(s2)\n\t"
            "vfmul.vv v19, v19, v10\n\t"
            "flw fa2, 8(s2)\n\t"
            "flw fa3, 12(s2)\n\t"
            "vfmacc.vf v16, ft4, v11\n\t"
            "lh t1, 16(s2)\n\t"
            "lh t2, 18(s2)\n\t"
            "vfmacc.vf v17, ft5, v11\n\t"
            "lh t3, 20(s2)\n\t"
            "lh t4, 22(s2)\n\t"
            "addi s2, s2, %[a_blk_bytes]\n\t"
            "vfmacc.vf v18, ft6, v11\n\t"
            "fcvt.s.w ft0, t1\n\t"
            "fcvt.s.w ft1, t2\n\t"
            "vfmacc.vf v19, ft7, v11\n\t"
            "fcvt.s.w ft2, t3\n\t"
            "fcvt.s.w ft3, t4\n\t"
            "vfmacc.vf v28, fa4, v16\n\t"
            "vfmacc.vf v29, fa5, v17\n\t"
            "vfmacc.vf v30, fa6, v18\n\t"
            "vfmacc.vf v31, fa7, v19\n\t"
            "j Q4KN_M8_SUB%=\n\t"
            ".align 4\n\t"
            "Q4KN_M8_SUB_LAST%=:\n\t"
            "vfcvt.f.x.v v16, v16\n\t"
            "vfcvt.f.x.v v17, v17\n\t"
            "vfcvt.f.x.v v18, v18\n\t"
            "vfcvt.f.x.v v19, v19\n\t"
            "vfmul.vv v16, v16, v10\n\t"
            "vfmul.vv v17, v17, v10\n\t"
            "vfmul.vv v18, v18, v10\n\t"
            "vfmul.vv v19, v19, v10\n\t"
            "vfmacc.vf v16, ft4, v11\n\t"
            "vfmacc.vf v17, ft5, v11\n\t"
            "vfmacc.vf v18, ft6, v11\n\t"
            "vfmacc.vf v19, ft7, v11\n\t"
            "vfmacc.vf v28, fa4, v16\n\t"
            "vfmacc.vf v29, fa5, v17\n\t"
            "vfmacc.vf v30, fa6, v18\n\t"
            "vfmacc.vf v31, fa7, v19\n\t"
            "add s5, s5, %[tile_bytes]\n\t"
            "addi s1, s1, -1\n\t"
            "bgtz s1, Q4KN_M8_SB%=\n\t"
            "mv s6, %[C]\n\t"
            "vsetvli t0, %[N], e32, m1\n\t"
            "vse32.v v24, (s6)\n\t"
            "add s6, s6, %[LDC]\n\t"
            "vse32.v v25, (s6)\n\t"
            "add s6, s6, %[LDC]\n\t"
            "vse32.v v26, (s6)\n\t"
            "add s6, s6, %[LDC]\n\t"
            "vse32.v v27, (s6)\n\t"
            "add s6, s6, %[LDC]\n\t"
            "vse32.v v28, (s6)\n\t"
            "add s6, s6, %[LDC]\n\t"
            "vse32.v v29, (s6)\n\t"
            "add s6, s6, %[LDC]\n\t"
            "vse32.v v30, (s6)\n\t"
            "add s6, s6, %[LDC]\n\t"
            "vse32.v v31, (s6)\n\t"
            :
            : [A0] "r"(quant_a0_ptr), [A1] "r"(quant_a1_ptr), [B] "r"(b), [C] "r"(c), [SBLKS] "r"(k_sblks),
              [N] "r"(nb_real), [LDC] "r"(ldc * sizeof(float)), [tile_bytes] "r"(tile_bytes),
              [a_hdr_size] "i"(q8_m4al_hdr_size), [a_blk_bytes] "i"(q8_m4al_blk_size),
              [dmin_off] "i"(offsetof(block_q4k_native_32x256, dmin)),
              [sc_off] "i"(offsetof(block_q4k_native_32x256, sc)), [m_off] "i"(offsetof(block_q4k_native_32x256, m)),
              [qs_off] "i"(offsetof(block_q4k_native_32x256, qs))
            : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",
              "s9", "fa0", "fa1", "fa2", "fa3", "fa4", "fa5", "fa6", "fa7",
              "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
              "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
              "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
        // clang-format on
    }
}
#endif

size_t q4_k_native_gemm(const uint8_t * qa, const uint8_t * qb, float * c, size_t count_m, size_t count_n,
                        size_t k_blocks, size_t ldc, bool reference) {
    const size_t pack4_bytes = k_blocks * 8 * q8_m4al_blk_size;
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    if (!reference) {
        if (count_m >= 8) {
            gemm_kernel_i8i4_m8_q4k_native(qa, qa + pack4_bytes, qb, c, count_n, k_blocks, ldc);
            return 8;
        }
        if (count_m >= 4) {
            gemm_kernel_i8i4_m4_q4k_native(qa, qb, c, 4, count_n, k_blocks, ldc);
            return 4;
        }
        gemm_kernel_i8i4_m1_q4k_native(qa, qb, c, count_n, k_blocks);
        return 1;
    }
#endif
    if (count_m >= 8) {
        gemm_kernel_i8i4_q4k_native_mrow_ref<4>(qa, qb, c, count_n, k_blocks, ldc);
        gemm_kernel_i8i4_q4k_native_mrow_ref<4>(qa + pack4_bytes, qb, c + 4 * ldc, count_n, k_blocks, ldc);
        return 8;
    }
    if (count_m >= 4) {
        gemm_kernel_i8i4_q4k_native_mrow_ref<4>(qa, qb, c, count_n, k_blocks, ldc);
        return 4;
    }
    gemm_kernel_i8i4_q4k_native_mrow_ref<1>(qa, qb, c, count_n, k_blocks, ldc);
    return 1;
}

void q4_k_native_gemm_m2(const uint8_t * qa0, const uint8_t * qa1, const uint8_t * qb, float * c0, float * c1,
                         size_t count_n, size_t k_blocks, bool reference) {
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    if (!reference) {
        gemm_kernel_i8i4_m2_q4k_native(qa0, qa1, qb, c0, c1, count_n, k_blocks);
        return;
    }
#endif
    (void) reference;
    gemm_kernel_i8i4_q4k_native_mrow_ref<1>(qa0, qb, c0, count_n, k_blocks, count_n);
    gemm_kernel_i8i4_q4k_native_mrow_ref<1>(qa1, qb, c1, count_n, k_blocks, count_n);
}

#if defined(GGML_FLAGOS_SPACEMIT_IME2)
// Ported verbatim from spacemit-com/llama.cpp@v0.2.6 (ime2_kernels.cpp:4168-4243)
#define SPACEMIT_Q6_DOT_HALF(A) \
    "vl1r.v v12, (t3)\n\t" \
    "addi t3, t3, 128\n\t" \
    "vl1r.v v13, (t3)\n\t" \
    "addi t3, t3, 128\n\t" \
    "vl1r.v v14, (t3)\n\t" \
    "addi t3, t3, 128\n\t" \
    "vsetvli t0, zero, e8, m1, ta, ma\n\t" \
    "vsra.vi v8, v12, 2\n\t" \
    "vsra.vi v9, v13, 2\n\t" \
    "vsra.vi v10, v14, 2\n\t" \
    "vsll.vi v11, v14, 6\n\t" \
    "vand.vi v15, v13, 3\n\t" \
    "vsll.vi v15, v15, 4\n\t" \
    "vor.vv v11, v11, v15\n\t" \
    "vand.vi v15, v12, 3\n\t" \
    "vsll.vi v15, v15, 2\n\t" \
    "vor.vv v11, v11, v15\n\t" \
    "vsra.vi v11, v11, 2\n\t" \
    "vsetvli t0, zero, e8, mf4, ta, ma\n\t" \
    "vle8.v v5, (%[b])\n\t" \
    "addi %[b], %[b], 32\n\t" \
    "vsetvli t0, zero, e32, m1, ta, ma\n\t" \
    "vxor.vv v16, v16, v16\n\t" \
    "vxor.vv v18, v16, v16\n\t" \
    "vxor.vv v20, v16, v16\n\t" \
    "vxor.vv v22, v16, v16\n\t" \
    "vmadot v16, " A ", v8, i8\n\t" \
    "vmadot v18, " A ", v9, i8\n\t" \
    "vmadot v20, " A ", v10, i8\n\t" \
    "vmadot v22, " A ", v11, i8\n\t" \
    "vpack.vv v24, v16, v18, 2\n\t" \
    "vpack.vv v26, v20, v22, 2\n\t" \
    "vpack.vv v16, v24, v26, 3\n\t" \
    "vsext.vf4 v6, v5\n\t"

static void q6_compact_dot_tile_ime2(const uint8_t * quant_a, const uint8_t * packed, float * output,
                                     size_t k256_blocks) {
    GGML_ASSERT(k256_blocks > 0);
    __asm__ volatile(
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        "vmv.v.i v2, 0\n\t"
        "1:\n\t"
        "vsetvli t0, zero, e16, mf2, ta, ma\n\t"
        "vle16.v v28, (%[b])\n\t"
        "vfwcvt.f.f.v v30, v28\n\t"
        "addi %[b], %[b], 64\n\t"
        "addi t3, %[b], 576\n\t"
        "li t2, 8\n\t"
        "2:\n\t"
        "flw ft0, (%[a])\n\t"
        "addi t1, %[a], 6\n\t"
        "vsetvli t0, zero, e8, mf4, ta, ma\n\t"
        "vle8.v v3, (t1)\n\t"
        "addi %[a], %[a], 38\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        "vslidedown.vi v4, v3, 4\n\t"
        SPACEMIT_Q6_DOT_HALF("v3")
        "vmul.vv v7, v16, v6\n\t"
        SPACEMIT_Q6_DOT_HALF("v4")
        "vmacc.vv v7, v16, v6\n\t"
        "vfcvt.f.x.v v7, v7\n\t"
        "vfmul.vf v1, v30, ft0\n\t"
        "vfmacc.vv v2, v1, v7\n\t"
        "addi t2, t2, -1\n\t"
        "bnez t2, 2b\n\t"
        "mv %[b], t3\n\t"
        "addi %[n], %[n], -1\n\t"
        "bnez %[n], 1b\n\t"
        "vse32.v v2, (%[out])\n\t"
        : [a] "+&r"(quant_a), [b] "+&r"(packed), [n] "+&r"(k256_blocks)
        : [out] "r"(output)
        : "memory", "t0", "t1", "t2", "t3", "ft0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
          "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
          "v27", "v28", "v30");
}
#undef SPACEMIT_Q6_DOT_HALF
#endif

static void q6_compact_dot_tile_ref(const uint8_t * quant_a, const uint8_t * packed, float * output,
                                    size_t k256_blocks) {
    float acc[32] = {};
    for (size_t blk = 0; blk < k256_blocks; ++blk) {
        const uint8_t * tile = packed + blk * q6_compact_tile_bytes;
        float           dw[32];
        for (size_t r = 0; r < 32; ++r) {
            ggml_fp16_t dh;
            std::memcpy(&dh, tile + 2 * r, sizeof(dh));
            dw[r] = GGML_FP16_TO_FP32(dh);
        }
        for (size_t t = 0; t < 8; ++t) {
            const uint8_t * a_blk = quant_a + (blk * 8 + t) * q8_blk_size(32, true);
            float           da;
            std::memcpy(&da, a_blk, sizeof(da));
            const int8_t * qa        = reinterpret_cast<const int8_t *>(a_blk + 6);
            int32_t        sum32[32] = {};
            for (size_t h = 0; h < 2; ++h) {
                const size_t    group   = 2 * t + h;
                const int8_t *  scales  = reinterpret_cast<const int8_t *>(tile + 64 + group * q6_compact_scale_stride);
                const uint8_t * payload = tile + q6_compact_payload_offset + group * q6_compact_payload_stride;
                const int8_t *  qa_half = qa + h * 16;
                for (size_t r = 0; r < 32; ++r) {
                    const size_t b   = r / 8;
                    const size_t rr  = r % 8;
                    int32_t      dot = 0;
                    for (size_t i = 0; i < 16; ++i) {
                        const uint8_t * lane = payload + rr * 16 + i;
                        const uint8_t   u8   = b < 3 ? (uint8_t) (lane[b * 128] & 0xFCu) :
                                                       (uint8_t) ((lane[256] << 6) | ((lane[128] & 3u) << 4) |
                                                                  ((lane[0] & 3u) << 2));
                        const int32_t   w6   = (int32_t) static_cast<int8_t>(u8) / 4;
                        dot += (int32_t) qa_half[i] * w6;
                    }
                    sum32[r] += dot * (int32_t) scales[r];
                }
            }
            for (size_t r = 0; r < 32; ++r) {
                acc[r] += (dw[r] * da) * (float) sum32[r];
            }
        }
    }
    std::memcpy(output, acc, sizeof(acc));
}

void q6_compact_dot_tile(const uint8_t * qa, const uint8_t * qb, float * out, size_t k256_blocks, bool reference) {
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    if (!reference) {
        q6_compact_dot_tile_ime2(qa, qb, out, k256_blocks);
        return;
    }
#endif
    (void) reference;
    q6_compact_dot_tile_ref(qa, qb, out, k256_blocks);
}

// never inlined: memcpy1d's inline asm does not declare the vector registers it overwrites, so it must stay behind a
// call, where the vector ABI makes every vector register caller-saved
__attribute__((noinline)) void copy(void * dst, const void * src, size_t size) {
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    memcpy1d(dst, src, (int64_t) size);
#else
    std::memcpy(dst, src, size);
#endif
}

int repack_q4_0(ggml_tensor * t, const void * data, size_t size) {
    return repack_q4_0_to_q4_0_256_32_bl_ref(t, 32, data, size);
}

// inverse of repack_q4_0_to_q4_0_256_32_bl_ref and make_block_q4_0x32: restores the GGUF Q4_0 bytes, the stored nibble
// bytes ^ flip first (0 for q4_0 32x256, 0x88 for q4_0s)
static void unpack_q4_0_xor(const ggml_tensor * t, void * data, uint8_t flip) {
    const block_q4_0x32x256 * src     = static_cast<const block_q4_0x32x256 *>(t->data);
    block_q4_0 *              dst     = static_cast<block_q4_0 *>(data);
    const int64_t             nrow    = ggml_nrows(t);
    const int64_t             nblocks = t->ne[0] / QK4_0;

    for (int64_t b = 0; b < nrow; b += 32) {
        const int64_t nr = std::min<int64_t>(32, nrow - b);
        for (int64_t x = 0; x < nblocks; x += 8, src++) {
            for (int64_t j = 0; j < 8; j++) {
                const block_q4_0x32 & in = src->blocks[j];
                for (int64_t i = 0; i < nr; i++) {
                    block_q4_0 & out = dst[x + j + i * nblocks];
                    out.d            = in.d[i];
                    for (int64_t k = 0; k < QK4_0 / 4; k++) {
                        const uint8_t lo = (uint8_t) (in.qs[i * QK4_0 / 2 + k] ^ flip);  // 2k, 2k + 1
                        const uint8_t hi = (uint8_t) (in.qs[i * QK4_0 / 2 + QK4_0 / 4 + k] ^ flip);  // 2k + 16, + 17
                        out.qs[2 * k]        = (uint8_t) ((lo & 0x0F) | ((hi & 0x0F) << 4));
                        out.qs[2 * k + 1]    = (uint8_t) ((lo >> 4) | (hi & 0xF0));
                    }
                }
            }
        }
        dst += nr * nblocks;
    }
}

void unpack_q4_0(const ggml_tensor * t, void * data) {
    unpack_q4_0_xor(t, data, 0);
}

// flagos: the q4_0s layout (repack.cpp 1761-1779 of SpacemiT's fork): repack_q4_0, then every nibble byte ^ 0x88, the
// fp16 scales untouched
int repack_q4_0s(ggml_tensor * t, const void * data, size_t size) {
    const int rc = repack_q4_0(t, data, size);
    if (rc != 0) {
        return rc;
    }
    block_q4_0x32x256 * blk = static_cast<block_q4_0x32x256 *>(t->data);
    const int64_t       n   = (int64_t) div_round_up((size_t) ggml_nrows(t), row_tile) * (t->ne[0] / (int64_t) q4_0_k_block);
    for (int64_t i = 0; i < n; i++) {
        for (block_q4_0x32 & b : blk[i].blocks) {
            for (uint8_t & q : b.qs) {
                q ^= 0x88;
            }
        }
    }
    return 0;
}

void unpack_q4_0s(const ggml_tensor * t, void * data) {
    unpack_q4_0_xor(t, data, 0x88);
}

int repack_q8_0(ggml_tensor * t, const void * data, size_t size) {
    return repack_q8_0_to_q8_0_32_bl_ref(t, 32, data, size);
}

// inverse of repack_q8_0_to_q8_0_32_bl_ref and make_block_q8_0x32: restores the GGUF Q8_0 bytes
void unpack_q8_0(const ggml_tensor * t, void * data) {
    const block_q8_0x32 * src     = static_cast<const block_q8_0x32 *>(t->data);
    block_q8_0 *          dst     = static_cast<block_q8_0 *>(data);
    const int64_t         nrow    = ggml_nrows(t);
    const int64_t         nblocks = t->ne[0] / QK8_0;

    for (int64_t b = 0; b < nrow; b += 32) {
        const int64_t nr = std::min<int64_t>(32, nrow - b);
        for (int64_t x = 0; x < nblocks; x++, src++) {
            for (int64_t i = 0; i < nr; i++) {
                block_q8_0 & out = dst[x + i * nblocks];
                out.d            = src->d[i];
                read_q8_0x32_row(src->qs, (size_t) i, out.qs);
            }
        }
        dst += nr * nblocks;
    }
}

int repack_q6_k(ggml_tensor * t, const void * data, size_t size) {
    return repack_q6_k_to_q8_0_32_bl_ref(t, 32, data, size);
}

// the requantization in repack_q6_k_to_q8_0_32_bl_ref cannot be undone: Q6_K cannot express the stored Q8_0 values, so
// this returns the nearest Q6_K, the stored values quantized again with ggml's Q6_K quantizer. The read-back is
// approximate: it differs from the weights the kernels compute with by about one Q6_K rounding (plan.md, M2c.2 design).
// One 32-row group at a time, so the temporary stays at 32 rows of floats (the Qwen3-4B head has 389M weights).
void unpack_q6_k(const ggml_tensor * t, void * data) {
    const block_q8_0x32 * src      = static_cast<const block_q8_0x32 *>(t->data);
    const int64_t         nrow     = ggml_nrows(t);
    const int64_t         k        = t->ne[0];
    const int64_t         nblocks  = k / QK8_0;
    const size_t          row_size = ggml_row_size(GGML_TYPE_Q6_K, k);
    std::vector<float>    rows((size_t) (32 * k));

    for (int64_t b = 0; b < nrow; b += 32) {
        const int64_t nr = std::min<int64_t>(32, nrow - b);
        for (int64_t x = 0; x < nblocks; x++, src++) {
            for (int64_t i = 0; i < nr; i++) {
                const float d = GGML_FP16_TO_FP32(src->d[i]);
                int8_t      v[QK8_0];
                read_q8_0x32_row(src->qs, (size_t) i, v);
                for (int64_t j = 0; j < QK8_0; j++) {
                    rows[i * k + x * QK8_0 + j] = d * (float) v[j];
                }
            }
        }
        ggml_quantize_chunk(GGML_TYPE_Q6_K, rows.data(), static_cast<char *>(data) + b * row_size, 0, nr, k, nullptr);
    }
}

// Generalized lossless Q6_K compact N32/K256 repack/unpack (ported from spacemit-com/llama.cpp@v0.2.6
// repack.cpp:1076-1167, generalized from hardcoded 2048x248320 to any K % 256 == 0, nrows % 32 == 0).
static uint8_t q6_signed_bits(const uint8_t * block, size_t k) {
    const size_t  chunk   = k / 128;
    const size_t  quarter = (k / 32) % 4;
    const size_t  i       = k % 32;
    const uint8_t lo      = block[64 * chunk + 32 * (quarter % 2) + i];
    const uint8_t hi      = block[128 + 32 * chunk + i];
    return (uint8_t) ((((lo >> (4 * (quarter / 2))) & 15u) | (((hi >> (2 * quarter)) & 3u) << 4)) ^ 32u);
}

static void q6_compact_pack_tile(const void * raw, size_t row_stride_blocks, size_t real_rows, void * packed) {
    GGML_ASSERT(real_rows <= 32 && row_stride_blocks > 0);
    const auto * src = static_cast<const uint8_t *>(raw);
    auto *       dst = static_cast<uint8_t *>(packed);
    std::memset(dst, 0, q6_compact_tile_bytes);
    for (size_t r = 0; r < real_rows; ++r) {
        std::memcpy(dst + 2 * r, src + r * row_stride_blocks * sizeof(block_q6_K) + 208, 2);
    }
    for (size_t group = 0; group < 16; ++group) {
        uint8_t * scales  = dst + 64 + group * q6_compact_scale_stride;
        uint8_t * payload = dst + q6_compact_payload_offset + group * q6_compact_payload_stride;
        for (size_t r = 0; r < real_rows; ++r) {
            scales[r] = src[r * row_stride_blocks * sizeof(block_q6_K) + 192 + group];
        }
        for (size_t r = 0; r < 8; ++r) {
            for (size_t k = 0; k < 16; ++k) {
                uint8_t q[4] = {};
                for (size_t b = 0; b < 4; ++b) {
                    const size_t row = 8 * b + r;
                    if (row < real_rows) {
                        q[b] = q6_signed_bits(src + row * row_stride_blocks * sizeof(block_q6_K), group * 16 + k);
                    }
                }
                for (size_t b = 0; b < 3; ++b) {
                    payload[b * 128 + r * 16 + k] = (uint8_t) ((q[b] << 2) | ((q[3] >> (b * 2)) & 3u));
                }
            }
        }
    }
}

static void q6_compact_unpack_tile(const uint8_t * tile, block_q6_K * raw, size_t stride, size_t real_rows) {
    for (size_t r = 0; r < real_rows; ++r) {
        block_q6_K & block = raw[r * stride];
        std::memset(&block, 0, sizeof(block));
        std::memcpy(&block.d, tile + 2 * r, sizeof(block.d));
        for (size_t group = 0; group < 16; ++group) {
            const uint8_t * scales  = tile + 64 + group * q6_compact_scale_stride;
            const uint8_t * payload = tile + q6_compact_payload_offset + group * q6_compact_payload_stride;
            std::memcpy(&block.scales[group], scales + r, 1);
            for (size_t i = 0; i < 16; ++i) {
                const uint8_t * lane = payload + (r % 8) * 16 + i;
                const uint8_t   bits = r < 24 ? (uint8_t) (lane[(r / 8) * 128] >> 2) :
                                                (uint8_t) ((lane[0] & 3u) | ((lane[128] & 3u) << 2) |
                                                           ((lane[256] & 3u) << 4));
                const uint8_t   code = (uint8_t) (bits ^ 32u);
                const size_t    k    = group * 16 + i;
                const size_t    q    = (k / 32) % 4;
                block.ql[(k / 128) * 64 + (q % 2) * 32 + k % 32] |= (uint8_t) ((code & 15u) << (4 * (q / 2)));
                block.qh[(k / 128) * 32 + k % 32] |= (uint8_t) ((code >> 4) << (2 * q));
            }
        }
    }
}

int repack_q6_compact(ggml_tensor * t, const void * data, size_t size) {
    static_assert(sizeof(block_q6_K) == 210, "block_q6_K size");
    const int64_t nrow = ggml_nrows(t);
    if (t->type != GGML_TYPE_Q6_K || size != ggml_nbytes(t) || !ggml_is_contiguous(t) ||
        t->ne[0] % (int64_t) q6_compact_k_block != 0 || nrow <= 0) {
        return -1;
    }
    const size_t       blocks = (size_t) t->ne[0] / QK_K;
    auto *             dst    = static_cast<uint8_t *>(t->data);
    const block_q6_K * src    = static_cast<const block_q6_K *>(data);
    for (int64_t n = 0; n < nrow; n += 32) {
        const size_t real_rows = (size_t) std::min<int64_t>(32, nrow - n);
        for (size_t b = 0; b < blocks; ++b) {
            q6_compact_pack_tile(src + (size_t) n * blocks + b, blocks, real_rows, dst);
            dst += q6_compact_tile_bytes;
        }
    }
    return 0;
}

void unpack_q6_compact(const ggml_tensor * t, void * data) {
    const int64_t nrow = ggml_nrows(t);
    GGML_ASSERT(t->type == GGML_TYPE_Q6_K && t->ne[0] % (int64_t) q6_compact_k_block == 0 && nrow > 0);
    const size_t    blocks = (size_t) t->ne[0] / QK_K;
    const uint8_t * src    = static_cast<const uint8_t *>(t->data);
    block_q6_K *    dst    = static_cast<block_q6_K *>(data);
    for (int64_t n = 0; n < nrow; n += 32) {
        const size_t real_rows = (size_t) std::min<int64_t>(32, nrow - n);
        for (size_t b = 0; b < blocks; ++b) {
            q6_compact_unpack_tile(src, dst + (size_t) n * blocks + b, blocks, real_rows);
            src += q6_compact_tile_bytes;
        }
    }
}

// flagos: nr (at most 32) rows of k floats quantized to Q8_0 by ggml's own quantizer (per 32 values d = max|w| / 127,
// q = round(w / d); quantize_row_q8_0_ref) into q8 (32 * k / QK8_0 blocks), then stored as one 32-row group of the q8_0
// 32x32 layout as repack_q8_0_to_q8_0_32_bl_ref stores Q8_0, the rows past nr zero. Returns the next group
static block_q8_0x32 * quantize_q8_0_group(const float * rows, int64_t nr, int64_t k, block_q8_0 * q8,
                                           block_q8_0x32 * dst) {
    const int64_t nblocks = k / QK8_0;
    block_q8_0    group[32];
    ggml_quantize_chunk(GGML_TYPE_Q8_0, rows, q8, 0, nr, k, nullptr);
    for (int64_t x = 0; x < nblocks; x++) {
        int64_t i = 0;
        for (; i < nr; i++) {
            group[i] = q8[x + i * nblocks];
        }
        for (; i < 32; i++) {
            std::memset(&group[i], 0, sizeof(block_q8_0));
        }
        *dst++ = make_block_q8_0x32(group, 32);
    }
    return dst;
}

// flagos: Q4_1 weights requantized to Q8_0 by ggml's own quantizer (quantize_q8_0_group). Each weight moves by at most
// half a Q8_0 step, where the q4_1 32x32 layout moves every weight of a block by its minimum's rounding to a whole Q4_1
// step (fusion-and-splitting.md section 7.3, 2026-10-23). 32 rows at a time
int repack_q4_1_q8_0(ggml_tensor * t, const void * data, size_t size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q4_1);
    const int64_t nrow    = ggml_nrows(t);
    const int64_t k       = t->ne[0];
    const int64_t nblocks = k / QK8_0;
    if (k % QK8_0 != 0 || size != ggml_nbytes(t)) {
        return -1;
    }
    const size_t            row_size = ggml_row_size(GGML_TYPE_Q4_1, k);
    const uint8_t *         src      = static_cast<const uint8_t *>(data);
    block_q8_0x32 *         dst      = static_cast<block_q8_0x32 *>(t->data);
    std::vector<float>      rows((size_t) (32 * k));
    std::vector<block_q8_0> q8((size_t) (32 * nblocks));

    for (int64_t b = 0; b < nrow; b += 32) {
        const int64_t nr = std::min<int64_t>(32, nrow - b);
        ggml_get_type_traits(GGML_TYPE_Q4_1)->to_float(src + b * row_size, rows.data(), nr * k);
        dst = quantize_q8_0_group(rows.data(), nr, k, q8.data(), dst);
    }
    return 0;
}

// flagos: the F32 MoE router weight quantized to Q8_0 at load, as SpacemiT's fork does (ggml-spacemit repack.cpp
// repack_f32_to_q8_0_32: quantize_row_q8_0_ref per row, then the q8_0 32x32 layout). 32 rows at a time
int repack_f32_q8_0(ggml_tensor * t, const void * data, size_t size) {
    GGML_ASSERT(t->type == GGML_TYPE_F32);
    const int64_t nrow    = ggml_nrows(t);
    const int64_t k       = t->ne[0];
    const int64_t nblocks = k / QK8_0;
    if (k % QK8_0 != 0 || size != ggml_nbytes(t)) {
        return -1;
    }
    const float *           src = static_cast<const float *>(data);
    block_q8_0x32 *         dst = static_cast<block_q8_0x32 *>(t->data);
    std::vector<block_q8_0> q8((size_t) (32 * nblocks));

    for (int64_t b = 0; b < nrow; b += 32) {
        dst = quantize_q8_0_group(src + b * k, std::min<int64_t>(32, nrow - b), k, q8.data(), dst);
    }
    return 0;
}

// flagos: the stored Q8_0 values d * qs as floats in ggml's row order, as ggml's dequantize_row_q8_0 gives them
void unpack_f32_q8_0(const ggml_tensor * t, void * data) {
    const block_q8_0x32 * src  = static_cast<const block_q8_0x32 *>(t->data);
    float *               dst  = static_cast<float *>(data);
    const int64_t         nrow = ggml_nrows(t);
    const int64_t         k    = t->ne[0];

    for (int64_t b = 0; b < nrow; b += 32) {
        const int64_t nr = std::min<int64_t>(32, nrow - b);
        for (int64_t x = 0; x < k / QK8_0; x++, src++) {
            for (int64_t i = 0; i < nr; i++) {
                const float d = GGML_FP16_TO_FP32(src->d[i]);
                int8_t      v[QK8_0];
                read_q8_0x32_row(src->qs, (size_t) i, v);
                for (int64_t j = 0; j < QK8_0; j++) {
                    dst[(b + i) * k + x * QK8_0 + j] = d * (float) v[j];
                }
            }
        }
    }
}

// flagos: as unpack_q6_k, the requantization cannot be undone: Q4_1 cannot express the stored Q8_0 values, so this
// returns the nearest Q4_1, the stored values quantized again with ggml's Q4_1 quantizer (approximate)
void unpack_q4_1_q8_0(const ggml_tensor * t, void * data) {
    const block_q8_0x32 * src      = static_cast<const block_q8_0x32 *>(t->data);
    const int64_t         nrow     = ggml_nrows(t);
    const int64_t         k        = t->ne[0];
    const int64_t         nblocks  = k / QK8_0;
    const size_t          row_size = ggml_row_size(GGML_TYPE_Q4_1, k);
    std::vector<float>    rows((size_t) (32 * k));

    for (int64_t b = 0; b < nrow; b += 32) {
        const int64_t nr = std::min<int64_t>(32, nrow - b);
        for (int64_t x = 0; x < nblocks; x++, src++) {
            for (int64_t i = 0; i < nr; i++) {
                const float d = GGML_FP16_TO_FP32(src->d[i]);
                int8_t      v[QK8_0];
                read_q8_0x32_row(src->qs, (size_t) i, v);
                for (int64_t j = 0; j < QK8_0; j++) {
                    rows[i * k + x * QK8_0 + j] = d * (float) v[j];
                }
            }
        }
        ggml_quantize_chunk(GGML_TYPE_Q4_1, rows.data(), static_cast<char *>(data) + b * row_size, 0, nr, k, nullptr);
    }
}

// flagos: Q5_0 stored as Q8_0, as SpacemiT's fork does (ggml-spacemit repack.cpp repack_q5_0_to_q8_0_32): ggml's Q5_0
// weight j of a block is d * (q - 16), q = (qs nibble) | (bit j of qh) << 4 in [0, 31] (dequantize_row_q5_0), so the
// Q8_0 block of the same fp16 d and qs = q - 16 in [-16, 15] holds the same values exactly. Then the q8_0 32x32 layout
// as repack_q8_0_to_q8_0_32_bl_ref stores Q8_0, 32 rows at a time; the only temporary is one group of 32 blocks
static block_q8_0 q5_0_to_q8_0(const block_q5_0 & in) {
    block_q8_0 out;
    uint32_t   qh;
    std::memcpy(&qh, in.qh, sizeof(qh));
    out.d = in.d;
    for (int j = 0; j < QK5_0 / 2; j++) {
        const uint8_t xh_0          = (uint8_t) (((qh >> j) << 4) & 0x10);
        const uint8_t xh_1          = (uint8_t) ((qh >> (j + 12)) & 0x10);
        out.qs[j]                   = (int8_t) (((in.qs[j] & 0x0F) | xh_0) - 16);
        out.qs[j + QK5_0 / 2]       = (int8_t) (((in.qs[j] >> 4) | xh_1) - 16);
    }
    return out;
}

int repack_q5_0_q8_0(ggml_tensor * t, const void * data, size_t size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q5_0);
    static_assert(QK5_0 == QK8_0, "one Q5_0 block per Q8_0 block");
    const int64_t nrow    = ggml_nrows(t);
    const int64_t k       = t->ne[0];
    const int64_t nblocks = k / QK5_0;
    if (k % QK5_0 != 0 || size != ggml_nbytes(t)) {
        return -1;
    }
    const block_q5_0 * src = static_cast<const block_q5_0 *>(data);
    block_q8_0x32 *    dst = static_cast<block_q8_0x32 *>(t->data);
    block_q8_0         group[32];

    for (int64_t b = 0; b < nrow; b += 32) {
        const int64_t nr = std::min<int64_t>(32, nrow - b);
        for (int64_t x = 0; x < nblocks; x++) {
            int64_t i = 0;
            for (; i < nr; i++) {
                group[i] = q5_0_to_q8_0(src[x + i * nblocks]);
            }
            for (; i < 32; i++) {
                std::memset(&group[i], 0, sizeof(block_q8_0));
            }
            *dst++ = make_block_q8_0x32(group, 32);
        }
        src += nr * nblocks;
    }
    return 0;
}

// flagos: the inverse of repack_q5_0_q8_0, exact: q = qs + 16 gives back the nibbles and the high bits
void unpack_q5_0_q8_0(const ggml_tensor * t, void * data) {
    const block_q8_0x32 * src     = static_cast<const block_q8_0x32 *>(t->data);
    block_q5_0 *          dst     = static_cast<block_q5_0 *>(data);
    const int64_t         nrow    = ggml_nrows(t);
    const int64_t         nblocks = t->ne[0] / QK5_0;

    for (int64_t b = 0; b < nrow; b += 32) {
        const int64_t nr = std::min<int64_t>(32, nrow - b);
        for (int64_t x = 0; x < nblocks; x++, src++) {
            for (int64_t i = 0; i < nr; i++) {
                block_q5_0 & out = dst[x + i * nblocks];
                int8_t       v[QK8_0];
                read_q8_0x32_row(src->qs, (size_t) i, v);
                uint32_t     qh = 0;
                out.d              = src->d[i];
                for (int j = 0; j < QK5_0 / 2; j++) {
                    const uint8_t lo = (uint8_t) (v[j] + 16);
                    const uint8_t hi = (uint8_t) (v[j + QK5_0 / 2] + 16);
                    out.qs[j]        = (uint8_t) ((lo & 0x0F) | ((hi & 0x0F) << 4));
                    qh |= (uint32_t) ((lo >> 4) & 1) << j;
                    qh |= (uint32_t) ((hi >> 4) & 1) << (j + QK5_0 / 2);
                }
                std::memcpy(out.qh, &qh, sizeof(qh));
            }
        }
        dst += nr * nblocks;
    }
}

// flagos: Q4_1 in the q4_1 min layout. Per 32-row tile: the Q4_1 blocks' d and nibbles as repack_q4_0 stores a Q4_0
// block's (make_block_q4_0x32), then the minimums, [block][row]
int repack_q4_1_min(ggml_tensor * t, const void * data, size_t size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q4_1);
    static_assert(QK4_1 == QK4_0, "one Q4_0 block per Q4_1 block");
    const int64_t nrow    = ggml_nrows(t);
    const int64_t nblocks = t->ne[0] / QK4_1;
    if (t->ne[0] % (int64_t) q4_0_k_block != 0 || nrow <= 0 || size != ggml_nbytes(t)) {
        return -1;
    }
    const block_q4_1 * src        = static_cast<const block_q4_1 *>(data);
    uint8_t *          dst        = static_cast<uint8_t *>(t->data);
    const size_t       tile_bytes = row_tile * q4_1_min_weight_row_bytes((size_t) t->ne[0]);
    block_q4_0         group[32];

    for (int64_t b = 0; b < nrow; b += 32, dst += tile_bytes) {
        const int64_t       nr   = std::min<int64_t>(32, nrow - b);
        block_q4_0x32x256 * q4   = reinterpret_cast<block_q4_0x32x256 *>(dst);
        ggml_half *         mins = reinterpret_cast<ggml_half *>(dst + nblocks / 8 * sizeof(block_q4_0x32x256));
        for (int64_t x = 0; x < nblocks; x += 8, q4++) {
            for (int64_t j = 0; j < 8; j++) {
                int64_t i = 0;
                for (; i < nr; i++) {
                    const block_q4_1 & in = src[x + j + i * nblocks];
                    group[i].d            = in.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
                    std::memcpy(group[i].qs, in.qs, sizeof(group[i].qs));
                    mins[(x + j) * 32 + i] = in.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.m;
                }
                for (; i < 32; i++) {
                    std::memset(&group[i], 0, sizeof(block_q4_0));
                    mins[(x + j) * 32 + i] = 0;
                }
                q4->blocks[j] = make_block_q4_0x32(group, 32);
            }
        }
        src += nr * nblocks;
    }
    return 0;
}

// flagos: the inverse of repack_q4_1_min, exact: unpack_q4_0's nibbles and d, and the stored minimum
void unpack_q4_1_min(const ggml_tensor * t, void * data) {
    const uint8_t * src        = static_cast<const uint8_t *>(t->data);
    block_q4_1 *    dst        = static_cast<block_q4_1 *>(data);
    const int64_t   nrow       = ggml_nrows(t);
    const int64_t   nblocks    = t->ne[0] / QK4_1;
    const size_t    tile_bytes = row_tile * q4_1_min_weight_row_bytes((size_t) t->ne[0]);

    for (int64_t b = 0; b < nrow; b += 32, src += tile_bytes) {
        const int64_t             nr   = std::min<int64_t>(32, nrow - b);
        const block_q4_0x32x256 * q4   = reinterpret_cast<const block_q4_0x32x256 *>(src);
        const ggml_half *         mins = reinterpret_cast<const ggml_half *>(src + nblocks / 8 * sizeof(block_q4_0x32x256));
        for (int64_t x = 0; x < nblocks; x += 8, q4++) {
            for (int64_t j = 0; j < 8; j++) {
                const block_q4_0x32 & in = q4->blocks[j];
                for (int64_t i = 0; i < nr; i++) {
                    block_q4_1 & out                            = dst[x + j + i * nblocks];
                    out.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d = in.d[i];
                    out.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.m = mins[(x + j) * 32 + i];
                    for (int64_t k = 0; k < QK4_1 / 4; k++) {
                        const uint8_t lo  = in.qs[i * QK4_1 / 2 + k];              // values 2k, 2k + 1
                        const uint8_t hi  = in.qs[i * QK4_1 / 2 + QK4_1 / 4 + k];  // values 2k + 16, 2k + 17
                        out.qs[2 * k]     = (uint8_t) ((lo & 0x0F) | ((hi & 0x0F) << 4));
                        out.qs[2 * k + 1] = (uint8_t) ((lo >> 4) | (hi & 0xF0));
                    }
                }
            }
        }
        dst += nr * nblocks;
    }
}

// Q4_K -> 608-byte Q41Block<32, 32, 2> repack (ported from spacemit-com/llama.cpp@v0.2.6 repack.cpp:2087-2122,
// extended with zero-filled partial trailing 32-row tile support)
int repack_q4_k_q41(ggml_tensor * t, const void * data, size_t size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q4_K);
    const int64_t k          = t->ne[0];
    const int64_t nrow       = ggml_nrows(t);
    const int64_t kblocks    = k / 32;
    const int64_t src_blocks = k / QK_K;
    if (k % QK_K != 0 || nrow <= 0 || size != ggml_nbytes(t)) {
        return -1;
    }

    auto *       dst = static_cast<block_q41_32x32 *>(t->data);
    const auto * src = static_cast<const block_q4_K *>(data);
    for (int64_t n0 = 0; n0 < nrow; n0 += 32) {
        const int64_t nr = std::min<int64_t>(32, nrow - n0);
        for (int64_t j = 0; j < kblocks; ++j) {
            block_q41_32x32 & blk = dst[(n0 / 32) * kblocks + j];
            if (nr < 32) {
                std::memset(&blk, 0, sizeof(blk));
            }
            const int sub = (int) (j % (QK_K / 32));
            for (int64_t i = 0; i < nr; ++i) {
                const block_q4_K & b = src[(n0 + i) * src_blocks + j / (QK_K / 32)];
                uint8_t            sc, mn;
                q4_k_get_scale_min(sub, b.scales, &sc, &mn);
                const ggml_half d = GGML_FP32_TO_FP16(
                    GGML_FP16_TO_FP32(b.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d) * (float) sc);
                const float offset =
                    -GGML_FP16_TO_FP32(b.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin) * (float) mn;
                blk.scale[i]        = d;
                blk.zp[i]           = q41_zero_point(GGML_FP16_TO_FP32(d), offset);
                const uint8_t * qs  = b.qs + (sub / 2) * 32;
                const int       sh  = (sub % 2) * 4;
                uint8_t *       row = blk.data + i * 16;
                for (int p = 0; p < 16; ++p) {
                    row[p] = (uint8_t) (((qs[2 * p] >> sh) & 0x0F) | (((qs[2 * p + 1] >> sh) & 0x0F) << 4));
                }
            }
        }
    }
    return 0;
}

// Approximate inverse of repack_q4_k_q41: reconstruct Q41Block float values and requantize to Q4_K via ggml.
void unpack_q4_k_q41(const ggml_tensor * t, void * data) {
    const auto *       src      = static_cast<const block_q41_32x32 *>(t->data);
    const int64_t      nrow     = ggml_nrows(t);
    const int64_t      k        = t->ne[0];
    const int64_t      kblocks  = k / 32;
    const size_t       row_size = ggml_row_size(GGML_TYPE_Q4_K, k);
    std::vector<float> rows((size_t) (32 * k));

    for (int64_t n0 = 0; n0 < nrow; n0 += 32) {
        const int64_t nr = std::min<int64_t>(32, nrow - n0);
        for (int64_t j = 0; j < kblocks; ++j) {
            const block_q41_32x32 & blk = src[(n0 / 32) * kblocks + j];
            for (int64_t i = 0; i < nr; ++i) {
                const float     d   = GGML_FP16_TO_FP32(blk.scale[i]);
                const int       zp  = blk.zp[i];
                const uint8_t * row = blk.data + i * 16;
                float *         out = rows.data() + i * k + j * 32;
                for (int p = 0; p < 16; ++p) {
                    out[2 * p]     = (float) ((int) (row[p] & 0x0F) - zp) * d;
                    out[2 * p + 1] = (float) ((int) ((row[p] >> 4) & 0x0F) - zp) * d;
                }
            }
        }
        ggml_quantize_chunk(GGML_TYPE_Q4_K, rows.data(), static_cast<char *>(data) + n0 * row_size, 0, nr, k, nullptr);
    }
}

// Lossless native Q4_K N32/K256 repack (4736 B/tile = 148 B/row/256w).
int repack_q4_k_native(ggml_tensor * t, const void * data, size_t size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q4_K);
    const int64_t k          = t->ne[0];
    const int64_t nrow       = ggml_nrows(t);
    const int64_t src_blocks = k / QK_K;
    if (k % QK_K != 0 || nrow <= 0 || size != ggml_nbytes(t)) {
        return -1;
    }

    auto *       dst = static_cast<block_q4k_native_32x256 *>(t->data);
    const auto * src = static_cast<const block_q4_K *>(data);
    for (int64_t n0 = 0; n0 < nrow; n0 += 32) {
        const int64_t nr = std::min<int64_t>(32, nrow - n0);
        for (int64_t sb = 0; sb < src_blocks; ++sb) {
            block_q4k_native_32x256 & blk = dst[(n0 / 32) * src_blocks + sb];
            if (nr < 32) {
                std::memset(&blk, 0, sizeof(blk));
            }
            for (int64_t i = 0; i < nr; ++i) {
                const block_q4_K & b = src[(n0 + i) * src_blocks + sb];
                blk.d[i]             = b.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
                blk.dmin[i]          = b.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
                for (int sub = 0; sub < 8; ++sub) {
                    uint8_t sc = 0, mn = 0;
                    q4_k_get_scale_min(sub, b.scales, &sc, &mn);
                    blk.sc[sub][i]    = sc;
                    blk.m[sub][i]     = mn;
                    const uint8_t * q = b.qs + (sub / 2) * 32;
                    const int       s = (sub % 2) * 4;
                    uint8_t *       r = blk.qs[sub] + i * 16;
                    for (int p = 0; p < 16; ++p) {
                        r[p] = (uint8_t) (((q[2 * p] >> s) & 0x0F) | (((q[2 * p + 1] >> s) & 0x0F) << 4));
                    }
                }
            }
        }
    }
    return 0;
}

// Bit-exact inverse of repack_q4_k_native: restores the exact original block_q4_K bytes.
void unpack_q4_k_native(const ggml_tensor * t, void * data) {
    const auto *  src        = static_cast<const block_q4k_native_32x256 *>(t->data);
    auto *        dst        = static_cast<block_q4_K *>(data);
    const int64_t nrow       = ggml_nrows(t);
    const int64_t k          = t->ne[0];
    const int64_t src_blocks = k / QK_K;

    for (int64_t n0 = 0; n0 < nrow; n0 += 32) {
        const int64_t nr = std::min<int64_t>(32, nrow - n0);
        for (int64_t sb = 0; sb < src_blocks; ++sb) {
            const block_q4k_native_32x256 & blk = src[(n0 / 32) * src_blocks + sb];
            for (int64_t i = 0; i < nr; ++i) {
                block_q4_K & b                             = dst[(n0 + i) * src_blocks + sb];
                b.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d    = blk.d[i];
                b.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin = blk.dmin[i];
                for (int j = 0; j < 4; ++j) {
                    const uint8_t sc_lo = blk.sc[j][i] & 0x3F;
                    const uint8_t sc_hi = blk.sc[j + 4][i] & 0x3F;
                    const uint8_t m_lo  = blk.m[j][i] & 0x3F;
                    const uint8_t m_hi  = blk.m[j + 4][i] & 0x3F;
                    b.scales[j]         = (uint8_t) (sc_lo | ((sc_hi & 0x30) << 2));
                    b.scales[j + 4]     = (uint8_t) (m_lo | ((m_hi & 0x30) << 2));
                    b.scales[j + 8]     = (uint8_t) ((sc_hi & 0x0F) | ((m_hi & 0x0F) << 4));
                }
                for (int pair = 0; pair < 4; ++pair) {
                    const uint8_t * r_lo = blk.qs[2 * pair] + i * 16;
                    const uint8_t * r_hi = blk.qs[2 * pair + 1] + i * 16;
                    uint8_t *       q    = b.qs + pair * 32;
                    for (int p = 0; p < 16; ++p) {
                        q[2 * p]     = (uint8_t) ((r_lo[p] & 0x0F) | ((r_hi[p] & 0x0F) << 4));
                        q[2 * p + 1] = (uint8_t) ((r_lo[p] >> 4) | ((r_hi[p] >> 4) << 4));
                    }
                }
            }
        }
    }
}

// Lossless BF16 K8 N32 layout ([K/8][32][8] uint16_t + 128 B bf16_panel_meta trailer per 32-row panel).
// Trailing rows in a partial final panel are zero-filled; unpack restores the exact original BF16 bits.
int repack_bf16_32x8(ggml_tensor * t, const void * data, size_t size) {
    const int64_t nrow = ggml_nrows(t);
    const int64_t k    = t->ne[0];
    if (t->type != GGML_TYPE_BF16 || size != ggml_nbytes(t) || !ggml_is_contiguous(t) || k <= 0 ||
        k % (int64_t) bf16_k_block != 0 || nrow <= 0) {
        return -1;
    }
    const auto * src        = static_cast<const uint16_t *>(data);
    auto *       dst_bytes  = static_cast<uint8_t *>(t->data);
    const size_t data_bytes = bf16_32x8_panel_data_bytes((size_t) k);
    const size_t pan_bytes  = bf16_32x8_panel_bytes((size_t) k);

    for (int64_t col = 0; col < nrow; col += (int64_t) row_tile) {
        const int64_t nr        = std::min<int64_t>((int64_t) row_tile, nrow - col);
        uint8_t *     panel_ptr = dst_bytes + (size_t) (col / (int64_t) row_tile) * pan_bytes;
        auto *        panel_w   = reinterpret_cast<uint16_t *>(panel_ptr);

        bool     has_unsafe  = false;
        bool     has_sub_f16 = false;
        uint16_t max_mag     = 0;
        uint16_t min_mag     = 0xffffu;

        // Tile K in 256-element chunks so both source rows and destination K8 blocks stay L1-resident.
        for (int64_t k0 = 0; k0 < k; k0 += 256) {
            const int64_t k1 = std::min<int64_t>(k, k0 + 256);
            for (int64_t r = 0; r < nr; ++r) {
                const uint16_t * sr = src + (size_t) (col + r) * (size_t) k + (size_t) k0;
                for (int64_t i = k0; i < k1; i += (int64_t) bf16_k_block) {
                    const uint16_t * s8 = sr + (size_t) (i - k0);
                    uint16_t *       d8 = panel_w + (size_t) (i / (int64_t) bf16_k_block) * 256 + (size_t) r * 8;
                    std::memcpy(d8, s8, bf16_k_block * sizeof(uint16_t));
                    for (size_t j = 0; j < bf16_k_block; ++j) {
                        const uint16_t mag = s8[j] & 0x7fffu;
                        if (mag == 0) {
                            continue;
                        }
                        if (mag >= 0x4780u) {
                            has_unsafe = true;
                        } else {
                            if (mag < 0x3880u) {
                                has_sub_f16 = true;
                            }
                            if (mag > max_mag) {
                                max_mag = mag;
                            }
                            if (mag < min_mag) {
                                min_mag = mag;
                            }
                        }
                    }
                }
            }
            for (int64_t r = nr; r < (int64_t) row_tile; ++r) {
                for (int64_t i = k0; i < k1; i += (int64_t) bf16_k_block) {
                    std::memset(panel_w + (size_t) (i / (int64_t) bf16_k_block) * 256 + (size_t) r * 8, 0,
                                bf16_k_block * sizeof(uint16_t));
                }
            }
        }

        bf16_panel_meta meta{};
        meta.scale     = 1.0f;
        meta.inv_scale = 1.0f;
        if (has_unsafe) {
            meta.flags = bf16_panel_flag_unsafe;
        } else if (has_sub_f16 && max_mag > 0) {
            const int max_exp = max_mag >= 0x0080u ? (int) (max_mag >> 7) - 127 : -126;
            const int shift   = std::clamp(15 - max_exp, 0, 120);
            meta.shift        = (uint8_t) shift;
            meta.scale        = std::ldexp(1.0f, shift);
            meta.inv_scale    = std::ldexp(1.0f, -shift);
            if (min_mag < 0x0080u || ((int) (min_mag >> 7) - 127) + shift < -14) {
                meta.flags |= bf16_panel_flag_sub_residual;
            }
        }
        std::memcpy(panel_ptr + data_bytes, &meta, sizeof(meta));
    }
    return 0;
}

void unpack_bf16_32x8(const ggml_tensor * t, void * data) {
    const int64_t nrow = ggml_nrows(t);
    const int64_t k    = t->ne[0];
    GGML_ASSERT(t->type == GGML_TYPE_BF16 && k > 0 && k % (int64_t) bf16_k_block == 0 && nrow > 0);
    const auto * src_bytes = static_cast<const uint8_t *>(t->data);
    auto *       dst       = static_cast<uint16_t *>(data);
    const size_t pan_bytes = bf16_32x8_panel_bytes((size_t) k);

    for (int64_t col = 0; col < nrow; col += (int64_t) row_tile) {
        const int64_t nr      = std::min<int64_t>((int64_t) row_tile, nrow - col);
        const auto *  panel_w = reinterpret_cast<const uint16_t *>(src_bytes + (size_t) (col / (int64_t) row_tile) * pan_bytes);
        for (int64_t k0 = 0; k0 < k; k0 += 256) {
            const int64_t k1 = std::min<int64_t>(k, k0 + 256);
            for (int64_t r = 0; r < nr; ++r) {
                uint16_t * dr = dst + (size_t) (col + r) * (size_t) k + (size_t) k0;
                for (int64_t i = k0; i < k1; i += (int64_t) bf16_k_block) {
                    const uint16_t * s8 = panel_w + (size_t) (i / (int64_t) bf16_k_block) * 256 + (size_t) r * 8;
                    std::memcpy(dr + (size_t) (i - k0), s8, bf16_k_block * sizeof(uint16_t));
                }
            }
        }
    }
}

}  // namespace spacemit_ime
