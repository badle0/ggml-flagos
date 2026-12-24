// Portable host scalar reference, GEMM dispatcher, and approximate unpacker for Q5_K in mtmd-backend's 736-byte
// nrow_block_q5_1<32> layout (flagos-spacemit-q5k.h).

#include "flagos-spacemit-q5k.h"

#include "ggml-impl.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace spacemit_ime {

static inline ggml_fp16_t read_q51_scale16(const block_q5_1_32x32 & blk, size_t idx) {
    ggml_fp16_t h;
    std::memcpy(&h,
                reinterpret_cast<const uint8_t *>(&blk) + offsetof(block_q5_1_32x32, scales16) +
                    idx * sizeof(ggml_fp16_t),
                sizeof(ggml_fp16_t));
    return h;
}

template <size_t MB_ROWS>
static void gemm_kernel_i8i5_q51_mrow_ref(const uint8_t * quant_a_ptr,
                                          const uint8_t * quant_b_data,
                                          float *         c_ptr,
                                          size_t          count_n,
                                          size_t          k_blks,
                                          size_t          ldc) {
    static_assert(MB_ROWS == 1 || MB_ROWS == 4, "MB_ROWS must be 1 or 4");
    constexpr size_t NB_COLS      = row_tile;
    constexpr size_t hdr_size     = MB_ROWS == 4 ? q8_m4al_hdr_size : sizeof(float) + sizeof(int16_t);
    constexpr size_t a_blk_stride = MB_ROWS == 4 ? q8_m4al_blk_size : q8_blk_size(q5_k_q51_k_block, true);
    const auto *     b_blocks     = reinterpret_cast<const block_q5_1_32x32 *>(quant_b_data);

    for (size_t ni = 0; ni < count_n; ni += NB_COLS) {
        const size_t             nb_real                  = std::min<size_t>(count_n - ni, NB_COLS);
        const block_q5_1_32x32 * b_tile                   = b_blocks + (ni / NB_COLS) * k_blks;
        float                    output[MB_ROWS][NB_COLS] = {};

        for (size_t ki = 0; ki < k_blks; ++ki) {
            const uint8_t *          a_blk  = quant_a_ptr + ki * a_blk_stride;
            const int8_t *           a_data = reinterpret_cast<const int8_t *>(a_blk + hdr_size);
            const block_q5_1_32x32 & blk    = b_tile[ki];

            float   a_scale[MB_ROWS];
            int16_t a_neg_sum[MB_ROWS];
            for (size_t mi = 0; mi < MB_ROWS; ++mi) {
                std::memcpy(&a_scale[mi], a_blk + mi * sizeof(float), sizeof(float));
                std::memcpy(&a_neg_sum[mi], a_blk + MB_ROWS * sizeof(float) + mi * sizeof(int16_t), sizeof(int16_t));
            }

            for (size_t ci = 0; ci < nb_real; ++ci) {
                const float     b_scale = GGML_FP16_TO_FP32(read_q51_scale16(blk, ci));
                const int32_t   zp      = static_cast<int32_t>(blk.zp[ci]);
                const uint8_t * b_qh    = blk.qh + ci * 4;
                const uint8_t * b_qs    = blk.qs + ci * 16;

                for (size_t mi = 0; mi < MB_ROWS; ++mi) {
                    const int8_t * a_row = a_data + mi * q5_k_q51_k_block;
                    int32_t        dot   = 0;
                    for (size_t p = 0; p < 16; ++p) {
                        const int32_t q0 = static_cast<int32_t>(b_qs[p] & 0x0F) |
                                           (static_cast<int32_t>((b_qh[(2 * p) / 8] >> ((2 * p) % 8)) & 1) << 4);
                        const int32_t q1 = static_cast<int32_t>((b_qs[p] >> 4) & 0x0F) |
                                           (static_cast<int32_t>((b_qh[(2 * p + 1) / 8] >> ((2 * p + 1) % 8)) & 1) << 4);
                        dot += static_cast<int32_t>(a_row[2 * p]) * q0 + static_cast<int32_t>(a_row[2 * p + 1]) * q1;
                    }
                    dot += static_cast<int32_t>(a_neg_sum[mi]) * zp;
                    output[mi][ci] += static_cast<float>(dot) * (b_scale * a_scale[mi]);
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

size_t q5_k_q51_gemm(const uint8_t * qa, const uint8_t * qb, float * c, size_t count_m, size_t count_n, size_t k_blocks,
                     size_t ldc, bool reference) {
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    if (!reference) {
        if (count_m >= 4) {
            gemm_kernel_i8i5_m4_q51(qa, qb, c, count_n, k_blocks, ldc);
            return 4;
        }
        gemm_kernel_i8i5_m1_q51(qa, qb, c, count_n, k_blocks);
        return 1;
    }
#else
    GGML_UNUSED(reference);
#endif
    if (count_m >= 4) {
        gemm_kernel_i8i5_q51_mrow_ref<4>(qa, qb, c, count_n, k_blocks, ldc);
        return 4;
    }
    gemm_kernel_i8i5_q51_mrow_ref<1>(qa, qb, c, count_n, k_blocks, ldc);
    return 1;
}

// Approximate inverse of repack_q5_k_q51: reconstruct nrow_block_q5_1<32> float values and requantize to Q5_K via ggml.
void unpack_q5_k_q51(const ggml_tensor * t, void * data) {
    GGML_ASSERT(t->type == GGML_TYPE_Q5_K);
    const auto *       src      = static_cast<const block_q5_1_32x32 *>(t->data);
    const int64_t      nrow     = ggml_nrows(t);
    const int64_t      k        = t->ne[0];
    GGML_ASSERT(k % static_cast<int64_t>(q5_k_q51_k_block) == 0);
    const int64_t      kblocks  = k / static_cast<int64_t>(q5_k_q51_k_block);
    const size_t       row_size = ggml_row_size(GGML_TYPE_Q5_K, k);
    std::vector<float> rows(static_cast<size_t>(row_tile) * static_cast<size_t>(k));

    for (int64_t n0 = 0; n0 < nrow; n0 += static_cast<int64_t>(row_tile)) {
        const int64_t nr = std::min<int64_t>(static_cast<int64_t>(row_tile), nrow - n0);
        for (int64_t j = 0; j < kblocks; ++j) {
            const block_q5_1_32x32 & blk = src[(n0 / static_cast<int64_t>(row_tile)) * kblocks + j];
            for (int64_t i = 0; i < nr; ++i) {
                const size_t    row_idx = static_cast<size_t>(i);
                const float     d       = GGML_FP16_TO_FP32(read_q51_scale16(blk, row_idx));
                const int32_t   zp      = static_cast<int32_t>(blk.zp[row_idx]);
                const uint8_t * b_qh    = blk.qh + row_idx * 4;
                const uint8_t * b_qs    = blk.qs + row_idx * 16;
                float *         out     = rows.data() + row_idx * static_cast<size_t>(k) +
                                          static_cast<size_t>(j) * q5_k_q51_k_block;
                for (size_t p = 0; p < 16; ++p) {
                    const int32_t q0 = static_cast<int32_t>(b_qs[p] & 0x0F) |
                                       (static_cast<int32_t>((b_qh[(2 * p) / 8] >> ((2 * p) % 8)) & 1) << 4);
                    const int32_t q1 = static_cast<int32_t>((b_qs[p] >> 4) & 0x0F) |
                                       (static_cast<int32_t>((b_qh[(2 * p + 1) / 8] >> ((2 * p + 1) % 8)) & 1) << 4);
                    out[2 * p]     = static_cast<float>(q0 - zp) * d;
                    out[2 * p + 1] = static_cast<float>(q1 - zp) * d;
                }
            }
        }
        ggml_quantize_chunk(GGML_TYPE_Q5_K, rows.data(), static_cast<char *>(data) + static_cast<size_t>(n0) * row_size,
                            0, nr, k, nullptr);
    }
}

}  // namespace spacemit_ime
