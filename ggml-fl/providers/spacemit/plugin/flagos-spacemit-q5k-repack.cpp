#include "flagos-spacemit-q5k.h"

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-impl.h"

#include <cstddef>
#include <cstdint>

namespace spacemit_ime {

// Q5_K -> 736-byte nrow_block_q5_1<32> repack, collapsed into a single pass from spacemit-com/llama.cpp@mtmd-backend
// repack.cpp (repack_q5_k_to_q5_1_32_bl + make_block_q5_1x32), with zero-scale guarding in q5_k_zero_point.
int repack_q5_k_q51(ggml_tensor * t, const void * data, size_t size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q5_K);
    static_assert(QK_K == 256 && QK_K / q5_k_q51_k_block == 8, "Q5_K super-block layout changed");

    const int64_t k          = t->ne[0];
    const int64_t nrow       = ggml_nrows(t);
    const int64_t kblocks    = k / 32;
    const int64_t src_blocks = k / QK_K;
    if (k % QK_K != 0 || t->ne[1] % 32 != 0 || nrow % 32 != 0 || size != ggml_nbytes(t)) {
        return -1;
    }

    auto *       dst = static_cast<block_q5_1_32x32 *>(t->data);
    const auto * src = static_cast<const block_q5_K *>(data);
    for (int64_t n0 = 0; n0 < nrow; n0 += 32) {
        for (int64_t j = 0; j < kblocks; ++j) {
            block_q5_1_32x32 & blk = dst[(n0 / 32) * kblocks + j];
            const int          sub = (int) (j % (QK_K / 32));
            for (int i = 0; i < 32; ++i) {
                const block_q5_K & b = src[(n0 + i) * src_blocks + j / (QK_K / 32)];
                uint8_t            sc, mn;
                q5_k_get_scale_min(sub, b.scales, &sc, &mn);
                const ggml_fp16_t d1_fp16 = GGML_FP32_TO_FP16(
                    GGML_FP16_TO_FP32(b.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d) * (float) sc);
                const float m1 =
                    GGML_FP16_TO_FP32(b.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin) * (float) mn;
                blk.scales16[i] = d1_fp16;
                blk.zp[i]       = q5_k_zero_point(GGML_FP16_TO_FP32(d1_fp16), m1);

                const uint8_t * qs_sub = b.qs + (sub / 2) * 32;
                const int       sh     = (sub % 2) * 4;
                uint8_t *       row_qs = blk.qs + i * 16;
                for (int p = 0; p < 16; ++p) {
                    row_qs[p] = (uint8_t) (((qs_sub[2 * p] >> sh) & 0x0F) | (((qs_sub[2 * p + 1] >> sh) & 0x0F) << 4));
                }

                uint8_t * row_qh = blk.qh + i * 4;
                for (int bi = 0; bi < 4; ++bi) {
                    unsigned int qh_byte = 0;
                    for (int bit = 0; bit < 8; ++bit) {
                        qh_byte |= (unsigned int) (((b.qh[bi * 8 + bit] >> sub) & 1) << bit);
                    }
                    row_qh[bi] = (uint8_t) qh_byte;
                }
            }
        }
    }
    return 0;
}

}  // namespace spacemit_ime
