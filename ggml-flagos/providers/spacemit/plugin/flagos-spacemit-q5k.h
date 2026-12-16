#pragma once

#include "flagos-spacemit-ime-kernels.h"

#include "ggml.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace spacemit_ime {

// Q5_K in mtmd-backend's 736-byte nrow_block_q5_1<32> layout: 32 rows x K32.
// Binary layout must match spacemit-com/llama.cpp@mtmd-backend ime_kernels.h:43-53.
struct __attribute__((packed)) block_q5_1_32x32 {
    ggml_fp16_t scales16[32];  // offset   0.. 63 ( 64 B): per-row fp16 scale d1
    uint8_t     zp[32];        // offset  64.. 95 ( 32 B): per-row uint8 zero point in [0, 31]
    uint8_t     qh[4 * 32];    // offset  96..223 (128 B): per-row 32 high bits (4 B/row)
    uint8_t     qs[16 * 32];   // offset 224..735 (512 B): per-row low nibbles [w[2p], w[2p+1]]
};
static_assert(sizeof(block_q5_1_32x32) == q5_k_q51_block_bytes, "nrow_block_q5_1<32> size changed");
static_assert(offsetof(block_q5_1_32x32, scales16) == 0 && offsetof(block_q5_1_32x32, zp) == 64 &&
                  offsetof(block_q5_1_32x32, qh) == 96 && offsetof(block_q5_1_32x32, qs) == 224,
              "nrow_block_q5_1<32> field offsets changed");

inline void q5_k_get_scale_min(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t) ((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

inline uint8_t q5_k_zero_point(float d1, float m1) {
    if (d1 == 0.0f) {
        return 0;
    }
    const float mid = std::nearbyintf(m1 / d1);
    if (!(mid > 0.0f)) {
        return 0;
    }
    return mid >= 31.0f ? 31 : static_cast<uint8_t>(mid);
}

#if defined(GGML_FLAGOS_SPACEMIT_IME2)
void gemm_kernel_i8i5_m1_q51(const uint8_t * quant_a_ptr,
                             const uint8_t * quant_b_data,
                             float *         c_ptr,
                             size_t          count_n,
                             size_t          k_blks);

void gemm_kernel_i8i5_m4_q51(const uint8_t * quant_a_ptr,
                             const uint8_t * quant_b_data,
                             float *         c_ptr,
                             size_t          count_n,
                             size_t          k_blks,
                             size_t          ldc);
#endif

}  // namespace spacemit_ime
