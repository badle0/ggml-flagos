// IME2 1-row Q5_K (nrow_block_q5_1<32>) matrix multiplication kernel for K3 A100 cores (VLEN 1024).
//
// Ported from spacemit-com/llama.cpp@mtmd-backend (ime2_kernels.cpp:3598-3769, with-zp branch of gemm_kernel_i8i5_m1)
// with the following fixes:
// - GGML_ASSERT(k_blks > 0) before the post-tested K-block loop;
// - full vector clobber list v0..v31 (upstream omitted v13, v14, v15 written by vand.vi/vupack.vv);
// - dead pre-loop v0 = 1.0_fp16 setup removed and accumulator v3 zeroed cleanly under e32, m1;
// - all A/B byte offsets and strides derived from q8_blk_size(32, true) and block_q5_1_32x32.

#include "flagos-spacemit-q5k.h"

#if defined(GGML_FLAGOS_SPACEMIT_IME2)

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace spacemit_ime {

void gemm_kernel_i8i5_m1_q51(const uint8_t * quant_a_ptr,
                             const uint8_t * quant_b_data,
                             float *         c_ptr,
                             size_t          count_n,
                             size_t          k_blks) {
    GGML_ASSERT(k_blks > 0);
    constexpr size_t a_sum_off     = sizeof(float);
    constexpr size_t a_data_off    = a_sum_off + sizeof(int16_t);
    constexpr size_t a_block_bytes = q8_blk_size(32, true);
    constexpr size_t b_scale_off   = offsetof(block_q5_1_32x32, scales16);
    constexpr size_t b_zp_off      = offsetof(block_q5_1_32x32, zp) - b_scale_off;
    constexpr size_t b_qh_off      = offsetof(block_q5_1_32x32, qh);
    constexpr size_t b_qs_off      = offsetof(block_q5_1_32x32, qs);
    constexpr size_t b_block_bytes = sizeof(block_q5_1_32x32);
    constexpr size_t b_zp_to_next  = b_block_bytes - offsetof(block_q5_1_32x32, zp);

    static_assert(a_sum_off == 4 && a_data_off == 6 && a_block_bytes == 38, "i8 1-row activation layout changed");
    static_assert(b_scale_off == 0 && b_zp_off == 64 && b_qh_off == 96 && b_qs_off == 224 && b_block_bytes == 736 &&
                      b_zp_to_next == 672,
                  "block_q5_1_32x32 field offsets changed");
    static_assert(b_zp_off + b_zp_to_next == b_block_bytes, "s4 pointer stride must match block_q5_1_32x32 size");
    static_assert(a_sum_off <= 2047 && a_data_off <= 2047 && a_block_bytes <= 2047 && b_zp_off <= 2047 &&
                      b_qh_off <= 2047 && b_qs_off <= 2047 && b_block_bytes <= 2047 && b_zp_to_next <= 2047,
                  "asm immediates must fit signed 12-bit RISC-V range");

    for (size_t n = 0; n < count_n; n += 32) {
        const size_t    nblks = std::min<size_t>(count_n - n, 32);
        const uint8_t * b     = quant_b_data + (n / 32) * k_blks * sizeof(block_q5_1_32x32);
        float *         c     = c_ptr + n;
        // clang-format off
        __asm__ volatile(
            "mv t3, %[BCK]\n\t"
            "mv t4, %[NBLKS]\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vxor.vv v3, v3, v3\n\t"
            "mv s2, %[pA]\n\t"
            "addi s3, %[pA], %[a_data_off]\n\t"
            "mv s4, %[pB]\n\t"
            "addi s5, %[pB], %[b_qh_off]\n\t"
            "addi s6, %[pB], %[b_qs_off]\n\t"
            "mv s7, %[pC]\n\t"
            ".align 4\n\t"
            "Q51_M1_K%=:\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vl4r.v v8, (s6)\n\t"
            "addi s6, s6, %[b_block_bytes]\n\t"
            "vsetvli t0, x0, e8, mf2\n\t"
            "vle8.v v2, (s4)\n\t"
            "addi s4, s4, %[b_zp_off]\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vle8.v v0, (s5)\n\t"
            "addi s5, s5, %[b_block_bytes]\n\t"
            "vsetvli t0, x0, e8, mf4\n\t"
            "vle8.v v1, (s3)\n\t"
            "addi s3, s3, %[a_block_bytes]\n\t"
            "flw f0, (s2)\n\t"
            "lh t2, %[a_sum_off](s2)\n\t"
            "addi s2, s2, %[a_block_bytes]\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vand.vi v12, v8, 0xF\n\t"
            "vand.vi v13, v9, 0xF\n\t"
            "vand.vi v14, v10, 0xF\n\t"
            "vand.vi v15, v11, 0xF\n\t"
            "vsrl.vi v8, v8, 4\n\t"
            "vsrl.vi v9, v9, 4\n\t"
            "vsrl.vi v10, v10, 4\n\t"
            "vsrl.vi v11, v11, 4\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vpack.vv v16, v12, v8, 0\n\t"
            "vpack.vv v18, v13, v9, 0\n\t"
            "vpack.vv v20, v14, v10, 0\n\t"
            "vpack.vv v22, v15, v11, 0\n\t"
            "li t1, 16\n\t"
            "vsetvli t0, x0, e8, m8\n\t"
            "vadd.vx v16, v16, t1, v0.t\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vupack.vv v8, v16, v17, 1\n\t"
            "vupack.vv v10, v18, v19, 1\n\t"
            "vupack.vv v12, v20, v21, 1\n\t"
            "vupack.vv v14, v22, v23, 1\n\t"
            "vsetvli t0, x0, e64, m1\n\t"
            "vslidedown.vi v16, v1, 2\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vxor.vv v24, v24, v24\n\t"
            "vxor.vv v26, v26, v26\n\t"
            "vxor.vv v28, v28, v28\n\t"
            "vxor.vv v30, v30, v30\n\t"
            "vmadot v24, v1, v8, i8\n\t"
            "vmadot v26, v1, v10, i8\n\t"
            "vmadot v28, v1, v12, i8\n\t"
            "vmadot v30, v1, v14, i8\n\t"
            "vmadot v24, v16, v9, i8\n\t"
            "vmadot v26, v16, v11, i8\n\t"
            "vmadot v28, v16, v13, i8\n\t"
            "vmadot v30, v16, v15, i8\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vle8.v v1, (s4)\n\t"
            "addi s4, s4, %[b_zp_to_next]\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vpack.vv v16, v24, v26, 2\n\t"
            "vpack.vv v18, v28, v30, 2\n\t"
            "vpack.vv v24, v16, v18, 3\n\t"
            "vwaddu.vx v28, v1, x0\n\t"
            "vsetvli t0, x0, e16, m1\n\t"
            "vwmul.vx v30, v28, t2\n\t"
            "vsetvli t0, x0, e16, mf2\n\t"
            "vfwcvt.f.f.v v28, v2\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vadd.vv v24, v24, v30\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vfmul.vf v30, v28, f0\n\t"
            "vfcvt.f.x.v v26, v24\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vfmacc.vv v3, v30, v26\n\t"
            "addi t3, t3, -1\n\t"
            "bgtz t3, Q51_M1_K%=\n\t"
            "vsetvli t0, %[NBLKS], e32, m1\n\t"
            "vse32.v v3, (s7)\n\t"
            :
            : [BCK] "r"(k_blks), [NBLKS] "r"(nblks), [pA] "r"(quant_a_ptr), [pB] "r"(b), [pC] "r"(c),
              [a_sum_off] "i"(a_sum_off), [a_data_off] "i"(a_data_off), [a_block_bytes] "i"(a_block_bytes),
              [b_zp_off] "i"(b_zp_off), [b_qh_off] "i"(b_qh_off), [b_qs_off] "i"(b_qs_off),
              [b_block_bytes] "i"(b_block_bytes), [b_zp_to_next] "i"(b_zp_to_next)
            : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "f0", "s2", "s3", "s4", "s5", "s6", "s7",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
              "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
              "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
        // clang-format on
    }
}

}  // namespace spacemit_ime

#endif  // GGML_FLAGOS_SPACEMIT_IME2
