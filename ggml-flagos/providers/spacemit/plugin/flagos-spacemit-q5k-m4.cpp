// IME2 i8i5 4-row GEMM kernel for Q5_K in 736B nrow_block_q5_1<32> layout (K3 A100 cores, VLEN 1024).
//
// Ported from spacemit-com/llama.cpp@mtmd-backend (ggml/src/ggml-spacemit/ime2_kernels.cpp:3771-3946,
// with-zp branch of gemm_kernel_i8i5_m4).
//
// Changes, marked "flagos":
// - adapted A-side offsets/stride from r4 (24B header, 152B block) to r4_al (q8_m4al_hdr_size = 64B header,
//   q8_m4al_blk_size = 192B block) to match i8_quantize_4rows;
// - derived B-side offsets and block stride from block_q5_1_32x32;
// - removed three dead pointer-setup instructions (addi t4/t5/t6 from t3) whose outputs were never read;
// - guarded with GGML_ASSERT(k_blks > 0) for the post-tested bgtz K-block loop;
// - marked read-write asm operands earlyclobber (+&r) and preserved const on a_data/b_data pointers.

#include "flagos-spacemit-q5k.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace spacemit_ime {

static_assert(q8_m4al_hdr_size == 64 && q8_m4al_blk_size == 192, "i8i5 m4 r4_al activation block layout");
static_assert(sizeof(block_q5_1_32x32) == 736 && offsetof(block_q5_1_32x32, scales16) == 0 &&
                  offsetof(block_q5_1_32x32, zp) == 64 && offsetof(block_q5_1_32x32, qh) == 96 &&
                  offsetof(block_q5_1_32x32, qs) == 224,
              "Q5_1 packed 32x32 weight block layout");

#if defined(GGML_FLAGOS_SPACEMIT_IME2)

void gemm_kernel_i8i5_m4_q51(const uint8_t * quant_a_ptr,
                             const uint8_t * quant_b_data,
                             float *         c_ptr,
                             size_t          count_n,
                             size_t          k_blks,
                             size_t          ldc) {
    GGML_ASSERT(k_blks > 0);

    constexpr size_t NB_COLS      = row_tile;
    constexpr size_t A_DATA_OFF   = q8_m4al_hdr_size;  // flagos: r4_al 64B header (4x f32 scales + 4x i16 sums + 40B pad)
    constexpr size_t A_BLK_STRIDE = q8_m4al_blk_size;  // flagos: r4_al 192B block (64B header + 4x 32B i8 payloads)
    constexpr size_t B_ZP_OFF     = offsetof(block_q5_1_32x32, zp);
    constexpr size_t B_QH_OFF     = offsetof(block_q5_1_32x32, qh);
    constexpr size_t B_QS_OFF     = offsetof(block_q5_1_32x32, qs);
    constexpr size_t B_BLK_STRIDE = sizeof(block_q5_1_32x32);

    static_assert(NB_COLS == 32, "Q5_1 tile width");
    static_assert(A_DATA_OFF == 64 && A_BLK_STRIDE == 192, "r4_al activation offsets");
    static_assert(offsetof(block_q5_1_32x32, scales16) == 0 && B_ZP_OFF == 64 && B_QH_OFF == 96 && B_QS_OFF == 224 &&
                      B_BLK_STRIDE == 736,
                  "block_q5_1_32x32 offsets");

    // Q5_1 block layout per K32/N32 tile:
    //   [scales16 fp16 x 32 @ 0][zp u8 x 32 @ 64][qh bitmask 128B @ 96][qs low nibbles 512B @ 224]
    for (size_t ni = 0; ni < count_n; ni += NB_COLS) {
        const size_t    nb_real = std::min<size_t>(NB_COLS, count_n - ni);
        const uint8_t * b_data  = quant_b_data + (ni / NB_COLS) * k_blks * B_BLK_STRIDE;
        const uint8_t * a_data  = quant_a_ptr;
        float *         dst_c   = c_ptr + ni;
        size_t          cnt     = k_blks;

        // clang-format off
        __asm__ volatile(
            // v4-v7 are the fp32 accumulators for rows 0..3 of the current N32 tile.
            "vsetvli        t0, x0, e32, m1\n\t"
            "vxor.vv        v4, v4, v4\n\t"
            "vxor.vv        v5, v5, v5\n\t"
            "vxor.vv        v6, v6, v6\n\t"
            "vxor.vv        v7, v7, v7\n\t"

            ".align 4\n\t"
            "BLK_LOOP%=:\n\t"
            // Load the 4 A-row scales/sums for this K32 block and build the r4_al payload pointer (t3).
            // flagos: dead addi t4/t5/t6 from t3 removed; vle8.v v1, (t3) loads all 128B contiguously.
            "flw            fa0, 0(%[A])\n\t"
            "flw            fa1, 4(%[A])\n\t"
            "flw            fa2, 8(%[A])\n\t"
            "flw            fa3, 12(%[A])\n\t"
            "lh             s1, 16(%[A])\n\t"
            "lh             s2, 18(%[A])\n\t"
            "lh             s3, 20(%[A])\n\t"
            "lh             s4, 22(%[A])\n\t"
            "addi           t3, %[A], %[A_DATA_OFF]\n\t"
            "addi           %[A], %[A], %[A_BLK_STRIDE]\n\t"

            // B-side pointers:
            //   %[B] -> scales16 (+0), t1 -> zp (+64), t2 -> qh (+96), s5 -> qs (+224).
            "addi           t1, %[B], %[B_ZP_OFF]\n\t"
            "addi           t2, %[B], %[B_QH_OFF]\n\t"
            "addi           s5, %[B], %[B_QS_OFF]\n\t"
            "vsetvli        t0, x0, e8, mf2\n\t"
            "vle8.v         v2, (%[B])\n\t"
            "vsetvli        t0, x0, e8, m1\n\t"
            "vle8.v         v0, (t2)\n\t"
            "vl4r.v         v8, (s5)\n\t"
            "addi           %[B], %[B], %[B_BLK_STRIDE]\n\t"

            // Decode Q5 payload once for the whole tile:
            //   1) split qs low/high nibbles,
            //   2) repack into bytes,
            //   3) use the qh mask to inject bit4 (+16) where needed,
            //   4) expand into the vmadot-friendly layout reused by all 4 rows.
            "vand.vi        v12, v8, 0xF\n\t"
            "vand.vi        v13, v9, 0xF\n\t"
            "vand.vi        v14, v10, 0xF\n\t"
            "vand.vi        v15, v11, 0xF\n\t"
            "vsrl.vi        v8, v8, 4\n\t"
            "vsrl.vi        v9, v9, 4\n\t"
            "vsrl.vi        v10, v10, 4\n\t"
            "vsrl.vi        v11, v11, 4\n\t"

            "vpack.vv       v16, v12, v8, 0\n\t"
            "vpack.vv       v18, v13, v9, 0\n\t"
            "li             t2, 16\n\t"
            "vpack.vv       v20, v14, v10, 0\n\t"
            "vpack.vv       v22, v15, v11, 0\n\t"

            "vsetvli        t0, x0, e8, m8\n\t"
            "vadd.vx        v16, v16, t2, v0.t\n\t"

            "vsetvli        t0, x0, e8, m1\n\t"
            "vupack.vv      v8, v16, v17, 1\n\t"
            "vupack.vv      v10, v18, v19, 1\n\t"
            "vupack.vv      v12, v20, v21, 1\n\t"
            "vupack.vv      v14, v22, v23, 1\n\t"

            // Convert per-column fp16 scales once; the same scale vector is shared by all 4 rows.
            "vsetvli        t0, x0, e16, mf2\n\t"
            "vfwcvt.f.f.v   v18, v2\n\t"
            "vsetvli        t0, x0, e8, m1\n\t"
            "vle8.v         v3, (t1)\n\t"
            "vsetvli        t0, x0, e8, m1\n\t"

            // Rows 0..3: dot(A[0..3], decoded_q5) + a_sum[0..3] * zp, then scale by A/B scales.
            // The widen/mul correction sequence intentionally matches the proven m1 Q5_1 path.
            "vle8.v         v1, (t3)\n\t"
            "vsetvli        t0, x0, e64, m1\n\t"
            "vupack.vv      v16, v1, v2, 1\n\t"
            "vsetvli        t0, x0, e32, m1\n\t"
            "vxor.vv        v24, v24, v24\n\t"
            "vxor.vv        v26, v26, v26\n\t"
            "vxor.vv        v28, v28, v28\n\t"
            "vxor.vv        v30, v30, v30\n\t"
            "vmadot         v24, v16, v8, i8\n\t"
            "vmadot         v26, v16, v10, i8\n\t"
            "vmadot         v28, v16, v12, i8\n\t"
            "vmadot         v30, v16, v14, i8\n\t"
            "vmadot         v24, v17, v9, i8\n\t"
            "vmadot         v26, v17, v11, i8\n\t"
            "vmadot         v28, v17, v13, i8\n\t"
            "vmadot         v30, v17, v15, i8\n\t"
            "vpack.vv       v16, v24, v26, 2\n\t"
            "vpack.vv       v20, v28, v30, 2\n\t"
            "vpack.vv       v24, v16, v20, 3\n\t"
            "vpack.vv       v26, v17, v21, 3\n\t"
            "vsetvli        t0, x0, e8, m1\n\t"
            "vwaddu.vx      v28, v3, x0\n\t"
            "vsetvli        t0, x0, e16, m1\n\t"
            "vwmul.vx       v12, v28, s1\n\t"
            "vwmul.vx       v14, v28, s2\n\t"
            "vwmul.vx       v20, v28, s3\n\t"
            "vwmul.vx       v22, v28, s4\n\t"
            "vsetvli        t0, x0, e32, m1\n\t"
            "vadd.vv        v24, v24, v12\n\t"
            "vadd.vv        v25, v25, v14\n\t"
            "vadd.vv        v26, v26, v20\n\t"
            "vadd.vv        v27, v27, v22\n\t"
            "vfcvt.f.x.v    v12, v24\n\t"
            "vfcvt.f.x.v    v14, v25\n\t"
            "vfcvt.f.x.v    v20, v26\n\t"
            "vfcvt.f.x.v    v22, v27\n\t"
            // Match m1: round A*B scale before fusing the integer dot into the sum.
            "vfmul.vf       v24, v18, fa0\n\t"
            "vfmul.vf       v25, v18, fa1\n\t"
            "vfmul.vf       v26, v18, fa2\n\t"
            "vfmul.vf       v27, v18, fa3\n\t"
            "vfmacc.vv      v4, v24, v12\n\t"
            "vfmacc.vv      v5, v25, v14\n\t"
            "vfmacc.vv      v6, v26, v20\n\t"
            "vfmacc.vv      v7, v27, v22\n\t"

            "addi           %[BK], %[BK], -1\n\t"
            "bgtz           %[BK], BLK_LOOP%=\n\t"

            // Tail-aware store for the final N tile (nb_real may be < 32).
            "vsetvli        t0, %[NBLKS], e32, m1\n\t"
            "add            t1, %[LDC], %[DST]\n\t"
            "vse32.v        v4, (%[DST])\n\t"
            "vse32.v        v5, (t1)\n\t"
            "add            t2, t1, %[LDC]\n\t"
            "vse32.v        v6, (t2)\n\t"
            "add            t3, t2, %[LDC]\n\t"
            "vse32.v        v7, (t3)\n\t"
            : [A] "+&r"(a_data), [B] "+&r"(b_data), [BK] "+&r"(cnt)
            : [DST] "r"(dst_c), [LDC] "r"(ldc * sizeof(float)), [A_DATA_OFF] "i"(A_DATA_OFF),
              [A_BLK_STRIDE] "i"(A_BLK_STRIDE), [B_ZP_OFF] "i"(B_ZP_OFF), [B_BLK_STRIDE] "i"(B_BLK_STRIDE),
              [B_QH_OFF] "i"(B_QH_OFF), [B_QS_OFF] "i"(B_QS_OFF), [NBLKS] "r"(nb_real)
            : "cc", "memory", "t0", "t1", "t2", "t3", "s1", "s2", "s3", "s4", "s5", "v0", "v1", "v2", "v3", "v4", "v5",
              "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21",
              "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "fa0", "fa1", "fa2", "fa3");
        // clang-format on
    }
}

#endif  // defined(GGML_FLAGOS_SPACEMIT_IME2)

}  // namespace spacemit_ime
