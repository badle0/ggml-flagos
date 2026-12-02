#pragma once

#include "flagos-iluvatar-plugin.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FLAGOS_ILUVATAR_BLAS_V1_NAME     "flagos_iluvatar_blas_v1"
#define FLAGOS_ILUVATAR_BLAS_API_VERSION 1u

enum iluvatar_blas_dtype {
    ILUVATAR_BLAS_F32  = 0,
    ILUVATAR_BLAS_F16  = 1,
    ILUVATAR_BLAS_BF16 = 2,
};

struct iluvatar_gemm_desc {
    uint64_t                 a_addr;    /* col-major [K, M] (ggml src0) */
    uint64_t                 b_addr;    /* col-major [K, N] (ggml src1) */
    uint64_t                 c_addr;    /* col-major [M, N] (ggml dst)  */
    enum iluvatar_blas_dtype a_type;
    enum iluvatar_blas_dtype b_type;
    enum iluvatar_blas_dtype c_type;
    int32_t                  m;         /* output rows (src0->ne[1] or tile_m) */
    int32_t                  n;         /* output cols (src1->ne[1]) */
    int32_t                  k;         /* reduction dim (src0->ne[0]) */
    int32_t                  lda;       /* element stride between cols of A (>= k) */
    int32_t                  ldb;       /* element stride between cols of B (>= k) */
    int32_t                  ldc;       /* element stride between cols of C (>= m) */
    int64_t                  stride_a2; /* element stride along dim 2 of A */
    int64_t                  stride_a3; /* element stride along dim 3 of A */
    int64_t                  stride_b2; /* element stride along dim 2 of B */
    int64_t                  stride_b3; /* element stride along dim 3 of B */
    int64_t                  stride_c2; /* element stride along dim 2 of C */
    int64_t                  stride_c3; /* element stride along dim 3 of C */
    int32_t                  batch_ne2; /* src1->ne[2] (>= 1) */
    int32_t                  batch_ne3; /* src1->ne[3] (>= 1) */
    int32_t                  r2;        /* src1->ne[2] / src0->ne[2] (>= 1) */
    int32_t                  r3;        /* src1->ne[3] / src0->ne[3] (>= 1) */
    float                    alpha;
    float                    beta;
    uint32_t                 flags;     /* bit 0: FLAGOS_ILUVATAR_LAUNCH_SYNC */
};

typedef struct iluvatar_blas_v1 {
    uint32_t api_version;
    uint32_t struct_size;
    enum iluvatar_status (*gemm_strided_batched)(
        iluvatar_plugin_stream * stream,
        const struct iluvatar_gemm_desc * desc);
} iluvatar_blas_v1;

#ifdef __cplusplus
}
#endif
