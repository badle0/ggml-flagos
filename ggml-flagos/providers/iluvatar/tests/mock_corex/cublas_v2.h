#pragma once

// Minimal cuBLAS v2 API subset used by providers/iluvatar/plugin/flagos-iluvatar-plugin.cpp
// when built without the CoreX SDK (e.g. macOS CI). Implemented in mock_corex_driver.cpp.

#include "cuda.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void * cublasHandle_t;
typedef void * cudaStream_t;

typedef enum {
    CUBLAS_STATUS_SUCCESS         = 0,
    CUBLAS_STATUS_NOT_INITIALIZED = 1,
    CUBLAS_STATUS_ALLOC_FAILED    = 3,
    CUBLAS_STATUS_INVALID_VALUE   = 7,
    CUBLAS_STATUS_EXECUTION_FAILED = 13,
    CUBLAS_STATUS_NOT_SUPPORTED   = 15,
} cublasStatus_t;

typedef enum {
    CUBLAS_OP_N = 0,
    CUBLAS_OP_T = 1,
    CUBLAS_OP_C = 2,
} cublasOperation_t;

typedef enum {
    CUDA_R_16F  = 2,
    CUDA_R_32F  = 0,
    CUDA_R_16BF = 14,
} cudaDataType_t;

typedef enum {
    CUBLAS_GEMM_DEFAULT           = -1,
    CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99,
} cublasGemmAlgo_t;

cublasStatus_t cublasCreate(cublasHandle_t * handle);
cublasStatus_t cublasDestroy(cublasHandle_t handle);
cublasStatus_t cublasSetStream(cublasHandle_t handle, cudaStream_t streamId);

cublasStatus_t cublasGemmEx(
    cublasHandle_t handle,
    cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k,
    const void * alpha,
    const void * A, cudaDataType_t Atype, int lda,
    const void * B, cudaDataType_t Btype, int ldb,
    const void * beta,
    void * C, cudaDataType_t Ctype, int ldc,
    cudaDataType_t computeType, cublasGemmAlgo_t algo);

cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t handle,
    cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k,
    const void * alpha,
    const void * A, cudaDataType_t Atype, int lda, long long int strideA,
    const void * B, cudaDataType_t Btype, int ldb, long long int strideB,
    const void * beta,
    void * C, cudaDataType_t Ctype, int ldc, long long int strideC,
    int batchCount,
    cudaDataType_t computeType, cublasGemmAlgo_t algo);

#ifdef __cplusplus
}
#endif
