// Test-only CoreX Driver API mock for running the unmodified flagos-iluvatar-plugin.cpp
// on non-CoreX hosts (e.g. macOS CI). Maps device buffers with PROT_NONE via mmap so any
// accidental host dereference triggers an immediate SIGSEGV, stores real bytes in a shadow
// table, and executes reference kernels by symbol name directly from cuLaunchKernel params[].

#include "cublas_v2.h"
#include "cuda.h"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {

#ifndef FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT
#    define FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT 1
#endif

constexpr uint64_t k_total_vram_bytes = 32ULL << 30;
constexpr int      k_mock_ctx_token   = 0x1;

struct shadow_allocation {
    void *               guard_addr = nullptr;
    size_t               mmap_size  = 0;
    size_t               req_size   = 0;
    std::vector<uint8_t> bytes;
};

struct mock_function {
    std::string symbol;
};

struct mock_module {
    bool                         loaded = true;
    std::vector<mock_function *> fns;
};

struct mock_event {
    std::chrono::steady_clock::time_point ts;
    bool                                  recorded = false;
};

struct mock_captured_op {
    bool                  is_gemm = false;
    std::string           symbol;
    unsigned int          gx = 0, gy = 0, gz = 0;
    std::vector<uint64_t> arg_slots;
    // GEMM fields (when is_gemm == true)
    cublasOperation_t transa = CUBLAS_OP_N;
    cublasOperation_t transb = CUBLAS_OP_N;
    int               m = 0, n = 0, k = 0;
    float             alpha = 1.0f, beta = 0.0f;
    CUdeviceptr       dA = 0, dB = 0, dC = 0;
    cudaDataType_t    Atype = CUDA_R_32F, Btype = CUDA_R_32F, Ctype = CUDA_R_32F;
    int               lda = 0, ldb = 0, ldc = 0;
    long long int     strideA = 0, strideB = 0, strideC = 0;
    int               batchCount = 1;
};

struct mock_stream {
    bool                          capturing = false;
    std::vector<mock_captured_op> captured;
};

struct mock_graph {
    std::vector<mock_captured_op> ops;
};

struct mock_graph_exec {
    std::vector<mock_captured_op> ops;
};

struct mock_cublas_handle {
    mock_stream * stream = nullptr;
};

std::mutex                             g_mu;
std::map<uintptr_t, shadow_allocation> g_allocs;
size_t                                 g_allocated_bytes = 0;
CUcontext                              g_current_ctx     = nullptr;

size_t page_align(size_t n) {
    const long   ps = ::sysconf(_SC_PAGESIZE);
    const size_t p  = ps > 0 ? static_cast<size_t>(ps) : 4096u;
    return ((n + p - 1) / p) * p;
}

// Finds the shadow allocation covering [addr, addr + size) and returns pointer into shadow bytes.
uint8_t * resolve_shadow_locked(CUdeviceptr addr, size_t size) {
    if (addr == 0) {
        return nullptr;
    }
    const uintptr_t p  = static_cast<uintptr_t>(addr);
    auto            it = g_allocs.upper_bound(p);
    if (it == g_allocs.begin()) {
        return nullptr;
    }
    --it;
    const uintptr_t     base = it->first;
    shadow_allocation & a    = it->second;
    if (p < base) {
        return nullptr;
    }
    const size_t off = static_cast<size_t>(p - base);
    if (off > a.req_size || size > a.req_size - off) {
        return nullptr;
    }
    return a.bytes.data() + off;
}

// Resolves a base pointer plus signed element offset within its shadow allocation.
uint8_t * resolve_elem_locked(CUdeviceptr base_addr, int64_t elem_off, size_t elem_size) {
    if (base_addr == 0 || elem_off < 0) {
        return nullptr;
    }
    const uint64_t byte_off = static_cast<uint64_t>(elem_off) * static_cast<uint64_t>(elem_size);
    return resolve_shadow_locked(base_addr + byte_off, elem_size);
}

bool check_params_nonnull(void ** kernelParams, size_t count) {
    if (kernelParams == nullptr) {
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        if (kernelParams[i] == nullptr) {
            return false;
        }
    }
    return true;
}

bool check_scratch_pair_locked(void ** kernelParams, size_t idx0) {
    const CUdeviceptr d_s0 = *static_cast<const CUdeviceptr *>(kernelParams[idx0]);
    const CUdeviceptr d_s1 = *static_cast<const CUdeviceptr *>(kernelParams[idx0 + 1]);
    if (d_s0 != 0 && resolve_shadow_locked(d_s0, 1) == nullptr) {
        return false;
    }
    if (d_s1 != 0 && resolve_shadow_locked(d_s1, 1) == nullptr) {
        return false;
    }
    return true;
}

// IEEE-754 binary16 <-> binary32 helpers (round-to-nearest-even).
float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t       bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03ffu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 0x1fu) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t fp32_to_fp16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t exp  = (bits >> 23) & 0xffu;
    const uint32_t mant = bits & 0x007fffffu;
    if (exp == 0xffu) {
        if (mant == 0) {
            return static_cast<uint16_t>(sign | 0x7c00u);
        }
        return static_cast<uint16_t>(sign | 0x7e00u | static_cast<uint16_t>(mant >> 13));
    }
    const int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return sign;
        }
        const uint32_t m     = (mant | 0x00800000u);
        const uint32_t shift = static_cast<uint32_t>(14 - new_exp);
        uint32_t       res   = m >> shift;
        const uint32_t rem   = m & ((1u << shift) - 1u);
        const uint32_t half  = 1u << (shift - 1u);
        if (rem > half || (rem == half && (res & 1u) != 0)) {
            ++res;
        }
        return static_cast<uint16_t>(sign | res);
    }
    uint32_t res = (static_cast<uint32_t>(new_exp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u) != 0)) {
        ++res;
    }
    return static_cast<uint16_t>(sign | res);
}

size_t mock_symbol_nparams(const std::string & sym) {
    if (sym == "flagos_add_f32_kernel" || sym == "flagos_mul_f32_kernel") return 6;
    if (sym == "flagos_add_f32_bcast_kernel" || sym == "flagos_mul_f32_bcast_kernel") return 22;
    if (sym == "flagos_rms_norm_f32_kernel" || sym == "flagos_l2_norm_f32_kernel") return 14;
    if (sym == "flagos_swiglu_f32_split_kernel") return 9;
    if (sym == "flagos_swiglu_f32_single_kernel") return 8;
    if (sym == "flagos_scale_f32_kernel") return 15;
    if (sym == "flagos_fill_f32_kernel") return 10;
    if (sym.rfind("flagos_cpy_", 0) == 0) return 14;
    if (sym.rfind("flagos_get_rows_", 0) == 0) return 17;
    if (sym.rfind("flagos_set_rows_", 0) == 0) return 19;
    if (sym.rfind("flagos_rope_", 0) == 0) return 28;
    if (sym.rfind("flagos_soft_max_", 0) == 0) return 27;
    if (sym.rfind("flagos_dequant_", 0) == 0) return 7;
    if (sym.rfind("flagos_gemv_", 0) == 0) {
        return sym.find("_mr4_") != std::string::npos ? 8 : 7;
    }
    if (sym.rfind("flagos_flash_attn_splitkv_", 0) == 0) return 37;
    if (sym.rfind("flagos_flash_attn_combine_", 0) == 0) return 13;
    if (sym.rfind("flagos_flash_attn_ext_", 0) == 0) return 39;
    if (sym.rfind("flagos_unary_", 0) == 0) return 14;
    if (sym.rfind("flagos_concat_", 0) == 0) return 24;
    if (sym == "flagos_ssm_conv_f32_kernel") return 13;
    if (sym == "flagos_gated_delta_net_f32_kernel") return 52;
    return 0;
}

bool is_known_mock_symbol(const char * name) {
    static const char * const k_syms[] = {
        "flagos_add_f32_kernel",
        "flagos_add_f32_bcast_kernel",
        "flagos_mul_f32_kernel",
        "flagos_mul_f32_bcast_kernel",
        "flagos_rms_norm_f32_kernel",
        "flagos_l2_norm_f32_kernel",
        "flagos_swiglu_f32_split_kernel",
        "flagos_swiglu_f32_single_kernel",
        "flagos_scale_f32_kernel",
        "flagos_fill_f32_kernel",
        "flagos_cpy_f32_to_f32_kernel",
        "flagos_cpy_f16_to_f16_kernel",
        "flagos_cpy_f32_to_f16_kernel",
        "flagos_cpy_f16_to_f32_kernel",
        "flagos_get_rows_f32_kernel",
        "flagos_get_rows_f16_kernel",
        "flagos_get_rows_bf16_kernel",
        "flagos_get_rows_q8_0_kernel",
        "flagos_get_rows_q4_0_kernel",
        "flagos_get_rows_q4_1_kernel",
        "flagos_get_rows_q4_k_kernel",
        "flagos_get_rows_q5_k_kernel",
        "flagos_get_rows_q6_k_kernel",
        "flagos_set_rows_f32_to_f32_i64_kernel",
        "flagos_set_rows_f32_to_f32_i32_kernel",
        "flagos_set_rows_f32_to_f16_i64_kernel",
        "flagos_set_rows_f32_to_f16_i32_kernel",
        "flagos_set_rows_f16_to_f32_i64_kernel",
        "flagos_set_rows_f16_to_f32_i32_kernel",
        "flagos_set_rows_f16_to_f16_i64_kernel",
        "flagos_set_rows_f16_to_f16_i32_kernel",
        "flagos_rope_f32_kernel",
        "flagos_rope_f16_kernel",
        "flagos_soft_max_f32_mask_f32_kernel",
        "flagos_soft_max_f32_mask_f16_kernel",
        "flagos_dequant_f16_to_f32_kernel",
        "flagos_dequant_bf16_to_f32_kernel",
        "flagos_dequant_q8_0_to_f16_kernel",
        "flagos_dequant_q8_0_to_f32_kernel",
        "flagos_dequant_q4_0_to_f16_kernel",
        "flagos_dequant_q4_0_to_f32_kernel",
        "flagos_dequant_q4_1_to_f16_kernel",
        "flagos_dequant_q4_1_to_f32_kernel",
        "flagos_dequant_q4_k_to_f16_kernel",
        "flagos_dequant_q4_k_to_f32_kernel",
        "flagos_dequant_q5_k_to_f16_kernel",
        "flagos_dequant_q5_k_to_f32_kernel",
        "flagos_dequant_q6_k_to_f16_kernel",
        "flagos_dequant_q6_k_to_f32_kernel",
        "flagos_gemv_f16_f32_kernel",
        "flagos_gemv_bf16_f32_kernel",
        "flagos_gemv_q8_0_f32_kernel",
        "flagos_gemv_q4_0_f32_kernel",
        "flagos_gemv_q4_1_f32_kernel",
        "flagos_gemv_q4_k_f32_kernel",
        "flagos_gemv_q5_k_f32_kernel",
        "flagos_gemv_q6_k_f32_kernel",
        "flagos_gemv_f16_f32_mr4_kernel",
        "flagos_gemv_bf16_f32_mr4_kernel",
        "flagos_gemv_q8_0_f32_mr4_kernel",
        "flagos_gemv_q4_0_f32_mr4_kernel",
        "flagos_gemv_q4_1_f32_mr4_kernel",
        "flagos_gemv_q4_k_f32_mr4_kernel",
        "flagos_gemv_q5_k_f32_mr4_kernel",
        "flagos_gemv_q6_k_f32_mr4_kernel",
        "flagos_flash_attn_ext_d64_kernel",
        "flagos_flash_attn_ext_d128_kernel",
        "flagos_flash_attn_ext_d256_kernel",
        "flagos_flash_attn_splitkv_d64_kernel",
        "flagos_flash_attn_splitkv_d128_kernel",
        "flagos_flash_attn_splitkv_d256_kernel",
        "flagos_flash_attn_combine_d64_kernel",
        "flagos_flash_attn_combine_d128_kernel",
        "flagos_flash_attn_combine_d256_kernel",
        "flagos_unary_silu_f32_kernel",
        "flagos_unary_sigmoid_f32_kernel",
        "flagos_unary_softplus_f32_kernel",
        "flagos_concat_f32_kernel",
        "flagos_concat_f16_kernel",
        "flagos_ssm_conv_f32_kernel",
        "flagos_gated_delta_net_f32_kernel",
    };
    for (const char * s : k_syms) {
        if (std::strcmp(name, s) == 0) {
            return true;
        }
    }
    return false;
}

CUresult run_binary_contig_locked(bool is_mul, void ** p) {
    if (!check_params_nonnull(p, 6) || !check_scratch_pair_locked(p, 4)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUdeviceptr d_x   = *static_cast<const CUdeviceptr *>(p[0]);
    const CUdeviceptr d_y   = *static_cast<const CUdeviceptr *>(p[1]);
    const CUdeviceptr d_out = *static_cast<const CUdeviceptr *>(p[2]);
    const int32_t     n     = *static_cast<const int32_t *>(p[3]);
    if (n <= 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const size_t nbytes = static_cast<size_t>(n) * sizeof(float);
    uint8_t *    px     = resolve_shadow_locked(d_x, nbytes);
    uint8_t *    py     = resolve_shadow_locked(d_y, nbytes);
    uint8_t *    pout   = resolve_shadow_locked(d_out, nbytes);
    if (px == nullptr || py == nullptr || pout == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    for (int32_t i = 0; i < n; ++i) {
        float vx = 0.0f, vy = 0.0f;
        std::memcpy(&vx, px + static_cast<size_t>(i) * sizeof(float), sizeof(float));
        std::memcpy(&vy, py + static_cast<size_t>(i) * sizeof(float), sizeof(float));
        const float res = is_mul ? (vx * vy) : (vx + vy);
        std::memcpy(pout + static_cast<size_t>(i) * sizeof(float), &res, sizeof(float));
    }
    return CUDA_SUCCESS;
}

CUresult run_binary_bcast_locked(bool is_mul, unsigned int gridDimX, void ** p) {
    if (!check_params_nonnull(p, 22) || !check_scratch_pair_locked(p, 20)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUdeviceptr d_s0     = *static_cast<const CUdeviceptr *>(p[0]);
    const CUdeviceptr d_s1     = *static_cast<const CUdeviceptr *>(p[1]);
    const CUdeviceptr d_dst    = *static_cast<const CUdeviceptr *>(p[2]);
    const int32_t     ne0      = *static_cast<const int32_t *>(p[3]);
    const int32_t     ne1      = *static_cast<const int32_t *>(p[4]);
    const int32_t     ne2      = *static_cast<const int32_t *>(p[5]);
    const int32_t     src1_ne0 = *static_cast<const int32_t *>(p[6]);
    const int32_t     src1_ne1 = *static_cast<const int32_t *>(p[7]);
    const int32_t     src1_ne2 = *static_cast<const int32_t *>(p[8]);
    const int32_t     src1_ne3 = *static_cast<const int32_t *>(p[9]);
    const int64_t     s0_s1    = *static_cast<const int64_t *>(p[10]);
    const int64_t     s0_s2    = *static_cast<const int64_t *>(p[11]);
    const int64_t     s0_s3    = *static_cast<const int64_t *>(p[12]);
    const int64_t     s1_s0    = *static_cast<const int64_t *>(p[13]);
    const int64_t     s1_s1    = *static_cast<const int64_t *>(p[14]);
    const int64_t     s1_s2    = *static_cast<const int64_t *>(p[15]);
    const int64_t     s1_s3    = *static_cast<const int64_t *>(p[16]);
    const int64_t     d_s1_st  = *static_cast<const int64_t *>(p[17]);
    const int64_t     d_s2_st  = *static_cast<const int64_t *>(p[18]);
    const int64_t     d_s3_st  = *static_cast<const int64_t *>(p[19]);
    if (ne0 <= 0 || ne1 <= 0 || ne2 <= 0 || src1_ne0 <= 0 || src1_ne1 <= 0 || src1_ne2 <= 0 || src1_ne3 <= 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    for (uint32_t r = 0; r < gridDimX; ++r) {
        const int64_t i1  = static_cast<int64_t>(r) % ne1;
        const int64_t t   = static_cast<int64_t>(r) / ne1;
        const int64_t i2  = t % ne2;
        const int64_t i3  = t / ne2;
        const int64_t i11 = i1 % src1_ne1;
        const int64_t i12 = i2 % src1_ne2;
        const int64_t i13 = i3 % src1_ne3;

        const int64_t s0_row = i3 * s0_s3 + i2 * s0_s2 + i1 * s0_s1;
        const int64_t s1_row = i13 * s1_s3 + i12 * s1_s2 + i11 * s1_s1;
        const int64_t d_row  = i3 * d_s3_st + i2 * d_s2_st + i1 * d_s1_st;

        for (int32_t c = 0; c < ne0; ++c) {
            const int64_t i10 = static_cast<int64_t>(c) % src1_ne0;
            uint8_t *     px  = resolve_elem_locked(d_s0, s0_row + c, sizeof(float));
            uint8_t *     py  = resolve_elem_locked(d_s1, s1_row + i10 * s1_s0, sizeof(float));
            uint8_t *     pd  = resolve_elem_locked(d_dst, d_row + c, sizeof(float));
            if (px == nullptr || py == nullptr || pd == nullptr) {
                return CUDA_ERROR_INVALID_VALUE;
            }
            float vx = 0.0f, vy = 0.0f;
            std::memcpy(&vx, px, sizeof(float));
            std::memcpy(&vy, py, sizeof(float));
            const float res = is_mul ? (vx * vy) : (vx + vy);
            std::memcpy(pd, &res, sizeof(float));
        }
    }
    return CUDA_SUCCESS;
}

CUresult run_rms_norm_locked(unsigned int gridDimX, void ** p, bool is_l2 = false) {
    if (!check_params_nonnull(p, 14) || !check_scratch_pair_locked(p, 12)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUdeviceptr d_s0  = *static_cast<const CUdeviceptr *>(p[0]);
    const CUdeviceptr d_dst = *static_cast<const CUdeviceptr *>(p[1]);
    const int32_t     ne0   = *static_cast<const int32_t *>(p[2]);
    const int32_t     ne1   = *static_cast<const int32_t *>(p[3]);
    const int32_t     ne2   = *static_cast<const int32_t *>(p[4]);
    const int64_t     s0_s1 = *static_cast<const int64_t *>(p[5]);
    const int64_t     s0_s2 = *static_cast<const int64_t *>(p[6]);
    const int64_t     s0_s3 = *static_cast<const int64_t *>(p[7]);
    const int64_t     d_s1  = *static_cast<const int64_t *>(p[8]);
    const int64_t     d_s2  = *static_cast<const int64_t *>(p[9]);
    const int64_t     d_s3  = *static_cast<const int64_t *>(p[10]);
    const float       eps   = *static_cast<const float *>(p[11]);
    if (ne0 <= 0 || ne1 <= 0 || ne2 <= 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    for (uint32_t r = 0; r < gridDimX; ++r) {
        const int64_t i1    = static_cast<int64_t>(r) % ne1;
        const int64_t t     = static_cast<int64_t>(r) / ne1;
        const int64_t i2    = t % ne2;
        const int64_t i3    = t / ne2;
        const int64_t s_row = i3 * s0_s3 + i2 * s0_s2 + i1 * s0_s1;
        const int64_t d_row = i3 * d_s3 + i2 * d_s2 + i1 * d_s1;

        double sum_sq = 0.0;
        for (int32_t c = 0; c < ne0; ++c) {
            uint8_t * px = resolve_elem_locked(d_s0, s_row + c, sizeof(float));
            if (px == nullptr) {
                return CUDA_ERROR_INVALID_VALUE;
            }
            float vx = 0.0f;
            std::memcpy(&vx, px, sizeof(float));
            sum_sq += static_cast<double>(vx) * static_cast<double>(vx);
        }
        const float scale = is_l2 ? (1.0f / std::max(std::sqrt(static_cast<float>(sum_sq)), eps))
                                  : (1.0f / std::sqrt(static_cast<float>(sum_sq / ne0) + eps));
        for (int32_t c = 0; c < ne0; ++c) {
            uint8_t * px = resolve_elem_locked(d_s0, s_row + c, sizeof(float));
            uint8_t * pd = resolve_elem_locked(d_dst, d_row + c, sizeof(float));
            if (px == nullptr || pd == nullptr) {
                return CUDA_ERROR_INVALID_VALUE;
            }
            float vx = 0.0f;
            std::memcpy(&vx, px, sizeof(float));
            const float vy = vx * scale;
            std::memcpy(pd, &vy, sizeof(float));
        }
    }
    return CUDA_SUCCESS;
}

CUresult run_swiglu_split_locked(unsigned int gridDimX, void ** p) {
    if (!check_params_nonnull(p, 9) || !check_scratch_pair_locked(p, 7)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUdeviceptr d_s0  = *static_cast<const CUdeviceptr *>(p[0]);
    const CUdeviceptr d_s1  = *static_cast<const CUdeviceptr *>(p[1]);
    const CUdeviceptr d_dst = *static_cast<const CUdeviceptr *>(p[2]);
    const int32_t     ne0   = *static_cast<const int32_t *>(p[3]);
    const int64_t     s0_s1  = *static_cast<const int64_t *>(p[4]);
    const int64_t     s1_s1  = *static_cast<const int64_t *>(p[5]);
    const int64_t     dst_s1 = *static_cast<const int64_t *>(p[6]);
    if (ne0 <= 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    for (uint32_t r = 0; r < gridDimX; ++r) {
        for (int32_t c = 0; c < ne0; ++c) {
            uint8_t * px = resolve_elem_locked(d_s0, static_cast<int64_t>(r) * s0_s1 + c, sizeof(float));
            uint8_t * pg = resolve_elem_locked(d_s1, static_cast<int64_t>(r) * s1_s1 + c, sizeof(float));
            uint8_t * pd = resolve_elem_locked(d_dst, static_cast<int64_t>(r) * dst_s1 + c, sizeof(float));
            if (px == nullptr || pg == nullptr || pd == nullptr) {
                return CUDA_ERROR_INVALID_VALUE;
            }
            float vx = 0.0f, vg = 0.0f;
            std::memcpy(&vx, px, sizeof(float));
            std::memcpy(&vg, pg, sizeof(float));
            const float vy = (vx / (1.0f + std::exp(-vx))) * vg;
            std::memcpy(pd, &vy, sizeof(float));
        }
    }
    return CUDA_SUCCESS;
}

CUresult run_swiglu_single_locked(unsigned int gridDimX, void ** p) {
    if (!check_params_nonnull(p, 8) || !check_scratch_pair_locked(p, 6)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUdeviceptr d_s0    = *static_cast<const CUdeviceptr *>(p[0]);
    const CUdeviceptr d_dst   = *static_cast<const CUdeviceptr *>(p[1]);
    const int32_t     ne0     = *static_cast<const int32_t *>(p[2]);
    const int64_t     s0_s1   = *static_cast<const int64_t *>(p[3]);
    const int64_t     d_s1    = *static_cast<const int64_t *>(p[4]);
    const int32_t     swapped = *static_cast<const int32_t *>(p[5]);
    if (ne0 <= 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    for (uint32_t r = 0; r < gridDimX; ++r) {
        const int64_t row = static_cast<int64_t>(r) * s0_s1;
        for (int32_t c = 0; c < ne0; ++c) {
            uint8_t * pa = resolve_elem_locked(d_s0, row + c, sizeof(float));
            uint8_t * pb = resolve_elem_locked(d_s0, row + c + ne0, sizeof(float));
            uint8_t * pd = resolve_elem_locked(d_dst, static_cast<int64_t>(r) * d_s1 + c, sizeof(float));
            if (pa == nullptr || pb == nullptr || pd == nullptr) {
                return CUDA_ERROR_INVALID_VALUE;
            }
            float va = 0.0f, vb = 0.0f;
            std::memcpy(&va, pa, sizeof(float));
            std::memcpy(&vb, pb, sizeof(float));
            const float vx = swapped != 0 ? vb : va;
            const float vg = swapped != 0 ? va : vb;
            const float vy = (vx / (1.0f + std::exp(-vx))) * vg;
            std::memcpy(pd, &vy, sizeof(float));
        }
    }
    return CUDA_SUCCESS;
}

CUresult run_scale_locked(unsigned int gridDimX, void ** p) {
    if (!check_params_nonnull(p, 15) || !check_scratch_pair_locked(p, 13)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUdeviceptr d_s0  = *static_cast<const CUdeviceptr *>(p[0]);
    const CUdeviceptr d_dst = *static_cast<const CUdeviceptr *>(p[1]);
    const int32_t     ne0   = *static_cast<const int32_t *>(p[2]);
    const int32_t     ne1   = *static_cast<const int32_t *>(p[3]);
    const int32_t     ne2   = *static_cast<const int32_t *>(p[4]);
    const int64_t     s0_s1 = *static_cast<const int64_t *>(p[5]);
    const int64_t     s0_s2 = *static_cast<const int64_t *>(p[6]);
    const int64_t     s0_s3 = *static_cast<const int64_t *>(p[7]);
    const int64_t     d_s1  = *static_cast<const int64_t *>(p[8]);
    const int64_t     d_s2  = *static_cast<const int64_t *>(p[9]);
    const int64_t     d_s3  = *static_cast<const int64_t *>(p[10]);
    const float       scale = *static_cast<const float *>(p[11]);
    const float       bias  = *static_cast<const float *>(p[12]);
    if (ne0 <= 0 || ne1 <= 0 || ne2 <= 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    for (uint32_t r = 0; r < gridDimX; ++r) {
        const int64_t i1    = static_cast<int64_t>(r) % ne1;
        const int64_t t     = static_cast<int64_t>(r) / ne1;
        const int64_t i2    = t % ne2;
        const int64_t i3    = t / ne2;
        const int64_t s_row = i3 * s0_s3 + i2 * s0_s2 + i1 * s0_s1;
        const int64_t d_row = i3 * d_s3 + i2 * d_s2 + i1 * d_s1;
        for (int32_t c = 0; c < ne0; ++c) {
            uint8_t * px = resolve_elem_locked(d_s0, s_row + c, sizeof(float));
            uint8_t * pd = resolve_elem_locked(d_dst, d_row + c, sizeof(float));
            if (px == nullptr || pd == nullptr) {
                return CUDA_ERROR_INVALID_VALUE;
            }
            float vx = 0.0f;
            std::memcpy(&vx, px, sizeof(float));
            const float vy = vx * scale + bias;
            std::memcpy(pd, &vy, sizeof(float));
        }
    }
    return CUDA_SUCCESS;
}

CUresult run_fill_locked(unsigned int gridDimX, void ** p) {
    if (!check_params_nonnull(p, 10) || !check_scratch_pair_locked(p, 8)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUdeviceptr d_dst = *static_cast<const CUdeviceptr *>(p[0]);
    const int32_t     ne0   = *static_cast<const int32_t *>(p[1]);
    const int32_t     ne1   = *static_cast<const int32_t *>(p[2]);
    const int32_t     ne2   = *static_cast<const int32_t *>(p[3]);
    const int64_t     d_s1  = *static_cast<const int64_t *>(p[4]);
    const int64_t     d_s2  = *static_cast<const int64_t *>(p[5]);
    const int64_t     d_s3  = *static_cast<const int64_t *>(p[6]);
    const float       val   = *static_cast<const float *>(p[7]);
    if (ne0 <= 0 || ne1 <= 0 || ne2 <= 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    for (uint32_t r = 0; r < gridDimX; ++r) {
        const int64_t i1    = static_cast<int64_t>(r) % ne1;
        const int64_t t     = static_cast<int64_t>(r) / ne1;
        const int64_t i2    = t % ne2;
        const int64_t i3    = t / ne2;
        const int64_t d_row = i3 * d_s3 + i2 * d_s2 + i1 * d_s1;
        for (int32_t c = 0; c < ne0; ++c) {
            uint8_t * pd = resolve_elem_locked(d_dst, d_row + c, sizeof(float));
            if (pd == nullptr) {
                return CUDA_ERROR_INVALID_VALUE;
            }
            std::memcpy(pd, &val, sizeof(float));
        }
    }
    return CUDA_SUCCESS;
}

CUresult run_cpy_locked(bool src_f16, bool dst_f16, unsigned int gridDimX, void ** p) {
    if (!check_params_nonnull(p, 14) || !check_scratch_pair_locked(p, 12)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUdeviceptr d_s0  = *static_cast<const CUdeviceptr *>(p[0]);
    const CUdeviceptr d_dst = *static_cast<const CUdeviceptr *>(p[1]);
    const int32_t     ne0   = *static_cast<const int32_t *>(p[2]);
    const int32_t     ne1   = *static_cast<const int32_t *>(p[3]);
    const int32_t     ne2   = *static_cast<const int32_t *>(p[4]);
    const int64_t     s0_s0 = *static_cast<const int64_t *>(p[5]);
    const int64_t     s0_s1 = *static_cast<const int64_t *>(p[6]);
    const int64_t     s0_s2 = *static_cast<const int64_t *>(p[7]);
    const int64_t     s0_s3 = *static_cast<const int64_t *>(p[8]);
    const int64_t     d_s1  = *static_cast<const int64_t *>(p[9]);
    const int64_t     d_s2  = *static_cast<const int64_t *>(p[10]);
    const int64_t     d_s3  = *static_cast<const int64_t *>(p[11]);
    if (ne0 <= 0 || ne1 <= 0 || ne2 <= 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    const size_t src_es = src_f16 ? sizeof(uint16_t) : sizeof(float);
    const size_t dst_es = dst_f16 ? sizeof(uint16_t) : sizeof(float);

    for (uint32_t r = 0; r < gridDimX; ++r) {
        const int64_t i1    = static_cast<int64_t>(r) % ne1;
        const int64_t t     = static_cast<int64_t>(r) / ne1;
        const int64_t i2    = t % ne2;
        const int64_t i3    = t / ne2;
        const int64_t s_row = i3 * s0_s3 + i2 * s0_s2 + i1 * s0_s1;
        const int64_t d_row = i3 * d_s3 + i2 * d_s2 + i1 * d_s1;
        for (int32_t c = 0; c < ne0; ++c) {
            uint8_t * px = resolve_elem_locked(d_s0, s_row + static_cast<int64_t>(c) * s0_s0, src_es);
            uint8_t * pd = resolve_elem_locked(d_dst, d_row + c, dst_es);
            if (px == nullptr || pd == nullptr) {
                return CUDA_ERROR_INVALID_VALUE;
            }
            if (src_f16 == dst_f16) {
                std::memcpy(pd, px, dst_es);
            } else if (!src_f16 && dst_f16) {
                float vx = 0.0f;
                std::memcpy(&vx, px, sizeof(float));
                const uint16_t h = fp32_to_fp16(vx);
                std::memcpy(pd, &h, sizeof(uint16_t));
            } else {
                uint16_t h = 0;
                std::memcpy(&h, px, sizeof(uint16_t));
                const float vf = fp16_to_fp32(h);
                std::memcpy(pd, &vf, sizeof(float));
            }
        }
    }
    return CUDA_SUCCESS;
}

enum class mock_src_fmt { f32, f16, bf16, q8_0, q4_0, q4_1, q4_k, q5_k, q6_k };

void mock_get_scale_min_k4(int j, const uint8_t * sc, uint8_t * d_out, uint8_t * m_out) {
    if (j < 4) {
        *d_out = sc[j] & 63u;
        *m_out = sc[j + 4] & 63u;
    } else {
        *d_out = static_cast<uint8_t>((sc[j + 4] & 0x0fu) | ((sc[j - 4] >> 6) << 4));
        *m_out = static_cast<uint8_t>((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
    }
}

bool load_kquant_val_locked(mock_src_fmt fmt, CUdeviceptr row_base_addr, int32_t col, float * out) {
    const int64_t sb   = static_cast<int64_t>(col / 256);
    const int32_t lane = col % 256;
    if (fmt == mock_src_fmt::q4_k) {
        uint8_t * pb = resolve_shadow_locked(row_base_addr + static_cast<uint64_t>(sb) * 144u, 144u);
        if (pb == nullptr) return false;
        uint16_t dh = 0, dmh = 0;
        std::memcpy(&dh, pb + 0, sizeof(uint16_t));
        std::memcpy(&dmh, pb + 2, sizeof(uint16_t));
        const int     j  = lane / 32;
        uint8_t       sc = 0, m = 0;
        mock_get_scale_min_k4(j, pb + 4, &sc, &m);
        const int     chunk = lane / 64;
        const int     sub   = lane % 64;
        const uint8_t qb    = pb[16 + chunk * 32 + (sub % 32)];
        const int32_t q     = (sub >= 32) ? ((qb >> 4) & 0x0f) : (qb & 0x0f);
        *out                = fp16_to_fp32(dh) * static_cast<float>(sc) * static_cast<float>(q) -
                              fp16_to_fp32(dmh) * static_cast<float>(m);
        return true;
    }
    if (fmt == mock_src_fmt::q5_k) {
        uint8_t * pb = resolve_shadow_locked(row_base_addr + static_cast<uint64_t>(sb) * 176u, 176u);
        if (pb == nullptr) return false;
        uint16_t dh = 0, dmh = 0;
        std::memcpy(&dh, pb + 0, sizeof(uint16_t));
        std::memcpy(&dmh, pb + 2, sizeof(uint16_t));
        const int     j  = lane / 32;
        uint8_t       sc = 0, m = 0;
        mock_get_scale_min_k4(j, pb + 4, &sc, &m);
        const int     chunk = lane / 64;
        const int     sub   = lane % 64;
        const int     l     = sub % 32;
        const uint8_t qb    = pb[48 + chunk * 32 + l];
        const int32_t low4  = (sub >= 32) ? ((qb >> 4) & 0x0f) : (qb & 0x0f);
        const int32_t hi1   = ((pb[16 + l] >> j) & 1) << 4;
        const int32_t q     = low4 + hi1;
        *out                = fp16_to_fp32(dh) * static_cast<float>(sc) * static_cast<float>(q) -
                              fp16_to_fp32(dmh) * static_cast<float>(m);
        return true;
    }
    if (fmt == mock_src_fmt::q6_k) {
        uint8_t * pb = resolve_shadow_locked(row_base_addr + static_cast<uint64_t>(sb) * 210u, 210u);
        if (pb == nullptr) return false;
        uint16_t dh = 0;
        std::memcpy(&dh, pb + 208, sizeof(uint16_t));
        const int     half   = lane / 128;
        const int     rem    = lane % 128;
        const int     quad   = rem / 32;
        const int     l      = rem % 32;
        const uint8_t qlb    = pb[half * 64 + (quad & 1) * 32 + l];
        const int32_t low4   = (quad >= 2) ? ((qlb >> 4) & 0x0f) : (qlb & 0x0f);
        const uint8_t qhb    = pb[128 + half * 32 + l];
        const int32_t hi2    = (qhb >> (2 * quad)) & 0x03;
        const int32_t q      = (low4 | (hi2 << 4)) - 32;
        const int8_t  sc     = static_cast<int8_t>(pb[192 + (lane / 16)]);
        *out                 = fp16_to_fp32(dh) * static_cast<float>(sc) * static_cast<float>(q);
        return true;
    }
    return false;
}

CUresult run_get_rows_locked(mock_src_fmt fmt, unsigned int gridDimX, void ** p) {
    if (!check_params_nonnull(p, 17) || !check_scratch_pair_locked(p, 15)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUdeviceptr d_s0     = *static_cast<const CUdeviceptr *>(p[0]);
    const CUdeviceptr d_s1     = *static_cast<const CUdeviceptr *>(p[1]);
    const CUdeviceptr d_dst    = *static_cast<const CUdeviceptr *>(p[2]);
    const int32_t     ne0      = *static_cast<const int32_t *>(p[3]);
    const int32_t     src1_ne0 = *static_cast<const int32_t *>(p[4]);
    const int32_t     src1_ne1 = *static_cast<const int32_t *>(p[5]);
    const int64_t     s0_st1   = *static_cast<const int64_t *>(p[6]);
    const int64_t     s0_st2   = *static_cast<const int64_t *>(p[7]);
    const int64_t     s0_st3   = *static_cast<const int64_t *>(p[8]);
    const int64_t     s1_s0    = *static_cast<const int64_t *>(p[9]);
    const int64_t     s1_s1    = *static_cast<const int64_t *>(p[10]);
    const int64_t     s1_s2    = *static_cast<const int64_t *>(p[11]);
    const int64_t     d_s1_st  = *static_cast<const int64_t *>(p[12]);
    const int64_t     d_s2_st  = *static_cast<const int64_t *>(p[13]);
    const int64_t     d_s3_st  = *static_cast<const int64_t *>(p[14]);
    if (ne0 <= 0 || src1_ne0 <= 0 || src1_ne1 <= 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    for (uint32_t r = 0; r < gridDimX; ++r) {
        const int64_t i10 = static_cast<int64_t>(r) % src1_ne0;
        const int64_t t   = static_cast<int64_t>(r) / src1_ne0;
        const int64_t i11 = t % src1_ne1;
        const int64_t i12 = t / src1_ne1;

        uint8_t * pidx = resolve_elem_locked(d_s1, i10 * s1_s0 + i11 * s1_s1 + i12 * s1_s2, sizeof(int32_t));
        if (pidx == nullptr) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        int32_t i01 = 0;
        std::memcpy(&i01, pidx, sizeof(int32_t));
        if (i01 < 0) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        const int64_t d_row = i10 * d_s1_st + i11 * d_s2_st + i12 * d_s3_st;

        for (int32_t c = 0; c < ne0; ++c) {
            float val = 0.0f;
            if (fmt == mock_src_fmt::f32) {
                uint8_t * px = resolve_elem_locked(d_s0, i01 * s0_st1 + i11 * s0_st2 + i12 * s0_st3 + c, sizeof(float));
                if (px == nullptr) return CUDA_ERROR_INVALID_VALUE;
                std::memcpy(&val, px, sizeof(float));
            } else if (fmt == mock_src_fmt::f16) {
                uint8_t * px = resolve_elem_locked(d_s0, i01 * s0_st1 + i11 * s0_st2 + i12 * s0_st3 + c, sizeof(uint16_t));
                if (px == nullptr) return CUDA_ERROR_INVALID_VALUE;
                uint16_t h = 0;
                std::memcpy(&h, px, sizeof(uint16_t));
                val = fp16_to_fp32(h);
            } else if (fmt == mock_src_fmt::bf16) {
                uint8_t * px = resolve_elem_locked(d_s0, i01 * s0_st1 + i11 * s0_st2 + i12 * s0_st3 + c, sizeof(uint16_t));
                if (px == nullptr) return CUDA_ERROR_INVALID_VALUE;
                uint16_t b = 0;
                std::memcpy(&b, px, sizeof(uint16_t));
                const uint32_t bits = static_cast<uint32_t>(b) << 16;
                std::memcpy(&val, &bits, sizeof(float));
            } else if (fmt == mock_src_fmt::q8_0) {
                const int64_t blk_off = i01 * s0_st1 + i11 * s0_st2 + i12 * s0_st3 + static_cast<int64_t>(c / 32) * 34;
                uint8_t *     pb      = resolve_shadow_locked(d_s0 + static_cast<uint64_t>(blk_off), 34);
                if (pb == nullptr) return CUDA_ERROR_INVALID_VALUE;
                uint16_t dh = 0;
                std::memcpy(&dh, pb, sizeof(uint16_t));
                const float  d = fp16_to_fp32(dh);
                const int8_t q = static_cast<int8_t>(pb[2 + (c % 32)]);
                val            = static_cast<float>(q) * d;
            } else if (fmt == mock_src_fmt::q4_0) {
                const int64_t blk_off = i01 * s0_st1 + i11 * s0_st2 + i12 * s0_st3 + static_cast<int64_t>(c / 32) * 18;
                uint8_t *     pb      = resolve_shadow_locked(d_s0 + static_cast<uint64_t>(blk_off), 18);
                if (pb == nullptr) return CUDA_ERROR_INVALID_VALUE;
                uint16_t dh = 0;
                std::memcpy(&dh, pb, sizeof(uint16_t));
                const float   d    = fp16_to_fp32(dh);
                const int32_t lane = c % 32;
                const uint8_t qb   = pb[2 + (lane % 16)];
                const int32_t nib  = (lane >= 16 ? ((qb >> 4) & 0x0f) : (qb & 0x0f)) - 8;
                val                = static_cast<float>(nib) * d;
            } else if (fmt == mock_src_fmt::q4_1) {
                const int64_t blk_off = i01 * s0_st1 + i11 * s0_st2 + i12 * s0_st3 + static_cast<int64_t>(c / 32) * 20;
                uint8_t *     pb      = resolve_shadow_locked(d_s0 + static_cast<uint64_t>(blk_off), 20);
                if (pb == nullptr) return CUDA_ERROR_INVALID_VALUE;
                uint16_t dh = 0, mh = 0;
                std::memcpy(&dh, pb, sizeof(uint16_t));
                std::memcpy(&mh, pb + 2, sizeof(uint16_t));
                const float   d    = fp16_to_fp32(dh);
                const float   m    = fp16_to_fp32(mh);
                const int32_t lane = c % 32;
                const uint8_t qb   = pb[4 + (lane % 16)];
                const int32_t nib  = (lane >= 16 ? ((qb >> 4) & 0x0f) : (qb & 0x0f));
                val                = static_cast<float>(nib) * d + m;
            } else {
                const uint64_t row_addr = d_s0 + static_cast<uint64_t>(i01 * s0_st1 + i11 * s0_st2 + i12 * s0_st3);
                if (!load_kquant_val_locked(fmt, row_addr, c, &val)) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
            }
            uint8_t * pd = resolve_elem_locked(d_dst, d_row + c, sizeof(float));
            if (pd == nullptr) return CUDA_ERROR_INVALID_VALUE;
            std::memcpy(pd, &val, sizeof(float));
        }
    }
    return CUDA_SUCCESS;
}

CUresult run_set_rows_locked(bool src_f16, bool dst_f16, bool idx_i64, unsigned int gridDimX, void ** p) {
    if (!check_params_nonnull(p, 19) || !check_scratch_pair_locked(p, 17)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUdeviceptr d_s0     = *static_cast<const CUdeviceptr *>(p[0]);
    const CUdeviceptr d_s1     = *static_cast<const CUdeviceptr *>(p[1]);
    const CUdeviceptr d_dst    = *static_cast<const CUdeviceptr *>(p[2]);
    const int32_t     ne0      = *static_cast<const int32_t *>(p[3]);
    const int32_t     ne1      = *static_cast<const int32_t *>(p[4]);
    const int32_t     ne2      = *static_cast<const int32_t *>(p[5]);
    const int32_t     src1_ne1 = *static_cast<const int32_t *>(p[6]);
    const int32_t     src1_ne2 = *static_cast<const int32_t *>(p[7]);
    const int64_t     s0_s1    = *static_cast<const int64_t *>(p[8]);
    const int64_t     s0_s2    = *static_cast<const int64_t *>(p[9]);
    const int64_t     s0_s3    = *static_cast<const int64_t *>(p[10]);
    const int64_t     s1_s0    = *static_cast<const int64_t *>(p[11]);
    const int64_t     s1_s1    = *static_cast<const int64_t *>(p[12]);
    const int64_t     s1_s2    = *static_cast<const int64_t *>(p[13]);
    const int64_t     d_s1_st  = *static_cast<const int64_t *>(p[14]);
    const int64_t     d_s2_st  = *static_cast<const int64_t *>(p[15]);
    const int64_t     d_s3_st  = *static_cast<const int64_t *>(p[16]);
    if (ne0 <= 0 || ne1 <= 0 || ne2 <= 0 || src1_ne1 <= 0 || src1_ne2 <= 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const size_t src_es = src_f16 ? sizeof(uint16_t) : sizeof(float);
    const size_t dst_es = dst_f16 ? sizeof(uint16_t) : sizeof(float);
    const size_t idx_es = idx_i64 ? sizeof(int64_t) : sizeof(int32_t);

    for (uint32_t r = 0; r < gridDimX; ++r) {
        const int64_t i01 = static_cast<int64_t>(r) % ne1;
        const int64_t t   = static_cast<int64_t>(r) / ne1;
        const int64_t i02 = t % ne2;
        const int64_t i03 = t / ne2;
        const int64_t i11 = i02 % src1_ne1;
        const int64_t i12 = i03 % src1_ne2;

        uint8_t * pidx = resolve_elem_locked(d_s1, i01 * s1_s0 + i11 * s1_s1 + i12 * s1_s2, idx_es);
        if (pidx == nullptr) return CUDA_ERROR_INVALID_VALUE;
        int64_t dst_i1 = 0;
        if (idx_i64) {
            std::memcpy(&dst_i1, pidx, sizeof(int64_t));
        } else {
            int32_t v32 = 0;
            std::memcpy(&v32, pidx, sizeof(int32_t));
            dst_i1 = v32;
        }
        if (dst_i1 < 0) return CUDA_ERROR_INVALID_VALUE;

        const int64_t s_row = i03 * s0_s3 + i02 * s0_s2 + i01 * s0_s1;
        const int64_t d_row = i03 * d_s3_st + i02 * d_s2_st + dst_i1 * d_s1_st;
        for (int32_t c = 0; c < ne0; ++c) {
            uint8_t * px = resolve_elem_locked(d_s0, s_row + c, src_es);
            uint8_t * pd = resolve_elem_locked(d_dst, d_row + c, dst_es);
            if (px == nullptr || pd == nullptr) return CUDA_ERROR_INVALID_VALUE;
            if (src_f16 == dst_f16) {
                std::memcpy(pd, px, dst_es);
            } else if (!src_f16 && dst_f16) {
                float vx = 0.0f;
                std::memcpy(&vx, px, sizeof(float));
                const uint16_t h = fp32_to_fp16(vx);
                std::memcpy(pd, &h, sizeof(uint16_t));
            } else {
                uint16_t h = 0;
                std::memcpy(&h, px, sizeof(uint16_t));
                const float vf = fp16_to_fp32(h);
                std::memcpy(pd, &vf, sizeof(float));
            }
        }
    }
    return CUDA_SUCCESS;
}

CUresult run_rope_locked(bool is_f16, unsigned int gridDimX, void ** p) {
    if (!check_params_nonnull(p, 28) || !check_scratch_pair_locked(p, 26)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUdeviceptr d_s0          = *static_cast<const CUdeviceptr *>(p[0]);
    const CUdeviceptr d_s1          = *static_cast<const CUdeviceptr *>(p[1]);
    const CUdeviceptr d_s2          = *static_cast<const CUdeviceptr *>(p[2]);
    const CUdeviceptr d_dst         = *static_cast<const CUdeviceptr *>(p[3]);
    const int32_t     ne0           = *static_cast<const int32_t *>(p[4]);
    const int32_t     ne1           = *static_cast<const int32_t *>(p[5]);
    const int32_t     ne2           = *static_cast<const int32_t *>(p[6]);
    const int64_t     s0_s1         = *static_cast<const int64_t *>(p[7]);
    const int64_t     s0_s2         = *static_cast<const int64_t *>(p[8]);
    const int64_t     s0_s3         = *static_cast<const int64_t *>(p[9]);
    const int64_t     d_s1_st       = *static_cast<const int64_t *>(p[10]);
    const int64_t     d_s2_st       = *static_cast<const int64_t *>(p[11]);
    const int64_t     d_s3_st       = *static_cast<const int64_t *>(p[12]);
    const int32_t     has_s2        = *static_cast<const int32_t *>(p[13]);
    const int32_t     n_dims        = *static_cast<const int32_t *>(p[14]);
    const int32_t     rope_mode     = *static_cast<const int32_t *>(p[15]);
    const int32_t     sec0          = *static_cast<const int32_t *>(p[16]);
    const int32_t     sec1          = *static_cast<const int32_t *>(p[17]);
    const int32_t     sec2          = *static_cast<const int32_t *>(p[18]);
    const int32_t     sec3          = *static_cast<const int32_t *>(p[19]);
    const float       freq_scale    = *static_cast<const float *>(p[20]);
    const float       ext_factor    = *static_cast<const float *>(p[21]);
    const float       mscale        = *static_cast<const float *>(p[22]);
    const float       corr_dim0     = *static_cast<const float *>(p[23]);
    const float       inv_corr_span = *static_cast<const float *>(p[24]);
    const float       log_freq_base = *static_cast<const float *>(p[25]);
    if (ne0 <= 0 || ne1 <= 0 || ne2 <= 0 || n_dims <= 0 || (ne0 % 2) != 0 || (n_dims % 2) != 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    const size_t  es         = is_f16 ? sizeof(uint16_t) : sizeof(float);
    const int32_t half_n     = ne0 / 2;
    const int32_t half_rot   = n_dims / 2;
    const bool    mrope_used = (rope_mode == 8 || rope_mode == 40);
    const bool    is_imrope  = (rope_mode == 40);
    const int32_t sect_dims  = std::max(1, sec0 + sec1 + sec2 + sec3);

    for (uint32_t r = 0; r < gridDimX; ++r) {
        const int64_t i1    = static_cast<int64_t>(r) % ne1;
        const int64_t t     = static_cast<int64_t>(r) / ne1;
        const int64_t i2    = t % ne2;
        const int64_t i3    = t / ne2;
        const int64_t s_row = i3 * s0_s3 + i2 * s0_s2 + i1 * s0_s1;
        const int64_t d_row = i3 * d_s3_st + i2 * d_s2_st + i1 * d_s1_st;

        auto read_pos = [&](int64_t idx, float * out) -> bool {
            uint8_t * pp = resolve_elem_locked(d_s1, idx, sizeof(int32_t));
            if (pp == nullptr) return false;
            int32_t v = 0;
            std::memcpy(&v, pp, sizeof(int32_t));
            *out = static_cast<float>(v);
            return true;
        };
        float pos_t = 0.0f, pos_h = 0.0f, pos_w = 0.0f, pos_e = 0.0f;
        if (!read_pos(i2, &pos_t)) return CUDA_ERROR_INVALID_VALUE;
        if (mrope_used) {
            if (!read_pos(i2 + ne2, &pos_h) || !read_pos(i2 + 2 * ne2, &pos_w) || !read_pos(i2 + 3 * ne2, &pos_e)) {
                return CUDA_ERROR_INVALID_VALUE;
            }
        }

        for (int32_t k = 0; k < half_n; ++k) {
            const bool    is_rot   = k < half_rot;
            const bool    use_neox = (rope_mode == 2 || mrope_used) && is_rot;
            const int64_t idx0     = use_neox ? k : (2 * k);
            const int64_t idx1     = use_neox ? (k + half_rot) : (2 * k + 1);

            uint8_t * p0 = resolve_elem_locked(d_s0, s_row + idx0, es);
            uint8_t * p1 = resolve_elem_locked(d_s0, s_row + idx1, es);
            uint8_t * q0 = resolve_elem_locked(d_dst, d_row + idx0, es);
            uint8_t * q1 = resolve_elem_locked(d_dst, d_row + idx1, es);
            if (p0 == nullptr || p1 == nullptr || q0 == nullptr || q1 == nullptr) {
                return CUDA_ERROR_INVALID_VALUE;
            }
            float x0 = 0.0f, x1 = 0.0f;
            if (is_f16) {
                uint16_t h0 = 0, h1 = 0;
                std::memcpy(&h0, p0, sizeof(uint16_t));
                std::memcpy(&h1, p1, sizeof(uint16_t));
                x0 = fp16_to_fp32(h0);
                x1 = fp16_to_fp32(h1);
            } else {
                std::memcpy(&x0, p0, sizeof(float));
                std::memcpy(&x1, p1, sizeof(float));
            }

            float r0 = x0;
            float r1 = x1;
            if (is_rot) {
                float pos_val = pos_t;
                if (mrope_used) {
                    const int32_t sector = k % sect_dims;
                    if (is_imrope) {
                        if ((sector % 3) == 1 && sector < 3 * sec1) {
                            pos_val = pos_h;
                        } else if ((sector % 3) == 2 && sector < 3 * sec2) {
                            pos_val = pos_w;
                        } else if ((sector % 3) == 0 && sector < 3 * sec0) {
                            pos_val = pos_t;
                        } else {
                            pos_val = pos_e;
                        }
                    } else {
                        const int32_t sec_w = sec0 + sec1;
                        const int32_t sec_e = sec_w + sec2;
                        if (sector < sec0) {
                            pos_val = pos_t;
                        } else if (sector < sec_w) {
                            pos_val = pos_h;
                        } else if (sector < sec_e) {
                            pos_val = pos_w;
                        } else {
                            pos_val = pos_e;
                        }
                    }
                }
                float ff = 1.0f;
                if (has_s2 != 0) {
                    uint8_t * pff = resolve_elem_locked(d_s2, k, sizeof(float));
                    if (pff == nullptr) return CUDA_ERROR_INVALID_VALUE;
                    std::memcpy(&ff, pff, sizeof(float));
                }
                const float inv_freq     = std::exp((-2.0f * static_cast<float>(k) / static_cast<float>(n_dims)) * log_freq_base);
                const float theta_extrap = (pos_val * inv_freq) / ff;
                const float theta_interp = freq_scale * theta_extrap;
                float       theta        = theta_interp;
                if (ext_factor != 0.0f) {
                    const float y = (static_cast<float>(k) - corr_dim0) * inv_corr_span;
                    const float clamped = y < 0.0f ? 0.0f : (y > 1.0f ? 1.0f : y);
                    const float ramp_mix = (1.0f - clamped) * ext_factor;
                    theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
                }
                const float cos_t = std::cos(theta) * mscale;
                const float sin_t = std::sin(theta) * mscale;
                r0                = x0 * cos_t - x1 * sin_t;
                r1                = x0 * sin_t + x1 * cos_t;
            }

            if (is_f16) {
                const uint16_t o0 = fp32_to_fp16(r0);
                const uint16_t o1 = fp32_to_fp16(r1);
                std::memcpy(q0, &o0, sizeof(uint16_t));
                std::memcpy(q1, &o1, sizeof(uint16_t));
            } else {
                std::memcpy(q0, &r0, sizeof(float));
                std::memcpy(q1, &r1, sizeof(float));
            }
        }
    }
    return CUDA_SUCCESS;
}

CUresult run_soft_max_locked(bool mask_f16, unsigned int gridDimX, void ** p) {
    if (!check_params_nonnull(p, 27) || !check_scratch_pair_locked(p, 25)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUdeviceptr d_s0        = *static_cast<const CUdeviceptr *>(p[0]);
    const CUdeviceptr d_s1        = *static_cast<const CUdeviceptr *>(p[1]);
    const CUdeviceptr d_s2        = *static_cast<const CUdeviceptr *>(p[2]);
    const CUdeviceptr d_dst       = *static_cast<const CUdeviceptr *>(p[3]);
    const int32_t     ne0         = *static_cast<const int32_t *>(p[4]);
    const int32_t     ne1         = *static_cast<const int32_t *>(p[5]);
    const int32_t     ne2         = *static_cast<const int32_t *>(p[6]);
    const int32_t     src1_ne2    = *static_cast<const int32_t *>(p[7]);
    const int32_t     src1_ne3    = *static_cast<const int32_t *>(p[8]);
    const int64_t     s0_s1       = *static_cast<const int64_t *>(p[9]);
    const int64_t     s0_s2       = *static_cast<const int64_t *>(p[10]);
    const int64_t     s0_s3       = *static_cast<const int64_t *>(p[11]);
    const int64_t     s1_s1       = *static_cast<const int64_t *>(p[12]);
    const int64_t     s1_s2       = *static_cast<const int64_t *>(p[13]);
    const int64_t     s1_s3       = *static_cast<const int64_t *>(p[14]);
    const int64_t     d_s1_st     = *static_cast<const int64_t *>(p[15]);
    const int64_t     d_s2_st     = *static_cast<const int64_t *>(p[16]);
    const int64_t     d_s3_st     = *static_cast<const int64_t *>(p[17]);
    const int32_t     has_s1      = *static_cast<const int32_t *>(p[18]);
    const int32_t     has_s2      = *static_cast<const int32_t *>(p[19]);
    const float       scale       = *static_cast<const float *>(p[20]);
    const float       max_bias    = *static_cast<const float *>(p[21]);
    const int32_t     n_head_log2 = *static_cast<const int32_t *>(p[22]);
    const float       m0_exp      = *static_cast<const float *>(p[23]);
    const float       m1_exp      = *static_cast<const float *>(p[24]);
    if (ne0 <= 0 || ne1 <= 0 || ne2 <= 0 || src1_ne2 <= 0 || src1_ne3 <= 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    const size_t       mask_es = mask_f16 ? sizeof(uint16_t) : sizeof(float);
    std::vector<float> vals(static_cast<size_t>(ne0));

    for (uint32_t r = 0; r < gridDimX; ++r) {
        const int64_t i1     = static_cast<int64_t>(r) % ne1;
        const int64_t t      = static_cast<int64_t>(r) / ne1;
        const int64_t i2     = t % ne2;
        const int64_t i3     = t / ne2;
        const int64_t i12    = i2 % src1_ne2;
        const int64_t i13    = i3 % src1_ne3;
        const int64_t s0_row = i3 * s0_s3 + i2 * s0_s2 + i1 * s0_s1;
        const int64_t s1_row = i13 * s1_s3 + i12 * s1_s2 + i1 * s1_s1;
        const int64_t d_row  = i3 * d_s3_st + i2 * d_s2_st + i1 * d_s1_st;

        const float alibi_exp = i2 < n_head_log2
                                    ? m0_exp * static_cast<float>(i2 + 1)
                                    : m1_exp * static_cast<float>(2 * (i2 - n_head_log2) + 1);
        const float slope = max_bias > 0.0f ? std::exp2(alibi_exp) : 1.0f;

        float row_max = -INFINITY;
        for (int32_t c = 0; c < ne0; ++c) {
            uint8_t * px = resolve_elem_locked(d_s0, s0_row + c, sizeof(float));
            if (px == nullptr) return CUDA_ERROR_INVALID_VALUE;
            float vx = 0.0f;
            std::memcpy(&vx, px, sizeof(float));
            float m = 0.0f;
            if (has_s1 != 0) {
                uint8_t * pm = resolve_elem_locked(d_s1, s1_row + c, mask_es);
                if (pm == nullptr) return CUDA_ERROR_INVALID_VALUE;
                if (mask_f16) {
                    uint16_t h = 0;
                    std::memcpy(&h, pm, sizeof(uint16_t));
                    m = fp16_to_fp32(h);
                } else {
                    std::memcpy(&m, pm, sizeof(float));
                }
            }
            const float v = vx * scale + slope * m;
            vals[static_cast<size_t>(c)] = v;
            if (v > row_max) row_max = v;
        }
        float sink_val = -INFINITY;
        if (has_s2 != 0) {
            uint8_t * ps = resolve_elem_locked(d_s2, i2, sizeof(float));
            if (ps == nullptr) return CUDA_ERROR_INVALID_VALUE;
            std::memcpy(&sink_val, ps, sizeof(float));
            if (sink_val > row_max) row_max = sink_val;
        }

        double sum = 0.0;
        for (int32_t c = 0; c < ne0; ++c) {
            const float v = vals[static_cast<size_t>(c)];
            const float e = std::isinf(v) && v < 0.0f ? 0.0f : std::exp(v - row_max);
            vals[static_cast<size_t>(c)] = e;
            sum += static_cast<double>(e);
        }
        if (has_s2 != 0 && !(std::isinf(sink_val) && sink_val < 0.0f)) {
            sum += static_cast<double>(std::exp(sink_val - row_max));
        }
        const float inv_sum = sum > 0.0 ? static_cast<float>(1.0 / sum) : 0.0f;
        for (int32_t c = 0; c < ne0; ++c) {
            uint8_t * pd = resolve_elem_locked(d_dst, d_row + c, sizeof(float));
            if (pd == nullptr) return CUDA_ERROR_INVALID_VALUE;
            const float out = vals[static_cast<size_t>(c)] * inv_sum;
            std::memcpy(pd, &out, sizeof(float));
        }
    }
    return CUDA_SUCCESS;
}

bool load_src_val_locked(mock_src_fmt fmt, CUdeviceptr d_s0, int64_t row_idx, int64_t row_stride, int32_t col,
                         float * out) {
    if (fmt == mock_src_fmt::f16) {
        uint8_t * px = resolve_elem_locked(d_s0, row_idx * row_stride + col, sizeof(uint16_t));
        if (px == nullptr) return false;
        uint16_t h = 0;
        std::memcpy(&h, px, sizeof(uint16_t));
        *out = fp16_to_fp32(h);
        return true;
    }
    if (fmt == mock_src_fmt::bf16) {
        uint8_t * px = resolve_elem_locked(d_s0, row_idx * row_stride + col, sizeof(uint16_t));
        if (px == nullptr) return false;
        uint16_t b = 0;
        std::memcpy(&b, px, sizeof(uint16_t));
        const uint32_t bits = static_cast<uint32_t>(b) << 16;
        std::memcpy(out, &bits, sizeof(float));
        return true;
    }
    if (fmt == mock_src_fmt::q8_0) {
        const int64_t blk_off = row_idx * row_stride + static_cast<int64_t>(col / 32) * 34;
        uint8_t *     pb      = resolve_shadow_locked(d_s0 + static_cast<uint64_t>(blk_off), 34);
        if (pb == nullptr) return false;
        uint16_t dh = 0;
        std::memcpy(&dh, pb, sizeof(uint16_t));
        *out = static_cast<float>(static_cast<int8_t>(pb[2 + (col % 32)])) * fp16_to_fp32(dh);
        return true;
    }
    if (fmt == mock_src_fmt::q4_0) {
        const int64_t blk_off = row_idx * row_stride + static_cast<int64_t>(col / 32) * 18;
        uint8_t *     pb      = resolve_shadow_locked(d_s0 + static_cast<uint64_t>(blk_off), 18);
        if (pb == nullptr) return false;
        uint16_t dh = 0;
        std::memcpy(&dh, pb, sizeof(uint16_t));
        const int32_t lane = col % 32;
        const uint8_t qb   = pb[2 + (lane % 16)];
        const int32_t nib  = (lane >= 16 ? ((qb >> 4) & 0x0f) : (qb & 0x0f)) - 8;
        *out               = static_cast<float>(nib) * fp16_to_fp32(dh);
        return true;
    }
    if (fmt == mock_src_fmt::q4_1) {
        const int64_t blk_off = row_idx * row_stride + static_cast<int64_t>(col / 32) * 20;
        uint8_t *     pb      = resolve_shadow_locked(d_s0 + static_cast<uint64_t>(blk_off), 20);
        if (pb == nullptr) return false;
        uint16_t dh = 0, mh = 0;
        std::memcpy(&dh, pb, sizeof(uint16_t));
        std::memcpy(&mh, pb + 2, sizeof(uint16_t));
        const int32_t lane = col % 32;
        const uint8_t qb   = pb[4 + (lane % 16)];
        const int32_t nib  = (lane >= 16 ? ((qb >> 4) & 0x0f) : (qb & 0x0f));
        *out               = static_cast<float>(nib) * fp16_to_fp32(dh) + fp16_to_fp32(mh);
        return true;
    }
    return load_kquant_val_locked(fmt, d_s0 + static_cast<uint64_t>(row_idx * row_stride), col, out);
}

CUresult run_dequant_locked(mock_src_fmt fmt, bool dst_f16, unsigned int gridDimX, void ** p) {
    if (!check_params_nonnull(p, 7) || !check_scratch_pair_locked(p, 5)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUdeviceptr d_s0   = *static_cast<const CUdeviceptr *>(p[0]);
    const CUdeviceptr d_dst  = *static_cast<const CUdeviceptr *>(p[1]);
    const int32_t     ne0    = *static_cast<const int32_t *>(p[2]);
    const int64_t     s0_st  = *static_cast<const int64_t *>(p[3]);
    const int64_t     dst_s1 = *static_cast<const int64_t *>(p[4]);
    if (ne0 <= 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const size_t dst_es = dst_f16 ? sizeof(uint16_t) : sizeof(float);
    for (uint32_t r = 0; r < gridDimX; ++r) {
        for (int32_t c = 0; c < ne0; ++c) {
            float val = 0.0f;
            if (!load_src_val_locked(fmt, d_s0, static_cast<int64_t>(r), s0_st, c, &val)) {
                return CUDA_ERROR_INVALID_VALUE;
            }
            uint8_t * pd = resolve_elem_locked(d_dst, static_cast<int64_t>(r) * dst_s1 + c, dst_es);
            if (pd == nullptr) return CUDA_ERROR_INVALID_VALUE;
            if (dst_f16) {
                const uint16_t h = fp32_to_fp16(val);
                std::memcpy(pd, &h, sizeof(uint16_t));
            } else {
                std::memcpy(pd, &val, sizeof(float));
            }
        }
    }
    return CUDA_SUCCESS;
}

CUresult run_gemv_locked(mock_src_fmt fmt, unsigned int gridDimX, void ** p) {
    if (!check_params_nonnull(p, 7) || !check_scratch_pair_locked(p, 5)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUdeviceptr d_s0  = *static_cast<const CUdeviceptr *>(p[0]);
    const CUdeviceptr d_s1  = *static_cast<const CUdeviceptr *>(p[1]);
    const CUdeviceptr d_dst = *static_cast<const CUdeviceptr *>(p[2]);
    const int32_t     ne0   = *static_cast<const int32_t *>(p[3]);
    const int64_t     s0_st = *static_cast<const int64_t *>(p[4]);
    if (ne0 <= 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    for (uint32_t r = 0; r < gridDimX; ++r) {
        double acc = 0.0;
        for (int32_t c = 0; c < ne0; ++c) {
            float w = 0.0f;
            if (!load_src_val_locked(fmt, d_s0, static_cast<int64_t>(r), s0_st, c, &w)) {
                return CUDA_ERROR_INVALID_VALUE;
            }
            uint8_t * px = resolve_elem_locked(d_s1, c, sizeof(float));
            if (px == nullptr) return CUDA_ERROR_INVALID_VALUE;
            float x = 0.0f;
            std::memcpy(&x, px, sizeof(float));
            acc += static_cast<double>(w) * static_cast<double>(x);
        }
        uint8_t * pd = resolve_elem_locked(d_dst, static_cast<int64_t>(r), sizeof(float));
        if (pd == nullptr) return CUDA_ERROR_INVALID_VALUE;
        const float out = static_cast<float>(acc);
        std::memcpy(pd, &out, sizeof(float));
    }
    return CUDA_SUCCESS;
}

CUresult run_gemv_mr4_locked(mock_src_fmt fmt, unsigned int gridDimX, void ** p) {
    if (!check_params_nonnull(p, 8) || !check_scratch_pair_locked(p, 6)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUdeviceptr d_s0  = *static_cast<const CUdeviceptr *>(p[0]);
    const CUdeviceptr d_s1  = *static_cast<const CUdeviceptr *>(p[1]);
    const CUdeviceptr d_dst = *static_cast<const CUdeviceptr *>(p[2]);
    const int32_t     ne0   = *static_cast<const int32_t *>(p[3]);
    const int32_t     ne1   = *static_cast<const int32_t *>(p[4]);
    const int64_t     s0_st = *static_cast<const int64_t *>(p[5]);
    if (ne0 <= 0 || ne1 <= 0 || gridDimX * 4u < static_cast<unsigned int>(ne1)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    for (int32_t r = 0; r < ne1; ++r) {
        double acc = 0.0;
        for (int32_t c = 0; c < ne0; ++c) {
            float w = 0.0f;
            if (!load_src_val_locked(fmt, d_s0, static_cast<int64_t>(r), s0_st, c, &w)) {
                return CUDA_ERROR_INVALID_VALUE;
            }
            uint8_t * px = resolve_elem_locked(d_s1, c, sizeof(float));
            if (px == nullptr) return CUDA_ERROR_INVALID_VALUE;
            float x = 0.0f;
            std::memcpy(&x, px, sizeof(float));
            acc += static_cast<double>(w) * static_cast<double>(x);
        }
        uint8_t * pd = resolve_elem_locked(d_dst, static_cast<int64_t>(r), sizeof(float));
        if (pd == nullptr) return CUDA_ERROR_INVALID_VALUE;
        const float out = static_cast<float>(acc);
        std::memcpy(pd, &out, sizeof(float));
    }
    return CUDA_SUCCESS;
}

CUresult run_flash_attn_splitkv_locked(int32_t head_dim, unsigned int gridDimX, unsigned int gridDimY,
                                       unsigned int gridDimZ, void ** p) {
    if (!check_params_nonnull(p, 37) || !check_scratch_pair_locked(p, 35)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUdeviceptr d_q        = *static_cast<const CUdeviceptr *>(p[0]);
    const CUdeviceptr d_k        = *static_cast<const CUdeviceptr *>(p[1]);
    const CUdeviceptr d_v        = *static_cast<const CUdeviceptr *>(p[2]);
    const CUdeviceptr d_m        = *static_cast<const CUdeviceptr *>(p[3]);
    const CUdeviceptr d_ws       = *static_cast<const CUdeviceptr *>(p[4]);
    const int32_t     n_q        = *static_cast<const int32_t *>(p[5]);
    const int32_t     n_head     = *static_cast<const int32_t *>(p[6]);
    const int32_t     n_stream   = *static_cast<const int32_t *>(p[7]);
    const int32_t     n_kv       = *static_cast<const int32_t *>(p[8]);
    const int32_t     n_splits   = *static_cast<const int32_t *>(p[9]);
    const int32_t     rk2        = *static_cast<const int32_t *>(p[10]);
    const int32_t     rk3        = *static_cast<const int32_t *>(p[11]);
    const int32_t     rv2        = *static_cast<const int32_t *>(p[12]);
    const int32_t     rv3        = *static_cast<const int32_t *>(p[13]);
    const int32_t     m_ne2      = *static_cast<const int32_t *>(p[14]);
    const int32_t     m_ne3      = *static_cast<const int32_t *>(p[15]);
    const int64_t     q_s1       = *static_cast<const int64_t *>(p[16]);
    const int64_t     q_s2       = *static_cast<const int64_t *>(p[17]);
    const int64_t     q_s3       = *static_cast<const int64_t *>(p[18]);
    const int64_t     k_s1       = *static_cast<const int64_t *>(p[19]);
    const int64_t     k_s2       = *static_cast<const int64_t *>(p[20]);
    const int64_t     k_s3       = *static_cast<const int64_t *>(p[21]);
    const int64_t     v_s1       = *static_cast<const int64_t *>(p[22]);
    const int64_t     v_s2       = *static_cast<const int64_t *>(p[23]);
    const int64_t     v_s3       = *static_cast<const int64_t *>(p[24]);
    const int64_t     m_s1       = *static_cast<const int64_t *>(p[25]);
    const int64_t     m_s2       = *static_cast<const int64_t *>(p[26]);
    const int64_t     m_s3       = *static_cast<const int64_t *>(p[27]);
    const int32_t     has_mask   = *static_cast<const int32_t *>(p[28]);
    const float       eff_scale  = *static_cast<const float *>(p[29]);
    const float       max_bias   = *static_cast<const float *>(p[30]);
    const float       softcap    = *static_cast<const float *>(p[31]);
    const int32_t     nh_log2    = *static_cast<const int32_t *>(p[32]);
    const float       m0_exp     = *static_cast<const float *>(p[33]);
    const float       m1_exp     = *static_cast<const float *>(p[34]);
    if (n_q <= 0 || n_kv <= 0 || n_splits <= 0 || static_cast<int32_t>(gridDimX) != n_splits ||
        static_cast<int32_t>(gridDimY) != n_head || static_cast<int32_t>(gridDimZ) != n_stream) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    const int64_t total_rows = static_cast<int64_t>(n_stream) * n_head * n_q;
    const int64_t m_off      = total_rows * n_splits * head_dim;
    const int64_t l_off      = m_off + total_rows * n_splits;
    const int32_t chunk      = (n_kv + n_splits - 1) / n_splits;

    std::vector<float> qv(static_cast<size_t>(head_dim));
    std::vector<float> acc(static_cast<size_t>(head_dim));

    for (int32_t iq3 = 0; iq3 < n_stream; ++iq3) {
        for (int32_t iq2 = 0; iq2 < n_head; ++iq2) {
            const int64_t ik2 = iq2 / rk2, ik3 = iq3 / rk3;
            const int64_t iv2 = iq2 / rv2, iv3 = iq3 / rv3;
            const int64_t im2 = iq2 % m_ne2, im3 = iq3 % m_ne3;
            const float   slope = max_bias > 0.0f
                                      ? std::exp2(iq2 < nh_log2 ? m0_exp * static_cast<float>(iq2 + 1)
                                                                : m1_exp * static_cast<float>(2 * (iq2 - nh_log2) + 1))
                                      : 1.0f;
            for (int32_t iq1 = 0; iq1 < n_q; ++iq1) {
                for (int32_t d = 0; d < head_dim; ++d) {
                    uint8_t * pq = resolve_elem_locked(d_q, iq3 * q_s3 + iq2 * q_s2 + iq1 * q_s1 + d, sizeof(float));
                    if (pq == nullptr) return CUDA_ERROR_INVALID_VALUE;
                    std::memcpy(&qv[static_cast<size_t>(d)], pq, sizeof(float));
                }
                const int64_t row_id = (static_cast<int64_t>(iq3) * n_head + iq2) * n_q + iq1;
                for (int32_t s = 0; s < n_splits; ++s) {
                    const int32_t kv0 = s * chunk;
                    const int32_t kv1 = std::min(kv0 + chunk, n_kv);
                    float         m_i = -std::numeric_limits<float>::infinity();
                    float         l_i = 0.0f;
                    std::fill(acc.begin(), acc.end(), 0.0f);
                    for (int32_t j = kv0; j < kv1; ++j) {
                        float dot = 0.0f;
                        for (int32_t d = 0; d < head_dim; ++d) {
                            uint8_t * pk = resolve_elem_locked(d_k, ik3 * k_s3 + ik2 * k_s2 + j * k_s1 + d, sizeof(uint16_t));
                            if (pk == nullptr) return CUDA_ERROR_INVALID_VALUE;
                            uint16_t kh = 0;
                            std::memcpy(&kh, pk, sizeof(uint16_t));
                            dot += qv[static_cast<size_t>(d)] * fp16_to_fp32(kh);
                        }
                        float qk = dot * eff_scale;
                        if (softcap != 0.0f) {
                            qk = softcap * std::tanh(qk);
                        }
                        if (has_mask != 0) {
                            uint8_t * pm = resolve_elem_locked(d_m, im3 * m_s3 + im2 * m_s2 + iq1 * m_s1 + j, sizeof(uint16_t));
                            if (pm == nullptr) return CUDA_ERROR_INVALID_VALUE;
                            uint16_t mh = 0;
                            std::memcpy(&mh, pm, sizeof(uint16_t));
                            qk += fp16_to_fp32(mh) * slope;
                        }
                        const float m_new = std::max(m_i, qk);
                        const float alpha = m_i > -std::numeric_limits<float>::infinity() ? std::exp(m_i - m_new) : 0.0f;
                        const float pval  = qk > -std::numeric_limits<float>::infinity() ? std::exp(qk - m_new) : 0.0f;
                        for (int32_t d = 0; d < head_dim; ++d) {
                            uint8_t * pv = resolve_elem_locked(d_v, iv3 * v_s3 + iv2 * v_s2 + j * v_s1 + d, sizeof(uint16_t));
                            if (pv == nullptr) return CUDA_ERROR_INVALID_VALUE;
                            uint16_t vh = 0;
                            std::memcpy(&vh, pv, sizeof(uint16_t));
                            acc[static_cast<size_t>(d)] = acc[static_cast<size_t>(d)] * alpha + pval * fp16_to_fp32(vh);
                        }
                        l_i = l_i * alpha + pval;
                        m_i = m_new;
                    }
                    const int64_t a_off = (row_id * n_splits + s) * head_dim;
                    for (int32_t d = 0; d < head_dim; ++d) {
                        uint8_t * pw = resolve_elem_locked(d_ws, a_off + d, sizeof(float));
                        if (pw == nullptr) return CUDA_ERROR_INVALID_VALUE;
                        std::memcpy(pw, &acc[static_cast<size_t>(d)], sizeof(float));
                    }
                    uint8_t * pwm = resolve_elem_locked(d_ws, m_off + row_id * n_splits + s, sizeof(float));
                    uint8_t * pwl = resolve_elem_locked(d_ws, l_off + row_id * n_splits + s, sizeof(float));
                    if (pwm == nullptr || pwl == nullptr) return CUDA_ERROR_INVALID_VALUE;
                    std::memcpy(pwm, &m_i, sizeof(float));
                    std::memcpy(pwl, &l_i, sizeof(float));
                }
            }
        }
    }
    return CUDA_SUCCESS;
}

CUresult run_flash_attn_combine_locked(int32_t head_dim, unsigned int gridDimX, unsigned int gridDimY,
                                       unsigned int gridDimZ, void ** p) {
    if (!check_params_nonnull(p, 13) || !check_scratch_pair_locked(p, 11)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUdeviceptr d_ws      = *static_cast<const CUdeviceptr *>(p[0]);
    const CUdeviceptr d_sinks   = *static_cast<const CUdeviceptr *>(p[1]);
    const CUdeviceptr d_dst     = *static_cast<const CUdeviceptr *>(p[2]);
    const int32_t     n_q       = *static_cast<const int32_t *>(p[3]);
    const int32_t     n_head    = *static_cast<const int32_t *>(p[4]);
    const int32_t     n_stream  = *static_cast<const int32_t *>(p[5]);
    const int32_t     n_splits  = *static_cast<const int32_t *>(p[6]);
    const int64_t     d_s1      = *static_cast<const int64_t *>(p[7]);
    const int64_t     d_s2      = *static_cast<const int64_t *>(p[8]);
    const int64_t     d_s3      = *static_cast<const int64_t *>(p[9]);
    const int32_t     has_sinks = *static_cast<const int32_t *>(p[10]);
    if (n_q <= 0 || n_head <= 0 || n_stream <= 0 || n_splits <= 0 ||
        static_cast<int32_t>(gridDimX) != n_q || static_cast<int32_t>(gridDimY) != n_head ||
        static_cast<int32_t>(gridDimZ) != n_stream) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    const int64_t total_rows = static_cast<int64_t>(n_stream) * n_head * n_q;
    const int64_t m_off      = total_rows * n_splits * head_dim;
    const int64_t l_off      = m_off + total_rows * n_splits;
    std::vector<float> ms(static_cast<size_t>(n_splits));
    std::vector<float> ls(static_cast<size_t>(n_splits));
    std::vector<float> acc(static_cast<size_t>(head_dim));

    for (int32_t iq3 = 0; iq3 < n_stream; ++iq3) {
        for (int32_t iq2 = 0; iq2 < n_head; ++iq2) {
            float sink_v = -std::numeric_limits<float>::infinity();
            if (has_sinks != 0) {
                uint8_t * ps = resolve_elem_locked(d_sinks, iq2, sizeof(float));
                if (ps == nullptr) return CUDA_ERROR_INVALID_VALUE;
                std::memcpy(&sink_v, ps, sizeof(float));
            }
            for (int32_t iq1 = 0; iq1 < n_q; ++iq1) {
                const int64_t row_id = (static_cast<int64_t>(iq3) * n_head + iq2) * n_q + iq1;
                float         m_max  = sink_v;
                for (int32_t s = 0; s < n_splits; ++s) {
                    uint8_t * pm = resolve_elem_locked(d_ws, m_off + row_id * n_splits + s, sizeof(float));
                    uint8_t * pl = resolve_elem_locked(d_ws, l_off + row_id * n_splits + s, sizeof(float));
                    if (pm == nullptr || pl == nullptr) return CUDA_ERROR_INVALID_VALUE;
                    std::memcpy(&ms[static_cast<size_t>(s)], pm, sizeof(float));
                    std::memcpy(&ls[static_cast<size_t>(s)], pl, sizeof(float));
                    m_max = std::max(m_max, ms[static_cast<size_t>(s)]);
                }
                std::fill(acc.begin(), acc.end(), 0.0f);
                float l_tot = (has_sinks != 0 && sink_v > -std::numeric_limits<float>::infinity())
                                  ? std::exp(sink_v - m_max)
                                  : 0.0f;
                for (int32_t s = 0; s < n_splits; ++s) {
                    const float w = ms[static_cast<size_t>(s)] > -std::numeric_limits<float>::infinity()
                                        ? std::exp(ms[static_cast<size_t>(s)] - m_max)
                                        : 0.0f;
                    l_tot += ls[static_cast<size_t>(s)] * w;
                    if (w != 0.0f) {
                        const int64_t a_off = (row_id * n_splits + s) * head_dim;
                        for (int32_t d = 0; d < head_dim; ++d) {
                            uint8_t * pa = resolve_elem_locked(d_ws, a_off + d, sizeof(float));
                            if (pa == nullptr) return CUDA_ERROR_INVALID_VALUE;
                            float av = 0.0f;
                            std::memcpy(&av, pa, sizeof(float));
                            acc[static_cast<size_t>(d)] += av * w;
                        }
                    }
                }
                const float inv_l = l_tot > 0.0f ? (1.0f / l_tot) : 0.0f;
                for (int32_t d = 0; d < head_dim; ++d) {
                    uint8_t * pd = resolve_elem_locked(d_dst, iq3 * d_s3 + iq1 * d_s2 + iq2 * d_s1 + d, sizeof(float));
                    if (pd == nullptr) return CUDA_ERROR_INVALID_VALUE;
                    const float out = acc[static_cast<size_t>(d)] * inv_l;
                    std::memcpy(pd, &out, sizeof(float));
                }
            }
        }
    }
    return CUDA_SUCCESS;
}

CUresult run_flash_attn_ext_locked(int32_t head_dim, unsigned int gridDimY, unsigned int gridDimZ, void ** p) {
    if (!check_params_nonnull(p, 39) || !check_scratch_pair_locked(p, 37)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUdeviceptr d_q        = *static_cast<const CUdeviceptr *>(p[0]);
    const CUdeviceptr d_k        = *static_cast<const CUdeviceptr *>(p[1]);
    const CUdeviceptr d_v        = *static_cast<const CUdeviceptr *>(p[2]);
    const CUdeviceptr d_mask     = *static_cast<const CUdeviceptr *>(p[3]);
    const CUdeviceptr d_sinks    = *static_cast<const CUdeviceptr *>(p[4]);
    const CUdeviceptr d_dst      = *static_cast<const CUdeviceptr *>(p[5]);
    const int32_t     n_q        = *static_cast<const int32_t *>(p[6]);
    const int32_t     n_kv       = *static_cast<const int32_t *>(p[7]);
    const int32_t     rk2        = *static_cast<const int32_t *>(p[8]);
    const int32_t     rk3        = *static_cast<const int32_t *>(p[9]);
    const int32_t     rv2        = *static_cast<const int32_t *>(p[10]);
    const int32_t     rv3        = *static_cast<const int32_t *>(p[11]);
    const int32_t     mask_ne2   = *static_cast<const int32_t *>(p[12]);
    const int32_t     mask_ne3   = *static_cast<const int32_t *>(p[13]);
    const int64_t     q_s1       = *static_cast<const int64_t *>(p[14]);
    const int64_t     q_s2       = *static_cast<const int64_t *>(p[15]);
    const int64_t     q_s3       = *static_cast<const int64_t *>(p[16]);
    const int64_t     k_s1       = *static_cast<const int64_t *>(p[17]);
    const int64_t     k_s2       = *static_cast<const int64_t *>(p[18]);
    const int64_t     k_s3       = *static_cast<const int64_t *>(p[19]);
    const int64_t     v_s1       = *static_cast<const int64_t *>(p[20]);
    const int64_t     v_s2       = *static_cast<const int64_t *>(p[21]);
    const int64_t     v_s3       = *static_cast<const int64_t *>(p[22]);
    const int64_t     m_s1       = *static_cast<const int64_t *>(p[23]);
    const int64_t     m_s2       = *static_cast<const int64_t *>(p[24]);
    const int64_t     m_s3       = *static_cast<const int64_t *>(p[25]);
    const int64_t     d_s1       = *static_cast<const int64_t *>(p[26]);
    const int64_t     d_s2       = *static_cast<const int64_t *>(p[27]);
    const int64_t     d_s3       = *static_cast<const int64_t *>(p[28]);
    const int32_t     has_mask   = *static_cast<const int32_t *>(p[29]);
    const int32_t     has_sinks  = *static_cast<const int32_t *>(p[30]);
    const float       eff_scale  = *static_cast<const float *>(p[31]);
    const float       max_bias   = *static_cast<const float *>(p[32]);
    const float       softcap    = *static_cast<const float *>(p[33]);
    const int32_t     nh_log2    = *static_cast<const int32_t *>(p[34]);
    const float       m0_exp     = *static_cast<const float *>(p[35]);
    const float       m1_exp     = *static_cast<const float *>(p[36]);
    if (n_q <= 0 || n_kv <= 0 || rk2 <= 0 || rk3 <= 0 || rv2 <= 0 || rv3 <= 0 || mask_ne2 <= 0 || mask_ne3 <= 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    std::vector<float> q_row(static_cast<size_t>(head_dim));
    std::vector<float> acc(static_cast<size_t>(head_dim));
    std::vector<float> scores(static_cast<size_t>(n_kv));

    for (uint32_t iq3 = 0; iq3 < gridDimZ; ++iq3) {
        const int64_t ik3 = static_cast<int64_t>(iq3) / rk3;
        const int64_t iv3 = static_cast<int64_t>(iq3) / rv3;
        const int64_t im3 = static_cast<int64_t>(iq3) % mask_ne3;
        for (uint32_t iq2 = 0; iq2 < gridDimY; ++iq2) {
            const int64_t ik2 = static_cast<int64_t>(iq2) / rk2;
            const int64_t iv2 = static_cast<int64_t>(iq2) / rv2;
            const int64_t im2 = static_cast<int64_t>(iq2) % mask_ne2;

            const float alibi_exp = static_cast<int32_t>(iq2) < nh_log2
                                        ? m0_exp * static_cast<float>(iq2 + 1)
                                        : m1_exp * static_cast<float>(2 * (static_cast<int32_t>(iq2) - nh_log2) + 1);
            const float slope = max_bias > 0.0f ? std::exp2(alibi_exp) : 1.0f;

            float sink_val = -INFINITY;
            if (has_sinks != 0) {
                uint8_t * ps = resolve_elem_locked(d_sinks, static_cast<int64_t>(iq2), sizeof(float));
                if (ps == nullptr) return CUDA_ERROR_INVALID_VALUE;
                std::memcpy(&sink_val, ps, sizeof(float));
            }

            for (int32_t iq1 = 0; iq1 < n_q; ++iq1) {
                const int64_t q_off = iq3 * q_s3 + iq2 * q_s2 + iq1 * q_s1;
                for (int32_t d = 0; d < head_dim; ++d) {
                    uint8_t * pq = resolve_elem_locked(d_q, q_off + d, sizeof(float));
                    if (pq == nullptr) return CUDA_ERROR_INVALID_VALUE;
                    std::memcpy(&q_row[static_cast<size_t>(d)], pq, sizeof(float));
                }

                float row_max = -INFINITY;
                for (int32_t kv = 0; kv < n_kv; ++kv) {
                    float mv = 0.0f;
                    if (has_mask != 0) {
                        uint8_t * pm = resolve_elem_locked(d_mask, im3 * m_s3 + im2 * m_s2 + iq1 * m_s1 + kv,
                                                           sizeof(uint16_t));
                        if (pm == nullptr) return CUDA_ERROR_INVALID_VALUE;
                        uint16_t mh = 0;
                        std::memcpy(&mh, pm, sizeof(uint16_t));
                        mv = fp16_to_fp32(mh) * slope;
                    }
                    if (std::isinf(mv) && mv < 0.0f) {
                        scores[static_cast<size_t>(kv)] = -INFINITY;
                        continue;
                    }
                    const int64_t k_off = ik3 * k_s3 + ik2 * k_s2 + kv * k_s1;
                    double        dot   = 0.0;
                    for (int32_t d = 0; d < head_dim; ++d) {
                        uint8_t * pk = resolve_elem_locked(d_k, k_off + d, sizeof(uint16_t));
                        if (pk == nullptr) return CUDA_ERROR_INVALID_VALUE;
                        uint16_t kh = 0;
                        std::memcpy(&kh, pk, sizeof(uint16_t));
                        dot += static_cast<double>(q_row[static_cast<size_t>(d)]) *
                               static_cast<double>(fp16_to_fp32(kh));
                    }
                    float s = static_cast<float>(dot) * eff_scale;
                    if (softcap != 0.0f) {
                        s = softcap * std::tanh(s);
                    }
                    s += mv;
                    scores[static_cast<size_t>(kv)] = s;
                    if (s > row_max) row_max = s;
                }
                if (has_sinks != 0 && sink_val > row_max) {
                    row_max = sink_val;
                }

                std::fill(acc.begin(), acc.end(), 0.0f);
                double sum = 0.0;
                for (int32_t kv = 0; kv < n_kv; ++kv) {
                    const float s = scores[static_cast<size_t>(kv)];
                    if (std::isinf(s) && s < 0.0f) {
                        continue;
                    }
                    const float w = std::exp(s - row_max);
                    sum += static_cast<double>(w);
                    const int64_t v_off = iv3 * v_s3 + iv2 * v_s2 + kv * v_s1;
                    for (int32_t d = 0; d < head_dim; ++d) {
                        uint8_t * pv = resolve_elem_locked(d_v, v_off + d, sizeof(uint16_t));
                        if (pv == nullptr) return CUDA_ERROR_INVALID_VALUE;
                        uint16_t vh = 0;
                        std::memcpy(&vh, pv, sizeof(uint16_t));
                        acc[static_cast<size_t>(d)] += w * fp16_to_fp32(vh);
                    }
                }
                if (has_sinks != 0 && !(std::isinf(sink_val) && sink_val < 0.0f)) {
                    sum += static_cast<double>(std::exp(sink_val - row_max));
                }
                const float   inv_s = sum > 0.0 ? static_cast<float>(1.0 / sum) : 0.0f;
                const int64_t d_off = iq3 * d_s3 + iq1 * d_s2 + iq2 * d_s1;
                for (int32_t d = 0; d < head_dim; ++d) {
                    uint8_t * pd = resolve_elem_locked(d_dst, d_off + d, sizeof(float));
                    if (pd == nullptr) return CUDA_ERROR_INVALID_VALUE;
                    const float out = acc[static_cast<size_t>(d)] * inv_s;
                    std::memcpy(pd, &out, sizeof(float));
                }
            }
        }
    }
    return CUDA_SUCCESS;
}

enum class mock_unary_kind { silu, sigmoid, softplus };

CUresult run_unary_f32_locked(mock_unary_kind kind, unsigned int gridDimX, void ** p) {
    if (!check_params_nonnull(p, 14) || !check_scratch_pair_locked(p, 12)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUdeviceptr d_s0  = *static_cast<const CUdeviceptr *>(p[0]);
    const CUdeviceptr d_dst = *static_cast<const CUdeviceptr *>(p[1]);
    const int32_t     ne0   = *static_cast<const int32_t *>(p[2]);
    const int32_t     ne1   = *static_cast<const int32_t *>(p[3]);
    const int32_t     ne2   = *static_cast<const int32_t *>(p[4]);
    const int64_t     s0_s0 = *static_cast<const int64_t *>(p[5]);
    const int64_t     s0_s1 = *static_cast<const int64_t *>(p[6]);
    const int64_t     s0_s2 = *static_cast<const int64_t *>(p[7]);
    const int64_t     s0_s3 = *static_cast<const int64_t *>(p[8]);
    const int64_t     d_s1  = *static_cast<const int64_t *>(p[9]);
    const int64_t     d_s2  = *static_cast<const int64_t *>(p[10]);
    const int64_t     d_s3  = *static_cast<const int64_t *>(p[11]);
    if (ne0 <= 0 || ne1 <= 0 || ne2 <= 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    for (uint32_t r = 0; r < gridDimX; ++r) {
        const int64_t i1    = static_cast<int64_t>(r) % ne1;
        const int64_t t     = static_cast<int64_t>(r) / ne1;
        const int64_t i2    = t % ne2;
        const int64_t i3    = t / ne2;
        const int64_t s_row = i3 * s0_s3 + i2 * s0_s2 + i1 * s0_s1;
        const int64_t d_row = i3 * d_s3 + i2 * d_s2 + i1 * d_s1;
        for (int32_t c = 0; c < ne0; ++c) {
            uint8_t * px = resolve_elem_locked(d_s0, s_row + static_cast<int64_t>(c) * s0_s0, sizeof(float));
            uint8_t * pd = resolve_elem_locked(d_dst, d_row + c, sizeof(float));
            if (px == nullptr || pd == nullptr) return CUDA_ERROR_INVALID_VALUE;
            float x = 0.0f;
            std::memcpy(&x, px, sizeof(float));
            float y = x;
            if (kind == mock_unary_kind::silu) {
                y = x / (1.0f + std::exp(-x));
            } else if (kind == mock_unary_kind::sigmoid) {
                y = 1.0f / (1.0f + std::exp(-x));
            } else {
                y = x > 20.0f ? x : std::log1p(std::exp(x));
            }
            std::memcpy(pd, &y, sizeof(float));
        }
    }
    return CUDA_SUCCESS;
}

CUresult run_concat_locked(bool is_f16, unsigned int gridDimX, void ** p) {
    if (!check_params_nonnull(p, 24) || !check_scratch_pair_locked(p, 22)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUdeviceptr d_s0    = *static_cast<const CUdeviceptr *>(p[0]);
    const CUdeviceptr d_s1    = *static_cast<const CUdeviceptr *>(p[1]);
    const CUdeviceptr d_dst   = *static_cast<const CUdeviceptr *>(p[2]);
    const int32_t     ne0     = *static_cast<const int32_t *>(p[3]);
    const int32_t     ne1     = *static_cast<const int32_t *>(p[4]);
    const int32_t     ne2     = *static_cast<const int32_t *>(p[5]);
    const int32_t     s0_ne0  = *static_cast<const int32_t *>(p[6]);
    const int32_t     s0_ne1  = *static_cast<const int32_t *>(p[7]);
    const int32_t     s0_ne2  = *static_cast<const int32_t *>(p[8]);
    const int32_t     s0_ne3  = *static_cast<const int32_t *>(p[9]);
    const int64_t     s0_s0   = *static_cast<const int64_t *>(p[10]);
    const int64_t     s0_s1   = *static_cast<const int64_t *>(p[11]);
    const int64_t     s0_s2   = *static_cast<const int64_t *>(p[12]);
    const int64_t     s0_s3   = *static_cast<const int64_t *>(p[13]);
    const int64_t     s1_s0   = *static_cast<const int64_t *>(p[14]);
    const int64_t     s1_s1   = *static_cast<const int64_t *>(p[15]);
    const int64_t     s1_s2   = *static_cast<const int64_t *>(p[16]);
    const int64_t     s1_s3   = *static_cast<const int64_t *>(p[17]);
    const int64_t     d_s1_st = *static_cast<const int64_t *>(p[18]);
    const int64_t     d_s2_st = *static_cast<const int64_t *>(p[19]);
    const int64_t     d_s3_st = *static_cast<const int64_t *>(p[20]);
    const int32_t     dim     = *static_cast<const int32_t *>(p[21]);
    if (ne0 <= 0 || ne1 <= 0 || ne2 <= 0 || dim < 0 || dim > 3) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const size_t es = is_f16 ? sizeof(uint16_t) : sizeof(float);
    for (uint32_t r = 0; r < gridDimX; ++r) {
        const int64_t i1    = static_cast<int64_t>(r) % ne1;
        const int64_t t     = static_cast<int64_t>(r) / ne1;
        const int64_t i2    = t % ne2;
        const int64_t i3    = t / ne2;
        const int64_t d_row = i3 * d_s3_st + i2 * d_s2_st + i1 * d_s1_st;
        for (int32_t i0 = 0; i0 < ne0; ++i0) {
            const bool use_s1 = (dim == 0 && i0 >= s0_ne0) || (dim == 1 && i1 >= s0_ne1) ||
                                (dim == 2 && i2 >= s0_ne2) || (dim == 3 && i3 >= s0_ne3);
            uint8_t * ps = nullptr;
            if (!use_s1) {
                ps = resolve_elem_locked(d_s0, i3 * s0_s3 + i2 * s0_s2 + i1 * s0_s1 + static_cast<int64_t>(i0) * s0_s0, es);
            } else {
                const int64_t j0 = dim == 0 ? (i0 - s0_ne0) : i0;
                const int64_t j1 = dim == 1 ? (i1 - s0_ne1) : i1;
                const int64_t j2 = dim == 2 ? (i2 - s0_ne2) : i2;
                const int64_t j3 = dim == 3 ? (i3 - s0_ne3) : i3;
                ps = resolve_elem_locked(d_s1, j3 * s1_s3 + j2 * s1_s2 + j1 * s1_s1 + j0 * s1_s0, es);
            }
            uint8_t * pd = resolve_elem_locked(d_dst, d_row + i0, es);
            if (ps == nullptr || pd == nullptr) return CUDA_ERROR_INVALID_VALUE;
            std::memcpy(pd, ps, es);
        }
    }
    return CUDA_SUCCESS;
}

CUresult run_ssm_conv_f32_locked(unsigned int gridDimX, void ** p) {
    if (!check_params_nonnull(p, 13) || !check_scratch_pair_locked(p, 11)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUdeviceptr d_s0    = *static_cast<const CUdeviceptr *>(p[0]);
    const CUdeviceptr d_s1    = *static_cast<const CUdeviceptr *>(p[1]);
    const CUdeviceptr d_dst   = *static_cast<const CUdeviceptr *>(p[2]);
    const int32_t     d_inner = *static_cast<const int32_t *>(p[3]);
    const int32_t     n_t     = *static_cast<const int32_t *>(p[4]);
    const int32_t     d_conv  = *static_cast<const int32_t *>(p[5]);
    const int64_t     s0_s1   = *static_cast<const int64_t *>(p[6]);
    const int64_t     s0_s2   = *static_cast<const int64_t *>(p[7]);
    const int64_t     s1_s1   = *static_cast<const int64_t *>(p[8]);
    const int64_t     d_s1_st = *static_cast<const int64_t *>(p[9]);
    const int64_t     d_s2_st = *static_cast<const int64_t *>(p[10]);
    if (d_inner <= 0 || n_t <= 0 || d_conv <= 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    for (uint32_t r = 0; r < gridDimX; ++r) {
        const int64_t i2    = static_cast<int64_t>(r) % n_t;
        const int64_t i3    = static_cast<int64_t>(r) / n_t;
        const int64_t d_row = i3 * d_s2_st + i2 * d_s1_st;
        for (int32_t i1 = 0; i1 < d_inner; ++i1) {
            float sum = 0.0f;
            for (int32_t k = 0; k < d_conv; ++k) {
                uint8_t * ps = resolve_elem_locked(d_s0, i3 * s0_s2 + static_cast<int64_t>(i1) * s0_s1 + i2 + k, sizeof(float));
                uint8_t * pc = resolve_elem_locked(d_s1, static_cast<int64_t>(i1) * s1_s1 + k, sizeof(float));
                if (ps == nullptr || pc == nullptr) return CUDA_ERROR_INVALID_VALUE;
                float vs = 0.0f, vc = 0.0f;
                std::memcpy(&vs, ps, sizeof(float));
                std::memcpy(&vc, pc, sizeof(float));
                sum += vs * vc;
            }
            uint8_t * pd = resolve_elem_locked(d_dst, d_row + i1, sizeof(float));
            if (pd == nullptr) return CUDA_ERROR_INVALID_VALUE;
            std::memcpy(pd, &sum, sizeof(float));
        }
    }
    return CUDA_SUCCESS;
}

CUresult run_gated_delta_net_f32_locked(unsigned int gridDimY, unsigned int gridDimZ, void ** p) {
    if (!check_params_nonnull(p, 52) || !check_scratch_pair_locked(p, 50)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUdeviceptr d_q        = *static_cast<const CUdeviceptr *>(p[0]);
    const CUdeviceptr d_k        = *static_cast<const CUdeviceptr *>(p[1]);
    const CUdeviceptr d_v        = *static_cast<const CUdeviceptr *>(p[2]);
    const CUdeviceptr d_g        = *static_cast<const CUdeviceptr *>(p[3]);
    const CUdeviceptr d_beta     = *static_cast<const CUdeviceptr *>(p[4]);
    const CUdeviceptr d_state    = *static_cast<const CUdeviceptr *>(p[5]);
    const CUdeviceptr d_pk       = *static_cast<const CUdeviceptr *>(p[6]);
    const CUdeviceptr d_pv       = *static_cast<const CUdeviceptr *>(p[7]);
    const CUdeviceptr d_pgb      = *static_cast<const CUdeviceptr *>(p[8]);
    const CUdeviceptr d_nrep     = *static_cast<const CUdeviceptr *>(p[9]);
    const CUdeviceptr d_dst      = *static_cast<const CUdeviceptr *>(p[10]);
    const int32_t     s_v        = *static_cast<const int32_t *>(p[11]);
    const int32_t     h_v        = *static_cast<const int32_t *>(p[12]);
    const int32_t     n_tokens   = *static_cast<const int32_t *>(p[13]);
    const int32_t     n_seqs     = *static_cast<const int32_t *>(p[14]);
    const int32_t     neq1       = *static_cast<const int32_t *>(p[15]);
    const int32_t     nek1       = *static_cast<const int32_t *>(p[16]);
    const int32_t     rq3        = *static_cast<const int32_t *>(p[17]);
    const int32_t     rk3        = *static_cast<const int32_t *>(p[18]);
    const int64_t     q_s1       = *static_cast<const int64_t *>(p[19]);
    const int64_t     q_s2       = *static_cast<const int64_t *>(p[20]);
    const int64_t     q_s3       = *static_cast<const int64_t *>(p[21]);
    const int64_t     k_s1       = *static_cast<const int64_t *>(p[22]);
    const int64_t     k_s2       = *static_cast<const int64_t *>(p[23]);
    const int64_t     k_s3       = *static_cast<const int64_t *>(p[24]);
    const int64_t     v_s1       = *static_cast<const int64_t *>(p[25]);
    const int64_t     v_s2       = *static_cast<const int64_t *>(p[26]);
    const int64_t     v_s3       = *static_cast<const int64_t *>(p[27]);
    const int64_t     g_s1       = *static_cast<const int64_t *>(p[28]);
    const int64_t     g_s2       = *static_cast<const int64_t *>(p[29]);
    const int64_t     g_s3       = *static_cast<const int64_t *>(p[30]);
    const int64_t     b_s1       = *static_cast<const int64_t *>(p[31]);
    const int64_t     b_s2       = *static_cast<const int64_t *>(p[32]);
    const int64_t     b_s3       = *static_cast<const int64_t *>(p[33]);
    const int64_t     state_s3   = *static_cast<const int64_t *>(p[34]);
    const int64_t     pk_s1      = *static_cast<const int64_t *>(p[35]);
    const int64_t     pk_s2      = *static_cast<const int64_t *>(p[36]);
    const int64_t     pk_s3      = *static_cast<const int64_t *>(p[37]);
    const int64_t     pv_s1      = *static_cast<const int64_t *>(p[38]);
    const int64_t     pv_s2      = *static_cast<const int64_t *>(p[39]);
    const int64_t     pv_s3      = *static_cast<const int64_t *>(p[40]);
    const int64_t     pgb_s1     = *static_cast<const int64_t *>(p[41]);
    const int64_t     pgb_s2     = *static_cast<const int64_t *>(p[42]);
    const int64_t     pgb_s3     = *static_cast<const int64_t *>(p[43]);
    const int32_t     has_replay = *static_cast<const int32_t *>(p[44]);
    const int32_t     kda        = *static_cast<const int32_t *>(p[45]);
    const int32_t     k_snaps    = *static_cast<const int32_t *>(p[46]);
    const int32_t     n_pend     = *static_cast<const int32_t *>(p[47]);
    const int32_t     keep       = *static_cast<const int32_t *>(p[48]);
    const float       scale      = *static_cast<const float *>(p[49]);

    if (s_v <= 0 || s_v > 128 || h_v <= 0 || n_tokens <= 0 || n_seqs <= 0 || neq1 <= 0 || nek1 <= 0 ||
        rq3 <= 0 || rk3 <= 0 || k_snaps < 1 ||
        gridDimY != static_cast<unsigned int>(h_v) || gridDimZ != static_cast<unsigned int>(n_seqs)) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    auto read_f32 = [&](CUdeviceptr base, int64_t idx, float * out) -> bool {
        uint8_t * ptr = resolve_elem_locked(base, idx, sizeof(float));
        if (ptr == nullptr) return false;
        std::memcpy(out, ptr, sizeof(float));
        return true;
    };
    auto write_f32 = [&](CUdeviceptr base, int64_t idx, float v) -> bool {
        uint8_t * ptr = resolve_elem_locked(base, idx, sizeof(float));
        if (ptr == nullptr) return false;
        std::memcpy(ptr, &v, sizeof(float));
        return true;
    };

    const int64_t sv64                = s_v;
    const int64_t hv64                = h_v;
    const int64_t nt64                = n_tokens;
    const int64_t ns64                = n_seqs;
    const int64_t attn_score_elems    = sv64 * hv64 * nt64 * ns64;
    const int64_t state_size_per_snap = sv64 * sv64 * hv64 * ns64;

    std::vector<float> M(static_cast<size_t>(s_v * s_v), 0.0f);
    std::vector<float> k_vec(static_cast<size_t>(s_v), 0.0f);
    std::vector<float> q_vec(static_cast<size_t>(s_v), 0.0f);
    std::vector<float> v_vec(static_cast<size_t>(s_v), 0.0f);
    std::vector<float> g_exp(static_cast<size_t>(s_v), 0.0f);

    for (int64_t iv3 = 0; iv3 < ns64; ++iv3) {
        const int64_t iq3 = iv3 / rq3;
        const int64_t ik3 = iv3 / rk3;
        int32_t       n_r = 0;
        if (has_replay != 0) {
            uint8_t * pnr = resolve_elem_locked(d_nrep, iv3, sizeof(int32_t));
            if (pnr == nullptr) return CUDA_ERROR_INVALID_VALUE;
            std::memcpy(&n_r, pnr, sizeof(int32_t));
            if (n_r < 0 || n_r > n_pend) return CUDA_ERROR_INVALID_VALUE;
        }
        for (int64_t iv1 = 0; iv1 < hv64; ++iv1) {
            const int64_t iq1       = iv1 % neq1;
            const int64_t ik1       = iv1 % nek1;
            const int64_t s_in_off  = iv3 * state_s3 + iv1 * sv64 * sv64;
            const int64_t s_out_off = attn_score_elems + (iv3 * hv64 + iv1) * sv64 * sv64;

            for (int64_t j = 0; j < sv64; ++j) {
                for (int64_t i = 0; i < sv64; ++i) {
                    if (!read_f32(d_state, s_in_off + j * sv64 + i, &M[static_cast<size_t>(j * sv64 + i)])) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                }
            }

            auto store_state_slot = [&](int64_t slot) -> bool {
                const int64_t base = s_out_off + slot * state_size_per_snap;
                for (int64_t j = 0; j < sv64; ++j) {
                    for (int64_t i = 0; i < sv64; ++i) {
                        if (!write_f32(d_dst, base + j * sv64 + i, M[static_cast<size_t>(j * sv64 + i)])) {
                            return false;
                        }
                    }
                }
                return true;
            };

            if (has_replay != 0) {
                const int64_t pk_base  = iv3 * pk_s3 + ik1 * pk_s1;
                const int64_t pv_base  = iv3 * pv_s3 + iv1 * pv_s1;
                const int64_t pgb_base = iv3 * pgb_s3 + iv1 * pgb_s1;
                for (int32_t t = 0; t < n_r; ++t) {
                    for (int64_t i = 0; i < sv64; ++i) {
                        if (!read_f32(d_pk, pk_base + t * pk_s2 + i, &k_vec[static_cast<size_t>(i)])) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                    }
                    for (int64_t j = 0; j < sv64; ++j) {
                        if (!read_f32(d_pv, pv_base + t * pv_s2 + j, &v_vec[static_cast<size_t>(j)])) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                    }
                    float beta_val = 0.0f;
                    if (!read_f32(d_pgb, pgb_base + (n_pend + t) * pgb_s2, &beta_val)) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                    if (kda != 0) {
                        for (int64_t i = 0; i < sv64; ++i) {
                            float gv = 0.0f;
                            if (!read_f32(d_pgb, pgb_base + t * pgb_s2 + i, &gv)) return CUDA_ERROR_INVALID_VALUE;
                            g_exp[static_cast<size_t>(i)] = std::exp(gv);
                        }
                        for (int64_t j = 0; j < sv64; ++j) {
                            for (int64_t i = 0; i < sv64; ++i) {
                                M[static_cast<size_t>(j * sv64 + i)] *= g_exp[static_cast<size_t>(i)];
                            }
                        }
                    } else {
                        float gv = 0.0f;
                        if (!read_f32(d_pgb, pgb_base + t * pgb_s2, &gv)) return CUDA_ERROR_INVALID_VALUE;
                        const float gs = std::exp(gv);
                        for (float & mv : M) mv *= gs;
                    }
                    for (int64_t j = 0; j < sv64; ++j) {
                        float pred = 0.0f;
                        for (int64_t i = 0; i < sv64; ++i) {
                            pred += M[static_cast<size_t>(j * sv64 + i)] * k_vec[static_cast<size_t>(i)];
                        }
                        const float delta = (v_vec[static_cast<size_t>(j)] - pred) * beta_val;
                        for (int64_t i = 0; i < sv64; ++i) {
                            M[static_cast<size_t>(j * sv64 + i)] += delta * k_vec[static_cast<size_t>(i)];
                        }
                    }
                }
                if (keep != 0 && !store_state_slot(0)) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
            }

            const int64_t q_base    = iq3 * q_s3 + iq1 * q_s1;
            const int64_t k_base    = ik3 * k_s3 + ik1 * k_s1;
            const int64_t v_base    = iv3 * v_s3 + iv1 * v_s1;
            const int64_t g_base    = iv3 * g_s3 + iv1 * g_s1;
            const int64_t b_base    = iv3 * b_s3 + iv1 * b_s1;
            const int64_t attn_base = (iv3 * nt64 * hv64 + iv1) * sv64;

            for (int64_t t = 0; t < nt64; ++t) {
                for (int64_t i = 0; i < sv64; ++i) {
                    if (!read_f32(d_q, q_base + t * q_s2 + i, &q_vec[static_cast<size_t>(i)]) ||
                        !read_f32(d_k, k_base + t * k_s2 + i, &k_vec[static_cast<size_t>(i)])) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                }
                for (int64_t j = 0; j < sv64; ++j) {
                    if (!read_f32(d_v, v_base + t * v_s2 + j, &v_vec[static_cast<size_t>(j)])) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                }
                float beta_val = 0.0f;
                if (!read_f32(d_beta, b_base + t * b_s2, &beta_val)) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
                if (kda != 0) {
                    for (int64_t i = 0; i < sv64; ++i) {
                        float gv = 0.0f;
                        if (!read_f32(d_g, g_base + t * g_s2 + i, &gv)) return CUDA_ERROR_INVALID_VALUE;
                        g_exp[static_cast<size_t>(i)] = std::exp(gv);
                    }
                    for (int64_t j = 0; j < sv64; ++j) {
                        for (int64_t i = 0; i < sv64; ++i) {
                            M[static_cast<size_t>(j * sv64 + i)] *= g_exp[static_cast<size_t>(i)];
                        }
                    }
                } else {
                    float gv = 0.0f;
                    if (!read_f32(d_g, g_base + t * g_s2, &gv)) return CUDA_ERROR_INVALID_VALUE;
                    const float gs = std::exp(gv);
                    for (float & mv : M) mv *= gs;
                }
                for (int64_t j = 0; j < sv64; ++j) {
                    float pred = 0.0f;
                    for (int64_t i = 0; i < sv64; ++i) {
                        pred += M[static_cast<size_t>(j * sv64 + i)] * k_vec[static_cast<size_t>(i)];
                    }
                    const float delta = (v_vec[static_cast<size_t>(j)] - pred) * beta_val;
                    float       out_j = 0.0f;
                    for (int64_t i = 0; i < sv64; ++i) {
                        M[static_cast<size_t>(j * sv64 + i)] += delta * k_vec[static_cast<size_t>(i)];
                        out_j += M[static_cast<size_t>(j * sv64 + i)] * q_vec[static_cast<size_t>(i)];
                    }
                    if (!write_f32(d_dst, attn_base + t * (sv64 * hv64) + j, out_j * scale)) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                }
                if (k_snaps > 1) {
                    const int64_t target_slot = nt64 - 1 - t;
                    if (target_slot >= 0 && target_slot < k_snaps) {
                        if (!store_state_slot(target_slot)) return CUDA_ERROR_INVALID_VALUE;
                    }
                }
            }
            if (k_snaps == 1 && keep == 0) {
                if (!store_state_slot(0)) return CUDA_ERROR_INVALID_VALUE;
            }
        }
    }
    return CUDA_SUCCESS;
}

cublasStatus_t run_mock_gemm_single_locked(
    cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, float alpha, float beta,
    CUdeviceptr dA, cudaDataType_t Atype, int lda,
    CUdeviceptr dB, cudaDataType_t Btype, int ldb,
    CUdeviceptr dC, cudaDataType_t Ctype, int ldc) {
    if (transa != CUBLAS_OP_T || transb != CUBLAS_OP_N || Ctype != CUDA_R_32F) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    auto load_mat = [&](CUdeviceptr base, cudaDataType_t dt, int64_t idx, float * out) -> bool {
        if (dt == CUDA_R_32F) {
            uint8_t * ptr = resolve_elem_locked(base, idx, sizeof(float));
            if (ptr == nullptr) return false;
            std::memcpy(out, ptr, sizeof(float));
            return true;
        }
        if (dt == CUDA_R_16F) {
            uint8_t * ptr = resolve_elem_locked(base, idx, sizeof(uint16_t));
            if (ptr == nullptr) return false;
            uint16_t h = 0;
            std::memcpy(&h, ptr, sizeof(uint16_t));
            *out = fp16_to_fp32(h);
            return true;
        }
        if (dt == CUDA_R_16BF) {
            uint8_t * ptr = resolve_elem_locked(base, idx, sizeof(uint16_t));
            if (ptr == nullptr) return false;
            uint16_t b = 0;
            std::memcpy(&b, ptr, sizeof(uint16_t));
            const uint32_t bits = static_cast<uint32_t>(b) << 16;
            std::memcpy(out, &bits, sizeof(float));
            return true;
        }
        return false;
    };

    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            double acc = 0.0;
            for (int p = 0; p < k; ++p) {
                float va = 0.0f, vb = 0.0f;
                if (!load_mat(dA, Atype, static_cast<int64_t>(i) * lda + p, &va) ||
                    !load_mat(dB, Btype, static_cast<int64_t>(j) * ldb + p, &vb)) {
                    return CUBLAS_STATUS_INVALID_VALUE;
                }
                acc += static_cast<double>(va) * static_cast<double>(vb);
            }
            uint8_t * pc = resolve_elem_locked(dC, static_cast<int64_t>(j) * ldc + i, sizeof(float));
            if (pc == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
            float prev = 0.0f;
            if (beta != 0.0f) {
                std::memcpy(&prev, pc, sizeof(float));
            }
            const float out = alpha * static_cast<float>(acc) + beta * prev;
            std::memcpy(pc, &out, sizeof(float));
        }
    }
    return CUBLAS_STATUS_SUCCESS;
}

}  // namespace

extern "C" {

CUresult cuInit(unsigned int) {
    return CUDA_SUCCESS;
}

CUresult cuDriverGetVersion(int * driverVersion) {
    if (driverVersion == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *driverVersion = 10020;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetCount(int * count) {
    if (count == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *count = FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGet(CUdevice * device, int ordinal) {
    if (device == nullptr || ordinal < 0 || ordinal >= FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT) {
        return CUDA_ERROR_NO_DEVICE;
    }
    *device = ordinal;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetName(char * name, int len, CUdevice dev) {
    if (name == nullptr || len <= 0 || dev < 0 || dev >= FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    std::snprintf(name, static_cast<size_t>(len), "Iluvatar BI-V150 (host mock)");
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetAttribute(int * pi, CUdevice_attribute attrib, CUdevice dev) {
    if (pi == nullptr || dev < 0 || dev >= FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    switch (attrib) {
        case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: *pi = 7; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: *pi = 1; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT:     *pi = 16; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_WARP_SIZE:                *pi = 64; return CUDA_SUCCESS;
    }
    return CUDA_ERROR_INVALID_VALUE;
}

CUresult cuDeviceTotalMem(size_t * bytes, CUdevice dev) {
    if (bytes == nullptr || dev < 0 || dev >= FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *bytes = static_cast<size_t>(k_total_vram_bytes);
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetPCIBusId(char * pciBusId, int len, CUdevice dev) {
    if (pciBusId == nullptr || len <= 0 || dev < 0 || dev >= FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    std::snprintf(pciBusId, static_cast<size_t>(len), "0000:16:00.0");
    return CUDA_SUCCESS;
}

CUresult cuDevicePrimaryCtxRetain(CUcontext * pctx, CUdevice dev) {
    if (pctx == nullptr || dev < 0 || dev >= FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *pctx = const_cast<int *>(&k_mock_ctx_token);
    return CUDA_SUCCESS;
}

CUresult cuDevicePrimaryCtxRelease(CUdevice) {
    return CUDA_SUCCESS;
}

CUresult cuCtxSetCurrent(CUcontext ctx) {
    std::lock_guard<std::mutex> lock(g_mu);
    g_current_ctx = ctx;
    return CUDA_SUCCESS;
}

CUresult cuMemGetInfo(size_t * free_mem, size_t * total_mem) {
    std::lock_guard<std::mutex> lock(g_mu);
    const size_t total = static_cast<size_t>(k_total_vram_bytes);
    if (total_mem != nullptr) {
        *total_mem = total;
    }
    if (free_mem != nullptr) {
        *free_mem = g_allocated_bytes < total ? total - g_allocated_bytes : 0;
    }
    return CUDA_SUCCESS;
}

CUresult cuMemAlloc(CUdeviceptr * dptr, size_t bytesize) {
    if (dptr == nullptr || bytesize == 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const size_t map_sz = page_align(bytesize);
    void *       guard  = ::mmap(nullptr, map_sz, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (guard == MAP_FAILED) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    std::lock_guard<std::mutex> lock(g_mu);
    shadow_allocation a;
    a.guard_addr = guard;
    a.mmap_size  = map_sz;
    a.req_size   = bytesize;
    a.bytes.assign(bytesize, 0);
    const uintptr_t key = reinterpret_cast<uintptr_t>(guard);
    g_allocs[key]       = std::move(a);
    g_allocated_bytes += bytesize;
    *dptr = static_cast<CUdeviceptr>(key);
    return CUDA_SUCCESS;
}

CUresult cuMemFree(CUdeviceptr dptr) {
    if (dptr == 0) {
        return CUDA_SUCCESS;
    }
    std::lock_guard<std::mutex> lock(g_mu);
    const uintptr_t key = static_cast<uintptr_t>(dptr);
    auto            it  = g_allocs.find(key);
    if (it == g_allocs.end()) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    g_allocated_bytes -= it->second.req_size;
    ::munmap(it->second.guard_addr, it->second.mmap_size);
    g_allocs.erase(it);
    return CUDA_SUCCESS;
}

CUresult cuMemsetD8(CUdeviceptr dstDevice, unsigned char uc, size_t N) {
    if (N == 0) {
        return CUDA_SUCCESS;
    }
    std::lock_guard<std::mutex> lock(g_mu);
    uint8_t * dst = resolve_shadow_locked(dstDevice, N);
    if (dst == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    std::memset(dst, uc, N);
    return CUDA_SUCCESS;
}

CUresult cuMemcpyHtoD(CUdeviceptr dstDevice, const void * srcHost, size_t ByteCount) {
    if (ByteCount == 0) {
        return CUDA_SUCCESS;
    }
    if (srcHost == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    std::lock_guard<std::mutex> lock(g_mu);
    uint8_t * dst = resolve_shadow_locked(dstDevice, ByteCount);
    if (dst == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    std::memcpy(dst, srcHost, ByteCount);
    return CUDA_SUCCESS;
}

CUresult cuMemcpyDtoH(void * dstHost, CUdeviceptr srcDevice, size_t ByteCount) {
    if (ByteCount == 0) {
        return CUDA_SUCCESS;
    }
    if (dstHost == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    std::lock_guard<std::mutex> lock(g_mu);
    const uint8_t * src = resolve_shadow_locked(srcDevice, ByteCount);
    if (src == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    std::memcpy(dstHost, src, ByteCount);
    return CUDA_SUCCESS;
}

CUresult cuMemcpyDtoD(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) {
    if (ByteCount == 0) {
        return CUDA_SUCCESS;
    }
    std::lock_guard<std::mutex> lock(g_mu);
    uint8_t *       dst = resolve_shadow_locked(dstDevice, ByteCount);
    const uint8_t * src = resolve_shadow_locked(srcDevice, ByteCount);
    if (dst == nullptr || src == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    std::memmove(dst, src, ByteCount);
    return CUDA_SUCCESS;
}

CUresult dispatch_mock_kernel_locked(const std::string & sym, unsigned int gridDimX, unsigned int gridDimY,
                                     unsigned int gridDimZ, void ** kernelParams) {
    if (sym == "flagos_add_f32_kernel")          return run_binary_contig_locked(false, kernelParams);
    if (sym == "flagos_mul_f32_kernel")          return run_binary_contig_locked(true, kernelParams);
    if (sym == "flagos_add_f32_bcast_kernel")    return run_binary_bcast_locked(false, gridDimX, kernelParams);
    if (sym == "flagos_mul_f32_bcast_kernel")    return run_binary_bcast_locked(true, gridDimX, kernelParams);
    if (sym == "flagos_rms_norm_f32_kernel")     return run_rms_norm_locked(gridDimX, kernelParams, false);
    if (sym == "flagos_l2_norm_f32_kernel")      return run_rms_norm_locked(gridDimX, kernelParams, true);
    if (sym == "flagos_swiglu_f32_split_kernel") return run_swiglu_split_locked(gridDimX, kernelParams);
    if (sym == "flagos_swiglu_f32_single_kernel") return run_swiglu_single_locked(gridDimX, kernelParams);
    if (sym == "flagos_scale_f32_kernel")        return run_scale_locked(gridDimX, kernelParams);
    if (sym == "flagos_fill_f32_kernel")         return run_fill_locked(gridDimX, kernelParams);
    if (sym == "flagos_cpy_f32_to_f32_kernel")   return run_cpy_locked(false, false, gridDimX, kernelParams);
    if (sym == "flagos_cpy_f16_to_f16_kernel")   return run_cpy_locked(true, true, gridDimX, kernelParams);
    if (sym == "flagos_cpy_f32_to_f16_kernel")   return run_cpy_locked(false, true, gridDimX, kernelParams);
    if (sym == "flagos_cpy_f16_to_f32_kernel")   return run_cpy_locked(true, false, gridDimX, kernelParams);
    if (sym == "flagos_get_rows_f32_kernel")     return run_get_rows_locked(mock_src_fmt::f32, gridDimX, kernelParams);
    if (sym == "flagos_get_rows_f16_kernel")     return run_get_rows_locked(mock_src_fmt::f16, gridDimX, kernelParams);
    if (sym == "flagos_get_rows_bf16_kernel")    return run_get_rows_locked(mock_src_fmt::bf16, gridDimX, kernelParams);
    if (sym == "flagos_get_rows_q8_0_kernel")    return run_get_rows_locked(mock_src_fmt::q8_0, gridDimX, kernelParams);
    if (sym == "flagos_get_rows_q4_0_kernel")    return run_get_rows_locked(mock_src_fmt::q4_0, gridDimX, kernelParams);
    if (sym == "flagos_get_rows_q4_1_kernel")    return run_get_rows_locked(mock_src_fmt::q4_1, gridDimX, kernelParams);
    if (sym == "flagos_get_rows_q4_k_kernel")    return run_get_rows_locked(mock_src_fmt::q4_k, gridDimX, kernelParams);
    if (sym == "flagos_get_rows_q5_k_kernel")    return run_get_rows_locked(mock_src_fmt::q5_k, gridDimX, kernelParams);
    if (sym == "flagos_get_rows_q6_k_kernel")    return run_get_rows_locked(mock_src_fmt::q6_k, gridDimX, kernelParams);
    if (sym == "flagos_set_rows_f32_to_f32_i64_kernel") return run_set_rows_locked(false, false, true, gridDimX, kernelParams);
    if (sym == "flagos_set_rows_f32_to_f32_i32_kernel") return run_set_rows_locked(false, false, false, gridDimX, kernelParams);
    if (sym == "flagos_set_rows_f32_to_f16_i64_kernel") return run_set_rows_locked(false, true, true, gridDimX, kernelParams);
    if (sym == "flagos_set_rows_f32_to_f16_i32_kernel") return run_set_rows_locked(false, true, false, gridDimX, kernelParams);
    if (sym == "flagos_set_rows_f16_to_f32_i64_kernel") return run_set_rows_locked(true, false, true, gridDimX, kernelParams);
    if (sym == "flagos_set_rows_f16_to_f32_i32_kernel") return run_set_rows_locked(true, false, false, gridDimX, kernelParams);
    if (sym == "flagos_set_rows_f16_to_f16_i64_kernel") return run_set_rows_locked(true, true, true, gridDimX, kernelParams);
    if (sym == "flagos_set_rows_f16_to_f16_i32_kernel") return run_set_rows_locked(true, true, false, gridDimX, kernelParams);
    if (sym == "flagos_rope_f32_kernel")         return run_rope_locked(false, gridDimX, kernelParams);
    if (sym == "flagos_rope_f16_kernel")         return run_rope_locked(true, gridDimX, kernelParams);
    if (sym == "flagos_soft_max_f32_mask_f32_kernel") return run_soft_max_locked(false, gridDimX, kernelParams);
    if (sym == "flagos_soft_max_f32_mask_f16_kernel") return run_soft_max_locked(true, gridDimX, kernelParams);
    if (sym == "flagos_dequant_f16_to_f32_kernel")    return run_dequant_locked(mock_src_fmt::f16, false, gridDimX, kernelParams);
    if (sym == "flagos_dequant_bf16_to_f32_kernel")   return run_dequant_locked(mock_src_fmt::bf16, false, gridDimX, kernelParams);
    if (sym == "flagos_dequant_q8_0_to_f16_kernel")   return run_dequant_locked(mock_src_fmt::q8_0, true, gridDimX, kernelParams);
    if (sym == "flagos_dequant_q8_0_to_f32_kernel")   return run_dequant_locked(mock_src_fmt::q8_0, false, gridDimX, kernelParams);
    if (sym == "flagos_dequant_q4_0_to_f16_kernel")   return run_dequant_locked(mock_src_fmt::q4_0, true, gridDimX, kernelParams);
    if (sym == "flagos_dequant_q4_0_to_f32_kernel")   return run_dequant_locked(mock_src_fmt::q4_0, false, gridDimX, kernelParams);
    if (sym == "flagos_dequant_q4_1_to_f16_kernel")   return run_dequant_locked(mock_src_fmt::q4_1, true, gridDimX, kernelParams);
    if (sym == "flagos_dequant_q4_1_to_f32_kernel")   return run_dequant_locked(mock_src_fmt::q4_1, false, gridDimX, kernelParams);
    if (sym == "flagos_dequant_q4_k_to_f16_kernel")   return run_dequant_locked(mock_src_fmt::q4_k, true, gridDimX, kernelParams);
    if (sym == "flagos_dequant_q4_k_to_f32_kernel")   return run_dequant_locked(mock_src_fmt::q4_k, false, gridDimX, kernelParams);
    if (sym == "flagos_dequant_q5_k_to_f16_kernel")   return run_dequant_locked(mock_src_fmt::q5_k, true, gridDimX, kernelParams);
    if (sym == "flagos_dequant_q5_k_to_f32_kernel")   return run_dequant_locked(mock_src_fmt::q5_k, false, gridDimX, kernelParams);
    if (sym == "flagos_dequant_q6_k_to_f16_kernel")   return run_dequant_locked(mock_src_fmt::q6_k, true, gridDimX, kernelParams);
    if (sym == "flagos_dequant_q6_k_to_f32_kernel")   return run_dequant_locked(mock_src_fmt::q6_k, false, gridDimX, kernelParams);
    if (sym == "flagos_gemv_f16_f32_kernel")          return run_gemv_locked(mock_src_fmt::f16, gridDimX, kernelParams);
    if (sym == "flagos_gemv_bf16_f32_kernel")         return run_gemv_locked(mock_src_fmt::bf16, gridDimX, kernelParams);
    if (sym == "flagos_gemv_q8_0_f32_kernel")         return run_gemv_locked(mock_src_fmt::q8_0, gridDimX, kernelParams);
    if (sym == "flagos_gemv_q4_0_f32_kernel")         return run_gemv_locked(mock_src_fmt::q4_0, gridDimX, kernelParams);
    if (sym == "flagos_gemv_q4_1_f32_kernel")         return run_gemv_locked(mock_src_fmt::q4_1, gridDimX, kernelParams);
    if (sym == "flagos_gemv_q4_k_f32_kernel")         return run_gemv_locked(mock_src_fmt::q4_k, gridDimX, kernelParams);
    if (sym == "flagos_gemv_q5_k_f32_kernel")         return run_gemv_locked(mock_src_fmt::q5_k, gridDimX, kernelParams);
    if (sym == "flagos_gemv_q6_k_f32_kernel")         return run_gemv_locked(mock_src_fmt::q6_k, gridDimX, kernelParams);
    if (sym == "flagos_gemv_f16_f32_mr4_kernel")      return run_gemv_mr4_locked(mock_src_fmt::f16, gridDimX, kernelParams);
    if (sym == "flagos_gemv_bf16_f32_mr4_kernel")     return run_gemv_mr4_locked(mock_src_fmt::bf16, gridDimX, kernelParams);
    if (sym == "flagos_gemv_q8_0_f32_mr4_kernel")     return run_gemv_mr4_locked(mock_src_fmt::q8_0, gridDimX, kernelParams);
    if (sym == "flagos_gemv_q4_0_f32_mr4_kernel")     return run_gemv_mr4_locked(mock_src_fmt::q4_0, gridDimX, kernelParams);
    if (sym == "flagos_gemv_q4_1_f32_mr4_kernel")     return run_gemv_mr4_locked(mock_src_fmt::q4_1, gridDimX, kernelParams);
    if (sym == "flagos_gemv_q4_k_f32_mr4_kernel")     return run_gemv_mr4_locked(mock_src_fmt::q4_k, gridDimX, kernelParams);
    if (sym == "flagos_gemv_q5_k_f32_mr4_kernel")     return run_gemv_mr4_locked(mock_src_fmt::q5_k, gridDimX, kernelParams);
    if (sym == "flagos_gemv_q6_k_f32_mr4_kernel")     return run_gemv_mr4_locked(mock_src_fmt::q6_k, gridDimX, kernelParams);
    if (sym == "flagos_flash_attn_ext_d64_kernel")    return run_flash_attn_ext_locked(64, gridDimY, gridDimZ, kernelParams);
    if (sym == "flagos_flash_attn_ext_d128_kernel")   return run_flash_attn_ext_locked(128, gridDimY, gridDimZ, kernelParams);
    if (sym == "flagos_flash_attn_ext_d256_kernel")   return run_flash_attn_ext_locked(256, gridDimY, gridDimZ, kernelParams);
    if (sym == "flagos_flash_attn_splitkv_d64_kernel")  return run_flash_attn_splitkv_locked(64, gridDimX, gridDimY, gridDimZ, kernelParams);
    if (sym == "flagos_flash_attn_splitkv_d128_kernel") return run_flash_attn_splitkv_locked(128, gridDimX, gridDimY, gridDimZ, kernelParams);
    if (sym == "flagos_flash_attn_splitkv_d256_kernel") return run_flash_attn_splitkv_locked(256, gridDimX, gridDimY, gridDimZ, kernelParams);
    if (sym == "flagos_flash_attn_combine_d64_kernel")  return run_flash_attn_combine_locked(64, gridDimX, gridDimY, gridDimZ, kernelParams);
    if (sym == "flagos_flash_attn_combine_d128_kernel") return run_flash_attn_combine_locked(128, gridDimX, gridDimY, gridDimZ, kernelParams);
    if (sym == "flagos_flash_attn_combine_d256_kernel") return run_flash_attn_combine_locked(256, gridDimX, gridDimY, gridDimZ, kernelParams);
    if (sym == "flagos_unary_silu_f32_kernel")        return run_unary_f32_locked(mock_unary_kind::silu, gridDimX, kernelParams);
    if (sym == "flagos_unary_sigmoid_f32_kernel")     return run_unary_f32_locked(mock_unary_kind::sigmoid, gridDimX, kernelParams);
    if (sym == "flagos_unary_softplus_f32_kernel")    return run_unary_f32_locked(mock_unary_kind::softplus, gridDimX, kernelParams);
    if (sym == "flagos_concat_f32_kernel")            return run_concat_locked(false, gridDimX, kernelParams);
    if (sym == "flagos_concat_f16_kernel")            return run_concat_locked(true, gridDimX, kernelParams);
    if (sym == "flagos_ssm_conv_f32_kernel")          return run_ssm_conv_f32_locked(gridDimX, kernelParams);
    if (sym == "flagos_gated_delta_net_f32_kernel")   return run_gated_delta_net_f32_locked(gridDimY, gridDimZ, kernelParams);
    return CUDA_ERROR_NOT_FOUND;
}

CUresult cuStreamCreate(CUstream * phStream, unsigned int) {
    if (phStream == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *phStream = new mock_stream;
    return CUDA_SUCCESS;
}

CUresult cuStreamDestroy(CUstream hStream) {
    delete static_cast<mock_stream *>(hStream);
    return CUDA_SUCCESS;
}

CUresult cuStreamSynchronize(CUstream) {
    return CUDA_SUCCESS;
}

CUresult cuEventCreate(CUevent * phEvent, unsigned int) {
    if (phEvent == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *phEvent = new mock_event;
    return CUDA_SUCCESS;
}

CUresult cuEventDestroy(CUevent hEvent) {
    delete static_cast<mock_event *>(hEvent);
    return CUDA_SUCCESS;
}

CUresult cuEventRecord(CUevent hEvent, CUstream hStream) {
    if (hEvent == nullptr || hStream == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    auto * ev    = static_cast<mock_event *>(hEvent);
    ev->ts       = std::chrono::steady_clock::now();
    ev->recorded = true;
    return CUDA_SUCCESS;
}

CUresult cuEventElapsedTime(float * pMilliseconds, CUevent hStart, CUevent hEnd) {
    if (pMilliseconds == nullptr || hStart == nullptr || hEnd == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const auto * s = static_cast<const mock_event *>(hStart);
    const auto * e = static_cast<const mock_event *>(hEnd);
    if (!s->recorded || !e->recorded) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const double ms = std::chrono::duration<double, std::milli>(e->ts - s->ts).count();
    *pMilliseconds  = static_cast<float>(ms >= 0.0 ? ms : 0.0);
    return CUDA_SUCCESS;
}

CUresult cuStreamBeginCapture(CUstream hStream, CUstreamCaptureMode) {
    if (hStream == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    std::lock_guard<std::mutex> lock(g_mu);
    auto *                      st = static_cast<mock_stream *>(hStream);
    if (st->capturing) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    st->capturing = true;
    st->captured.clear();
    return CUDA_SUCCESS;
}

CUresult cuStreamEndCapture(CUstream hStream, CUgraph * phGraph) {
    if (hStream == nullptr || phGraph == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    std::lock_guard<std::mutex> lock(g_mu);
    auto *                      st = static_cast<mock_stream *>(hStream);
    if (!st->capturing) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    st->capturing = false;
    auto * g      = new mock_graph;
    g->ops        = std::move(st->captured);
    st->captured.clear();
    *phGraph = g;
    return CUDA_SUCCESS;
}

CUresult cuGraphInstantiate(CUgraphExec * phGraphExec, CUgraph hGraph, CUgraphNode *, char *, size_t) {
    if (phGraphExec == nullptr || hGraph == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const auto * g  = static_cast<const mock_graph *>(hGraph);
    auto *       ex = new mock_graph_exec;
    ex->ops         = g->ops;
    *phGraphExec    = ex;
    return CUDA_SUCCESS;
}

CUresult cuGraphDestroy(CUgraph hGraph) {
    delete static_cast<mock_graph *>(hGraph);
    return CUDA_SUCCESS;
}

CUresult cuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream) {
    if (hGraphExec == nullptr || hStream == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    std::lock_guard<std::mutex> lock(g_mu);
    if (g_current_ctx == nullptr) {
        return CUDA_ERROR_UNKNOWN;
    }
    const auto * ex = static_cast<const mock_graph_exec *>(hGraphExec);
    for (const mock_captured_op & op : ex->ops) {
        if (!op.is_gemm) {
            std::vector<void *> ptrs(op.arg_slots.size());
            for (size_t i = 0; i < op.arg_slots.size(); ++i) {
                ptrs[i] = const_cast<uint64_t *>(&op.arg_slots[i]);
            }
            const CUresult st = dispatch_mock_kernel_locked(op.symbol, op.gx, op.gy, op.gz, ptrs.data());
            if (st != CUDA_SUCCESS) {
                return st;
            }
        } else {
            const size_t a_es = op.Atype == CUDA_R_32F ? sizeof(float) : sizeof(uint16_t);
            const size_t b_es = op.Btype == CUDA_R_32F ? sizeof(float) : sizeof(uint16_t);
            const size_t c_es = op.Ctype == CUDA_R_32F ? sizeof(float) : sizeof(uint16_t);
            for (int bi = 0; bi < op.batchCount; ++bi) {
                const cublasStatus_t st = run_mock_gemm_single_locked(
                    op.transa, op.transb, op.m, op.n, op.k, op.alpha, op.beta,
                    op.dA + static_cast<uint64_t>(static_cast<int64_t>(bi) * op.strideA) * a_es, op.Atype, op.lda,
                    op.dB + static_cast<uint64_t>(static_cast<int64_t>(bi) * op.strideB) * b_es, op.Btype, op.ldb,
                    op.dC + static_cast<uint64_t>(static_cast<int64_t>(bi) * op.strideC) * c_es, op.Ctype, op.ldc);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    return CUDA_ERROR_UNKNOWN;
                }
            }
        }
    }
    return CUDA_SUCCESS;
}

CUresult cuGraphExecDestroy(CUgraphExec hGraphExec) {
    delete static_cast<mock_graph_exec *>(hGraphExec);
    return CUDA_SUCCESS;
}

CUresult cuModuleLoadData(CUmodule * module, const void * image) {
    if (module == nullptr || image == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *module = new mock_module;
    return CUDA_SUCCESS;
}

CUresult cuModuleUnload(CUmodule hmod) {
    auto * m = static_cast<mock_module *>(hmod);
    if (m != nullptr) {
        for (mock_function * fn : m->fns) {
            delete fn;
        }
        delete m;
    }
    return CUDA_SUCCESS;
}

CUresult cuModuleGetFunction(CUfunction * hfunc, CUmodule hmod, const char * name) {
    if (hfunc == nullptr || hmod == nullptr || name == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (!is_known_mock_symbol(name)) {
        return CUDA_ERROR_NOT_FOUND;
    }
    auto * m   = static_cast<mock_module *>(hmod);
    auto * fn  = new mock_function;
    fn->symbol = name;
    m->fns.push_back(fn);
    *hfunc = fn;
    return CUDA_SUCCESS;
}

CUresult cuLaunchKernel(CUfunction f,
                        unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                        unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                        unsigned int /*sharedMemBytes*/, CUstream hStream,
                        void ** kernelParams, void ** /*extra*/) {
    if (f == nullptr || hStream == nullptr || kernelParams == nullptr || gridDimX == 0 || gridDimY == 0 ||
        gridDimZ == 0 || blockDimX == 0 || blockDimY == 0 || blockDimZ == 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    std::lock_guard<std::mutex> lock(g_mu);
    if (g_current_ctx == nullptr) {
        return CUDA_ERROR_UNKNOWN;
    }

    const auto *        fn  = static_cast<const mock_function *>(f);
    const std::string & sym = fn->symbol;
    auto *              st  = static_cast<mock_stream *>(hStream);
    if (st->capturing) {
        const size_t np = mock_symbol_nparams(sym);
        if (np == 0) {
            return CUDA_ERROR_NOT_FOUND;
        }
        mock_captured_op op;
        op.is_gemm = false;
        op.symbol  = sym;
        op.gx      = gridDimX;
        op.gy      = gridDimY;
        op.gz      = gridDimZ;
        op.arg_slots.resize(np, 0);
        for (size_t i = 0; i < np; ++i) {
            if (kernelParams[i] == nullptr) {
                return CUDA_ERROR_INVALID_VALUE;
            }
            std::memcpy(&op.arg_slots[i], kernelParams[i], sizeof(uint64_t));
        }
        st->captured.push_back(std::move(op));
        return CUDA_SUCCESS;
    }

    return dispatch_mock_kernel_locked(sym, gridDimX, gridDimY, gridDimZ, kernelParams);
}

cublasStatus_t cublasCreate(cublasHandle_t * handle) {
    if (handle == nullptr) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    *handle = new mock_cublas_handle;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDestroy(cublasHandle_t handle) {
    delete static_cast<mock_cublas_handle *>(handle);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSetStream(cublasHandle_t handle, cudaStream_t stream) {
    if (handle == nullptr) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    static_cast<mock_cublas_handle *>(handle)->stream = static_cast<mock_stream *>(stream);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGemmEx(
    cublasHandle_t handle,
    cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k,
    const void * alpha,
    const void * A, cudaDataType_t Atype, int lda,
    const void * B, cudaDataType_t Btype, int ldb,
    const void * beta,
    void * C, cudaDataType_t Ctype, int ldc,
    cudaDataType_t computeType, cublasGemmAlgo_t) {
    if (handle == nullptr || alpha == nullptr || beta == nullptr || computeType != CUDA_R_32F) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    std::lock_guard<std::mutex> lock(g_mu);
    if (g_current_ctx == nullptr) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    const float a = *static_cast<const float *>(alpha);
    const float b = *static_cast<const float *>(beta);
    auto *      h = static_cast<mock_cublas_handle *>(handle);
    if (h->stream != nullptr && h->stream->capturing) {
        mock_captured_op op;
        op.is_gemm    = true;
        op.transa     = transa;
        op.transb     = transb;
        op.m          = m;
        op.n          = n;
        op.k          = k;
        op.alpha      = a;
        op.beta       = b;
        op.dA         = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(A));
        op.dB         = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(B));
        op.dC         = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(C));
        op.Atype      = Atype;
        op.Btype      = Btype;
        op.Ctype      = Ctype;
        op.lda        = lda;
        op.ldb        = ldb;
        op.ldc        = ldc;
        op.batchCount = 1;
        h->stream->captured.push_back(std::move(op));
        return CUBLAS_STATUS_SUCCESS;
    }
    return run_mock_gemm_single_locked(
        transa, transb, m, n, k, a, b,
        static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(A)), Atype, lda,
        static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(B)), Btype, ldb,
        static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(C)), Ctype, ldc);
}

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
    cudaDataType_t computeType, cublasGemmAlgo_t) {
    if (handle == nullptr || alpha == nullptr || beta == nullptr || batchCount <= 0 || computeType != CUDA_R_32F) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    std::lock_guard<std::mutex> lock(g_mu);
    if (g_current_ctx == nullptr) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    const size_t a_es = Atype == CUDA_R_32F ? sizeof(float) : sizeof(uint16_t);
    const size_t b_es = Btype == CUDA_R_32F ? sizeof(float) : sizeof(uint16_t);
    const size_t c_es = Ctype == CUDA_R_32F ? sizeof(float) : sizeof(uint16_t);
    const float  a    = *static_cast<const float *>(alpha);
    const float  b    = *static_cast<const float *>(beta);
    const CUdeviceptr baseA = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(A));
    const CUdeviceptr baseB = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(B));
    const CUdeviceptr baseC = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(C));

    auto * h = static_cast<mock_cublas_handle *>(handle);
    if (h->stream != nullptr && h->stream->capturing) {
        mock_captured_op op;
        op.is_gemm    = true;
        op.transa     = transa;
        op.transb     = transb;
        op.m          = m;
        op.n          = n;
        op.k          = k;
        op.alpha      = a;
        op.beta       = b;
        op.dA         = baseA;
        op.dB         = baseB;
        op.dC         = baseC;
        op.Atype      = Atype;
        op.Btype      = Btype;
        op.Ctype      = Ctype;
        op.lda        = lda;
        op.ldb        = ldb;
        op.ldc        = ldc;
        op.strideA    = strideA;
        op.strideB    = strideB;
        op.strideC    = strideC;
        op.batchCount = batchCount;
        h->stream->captured.push_back(std::move(op));
        return CUBLAS_STATUS_SUCCESS;
    }

    for (int bi = 0; bi < batchCount; ++bi) {
        const cublasStatus_t st = run_mock_gemm_single_locked(
            transa, transb, m, n, k, a, b,
            baseA + static_cast<uint64_t>(static_cast<int64_t>(bi) * strideA) * a_es, Atype, lda,
            baseB + static_cast<uint64_t>(static_cast<int64_t>(bi) * strideB) * b_es, Btype, ldb,
            baseC + static_cast<uint64_t>(static_cast<int64_t>(bi) * strideC) * c_es, Ctype, ldc);
        if (st != CUBLAS_STATUS_SUCCESS) {
            return st;
        }
    }
    return CUBLAS_STATUS_SUCCESS;
}

}  // extern "C"
