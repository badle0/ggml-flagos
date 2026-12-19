// Test-only CoreX Driver API mock for running the unmodified flagos-iluvatar-plugin.cpp
// on non-CoreX hosts (e.g. macOS/Linux CI). Maps device buffers with PROT_NONE via mmap so
// any accidental host dereference triggers an immediate SIGSEGV, stores real bytes in a
// shadow table, executes FlagGems (_iluvatar) reference kernels directly from cuLaunchKernel
// params[], and provides a deterministic virtual GPU clock for cuEvent autotuning checks.

#include "cuda.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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
    uint64_t gpu_ns   = 0;
    bool     recorded = false;
};

struct mock_captured_op {
    std::string           symbol;
    unsigned int          gx = 0, gy = 0, gz = 0;
    std::vector<uint64_t> arg_slots;
};

struct mock_stream {
    bool                          capturing  = false;
    uint64_t                      sync_calls = 0;
    std::vector<mock_captured_op> captured;
};

struct mock_graph {
    std::vector<mock_captured_op> ops;
};

struct mock_graph_exec {
    std::vector<mock_captured_op> ops;
};

std::mutex                             g_mu;
std::map<uintptr_t, shadow_allocation> g_allocs;
size_t                                 g_allocated_bytes = 0;
CUcontext                              g_current_ctx     = nullptr;
uint64_t                               g_mock_gpu_ns     = 0;

size_t page_align(size_t n) {
    const long   ps = ::sysconf(_SC_PAGESIZE);
    const size_t p  = ps > 0 ? static_cast<size_t>(ps) : 4096u;
    return ((n + p - 1) / p) * p;
}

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

uint8_t * resolve_elem_locked(CUdeviceptr base_addr, int64_t elem_off, size_t elem_size) {
    if (base_addr == 0 || elem_off < 0) {
        return nullptr;
    }
    const uint64_t byte_off = static_cast<uint64_t>(elem_off) * static_cast<uint64_t>(elem_size);
    return resolve_shadow_locked(base_addr + byte_off, elem_size);
}

enum class mock_dt { f32, f16, bf16 };

size_t dt_bytes(mock_dt d) {
    return d == mock_dt::f32 ? 4u : 2u;
}

bool parse_dt_tok(const std::string & tok, mock_dt * out) {
    if (tok == "f32")  { *out = mock_dt::f32;  return true; }
    if (tok == "f16")  { *out = mock_dt::f16;  return true; }
    if (tok == "bf16") { *out = mock_dt::bf16; return true; }
    return false;
}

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
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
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
        return mant == 0 ? static_cast<uint16_t>(sign | 0x7c00u)
                         : static_cast<uint16_t>(sign | 0x7e00u | static_cast<uint16_t>(mant >> 13));
    }
    const int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return sign;
        }
        const uint32_t m     = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - new_exp);
        uint32_t       res   = m >> shift;
        const uint32_t rem   = m & ((1u << shift) - 1u);
        const uint32_t half  = 1u << (shift - 1u);
        if (rem > half || (rem == half && (res & 1u) != 0)) {
            ++res;
        }
        return static_cast<uint16_t>(sign | res);
    }
    uint32_t       res = (static_cast<uint32_t>(new_exp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u) != 0)) {
        ++res;
    }
    return static_cast<uint16_t>(sign | res);
}

float bf16_to_fp32(uint16_t b) {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float          out  = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t fp32_to_bf16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

bool load_elem_locked(CUdeviceptr base, int64_t off, mock_dt dt, float * out) {
    uint8_t * p = resolve_elem_locked(base, off, dt_bytes(dt));
    if (p == nullptr) {
        return false;
    }
    if (dt == mock_dt::f32) {
        std::memcpy(out, p, 4);
    } else if (dt == mock_dt::f16) {
        uint16_t h = 0;
        std::memcpy(&h, p, 2);
        *out = fp16_to_fp32(h);
    } else {
        uint16_t b = 0;
        std::memcpy(&b, p, 2);
        *out = bf16_to_fp32(b);
    }
    return true;
}

bool store_elem_locked(CUdeviceptr base, int64_t off, mock_dt dt, float val) {
    uint8_t * p = resolve_elem_locked(base, off, dt_bytes(dt));
    if (p == nullptr) {
        return false;
    }
    if (dt == mock_dt::f32) {
        std::memcpy(p, &val, 4);
    } else if (dt == mock_dt::f16) {
        const uint16_t h = fp32_to_fp16(val);
        std::memcpy(p, &h, 2);
    } else {
        const uint16_t b = fp32_to_bf16(val);
        std::memcpy(p, &b, 2);
    }
    return true;
}

bool load_idx_locked(CUdeviceptr base, int64_t off, bool is_i64, int64_t * out) {
    const size_t es = is_i64 ? 8u : 4u;
    uint8_t *    p  = resolve_elem_locked(base, off, es);
    if (p == nullptr) {
        return false;
    }
    if (is_i64) {
        std::memcpy(out, p, 8);
    } else {
        int32_t v = 0;
        std::memcpy(&v, p, 4);
        *out = v;
    }
    return true;
}

template <typename T>
T arg_as(void ** params, size_t idx) {
    T v{};
    std::memcpy(&v, params[idx], sizeof(T));
    return v;
}

bool check_params_nonnull(void ** params, size_t n) {
    if (params == nullptr) {
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        if (params[i] == nullptr) {
            return false;
        }
    }
    return true;
}

bool starts_with(const std::string & s, const char * prefix) {
    const size_t n = std::strlen(prefix);
    return s.size() >= n && s.compare(0, n, prefix) == 0;
}

bool ends_with(const std::string & s, const char * suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

//
// Symbol metadata: param counts & recognition for FlagGems (_iluvatar) mock symbols
//

size_t mock_symbol_nparams(const std::string & sym) {
    if (starts_with(sym, "add_func_kernel_rank_1_"))               return 12;
    if (starts_with(sym, "add_rowbcast_1d_kernel_"))               return 7;
    if (starts_with(sym, "add_func_kernel_rank_4_"))               return 24;
    if (starts_with(sym, "_addcmul_kernel_rank_4_"))               return 29;
    if (starts_with(sym, "mul_kernel_"))                           return 6;
    if (starts_with(sym, "mul_rowbcast_1d_kernel_"))               return 7;
    if (starts_with(sym, "mul_scalar_kernel_"))                    return 6;
    if (starts_with(sym, "add_func_scalar_tensor_kernel_rank_4_")) return 20;
    if (starts_with(sym, "fill_scalar_func_kernel_rank_4_"))       return 19;
    if (starts_with(sym, "_flat_copy_kernel_"))                    return 5;
    if (starts_with(sym, "cpy_flat_1d_kernel_"))                   return 5;
    if (starts_with(sym, "_copy_kernel_rank_4_"))                  return 18;
    if (starts_with(sym, "unary_"))                                return 18;
    if (sym == "softplus_forward_kernel_rank_4_f32")               return 20;
    if (sym == "_fused_rms_norm_kernel_no_weight")                 return 11;
    if (sym == "layer_norm_persistent_kernel")                     return 9;
    if (sym == "silu_and_mul_kernel_rank_4_f32")                   return 23;
    if (sym == "swiglu_split_flat_1d_kernel_f32")                  return 6;
    if (sym == "swiglu_kernel")                                    return 10;
    if (sym == "softmax_kernel_inner")                             return 6;
    if (starts_with(sym, "linear_kernel_"))                        return 16;
    if (starts_with(sym, "mv_kernel_"))                            return 11;
    if (starts_with(sym, "mv_ws_valu_kernel_")) {
        char dt_buf[16] = {};
        int  bm = 0, bn = 0;
        if (std::sscanf(sym.c_str(), "mv_ws_valu_kernel_%15[^_]_m%d_bn%d", dt_buf, &bm, &bn) != 3 ||
            bm <= 0 || bn <= 0) {
            return 0;
        }
        mock_dt dt;
        if (!parse_dt_tok(dt_buf, &dt) || (dt != mock_dt::f16 && dt != mock_dt::bf16)) {
            return 0;
        }
        if (bm == 1) {
            return ends_with(sym, "_full") ? 11 : 8;
        }
        return ends_with(sym, "_dropm") ? 10 : 11;
    }
    if (starts_with(sym, "bmm_kernel_"))                           return 17;
    if (starts_with(sym, "index_2d_kernel_"))                      return 15;
    if (starts_with(sym, "_index_copy_row_kernel_"))               return 8;
    if (starts_with(sym, "_cat_copy_kernel_"))                     return 7;
    if (starts_with(sym, "_cat_general_kernel_"))                  return 24;
    if (starts_with(sym, "apply_rotary_pos_emb_"))                 return 25;
    if (starts_with(sym, "_attn_fwd_prefill_"))                    return 34;
    if (starts_with(sym, "_attn_decode_splitk_"))                  return 28;
    if (starts_with(sym, "_attn_decode_reduce_"))                  return 16;
    if (starts_with(sym, "masked_attn_decode_splitk_"))            return 27;
    if (starts_with(sym, "masked_attn_decode_gqa_splitk_"))        return 26;
    if (starts_with(sym, "masked_attn_decode_reduce_"))            return 12;
    if (starts_with(sym, "masked_attn_prefill_"))                  return 28;
    if (sym == "attn_mask_classify_v2_mf16" || sym == "attn_mask_classify_v2_mf32") return 8;
    if (sym == "attn_mask_schedule_v2")                            return 6;
    if (starts_with(sym, "attn_masked_prefill_v2_")) {
        char kdt_buf[16] = {}, mtag[16] = {};
        int  hd = 0, gh = 0;
        if (std::sscanf(sym.c_str(), "attn_masked_prefill_v2_%15[^_]_%15[^_]_d%d_g%d",
                        kdt_buf, mtag, &hd, &gh) != 4 ||
            hd <= 0 || gh <= 0) {
            return 0;
        }
        mock_dt kdt, mdt;
        if (!parse_dt_tok(kdt_buf, &kdt) || (kdt != mock_dt::f16 && kdt != mock_dt::bf16)) {
            return 0;
        }
        if (mtag[0] != 'm' || !parse_dt_tok(std::string(mtag + 1), &mdt) ||
            (mdt != mock_dt::f16 && mdt != mock_dt::f32)) {
            return 0;
        }
        return 22;
    }
    // Phase 1: W4A16/W8A16 + MoE + router ops
    if (sym == "true_div_func_kernel_rank_4_f32")                  return 23;
    if (sym == "clamp_func_kernel_rank_4_f32")                     return 20;
    if (sym == "sum_dim_kernel_inner")                             return 6;
    if (starts_with(sym, "sort_kernel_f32_"))                      return 6;
    if (starts_with(sym, "_moe_align_block_size_singleton_"))      return 7;
    if (starts_with(sym, "moe_align_block_size_stage1_"))          return 10;
    if (sym == "moe_align_block_size_stage2")                      return 4;
    if (starts_with(sym, "moe_align_block_size_stage3_"))          return 6;
    if (starts_with(sym, "moe_align_block_size_stage4_"))          return 9;
    if (starts_with(sym, "fused_moe_kernel_gptq_awq_"))            return 23;
    if (starts_with(sym, "w4a16_words_kernel_"))                   return 15;
    if (starts_with(sym, "w4a16_dense_fp16_valu_kernel_")) {
        int bm = 0, bn = 0;
        if (std::sscanf(sym.c_str(), "w4a16_dense_fp16_valu_kernel_m%d_bn%d", &bm, &bn) != 2 || bm <= 0 || bn <= 0) {
            return 0;
        }
        return (bm == 1 && !ends_with(sym, "_full")) ? 10 : 13;
    }
    if (starts_with(sym, "dequant_q4_0_to_f16_kernel_")) {
        int bn = 0, bk = 0;
        if (std::sscanf(sym.c_str(), "dequant_q4_0_to_f16_kernel_bn%d_bk%d", &bn, &bk) != 2 || bn <= 0 || bk <= 0) {
            return 0;
        }
        return ends_with(sym, "_nok") ? 9 : 10;
    }
    if (starts_with(sym, "fused_moe_kernel_"))                     return 19;
    // Phase 2: Qwen3.5 hybrid ops
    if (starts_with(sym, "_recurrent_gdn_kernel_"))                return 38;
    if (starts_with(sym, "conv_depthwise2d_forward_kernel_"))      return 17;
    if (starts_with(sym, "_mrope_key_tail_kernel_"))               return 11;
    if (sym == "l2_norm_kernel")                                   return 6;
    return 0;
}

//
// Reference FlagGems Kernel Implementations
//

void decode_c_idx4(int64_t tid, const int64_t s[4], int64_t idx[4]) {
    idx[3] = tid % s[3]; tid /= s[3];
    idx[2] = tid % s[2]; tid /= s[2];
    idx[1] = tid % s[1]; tid /= s[1];
    idx[0] = tid;
}

int64_t dot4(const int64_t idx[4], const int64_t st[4]) {
    return idx[0] * st[0] + idx[1] * st[1] + idx[2] * st[2] + idx[3] * st[3];
}

CUresult exec_rowbcast_1d_locked(const std::string & sym, const char * prefix, bool is_add, void ** p) {
    mock_dt dt;
    if (!parse_dt_tok(sym.substr(std::strlen(prefix)), &dt)) {
        return CUDA_ERROR_NOT_FOUND;
    }
    const CUdeviceptr in0 = arg_as<CUdeviceptr>(p, 0);
    const CUdeviceptr in1 = arg_as<CUdeviceptr>(p, 1);
    const CUdeviceptr out = arg_as<CUdeviceptr>(p, 2);
    const int32_t     ne0 = arg_as<int32_t>(p, 3);
    const int32_t     n   = arg_as<int32_t>(p, 4);
    if (ne0 <= 0 || n < 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    for (int32_t i = 0; i < n; ++i) {
        float a = 0.0f, b = 0.0f;
        if (!load_elem_locked(in0, i, dt, &a) || !load_elem_locked(in1, i % ne0, dt, &b) ||
            !store_elem_locked(out, i, dt, is_add ? (a + b) : (a * b))) {
            return CUDA_ERROR_INVALID_VALUE;
        }
    }
    return CUDA_SUCCESS;
}

CUresult dispatch_mock_kernel_locked(const std::string & sym,
                                     unsigned int gx, unsigned int gy, unsigned int gz,
                                     void ** p) {
    const size_t np = mock_symbol_nparams(sym);
    if (np == 0) {
        return CUDA_ERROR_NOT_FOUND;
    }
    if (!check_params_nonnull(p, np)) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    // Advance deterministic virtual GPU clock: "_slow" kernels cost 500 us, others 50 us.
    g_mock_gpu_ns += (sym.find("_slow") != std::string::npos) ? 500000ULL : 50000ULL;

    // 1. add_func_kernel_rank_1_<dt>
    if (starts_with(sym, "add_func_kernel_rank_1_")) {
        mock_dt dt;
        if (!parse_dt_tok(sym.substr(std::strlen("add_func_kernel_rank_1_")), &dt)) return CUDA_ERROR_NOT_FOUND;
        const CUdeviceptr in0   = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr in1   = arg_as<CUdeviceptr>(p, 1);
        const float       alpha = arg_as<float>(p, 2);
        const CUdeviceptr out   = arg_as<CUdeviceptr>(p, 3);
        const int64_t     s0    = arg_as<int64_t>(p, 4);
        const int64_t     s1    = arg_as<int64_t>(p, 5);
        const int64_t     so    = arg_as<int64_t>(p, 6);
        const int64_t     n     = arg_as<int64_t>(p, 8);
        for (int64_t i = 0; i < n; ++i) {
            float a = 0.0f, b = 0.0f;
            if (!load_elem_locked(in0, i * s0, dt, &a) || !load_elem_locked(in1, i * s1, dt, &b) ||
                !store_elem_locked(out, i * so, dt, a + b * alpha)) {
                return CUDA_ERROR_INVALID_VALUE;
            }
        }
        return CUDA_SUCCESS;
    }

    // 1b. add_rowbcast_1d_kernel_<dt>
    if (starts_with(sym, "add_rowbcast_1d_kernel_")) {
        return exec_rowbcast_1d_locked(sym, "add_rowbcast_1d_kernel_", true, p);
    }

    // 2. add_func_kernel_rank_4_<dt>
    if (starts_with(sym, "add_func_kernel_rank_4_")) {
        mock_dt dt;
        if (!parse_dt_tok(sym.substr(std::strlen("add_func_kernel_rank_4_")), &dt)) return CUDA_ERROR_NOT_FOUND;
        const CUdeviceptr in0   = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr in1   = arg_as<CUdeviceptr>(p, 1);
        const float       alpha = arg_as<float>(p, 2);
        const CUdeviceptr out   = arg_as<CUdeviceptr>(p, 3);
        int64_t           st0[4], st1[4], sto[4], shp[4];
        for (int k = 0; k < 4; ++k) {
            st0[k] = arg_as<int64_t>(p, 4 + k);
            st1[k] = arg_as<int64_t>(p, 8 + k);
            sto[k] = arg_as<int64_t>(p, 12 + k);
            shp[k] = arg_as<int64_t>(p, 16 + k);
        }
        const int64_t n = arg_as<int64_t>(p, 20);
        for (int64_t tid = 0; tid < n; ++tid) {
            int64_t idx[4];
            decode_c_idx4(tid, shp, idx);
            float a = 0.0f, b = 0.0f;
            if (!load_elem_locked(in0, dot4(idx, st0), dt, &a) ||
                !load_elem_locked(in1, dot4(idx, st1), dt, &b) ||
                !store_elem_locked(out, dot4(idx, sto), dt, a + b * alpha)) {
                return CUDA_ERROR_INVALID_VALUE;
            }
        }
        return CUDA_SUCCESS;
    }

    // 3. _addcmul_kernel_rank_4_<dt>
    if (starts_with(sym, "_addcmul_kernel_rank_4_")) {
        mock_dt dt;
        if (!parse_dt_tok(sym.substr(std::strlen("_addcmul_kernel_rank_4_")), &dt)) return CUDA_ERROR_NOT_FOUND;
        const CUdeviceptr in0 = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr in1 = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr in2 = arg_as<CUdeviceptr>(p, 2);
        const float       val = arg_as<float>(p, 3);
        const CUdeviceptr out = arg_as<CUdeviceptr>(p, 4);
        int64_t           st0[4], st1[4], st2[4], sto[4], shp[4];
        for (int k = 0; k < 4; ++k) {
            st0[k] = arg_as<int64_t>(p, 5 + k);
            st1[k] = arg_as<int64_t>(p, 9 + k);
            st2[k] = arg_as<int64_t>(p, 13 + k);
            sto[k] = arg_as<int64_t>(p, 17 + k);
            shp[k] = arg_as<int64_t>(p, 21 + k);
        }
        const int64_t n = arg_as<int64_t>(p, 25);
        for (int64_t tid = 0; tid < n; ++tid) {
            int64_t idx[4];
            decode_c_idx4(tid, shp, idx);
            float x = 0.0f, a = 0.0f, b = 0.0f;
            if (!load_elem_locked(in0, dot4(idx, st0), dt, &x) ||
                !load_elem_locked(in1, dot4(idx, st1), dt, &a) ||
                !load_elem_locked(in2, dot4(idx, st2), dt, &b) ||
                !store_elem_locked(out, dot4(idx, sto), dt, x + val * a * b)) {
                return CUDA_ERROR_INVALID_VALUE;
            }
        }
        return CUDA_SUCCESS;
    }

    // 4. mul_kernel_<dt>
    if (starts_with(sym, "mul_kernel_")) {
        mock_dt dt;
        if (!parse_dt_tok(sym.substr(std::strlen("mul_kernel_")), &dt)) return CUDA_ERROR_NOT_FOUND;
        const CUdeviceptr in0 = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr in1 = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr out = arg_as<CUdeviceptr>(p, 2);
        const int64_t     n   = arg_as<int64_t>(p, 3);
        for (int64_t i = 0; i < n; ++i) {
            float a = 0.0f, b = 0.0f;
            if (!load_elem_locked(in0, i, dt, &a) || !load_elem_locked(in1, i, dt, &b) ||
                !store_elem_locked(out, i, dt, a * b)) {
                return CUDA_ERROR_INVALID_VALUE;
            }
        }
        return CUDA_SUCCESS;
    }

    // 4b. mul_rowbcast_1d_kernel_<dt>
    if (starts_with(sym, "mul_rowbcast_1d_kernel_")) {
        return exec_rowbcast_1d_locked(sym, "mul_rowbcast_1d_kernel_", false, p);
    }

    // 5. mul_scalar_kernel_<dt>
    if (starts_with(sym, "mul_scalar_kernel_")) {
        mock_dt dt;
        if (!parse_dt_tok(sym.substr(std::strlen("mul_scalar_kernel_")), &dt)) return CUDA_ERROR_NOT_FOUND;
        const CUdeviceptr in0 = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr out = arg_as<CUdeviceptr>(p, 1);
        const float       sc  = arg_as<float>(p, 2);
        const int64_t     n   = arg_as<int64_t>(p, 3);
        for (int64_t i = 0; i < n; ++i) {
            float a = 0.0f;
            if (!load_elem_locked(in0, i, dt, &a) || !store_elem_locked(out, i, dt, a * sc)) {
                return CUDA_ERROR_INVALID_VALUE;
            }
        }
        return CUDA_SUCCESS;
    }

    // 6. add_func_scalar_tensor_kernel_rank_4_<dt> (val0=bias, in0=x, val1=scale -> bias + x * scale)
    if (starts_with(sym, "add_func_scalar_tensor_kernel_rank_4_")) {
        mock_dt dt;
        if (!parse_dt_tok(sym.substr(std::strlen("add_func_scalar_tensor_kernel_rank_4_")), &dt)) return CUDA_ERROR_NOT_FOUND;
        const float       bias  = arg_as<float>(p, 0);
        const CUdeviceptr in0   = arg_as<CUdeviceptr>(p, 1);
        const float       scale = arg_as<float>(p, 2);
        const CUdeviceptr out   = arg_as<CUdeviceptr>(p, 3);
        int64_t           st0[4], sto[4], shp[4];
        for (int k = 0; k < 4; ++k) {
            st0[k] = arg_as<int64_t>(p, 4 + k);
            sto[k] = arg_as<int64_t>(p, 8 + k);
            shp[k] = arg_as<int64_t>(p, 12 + k);
        }
        const int64_t n = arg_as<int64_t>(p, 16);
        for (int64_t tid = 0; tid < n; ++tid) {
            int64_t idx[4];
            decode_c_idx4(tid, shp, idx);
            float x = 0.0f;
            if (!load_elem_locked(in0, dot4(idx, st0), dt, &x) ||
                !store_elem_locked(out, dot4(idx, sto), dt, bias + x * scale)) {
                return CUDA_ERROR_INVALID_VALUE;
            }
        }
        return CUDA_SUCCESS;
    }

    // 7. fill_scalar_func_kernel_rank_4_<dt>
    if (starts_with(sym, "fill_scalar_func_kernel_rank_4_")) {
        const std::string tok = sym.substr(std::strlen("fill_scalar_func_kernel_rank_4_"));
        const CUdeviceptr out = arg_as<CUdeviceptr>(p, 2);
        int64_t           sto[4], shp[4];
        for (int k = 0; k < 4; ++k) {
            sto[k] = arg_as<int64_t>(p, 7 + k);
            shp[k] = arg_as<int64_t>(p, 11 + k);
        }
        const int64_t n = arg_as<int64_t>(p, 15);
        if (tok == "i32") {
            const int32_t ival = arg_as<int32_t>(p, 1);
            for (int64_t tid = 0; tid < n; ++tid) {
                int64_t idx[4];
                decode_c_idx4(tid, shp, idx);
                uint8_t * pd = resolve_elem_locked(out, dot4(idx, sto), sizeof(int32_t));
                if (pd == nullptr) return CUDA_ERROR_INVALID_VALUE;
                std::memcpy(pd, &ival, sizeof(int32_t));
            }
            return CUDA_SUCCESS;
        }
        mock_dt dt;
        if (!parse_dt_tok(tok, &dt)) return CUDA_ERROR_NOT_FOUND;
        const float val = arg_as<float>(p, 1);
        for (int64_t tid = 0; tid < n; ++tid) {
            int64_t idx[4];
            decode_c_idx4(tid, shp, idx);
            if (!store_elem_locked(out, dot4(idx, sto), dt, val)) {
                return CUDA_ERROR_INVALID_VALUE;
            }
        }
        return CUDA_SUCCESS;
    }

    // 8. _flat_copy_kernel_<dt>
    if (starts_with(sym, "_flat_copy_kernel_")) {
        const std::string tok = sym.substr(std::strlen("_flat_copy_kernel_"));
        size_t            es  = 0;
        if (tok == "i32") {
            es = sizeof(int32_t);
        } else {
            mock_dt dt;
            if (!parse_dt_tok(tok, &dt)) return CUDA_ERROR_NOT_FOUND;
            es = dt_bytes(dt);
        }
        const CUdeviceptr src = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr dst = arg_as<CUdeviceptr>(p, 1);
        const int64_t     n   = arg_as<int64_t>(p, 2);
        const size_t      nb  = static_cast<size_t>(n) * es;
        if (nb > 0) {
            uint8_t * ps = resolve_shadow_locked(src, nb);
            uint8_t * pd = resolve_shadow_locked(dst, nb);
            if (ps == nullptr || pd == nullptr) return CUDA_ERROR_INVALID_VALUE;
            std::memmove(pd, ps, nb);
        }
        return CUDA_SUCCESS;
    }

    // 8b. cpy_flat_1d_kernel_<sdt>_to_<ddt>
    if (starts_with(sym, "cpy_flat_1d_kernel_")) {
        const std::string rest = sym.substr(std::strlen("cpy_flat_1d_kernel_"));
        const size_t      sep  = rest.find("_to_");
        if (sep == std::string::npos) return CUDA_ERROR_NOT_FOUND;
        const std::string stok = rest.substr(0, sep);
        const std::string dtok = rest.substr(sep + 4);
        const CUdeviceptr src  = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr dst  = arg_as<CUdeviceptr>(p, 1);
        const int32_t     n    = arg_as<int32_t>(p, 2);
        if (n < 0) return CUDA_ERROR_INVALID_VALUE;
        if (stok == "i32" && dtok == "i32") {
            const size_t nb = static_cast<size_t>(n) * sizeof(int32_t);
            if (nb > 0) {
                uint8_t * ps = resolve_shadow_locked(src, nb);
                uint8_t * pd = resolve_shadow_locked(dst, nb);
                if (ps == nullptr || pd == nullptr) return CUDA_ERROR_INVALID_VALUE;
                std::memmove(pd, ps, nb);
            }
            return CUDA_SUCCESS;
        }
        mock_dt sdt, ddt;
        if (!parse_dt_tok(stok, &sdt) || !parse_dt_tok(dtok, &ddt)) return CUDA_ERROR_NOT_FOUND;
        if (sdt == ddt) {
            const size_t nb = static_cast<size_t>(n) * dt_bytes(sdt);
            if (nb > 0) {
                uint8_t * ps = resolve_shadow_locked(src, nb);
                uint8_t * pd = resolve_shadow_locked(dst, nb);
                if (ps == nullptr || pd == nullptr) return CUDA_ERROR_INVALID_VALUE;
                std::memmove(pd, ps, nb);
            }
            return CUDA_SUCCESS;
        }
        std::vector<float> tmp(static_cast<size_t>(n));
        for (int32_t i = 0; i < n; ++i) {
            if (!load_elem_locked(src, i, sdt, &tmp[static_cast<size_t>(i)])) {
                return CUDA_ERROR_INVALID_VALUE;
            }
        }
        for (int32_t i = 0; i < n; ++i) {
            if (!store_elem_locked(dst, i, ddt, tmp[static_cast<size_t>(i)])) {
                return CUDA_ERROR_INVALID_VALUE;
            }
        }
        return CUDA_SUCCESS;
    }

    // 9. _copy_kernel_rank_4_<sdt>_to_<ddt>
    if (starts_with(sym, "_copy_kernel_rank_4_")) {
        const std::string rest = sym.substr(std::strlen("_copy_kernel_rank_4_"));
        const size_t      sep  = rest.find("_to_");
        if (sep == std::string::npos) return CUDA_ERROR_NOT_FOUND;
        const std::string stok = rest.substr(0, sep);
        const std::string dtok = rest.substr(sep + 4);
        const CUdeviceptr src  = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr dst  = arg_as<CUdeviceptr>(p, 1);
        int64_t           sts[4], std_[4], shp[4];
        for (int k = 0; k < 4; ++k) {
            sts[k]  = arg_as<int64_t>(p, 2 + k);
            std_[k] = arg_as<int64_t>(p, 6 + k);
            shp[k]  = arg_as<int64_t>(p, 10 + k);
        }
        const int64_t n = arg_as<int64_t>(p, 14);
        if (stok == "i32" && dtok == "i32") {
            std::vector<int32_t> tmp(static_cast<size_t>(n));
            for (int64_t tid = 0; tid < n; ++tid) {
                int64_t idx[4];
                decode_c_idx4(tid, shp, idx);
                uint8_t * ps = resolve_elem_locked(src, dot4(idx, sts), sizeof(int32_t));
                if (ps == nullptr) return CUDA_ERROR_INVALID_VALUE;
                std::memcpy(&tmp[static_cast<size_t>(tid)], ps, sizeof(int32_t));
            }
            for (int64_t tid = 0; tid < n; ++tid) {
                int64_t idx[4];
                decode_c_idx4(tid, shp, idx);
                uint8_t * pd = resolve_elem_locked(dst, dot4(idx, std_), sizeof(int32_t));
                if (pd == nullptr) return CUDA_ERROR_INVALID_VALUE;
                std::memcpy(pd, &tmp[static_cast<size_t>(tid)], sizeof(int32_t));
            }
            return CUDA_SUCCESS;
        }
        mock_dt sdt, ddt;
        if (!parse_dt_tok(stok, &sdt) || !parse_dt_tok(dtok, &ddt)) {
            return CUDA_ERROR_NOT_FOUND;
        }
        // Snapshot source first in case src/dst overlap in a view.
        std::vector<float> tmp(static_cast<size_t>(n));
        for (int64_t tid = 0; tid < n; ++tid) {
            int64_t idx[4];
            decode_c_idx4(tid, shp, idx);
            if (!load_elem_locked(src, dot4(idx, sts), sdt, &tmp[static_cast<size_t>(tid)])) {
                return CUDA_ERROR_INVALID_VALUE;
            }
        }
        for (int64_t tid = 0; tid < n; ++tid) {
            int64_t idx[4];
            decode_c_idx4(tid, shp, idx);
            if (!store_elem_locked(dst, dot4(idx, std_), ddt, tmp[static_cast<size_t>(tid)])) {
                return CUDA_ERROR_INVALID_VALUE;
            }
        }
        return CUDA_SUCCESS;
    }

    // 10. UNARY (silu, sigmoid, gelu, gelu_erf, relu, softplus)
    if (starts_with(sym, "unary_") || sym == "softplus_forward_kernel_rank_4_f32") {
        const bool        is_sp = (sym == "softplus_forward_kernel_rank_4_f32");
        const CUdeviceptr src   = arg_as<CUdeviceptr>(p, 0);
        const float       beta  = is_sp ? arg_as<float>(p, 1) : 1.0f;
        const float       thr   = is_sp ? arg_as<float>(p, 2) : 20.0f;
        const CUdeviceptr dst   = arg_as<CUdeviceptr>(p, is_sp ? 3 : 1);
        const size_t      base  = is_sp ? 4 : 2;
        int64_t           sts[4], std_[4], shp[4];
        for (int k = 0; k < 4; ++k) {
            sts[k]  = arg_as<int64_t>(p, base + k);
            std_[k] = arg_as<int64_t>(p, base + 4 + k);
            shp[k]  = arg_as<int64_t>(p, base + 8 + k);
        }
        const int64_t n = arg_as<int64_t>(p, base + 12);
        for (int64_t tid = 0; tid < n; ++tid) {
            int64_t idx[4];
            decode_c_idx4(tid, shp, idx);
            float x = 0.0f;
            if (!load_elem_locked(src, dot4(idx, sts), mock_dt::f32, &x)) return CUDA_ERROR_INVALID_VALUE;
            float y = x;
            if (is_sp) {
                const float z = x * beta;
                y = (z > thr ? z : (z < -16.0f ? std::exp(z) : std::log(1.0f + std::exp(z)))) / beta;
            } else if (sym == "unary_silu_kernel_rank_4_f32") {
                y = x / (1.0f + std::exp(-x));
            } else if (sym == "unary_sigmoid_kernel_rank_4_f32") {
                y = 1.0f / (1.0f + std::exp(-x));
            } else if (sym == "unary_gelu_kernel_rank_4_f32") {
                y = 0.5f * x * (1.0f + std::tanh(0.7978845608f * x * (1.0f + 0.044715f * x * x)));
            } else if (sym == "unary_gelu_erf_kernel_rank_4_f32") {
                y = 0.5f * x * (1.0f + std::erf(x * 0.7071067811865475f));
            } else if (sym == "unary_relu_kernel_rank_4_f32") {
                y = x > 0.0f ? x : 0.0f;
            }
            if (!store_elem_locked(dst, dot4(idx, std_), mock_dt::f32, y)) return CUDA_ERROR_INVALID_VALUE;
        }
        return CUDA_SUCCESS;
    }

    // 11. _fused_rms_norm_kernel_no_weight
    if (sym == "_fused_rms_norm_kernel_no_weight") {
        const CUdeviceptr out     = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr inv_rms = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr in      = arg_as<CUdeviceptr>(p, 2);
        const int64_t     y_sr    = arg_as<int64_t>(p, 3);
        const int64_t     y_sc    = arg_as<int64_t>(p, 4);
        const int64_t     x_sr    = arg_as<int64_t>(p, 5);
        const int64_t     x_sc    = arg_as<int64_t>(p, 6);
        const int64_t     N       = arg_as<int64_t>(p, 7);
        const float       eps     = arg_as<float>(p, 8);
        for (int64_t r = 0; r < static_cast<int64_t>(gx); ++r) {
            double ss = 0.0;
            for (int64_t c = 0; c < N; ++c) {
                float v = 0.0f;
                if (!load_elem_locked(in, r * x_sr + c * x_sc, mock_dt::f32, &v)) return CUDA_ERROR_INVALID_VALUE;
                ss += static_cast<double>(v) * static_cast<double>(v);
            }
            const float rrms = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(N)) + eps);
            if (!store_elem_locked(inv_rms, r, mock_dt::f32, rrms)) return CUDA_ERROR_INVALID_VALUE;
            for (int64_t c = 0; c < N; ++c) {
                float v = 0.0f;
                if (!load_elem_locked(in, r * x_sr + c * x_sc, mock_dt::f32, &v) ||
                    !store_elem_locked(out, r * y_sr + c * y_sc, mock_dt::f32, v * rrms)) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 12. layer_norm_persistent_kernel (weight=None, bias=None)
    if (sym == "layer_norm_persistent_kernel") {
        const CUdeviceptr in   = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr out  = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr mean = arg_as<CUdeviceptr>(p, 2);
        const CUdeviceptr rstd = arg_as<CUdeviceptr>(p, 3);
        const int64_t     M    = arg_as<int64_t>(p, 4);
        const int64_t     N    = arg_as<int64_t>(p, 5);
        const float       eps  = arg_as<float>(p, 6);
        for (int64_t r = 0; r < M; ++r) {
            double sum = 0.0;
            for (int64_t c = 0; c < N; ++c) {
                float v = 0.0f;
                if (!load_elem_locked(in, r * N + c, mock_dt::f32, &v)) return CUDA_ERROR_INVALID_VALUE;
                sum += static_cast<double>(v);
            }
            const float mu = static_cast<float>(sum / static_cast<double>(N));
            double      vs = 0.0;
            for (int64_t c = 0; c < N; ++c) {
                float v = 0.0f;
                if (!load_elem_locked(in, r * N + c, mock_dt::f32, &v)) return CUDA_ERROR_INVALID_VALUE;
                const double d = static_cast<double>(v) - static_cast<double>(mu);
                vs += d * d;
            }
            const float rs = 1.0f / std::sqrt(static_cast<float>(vs / static_cast<double>(N)) + eps);
            if (!store_elem_locked(mean, r, mock_dt::f32, mu) || !store_elem_locked(rstd, r, mock_dt::f32, rs)) {
                return CUDA_ERROR_INVALID_VALUE;
            }
            for (int64_t c = 0; c < N; ++c) {
                float v = 0.0f;
                if (!load_elem_locked(in, r * N + c, mock_dt::f32, &v) ||
                    !store_elem_locked(out, r * N + c, mock_dt::f32, (v - mu) * rs)) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 13. silu_and_mul_kernel_rank_4_f32
    if (sym == "silu_and_mul_kernel_rank_4_f32") {
        const CUdeviceptr in0 = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr in1 = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr out = arg_as<CUdeviceptr>(p, 2);
        int64_t           st0[4], st1[4], sto[4], shp[4];
        for (int k = 0; k < 4; ++k) {
            st0[k] = arg_as<int64_t>(p, 3 + k);
            st1[k] = arg_as<int64_t>(p, 7 + k);
            sto[k] = arg_as<int64_t>(p, 11 + k);
            shp[k] = arg_as<int64_t>(p, 15 + k);
        }
        const int64_t n = arg_as<int64_t>(p, 19);
        for (int64_t tid = 0; tid < n; ++tid) {
            int64_t idx[4];
            decode_c_idx4(tid, shp, idx);
            float a = 0.0f, b = 0.0f;
            if (!load_elem_locked(in0, dot4(idx, st0), mock_dt::f32, &a) ||
                !load_elem_locked(in1, dot4(idx, st1), mock_dt::f32, &b) ||
                !store_elem_locked(out, dot4(idx, sto), mock_dt::f32, (a / (1.0f + std::exp(-a))) * b)) {
                return CUDA_ERROR_INVALID_VALUE;
            }
        }
        return CUDA_SUCCESS;
    }

    // 13b. swiglu_split_flat_1d_kernel_f32
    if (sym == "swiglu_split_flat_1d_kernel_f32") {
        const CUdeviceptr gate = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr up   = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr out  = arg_as<CUdeviceptr>(p, 2);
        const int32_t     n    = arg_as<int32_t>(p, 3);
        if (n < 0) return CUDA_ERROR_INVALID_VALUE;
        for (int32_t i = 0; i < n; ++i) {
            float g = 0.0f, u = 0.0f;
            if (!load_elem_locked(gate, i, mock_dt::f32, &g) ||
                !load_elem_locked(up, i, mock_dt::f32, &u) ||
                !store_elem_locked(out, i, mock_dt::f32, (g / (1.0f + std::exp(-g))) * u)) {
                return CUDA_ERROR_INVALID_VALUE;
            }
        }
        return CUDA_SUCCESS;
    }

    // 14. swiglu_kernel
    if (sym == "swiglu_kernel") {
        const CUdeviceptr in    = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr out   = arg_as<CUdeviceptr>(p, 1);
        const int64_t     M     = arg_as<int64_t>(p, 2);
        const int64_t     H     = arg_as<int64_t>(p, 3);
        const int64_t     in_sm = arg_as<int64_t>(p, 4);
        const int64_t     in_sh = arg_as<int64_t>(p, 5);
        const int64_t     ou_sm = arg_as<int64_t>(p, 6);
        const int64_t     ou_sh = arg_as<int64_t>(p, 7);
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t h = 0; h < H; ++h) {
                float a = 0.0f, b = 0.0f;
                if (!load_elem_locked(in, m * in_sm + h * in_sh, mock_dt::f32, &a) ||
                    !load_elem_locked(in, m * in_sm + (h + H) * in_sh, mock_dt::f32, &b) ||
                    !store_elem_locked(out, m * ou_sm + h * ou_sh, mock_dt::f32, (a / (1.0f + std::exp(-a))) * b)) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 15. softmax_kernel_inner
    if (sym == "softmax_kernel_inner") {
        const CUdeviceptr out = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr in  = arg_as<CUdeviceptr>(p, 1);
        const int64_t     M   = arg_as<int64_t>(p, 2);
        const int64_t     N   = arg_as<int64_t>(p, 3);
        std::vector<float> row(static_cast<size_t>(N));
        for (int64_t r = 0; r < M; ++r) {
            float mx = -std::numeric_limits<float>::infinity();
            for (int64_t c = 0; c < N; ++c) {
                if (!load_elem_locked(in, r * N + c, mock_dt::f32, &row[static_cast<size_t>(c)])) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
                mx = std::max(mx, row[static_cast<size_t>(c)]);
            }
            double sum = 0.0;
            for (int64_t c = 0; c < N; ++c) {
                const float v = std::isinf(mx) && mx < 0.0f ? 0.0f : std::exp(row[static_cast<size_t>(c)] - mx);
                row[static_cast<size_t>(c)] = v;
                sum += static_cast<double>(v);
            }
            const float inv = sum > 0.0 ? static_cast<float>(1.0 / sum) : 0.0f;
            for (int64_t c = 0; c < N; ++c) {
                if (!store_elem_locked(out, r * N + c, mock_dt::f32, row[static_cast<size_t>(c)] * inv)) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 16. linear_kernel_<idt>_out_<odt>[_slow|_fast]
    if (starts_with(sym, "linear_kernel_")) {
        std::string rest = sym.substr(std::strlen("linear_kernel_"));
        if (rest.size() > 5 && (rest.substr(rest.size() - 5) == "_slow" || rest.substr(rest.size() - 5) == "_fast")) {
            rest = rest.substr(0, rest.size() - 5);
        }
        const size_t sep = rest.find("_out_");
        mock_dt      idt, odt;
        if (sep == std::string::npos || !parse_dt_tok(rest.substr(0, sep), &idt) ||
            !parse_dt_tok(rest.substr(sep + 5), &odt)) {
            return CUDA_ERROR_NOT_FOUND;
        }
        const CUdeviceptr inp   = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr w     = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr out   = arg_as<CUdeviceptr>(p, 3);
        const int32_t     M     = arg_as<int32_t>(p, 4);
        const int32_t     N     = arg_as<int32_t>(p, 5);
        const int32_t     K     = arg_as<int32_t>(p, 6);
        const int64_t     s_im  = arg_as<int64_t>(p, 7);
        const int64_t     s_ik  = arg_as<int64_t>(p, 8);
        const int64_t     s_wn  = arg_as<int64_t>(p, 9);
        const int64_t     s_wk  = arg_as<int64_t>(p, 10);
        const int64_t     s_om  = arg_as<int64_t>(p, 11);
        const int64_t     s_on  = arg_as<int64_t>(p, 12);
        for (int32_t m = 0; m < M; ++m) {
            for (int32_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int32_t k = 0; k < K; ++k) {
                    float a = 0.0f, b = 0.0f;
                    if (!load_elem_locked(inp, m * s_im + k * s_ik, idt, &a) ||
                        !load_elem_locked(w, n * s_wn + k * s_wk, idt, &b)) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                    acc += static_cast<double>(a) * static_cast<double>(b);
                }
                if (!store_elem_locked(out, m * s_om + n * s_on, odt, static_cast<float>(acc))) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 17. mv_kernel_<wdt>_f32
    if (starts_with(sym, "mv_kernel_")) {
        const std::string rest = sym.substr(std::strlen("mv_kernel_"));
        const size_t      sep  = rest.find("_f32");
        mock_dt           wdt;
        if (sep == std::string::npos || !parse_dt_tok(rest.substr(0, sep), &wdt)) return CUDA_ERROR_NOT_FOUND;
        const CUdeviceptr A    = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr B    = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr C    = arg_as<CUdeviceptr>(p, 2);
        const int64_t     N    = arg_as<int64_t>(p, 3);
        const int64_t     M    = arg_as<int64_t>(p, 4);
        const int64_t     s_an = arg_as<int64_t>(p, 5);
        const int64_t     s_am = arg_as<int64_t>(p, 6);
        const int64_t     s_bm = arg_as<int64_t>(p, 7);
        const int64_t     s_cn = arg_as<int64_t>(p, 8);
        for (int64_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int64_t m = 0; m < M; ++m) {
                float a = 0.0f, b = 0.0f;
                if (!load_elem_locked(A, n * s_an + m * s_am, wdt, &a) ||
                    !load_elem_locked(B, m * s_bm, mock_dt::f32, &b)) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
                acc += static_cast<double>(a) * static_cast<double>(b);
            }
            if (!store_elem_locked(C, n * s_cn, mock_dt::f32, static_cast<float>(acc))) {
                return CUDA_ERROR_INVALID_VALUE;
            }
        }
        return CUDA_SUCCESS;
    }

    // 17b. mv_ws_valu_kernel_<dt>_m<bm>_bn<bn>[_full|_dropm]
    if (starts_with(sym, "mv_ws_valu_kernel_")) {
        char dt_buf[16] = {};
        int  bm = 0, bn = 0;
        if (std::sscanf(sym.c_str(), "mv_ws_valu_kernel_%15[^_]_m%d_bn%d", dt_buf, &bm, &bn) != 3 ||
            bm <= 0 || bn <= 0) {
            return CUDA_ERROR_NOT_FOUND;
        }
        mock_dt wdt;
        if (!parse_dt_tok(dt_buf, &wdt) || (wdt != mock_dt::f16 && wdt != mock_dt::bf16)) {
            return CUDA_ERROR_NOT_FOUND;
        }
        const CUdeviceptr W = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr X = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr Y = arg_as<CUdeviceptr>(p, 2);
        int32_t           M = 1, N = 0, K = 0;
        int64_t           stride_wn = 0, stride_xm = 0, stride_ym = 0;
        if (bm == 1 && !ends_with(sym, "_full")) {
            // 6-arg dropped form (+ 2 scratch): W, X, Y, N, K, stride_wn
            M         = 1;
            N         = arg_as<int32_t>(p, 3);
            K         = arg_as<int32_t>(p, 4);
            stride_wn = arg_as<int64_t>(p, 5);
        } else if (bm >= 2 && ends_with(sym, "_dropm")) {
            // 8-arg dropped-M form (+ 2 scratch): W, X, Y, N, K, stride_wn, stride_xm, stride_ym
            M         = bm;
            N         = arg_as<int32_t>(p, 3);
            K         = arg_as<int32_t>(p, 4);
            stride_wn = arg_as<int64_t>(p, 5);
            stride_xm = arg_as<int64_t>(p, 6);
            stride_ym = arg_as<int64_t>(p, 7);
        } else {
            // Full 9-arg form (+ 2 scratch): W, X, Y, M, N, K, stride_wn, stride_xm, stride_ym
            M         = arg_as<int32_t>(p, 3);
            N         = arg_as<int32_t>(p, 4);
            K         = arg_as<int32_t>(p, 5);
            stride_wn = arg_as<int64_t>(p, 6);
            stride_xm = arg_as<int64_t>(p, 7);
            stride_ym = arg_as<int64_t>(p, 8);
        }
        if (M <= 0 || M > bm || N <= 0 || K <= 0) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        const unsigned int expected_gx = static_cast<unsigned int>((N + bn - 1) / bn);
        if (gx != expected_gx || gy != 1u || gz != 1u) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        for (int32_t m = 0; m < M; ++m) {
            for (int32_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int32_t k = 0; k < K; ++k) {
                    float wv = 0.0f, xv = 0.0f;
                    if (!load_elem_locked(W, static_cast<int64_t>(n) * stride_wn + k, wdt, &wv) ||
                        !load_elem_locked(X, static_cast<int64_t>(m) * stride_xm + k, mock_dt::f32, &xv)) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                    acc += static_cast<double>(wv) * static_cast<double>(xv);
                }
                if (!store_elem_locked(Y, static_cast<int64_t>(m) * stride_ym + n, mock_dt::f32,
                                       static_cast<float>(acc))) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 18. bmm_kernel_<idt>_out_f32
    if (starts_with(sym, "bmm_kernel_")) {
        const std::string rest = sym.substr(std::strlen("bmm_kernel_"));
        const size_t      sep  = rest.find("_out_f32");
        mock_dt           idt;
        if (sep == std::string::npos || !parse_dt_tok(rest.substr(0, sep), &idt)) return CUDA_ERROR_NOT_FOUND;
        const CUdeviceptr A    = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr B    = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr O    = arg_as<CUdeviceptr>(p, 2);
        const int32_t     M    = arg_as<int32_t>(p, 3);
        const int32_t     N    = arg_as<int32_t>(p, 4);
        const int32_t     K    = arg_as<int32_t>(p, 5);
        const int64_t     s_ab = arg_as<int64_t>(p, 6);
        const int64_t     s_am = arg_as<int64_t>(p, 7);
        const int64_t     s_ak = arg_as<int64_t>(p, 8);
        const int64_t     s_bb = arg_as<int64_t>(p, 9);
        const int64_t     s_bk = arg_as<int64_t>(p, 10);
        const int64_t     s_bn = arg_as<int64_t>(p, 11);
        const int64_t     s_ob = arg_as<int64_t>(p, 12);
        const int64_t     s_om = arg_as<int64_t>(p, 13);
        const int64_t     s_on = arg_as<int64_t>(p, 14);
        for (int64_t b = 0; b < static_cast<int64_t>(gz); ++b) {
            for (int32_t m = 0; m < M; ++m) {
                for (int32_t n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int32_t k = 0; k < K; ++k) {
                        float va = 0.0f, vb = 0.0f;
                        if (!load_elem_locked(A, b * s_ab + m * s_am + k * s_ak, idt, &va) ||
                            !load_elem_locked(B, b * s_bb + k * s_bk + n * s_bn, idt, &vb)) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                        acc += static_cast<double>(va) * static_cast<double>(vb);
                    }
                    if (!store_elem_locked(O, b * s_ob + m * s_om + n * s_on, mock_dt::f32, static_cast<float>(acc))) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 19. index_2d_kernel_<dt>_<i32|i64>
    if (starts_with(sym, "index_2d_kernel_")) {
        const std::string rest   = sym.substr(std::strlen("index_2d_kernel_"));
        const size_t      sep    = rest.rfind('_');
        mock_dt           dt;
        if (sep == std::string::npos || !parse_dt_tok(rest.substr(0, sep), &dt)) return CUDA_ERROR_NOT_FOUND;
        const bool        is_i64 = (rest.substr(sep + 1) == "i64");
        const CUdeviceptr inp    = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr idxp   = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr out    = arg_as<CUdeviceptr>(p, 2);
        const int64_t     in_sh0 = arg_as<int64_t>(p, 3);
        const int64_t     in_st0 = arg_as<int64_t>(p, 6);
        const int64_t     in_st1 = arg_as<int64_t>(p, 7);
        const int64_t     id_st0 = arg_as<int64_t>(p, 8);
        const int64_t     ou_st0 = arg_as<int64_t>(p, 9);
        const int64_t     ou_st1 = arg_as<int64_t>(p, 10);
        const int64_t     M      = arg_as<int64_t>(p, 11);
        const int64_t     N      = arg_as<int64_t>(p, 12);
        for (int64_t m = 0; m < M; ++m) {
            int64_t r = 0;
            if (!load_idx_locked(idxp, m * id_st0, is_i64, &r)) return CUDA_ERROR_INVALID_VALUE;
            if (r < 0 || r >= in_sh0) continue;
            for (int64_t c = 0; c < N; ++c) {
                float v = 0.0f;
                if (!load_elem_locked(inp, r * in_st0 + c * in_st1, dt, &v) ||
                    !store_elem_locked(out, m * ou_st0 + c * ou_st1, dt, v)) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 20. _index_copy_row_kernel_<dt>_<i32|i64>
    if (starts_with(sym, "_index_copy_row_kernel_")) {
        const std::string rest   = sym.substr(std::strlen("_index_copy_row_kernel_"));
        const size_t      sep    = rest.rfind('_');
        mock_dt           dt;
        if (sep == std::string::npos || !parse_dt_tok(rest.substr(0, sep), &dt)) return CUDA_ERROR_NOT_FOUND;
        const bool        is_i64   = (rest.substr(sep + 1) == "i64");
        const CUdeviceptr inp      = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr src      = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr idxp     = arg_as<CUdeviceptr>(p, 2);
        const int64_t     dim_size = arg_as<int64_t>(p, 3);
        const int64_t     L        = arg_as<int64_t>(p, 4);
        const int64_t     inner    = arg_as<int64_t>(p, 5);
        for (int64_t o = 0; o < static_cast<int64_t>(gz); ++o) {
            for (int64_t i = 0; i < L; ++i) {
                int64_t idx = 0;
                if (!load_idx_locked(idxp, i, is_i64, &idx)) return CUDA_ERROR_INVALID_VALUE;
                for (int64_t t = 0; t < inner; ++t) {
                    float v = 0.0f;
                    if (!load_elem_locked(src, (o * L + i) * inner + t, dt, &v) ||
                        !store_elem_locked(inp, (o * dim_size + idx) * inner + t, dt, v)) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 21. _cat_copy_kernel_<dt>
    if (starts_with(sym, "_cat_copy_kernel_")) {
        mock_dt dt;
        if (!parse_dt_tok(sym.substr(std::strlen("_cat_copy_kernel_")), &dt)) return CUDA_ERROR_NOT_FOUND;
        const CUdeviceptr inp            = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr out            = arg_as<CUdeviceptr>(p, 1);
        const int64_t     L              = arg_as<int64_t>(p, 2);
        const int64_t     out_base       = arg_as<int64_t>(p, 3);
        const int64_t     out_row_stride = arg_as<int64_t>(p, 4);
        const int64_t     qblocks        = (L + 511) / 512;
        const int64_t     outer          = qblocks > 0 ? static_cast<int64_t>(gx) / qblocks : 0;
        for (int64_t r = 0; r < outer; ++r) {
            for (int64_t q = 0; q < L; ++q) {
                float v = 0.0f;
                if (!load_elem_locked(inp, r * L + q, dt, &v) ||
                    !store_elem_locked(out, out_base + r * out_row_stride + q, dt, v)) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 22. _cat_general_kernel_<dt>
    if (starts_with(sym, "_cat_general_kernel_")) {
        mock_dt dt;
        if (!parse_dt_tok(sym.substr(std::strlen("_cat_general_kernel_")), &dt)) return CUDA_ERROR_NOT_FOUND;
        const CUdeviceptr inp            = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr out            = arg_as<CUdeviceptr>(p, 1);
        const int64_t     out_base       = arg_as<int64_t>(p, 2);
        const int64_t     out_row_stride = arg_as<int64_t>(p, 3);
        const int64_t     L              = arg_as<int64_t>(p, 4);
        const int64_t     outer          = arg_as<int64_t>(p, 5);
        int64_t           sz[8], st[8];
        for (int j = 0; j < 8; ++j) {
            sz[j] = arg_as<int64_t>(p, 6 + j);
            st[j] = arg_as<int64_t>(p, 14 + j);
        }
        for (int64_t r = 0; r < outer; ++r) {
            for (int64_t q = 0; q < L; ++q) {
                int64_t uu     = r * L + q;
                int64_t in_off = 0;
                for (int j = 7; j >= 0; --j) {
                    in_off += (uu % sz[j]) * st[j];
                    uu /= sz[j];
                }
                float v = 0.0f;
                if (!load_elem_locked(inp, in_off, dt, &v) ||
                    !store_elem_locked(out, out_base + r * out_row_stride + q, dt, v)) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 23. apply_rotary_pos_emb_<dt>_<normal|neox>_d<hd>_h<nh>
    if (starts_with(sym, "apply_rotary_pos_emb_")) {
        char    dt_buf[16] = {}, mode_buf[16] = {};
        int     hd = 0, nh = 0;
        if (std::sscanf(sym.c_str(), "apply_rotary_pos_emb_%15[^_]_%15[^_]_d%d_h%d",
                        dt_buf, mode_buf, &hd, &nh) != 4) {
            return CUDA_ERROR_NOT_FOUND;
        }
        mock_dt dt;
        if (!parse_dt_tok(dt_buf, &dt)) return CUDA_ERROR_NOT_FOUND;
        const bool        interleaved = (std::strcmp(mode_buf, "normal") == 0);
        const CUdeviceptr oq_ptr      = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr q_ptr       = arg_as<CUdeviceptr>(p, 2);
        const CUdeviceptr cos_ptr     = arg_as<CUdeviceptr>(p, 4);
        const CUdeviceptr sin_ptr     = arg_as<CUdeviceptr>(p, 5);
        const CUdeviceptr pos_ptr     = arg_as<CUdeviceptr>(p, 6);
        const int64_t     q_ss        = arg_as<int64_t>(p, 7);
        const int64_t     q_sh        = arg_as<int64_t>(p, 8);
        const int64_t     q_sd        = arg_as<int64_t>(p, 9);
        const int64_t     oq_ss       = arg_as<int64_t>(p, 13);
        const int64_t     oq_sh       = arg_as<int64_t>(p, 14);
        const int64_t     oq_sd       = arg_as<int64_t>(p, 15);
        const int64_t     p_ss        = arg_as<int64_t>(p, 19);
        const int64_t     cos_ss      = arg_as<int64_t>(p, 20);
        const int64_t     sin_ss      = arg_as<int64_t>(p, 21);
        const int64_t     seq         = static_cast<int64_t>(gx);
        std::vector<float> q_row(static_cast<size_t>(hd));
        for (int64_t s = 0; s < seq; ++s) {
            int64_t pos_id = 0;
            if (!load_idx_locked(pos_ptr, s * p_ss, false, &pos_id)) return CUDA_ERROR_INVALID_VALUE;
            for (int h = 0; h < nh; ++h) {
                for (int d = 0; d < hd; ++d) {
                    if (!load_elem_locked(q_ptr, s * q_ss + h * q_sh + d * q_sd, dt, &q_row[static_cast<size_t>(d)])) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                }
                for (int d = 0; d < hd; ++d) {
                    const int   pair_idx = interleaved ? (d / 2) : (d % (hd / 2));
                    const int   rot_idx  = interleaved ? ((d % 2 == 0) ? (d + 1) : (d - 1)) : ((d + hd / 2) % hd);
                    float       c = 0.0f, sn = 0.0f;
                    if (!load_elem_locked(cos_ptr, pos_id * cos_ss + pair_idx, mock_dt::f32, &c) ||
                        !load_elem_locked(sin_ptr, pos_id * sin_ss + pair_idx, mock_dt::f32, &sn)) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                    const bool  neg_sin = interleaved ? (d % 2 == 0) : (rot_idx >= hd / 2);
                    const float y       = q_row[static_cast<size_t>(d)] * c +
                                          q_row[static_cast<size_t>(rot_idx)] * (neg_sin ? -sn : sn);
                    if (!store_elem_locked(oq_ptr, s * oq_ss + h * oq_sh + d * oq_sd, dt, y)) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 24. _attn_fwd_prefill_<kdt>_d<hd>_g<gh>_<nomask|mf16|mf32>
    if (starts_with(sym, "_attn_fwd_prefill_")) {
        char kdt_buf[16] = {}, mtag[16] = {};
        int  hd = 0, gh = 0;
        if (std::sscanf(sym.c_str(), "_attn_fwd_prefill_%15[^_]_d%d_g%d_%15s", kdt_buf, &hd, &gh, mtag) != 4) {
            return CUDA_ERROR_NOT_FOUND;
        }
        mock_dt kdt, mdt = mock_dt::f16;
        if (!parse_dt_tok(kdt_buf, &kdt)) return CUDA_ERROR_NOT_FOUND;
        const bool has_mask = (std::strcmp(mtag, "nomask") != 0);
        if (has_mask && !parse_dt_tok(std::string(mtag).substr(1), &mdt)) return CUDA_ERROR_NOT_FOUND;

        const CUdeviceptr Q       = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr K       = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr V       = arg_as<CUdeviceptr>(p, 2);
        const CUdeviceptr mask    = arg_as<CUdeviceptr>(p, 3);
        const float       sm      = arg_as<float>(p, 4);
        const CUdeviceptr M_out   = arg_as<CUdeviceptr>(p, 5);
        const CUdeviceptr Out     = arg_as<CUdeviceptr>(p, 6);
        const int64_t     sq_b    = arg_as<int64_t>(p, 7),  sq_h = arg_as<int64_t>(p, 8),  sq_s = arg_as<int64_t>(p, 9),  sq_d = arg_as<int64_t>(p, 10);
        const int64_t     sk_b    = arg_as<int64_t>(p, 11), sk_h = arg_as<int64_t>(p, 12), sk_s = arg_as<int64_t>(p, 13), sk_d = arg_as<int64_t>(p, 14);
        const int64_t     sv_s    = arg_as<int64_t>(p, 17), sv_d = arg_as<int64_t>(p, 18);
        const int64_t     sm_b    = arg_as<int64_t>(p, 19), sm_h = arg_as<int64_t>(p, 20), sm_q = arg_as<int64_t>(p, 21), sm_k = arg_as<int64_t>(p, 22);
        const int64_t     so_b    = arg_as<int64_t>(p, 23), so_h = arg_as<int64_t>(p, 24), so_s = arg_as<int64_t>(p, 25), so_d = arg_as<int64_t>(p, 26);
        const int32_t     Z       = arg_as<int32_t>(p, 27);
        const int32_t     hq      = arg_as<int32_t>(p, 28);
        const int32_t     q_ctx   = arg_as<int32_t>(p, 30);
        const int32_t     kv_ctx  = arg_as<int32_t>(p, 31);

        std::vector<float> scores(static_cast<size_t>(kv_ctx));
        std::vector<float> acc(static_cast<size_t>(hd));
        for (int32_t b = 0; b < Z; ++b) {
            for (int32_t h = 0; h < hq; ++h) {
                const int32_t hkv = h / gh;
                const int64_t kv_off = b * sk_b + hkv * sk_h;
                for (int32_t qi = 0; qi < q_ctx; ++qi) {
                    float mx = -std::numeric_limits<float>::infinity();
                    for (int32_t ki = 0; ki < kv_ctx; ++ki) {
                        double dot = 0.0;
                        for (int d = 0; d < hd; ++d) {
                            float qv = 0.0f, kv = 0.0f;
                            if (!load_elem_locked(Q, b * sq_b + h * sq_h + qi * sq_s + d * sq_d, kdt, &qv) ||
                                !load_elem_locked(K, kv_off + ki * sk_s + d * sk_d, kdt, &kv)) {
                                return CUDA_ERROR_INVALID_VALUE;
                            }
                            dot += static_cast<double>(qv) * static_cast<double>(kv);
                        }
                        float s = static_cast<float>(dot) * sm;
                        if (has_mask) {
                            float mv = 0.0f;
                            if (!load_elem_locked(mask, b * sm_b + h * sm_h + qi * sm_q + ki * sm_k, mdt, &mv)) {
                                return CUDA_ERROR_INVALID_VALUE;
                            }
                            s += mv;
                        }
                        scores[static_cast<size_t>(ki)] = s;
                        mx                              = std::max(mx, s);
                    }
                    double l = 0.0;
                    for (int32_t ki = 0; ki < kv_ctx; ++ki) {
                        const float pv = std::isinf(mx) && mx < 0.0f ? 0.0f : std::exp(scores[static_cast<size_t>(ki)] - mx);
                        scores[static_cast<size_t>(ki)] = pv;
                        l += static_cast<double>(pv);
                    }
                    std::fill(acc.begin(), acc.end(), 0.0f);
                    for (int32_t ki = 0; ki < kv_ctx; ++ki) {
                        const float pv = scores[static_cast<size_t>(ki)];
                        for (int d = 0; d < hd; ++d) {
                            float vv = 0.0f;
                            if (!load_elem_locked(V, kv_off + ki * sv_s + d * sv_d, kdt, &vv)) {
                                return CUDA_ERROR_INVALID_VALUE;
                            }
                            acc[static_cast<size_t>(d)] += pv * vv;
                        }
                    }
                    const float inv_l = l > 0.0 ? static_cast<float>(1.0 / l) : 0.0f;
                    if (!store_elem_locked(M_out, (b * hq + h) * q_ctx + qi, mock_dt::f32, mx)) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                    for (int d = 0; d < hd; ++d) {
                        if (!store_elem_locked(Out, b * so_b + h * so_h + qi * so_s + d * so_d, mock_dt::f32,
                                               acc[static_cast<size_t>(d)] * inv_l)) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                    }
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 25. _attn_decode_splitk_<kdt>_d<hd>_g<gh>_sk<sk>
    if (starts_with(sym, "_attn_decode_splitk_")) {
        char kdt_buf[16] = {};
        int  hd = 0, gh = 0, sk = 0;
        if (std::sscanf(sym.c_str(), "_attn_decode_splitk_%15[^_]_d%d_g%d_sk%d", kdt_buf, &hd, &gh, &sk) != 4) {
            return CUDA_ERROR_NOT_FOUND;
        }
        mock_dt kdt;
        if (!parse_dt_tok(kdt_buf, &kdt)) return CUDA_ERROR_NOT_FOUND;

        const CUdeviceptr Q      = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr K      = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr V      = arg_as<CUdeviceptr>(p, 2);
        const float       sm     = arg_as<float>(p, 3);
        const CUdeviceptr O_part = arg_as<CUdeviceptr>(p, 4);
        const CUdeviceptr L_part = arg_as<CUdeviceptr>(p, 5);
        const CUdeviceptr M_part = arg_as<CUdeviceptr>(p, 6);
        const int64_t     sq_b   = arg_as<int64_t>(p, 7),  sq_h = arg_as<int64_t>(p, 8),  sq_d = arg_as<int64_t>(p, 9);
        const int64_t     sk_b   = arg_as<int64_t>(p, 10), sk_h = arg_as<int64_t>(p, 11), sk_s = arg_as<int64_t>(p, 12), sk_d = arg_as<int64_t>(p, 13);
        const int64_t     sv_b   = arg_as<int64_t>(p, 14), sv_h = arg_as<int64_t>(p, 15), sv_s = arg_as<int64_t>(p, 16), sv_d = arg_as<int64_t>(p, 17);
        const int64_t     op_b   = arg_as<int64_t>(p, 18), op_h = arg_as<int64_t>(p, 19), op_s = arg_as<int64_t>(p, 20), op_d = arg_as<int64_t>(p, 21);
        const int32_t     Z      = arg_as<int32_t>(p, 22);
        const int32_t     hq     = arg_as<int32_t>(p, 23);
        const int32_t     kv_ctx = arg_as<int32_t>(p, 25);

        const int32_t      kv_per = (kv_ctx + sk - 1) / sk;
        std::vector<float> qv(static_cast<size_t>(hd));
        std::vector<float> acc(static_cast<size_t>(hd));
        for (int32_t b = 0; b < Z; ++b) {
            for (int32_t h = 0; h < hq; ++h) {
                const int32_t hkv = h / gh;
                for (int d = 0; d < hd; ++d) {
                    if (!load_elem_locked(Q, b * sq_b + h * sq_h + d * sq_d, mock_dt::f32, &qv[static_cast<size_t>(d)])) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                }
                for (int sp = 0; sp < sk; ++sp) {
                    const int32_t k0 = sp * kv_per;
                    const int32_t k1 = std::min(k0 + kv_per, kv_ctx);
                    float         m_i = -std::numeric_limits<float>::infinity();
                    float         l_i = 0.0f;
                    std::fill(acc.begin(), acc.end(), 0.0f);
                    for (int32_t ki = k0; ki < k1; ++ki) {
                        double dot = 0.0;
                        for (int d = 0; d < hd; ++d) {
                            float kv = 0.0f;
                            if (!load_elem_locked(K, b * sk_b + hkv * sk_h + ki * sk_s + d * sk_d, kdt, &kv)) {
                                return CUDA_ERROR_INVALID_VALUE;
                            }
                            dot += static_cast<double>(qv[static_cast<size_t>(d)]) * static_cast<double>(kv);
                        }
                        const float s     = static_cast<float>(dot) * sm * 1.4426950408889634f;
                        const float m_new = std::max(m_i, s);
                        const float alpha = std::isinf(m_i) && m_i < 0.0f ? 0.0f : std::exp2(m_i - m_new);
                        const float pv    = std::exp2(s - m_new);
                        l_i               = l_i * alpha + pv;
                        for (int d = 0; d < hd; ++d) {
                            float vv = 0.0f;
                            if (!load_elem_locked(V, b * sv_b + hkv * sv_h + ki * sv_s + d * sv_d, kdt, &vv)) {
                                return CUDA_ERROR_INVALID_VALUE;
                            }
                            acc[static_cast<size_t>(d)] = acc[static_cast<size_t>(d)] * alpha + pv * vv;
                        }
                        m_i = m_new;
                    }
                    const int64_t lm_off = b * (hq * sk) + h * sk + sp;
                    if (!store_elem_locked(L_part, lm_off, mock_dt::f32, l_i) ||
                        !store_elem_locked(M_part, lm_off, mock_dt::f32, m_i)) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                    for (int d = 0; d < hd; ++d) {
                        if (!store_elem_locked(O_part, b * op_b + h * op_h + sp * op_s + d * op_d, mock_dt::f32,
                                               acc[static_cast<size_t>(d)])) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                    }
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 26. _attn_decode_reduce_d<hd>_sk<sk>
    if (starts_with(sym, "_attn_decode_reduce_")) {
        int hd = 0, sk = 0;
        if (std::sscanf(sym.c_str(), "_attn_decode_reduce_d%d_sk%d", &hd, &sk) != 2) {
            return CUDA_ERROR_NOT_FOUND;
        }
        const CUdeviceptr O_part = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr L_part = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr M_part = arg_as<CUdeviceptr>(p, 2);
        const CUdeviceptr Out    = arg_as<CUdeviceptr>(p, 3);
        const int64_t     op_b   = arg_as<int64_t>(p, 5),  op_h = arg_as<int64_t>(p, 6),  op_s = arg_as<int64_t>(p, 7),  op_d = arg_as<int64_t>(p, 8);
        const int64_t     so_b   = arg_as<int64_t>(p, 9),  so_h = arg_as<int64_t>(p, 10), so_d = arg_as<int64_t>(p, 12);
        const int32_t     hq     = arg_as<int32_t>(p, 13);
        const int32_t     Z      = hq > 0 ? static_cast<int32_t>(gx) / hq : 0;

        std::vector<float> acc(static_cast<size_t>(hd));
        for (int32_t b = 0; b < Z; ++b) {
            for (int32_t h = 0; h < hq; ++h) {
                float m_glob = -std::numeric_limits<float>::infinity();
                for (int sp = 0; sp < sk; ++sp) {
                    float mp = 0.0f;
                    if (!load_elem_locked(M_part, b * (hq * sk) + h * sk + sp, mock_dt::f32, &mp)) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                    m_glob = std::max(m_glob, mp);
                }
                float l_glob = 0.0f;
                std::fill(acc.begin(), acc.end(), 0.0f);
                for (int sp = 0; sp < sk; ++sp) {
                    float mp = 0.0f, lp = 0.0f;
                    if (!load_elem_locked(M_part, b * (hq * sk) + h * sk + sp, mock_dt::f32, &mp) ||
                        !load_elem_locked(L_part, b * (hq * sk) + h * sk + sp, mock_dt::f32, &lp)) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                    const float alpha = std::isinf(mp) && mp < 0.0f ? 0.0f : std::exp2(mp - m_glob);
                    l_glob += lp * alpha;
                    for (int d = 0; d < hd; ++d) {
                        float po = 0.0f;
                        if (!load_elem_locked(O_part, b * op_b + h * op_h + sp * op_s + d * op_d, mock_dt::f32, &po)) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                        acc[static_cast<size_t>(d)] += po * alpha;
                    }
                }
                const float inv_l = l_glob > 0.0f ? (1.0f / l_glob) : 0.0f;
                for (int d = 0; d < hd; ++d) {
                    if (!store_elem_locked(Out, b * so_b + h * so_h + d * so_d, mock_dt::f32,
                                           acc[static_cast<size_t>(d)] * inv_l)) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 26b. masked_attn_decode_splitk_<kv_dt>_<m_dt|nomask>_d<hd>_g<gh>_sk<sk>
    if (starts_with(sym, "masked_attn_decode_splitk_")) {
        char kdt_buf[16] = {}, mtag[16] = {};
        int  hd = 0, gh = 0, sk = 0;
        if (std::sscanf(sym.c_str(), "masked_attn_decode_splitk_%15[^_]_%15[^_]_d%d_g%d_sk%d",
                        kdt_buf, mtag, &hd, &gh, &sk) != 5 ||
            hd <= 0 || gh <= 0 || sk <= 0) {
            return CUDA_ERROR_NOT_FOUND;
        }
        mock_dt kdt, mdt = mock_dt::f16;
        if (!parse_dt_tok(kdt_buf, &kdt)) return CUDA_ERROR_NOT_FOUND;
        const bool has_mask = (std::strcmp(mtag, "nomask") != 0);
        if (has_mask) {
            const std::string mtok = (mtag[0] == 'm') ? std::string(mtag + 1) : std::string(mtag);
            if (!parse_dt_tok(mtok, &mdt)) return CUDA_ERROR_NOT_FOUND;
        }

        const CUdeviceptr Q      = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr K      = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr V      = arg_as<CUdeviceptr>(p, 2);
        const CUdeviceptr mask   = arg_as<CUdeviceptr>(p, 3);
        const float       sm     = arg_as<float>(p, 4);
        const CUdeviceptr O_part = arg_as<CUdeviceptr>(p, 5);
        const CUdeviceptr L_part = arg_as<CUdeviceptr>(p, 6);
        const CUdeviceptr M_part = arg_as<CUdeviceptr>(p, 7);
        const int64_t     sq_b   = arg_as<int64_t>(p, 8),  sq_h = arg_as<int64_t>(p, 9),  sq_s = arg_as<int64_t>(p, 10);
        const int64_t     sk_b   = arg_as<int64_t>(p, 11), sk_h = arg_as<int64_t>(p, 12), sk_s = arg_as<int64_t>(p, 13);
        const int64_t     sv_b   = arg_as<int64_t>(p, 14), sv_h = arg_as<int64_t>(p, 15), sv_s = arg_as<int64_t>(p, 16);
        const int64_t     sm_b   = arg_as<int64_t>(p, 17), sm_h = arg_as<int64_t>(p, 18), sm_q = arg_as<int64_t>(p, 19), sm_kv = arg_as<int64_t>(p, 20);
        const int32_t     Z      = arg_as<int32_t>(p, 21);
        const int32_t     hq     = arg_as<int32_t>(p, 22);
        const int32_t     q_ctx  = arg_as<int32_t>(p, 23);
        const int32_t     kv_ctx = arg_as<int32_t>(p, 24);

        if (Z <= 0 || hq <= 0 || q_ctx <= 0 || kv_ctx <= 0 || (hq % gh) != 0) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        const int64_t qh_total = static_cast<int64_t>(Z) * static_cast<int64_t>(hq);
        const int64_t total_qh = static_cast<int64_t>(q_ctx) * qh_total;
        if (gx != static_cast<unsigned int>(sk) || gy != static_cast<unsigned int>(total_qh) || gz != 1u) {
            return CUDA_ERROR_INVALID_VALUE;
        }

        const int32_t      block_kv        = (hd == 256) ? 32 : 64;
        const int32_t      n_tiles         = (kv_ctx + block_kv - 1) / block_kv;
        const int32_t      tiles_per_split = (n_tiles + sk - 1) / sk;
        std::vector<float> qv(static_cast<size_t>(hd));
        std::vector<float> acc(static_cast<size_t>(hd));
        std::vector<float> m_vals(static_cast<size_t>(block_kv));
        std::vector<float> scores(static_cast<size_t>(block_kv));

        for (int64_t pid_qh = 0; pid_qh < total_qh; ++pid_qh) {
            const int64_t q_idx      = pid_qh / qh_total;
            const int64_t rem        = pid_qh % qh_total;
            const int64_t batch_id   = rem / hq;
            const int64_t head_id    = rem % hq;
            const int64_t kv_head_id = head_id / gh;

            const int64_t q_base = batch_id * sq_b + head_id * sq_h + q_idx * sq_s;
            for (int d = 0; d < hd; ++d) {
                if (!load_elem_locked(Q, q_base + d, mock_dt::f32, &qv[static_cast<size_t>(d)])) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
            }
            const int64_t k_base = batch_id * sk_b + kv_head_id * sk_h;
            const int64_t v_base = batch_id * sv_b + kv_head_id * sv_h;
            const int64_t m_base = batch_id * sm_b + head_id * sm_h + q_idx * sm_q;

            for (int pid_s = 0; pid_s < sk; ++pid_s) {
                const int32_t t_start = pid_s * tiles_per_split;
                const int32_t t_end   = std::min(t_start + tiles_per_split, n_tiles);
                float         m_i     = -std::numeric_limits<float>::infinity();
                float         l_i     = 0.0f;
                std::fill(acc.begin(), acc.end(), 0.0f);

                for (int32_t tb = t_start; tb < t_end; ++tb) {
                    const int32_t k0  = tb * block_kv;
                    const int32_t k1  = std::min(k0 + block_kv, kv_ctx);
                    const int32_t len = k1 - k0;
                    if (len <= 0) {
                        continue;
                    }
                    if (has_mask) {
                        float max_m = -std::numeric_limits<float>::infinity();
                        for (int32_t i = 0; i < len; ++i) {
                            float mv = 0.0f;
                            if (!load_elem_locked(mask, m_base + static_cast<int64_t>(k0 + i) * sm_kv, mdt, &mv)) {
                                return CUDA_ERROR_INVALID_VALUE;
                            }
                            m_vals[static_cast<size_t>(i)] = mv;
                            if (mv > max_m) {
                                max_m = mv;
                            }
                        }
                        if (!(max_m > -1e30f)) {
                            continue;
                        }
                    }

                    float tile_max = -std::numeric_limits<float>::infinity();
                    for (int32_t i = 0; i < len; ++i) {
                        const int32_t ki  = k0 + i;
                        double        dot = 0.0;
                        for (int d = 0; d < hd; ++d) {
                            float kv = 0.0f;
                            if (!load_elem_locked(K, k_base + static_cast<int64_t>(ki) * sk_s + d, kdt, &kv)) {
                                return CUDA_ERROR_INVALID_VALUE;
                            }
                            dot += static_cast<double>(qv[static_cast<size_t>(d)]) * static_cast<double>(kv);
                        }
                        float s = static_cast<float>(dot) * sm;
                        if (has_mask) {
                            s += m_vals[static_cast<size_t>(i)];
                        }
                        scores[static_cast<size_t>(i)] = s;
                        if (s > tile_max) {
                            tile_max = s;
                        }
                    }

                    if (tile_max > -1e30f) {
                        const float m_new = std::max(m_i, tile_max);
                        const float alpha = (m_i > -1e30f) ? std::exp(m_i - m_new) : 0.0f;
                        for (int d = 0; d < hd; ++d) {
                            acc[static_cast<size_t>(d)] *= alpha;
                        }
                        l_i *= alpha;
                        for (int32_t i = 0; i < len; ++i) {
                            const float s  = scores[static_cast<size_t>(i)];
                            const float pv = (s > -1e30f) ? std::exp(s - m_new) : 0.0f;
                            l_i += pv;
                            const int32_t ki = k0 + i;
                            for (int d = 0; d < hd; ++d) {
                                float vv = 0.0f;
                                if (!load_elem_locked(V, v_base + static_cast<int64_t>(ki) * sv_s + d, kdt, &vv)) {
                                    return CUDA_ERROR_INVALID_VALUE;
                                }
                                acc[static_cast<size_t>(d)] += pv * vv;
                            }
                        }
                        m_i = m_new;
                    }
                }

                const int64_t slot = pid_qh * static_cast<int64_t>(sk) + static_cast<int64_t>(pid_s);
                if (!store_elem_locked(L_part, slot, mock_dt::f32, l_i) ||
                    !store_elem_locked(M_part, slot, mock_dt::f32, m_i)) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
                for (int d = 0; d < hd; ++d) {
                    if (!store_elem_locked(O_part, slot * static_cast<int64_t>(hd) + d, mock_dt::f32,
                                           acc[static_cast<size_t>(d)])) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 26b2. masked_attn_decode_gqa_splitk_<kv_dt>_<m_dt|nomask>_d<hd>_g<gh>_sk<sk>
    if (starts_with(sym, "masked_attn_decode_gqa_splitk_")) {
        char kdt_buf[16] = {}, mtag[16] = {};
        int  hd = 0, gh = 0, sk = 0;
        if (std::sscanf(sym.c_str(), "masked_attn_decode_gqa_splitk_%15[^_]_%15[^_]_d%d_g%d_sk%d",
                        kdt_buf, mtag, &hd, &gh, &sk) != 5 ||
            hd <= 0 || gh <= 0 || sk <= 0) {
            return CUDA_ERROR_NOT_FOUND;
        }
        mock_dt kdt, mdt = mock_dt::f16;
        if (!parse_dt_tok(kdt_buf, &kdt)) return CUDA_ERROR_NOT_FOUND;
        const bool has_mask = (std::strcmp(mtag, "nomask") != 0);
        if (has_mask) {
            const std::string mtok = (mtag[0] == 'm') ? std::string(mtag + 1) : std::string(mtag);
            if (!parse_dt_tok(mtok, &mdt)) return CUDA_ERROR_NOT_FOUND;
        }

        const CUdeviceptr Q      = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr K      = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr V      = arg_as<CUdeviceptr>(p, 2);
        const CUdeviceptr mask   = arg_as<CUdeviceptr>(p, 3);
        const float       sm     = arg_as<float>(p, 4);
        const CUdeviceptr O_part = arg_as<CUdeviceptr>(p, 5);
        const CUdeviceptr L_part = arg_as<CUdeviceptr>(p, 6);
        const CUdeviceptr M_part = arg_as<CUdeviceptr>(p, 7);
        const int64_t     sq_b   = arg_as<int64_t>(p, 8),  sq_h = arg_as<int64_t>(p, 9),  sq_s = arg_as<int64_t>(p, 10);
        const int64_t     sk_b   = arg_as<int64_t>(p, 11), sk_h = arg_as<int64_t>(p, 12), sk_s = arg_as<int64_t>(p, 13);
        const int64_t     sv_b   = arg_as<int64_t>(p, 14), sv_h = arg_as<int64_t>(p, 15), sv_s = arg_as<int64_t>(p, 16);
        const int64_t     sm_b   = arg_as<int64_t>(p, 17), sm_q = arg_as<int64_t>(p, 18), sm_kv = arg_as<int64_t>(p, 19);
        const int32_t     Z      = arg_as<int32_t>(p, 20);
        const int32_t     hkv    = arg_as<int32_t>(p, 21);
        const int32_t     q_ctx  = arg_as<int32_t>(p, 22);
        const int32_t     kv_ctx = arg_as<int32_t>(p, 23);

        if (Z <= 0 || hkv <= 0 || q_ctx <= 0 || kv_ctx <= 0) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        const int64_t hq         = static_cast<int64_t>(hkv) * static_cast<int64_t>(gh);
        const int64_t qkvh_total = static_cast<int64_t>(Z) * static_cast<int64_t>(hkv);
        const int64_t total_qkvh = static_cast<int64_t>(q_ctx) * qkvh_total;
        if (gx != static_cast<unsigned int>(sk) || gy != static_cast<unsigned int>(total_qkvh) || gz != 1u) {
            return CUDA_ERROR_INVALID_VALUE;
        }

        const int32_t      block_kv        = 32;
        const int32_t      n_tiles         = (kv_ctx + block_kv - 1) / block_kv;
        const int32_t      tiles_per_split = (n_tiles + sk - 1) / sk;
        std::vector<float> qv(static_cast<size_t>(gh * hd));
        std::vector<float> acc(static_cast<size_t>(gh * hd));
        std::vector<float> m_i(static_cast<size_t>(gh));
        std::vector<float> l_i(static_cast<size_t>(gh));
        std::vector<float> m_vals(static_cast<size_t>(block_kv));
        std::vector<float> scores(static_cast<size_t>(block_kv));

        for (int64_t pid_qkvh = 0; pid_qkvh < total_qkvh; ++pid_qkvh) {
            const int64_t q_idx      = pid_qkvh / qkvh_total;
            const int64_t rem        = pid_qkvh % qkvh_total;
            const int64_t batch_id   = rem / hkv;
            const int64_t kv_head_id = rem % hkv;
            const int64_t head_start = kv_head_id * static_cast<int64_t>(gh);

            for (int g = 0; g < gh; ++g) {
                const int64_t q_base = batch_id * sq_b + (head_start + g) * sq_h + q_idx * sq_s;
                for (int d = 0; d < hd; ++d) {
                    if (!load_elem_locked(Q, q_base + d, mock_dt::f32, &qv[static_cast<size_t>(g * hd + d)])) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                }
            }
            const int64_t k_base = batch_id * sk_b + kv_head_id * sk_h;
            const int64_t v_base = batch_id * sv_b + kv_head_id * sv_h;
            const int64_t m_base = batch_id * sm_b + q_idx * sm_q;

            for (int pid_s = 0; pid_s < sk; ++pid_s) {
                const int32_t t_start = pid_s * tiles_per_split;
                const int32_t t_end   = std::min(t_start + tiles_per_split, n_tiles);
                std::fill(m_i.begin(), m_i.end(), -std::numeric_limits<float>::infinity());
                std::fill(l_i.begin(), l_i.end(), 0.0f);
                std::fill(acc.begin(), acc.end(), 0.0f);

                for (int32_t tb = t_start; tb < t_end; ++tb) {
                    const int32_t k0  = tb * block_kv;
                    const int32_t k1  = std::min(k0 + block_kv, kv_ctx);
                    const int32_t len = k1 - k0;
                    if (len <= 0) {
                        continue;
                    }
                    if (has_mask) {
                        float max_m = -std::numeric_limits<float>::infinity();
                        for (int32_t i = 0; i < len; ++i) {
                            float mv = 0.0f;
                            if (!load_elem_locked(mask, m_base + static_cast<int64_t>(k0 + i) * sm_kv, mdt, &mv)) {
                                return CUDA_ERROR_INVALID_VALUE;
                            }
                            m_vals[static_cast<size_t>(i)] = mv;
                            if (mv > max_m) {
                                max_m = mv;
                            }
                        }
                        if (!(max_m > -1e30f)) {
                            continue;
                        }
                    }

                    for (int g = 0; g < gh; ++g) {
                        float tile_max = -std::numeric_limits<float>::infinity();
                        for (int32_t i = 0; i < len; ++i) {
                            const int32_t ki  = k0 + i;
                            double        dot = 0.0;
                            for (int d = 0; d < hd; ++d) {
                                float kv = 0.0f;
                                if (!load_elem_locked(K, k_base + static_cast<int64_t>(ki) * sk_s + d, kdt, &kv)) {
                                    return CUDA_ERROR_INVALID_VALUE;
                                }
                                dot += static_cast<double>(qv[static_cast<size_t>(g * hd + d)]) * static_cast<double>(kv);
                            }
                            float s = static_cast<float>(dot) * sm;
                            if (has_mask) {
                                s += m_vals[static_cast<size_t>(i)];
                            }
                            scores[static_cast<size_t>(i)] = s;
                            if (s > tile_max) {
                                tile_max = s;
                            }
                        }
                        if (tile_max > -1e30f) {
                            const float m_new = std::max(m_i[static_cast<size_t>(g)], tile_max);
                            const float alpha = (m_i[static_cast<size_t>(g)] > -1e30f)
                                                    ? std::exp(m_i[static_cast<size_t>(g)] - m_new)
                                                    : 0.0f;
                            for (int d = 0; d < hd; ++d) {
                                acc[static_cast<size_t>(g * hd + d)] *= alpha;
                            }
                            l_i[static_cast<size_t>(g)] *= alpha;
                            for (int32_t i = 0; i < len; ++i) {
                                const float s  = scores[static_cast<size_t>(i)];
                                const float pv = (s > -1e30f) ? std::exp(s - m_new) : 0.0f;
                                l_i[static_cast<size_t>(g)] += pv;
                                const int32_t ki = k0 + i;
                                for (int d = 0; d < hd; ++d) {
                                    float vv = 0.0f;
                                    if (!load_elem_locked(V, v_base + static_cast<int64_t>(ki) * sv_s + d, kdt, &vv)) {
                                        return CUDA_ERROR_INVALID_VALUE;
                                    }
                                    acc[static_cast<size_t>(g * hd + d)] += pv * vv;
                                }
                            }
                            m_i[static_cast<size_t>(g)] = m_new;
                        }
                    }
                }

                for (int g = 0; g < gh; ++g) {
                    const int64_t pid_qh = (q_idx * static_cast<int64_t>(Z) + batch_id) * hq + head_start + g;
                    const int64_t slot   = pid_qh * static_cast<int64_t>(sk) + static_cast<int64_t>(pid_s);
                    if (!store_elem_locked(L_part, slot, mock_dt::f32, l_i[static_cast<size_t>(g)]) ||
                        !store_elem_locked(M_part, slot, mock_dt::f32, m_i[static_cast<size_t>(g)])) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                    for (int d = 0; d < hd; ++d) {
                        if (!store_elem_locked(O_part, slot * static_cast<int64_t>(hd) + d, mock_dt::f32,
                                               acc[static_cast<size_t>(g * hd + d)])) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                    }
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 26c. masked_attn_decode_reduce_d<hd>_sk<sk>
    if (starts_with(sym, "masked_attn_decode_reduce_")) {
        int hd = 0, sk = 0;
        if (std::sscanf(sym.c_str(), "masked_attn_decode_reduce_d%d_sk%d", &hd, &sk) != 2 || hd <= 0 || sk <= 0) {
            return CUDA_ERROR_NOT_FOUND;
        }
        const CUdeviceptr O_part = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr L_part = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr M_part = arg_as<CUdeviceptr>(p, 2);
        const CUdeviceptr Out    = arg_as<CUdeviceptr>(p, 3);
        const int64_t     so_b   = arg_as<int64_t>(p, 4);
        const int64_t     so_h   = arg_as<int64_t>(p, 5);
        const int64_t     so_s   = arg_as<int64_t>(p, 6);
        const int32_t     Z      = arg_as<int32_t>(p, 7);
        const int32_t     hq     = arg_as<int32_t>(p, 8);
        const int32_t     q_ctx  = arg_as<int32_t>(p, 9);

        if (Z <= 0 || hq <= 0 || q_ctx <= 0) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        const int64_t qh_total = static_cast<int64_t>(Z) * static_cast<int64_t>(hq);
        const int64_t total_qh = static_cast<int64_t>(q_ctx) * qh_total;
        if (gx != static_cast<unsigned int>(total_qh) || gy != 1u || gz != 1u) {
            return CUDA_ERROR_INVALID_VALUE;
        }

        std::vector<float> m_s(static_cast<size_t>(sk));
        std::vector<float> l_s(static_cast<size_t>(sk));
        std::vector<float> scale_s(static_cast<size_t>(sk));
        std::vector<float> acc(static_cast<size_t>(hd));

        for (int64_t pid_qh = 0; pid_qh < total_qh; ++pid_qh) {
            const int64_t q_idx    = pid_qh / qh_total;
            const int64_t rem      = pid_qh % qh_total;
            const int64_t batch_id = rem / hq;
            const int64_t head_id  = rem % hq;

            float m_max = -std::numeric_limits<float>::infinity();
            for (int sp = 0; sp < sk; ++sp) {
                const int64_t slot = pid_qh * static_cast<int64_t>(sk) + static_cast<int64_t>(sp);
                if (!load_elem_locked(M_part, slot, mock_dt::f32, &m_s[static_cast<size_t>(sp)]) ||
                    !load_elem_locked(L_part, slot, mock_dt::f32, &l_s[static_cast<size_t>(sp)])) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
                if (m_s[static_cast<size_t>(sp)] > m_max) {
                    m_max = m_s[static_cast<size_t>(sp)];
                }
            }

            float l_sum = 0.0f;
            for (int sp = 0; sp < sk; ++sp) {
                const float ms = m_s[static_cast<size_t>(sp)];
                const float sc = (ms > -1e30f && m_max > -1e30f) ? std::exp(ms - m_max) : 0.0f;
                scale_s[static_cast<size_t>(sp)] = sc;
                l_sum += l_s[static_cast<size_t>(sp)] * sc;
            }

            std::fill(acc.begin(), acc.end(), 0.0f);
            for (int sp = 0; sp < sk; ++sp) {
                const float   sc   = scale_s[static_cast<size_t>(sp)];
                const int64_t slot = pid_qh * static_cast<int64_t>(sk) + static_cast<int64_t>(sp);
                for (int d = 0; d < hd; ++d) {
                    float po = 0.0f;
                    if (!load_elem_locked(O_part, slot * static_cast<int64_t>(hd) + d, mock_dt::f32, &po)) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                    acc[static_cast<size_t>(d)] += po * sc;
                }
            }

            const int64_t out_base = batch_id * so_b + head_id * so_h + q_idx * so_s;
            for (int d = 0; d < hd; ++d) {
                const float out_v = (l_sum > 0.0f) ? (acc[static_cast<size_t>(d)] / l_sum) : 0.0f;
                if (!store_elem_locked(Out, out_base + d, mock_dt::f32, out_v)) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 26d. masked_attn_prefill_<kv_dt>_<m_dt|nomask>_d<hd>_g<gh>
    if (starts_with(sym, "masked_attn_prefill_")) {
        char kdt_buf[16] = {}, mtag[16] = {};
        int  hd = 0, gh = 0;
        if (std::sscanf(sym.c_str(), "masked_attn_prefill_%15[^_]_%15[^_]_d%d_g%d",
                        kdt_buf, mtag, &hd, &gh) != 4 ||
            hd <= 0 || gh <= 0) {
            return CUDA_ERROR_NOT_FOUND;
        }
        mock_dt kdt, mdt = mock_dt::f16;
        if (!parse_dt_tok(kdt_buf, &kdt)) return CUDA_ERROR_NOT_FOUND;
        const bool has_mask = (std::strcmp(mtag, "nomask") != 0);
        if (has_mask) {
            const std::string mtok = (mtag[0] == 'm') ? std::string(mtag + 1) : std::string(mtag);
            if (!parse_dt_tok(mtok, &mdt)) return CUDA_ERROR_NOT_FOUND;
        }

        const CUdeviceptr Q      = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr K      = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr V      = arg_as<CUdeviceptr>(p, 2);
        const CUdeviceptr mask   = arg_as<CUdeviceptr>(p, 3);
        const float       sm     = arg_as<float>(p, 4);
        const CUdeviceptr Out    = arg_as<CUdeviceptr>(p, 5);
        const int64_t     sq_b   = arg_as<int64_t>(p, 6),  sq_h = arg_as<int64_t>(p, 7),  sq_s = arg_as<int64_t>(p, 8);
        const int64_t     sk_b   = arg_as<int64_t>(p, 9),  sk_h = arg_as<int64_t>(p, 10), sk_s = arg_as<int64_t>(p, 11);
        const int64_t     sv_b   = arg_as<int64_t>(p, 12), sv_h = arg_as<int64_t>(p, 13), sv_s = arg_as<int64_t>(p, 14);
        const int64_t     sm_b   = arg_as<int64_t>(p, 15), sm_h = arg_as<int64_t>(p, 16), sm_q = arg_as<int64_t>(p, 17), sm_kv = arg_as<int64_t>(p, 18);
        const int64_t     so_b   = arg_as<int64_t>(p, 19), so_h = arg_as<int64_t>(p, 20), so_s = arg_as<int64_t>(p, 21);
        const int32_t     Z      = arg_as<int32_t>(p, 22);
        const int32_t     hq     = arg_as<int32_t>(p, 23);
        const int32_t     q_ctx  = arg_as<int32_t>(p, 24);
        const int32_t     kv_ctx = arg_as<int32_t>(p, 25);

        if (Z <= 0 || hq <= 0 || q_ctx <= 0 || kv_ctx <= 0 || (hq % gh) != 0) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        const unsigned int exp_gx = static_cast<unsigned int>((q_ctx + 63) / 64);
        const unsigned int exp_gy = static_cast<unsigned int>(Z * hq);
        if (gx != exp_gx || gy != exp_gy || gz != 1u) {
            return CUDA_ERROR_INVALID_VALUE;
        }

        std::vector<float> qv(static_cast<size_t>(hd));
        std::vector<float> acc(static_cast<size_t>(hd));
        std::vector<float> scores(static_cast<size_t>(kv_ctx));

        for (int32_t b = 0; b < Z; ++b) {
            for (int32_t h = 0; h < hq; ++h) {
                const int32_t hkv  = h / gh;
                const int64_t q_bh = static_cast<int64_t>(b) * sq_b + static_cast<int64_t>(h) * sq_h;
                const int64_t k_bh = static_cast<int64_t>(b) * sk_b + static_cast<int64_t>(hkv) * sk_h;
                const int64_t v_bh = static_cast<int64_t>(b) * sv_b + static_cast<int64_t>(hkv) * sv_h;
                const int64_t m_bh = static_cast<int64_t>(b) * sm_b + static_cast<int64_t>(h) * sm_h;
                const int64_t o_bh = static_cast<int64_t>(b) * so_b + static_cast<int64_t>(h) * so_h;

                for (int32_t qi = 0; qi < q_ctx; ++qi) {
                    const int64_t q_base = q_bh + static_cast<int64_t>(qi) * sq_s;
                    for (int d = 0; d < hd; ++d) {
                        if (!load_elem_locked(Q, q_base + d, mock_dt::f32, &qv[static_cast<size_t>(d)])) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                    }

                    float row_max = -std::numeric_limits<float>::infinity();
                    for (int32_t ki = 0; ki < kv_ctx; ++ki) {
                        float mv = 0.0f;
                        if (has_mask) {
                            if (!load_elem_locked(mask, m_bh + static_cast<int64_t>(qi) * sm_q + static_cast<int64_t>(ki) * sm_kv,
                                                  mdt, &mv)) {
                                return CUDA_ERROR_INVALID_VALUE;
                            }
                            if (!(mv > -1e30f)) {
                                scores[static_cast<size_t>(ki)] = -std::numeric_limits<float>::infinity();
                                continue;
                            }
                        }
                        double dot = 0.0;
                        for (int d = 0; d < hd; ++d) {
                            float kv = 0.0f;
                            if (!load_elem_locked(K, k_bh + static_cast<int64_t>(ki) * sk_s + d, kdt, &kv)) {
                                return CUDA_ERROR_INVALID_VALUE;
                            }
                            dot += static_cast<double>(qv[static_cast<size_t>(d)]) * static_cast<double>(kv);
                        }
                        const float s = static_cast<float>(dot) * sm + mv;
                        scores[static_cast<size_t>(ki)] = s;
                        if (s > row_max) {
                            row_max = s;
                        }
                    }

                    std::fill(acc.begin(), acc.end(), 0.0f);
                    float l_sum = 0.0f;
                    if (row_max > -1e30f) {
                        for (int32_t ki = 0; ki < kv_ctx; ++ki) {
                            const float s = scores[static_cast<size_t>(ki)];
                            if (!(s > -1e30f)) {
                                continue;
                            }
                            const float pv = std::exp(s - row_max);
                            l_sum += pv;
                            for (int d = 0; d < hd; ++d) {
                                float vv = 0.0f;
                                if (!load_elem_locked(V, v_bh + static_cast<int64_t>(ki) * sv_s + d, kdt, &vv)) {
                                    return CUDA_ERROR_INVALID_VALUE;
                                }
                                acc[static_cast<size_t>(d)] += pv * vv;
                            }
                        }
                    }
                    const float   inv_l  = l_sum > 0.0f ? (1.0f / l_sum) : 0.0f;
                    const int64_t o_base = o_bh + static_cast<int64_t>(qi) * so_s;
                    for (int d = 0; d < hd; ++d) {
                        if (!store_elem_locked(Out, o_base + d, mock_dt::f32, acc[static_cast<size_t>(d)] * inv_l)) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                    }
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 26e. attn_mask_classify_v2_{mf16,mf32}
    if (sym == "attn_mask_classify_v2_mf16" || sym == "attn_mask_classify_v2_mf32") {
        const mock_dt     mdt         = (sym == "attn_mask_classify_v2_mf16") ? mock_dt::f16 : mock_dt::f32;
        const CUdeviceptr mask        = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr tile_type   = arg_as<CUdeviceptr>(p, 1);
        const int32_t     stride_m_q  = arg_as<int32_t>(p, 2);
        const int32_t     q_ctx       = arg_as<int32_t>(p, 3);
        const int32_t     kv_ctx      = arg_as<int32_t>(p, 4);
        const int32_t     n_kv_blocks = arg_as<int32_t>(p, 5);

        constexpr int32_t BM = 128;
        constexpr int32_t BN = 128;
        if (q_ctx <= 0 || kv_ctx <= 0 || stride_m_q < 0) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        const int32_t exp_nqb = (q_ctx + BM - 1) / BM;
        const int32_t exp_nkb = (kv_ctx + BN - 1) / BN;
        if (n_kv_blocks != exp_nkb || gx != static_cast<unsigned int>(exp_nqb) ||
            gy != static_cast<unsigned int>(exp_nkb) || gz != 1u) {
            return CUDA_ERROR_INVALID_VALUE;
        }

        for (int32_t pid_m = 0; pid_m < exp_nqb; ++pid_m) {
            const int32_t q0 = pid_m * BM;
            const int32_t q1 = std::min(q0 + BM, q_ctx);
            for (int32_t pid_n = 0; pid_n < exp_nkb; ++pid_n) {
                const int32_t k0          = pid_n * BN;
                const int32_t k1          = std::min(k0 + BN, kv_ctx);
                const bool    full_kv     = (k0 + BN) <= kv_ctx;
                bool          any_valid   = false;
                bool          any_nonzero = false;
                for (int32_t qi = q0; qi < q1; ++qi) {
                    const int64_t row_off = static_cast<int64_t>(qi) * static_cast<int64_t>(stride_m_q);
                    for (int32_t ki = k0; ki < k1; ++ki) {
                        float mv = 0.0f;
                        if (!load_elem_locked(mask, row_off + ki, mdt, &mv)) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                        if (mv > -1e30f) {
                            any_valid = true;
                        }
                        if (mv != 0.0f) {
                            any_nonzero = true;
                        }
                    }
                }
                const uint8_t tt = !any_valid ? 0u : ((!any_nonzero && full_kv) ? 1u : 2u);
                uint8_t *     pt = resolve_elem_locked(
                    tile_type, static_cast<int64_t>(pid_m) * static_cast<int64_t>(n_kv_blocks) + pid_n,
                    sizeof(uint8_t));
                if (pt == nullptr) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
                *pt = tt;
            }
        }
        return CUDA_SUCCESS;
    }

    // 26f. attn_mask_schedule_v2
    if (sym == "attn_mask_schedule_v2") {
        const CUdeviceptr tile_type   = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr zero_range  = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr partial_idx = arg_as<CUdeviceptr>(p, 2);
        const int32_t     n_kv_blocks = arg_as<int32_t>(p, 3);

        if (n_kv_blocks <= 0 || gy != 1u || gz != 1u) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        const int32_t n_qb = static_cast<int32_t>(gx);
        for (int32_t pid_m = 0; pid_m < n_qb; ++pid_m) {
            const int64_t row_base = static_cast<int64_t>(pid_m) * static_cast<int64_t>(n_kv_blocks);
            int32_t       best_s   = 0;
            int32_t       best_e   = 0;
            int32_t       cur_s    = 0;
            bool          in_run   = false;
            for (int32_t i = 0; i < n_kv_blocks; ++i) {
                uint8_t * pt = resolve_elem_locked(tile_type, row_base + i, sizeof(uint8_t));
                if (pt == nullptr) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
                if (*pt == 1u) {
                    if (!in_run) {
                        cur_s  = i;
                        in_run = true;
                    }
                    if ((i + 1 - cur_s) > (best_e - best_s)) {
                        best_s = cur_s;
                        best_e = i + 1;
                    }
                } else {
                    in_run = false;
                }
            }
            int32_t n_p = 0;
            for (int32_t i = 0; i < n_kv_blocks; ++i) {
                if (i >= best_s && i < best_e) {
                    continue;
                }
                uint8_t * pt = resolve_elem_locked(tile_type, row_base + i, sizeof(uint8_t));
                if (pt == nullptr) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
                if (*pt != 0u) {
                    uint8_t * pp = resolve_elem_locked(partial_idx, row_base + n_p, sizeof(int32_t));
                    if (pp == nullptr) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                    std::memcpy(pp, &i, sizeof(int32_t));
                    ++n_p;
                }
            }
            const int32_t zr_vals[3] = { best_s, best_e, n_p };
            for (int j = 0; j < 3; ++j) {
                uint8_t * pz = resolve_elem_locked(zero_range, static_cast<int64_t>(pid_m) * 3 + j, sizeof(int32_t));
                if (pz == nullptr) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
                std::memcpy(pz, &zr_vals[j], sizeof(int32_t));
            }
        }
        return CUDA_SUCCESS;
    }

    // 26g. attn_masked_prefill_v2_<kdt>_<mf16|mf32>_d<hd>_g<gh>
    if (starts_with(sym, "attn_masked_prefill_v2_")) {
        char kdt_buf[16] = {}, mtag[16] = {};
        int  hd = 0, gh = 0;
        if (std::sscanf(sym.c_str(), "attn_masked_prefill_v2_%15[^_]_%15[^_]_d%d_g%d",
                        kdt_buf, mtag, &hd, &gh) != 4 ||
            hd <= 0 || gh <= 0) {
            return CUDA_ERROR_NOT_FOUND;
        }
        mock_dt kdt, mdt;
        if (!parse_dt_tok(kdt_buf, &kdt) || (kdt != mock_dt::f16 && kdt != mock_dt::bf16)) {
            return CUDA_ERROR_NOT_FOUND;
        }
        if (mtag[0] != 'm' || !parse_dt_tok(std::string(mtag + 1), &mdt) ||
            (mdt != mock_dt::f16 && mdt != mock_dt::f32)) {
            return CUDA_ERROR_NOT_FOUND;
        }

        const CUdeviceptr Q           = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr K           = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr V           = arg_as<CUdeviceptr>(p, 2);
        const CUdeviceptr mask        = arg_as<CUdeviceptr>(p, 3);
        const float       sm          = arg_as<float>(p, 4);
        const CUdeviceptr zero_range  = arg_as<CUdeviceptr>(p, 5);
        const CUdeviceptr partial_idx = arg_as<CUdeviceptr>(p, 6);
        const CUdeviceptr Out         = arg_as<CUdeviceptr>(p, 7);
        const int32_t     sq_h        = arg_as<int32_t>(p, 8);
        const int32_t     sq_s        = arg_as<int32_t>(p, 9);
        const int32_t     sk_h        = arg_as<int32_t>(p, 10);
        const int32_t     sk_s        = arg_as<int32_t>(p, 11);
        const int32_t     sv_h        = arg_as<int32_t>(p, 12);
        const int32_t     sv_s        = arg_as<int32_t>(p, 13);
        const int32_t     sm_q        = arg_as<int32_t>(p, 14);
        const int32_t     so_h        = arg_as<int32_t>(p, 15);
        const int32_t     so_s        = arg_as<int32_t>(p, 16);
        const int32_t     q_ctx       = arg_as<int32_t>(p, 17);
        const int32_t     kv_ctx      = arg_as<int32_t>(p, 18);
        const int32_t     n_kv_blocks = arg_as<int32_t>(p, 19);

        constexpr int32_t BM = 128;
        constexpr int32_t BN = 128;
        const int32_t     hq = static_cast<int32_t>(gx);
        const int32_t     exp_nqb = (q_ctx + BM - 1) / BM;
        const int32_t     exp_nkb = (kv_ctx + BN - 1) / BN;
        if (q_ctx <= 0 || kv_ctx <= 0 || hq <= 0 || (hq % gh) != 0 || n_kv_blocks != exp_nkb ||
            gy != static_cast<unsigned int>(exp_nqb) || gz != 1u) {
            return CUDA_ERROR_INVALID_VALUE;
        }

        std::vector<float> qv(static_cast<size_t>(hd));
        std::vector<float> acc(static_cast<size_t>(hd));
        std::vector<float> tile_scores(static_cast<size_t>(BN));

        for (int32_t pid_h = 0; pid_h < hq; ++pid_h) {
            const int32_t kv_h   = pid_h / gh;
            const int64_t q_base = static_cast<int64_t>(pid_h) * static_cast<int64_t>(sq_h);
            const int64_t k_base = static_cast<int64_t>(kv_h) * static_cast<int64_t>(sk_h);
            const int64_t v_base = static_cast<int64_t>(kv_h) * static_cast<int64_t>(sv_h);
            const int64_t o_base = static_cast<int64_t>(pid_h) * static_cast<int64_t>(so_h);

            for (int32_t pid_m = 0; pid_m < exp_nqb; ++pid_m) {
                int32_t zr[3] = { 0, 0, 0 };
                for (int j = 0; j < 3; ++j) {
                    uint8_t * pz = resolve_elem_locked(zero_range, static_cast<int64_t>(pid_m) * 3 + j, sizeof(int32_t));
                    if (pz == nullptr) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                    std::memcpy(&zr[j], pz, sizeof(int32_t));
                }
                const int32_t z_start = zr[0];
                const int32_t z_end   = zr[1];
                const int32_t n_p     = zr[2];
                if (z_start < 0 || z_start > z_end || z_end > n_kv_blocks || n_p < 0 || n_p > n_kv_blocks) {
                    return CUDA_ERROR_INVALID_VALUE;
                }

                const int32_t q0 = pid_m * BM;
                const int32_t q1 = std::min(q0 + BM, q_ctx);
                for (int32_t qi = q0; qi < q1; ++qi) {
                    for (int d = 0; d < hd; ++d) {
                        if (!load_elem_locked(Q, q_base + static_cast<int64_t>(qi) * static_cast<int64_t>(sq_s) + d,
                                              mock_dt::f32, &qv[static_cast<size_t>(d)])) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                    }

                    float m_i = -std::numeric_limits<float>::infinity();
                    float l_i = 0.0f;
                    std::fill(acc.begin(), acc.end(), 0.0f);

                    // Pass 1: unmasked contiguous zero-bias run [z_start, z_end)
                    for (int32_t blk_n = z_start; blk_n < z_end; ++blk_n) {
                        const int32_t k0  = blk_n * BN;
                        const int32_t k1  = std::min(k0 + BN, kv_ctx);
                        const int32_t len = k1 - k0;
                        float         tile_max = -std::numeric_limits<float>::infinity();
                        for (int32_t i = 0; i < len; ++i) {
                            const int32_t ki  = k0 + i;
                            double        dot = 0.0;
                            for (int d = 0; d < hd; ++d) {
                                float kv = 0.0f;
                                if (!load_elem_locked(
                                        K, k_base + static_cast<int64_t>(ki) * static_cast<int64_t>(sk_s) + d,
                                        kdt, &kv)) {
                                    return CUDA_ERROR_INVALID_VALUE;
                                }
                                dot += static_cast<double>(qv[static_cast<size_t>(d)]) * static_cast<double>(kv);
                            }
                            const float s = static_cast<float>(dot) * sm;
                            tile_scores[static_cast<size_t>(i)] = s;
                            if (s > tile_max) {
                                tile_max = s;
                            }
                        }
                        const float m_new = std::max(m_i, tile_max);
                        const float alpha = (m_i > -1e30f) ? std::exp(m_i - m_new) : 0.0f;
                        for (int d = 0; d < hd; ++d) {
                            acc[static_cast<size_t>(d)] *= alpha;
                        }
                        l_i *= alpha;
                        for (int32_t i = 0; i < len; ++i) {
                            const float   pv = std::exp(tile_scores[static_cast<size_t>(i)] - m_new);
                            const int32_t ki = k0 + i;
                            l_i += pv;
                            for (int d = 0; d < hd; ++d) {
                                float vv = 0.0f;
                                if (!load_elem_locked(
                                        V, v_base + static_cast<int64_t>(ki) * static_cast<int64_t>(sv_s) + d,
                                        kdt, &vv)) {
                                    return CUDA_ERROR_INVALID_VALUE;
                                }
                                acc[static_cast<size_t>(d)] += pv * vv;
                            }
                        }
                        m_i = m_new;
                    }

                    // Pass 2: compacted partial/masked tiles via PartialIdx[pid_m * n_kv_blocks + 0..n_p)
                    const int64_t m_row = static_cast<int64_t>(qi) * static_cast<int64_t>(sm_q);
                    for (int32_t pi = 0; pi < n_p; ++pi) {
                        uint8_t * pp = resolve_elem_locked(
                            partial_idx,
                            static_cast<int64_t>(pid_m) * static_cast<int64_t>(n_kv_blocks) + pi,
                            sizeof(int32_t));
                        if (pp == nullptr) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                        int32_t blk_n = 0;
                        std::memcpy(&blk_n, pp, sizeof(int32_t));
                        if (blk_n < 0 || blk_n >= n_kv_blocks) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                        const int32_t k0       = blk_n * BN;
                        const int32_t k1       = std::min(k0 + BN, kv_ctx);
                        const int32_t len      = k1 - k0;
                        float         tile_max = -std::numeric_limits<float>::infinity();
                        for (int32_t i = 0; i < len; ++i) {
                            const int32_t ki = k0 + i;
                            float         mv = 0.0f;
                            if (!load_elem_locked(mask, m_row + ki, mdt, &mv)) {
                                return CUDA_ERROR_INVALID_VALUE;
                            }
                            if (!(mv > -1e30f)) {
                                tile_scores[static_cast<size_t>(i)] = -std::numeric_limits<float>::infinity();
                                continue;
                            }
                            double dot = 0.0;
                            for (int d = 0; d < hd; ++d) {
                                float kv = 0.0f;
                                if (!load_elem_locked(
                                        K, k_base + static_cast<int64_t>(ki) * static_cast<int64_t>(sk_s) + d,
                                        kdt, &kv)) {
                                    return CUDA_ERROR_INVALID_VALUE;
                                }
                                dot += static_cast<double>(qv[static_cast<size_t>(d)]) * static_cast<double>(kv);
                            }
                            const float s = static_cast<float>(dot) * sm + mv;
                            tile_scores[static_cast<size_t>(i)] = s;
                            if (s > tile_max) {
                                tile_max = s;
                            }
                        }
                        if (tile_max > -1e30f) {
                            const float m_new = std::max(m_i, tile_max);
                            const float alpha = (m_i > -1e30f) ? std::exp(m_i - m_new) : 0.0f;
                            for (int d = 0; d < hd; ++d) {
                                acc[static_cast<size_t>(d)] *= alpha;
                            }
                            l_i *= alpha;
                            for (int32_t i = 0; i < len; ++i) {
                                const float s = tile_scores[static_cast<size_t>(i)];
                                if (!(s > -1e30f)) {
                                    continue;
                                }
                                const float   pv = std::exp(s - m_new);
                                const int32_t ki = k0 + i;
                                l_i += pv;
                                for (int d = 0; d < hd; ++d) {
                                    float vv = 0.0f;
                                    if (!load_elem_locked(
                                            V, v_base + static_cast<int64_t>(ki) * static_cast<int64_t>(sv_s) + d,
                                            kdt, &vv)) {
                                        return CUDA_ERROR_INVALID_VALUE;
                                    }
                                    acc[static_cast<size_t>(d)] += pv * vv;
                                }
                            }
                            m_i = m_new;
                        }
                    }

                    const float   inv_l   = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
                    const int64_t out_row = o_base + static_cast<int64_t>(qi) * static_cast<int64_t>(so_s);
                    for (int d = 0; d < hd; ++d) {
                        if (!store_elem_locked(Out, out_row + d, mock_dt::f32, acc[static_cast<size_t>(d)] * inv_l)) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                    }
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 27. true_div_func_kernel_rank_4_f32
    if (sym == "true_div_func_kernel_rank_4_f32") {
        const CUdeviceptr in0 = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr in1 = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr out = arg_as<CUdeviceptr>(p, 2);
        int64_t           st0[4], st1[4], sto[4], shp[4];
        for (int k = 0; k < 4; ++k) {
            st0[k] = arg_as<int64_t>(p, 3 + k);
            st1[k] = arg_as<int64_t>(p, 7 + k);
            sto[k] = arg_as<int64_t>(p, 11 + k);
            shp[k] = arg_as<int64_t>(p, 15 + k);
        }
        const int64_t n = arg_as<int64_t>(p, 19);
        for (int64_t tid = 0; tid < n; ++tid) {
            int64_t idx[4];
            decode_c_idx4(tid, shp, idx);
            float a = 0.0f, b = 0.0f;
            if (!load_elem_locked(in0, dot4(idx, st0), mock_dt::f32, &a) ||
                !load_elem_locked(in1, dot4(idx, st1), mock_dt::f32, &b) ||
                !store_elem_locked(out, dot4(idx, sto), mock_dt::f32, a / b)) {
                return CUDA_ERROR_INVALID_VALUE;
            }
        }
        return CUDA_SUCCESS;
    }

    // 28. clamp_func_kernel_rank_4_f32
    if (sym == "clamp_func_kernel_rank_4_f32") {
        const CUdeviceptr in0  = arg_as<CUdeviceptr>(p, 0);
        const float       mini = arg_as<float>(p, 1);
        const float       maxi = arg_as<float>(p, 2);
        const CUdeviceptr out  = arg_as<CUdeviceptr>(p, 3);
        int64_t           st0[4], sto[4], shp[4];
        for (int k = 0; k < 4; ++k) {
            st0[k] = arg_as<int64_t>(p, 4 + k);
            sto[k] = arg_as<int64_t>(p, 8 + k);
            shp[k] = arg_as<int64_t>(p, 12 + k);
        }
        const int64_t n = arg_as<int64_t>(p, 16);
        for (int64_t tid = 0; tid < n; ++tid) {
            int64_t idx[4];
            decode_c_idx4(tid, shp, idx);
            float x = 0.0f;
            if (!load_elem_locked(in0, dot4(idx, st0), mock_dt::f32, &x)) return CUDA_ERROR_INVALID_VALUE;
            const float y = std::fmin(maxi, std::fmax(mini, x));
            if (!store_elem_locked(out, dot4(idx, sto), mock_dt::f32, y)) return CUDA_ERROR_INVALID_VALUE;
        }
        return CUDA_SUCCESS;
    }

    // 29. sum_dim_kernel_inner
    if (sym == "sum_dim_kernel_inner") {
        const CUdeviceptr out = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr in  = arg_as<CUdeviceptr>(p, 1);
        const int64_t     M   = arg_as<int64_t>(p, 2);
        const int64_t     N   = arg_as<int64_t>(p, 3);
        for (int64_t r = 0; r < M; ++r) {
            double s = 0.0;
            for (int64_t c = 0; c < N; ++c) {
                float v = 0.0f;
                if (!load_elem_locked(in, r * N + c, mock_dt::f32, &v)) return CUDA_ERROR_INVALID_VALUE;
                s += static_cast<double>(v);
            }
            if (!store_elem_locked(out, r, mock_dt::f32, static_cast<float>(s))) return CUDA_ERROR_INVALID_VALUE;
        }
        return CUDA_SUCCESS;
    }

    // 30. sort_kernel_f32_<asc|desc>
    if (starts_with(sym, "sort_kernel_f32_")) {
        const bool        desc    = (sym == "sort_kernel_f32_desc");
        const CUdeviceptr in_ptr  = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr out_val = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr out_idx = arg_as<CUdeviceptr>(p, 2);
        const int64_t     N       = arg_as<int64_t>(p, 3);
        const int64_t     M       = static_cast<int64_t>(gx);
        std::vector<std::pair<float, int32_t>> row(static_cast<size_t>(N));
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t c = 0; c < N; ++c) {
                float v = 0.0f;
                if (!load_elem_locked(in_ptr, r * N + c, mock_dt::f32, &v)) return CUDA_ERROR_INVALID_VALUE;
                row[static_cast<size_t>(c)] = { v, static_cast<int32_t>(c) };
            }
            std::stable_sort(row.begin(), row.end(), [desc](const auto & a, const auto & b) {
                return desc ? (a.first > b.first) : (a.first < b.first);
            });
            for (int64_t c = 0; c < N; ++c) {
                if (!store_elem_locked(out_val, r * N + c, mock_dt::f32, row[static_cast<size_t>(c)].first)) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
                uint8_t * pi = resolve_elem_locked(out_idx, r * N + c, sizeof(int32_t));
                if (pi == nullptr) return CUDA_ERROR_INVALID_VALUE;
                const int32_t iv = row[static_cast<size_t>(c)].second;
                std::memcpy(pi, &iv, sizeof(int32_t));
            }
        }
        return CUDA_SUCCESS;
    }

    // 31. _moe_align_block_size_singleton_bm<bm>
    if (starts_with(sym, "_moe_align_block_size_singleton_")) {
        int bm = 0;
        if (std::sscanf(sym.c_str(), "_moe_align_block_size_singleton_bm%d", &bm) != 1 || bm <= 0) {
            return CUDA_ERROR_NOT_FOUND;
        }
        const CUdeviceptr topk_ids   = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr sorted_ids = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr expert_ids = arg_as<CUdeviceptr>(p, 2);
        const CUdeviceptr num_padded = arg_as<CUdeviceptr>(p, 3);
        const int32_t     num_routes = arg_as<int32_t>(p, 4);
        for (int32_t r = 0; r < num_routes; ++r) {
            uint8_t * pt = resolve_elem_locked(topk_ids, r, sizeof(int32_t));
            uint8_t * pe = resolve_elem_locked(expert_ids, r, sizeof(int32_t));
            if (pt == nullptr || pe == nullptr) return CUDA_ERROR_INVALID_VALUE;
            int32_t eid = 0;
            std::memcpy(&eid, pt, sizeof(int32_t));
            if (eid < 0) eid = -1;
            std::memcpy(pe, &eid, sizeof(int32_t));
            for (int32_t j = 0; j < bm; ++j) {
                uint8_t * ps = resolve_elem_locked(sorted_ids, static_cast<int64_t>(r) * bm + j, sizeof(int32_t));
                if (ps == nullptr) return CUDA_ERROR_INVALID_VALUE;
                const int32_t v = (j == 0) ? r : num_routes;
                std::memcpy(ps, &v, sizeof(int32_t));
            }
        }
        uint8_t * pn = resolve_elem_locked(num_padded, 0, sizeof(int32_t));
        if (pn == nullptr) return CUDA_ERROR_INVALID_VALUE;
        const int32_t total = num_routes * bm;
        std::memcpy(pn, &total, sizeof(int32_t));
        return CUDA_SUCCESS;
    }

    // 32. moe_align_block_size_stage1_tpt<tpt>
    if (starts_with(sym, "moe_align_block_size_stage1_")) {
        int tpt = 0;
        if (std::sscanf(sym.c_str(), "moe_align_block_size_stage1_tpt%d", &tpt) != 1 || tpt <= 0) {
            return CUDA_ERROR_NOT_FOUND;
        }
        const CUdeviceptr topk_ids      = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr tokens_cnts   = arg_as<CUdeviceptr>(p, 1);
        const int32_t     num_experts   = arg_as<int32_t>(p, 2);
        const int32_t     numel         = arg_as<int32_t>(p, 3);
        const CUdeviceptr sorted_ids    = arg_as<CUdeviceptr>(p, 4);
        const CUdeviceptr expert_ids    = arg_as<CUdeviceptr>(p, 5);
        const int32_t     numel_sorted  = arg_as<int32_t>(p, 6);
        const int32_t     numel_experts = arg_as<int32_t>(p, 7);
        for (int32_t i = 0; i < numel_sorted; ++i) {
            uint8_t * ps = resolve_elem_locked(sorted_ids, i, sizeof(int32_t));
            if (ps == nullptr) return CUDA_ERROR_INVALID_VALUE;
            std::memcpy(ps, &numel, sizeof(int32_t));
        }
        const int32_t neg1 = -1;
        for (int32_t i = 0; i < numel_experts; ++i) {
            uint8_t * pe = resolve_elem_locked(expert_ids, i, sizeof(int32_t));
            if (pe == nullptr) return CUDA_ERROR_INVALID_VALUE;
            std::memcpy(pe, &neg1, sizeof(int32_t));
        }
        for (int32_t pid = 0; pid < num_experts; ++pid) {
            const int32_t start = pid * tpt;
            const int32_t end   = std::min(start + tpt, numel);
            for (int32_t off = start; off < end; ++off) {
                uint8_t * pt = resolve_elem_locked(topk_ids, off, sizeof(int32_t));
                if (pt == nullptr) return CUDA_ERROR_INVALID_VALUE;
                int32_t eid = 0;
                std::memcpy(&eid, pt, sizeof(int32_t));
                if (eid < 0 || eid >= num_experts) continue;
                uint8_t * pc = resolve_elem_locked(tokens_cnts, static_cast<int64_t>(pid + 1) * num_experts + eid,
                                                   sizeof(int32_t));
                if (pc == nullptr) return CUDA_ERROR_INVALID_VALUE;
                int32_t c = 0;
                std::memcpy(&c, pc, sizeof(int32_t));
                c += 1;
                std::memcpy(pc, &c, sizeof(int32_t));
            }
        }
        return CUDA_SUCCESS;
    }

    // 33. moe_align_block_size_stage2
    if (sym == "moe_align_block_size_stage2") {
        const CUdeviceptr tokens_cnts = arg_as<CUdeviceptr>(p, 0);
        const int32_t     num_experts = arg_as<int32_t>(p, 1);
        for (int32_t pid = 0; pid < num_experts; ++pid) {
            int32_t last = 0;
            for (int32_t i = 1; i <= num_experts; ++i) {
                uint8_t * pc = resolve_elem_locked(tokens_cnts, static_cast<int64_t>(i) * num_experts + pid,
                                                   sizeof(int32_t));
                if (pc == nullptr) return CUDA_ERROR_INVALID_VALUE;
                int32_t c = 0;
                std::memcpy(&c, pc, sizeof(int32_t));
                last += c;
                std::memcpy(pc, &last, sizeof(int32_t));
            }
        }
        return CUDA_SUCCESS;
    }

    // 34. moe_align_block_size_stage3_bm<bm>
    if (starts_with(sym, "moe_align_block_size_stage3_")) {
        int bm = 0;
        if (std::sscanf(sym.c_str(), "moe_align_block_size_stage3_bm%d", &bm) != 1 || bm <= 0) {
            return CUDA_ERROR_NOT_FOUND;
        }
        const CUdeviceptr total_padded = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr tokens_cnts  = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr cumsum       = arg_as<CUdeviceptr>(p, 2);
        const int32_t     num_experts  = arg_as<int32_t>(p, 3);
        int32_t           acc          = 0;
        for (int32_t e = 0; e < num_experts; ++e) {
            uint8_t * pc = resolve_elem_locked(tokens_cnts, static_cast<int64_t>(num_experts) * num_experts + e,
                                               sizeof(int32_t));
            uint8_t * ps = resolve_elem_locked(cumsum, 1 + e, sizeof(int32_t));
            if (pc == nullptr || ps == nullptr) return CUDA_ERROR_INVALID_VALUE;
            int32_t cnt = 0;
            std::memcpy(&cnt, pc, sizeof(int32_t));
            acc += ((cnt + bm - 1) / bm) * bm;
            std::memcpy(ps, &acc, sizeof(int32_t));
        }
        uint8_t * pt = resolve_elem_locked(total_padded, 0, sizeof(int32_t));
        if (pt == nullptr) return CUDA_ERROR_INVALID_VALUE;
        std::memcpy(pt, &acc, sizeof(int32_t));
        return CUDA_SUCCESS;
    }

    // 35. moe_align_block_size_stage4_tpt<tpt>_bm<bm>
    if (starts_with(sym, "moe_align_block_size_stage4_")) {
        int tpt = 0, bm = 0;
        if (std::sscanf(sym.c_str(), "moe_align_block_size_stage4_tpt%d_bm%d", &tpt, &bm) != 2 || tpt <= 0 || bm <= 0) {
            return CUDA_ERROR_NOT_FOUND;
        }
        const CUdeviceptr topk_ids    = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr sorted_ids  = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr expert_ids  = arg_as<CUdeviceptr>(p, 2);
        const CUdeviceptr tokens_cnts = arg_as<CUdeviceptr>(p, 3);
        const CUdeviceptr cumsum      = arg_as<CUdeviceptr>(p, 4);
        const int32_t     num_experts = arg_as<int32_t>(p, 5);
        const int32_t     numel       = arg_as<int32_t>(p, 6);
        for (int32_t pid = 0; pid < num_experts; ++pid) {
            uint8_t * ps0 = resolve_elem_locked(cumsum, pid, sizeof(int32_t));
            uint8_t * ps1 = resolve_elem_locked(cumsum, pid + 1, sizeof(int32_t));
            if (ps0 == nullptr || ps1 == nullptr) return CUDA_ERROR_INVALID_VALUE;
            int32_t st = 0, en = 0;
            std::memcpy(&st, ps0, sizeof(int32_t));
            std::memcpy(&en, ps1, sizeof(int32_t));
            for (int32_t i = st; i < en; i += bm) {
                uint8_t * pe = resolve_elem_locked(expert_ids, i / bm, sizeof(int32_t));
                if (pe == nullptr) return CUDA_ERROR_INVALID_VALUE;
                std::memcpy(pe, &pid, sizeof(int32_t));
            }
        }
        for (int32_t pid = 0; pid < num_experts; ++pid) {
            const int32_t start = pid * tpt;
            const int32_t end   = std::min(start + tpt, numel);
            for (int32_t off = start; off < end; ++off) {
                uint8_t * pt = resolve_elem_locked(topk_ids, off, sizeof(int32_t));
                if (pt == nullptr) return CUDA_ERROR_INVALID_VALUE;
                int32_t eid = 0;
                std::memcpy(&eid, pt, sizeof(int32_t));
                if (eid < 0 || eid >= num_experts) continue;
                uint8_t * pc = resolve_elem_locked(tokens_cnts, static_cast<int64_t>(pid) * num_experts + eid,
                                                   sizeof(int32_t));
                uint8_t * ps = resolve_elem_locked(cumsum, eid, sizeof(int32_t));
                if (pc == nullptr || ps == nullptr) return CUDA_ERROR_INVALID_VALUE;
                int32_t idx_in_e = 0, base_e = 0;
                std::memcpy(&idx_in_e, pc, sizeof(int32_t));
                const int32_t next_idx = idx_in_e + 1;
                std::memcpy(pc, &next_idx, sizeof(int32_t));
                std::memcpy(&base_e, ps, sizeof(int32_t));
                uint8_t * pd = resolve_elem_locked(sorted_ids, static_cast<int64_t>(base_e + idx_in_e), sizeof(int32_t));
                if (pd == nullptr) return CUDA_ERROR_INVALID_VALUE;
                std::memcpy(pd, &off, sizeof(int32_t));
            }
        }
        return CUDA_SUCCESS;
    }

    // 36. fused_moe_kernel_gptq_awq_<q4|q8>_tk<tk>_bm<bm>
    if (starts_with(sym, "fused_moe_kernel_gptq_awq_")) {
        char qbuf[8] = {};
        int  tk = 0, bm = 0;
        if (std::sscanf(sym.c_str(), "fused_moe_kernel_gptq_awq_%7[^_]_tk%d_bm%d", qbuf, &tk, &bm) != 3 ||
            tk <= 0 || bm <= 0) {
            return CUDA_ERROR_NOT_FOUND;
        }
        const bool is_q4 = (std::strcmp(qbuf, "q4") == 0);
        const bool is_q8 = (std::strcmp(qbuf, "q8") == 0);
        if (!is_q4 && !is_q8) return CUDA_ERROR_NOT_FOUND;

        const CUdeviceptr a_ptr      = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr b_ptr      = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr c_ptr      = arg_as<CUdeviceptr>(p, 2);
        const CUdeviceptr b_scale    = arg_as<CUdeviceptr>(p, 3);
        const CUdeviceptr sorted_ids = arg_as<CUdeviceptr>(p, 4);
        const CUdeviceptr expert_ids = arg_as<CUdeviceptr>(p, 5);
        const CUdeviceptr num_padded = arg_as<CUdeviceptr>(p, 6);
        const int32_t     N          = arg_as<int32_t>(p, 7);
        const int32_t     K          = arg_as<int32_t>(p, 8);
        const int32_t     EM         = arg_as<int32_t>(p, 9);
        const int32_t     num_valid  = arg_as<int32_t>(p, 10);
        const int64_t     s_am       = arg_as<int64_t>(p, 11);
        const int64_t     s_ak       = arg_as<int64_t>(p, 12);
        const int64_t     s_be       = arg_as<int64_t>(p, 13);
        const int64_t     s_bk       = arg_as<int64_t>(p, 14);
        const int64_t     s_bn       = arg_as<int64_t>(p, 15);
        const int64_t     s_cm       = arg_as<int64_t>(p, 16);
        const int64_t     s_cn       = arg_as<int64_t>(p, 17);
        const int64_t     s_bse      = arg_as<int64_t>(p, 18);
        const int64_t     s_bsk      = arg_as<int64_t>(p, 19);
        const int64_t     s_bsn      = arg_as<int64_t>(p, 20);

        uint8_t * pnp = resolve_elem_locked(num_padded, 0, sizeof(int32_t));
        if (pnp == nullptr) return CUDA_ERROR_INVALID_VALUE;
        int32_t padded_val = 0;
        std::memcpy(&padded_val, pnp, sizeof(int32_t));

        const int32_t n_m_blocks = (EM + bm - 1) / bm;
        for (int32_t pid_m = 0; pid_m < n_m_blocks; ++pid_m) {
            if (pid_m * bm >= padded_val) continue;
            uint8_t * pe = resolve_elem_locked(expert_ids, pid_m, sizeof(int32_t));
            if (pe == nullptr) return CUDA_ERROR_INVALID_VALUE;
            int32_t eid = 0;
            std::memcpy(&eid, pe, sizeof(int32_t));
            for (int32_t lm = 0; lm < bm; ++lm) {
                uint8_t * ps = resolve_elem_locked(sorted_ids, static_cast<int64_t>(pid_m) * bm + lm, sizeof(int32_t));
                if (ps == nullptr) return CUDA_ERROR_INVALID_VALUE;
                int32_t tok = 0;
                std::memcpy(&tok, ps, sizeof(int32_t));
                if (tok < 0 || tok >= num_valid) continue;
                if (eid == -1) {
                    for (int32_t n = 0; n < N; ++n) {
                        if (!store_elem_locked(c_ptr, tok * s_cm + n * s_cn, mock_dt::f16, 0.0f)) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                    }
                    continue;
                }
                const int64_t a_row = static_cast<int64_t>(tok) / tk;
                for (int32_t n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int32_t k = 0; k < K; ++k) {
                        float av = 0.0f, sc = 0.0f;
                        if (!load_elem_locked(a_ptr, a_row * s_am + k * s_ak, mock_dt::f16, &av) ||
                            !load_elem_locked(b_scale, eid * s_bse + (k / 32) * s_bsk + n * s_bsn, mock_dt::f16, &sc)) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                        const int64_t b_off =
                            is_q4 ? (eid * s_be + (k / 2) * s_bk + n * s_bn) : (eid * s_be + k * s_bk + n * s_bn);
                        uint8_t * pb = resolve_elem_locked(b_ptr, b_off, 1);
                        if (pb == nullptr) return CUDA_ERROR_INVALID_VALUE;
                        float qv = 0.0f;
                        if (is_q4) {
                            const int q = ((*pb) >> ((k & 1) * 4)) & 0xF;
                            qv          = static_cast<float>(q - 8);
                        } else {
                            qv = static_cast<float>(static_cast<int>(*pb) - 128);
                        }
                        const float w = fp16_to_fp32(fp32_to_fp16(qv * sc));
                        acc += static_cast<double>(av) * static_cast<double>(w);
                    }
                    if (!store_elem_locked(c_ptr, tok * s_cm + n * s_cn, mock_dt::f16, static_cast<float>(acc))) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 36b. w4a16_words_kernel_tk<tk>_bn<bn>
    if (starts_with(sym, "w4a16_words_kernel_")) {
        int tk = 0, bn = 0;
        if (std::sscanf(sym.c_str(), "w4a16_words_kernel_tk%d_bn%d", &tk, &bn) != 2 || tk <= 0 || bn <= 0) {
            return CUDA_ERROR_NOT_FOUND;
        }
        const CUdeviceptr X         = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr W         = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr S         = arg_as<CUdeviceptr>(p, 2);
        const CUdeviceptr I         = arg_as<CUdeviceptr>(p, 3);
        const CUdeviceptr Y         = arg_as<CUdeviceptr>(p, 4);
        const int32_t     N         = arg_as<int32_t>(p, 5);
        const int32_t     K         = arg_as<int32_t>(p, 6);
        const int64_t     stride_am = arg_as<int64_t>(p, 7);
        const int64_t     stride_we = arg_as<int64_t>(p, 8);
        const int64_t     stride_wn = arg_as<int64_t>(p, 9);
        const int64_t     stride_se = arg_as<int64_t>(p, 10);
        const int64_t     stride_sn = arg_as<int64_t>(p, 11);
        const int64_t     stride_cm = arg_as<int64_t>(p, 12);

        if (N <= 0 || K <= 0 || (K % 8) != 0) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        const unsigned int expected_gx = static_cast<unsigned int>((N + bn - 1) / bn);
        if (gx != expected_gx || gz != 1u) {
            return CUDA_ERROR_INVALID_VALUE;
        }

        const int32_t k_words = K / 8;
        for (int64_t route = 0; route < static_cast<int64_t>(gy); ++route) {
            uint8_t * pi = resolve_elem_locked(I, route, sizeof(int32_t));
            if (pi == nullptr) return CUDA_ERROR_INVALID_VALUE;
            int32_t expert = 0;
            std::memcpy(&expert, pi, sizeof(int32_t));
            if (expert < 0) {
                for (int32_t n = 0; n < N; ++n) {
                    if (!store_elem_locked(Y, route * stride_cm + n, mock_dt::f32, 0.0f)) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                }
                continue;
            }
            const int64_t a_row = route / static_cast<int64_t>(tk);
            for (int32_t n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int32_t word = 0; word < k_words; ++word) {
                    uint8_t * pw = resolve_elem_locked(
                        W, static_cast<int64_t>(expert) * stride_we + static_cast<int64_t>(n) * stride_wn + word,
                        sizeof(uint32_t));
                    uint8_t * ps = resolve_elem_locked(
                        S, static_cast<int64_t>(expert) * stride_se + static_cast<int64_t>(n) * stride_sn + (word / 4),
                        sizeof(uint16_t));
                    if (pw == nullptr || ps == nullptr) return CUDA_ERROR_INVALID_VALUE;
                    uint32_t wq = 0;
                    uint16_t sh = 0;
                    std::memcpy(&wq, pw, sizeof(uint32_t));
                    std::memcpy(&sh, ps, sizeof(uint16_t));
                    const float scale = fp16_to_fp32(sh);
                    float       part  = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        float xv = 0.0f;
                        if (!load_elem_locked(X, a_row * stride_am + static_cast<int64_t>(word) * 8 + j,
                                              mock_dt::f32, &xv)) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                        const float qv = static_cast<float>((wq >> (4 * j)) & 0xFu) - 8.0f;
                        part += qv * xv;
                    }
                    acc += part * scale;
                }
                if (!store_elem_locked(Y, route * stride_cm + n, mock_dt::f32, acc)) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 36c. w4a16_dense_fp16_valu_kernel_m<bm>_bn<bn>[_full]
    if (starts_with(sym, "w4a16_dense_fp16_valu_kernel_")) {
        int bm = 0, bn = 0;
        if (std::sscanf(sym.c_str(), "w4a16_dense_fp16_valu_kernel_m%d_bn%d", &bm, &bn) != 2 || bm <= 0 || bn <= 0) {
            return CUDA_ERROR_NOT_FOUND;
        }
        const CUdeviceptr X = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr W = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr S = arg_as<CUdeviceptr>(p, 2);
        const CUdeviceptr Y = arg_as<CUdeviceptr>(p, 3);
        int32_t           M = 1, N = 0, K = 0;
        int64_t           stride_am = 0, stride_wn = 0, stride_sn = 0, stride_cm = 0;
        if (bm == 1 && !ends_with(sym, "_full")) {
            // 8-arg m1 dropped form (+ 2 scratch): X, W, S, Y, N, K, stride_wn, stride_sn
            M         = 1;
            N         = arg_as<int32_t>(p, 4);
            K         = arg_as<int32_t>(p, 5);
            stride_wn = arg_as<int64_t>(p, 6);
            stride_sn = arg_as<int64_t>(p, 7);
        } else {
            // Full 11-arg form (+ 2 scratch): X, W, S, Y, M, N, K, stride_am, stride_wn, stride_sn, stride_cm
            M         = arg_as<int32_t>(p, 4);
            N         = arg_as<int32_t>(p, 5);
            K         = arg_as<int32_t>(p, 6);
            stride_am = arg_as<int64_t>(p, 7);
            stride_wn = arg_as<int64_t>(p, 8);
            stride_sn = arg_as<int64_t>(p, 9);
            stride_cm = arg_as<int64_t>(p, 10);
        }
        if (M <= 0 || M > bm || N <= 0 || K <= 0 || (K % 32) != 0) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        const unsigned int expected_gx = static_cast<unsigned int>((N + bn - 1) / bn);
        if (gx != expected_gx || gy != 1u || gz != 1u) {
            return CUDA_ERROR_INVALID_VALUE;
        }

        const int32_t k_groups = K / 32;
        for (int32_t m = 0; m < M; ++m) {
            for (int32_t n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int32_t g = 0; g < k_groups; ++g) {
                    uint8_t * ps = resolve_elem_locked(
                        S, static_cast<int64_t>(n) * stride_sn + g, sizeof(uint16_t));
                    if (ps == nullptr) return CUDA_ERROR_INVALID_VALUE;
                    uint16_t sh = 0;
                    std::memcpy(&sh, ps, sizeof(uint16_t));
                    const float scale   = fp16_to_fp32(sh);
                    float       grp_sum = 0.0f;
                    for (int w_idx = 0; w_idx < 4; ++w_idx) {
                        const int32_t word = g * 4 + w_idx;
                        uint8_t *     pw   = resolve_elem_locked(
                            W, static_cast<int64_t>(n) * stride_wn + word, sizeof(uint32_t));
                        if (pw == nullptr) return CUDA_ERROR_INVALID_VALUE;
                        uint32_t wq = 0;
                        std::memcpy(&wq, pw, sizeof(uint32_t));
                        float word_sum = 0.0f;
                        for (int j = 0; j < 8; ++j) {
                            float x_raw = 0.0f;
                            if (!load_elem_locked(X,
                                                  static_cast<int64_t>(m) * stride_am +
                                                      static_cast<int64_t>(word) * 8 + j,
                                                  mock_dt::f32, &x_raw)) {
                                return CUDA_ERROR_INVALID_VALUE;
                            }
                            const float x_h = fp16_to_fp32(fp32_to_fp16(x_raw));
                            const float qv  = static_cast<float>((wq >> (4 * j)) & 0xFu) - 8.0f;
                            word_sum        = fp16_to_fp32(fp32_to_fp16(word_sum + qv * x_h));
                        }
                        grp_sum = fp16_to_fp32(fp32_to_fp16(grp_sum + word_sum));
                    }
                    acc += grp_sum * scale;
                }
                if (!store_elem_locked(Y, static_cast<int64_t>(m) * stride_cm + n, mock_dt::f32, acc)) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 36d. dequant_q4_0_to_f16_kernel_bn<bn>_bk<bk>[_nok]
    if (starts_with(sym, "dequant_q4_0_to_f16_kernel_")) {
        int bn = 0, bk = 0;
        if (std::sscanf(sym.c_str(), "dequant_q4_0_to_f16_kernel_bn%d_bk%d", &bn, &bk) != 2 || bn <= 0 || bk <= 0) {
            return CUDA_ERROR_NOT_FOUND;
        }
        const CUdeviceptr W_u8    = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr S       = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr Out_f16 = arg_as<CUdeviceptr>(p, 2);
        const int32_t     N       = arg_as<int32_t>(p, 3);
        int32_t           K       = 0;
        int64_t           stride_wn = 0, stride_sn = 0, stride_on = 0;
        if (ends_with(sym, "_nok")) {
            stride_wn = arg_as<int64_t>(p, 4);
            stride_sn = arg_as<int64_t>(p, 5);
            stride_on = arg_as<int64_t>(p, 6);
            K         = static_cast<int32_t>(stride_on);
        } else {
            K         = arg_as<int32_t>(p, 4);
            stride_wn = arg_as<int64_t>(p, 5);
            stride_sn = arg_as<int64_t>(p, 6);
            stride_on = arg_as<int64_t>(p, 7);
        }
        if (N <= 0 || K <= 0 || (K % 32) != 0) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        const unsigned int expected_gx = static_cast<unsigned int>((N + bn - 1) / bn);
        const unsigned int expected_gy = static_cast<unsigned int>((K + bk - 1) / bk);
        if (gx != expected_gx || gy != expected_gy || gz != 1u) {
            return CUDA_ERROR_INVALID_VALUE;
        }

        const int32_t k_half = K / 2;
        for (int32_t n = 0; n < N; ++n) {
            for (int32_t p_idx = 0; p_idx < k_half; ++p_idx) {
                const int32_t g  = p_idx / 16;
                uint8_t *     pw = resolve_elem_locked(W_u8, static_cast<int64_t>(n) * stride_wn + p_idx, 1);
                uint8_t *     ps = resolve_elem_locked(S, static_cast<int64_t>(n) * stride_sn + g, sizeof(uint16_t));
                if (pw == nullptr || ps == nullptr) return CUDA_ERROR_INVALID_VALUE;
                const uint8_t byte = *pw;
                uint16_t      sh   = 0;
                std::memcpy(&sh, ps, sizeof(uint16_t));
                const float scale = fp16_to_fp32(sh);
                const float q_lo  = static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8);
                const float q_hi  = static_cast<float>(static_cast<int>((byte >> 4) & 0x0Fu) - 8);
                if (!store_elem_locked(Out_f16, static_cast<int64_t>(n) * stride_on + static_cast<int64_t>(p_idx) * 2,
                                       mock_dt::f16, q_lo * scale) ||
                    !store_elem_locked(Out_f16,
                                       static_cast<int64_t>(n) * stride_on + static_cast<int64_t>(p_idx) * 2 + 1,
                                       mock_dt::f16, q_hi * scale)) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 37. fused_moe_kernel_<dt>_tk<tk>_bm<bm>
    if (starts_with(sym, "fused_moe_kernel_")) {
        char dt_buf[16] = {};
        int  tk = 0, bm = 0;
        if (std::sscanf(sym.c_str(), "fused_moe_kernel_%15[^_]_tk%d_bm%d", dt_buf, &tk, &bm) != 3 ||
            tk <= 0 || bm <= 0) {
            return CUDA_ERROR_NOT_FOUND;
        }
        mock_dt dt;
        if (!parse_dt_tok(dt_buf, &dt)) return CUDA_ERROR_NOT_FOUND;

        const CUdeviceptr a_ptr      = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr b_ptr      = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr c_ptr      = arg_as<CUdeviceptr>(p, 2);
        const CUdeviceptr sorted_ids = arg_as<CUdeviceptr>(p, 3);
        const CUdeviceptr expert_ids = arg_as<CUdeviceptr>(p, 4);
        const CUdeviceptr num_padded = arg_as<CUdeviceptr>(p, 5);
        const int32_t     N          = arg_as<int32_t>(p, 6);
        const int32_t     K          = arg_as<int32_t>(p, 7);
        const int32_t     EM         = arg_as<int32_t>(p, 8);
        const int32_t     num_valid  = arg_as<int32_t>(p, 9);
        const int64_t     s_am       = arg_as<int64_t>(p, 10);
        const int64_t     s_ak       = arg_as<int64_t>(p, 11);
        const int64_t     s_be       = arg_as<int64_t>(p, 12);
        const int64_t     s_bk       = arg_as<int64_t>(p, 13);
        const int64_t     s_bn       = arg_as<int64_t>(p, 14);
        const int64_t     s_cm       = arg_as<int64_t>(p, 15);
        const int64_t     s_cn       = arg_as<int64_t>(p, 16);

        uint8_t * pnp = resolve_elem_locked(num_padded, 0, sizeof(int32_t));
        if (pnp == nullptr) return CUDA_ERROR_INVALID_VALUE;
        int32_t padded_val = 0;
        std::memcpy(&padded_val, pnp, sizeof(int32_t));

        const int32_t n_m_blocks = (EM + bm - 1) / bm;
        for (int32_t pid_m = 0; pid_m < n_m_blocks; ++pid_m) {
            if (pid_m * bm >= padded_val) continue;
            uint8_t * pe = resolve_elem_locked(expert_ids, pid_m, sizeof(int32_t));
            if (pe == nullptr) return CUDA_ERROR_INVALID_VALUE;
            int32_t eid = 0;
            std::memcpy(&eid, pe, sizeof(int32_t));
            for (int32_t lm = 0; lm < bm; ++lm) {
                uint8_t * ps = resolve_elem_locked(sorted_ids, static_cast<int64_t>(pid_m) * bm + lm, sizeof(int32_t));
                if (ps == nullptr) return CUDA_ERROR_INVALID_VALUE;
                int32_t tok = 0;
                std::memcpy(&tok, ps, sizeof(int32_t));
                if (tok < 0 || tok >= num_valid) continue;
                if (eid == -1) {
                    for (int32_t n = 0; n < N; ++n) {
                        if (!store_elem_locked(c_ptr, tok * s_cm + n * s_cn, mock_dt::f32, 0.0f)) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                    }
                    continue;
                }
                const int64_t a_row = static_cast<int64_t>(tok) / tk;
                for (int32_t n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int32_t k = 0; k < K; ++k) {
                        float av = 0.0f, bv = 0.0f;
                        if (!load_elem_locked(a_ptr, a_row * s_am + k * s_ak, dt, &av) ||
                            !load_elem_locked(b_ptr, eid * s_be + k * s_bk + n * s_bn, dt, &bv)) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                        acc += static_cast<double>(av) * static_cast<double>(bv);
                    }
                    if (!store_elem_locked(c_ptr, tok * s_cm + n * s_cn, mock_dt::f32, static_cast<float>(acc))) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 38. _recurrent_gdn_kernel_bv<bv>
    if (starts_with(sym, "_recurrent_gdn_kernel_")) {
        int bv = 0;
        if (std::sscanf(sym.c_str(), "_recurrent_gdn_kernel_bv%d", &bv) != 1 || bv <= 0) {
            return CUDA_ERROR_NOT_FOUND;
        }
        const CUdeviceptr Q     = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr Kp    = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr Vp    = arg_as<CUdeviceptr>(p, 2);
        const CUdeviceptr G     = arg_as<CUdeviceptr>(p, 3);
        const CUdeviceptr Beta  = arg_as<CUdeviceptr>(p, 4);
        const CUdeviceptr State = arg_as<CUdeviceptr>(p, 5);
        const CUdeviceptr Out   = arg_as<CUdeviceptr>(p, 6);
        const CUdeviceptr Final = arg_as<CUdeviceptr>(p, 7);
        const float       scale = arg_as<float>(p, 8);
        const int32_t     T     = arg_as<int32_t>(p, 9);
        const int32_t     H     = arg_as<int32_t>(p, 10);
        const int32_t     HV    = arg_as<int32_t>(p, 11);
        const int32_t     K     = arg_as<int32_t>(p, 12);
        const int32_t     V     = arg_as<int32_t>(p, 13);
        const int64_t     qs0 = arg_as<int64_t>(p, 14), qs1 = arg_as<int64_t>(p, 15), qs2 = arg_as<int64_t>(p, 16), qs3 = arg_as<int64_t>(p, 17);
        const int64_t     ks0 = arg_as<int64_t>(p, 18), ks1 = arg_as<int64_t>(p, 19), ks2 = arg_as<int64_t>(p, 20), ks3 = arg_as<int64_t>(p, 21);
        const int64_t     vs0 = arg_as<int64_t>(p, 22), vs1 = arg_as<int64_t>(p, 23), vs2 = arg_as<int64_t>(p, 24), vs3 = arg_as<int64_t>(p, 25);
        const int64_t     gs0 = arg_as<int64_t>(p, 26), gs1 = arg_as<int64_t>(p, 27), gs2 = arg_as<int64_t>(p, 28);
        const int64_t     bs0 = arg_as<int64_t>(p, 29), bs1 = arg_as<int64_t>(p, 30), bs2 = arg_as<int64_t>(p, 31);
        const int64_t     ss0 = arg_as<int64_t>(p, 32), ss1 = arg_as<int64_t>(p, 33), ss2 = arg_as<int64_t>(p, 34), ss3 = arg_as<int64_t>(p, 35);

        const int32_t nv   = (V + bv - 1) / bv;
        const int32_t pool = (HV > 0 && nv > 0) ? static_cast<int32_t>(gx) / (HV * nv) : 0;
        std::vector<float> acc(static_cast<size_t>(V) * static_cast<size_t>(K));
        std::vector<float> qv(static_cast<size_t>(K));
        std::vector<float> kv(static_cast<size_t>(K));
        for (int32_t n = 0; n < pool; ++n) {
            for (int32_t hv = 0; hv < HV; ++hv) {
                const int32_t h = hv / (HV / H);
                for (int32_t rv = 0; rv < V; ++rv) {
                    for (int32_t rk = 0; rk < K; ++rk) {
                        if (!load_elem_locked(State, n * ss0 + hv * ss1 + rv * ss2 + rk * ss3, mock_dt::f32,
                                              &acc[static_cast<size_t>(rv) * K + rk])) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                    }
                }
                for (int32_t t = 0; t < T; ++t) {
                    for (int32_t rk = 0; rk < K; ++rk) {
                        if (!load_elem_locked(Q, n * qs0 + t * qs1 + h * qs2 + rk * qs3, mock_dt::f32, &qv[rk]) ||
                            !load_elem_locked(Kp, n * ks0 + t * ks1 + h * ks2 + rk * ks3, mock_dt::f32, &kv[rk])) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                        qv[rk] *= scale;
                    }
                    float gv = 0.0f, bv_sc = 0.0f;
                    if (!load_elem_locked(G, n * gs0 + t * gs1 + hv * gs2, mock_dt::f32, &gv) ||
                        !load_elem_locked(Beta, n * bs0 + t * bs1 + hv * bs2, mock_dt::f32, &bv_sc)) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                    const float decay = std::exp(gv);
                    for (int32_t rv = 0; rv < V; ++rv) {
                        float vv = 0.0f;
                        if (!load_elem_locked(Vp, n * vs0 + t * vs1 + hv * vs2 + rv * vs3, mock_dt::f32, &vv)) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                        double sk = 0.0;
                        for (int32_t rk = 0; rk < K; ++rk) {
                            acc[static_cast<size_t>(rv) * K + rk] *= decay;
                            sk += static_cast<double>(acc[static_cast<size_t>(rv) * K + rk]) * static_cast<double>(kv[rk]);
                        }
                        const float delta = (vv - static_cast<float>(sk)) * bv_sc;
                        double      out_v = 0.0;
                        for (int32_t rk = 0; rk < K; ++rk) {
                            acc[static_cast<size_t>(rv) * K + rk] += delta * kv[rk];
                            out_v += static_cast<double>(acc[static_cast<size_t>(rv) * K + rk]) * static_cast<double>(qv[rk]);
                        }
                        const int64_t tok = static_cast<int64_t>(n) * T + t;
                        if (!store_elem_locked(Out, (tok * HV + hv) * V + rv, mock_dt::f32, static_cast<float>(out_v))) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                    }
                }
                for (int32_t rv = 0; rv < V; ++rv) {
                    for (int32_t rk = 0; rk < K; ++rk) {
                        if (!store_elem_locked(Final, n * ss0 + hv * ss1 + rv * ss2 + rk * ss3, mock_dt::f32,
                                               acc[static_cast<size_t>(rv) * K + rk])) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                    }
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 39. conv_depthwise2d_forward_kernel_w<cw>
    if (starts_with(sym, "conv_depthwise2d_forward_kernel_")) {
        int cw = 0;
        if (std::sscanf(sym.c_str(), "conv_depthwise2d_forward_kernel_w%d", &cw) != 1 || cw <= 0) {
            return CUDA_ERROR_NOT_FOUND;
        }
        const CUdeviceptr inp   = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr w     = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr out   = arg_as<CUdeviceptr>(p, 2);
        const int32_t     in_n  = arg_as<int32_t>(p, 3);
        const int32_t     in_w  = arg_as<int32_t>(p, 4);
        const int32_t     out_c = arg_as<int32_t>(p, 5);
        const int32_t     out_w = arg_as<int32_t>(p, 6);
        const int64_t     i_sn  = arg_as<int64_t>(p, 7);
        const int64_t     i_sc  = arg_as<int64_t>(p, 8);
        const int64_t     i_sw  = arg_as<int64_t>(p, 9);
        const int64_t     w_sn  = arg_as<int64_t>(p, 10);
        const int64_t     w_sw  = arg_as<int64_t>(p, 11);
        const int64_t     o_sn  = arg_as<int64_t>(p, 12);
        const int64_t     o_sc  = arg_as<int64_t>(p, 13);
        const int64_t     o_sw  = arg_as<int64_t>(p, 14);
        for (int32_t n = 0; n < in_n; ++n) {
            for (int32_t ow = 0; ow < out_w; ++ow) {
                for (int32_t oc = 0; oc < out_c; ++oc) {
                    float acc = 0.0f;
                    for (int32_t kw = 0; kw < cw; ++kw) {
                        const int32_t iw = ow + kw;
                        if (iw < 0 || iw >= in_w) continue;
                        float iv = 0.0f, wv = 0.0f;
                        if (!load_elem_locked(inp, n * i_sn + oc * i_sc + iw * i_sw, mock_dt::f32, &iv) ||
                            !load_elem_locked(w, oc * w_sn + kw * w_sw, mock_dt::f32, &wv)) {
                            return CUDA_ERROR_INVALID_VALUE;
                        }
                        acc += iv * wv;
                    }
                    if (!store_elem_locked(out, n * o_sn + oc * o_sc + ow * o_sw, mock_dt::f32, acc)) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 40. _mrope_key_tail_kernel_<dt>_d<rdim>_<mrope|imrope>
    if (starts_with(sym, "_mrope_key_tail_kernel_")) {
        char dt_buf[16] = {}, mode_buf[16] = {};
        int  rdim = 0;
        if (std::sscanf(sym.c_str(), "_mrope_key_tail_kernel_%15[^_]_d%d_%15s", dt_buf, &rdim, mode_buf) != 3 ||
            rdim <= 0) {
            return CUDA_ERROR_NOT_FOUND;
        }
        mock_dt dt;
        if (!parse_dt_tok(dt_buf, &dt)) return CUDA_ERROR_NOT_FOUND;
        const bool        interleaved = (std::strcmp(mode_buf, "imrope") == 0);
        const CUdeviceptr k_ptr       = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr cache_ptr   = arg_as<CUdeviceptr>(p, 1);
        const CUdeviceptr pos_ptr     = arg_as<CUdeviceptr>(p, 2);
        const int32_t     n_tokens    = arg_as<int32_t>(p, 3);
        const int32_t     k_heads     = arg_as<int32_t>(p, 4);
        const int32_t     head_size   = arg_as<int32_t>(p, 5);
        const int32_t     st          = arg_as<int32_t>(p, 6);
        const int32_t     sh          = arg_as<int32_t>(p, 7);
        const int32_t     sw          = arg_as<int32_t>(p, 8);
        const int32_t     half        = rdim / 2;

        for (int32_t row = 0; row < n_tokens; ++row) {
            int64_t p0 = 0, p1 = 0, p2 = 0;
            if (!load_idx_locked(pos_ptr, row, false, &p0) ||
                !load_idx_locked(pos_ptr, n_tokens + row, false, &p1) ||
                !load_idx_locked(pos_ptr, n_tokens * 2 + row, false, &p2)) {
                return CUDA_ERROR_INVALID_VALUE;
            }
            for (int32_t h = 0; h < k_heads; ++h) {
                const int64_t base = (static_cast<int64_t>(row) * k_heads + h) * head_size;
                for (int32_t pair = 0; pair < half; ++pair) {
                    int axis = 0;
                    if (interleaved) {
                        const int mod3 = pair % 3;
                        if (mod3 == 1 && pair < sh * 3)      axis = 1;
                        else if (mod3 == 2 && pair < sw * 3) axis = 2;
                        else                                 axis = 0;
                    } else {
                        if (pair < st)           axis = 0;
                        else if (pair < st + sh) axis = 1;
                        else                     axis = 2;
                    }
                    const int64_t pid_v = (axis == 0) ? p0 : (axis == 1 ? p1 : p2);
                    float         cv = 0.0f, sv = 0.0f, x0 = 0.0f, x1 = 0.0f;
                    if (!load_elem_locked(cache_ptr, pid_v * rdim + pair, mock_dt::f32, &cv) ||
                        !load_elem_locked(cache_ptr, pid_v * rdim + half + pair, mock_dt::f32, &sv) ||
                        !load_elem_locked(k_ptr, base + pair, dt, &x0) ||
                        !load_elem_locked(k_ptr, base + pair + half, dt, &x1)) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                    if (!store_elem_locked(k_ptr, base + pair, dt, x0 * cv - x1 * sv) ||
                        !store_elem_locked(k_ptr, base + pair + half, dt, x1 * cv + x0 * sv)) {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                }
            }
        }
        return CUDA_SUCCESS;
    }

    // 41. l2_norm_kernel
    if (sym == "l2_norm_kernel") {
        const CUdeviceptr X   = arg_as<CUdeviceptr>(p, 0);
        const CUdeviceptr Out = arg_as<CUdeviceptr>(p, 1);
        const int64_t     M   = arg_as<int64_t>(p, 2);
        const int64_t     N   = arg_as<int64_t>(p, 3);
        for (int64_t r = 0; r < M; ++r) {
            double ss = 0.0;
            for (int64_t c = 0; c < N; ++c) {
                float v = 0.0f;
                if (!load_elem_locked(X, r * N + c, mock_dt::f32, &v)) return CUDA_ERROR_INVALID_VALUE;
                ss += static_cast<double>(v) * static_cast<double>(v);
            }
            if (!store_elem_locked(Out, r, mock_dt::f32, std::sqrt(static_cast<float>(ss)))) {
                return CUDA_ERROR_INVALID_VALUE;
            }
        }
        return CUDA_SUCCESS;
    }

    return CUDA_ERROR_NOT_FOUND;
}

}  // namespace

extern "C" {

CUresult cuInit(unsigned int) { return CUDA_SUCCESS; }

CUresult cuDriverGetVersion(int * driverVersion) {
    if (driverVersion == nullptr) return CUDA_ERROR_INVALID_VALUE;
    *driverVersion = 10020;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetCount(int * count) {
    if (count == nullptr) return CUDA_ERROR_INVALID_VALUE;
    *count = FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGet(CUdevice * device, int ordinal) {
    if (device == nullptr || ordinal < 0 || ordinal >= FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT) return CUDA_ERROR_NO_DEVICE;
    *device = ordinal;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetName(char * name, int len, CUdevice dev) {
    if (name == nullptr || len <= 0 || dev < 0 || dev >= FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT) return CUDA_ERROR_INVALID_VALUE;
    std::snprintf(name, static_cast<size_t>(len), "Iluvatar BI-V150 (host mock)");
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetAttribute(int * pi, CUdevice_attribute attrib, CUdevice dev) {
    if (pi == nullptr || dev < 0 || dev >= FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT) return CUDA_ERROR_INVALID_VALUE;
    switch (attrib) {
        case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: *pi = 7;  return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: *pi = 1;  return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT:     *pi = 16; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_WARP_SIZE:                *pi = 64; return CUDA_SUCCESS;
    }
    return CUDA_ERROR_INVALID_VALUE;
}

CUresult cuDeviceTotalMem(size_t * bytes, CUdevice dev) {
    if (bytes == nullptr || dev < 0 || dev >= FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT) return CUDA_ERROR_INVALID_VALUE;
    *bytes = static_cast<size_t>(k_total_vram_bytes);
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetPCIBusId(char * pciBusId, int len, CUdevice dev) {
    if (pciBusId == nullptr || len <= 0 || dev < 0 || dev >= FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT) return CUDA_ERROR_INVALID_VALUE;
    std::snprintf(pciBusId, static_cast<size_t>(len), "0000:16:00.0");
    return CUDA_SUCCESS;
}

CUresult cuDevicePrimaryCtxRetain(CUcontext * pctx, CUdevice dev) {
    if (pctx == nullptr || dev < 0 || dev >= FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT) return CUDA_ERROR_INVALID_VALUE;
    *pctx = const_cast<int *>(&k_mock_ctx_token);
    return CUDA_SUCCESS;
}

CUresult cuDevicePrimaryCtxRelease(CUdevice) { return CUDA_SUCCESS; }

CUresult cuCtxSetCurrent(CUcontext ctx) {
    std::lock_guard<std::mutex> lock(g_mu);
    g_current_ctx = ctx;
    return CUDA_SUCCESS;
}

CUresult cuMemGetInfo(size_t * free_mem, size_t * total_mem) {
    std::lock_guard<std::mutex> lock(g_mu);
    const size_t                total = static_cast<size_t>(k_total_vram_bytes);
    if (total_mem != nullptr) *total_mem = total;
    if (free_mem != nullptr)  *free_mem  = g_allocated_bytes < total ? total - g_allocated_bytes : 0;
    return CUDA_SUCCESS;
}

CUresult cuMemAlloc(CUdeviceptr * dptr, size_t bytesize) {
    if (dptr == nullptr || bytesize == 0) return CUDA_ERROR_INVALID_VALUE;
    const size_t map_sz = page_align(bytesize);
    void *       guard  = ::mmap(nullptr, map_sz, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (guard == MAP_FAILED) return CUDA_ERROR_OUT_OF_MEMORY;
    std::lock_guard<std::mutex> lock(g_mu);
    shadow_allocation           a;
    a.guard_addr        = guard;
    a.mmap_size         = map_sz;
    a.req_size          = bytesize;
    a.bytes.assign(bytesize, 0);
    const uintptr_t key = reinterpret_cast<uintptr_t>(guard);
    g_allocs[key]       = std::move(a);
    g_allocated_bytes += bytesize;
    *dptr = static_cast<CUdeviceptr>(key);
    return CUDA_SUCCESS;
}

CUresult cuMemFree(CUdeviceptr dptr) {
    if (dptr == 0) return CUDA_SUCCESS;
    std::lock_guard<std::mutex> lock(g_mu);
    auto                        it = g_allocs.find(static_cast<uintptr_t>(dptr));
    if (it == g_allocs.end()) return CUDA_ERROR_INVALID_VALUE;
    g_allocated_bytes -= it->second.req_size;
    ::munmap(it->second.guard_addr, it->second.mmap_size);
    g_allocs.erase(it);
    return CUDA_SUCCESS;
}

CUresult cuMemsetD8(CUdeviceptr dstDevice, unsigned char uc, size_t N) {
    if (N == 0) return CUDA_SUCCESS;
    std::lock_guard<std::mutex> lock(g_mu);
    uint8_t *                   dst = resolve_shadow_locked(dstDevice, N);
    if (dst == nullptr) return CUDA_ERROR_INVALID_VALUE;
    std::memset(dst, uc, N);
    return CUDA_SUCCESS;
}

CUresult cuMemcpyHtoD(CUdeviceptr dstDevice, const void * srcHost, size_t ByteCount) {
    if (ByteCount == 0) return CUDA_SUCCESS;
    if (srcHost == nullptr) return CUDA_ERROR_INVALID_VALUE;
    std::lock_guard<std::mutex> lock(g_mu);
    uint8_t *                   dst = resolve_shadow_locked(dstDevice, ByteCount);
    if (dst == nullptr) return CUDA_ERROR_INVALID_VALUE;
    std::memcpy(dst, srcHost, ByteCount);
    return CUDA_SUCCESS;
}

CUresult cuMemcpyDtoH(void * dstHost, CUdeviceptr srcDevice, size_t ByteCount) {
    if (ByteCount == 0) return CUDA_SUCCESS;
    if (dstHost == nullptr) return CUDA_ERROR_INVALID_VALUE;
    std::lock_guard<std::mutex> lock(g_mu);
    uint8_t *                   src = resolve_shadow_locked(srcDevice, ByteCount);
    if (src == nullptr) return CUDA_ERROR_INVALID_VALUE;
    std::memcpy(dstHost, src, ByteCount);
    return CUDA_SUCCESS;
}

CUresult cuMemcpyDtoD(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) {
    if (ByteCount == 0) return CUDA_SUCCESS;
    std::lock_guard<std::mutex> lock(g_mu);
    uint8_t *                   dst = resolve_shadow_locked(dstDevice, ByteCount);
    uint8_t *                   src = resolve_shadow_locked(srcDevice, ByteCount);
    if (dst == nullptr || src == nullptr) return CUDA_ERROR_INVALID_VALUE;
    std::memmove(dst, src, ByteCount);
    return CUDA_SUCCESS;
}

CUresult cuStreamCreate(CUstream * phStream, unsigned int) {
    if (phStream == nullptr) return CUDA_ERROR_INVALID_VALUE;
    *phStream = new mock_stream;
    return CUDA_SUCCESS;
}

CUresult cuStreamDestroy(CUstream hStream) {
    delete static_cast<mock_stream *>(hStream);
    return CUDA_SUCCESS;
}

CUresult cuStreamSynchronize(CUstream hStream) {
    if (hStream != nullptr) {
        auto * st = static_cast<mock_stream *>(hStream);
        ++st->sync_calls;
        const char * fail_on = std::getenv("FLAGOS_ILUVATAR_TEST_FAIL_SYNC_ON_CALL");
        if (fail_on != nullptr && fail_on[0] != '\0') {
            const uint64_t target = static_cast<uint64_t>(std::strtoull(fail_on, nullptr, 10));
            if (target > 0 && st->sync_calls == target) {
                return CUDA_ERROR_UNKNOWN;
            }
        }
    }
    return CUDA_SUCCESS;
}

CUresult cuEventCreate(CUevent * phEvent, unsigned int) {
    if (phEvent == nullptr) return CUDA_ERROR_INVALID_VALUE;
    const char * fail_ev = std::getenv("FLAGOS_ILUVATAR_TEST_FAIL_EVENT");
    if (fail_ev != nullptr && std::strcmp(fail_ev, "1") == 0) {
        return CUDA_ERROR_UNKNOWN;
    }
    *phEvent = new mock_event;
    return CUDA_SUCCESS;
}

CUresult cuEventDestroy(CUevent hEvent) {
    delete static_cast<mock_event *>(hEvent);
    return CUDA_SUCCESS;
}

CUresult cuEventRecord(CUevent hEvent, CUstream hStream) {
    if (hEvent == nullptr || hStream == nullptr) return CUDA_ERROR_INVALID_VALUE;
    std::lock_guard<std::mutex> lock(g_mu);
    auto *                      ev = static_cast<mock_event *>(hEvent);
    ev->gpu_ns                     = g_mock_gpu_ns;
    ev->recorded                   = true;
    return CUDA_SUCCESS;
}

CUresult cuEventElapsedTime(float * pMilliseconds, CUevent hStart, CUevent hEnd) {
    if (pMilliseconds == nullptr || hStart == nullptr || hEnd == nullptr) return CUDA_ERROR_INVALID_VALUE;
    const auto * s = static_cast<const mock_event *>(hStart);
    const auto * e = static_cast<const mock_event *>(hEnd);
    if (!s->recorded || !e->recorded) return CUDA_ERROR_INVALID_VALUE;
    const uint64_t diff = e->gpu_ns >= s->gpu_ns ? (e->gpu_ns - s->gpu_ns) : 0;
    *pMilliseconds      = static_cast<float>(static_cast<double>(diff) * 1e-6);
    return CUDA_SUCCESS;
}

CUresult cuStreamBeginCapture(CUstream hStream, CUstreamCaptureMode) {
    if (hStream == nullptr) return CUDA_ERROR_INVALID_VALUE;
    std::lock_guard<std::mutex> lock(g_mu);
    auto *                      st = static_cast<mock_stream *>(hStream);
    if (st->capturing) return CUDA_ERROR_INVALID_VALUE;
    st->capturing = true;
    st->captured.clear();
    return CUDA_SUCCESS;
}

CUresult cuStreamEndCapture(CUstream hStream, CUgraph * phGraph) {
    if (hStream == nullptr || phGraph == nullptr) return CUDA_ERROR_INVALID_VALUE;
    std::lock_guard<std::mutex> lock(g_mu);
    auto *                      st = static_cast<mock_stream *>(hStream);
    if (!st->capturing) return CUDA_ERROR_INVALID_VALUE;
    st->capturing = false;
    auto * g      = new mock_graph;
    g->ops        = std::move(st->captured);
    st->captured.clear();
    *phGraph = g;
    return CUDA_SUCCESS;
}

CUresult cuGraphInstantiate(CUgraphExec * phGraphExec, CUgraph hGraph, CUgraphNode *, char *, size_t) {
    if (phGraphExec == nullptr || hGraph == nullptr) return CUDA_ERROR_INVALID_VALUE;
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
    if (hGraphExec == nullptr || hStream == nullptr) return CUDA_ERROR_INVALID_VALUE;
    std::lock_guard<std::mutex> lock(g_mu);
    if (g_current_ctx == nullptr) return CUDA_ERROR_UNKNOWN;
    const auto * ex = static_cast<const mock_graph_exec *>(hGraphExec);
    for (const mock_captured_op & op : ex->ops) {
        std::vector<void *> ptrs(op.arg_slots.size());
        for (size_t i = 0; i < op.arg_slots.size(); ++i) {
            ptrs[i] = const_cast<uint64_t *>(&op.arg_slots[i]);
        }
        const CUresult st = dispatch_mock_kernel_locked(op.symbol, op.gx, op.gy, op.gz, ptrs.data());
        if (st != CUDA_SUCCESS) return st;
    }
    return CUDA_SUCCESS;
}

CUresult cuGraphExecDestroy(CUgraphExec hGraphExec) {
    delete static_cast<mock_graph_exec *>(hGraphExec);
    return CUDA_SUCCESS;
}

CUresult cuModuleLoadData(CUmodule * module, const void * image) {
    if (module == nullptr || image == nullptr) return CUDA_ERROR_INVALID_VALUE;
    *module = new mock_module;
    return CUDA_SUCCESS;
}

CUresult cuModuleUnload(CUmodule hmod) {
    auto * m = static_cast<mock_module *>(hmod);
    if (m != nullptr) {
        for (mock_function * fn : m->fns) delete fn;
        delete m;
    }
    return CUDA_SUCCESS;
}

CUresult cuModuleGetFunction(CUfunction * hfunc, CUmodule hmod, const char * name) {
    if (hfunc == nullptr || hmod == nullptr || name == nullptr) return CUDA_ERROR_INVALID_VALUE;
    if (mock_symbol_nparams(name) == 0) return CUDA_ERROR_NOT_FOUND;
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
    const char * fail_launch = std::getenv("FLAGOS_ILUVATAR_TEST_FAIL_LAUNCH");
    if (fail_launch != nullptr && std::strcmp(fail_launch, "1") == 0) {
        return CUDA_ERROR_UNKNOWN;
    }
    std::lock_guard<std::mutex> lock(g_mu);
    if (g_current_ctx == nullptr) return CUDA_ERROR_UNKNOWN;

    const auto *        fn  = static_cast<const mock_function *>(f);
    const std::string & sym = fn->symbol;
    auto *              st  = static_cast<mock_stream *>(hStream);
    if (st->capturing) {
        const size_t np = mock_symbol_nparams(sym);
        if (np == 0) return CUDA_ERROR_NOT_FOUND;
        mock_captured_op op;
        op.symbol  = sym;
        op.gx      = gridDimX;
        op.gy      = gridDimY;
        op.gz      = gridDimZ;
        op.arg_slots.resize(np, 0);
        for (size_t i = 0; i < np; ++i) {
            if (kernelParams[i] == nullptr) return CUDA_ERROR_INVALID_VALUE;
            std::memcpy(&op.arg_slots[i], kernelParams[i], sizeof(uint64_t));
        }
        st->captured.push_back(std::move(op));
        return CUDA_SUCCESS;
    }

    return dispatch_mock_kernel_locked(sym, gridDimX, gridDimY, gridDimZ, kernelParams);
}

}  // extern "C"
