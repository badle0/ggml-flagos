#include "flagos-spacemit-weights.h"

#include "flagos-spacemit-ime-kernels.h"
#include "flagos-spacemit-kernels.h"
#include "flagos-spacemit-x100.h"

#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <system_error>
#include <thread>
#include <vector>

// llama.cpp's KV/indexer/PLE cache and recurrent state tensors, named cache_* before allocation
// (src/llama-kv-cache.cpp, src/llama-memory-recurrent.cpp, src/llama-memory-hybrid-idx.cpp)
static bool spacemit_is_cache_name(const char * name) {
    return std::strncmp(name, "cache_", 6) == 0;
}

// Huge lazy-mmap per-layer embedding tables (Qwen4 PLE) are gather-only and must stay in ggml's plain layout.
static bool spacemit_is_plain_only_name(const char * name) {
    return std::strcmp(name, "per_layer_token_embd.weight") == 0;
}

namespace {

enum expert_q4_0 : int { expert_q4_0_plain = 0, expert_q4_0_m8 = 1 };

// FLAGOS_SPACEMIT_EXPERT_Q4_0 (plan.md "The Q4_0 experts: the fork's signed layout and 8-row kernel"): how a 3-D Q4_0
// weight is stored and multiplied. m8, unset or empty (the default since the K3 run of 2026-11-22): the q4_0s layout
// and the fork's kernels, an expert's rows in groups of 8, then one of 4 and single rows. plain: q4_0 32x256 and the
// 4-row and 1-row kernels before it, the fallback until the K3 has confirmed the default. Parsed once
// (spacemit_cached_switch); anything else, pad8 (a removed arm) included, warns once per parse generation and keeps
// the default. A weight's layout is decided at its load, so a process is assumed not to change this switch after its
// first weight: every reader (the allocation size, the repack, the read-back, the claims) must see one value
int parse_expert_q4_0() {
    const char * v = std::getenv("FLAGOS_SPACEMIT_EXPERT_Q4_0");
    if (v == nullptr || *v == '\0' || std::strcmp(v, "m8") == 0) {
        return expert_q4_0_m8;
    }
    if (std::strcmp(v, "plain") == 0) {
        return expert_q4_0_plain;
    }
    static std::atomic<uint32_t> warned_in{ 0 };
    const uint32_t               generation = spacemit_switches_generation();
    if (warned_in.exchange(generation) != generation) {
        GGML_LOG_WARN("%s: FLAGOS_SPACEMIT_EXPERT_Q4_0=%s: not m8 or plain, the default (m8) kept\n", __func__, v);
    }
    return expert_q4_0_m8;
}

int expert_q4_0_from_env() {
    static std::atomic<int>      value{ expert_q4_0_m8 };
    static std::atomic<uint32_t> seen{ 0 };
    return spacemit_cached_switch(value, seen, parse_expert_q4_0);
}

// FLAGOS_SPACEMIT_ROUTER: how the F32 MoE router weight is stored. q8, unset or empty (the default): quantized to Q8_0
// at load in the q8_0 32x32 layout and run by the 8-bit matmul, as SpacemiT's fork does. f32: plain, run by
// mul_mat.f32, the way back. Parsed once (spacemit_cached_switch); anything else warns once per parse generation and
// keeps the default. As FLAGOS_SPACEMIT_EXPERT_Q4_0, a process must not change it after its first weight
int parse_router() {
    const char * v = std::getenv("FLAGOS_SPACEMIT_ROUTER");
    if (v == nullptr || *v == '\0' || std::strcmp(v, "q8") == 0) {
        return 1;
    }
    if (std::strcmp(v, "f32") == 0) {
        return 0;
    }
    static std::atomic<uint32_t> warned_in{ 0 };
    const uint32_t               generation = spacemit_switches_generation();
    if (warned_in.exchange(generation) != generation) {
        GGML_LOG_WARN("%s: FLAGOS_SPACEMIT_ROUTER=%s: not f32 or q8, the default (q8) kept\n", __func__, v);
    }
    return 1;
}

int router_from_env() {
    static std::atomic<int>      value{ 1 };
    static std::atomic<uint32_t> seen{ 0 };
    return spacemit_cached_switch(value, seen, parse_router);
}

constexpr int dense_q4_1_q8            = -1;
constexpr int dense_q4_1_int8          = 0;
constexpr int dense_q4_1_default       = 16;
constexpr int dense_q4_1_max_threshold = 4096;

// FLAGOS_SPACEMIT_DENSE_Q4_1: how 2-D Q4_1 weights with K % 256 == 0 are stored and multiplied.
// f16, unset or empty (default): q4_1_min_32x256 layout, FP16 from 16 rows; f16:<rows> (1..4096): FP16 from <rows>;
// int8: q4_1_min_32x256 layout, INT8 at all row counts; q8: legacy q4_1_q8_0_32x32 layout. Parsed once
// (spacemit_cached_switch); anything else warns once per parse generation and keeps the default. As
// FLAGOS_SPACEMIT_EXPERT_Q4_0, a process must not change between q8 and min after its first Q4_1 weight
int parse_dense_q4_1() {
    const char * v = std::getenv("FLAGOS_SPACEMIT_DENSE_Q4_1");
    if (v == nullptr || *v == '\0' || std::strcmp(v, "f16") == 0) {
        return dense_q4_1_default;
    }
    if (std::strcmp(v, "int8") == 0) {
        return dense_q4_1_int8;
    }
    if (std::strcmp(v, "q8") == 0) {
        return dense_q4_1_q8;
    }
    if (std::strncmp(v, "f16:", 4) == 0) {
        const char * digits = v + 4;
        const size_t len    = std::strlen(digits);
        bool         ok     = len >= 1 && len <= 4;
        for (size_t i = 0; ok && i < len; i++) {
            ok = digits[i] >= '0' && digits[i] <= '9';
        }
        const int rows = ok ? std::atoi(digits) : 0;
        if (rows >= 1 && rows <= dense_q4_1_max_threshold) {
            return rows;
        }
    }
    static std::atomic<uint32_t> warned_in{ 0 };
    const uint32_t               generation = spacemit_switches_generation();
    if (warned_in.exchange(generation) != generation) {
        GGML_LOG_WARN(
            "%s: FLAGOS_SPACEMIT_DENSE_Q4_1=%s: not q8, int8, f16 or f16:<rows>, the default (f16) kept\n",
            __func__, v);
    }
    return dense_q4_1_default;
}

int dense_q4_1_from_env() {
    static std::atomic<int>      value{ dense_q4_1_default };
    static std::atomic<uint32_t> seen{ 0 };
    return spacemit_cached_switch(value, seen, parse_dense_q4_1);
}

enum q6_compact_setting : int { q6_compact_off = 0, q6_compact_auto = 1, q6_compact_all = 2 };

// FLAGOS_SPACEMIT_Q6_COMPACT: auto, unset or empty (default): 2-D Q6_K LM-head / large-N (N >= 32768) weights take the
// lossless q6_k_compact_32x256 layout; all: every 2-D Q6_K weight takes q6_k_compact_32x256; off: all Q6_K keeps
// q6_k_q8_0_32x32. Parsed once; unknown values warn once per parse generation and keep auto.
int parse_q6_compact() {
    const char * v = std::getenv("FLAGOS_SPACEMIT_Q6_COMPACT");
    if (v == nullptr || *v == '\0' || std::strcmp(v, "auto") == 0) {
        return q6_compact_auto;
    }
    if (std::strcmp(v, "all") == 0) {
        return q6_compact_all;
    }
    if (std::strcmp(v, "off") == 0) {
        return q6_compact_off;
    }
    static std::atomic<uint32_t> warned_in{ 0 };
    const uint32_t               generation = spacemit_switches_generation();
    if (warned_in.exchange(generation) != generation) {
        GGML_LOG_WARN("%s: FLAGOS_SPACEMIT_Q6_COMPACT=%s: not auto, all or off, the default (auto) kept\n", __func__,
                      v);
    }
    return q6_compact_auto;
}

int q6_compact_from_env() {
    static std::atomic<int>      value{ q6_compact_auto };
    static std::atomic<uint32_t> seen{ 0 };
    return spacemit_cached_switch(value, seen, parse_q6_compact);
}

constexpr int dense_q4_k_off           = -1;
constexpr int dense_q4_k_int8          = 0;
constexpr int dense_q4_k_default       = 16;
constexpr int dense_q4_k_max_threshold = 4096;

// FLAGOS_SPACEMIT_DENSE_Q4_K: f16, unset or empty (default): q4_k_q41_32x32, FP16 from 16 rows;
// f16:<rows> (1..4096): FP16 from <rows>; int8: INT8 at all row counts; off: plain (CPU fallback).
int parse_dense_q4_k() {
    const char * v = std::getenv("FLAGOS_SPACEMIT_DENSE_Q4_K");
    if (v == nullptr || *v == '\0' || std::strcmp(v, "f16") == 0) {
        return dense_q4_k_default;
    }
    if (std::strcmp(v, "int8") == 0) {
        return dense_q4_k_int8;
    }
    if (std::strcmp(v, "off") == 0) {
        return dense_q4_k_off;
    }
    if (std::strncmp(v, "f16:", 4) == 0) {
        const char * digits = v + 4;
        const size_t len    = std::strlen(digits);
        bool         ok     = len >= 1 && len <= 4;
        for (size_t i = 0; ok && i < len; i++) {
            ok = digits[i] >= '0' && digits[i] <= '9';
        }
        const int rows = ok ? std::atoi(digits) : 0;
        if (rows >= 1 && rows <= dense_q4_k_max_threshold) {
            return rows;
        }
    }
    static std::atomic<uint32_t> warned_in{ 0 };
    const uint32_t               generation = spacemit_switches_generation();
    if (warned_in.exchange(generation) != generation) {
        GGML_LOG_WARN(
            "%s: FLAGOS_SPACEMIT_DENSE_Q4_K=%s: not off, int8, f16 or f16:<rows>, the default (f16) kept\n",
            __func__, v);
    }
    return dense_q4_k_default;
}

int dense_q4_k_from_env() {
    static std::atomic<int>      value{ dense_q4_k_default };
    static std::atomic<uint32_t> seen{ 0 };
    return spacemit_cached_switch(value, seen, parse_dense_q4_k);
}

constexpr int64_t q6_compact_auto_min_n = 32768;

bool is_q6_compact_name(const char * name) {
    return std::strcmp(name, "output.weight") == 0 || std::strcmp(name, "token_embd.weight") == 0;
}

// the MoE router weight as SpacemiT's fork recognizes it: a name containing ffn_gate_inp, not shexp (the shared
// expert's gate), ending in .weight
bool is_router_name(const char * name) {
    const size_t n = std::strlen(name);
    return std::strstr(name, "ffn_gate_inp") != nullptr && std::strstr(name, "shexp") == nullptr && n > 7 &&
           std::strcmp(name + n - 7, ".weight") == 0;
}

}  // namespace

uint32_t spacemit_expert_q4_0() {
    return (uint32_t) expert_q4_0_from_env();
}

uint32_t spacemit_router_q8() {
    return (uint32_t) router_from_env();
}

bool spacemit_dense_q4_1_use_min() {
    return dense_q4_1_from_env() >= dense_q4_1_int8;
}

uint32_t spacemit_dense_q4_1_f16_threshold() {
    const int v = dense_q4_1_from_env();
    return v > 0 ? (uint32_t) v : 0u;
}

uint32_t spacemit_q6_compact_mode() {
    return (uint32_t) q6_compact_from_env();
}

bool spacemit_dense_q4_k_enabled() {
    return dense_q4_k_from_env() >= dense_q4_k_int8;
}

uint32_t spacemit_dense_q4_k_f16_threshold() {
    const int v = dense_q4_k_from_env();
    return v > 0 ? (uint32_t) v : 0u;
}

// a 3-D tensor (MUL_MAT_ID's experts, [K, N, n_expert]) is stored as its ggml_nrows rows in 32-row groups, each
// expert's N rows whole groups (N % 32 == 0), so expert e's rows start at row e * N. A 2-D quantized weight
// (ne[2] == 1) in a lossless or high-precision layout (Q4_0, Q4_1 q4_1_min, Q8_0, Q5_0, Q6_K) accepts any N >= 32
// (including partial trailing tiles such as Qwen4's N = 260 hc_*_down_inject weights), with the allocation padded to
// GGML_PAD(N, 32) and the trailing rows zero-filled. The two lossy 4-bit requantization layouts (q4_1_q8_0_32x32 for
// K % 256 != 0 and q4_k_q41_32x32) keep N % 32 == 0 so non-32-aligned test-backend-ops cases that round-trip weights
// through approximate unpack (k=96 imatrix Q4_1 and nonzero-mean src1=[0,1] Q4_K) stay within upstream's 5e-4 NMSE
// bound. Q4_1 takes the lossless q4_1_min_32x256 layout in 3-D and in 2-D when ne[0] % 256 == 0 (unless
// FLAGOS_SPACEMIT_DENSE_Q4_1=q8), and falls back to q4_1_q8_0_32x32 in 2-D for non-256 multiples (e.g. K = 2880) or
// under FLAGOS_SPACEMIT_DENSE_Q4_1=q8. A 3-D Q4_0 weight takes the q4_0s layout (unless
// FLAGOS_SPACEMIT_EXPERT_Q4_0=plain), a 2-D one never. A 2-D BF16 weight with ne[0] % 8 == 0 and ne[1] >= 32 takes the
// lossless bf16_32x8 K8 N32 layout (padded to GGML_PAD(N, 32) with a 128 B per-panel scale trailer). An F32 tensor only
// as the router (2-D, ne[1] % 32 == 0), unless FLAGOS_SPACEMIT_ROUTER=f32.
spacemit_layout spacemit_weight_layout(const ggml_tensor * t) {
    if (t->view_src != nullptr || t->ne[3] != 1 || !ggml_is_contiguous(t) || spacemit_is_cache_name(t->name) ||
        spacemit_is_plain_only_name(t->name)) {
        return spacemit_layout::plain;
    }
    if (t->type == GGML_TYPE_BF16) {
        if (t->ne[2] == 1 && t->ne[0] > 0 && t->ne[0] % (int64_t) spacemit_ime::bf16_k_block == 0 &&
            t->ne[1] >= (int64_t) spacemit_ime::row_tile) {
            return spacemit_layout::bf16_32x8;
        }
        return spacemit_layout::plain;
    }
    const bool aligned32 = t->ne[1] % (int64_t) spacemit_ime::row_tile == 0;
    const bool rows_ok   = t->ne[2] == 1 ? t->ne[1] >= (int64_t) spacemit_ime::row_tile : aligned32;
    if (!rows_ok) {
        return spacemit_layout::plain;
    }
    if (t->type == GGML_TYPE_Q4_0 && t->ne[0] % spacemit_ime::q4_0_k_block == 0) {
        return t->ne[2] > 1 && expert_q4_0_from_env() != expert_q4_0_plain ? spacemit_layout::q4_0s_32x256 :
                                                                               spacemit_layout::q4_0_32x256;
    }
    if (t->type == GGML_TYPE_Q4_1 && t->ne[2] == 1) {
        if (t->ne[0] % spacemit_ime::q4_0_k_block == 0 && dense_q4_1_from_env() >= dense_q4_1_int8) {
            return spacemit_layout::q4_1_min_32x256;
        }
        if (aligned32 && t->ne[0] % spacemit_ime::q8_0_k_block == 0) {
            return spacemit_layout::q4_1_q8_0_32x32;
        }
    }
    if (t->type == GGML_TYPE_Q4_1 && t->ne[2] > 1 && t->ne[0] % spacemit_ime::q4_0_k_block == 0) {
        return spacemit_layout::q4_1_min_32x256;
    }
    if (t->type == GGML_TYPE_Q8_0 && t->ne[0] % spacemit_ime::q8_0_k_block == 0) {
        return spacemit_layout::q8_0_32x32;
    }
    if (t->type == GGML_TYPE_Q6_K && t->ne[0] % ggml_blck_size(GGML_TYPE_Q6_K) == 0) {  // always true for Q6_K
        if (t->ne[2] == 1) {
            const int mode = q6_compact_from_env();
            if (mode == q6_compact_all ||
                (mode == q6_compact_auto && (t->ne[1] >= q6_compact_auto_min_n || is_q6_compact_name(t->name)))) {
                return spacemit_layout::q6_k_compact_32x256;
            }
        }
        return spacemit_layout::q6_k_q8_0_32x32;
    }
    if (t->type == GGML_TYPE_Q5_0 && t->ne[0] % spacemit_ime::q8_0_k_block == 0) {  // always true for Q5_0
        return spacemit_layout::q5_0_q8_0_32x32;
    }
    if (t->type == GGML_TYPE_Q4_K && aligned32 && t->ne[0] % ggml_blck_size(GGML_TYPE_Q4_K) == 0 &&
        dense_q4_k_from_env() >= dense_q4_k_int8) {
        if (t->ne[2] > 1) {
            static std::atomic<bool>     cached_native{ true };
            static std::atomic<uint32_t> seen_native{ 0 };
            const bool use_native = spacemit_cached_switch(cached_native, seen_native, []() {
                const char * v = std::getenv("FLAGOS_SPACEMIT_Q4_K_LAYOUT");
                if (v == nullptr || v[0] == '\0' || std::strcmp(v, "native") == 0) {
                    return true;
                }
                if (std::strcmp(v, "q41") == 0) {
                    return false;
                }
                static std::atomic<uint32_t> warned_in{ 0 };
                const uint32_t               generation = spacemit_switches_generation();
                if (warned_in.exchange(generation) != generation) {
                    GGML_LOG_WARN("%s: FLAGOS_SPACEMIT_Q4_K_LAYOUT=%s: not native or q41, the default (native) kept\n",
                                  __func__, v);
                }
                return true;
            });
            if (use_native) {
                return spacemit_layout::q4_k_native_32x256;
            }
        }
        return spacemit_layout::q4_k_q41_32x32;
    }
    if (t->type == GGML_TYPE_Q5_K && aligned32 && t->ne[0] % ggml_blck_size(GGML_TYPE_Q5_K) == 0) {
        return spacemit_layout::q5_k_q51_32x32;
    }
    if (t->type == GGML_TYPE_F32 && t->ne[2] == 1 && aligned32 && t->ne[0] % spacemit_ime::q8_0_k_block == 0 &&
        router_from_env() != 0 && is_router_name(t->name)) {
        return spacemit_layout::f32_q8_0_32x32;
    }
    return spacemit_layout::plain;
}

// Table-driven layout registry: every non-plain weight layout registers one descriptor row and automatically inherits
// alloc_size, lossy/partial-write guards, 8-way X100 / std::thread parallel repacking, and transparent readback.
struct spacemit_layout_desc {
    spacemit_layout id;
    const char *    name;
    bool            lossy;
    int64_t         row_group;
    size_t (*alloc_size)(const ggml_tensor * t);
    size_t (*dst_row_bytes)(const ggml_tensor * t);
    int    (*repack)(ggml_tensor * t, const void * data, size_t size);
    void   (*unpack)(const ggml_tensor * t, void * data);
};

static size_t layout_alloc_nbytes(const ggml_tensor * t) {
    return ggml_nbytes(t);
}

static size_t layout_alloc_padded_src(const ggml_tensor * t) {
    return GGML_PAD((size_t) ggml_nrows(t), spacemit_ime::row_tile) * ggml_row_size(t->type, t->ne[0]);
}

static size_t layout_alloc_q8_0(const ggml_tensor * t) {
    return GGML_PAD((size_t) ggml_nrows(t), spacemit_ime::row_tile) *
           spacemit_ime::q8_0_weight_row_bytes((size_t) t->ne[0]);
}

static size_t layout_dst_row_src(const ggml_tensor * t) {
    return ggml_row_size(t->type, t->ne[0]);
}

static size_t layout_dst_row_q8_0(const ggml_tensor * t) {
    return spacemit_ime::q8_0_weight_row_bytes((size_t) t->ne[0]);
}

static size_t layout_alloc_q6_compact(const ggml_tensor * t) {
    return GGML_PAD((size_t) ggml_nrows(t), spacemit_ime::row_tile) *
           spacemit_ime::q6_compact_weight_row_bytes((size_t) t->ne[0]);
}

static size_t layout_dst_row_q6_compact(const ggml_tensor * t) {
    return spacemit_ime::q6_compact_weight_row_bytes((size_t) t->ne[0]);
}

static size_t layout_alloc_q4_k_q41(const ggml_tensor * t) {
    return GGML_PAD((size_t) ggml_nrows(t), spacemit_ime::row_tile) *
           spacemit_ime::q4_k_q41_weight_row_bytes((size_t) t->ne[0]);
}

static size_t layout_dst_row_q4_k_q41(const ggml_tensor * t) {
    return spacemit_ime::q4_k_q41_weight_row_bytes((size_t) t->ne[0]);
}

static size_t layout_alloc_q5_k_q51(const ggml_tensor * t) {
    return (size_t) ggml_nrows(t) * spacemit_ime::q5_k_q51_weight_row_bytes((size_t) t->ne[0]);
}

static size_t layout_dst_row_q5_k_q51(const ggml_tensor * t) {
    return spacemit_ime::q5_k_q51_weight_row_bytes((size_t) t->ne[0]);
}

static size_t layout_alloc_q4_k_native(const ggml_tensor * t) {
    return GGML_PAD((size_t) ggml_nrows(t), spacemit_ime::row_tile) *
           spacemit_ime::q4_k_native_weight_row_bytes((size_t) t->ne[0]);
}

static size_t layout_dst_row_q4_k_native(const ggml_tensor * t) {
    return spacemit_ime::q4_k_native_weight_row_bytes((size_t) t->ne[0]);
}

static size_t layout_alloc_bf16_32x8(const ggml_tensor * t) {
    return GGML_PAD((size_t) ggml_nrows(t), spacemit_ime::row_tile) *
           spacemit_ime::bf16_32x8_weight_row_bytes((size_t) t->ne[0]);
}

static size_t layout_dst_row_bf16_32x8(const ggml_tensor * t) {
    return spacemit_ime::bf16_32x8_weight_row_bytes((size_t) t->ne[0]);
}

static const spacemit_layout_desc k_layout_descs[] = {
    { spacemit_layout::q4_0_32x256, "q4_0_32x256", false, (int64_t) spacemit_ime::row_tile, layout_alloc_padded_src,
      layout_dst_row_src, spacemit_ime::repack_q4_0, spacemit_ime::unpack_q4_0 },
    { spacemit_layout::q4_1_q8_0_32x32, "q4_1_q8_0_32x32", true, (int64_t) spacemit_ime::row_tile, layout_alloc_q8_0,
      layout_dst_row_q8_0, spacemit_ime::repack_q4_1_q8_0, spacemit_ime::unpack_q4_1_q8_0 },
    { spacemit_layout::q8_0_32x32, "q8_0_32x32", false, (int64_t) spacemit_ime::row_tile, layout_alloc_q8_0,
      layout_dst_row_q8_0, spacemit_ime::repack_q8_0, spacemit_ime::unpack_q8_0 },
    { spacemit_layout::q6_k_q8_0_32x32, "q6_k_q8_0_32x32", true, (int64_t) spacemit_ime::row_tile, layout_alloc_q8_0,
      layout_dst_row_q8_0, spacemit_ime::repack_q6_k, spacemit_ime::unpack_q6_k },
    { spacemit_layout::q6_k_compact_32x256, "q6_k_compact_32x256", false, (int64_t) spacemit_ime::row_tile,
      layout_alloc_q6_compact, layout_dst_row_q6_compact, spacemit_ime::repack_q6_compact,
      spacemit_ime::unpack_q6_compact },
    { spacemit_layout::q5_0_q8_0_32x32, "q5_0_q8_0_32x32", false, (int64_t) spacemit_ime::row_tile, layout_alloc_q8_0,
      layout_dst_row_q8_0, spacemit_ime::repack_q5_0_q8_0, spacemit_ime::unpack_q5_0_q8_0 },
    { spacemit_layout::q4_1_min_32x256, "q4_1_min_32x256", false, (int64_t) spacemit_ime::row_tile,
      layout_alloc_padded_src, layout_dst_row_src, spacemit_ime::repack_q4_1_min, spacemit_ime::unpack_q4_1_min },
    { spacemit_layout::q4_0s_32x256, "q4_0s_32x256", false, (int64_t) spacemit_ime::row_tile, layout_alloc_padded_src,
      layout_dst_row_src, spacemit_ime::repack_q4_0s, spacemit_ime::unpack_q4_0s },
    { spacemit_layout::f32_q8_0_32x32, "f32_q8_0_32x32", true, (int64_t) spacemit_ime::row_tile, layout_alloc_nbytes,
      layout_dst_row_q8_0, spacemit_ime::repack_f32_q8_0, spacemit_ime::unpack_f32_q8_0 },
    { spacemit_layout::q4_k_q41_32x32, "q4_k_q41_32x32", true, (int64_t) spacemit_ime::row_tile, layout_alloc_q4_k_q41,
      layout_dst_row_q4_k_q41, spacemit_ime::repack_q4_k_q41, spacemit_ime::unpack_q4_k_q41 },
    { spacemit_layout::q5_k_q51_32x32, "q5_k_q51_32x32", true, (int64_t) spacemit_ime::row_tile, layout_alloc_q5_k_q51,
      layout_dst_row_q5_k_q51, spacemit_ime::repack_q5_k_q51, spacemit_ime::unpack_q5_k_q51 },
    { spacemit_layout::q4_k_native_32x256, "q4_k_native_32x256", false, (int64_t) spacemit_ime::row_tile,
      layout_alloc_q4_k_native, layout_dst_row_q4_k_native, spacemit_ime::repack_q4_k_native,
      spacemit_ime::unpack_q4_k_native },
    { spacemit_layout::bf16_32x8, "bf16_32x8", false, (int64_t) spacemit_ime::row_tile, layout_alloc_bf16_32x8,
      layout_dst_row_bf16_32x8, spacemit_ime::repack_bf16_32x8, spacemit_ime::unpack_bf16_32x8 },
};

static const spacemit_layout_desc * find_layout_desc(spacemit_layout layout) {
    for (const spacemit_layout_desc & d : k_layout_descs) {
        if (d.id == layout) {
            return &d;
        }
    }
    return nullptr;
}

static bool spacemit_requantized(spacemit_layout layout) {
    const spacemit_layout_desc * d = find_layout_desc(layout);
    return d != nullptr && d->lossy;
}

static_assert(spacemit_ime::q4_1_min_weight_row_bytes(256) == 256 / 32 * 20, "the q4_1 min layout is Q4_1's size");

size_t spacemit_weight_alloc_size(const ggml_tensor * t) {
    const spacemit_layout_desc * d = find_layout_desc(spacemit_weight_layout(t));
    return d != nullptr ? d->alloc_size(t) : ggml_nbytes(t);
}

// the tensor that owns t's bytes, and t's byte offset inside it
static ggml_tensor * spacemit_storage(const ggml_tensor * t, size_t & offset) {
    if (t->view_src == nullptr) {
        offset = 0;
        return const_cast<ggml_tensor *>(t);
    }
    offset = t->view_offs;
    return t->view_src;
}

namespace {

// the ranges (threads) that repack one weight (plan.md "T6 spec"; T6's rule passed on the K3, 2026-11-12)
constexpr int    repack_threads   = 8;
constexpr size_t repack_min_bytes = size_t(1) << 20;  // a smaller weight repacks on the calling thread

// who runs the ranges of a split weight: with spine-runtime in the build the tiles of its X100 backend (plan.md
// "Repack on spert's X100 backend"; user, 2026-11-14), else std::thread (T6)
#if defined(GGML_FLAGOS_SPACEMIT_SPERT)
constexpr bool repack_on_x100 = true;
#else
constexpr bool repack_on_x100 = false;
#endif

// test-only (spacemit_repack_take): the repacks that ran on several threads, and the most ranges one of them used
std::atomic<uint64_t> g_repack_threaded{ 0 }, g_repack_max_ranges{ 0 };
// test-only (spacemit_repack_x100_take): on the X100 route the weights repacked through an admitted launch, those that
// fell back to the calling thread, and the ranges run again on the calling thread
std::atomic<uint64_t> g_repack_x100_through{ 0 }, g_repack_x100_not_through{ 0 }, g_repack_x100_reran{ 0 };

int spacemit_repack(const spacemit_layout_desc * desc, ggml_tensor * t, const void * data, size_t size) {
    return desc != nullptr ? desc->repack(t, data, size) : -1;
}

// the ranges of one split weight, for spacemit_x100_run
struct pack_ranges {
    const spacemit_layout_desc * desc;
    ggml_tensor *                parts;
    const char * const *         srcs;
    const size_t *               sizes;
    int *                        rcs;
};

void pack_range(void * arg, uint32_t i) {
    const pack_ranges & r = *static_cast<const pack_ranges *>(arg);
    r.rcs[i]              = spacemit_repack(r.desc, &r.parts[i], r.srcs[i], r.sizes[i]);
}

}  // namespace

void spacemit_repack_take(uint64_t * threaded, uint64_t * max_ranges) {
    *threaded   = g_repack_threaded.exchange(0);
    *max_ranges = g_repack_max_ranges.exchange(0);
}

void spacemit_repack_x100_take(uint64_t * through_stream, uint64_t * not_through, uint64_t * reran) {
    *through_stream = g_repack_x100_through.exchange(0);
    *not_through    = g_repack_x100_not_through.exchange(0);
    *reran          = g_repack_x100_reran.exchange(0);
}

// A weight of several 32-row groups and at least repack_min_bytes is cut into up to repack_threads
// ranges of whole groups, each repacked by the same routine on a stand-in tensor of its rows (plan.md "T6 spec"): every
// routine works group by group, so the bytes are the one-thread bytes. A 3-D weight is cut the same way, on its
// ggml_nrows rows: a range may span experts, as its rows are one flat list of groups. The first range runs on the
// calling thread. With spine-runtime the other ranges are tiles on the X100 backend, at most its cores + 1 ranges,
// and no thread is started
static void spacemit_pack(ggml_tensor * t, const void * data) {
    const spacemit_layout        layout = spacemit_weight_layout(t);
    const spacemit_layout_desc * desc   = find_layout_desc(layout);
    GGML_ASSERT(desc != nullptr && "tensor has no IME layout");
    const size_t  size   = ggml_nbytes(t);
    const int64_t nrows  = ggml_nrows(t);
    const int64_t tile   = desc->row_group;
    const int64_t groups = div_up(nrows, tile);
    const bool    split  = !(size < repack_min_bytes || groups <= 1);
    int64_t       n      = split ? std::min<int64_t>(repack_threads, groups) : 1;
    const bool    x100   = n > 1 && repack_on_x100;
    if (x100) {  // the backend starts (workers, /dev/tcm) at the first such weight
        const uint32_t cores = spacemit_x100_cores();
        if (cores == 0) {
            static std::atomic<bool> warned{ false };
            if (!warned.exchange(true)) {
                GGML_LOG_WARN("FlagOS SpacemiT: the X100 backend has no cores; weights repack on the calling "
                              "thread\n");
            }
            g_repack_x100_not_through.fetch_add(1, std::memory_order_relaxed);
            n = 1;
        } else {
            n = std::min<int64_t>(n, (int64_t) cores + 1);
        }
    }
    if (n == 1) {
        GGML_ASSERT(spacemit_repack(desc, t, data, size) == 0 && "tensor does not fit its IME layout");
        return;
    }

    // Ranges 0..n-2 take whole tile-row groups; the last range takes the remaining rows (which may end in a partial
    // 32-row tile whose storage was padded in alloc_size and zero-filled by desc->repack).
    const size_t              src_row = ggml_row_size(t->type, t->ne[0]);
    const size_t              dst_row = desc->dst_row_bytes(t);
    std::vector<ggml_tensor>  parts((size_t) n);
    std::vector<const char *> srcs((size_t) n);
    std::vector<size_t>       sizes((size_t) n);
    std::vector<int>          rcs((size_t) n, -1);
    int64_t                   row0 = 0;
    for (int64_t i = 0; i < n; i++) {
        const int64_t group_rows = (groups / n + (i < groups % n ? 1 : 0)) * tile;
        const int64_t rows       = i + 1 < n ? group_rows : nrows - row0;
        GGML_ASSERT(rows > 0 && row0 % tile == 0);
        ggml_tensor & p    = parts[i];
        p                  = *t;
        p.ne[1]            = rows;
        p.ne[2]            = 1;
        p.ne[3]            = 1;
        p.nb[2]            = p.nb[1] * (size_t) rows;
        p.nb[3]            = p.nb[2];
        p.data             = static_cast<char *>(t->data) + (size_t) row0 * dst_row;
        srcs[i]            = static_cast<const char *>(data) + (size_t) row0 * src_row;
        sizes[i]           = (size_t) rows * src_row;
        row0 += rows;
    }
    GGML_ASSERT(row0 == nrows);

    if (x100) {
        pack_ranges ranges = { desc, parts.data(), srcs.data(), sizes.data(), rcs.data() };
        uint32_t    reran  = 0;
        const bool  ran    = spacemit_x100_run((uint32_t) n, pack_range, &ranges, &reran);
        (ran ? g_repack_x100_through : g_repack_x100_not_through).fetch_add(1, std::memory_order_relaxed);
        g_repack_x100_reran.fetch_add(reran, std::memory_order_relaxed);
    } else {
        std::vector<std::thread> workers;
        workers.reserve((size_t) n - 1);
        for (int64_t i = 1; i < n; i++) {
            try {
                workers.emplace_back([&, i] { rcs[i] = spacemit_repack(desc, &parts[i], srcs[i], sizes[i]); });
            } catch (const std::system_error &) {
                rcs[i] = spacemit_repack(desc, &parts[i], srcs[i], sizes[i]);  // no thread: this range here
            }
        }
        rcs[0] = spacemit_repack(desc, &parts[0], srcs[0], sizes[0]);
        for (std::thread & w : workers) {
            w.join();
        }
    }

    g_repack_threaded.fetch_add(1, std::memory_order_relaxed);
    uint64_t most = g_repack_max_ranges.load(std::memory_order_relaxed);
    while (most < (uint64_t) n && !g_repack_max_ranges.compare_exchange_weak(most, (uint64_t) n)) {
    }
    for (const int rc : rcs) {
        GGML_ASSERT(rc == 0 && "tensor does not fit its IME layout");
    }
}

static void spacemit_unpack(const ggml_tensor * t, void * data) {
    const spacemit_layout_desc * desc = find_layout_desc(spacemit_weight_layout(t));
    if (desc != nullptr) {
        desc->unpack(t, data);
        return;
    }
    GGML_ABORT("tensor has no IME layout");
}

// a partial write into a lossy layout goes through the read-back of the whole tensor. Quantized to Q8_0 (Q4_1, Q6_K,
// the F32 router): the read-back is approximate, so writing it back would requantize every block the write leaves
// alone; only a write of the whole tensor is allowed. llama.cpp writes weights whole on this device.
static void spacemit_check_partial(const ggml_tensor * base, size_t offset, size_t size) {
    const spacemit_layout layout = spacemit_weight_layout(base);
    GGML_ASSERT((!spacemit_requantized(layout) || (offset == 0 && size == ggml_nbytes(base))) &&
                "a partial write to a weight quantized to Q8_0 at load must cover the whole tensor");
}

spacemit_layout spacemit_storage_layout(const ggml_tensor * t) {
    return spacemit_weight_layout(t->view_src != nullptr ? t->view_src : t);
}

void spacemit_tensor_write(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    size_t        base_offset = 0;
    ggml_tensor * base        = spacemit_storage(t, base_offset);
    if (spacemit_weight_layout(base) == spacemit_layout::plain) {
        std::memcpy(static_cast<char *>(t->data) + offset, data, size);
        return;
    }
    offset += base_offset;
    const size_t nbytes = ggml_nbytes(base);
    if (offset == 0 && size == nbytes) {
        spacemit_pack(base, data);
        return;
    }
    spacemit_check_partial(base, offset, size);
    std::vector<uint8_t> whole(nbytes);
    spacemit_unpack(base, whole.data());
    std::memcpy(whole.data() + offset, data, size);
    spacemit_pack(base, whole.data());
}

void spacemit_tensor_read(const ggml_tensor * t, void * data, size_t offset, size_t size) {
    size_t              base_offset = 0;
    const ggml_tensor * base        = spacemit_storage(t, base_offset);
    if (spacemit_weight_layout(base) == spacemit_layout::plain) {
        std::memcpy(data, static_cast<const char *>(t->data) + offset, size);
        return;
    }
    offset += base_offset;
    const size_t nbytes = ggml_nbytes(base);
    if (offset == 0 && size == nbytes) {
        spacemit_unpack(base, data);
        return;
    }
    std::vector<uint8_t> whole(nbytes);
    spacemit_unpack(base, whole.data());
    std::memcpy(data, whole.data() + offset, size);
}

void spacemit_tensor_fill(ggml_tensor * t, uint8_t value, size_t offset, size_t size) {
    size_t        base_offset = 0;
    ggml_tensor * base        = spacemit_storage(t, base_offset);
    if (spacemit_weight_layout(base) == spacemit_layout::plain) {
        std::memset(static_cast<char *>(t->data) + offset, value, size);
        return;
    }
    spacemit_check_partial(base, base_offset + offset, size);
    std::vector<uint8_t> whole(ggml_nbytes(base));
    spacemit_unpack(base, whole.data());
    std::memset(whole.data() + base_offset + offset, value, size);
    spacemit_pack(base, whole.data());
}
