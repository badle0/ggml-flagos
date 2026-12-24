#include "flagos-spacemit-f16.h"

#include "flagos-spacemit-f16-kernels.h"  // spacemit_f16: the IME2 leaves
#include "flagos-spacemit-ime-attn.h"     // spacemit_ime_attn::gemm_f16f16f32_m16
#include "flagos-spacemit-ime-kernels.h"  // row_tile, q4_0_k_block
#include "flagos-spacemit-kernels.h"      // spacemit_cached_switch, spacemit_use_reference
#include "flagos-spacemit-weights.h"      // spacemit_weight_layout

#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

// The FP16 path (plan.md "The dense Q4_0 matmuls in FP16: the port"), two routes of the same two steps, both steps
// taking the one route_of gives. The pairs route (the fork's ime.cpp 2093-2283), taken with 8 tiles and K to 4,864 (the
// stage holds 128 rows of K / 4 beside a weight tile): 4 slices, ks = K / 4, each one a pair of tiles that read each
// other's weight tiles (products_pairs). The plain route, SpacemiT's plain split-K (its ime.cpp 2271-2414), for other
// tile counts and larger K, and under FLAGOS_SPACEMIT_F16_ROUTE=plain: K is cut in 8 slices, ks = K / 8, slice s one
// per tile (tile ith takes ith, ith + nth, ...). Its products step takes a slice's rows in passes of m_block; per pass
// it casts each 16-row tile of the rows into the stage, A [ks / 8][16][8] fp16 per tile, then for each weight tile (N
// rotated by ith, as the row tiles) dequantizes its slice into the stage's B [ks / 8][32][8] and multiplies every row
// tile by it, storing each 16 x 32 result as fp16 partials. The sum step adds the slices of each output in slice order
// in float, from +0.0f.
// The stage is the tile's TCM, else its scratch in the workspace. Workspace: the partials, 64-byte aligned (each fp16
// row store stays in one DDR bank, as the fork), [mt][nt][16 rows][slices][32 columns] with mt = m / 16, nt = n / 32,
// sized for 8 slices; the pairs route's table of 8 stage addresses (64 bytes); then 8 tiles' scratch of stage_default
// bytes. Rows from M to GGML_PAD(M, 16) are never written nor read into the output.
// The leaves: the IME2 kernels (flagos-spacemit-f16-kernels.cpp) on the K3 unless GGML_FLAGOS_KERNEL_VARIANTS=0, else
// the scalar references below. cast, dequant and reduce match their kernels bit for bit; products_ref sums each group of
// 8 products in a fixed tree, and vfwmadot in the hardware's own order, so the two may differ by the rounding.
// Overflow fails the step (no clamp): the references test each value, the kernels read the OF flag after their work.

namespace {

constexpr int64_t n_slices      = 8;   // the plain route's
constexpr int64_t pair_slices   = 4;   // the pairs route's, one a pair of tiles
constexpr uint32_t pair_tiles   = 8;   // the pairs route needs this many tiles
constexpr int64_t pair_min_rows = 128;  // ... and a stage of this many rows beside one weight slot (the fork's bound)
constexpr int64_t out_rows      = 16;  // an output tile's rows, an A tile's
constexpr int64_t out_cols      = (int64_t) spacemit_ime::row_tile;  // its columns, a weight tile's rows
constexpr int64_t part_tile     = out_rows * n_slices * out_cols;    // fp16 partials of one output tile, 8 slices
constexpr int64_t sum_chunk     = 4;   // output tiles a sum step's chunk takes
constexpr int64_t scratch_tiles = 8;   // tiles with a slice: ith < 8
constexpr size_t  bases_bytes   = 64;  // the pairs route's stage addresses, uint64_t bases[8], after the partials
constexpr size_t  stage_default = 393216;  // the stage's bytes without TCM (384 KiB, the K3's TCM a tile)
constexpr int64_t max_ks        = 4096;    // so that 16 rows and a weight tile fit in stage_default
constexpr int64_t max_threshold = 4096;
constexpr int     default_threshold = 16;  // rows from which this path is taken unless f16:<rows> says otherwise
constexpr int64_t direct_split_k_min = 2048;  // K < 2048 uses direct-FP32 split-N/MN under auto route
constexpr int64_t direct_split_n_m_max = 256;
constexpr int64_t max_elements  = int64_t(1) << 24;  // GGML_PAD(M, 16) * GGML_PAD(N, 32)
// a 32-row tile's bytes per 32 values of K in q4_0 32x256: [fp16 d x 32][16 bytes x 32]; a tile's blocks follow each
// other along K, across the 256-value blocks too
constexpr int64_t q4_0_sub_blk     = 32 * 2 + 32 * 16;
// in q4_1_min_32x256 each 32-row tile stores (K / 32) q4_0_sub_blk blocks followed by (K / 32) min blocks of 32 fp16s
constexpr int64_t q4_1_min_m_blk   = 32 * 2;
constexpr int64_t q4_1_min_sub_blk = q4_0_sub_blk + q4_1_min_m_blk;
// in q4_k_q41_32x32 each 32-row tile stores (K / 32) 608-byte Q41Block<32, 32, 2> blocks ([512B nibbles][32B zp][64B d])
constexpr int64_t q4_k_q41_sub_blk = (int64_t) spacemit_ime::q4_k_q41_block_bytes;

// FLAGOS_SPACEMIT_DENSE_Q4_0: f16, unset or empty (the default): this path from 32 rows; f16:<rows>: from that many
// rows (1 to 4096); int8: the integer path at every row count. Parsed once (spacemit_cached_switch); anything else
// warns once per parse generation and keeps the default
int parse_dense_q4_0() {
    const char * v = std::getenv("FLAGOS_SPACEMIT_DENSE_Q4_0");
    if (v == nullptr || *v == '\0' || std::strcmp(v, "f16") == 0) {
        return default_threshold;
    }
    if (std::strcmp(v, "int8") == 0) {
        return 0;
    }
    if (std::strncmp(v, "f16:", 4) == 0) {
        const char * digits = v + 4;
        const size_t len    = std::strlen(digits);
        bool         ok     = len >= 1 && len <= 4;
        for (size_t i = 0; ok && i < len; i++) {
            ok = digits[i] >= '0' && digits[i] <= '9';
        }
        const int rows = ok ? std::atoi(digits) : 0;
        if (rows >= 1 && rows <= max_threshold) {
            return rows;
        }
    }
    static std::atomic<uint32_t> warned_in{ 0 };
    const uint32_t               generation = spacemit_switches_generation();
    if (warned_in.exchange(generation) != generation) {
        GGML_LOG_WARN("%s: FLAGOS_SPACEMIT_DENSE_Q4_0=%s: not int8, f16 or f16:<rows>, the default (f16) kept\n",
                      __func__, v);
    }
    return default_threshold;
}

enum f16_route_mode : int {
    f16_route_plain  = 0,
    f16_route_pairs  = 1,
    f16_route_auto   = 2,
    f16_route_direct = 3,
};

// FLAGOS_SPACEMIT_F16_ROUTE: unset, empty or auto (default): direct split-N/MN for K < 2048, pairs/plain split-K for
// K >= 2048; pairs: split-K pairs/plain at all K; plain: split-K plain; direct: force direct split-N/MN.
int parse_f16_route() {
    const char * v = std::getenv("FLAGOS_SPACEMIT_F16_ROUTE");
    if (v == nullptr || *v == '\0' || std::strcmp(v, "auto") == 0) {
        return f16_route_auto;
    }
    if (std::strcmp(v, "pairs") == 0) {
        return f16_route_pairs;
    }
    if (std::strcmp(v, "plain") == 0) {
        return f16_route_plain;
    }
    if (std::strcmp(v, "direct") == 0) {
        return f16_route_direct;
    }
    static std::atomic<uint32_t> warned_in{ 0 };
    const uint32_t               generation = spacemit_switches_generation();
    if (warned_in.exchange(generation) != generation) {
        GGML_LOG_WARN("%s: FLAGOS_SPACEMIT_F16_ROUTE=%s: not auto, pairs, plain or direct, the default (auto) kept\n",
                      __func__, v);
    }
    return f16_route_auto;
}

// FLAGOS_SPACEMIT_F16_STATS=<path> (test-only): the file the stats are appended to; the path kept beside the flag
std::mutex  g_stats_path_mutex;
std::string g_stats_path;

int parse_f16_stats() {
    const char *                v = std::getenv("FLAGOS_SPACEMIT_F16_STATS");
    std::lock_guard<std::mutex> lock(g_stats_path_mutex);
    g_stats_path = v != nullptr ? v : "";
    return g_stats_path.empty() ? 0 : 1;
}

// what the products steps saw since the last flush (FLAGOS_SPACEMIT_F16_STATS); the largest values only from the
// references (act_weight empty when none recorded)
struct f16_stats {
    std::mutex                                     mutex;
    uint64_t                                       matmuls    = 0;
    uint64_t                                       pairs      = 0;  // of them, those that took the pairs route
    uint64_t                                       overflows  = 0;
    uint64_t                                       pair_waits = 0;  // tile 0's on the pairs route (every tile's)
    float                                          max_act    = 0.0f;
    float                                          max_sum    = 0.0f;
    std::string                                    act_weight, sum_weight;
    std::map<std::pair<int64_t, int64_t>, uint64_t> shapes;  // (K, N): matmuls
};

f16_stats & stats() {
    static f16_stats * s = new f16_stats;  // never destroyed: a stream may be destroyed during exit
    return *s;
}

struct f16_dims {
    int64_t m, k, n;
    int64_t m_pad;    // GGML_PAD(m, 16)
    int64_t m_tiles;  // m_pad / 16
    int64_t n_tiles;  // n / 32 (the layout's rows are whole 32-row tiles)
};

f16_dims dims_of(const ggml_tensor * node) {
    const ggml_tensor * w = node->src[0];
    const ggml_tensor * x = node->src[1];
    f16_dims            d;
    d.m       = x->ne[1] * x->ne[2] * x->ne[3];
    d.k       = x->ne[0];
    d.n       = w->ne[1];
    d.m_pad   = GGML_PAD(d.m, out_rows);
    d.m_tiles = d.m_pad / out_rows;
    d.n_tiles = div_up(d.n, out_cols);
    return d;
}

// the route of a matmul: how both steps cut K, and on the pairs route the stage. One function of the shape, the tile
// count and the launch's TCM size (the same for all its tiles), so both steps and all tiles agree
struct f16_route {
    int64_t slices = n_slices;
    int64_t ks     = 0;  // K / slices
    bool    pairs  = false;
    // the pairs route's stage, fp16: A [m_fit rows x ks] at 0, row tile mt at mt * 16 * ks; weight slot s
    // [ks / 8][32][8] at m_fit * ks + s * 32 * ks. A pass takes 2 m_fit rows
    bool    in_tcm = false;  // the tile's TCM, else its scratch
    int64_t chunks = 0;      // the column tiles in pairs, (n_tiles + 1) / 2
    int64_t slots  = 0;      // 1 or 2
    int64_t m_fit  = 0;
};

// the pairs route unless FLAGOS_SPACEMIT_F16_ROUTE=plain: 8 tiles, and a stage (the TCM if it holds them, else the
// scratch) of at least 128 rows of K / 4 beside one weight slot; else the plain route. 2 slots when there is more than
// one chunk and the second slot costs no further pass (the fork's rule)
f16_route route_of(const f16_dims & d, const spacemit_tile & tile) {
    f16_route r;
    r.ks = d.k / n_slices;
    if (spacemit_f16_route_pairs() == 0 || tile.nth != pair_tiles) {
        return r;
    }
    const int64_t ks    = d.k / pair_slices;
    const auto    m_fit = [ks](size_t stage, int64_t slots) -> int64_t {
        const size_t b = (size_t) (slots * out_cols * ks) * sizeof(uint16_t);
        return stage > b ? (int64_t) ((stage - b) / ((size_t) ks * sizeof(uint16_t))) & ~(out_rows - 1) : 0;
    };
    const bool   in_tcm = tile.tcm != nullptr && m_fit(tile.tcm_size, 1) >= pair_min_rows;
    const size_t stage  = in_tcm ? tile.tcm_size : stage_default;
    if (m_fit(stage, 1) < pair_min_rows) {
        return r;
    }
    const auto    passes = [&d](int64_t m) { return (d.m + 2 * m - 1) / (2 * m); };
    const int64_t m1     = m_fit(stage, 1);
    const int64_t m2     = m_fit(stage, 2);
    r.slices             = pair_slices;
    r.ks                 = ks;
    r.pairs              = true;
    r.in_tcm             = in_tcm;
    r.chunks             = (d.n_tiles + 1) / 2;
    r.slots              = r.chunks > 1 && m2 >= out_rows && passes(m2) == passes(m1) ? 2 : 1;
    r.m_fit              = r.slots == 2 ? m2 : m1;
    return r;
}

// the partials sized for 8 slices, whatever the route
size_t partials_bytes(const f16_dims & d) {
    return GGML_PAD((size_t) (d.m_tiles * d.n_tiles * part_tile) * sizeof(uint16_t), 64);
}

// the workspace's start rounded up to 64 bytes: the partials, the stage addresses, then the tiles' scratch
uint8_t * workspace_base(void * workspace) {
    return reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(workspace) + 63) & ~uintptr_t{ 63 });
}

uint16_t * scratch_of(uint8_t * base, const f16_dims & d, uint32_t ith) {
    return reinterpret_cast<uint16_t *>(base + partials_bytes(d) + bases_bytes + ith * stage_default);
}

// the plain route's rows a pass takes: the stage holds m_block rows of the slice's activations and one weight tile's
// slice
int64_t pass_rows(const f16_dims & d, int64_t ks, size_t stage_bytes) {
    const int64_t room = ((int64_t) stage_bytes - out_cols * ks * 2) / (ks * 2);
    return std::min(d.m_pad, room & ~(out_rows - 1));
}

// what a reference leaf saw: the largest finite magnitudes, and the first finite value that became infinite in fp16
struct ref_seen {
    float max_act = 0.0f, max_sum = 0.0f;
    bool  act_overflow = false, weight_overflow = false, sum_overflow = false;
    float act_value = 0.0f, weight_value = 0.0f, sum_value = 0.0f;
};

// the references, each the arithmetic of its kernel (flagos-spacemit-f16-kernels.h)

// fp16 of the values into a[g][r][j] = x[r][8 g + j], rows from `rows` on zero; as vfncvt, bit for bit
void cast_ref(const float * x, int64_t x_stride, int64_t rows, int64_t ks, uint16_t * a, ref_seen & seen) {
    for (int64_t g = 0; g < ks / 8; g++) {
        for (int64_t r = 0; r < out_rows; r++) {
            for (int64_t j = 0; j < 8; j++) {
                ggml_fp16_t h = 0;
                if (r < rows) {
                    const float v = x[r * x_stride + 8 * g + j];
                    h             = GGML_FP32_TO_FP16(v);
                    if (std::isfinite(v)) {
                        if (std::isinf(GGML_FP16_TO_FP32(h)) && !seen.act_overflow) {
                            seen.act_overflow = true;
                            seen.act_value    = v;
                        }
                        seen.max_act = std::max(seen.max_act, std::fabs(v));
                    }
                }
                a[(g * out_rows + r) * 8 + j] = h;
            }
        }
    }
}

// one slice of a 32-row tile, from its first 32-value block w, into b[g][c][j] = fp16(d_c (q - 8)): the product exact
// in float, so rounded once, as fp16 of ggml's own dequantization and as dequant_tile, bit for bit
void dequant_ref(const uint8_t * w, int64_t ks, uint16_t * b) {
    for (int64_t i = 0; i < ks / 32; i++) {
        const uint8_t * blk = w + i * q4_0_sub_blk;
        for (int64_t c = 0; c < out_cols; c++) {
            ggml_fp16_t dh;
            std::memcpy(&dh, blk + 2 * c, sizeof(dh));
            const float     d  = GGML_FP16_TO_FP32(dh);
            const uint8_t * qs = blk + 2 * out_cols + 16 * c;  // value e in byte e / 2, low nibble first
            for (int64_t e = 0; e < 32; e++) {
                const int q                                     = e % 2 == 0 ? qs[e / 2] & 0x0F : qs[e / 2] >> 4;
                b[((4 * i + e / 8) * out_cols + c) * 8 + e % 8] = GGML_FP32_TO_FP16(d * (float) (q - 8));
            }
        }
    }
}

// single-rounding IEEE-754 RNE conversion from double to fp16: every finite fp16 (d, m) and integer q in [0..15] has
// exact d * q + m within 44 bits (2^19 down to 2^-24) < 53-bit double significand, so rounding once to fp16 matches
// RVV fp16 vfmadd.vv bit for bit including subnormals, signed zero, and overflow to infinity
uint16_t double_to_fp16_rne(double v) {
    uint64_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint16_t sign = (uint16_t) ((bits >> 48) & 0x8000u);
    const int      exp  = (int) ((bits >> 52) & 0x7FFu) - 1023;
    const uint64_t frac = bits & ((uint64_t(1) << 52) - 1);
    if (exp == 1024) {
        return frac == 0 ? (uint16_t) (sign | 0x7C00u) : (uint16_t) (sign | 0x7E00u);
    }
    if (exp > 15) {
        return (uint16_t) (sign | 0x7C00u);
    }
    if (exp >= -14) {
        const uint64_t mant  = frac >> 42;
        const uint64_t rem   = frac & ((uint64_t(1) << 42) - 1);
        const uint64_t half  = uint64_t(1) << 41;
        const uint64_t round = (rem > half || (rem == half && (mant & 1u) != 0)) ? 1u : 0u;
        const uint16_t h     = (uint16_t) ((((uint32_t) (exp + 15)) << 10) + (uint32_t) (mant + round));
        return (uint16_t) (sign | (h >= 0x7C00u ? 0x7C00u : h));
    }
    if (exp >= -25) {
        const int      shift = 28 - exp;
        const uint64_t sig   = (uint64_t(1) << 52) | frac;
        const uint64_t mant  = sig >> shift;
        const uint64_t half  = uint64_t(1) << (shift - 1);
        const uint64_t rem   = sig & ((uint64_t(1) << shift) - 1);
        const uint64_t round = (rem > half || (rem == half && (mant & 1u) != 0)) ? 1u : 0u;
        return (uint16_t) (sign | (uint16_t) (mant + round));
    }
    return sign;
}

// one slice of a 32-row q4_1_min_32x256 tile into b[g][c][j] = fp16(d_c * q + m_c): exact in double, rounded once to
// fp16, matching dequant_tile_q4_1 (vfmadd.vv) bit for bit
void dequant_ref_q4_1(const uint8_t * w_q4, const uint8_t * w_m, int64_t ks, uint16_t * b, ref_seen & seen) {
    for (int64_t i = 0; i < ks / 32; i++) {
        const uint8_t * blk  = w_q4 + i * q4_0_sub_blk;
        const uint8_t * mblk = w_m + i * q4_1_min_m_blk;
        for (int64_t c = 0; c < out_cols; c++) {
            ggml_fp16_t dh, mh;
            std::memcpy(&dh, blk + 2 * c, sizeof(dh));
            std::memcpy(&mh, mblk + 2 * c, sizeof(mh));
            const double    d  = (double) GGML_FP16_TO_FP32(dh);
            const double    m  = (double) GGML_FP16_TO_FP32(mh);
            const uint8_t * qs = blk + 2 * out_cols + 16 * c;
            for (int64_t e = 0; e < 32; e++) {
                const int      q   = e % 2 == 0 ? qs[e / 2] & 0x0F : qs[e / 2] >> 4;
                const double   val = d * (double) q + m;
                const uint16_t h   = double_to_fp16_rne(val);
                if (std::isfinite(val) && std::isinf(GGML_FP16_TO_FP32(h)) && !seen.weight_overflow) {
                    seen.weight_overflow = true;
                    seen.weight_value    = (float) val;
                }
                b[((4 * i + e / 8) * out_cols + c) * 8 + e % 8] = h;
            }
        }
    }
}

// one slice of a 32-row q4_k_q41_32x32 tile (608B Q41Block<32, 32, 2>) into b[g][c][j] = fp16(d_c * (q - zp_c)):
// d_c is fp16 (11-bit mantissa) and q - zp_c in [-255, 15] (<= 8 bits), so the product is exact in float and rounds
// once to fp16, matching _spe_pack_cast_q41_f16_m32k32 bit for bit
void dequant_ref_q41(const uint8_t * w, int64_t ks, uint16_t * b, ref_seen & seen) {
    for (int64_t i = 0; i < ks / 32; i++) {
        const uint8_t * blk    = w + i * q4_k_q41_sub_blk;
        const uint8_t * zps    = blk + 512;
        const uint8_t * scales = blk + 544;
        for (int64_t c = 0; c < out_cols; c++) {
            ggml_fp16_t dh;
            std::memcpy(&dh, scales + 2 * c, sizeof(dh));
            const float     d  = GGML_FP16_TO_FP32(dh);
            const int       zp = zps[c];
            const uint8_t * qs = blk + 16 * c;
            for (int64_t e = 0; e < 32; e++) {
                const int      q   = e % 2 == 0 ? qs[e / 2] & 0x0F : qs[e / 2] >> 4;
                const float    val = d * (float) (q - zp);
                const uint16_t h   = GGML_FP32_TO_FP16(val);
                if (std::isfinite(val) && std::isinf(GGML_FP16_TO_FP32(h)) && !seen.weight_overflow) {
                    seen.weight_overflow = true;
                    seen.weight_value    = val;
                }
                b[((4 * i + e / 8) * out_cols + c) * 8 + e % 8] = h;
            }
        }
    }
}

// rows x cols outputs over ks: per output a float from +0.0f, and per group of 8 in order acc + the tree of its 8
// products (each exact in float), stored as fp16. vfwmadot adds a group in the hardware's order, so this is not the
// kernel bit for bit; flagos-check-spacemit bounds the difference
SPACEMIT_SCALAR_REF void products_ref(int64_t ks, const uint16_t * b, const uint16_t * a, uint16_t * c, int64_t rows,
                                      int64_t cols, int64_t c_stride, ref_seen & seen) {
    for (int64_t r = 0; r < rows; r++) {
        for (int64_t n = 0; n < cols; n++) {
            float acc = 0.0f;
            for (int64_t g = 0; g < ks / 8; g++) {
                const uint16_t * ag = a + (g * out_rows + r) * 8;
                const uint16_t * bg = b + (g * out_cols + n) * 8;
                float            p[8];
                for (int j = 0; j < 8; j++) {
                    p[j] = GGML_FP16_TO_FP32(ag[j]) * GGML_FP16_TO_FP32(bg[j]);
                }
                acc = acc + (((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7])));
            }
            const ggml_fp16_t h = GGML_FP32_TO_FP16(acc);
            if (std::isfinite(acc)) {
                if (std::isinf(GGML_FP16_TO_FP32(h)) && !seen.sum_overflow) {
                    seen.sum_overflow = true;
                    seen.sum_value    = acc;
                }
                seen.max_sum = std::max(seen.max_sum, std::fabs(acc));
            }
            c[r * c_stride + n] = h;
        }
    }
}

// rows x cols outputs over ks accumulated directly into F32 c_ptr (matches gemm_kernel_f16f16f32_m16_vfwmadot).
SPACEMIT_SCALAR_REF void products_f32_ref(int64_t ks, const uint16_t * b, const uint16_t * a, float * c, int64_t rows,
                                          int64_t cols, int64_t ldc, bool accumulate) {
    for (int64_t r = 0; r < rows; r++) {
        for (int64_t n = 0; n < cols; n++) {
            float acc = 0.0f;
            for (int64_t g = 0; g < ks / 8; g++) {
                const uint16_t * ag = a + (g * out_rows + r) * 8;
                const uint16_t * bg = b + (g * out_cols + n) * 8;
                float            p[8];
                for (int j = 0; j < 8; j++) {
                    p[j] = GGML_FP16_TO_FP32(ag[j]) * GGML_FP16_TO_FP32(bg[j]);
                }
                acc = acc + (((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7])));
            }
            c[r * ldc + n] = accumulate ? c[r * ldc + n] + acc : acc;
        }
    }
}

// a partial tile [16][slices][32] into rows x cols floats: from +0.0f the slices in order, as the reduce kernels
void reduce_ref(const uint16_t * partials, float * out, int64_t out_stride_bytes, int64_t rows, int64_t cols,
                int64_t slices) {
    for (int64_t r = 0; r < rows; r++) {
        float * o = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(out) + r * out_stride_bytes);
        for (int64_t n = 0; n < cols; n++) {
            float acc = 0.0f;
            for (int64_t s = 0; s < slices; s++) {
                acc = acc + GGML_FP16_TO_FP32(partials[(r * slices + s) * out_cols + n]);
            }
            o[n] = acc;
        }
    }
}

// the leaves: the kernels on the K3 (GGML_FLAGOS_SPACEMIT_IME2) unless GGML_FLAGOS_KERNEL_VARIANTS=0
bool use_kernels() {
    return spacemit_f16::have() && !spacemit_use_reference();
}

// has_value false: the kernels' line for a partial sum, which has no value
bool overflow(const ggml_tensor * node, const char * what, float value, bool has_value, bool record) {
    if (has_value) {
        GGML_LOG_ERROR("mul_mat.f16: overflow in %s (weight %s): %s %g exceeds fp16\n", node->name, node->src[0]->name,
                       what, (double) value);
    } else {
        GGML_LOG_ERROR("mul_mat.f16: overflow in %s (weight %s): a %s exceeds fp16\n", node->name, node->src[0]->name,
                       what);
    }
    if (record) {
        f16_stats &                 st = stats();
        std::lock_guard<std::mutex> lock(st.mutex);
        st.overflows++;
    }
    return false;
}

// the kernels raised OF: the tile's slices of the activations scanned for a finite value infinite in fp16 (failure
// path only), else a partial sum overflowed
bool overflow_of_kernels(const ggml_tensor * node, const f16_dims & d, const f16_route & r, const float * x,
                         const spacemit_tile & tile, bool record) {
    const int64_t first = r.pairs ? tile.ith / 2 : tile.ith;  // the pairs route: one slice for both tiles of a pair
    const int64_t step  = r.pairs ? r.slices : tile.nth;
    for (int64_t s = first; s < r.slices; s += step) {
        for (int64_t m = 0; m < d.m; m++) {
            const float * xr = x + m * d.k + s * r.ks;
            for (int64_t i = 0; i < r.ks; i++) {
                if (std::isfinite(xr[i]) && std::isinf(GGML_FP16_TO_FP32(GGML_FP32_TO_FP16(xr[i])))) {
                    return overflow(node, "activation", xr[i], true, record);
                }
            }
        }
    }
    return overflow(node, "partial sum", 0.0f, false, record);
}

// the leaves `kernels` chooses, for one tile's products step; cast, dequant and products return false at once when a
// reference saw a finite value become infinite in fp16 (its line printed)
struct f16_leaves {
    const ggml_tensor * node;
    bool                kernels;
    bool                record;
    ggml_type           weight_type;
    ref_seen            seen;

    bool cast(const float * x, int64_t x_stride, int64_t rows, int64_t ks, uint16_t * a) {
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
        if (kernels) {
            spacemit_f16::cast_tile(x, x_stride, rows, ks, a);
            return true;
        }
#endif
        cast_ref(x, x_stride, rows, ks, a, seen);
        if (seen.act_overflow) {
            return overflow(node, "activation", seen.act_value, true, record);
        }
        return true;
    }

    bool dequant(const uint8_t * wb, int64_t k, int64_t nt, int64_t k0, int64_t ks, uint16_t * b) {
        const int64_t n_blk = k / 32;
        if (weight_type == GGML_TYPE_Q4_1) {
            const uint8_t * tile_p = wb + nt * n_blk * q4_1_min_sub_blk;
            const uint8_t * w_q4   = tile_p + (k0 / 32) * q4_0_sub_blk;
            const uint8_t * w_m    = tile_p + n_blk * q4_0_sub_blk + (k0 / 32) * q4_1_min_m_blk;
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
            if (kernels) {
                spacemit_f16::dequant_tile_q4_1(w_q4, w_m, ks, b);
                return true;
            }
#endif
            dequant_ref_q4_1(w_q4, w_m, ks, b, seen);
            if (seen.weight_overflow) {
                return overflow(node, "weight", seen.weight_value, true, record);
            }
            return true;
        }
        if (weight_type == GGML_TYPE_Q4_K) {
            const uint8_t * w_q41 = wb + (nt * n_blk + k0 / 32) * q4_k_q41_sub_blk;
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
            if (kernels) {
                spacemit_f16::dequant_tile_q41(w_q41, ks, b);
                return true;
            }
#endif
            dequant_ref_q41(w_q41, ks, b, seen);
            if (seen.weight_overflow) {
                return overflow(node, "weight", seen.weight_value, true, record);
            }
            return true;
        }
        const uint8_t * w_q4 = wb + (nt * n_blk + k0 / 32) * q4_0_sub_blk;
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
        if (kernels) {
            spacemit_f16::dequant_tile(w_q4, ks, b);
            return true;
        }
#endif
        dequant_ref(w_q4, ks, b);
        return true;
    }

    bool products(int64_t ks, const uint16_t * b, const uint16_t * a, uint16_t * c, int64_t rows, int64_t c_stride) {
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
        if (kernels) {
            spacemit_f16::products(ks, b, a, c, rows, out_cols, c_stride);
            return true;
        }
#endif
        products_ref(ks, b, a, c, rows, out_cols, c_stride, seen);
        if (seen.sum_overflow) {
            return overflow(node, "partial sum", seen.sum_value, true, record);
        }
        return true;
    }

    bool products_f32(int64_t ks, const uint16_t * b, const uint16_t * a, float * c, int64_t rows, int64_t cols,
                      int64_t ldc, bool accumulate) {
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
        if (kernels) {
            spacemit_ime_attn::gemm_f16f16f32_m16((size_t) ks, b, a, c, (size_t) rows, (size_t) cols, (size_t) ldc,
                                                  accumulate);
            return true;
        }
#endif
        products_f32_ref(ks, b, a, c, rows, cols, ldc, accumulate);
        return true;
    }
};

// the plain route: tile ith takes slices ith, ith + nth, ...; each slice in passes of m_block rows: the pass's row
// tiles cast into the stage, then for every weight tile in the fork's order its slice dequantized into the stage and
// multiplied by every row tile, the partials stored
bool products_plain(const spacemit_tile & tile, const f16_dims & d, const f16_route & r, f16_leaves & lv,
                    const uint8_t * wb, const float * x, uint8_t * base) {
    uint16_t * partials = reinterpret_cast<uint16_t *>(base);
    uint16_t * stage    = scratch_of(base, d, tile.ith);
    size_t     stage_b  = stage_default;
    if (tile.tcm != nullptr && pass_rows(d, r.ks, tile.tcm_size) >= out_rows) {  // else the scratch, which holds 16
        stage   = static_cast<uint16_t *>(tile.tcm);
        stage_b = tile.tcm_size;
    }
    const int64_t m_block = pass_rows(d, r.ks, stage_b);
    GGML_ASSERT(m_block >= out_rows);
    uint16_t * const a_stage = stage;
    uint16_t * const b_stage = stage + m_block * r.ks;

    for (int64_t s = tile.ith; s < n_slices; s += tile.nth) {
        const int64_t k0 = s * r.ks;
        for (int64_t m0 = 0; m0 < d.m; m0 += m_block) {
            const int64_t m_tiles = (std::min(m_block, d.m - m0) + out_rows - 1) / out_rows;
            for (int64_t mt = 0; mt < m_tiles; mt++) {
                const int64_t tm0 = m0 + mt * out_rows;
                if (!lv.cast(x + tm0 * d.k + k0, d.k, std::min(out_rows, d.m - tm0), r.ks,
                             a_stage + mt * out_rows * r.ks)) {
                    return false;
                }
            }
            // as the fork: N and the row tiles rotated by ith, to spread the tiles' stores
            for (int64_t j = 0; j < d.n_tiles; j++) {
                const int64_t nt = (j + tile.ith) % d.n_tiles;
                if (!lv.dequant(wb, d.k, nt, k0, r.ks, b_stage)) {
                    return false;
                }
                for (int64_t i = 0; i < m_tiles; i++) {
                    const int64_t mt   = (i + tile.ith) % m_tiles;
                    const int64_t tm0  = m0 + mt * out_rows;
                    uint16_t *    c    = partials + ((tm0 / out_rows) * d.n_tiles + nt) * part_tile + s * out_cols;
                    if (!lv.products(r.ks, b_stage, a_stage + mt * out_rows * r.ks, c, std::min(out_rows, d.m - tm0),
                                     n_slices * out_cols)) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

// the pairs route (the fork's ime.cpp 2093-2283): tiles 2 g and 2 g + 1 take slice g of K / 4. In a pass of up to
// 2 m_fit rows the even tile takes the first r0 (whole 16-row tiles, at most m_fit), the odd one the rest, perhaps
// none. The column tiles go in chunks of two, the chunks rotated by g: of chunk c each tile dequantizes column tile
// 2 c + (ith % 2) into its own stage and multiplies its rows by both tiles of the chunk, its partner's read from the
// partner's stage, whose address it left in the table before the first pair wait. Order A (2 slots, partner running at
// the same time): dequantize the first tile and cast the rows, wait; per chunk dequantize the next tile into the other
// slot, multiply by both, wait (1 + chunks waits a pass). Order B (1 slot, or a partner that does not run at the same
// time, which this tile then does not read: it dequantizes the partner's tile itself, into slot 0): cast the rows; per
// chunk dequantize, wait, multiply by both, wait (2 chunks waits a pass). Safe because between two waits a tile reads
// only a partner's slot that the partner filled before the earlier wait and overwrites only after the later one. A
// column tile past N is neither dequantized nor multiplied; the waits, counted in waits, are the same for both tiles
// of a pair
bool products_pairs(const spacemit_tile & tile, const f16_dims & d, const f16_route & r, f16_leaves & lv,
                    const uint8_t * wb, const float * x, uint8_t * base, uint64_t & waits) {
    const int64_t    group     = tile.ith / 2;
    const int64_t    intra     = tile.ith % 2;
    const int64_t    k0        = group * r.ks;
    const bool       shared    = spacemit_pair_shared(tile);
    uint16_t * const partials  = reinterpret_cast<uint16_t *>(base);
    uint64_t * const bases     = reinterpret_cast<uint64_t *>(base + partials_bytes(d));
    uint16_t * const stage     = r.in_tcm ? static_cast<uint16_t *>(tile.tcm) : scratch_of(base, d, tile.ith);
    uint16_t * const b_own     = stage + r.m_fit * r.ks;  // slot 0; slot s at s * b_slot
    const int64_t    b_slot    = out_cols * r.ks;
    const int64_t    m_cap     = 2 * r.m_fit;
    const int64_t    pair_part = out_rows * pair_slices * out_cols;  // fp16 partials of one output tile
    const uint16_t * b_partner = nullptr;  // the partner's slot 0, read from the table after the first wait

    bases[tile.ith] = (uint64_t) reinterpret_cast<uintptr_t>(stage);
    const auto wait = [&] {
        waits++;
        if (!spacemit_pair_wait(tile)) {
            return false;
        }
        if (shared && b_partner == nullptr) {
            const uintptr_t partner = static_cast<uintptr_t>(bases[tile.ith ^ 1]);
            b_partner               = reinterpret_cast<const uint16_t *>(partner) + r.m_fit * r.ks;
        }
        return true;
    };
    // of chunk position j, this tile's column tile (own 1) or its partner's (own 0)
    const auto col_tile = [&](int64_t j, bool own) { return 2 * ((j + group) % r.chunks) + (own ? intra : 1 - intra); };
    const auto dequant  = [&](int64_t nt, uint16_t * b) {
        return nt >= d.n_tiles || lv.dequant(wb, d.k, nt, k0, r.ks, b);
    };

    for (int64_t mb = 0; mb < d.m; mb += m_cap) {
        const int64_t rows    = std::min(m_cap, d.m - mb);
        const int64_t r0      = std::min(std::min((rows + 31) / 32 * out_rows, rows), r.m_fit);
        const int64_t row0    = mb + (intra == 0 ? 0 : r0);
        const int64_t rows_t  = intra == 0 ? r0 : rows - r0;
        const int64_t m_tiles = (rows_t + out_rows - 1) / out_rows;
        const auto    cast    = [&] {
            for (int64_t mt = 0; mt < m_tiles; mt++) {
                const int64_t tm0 = row0 + mt * out_rows;
                if (!lv.cast(x + tm0 * d.k + k0, d.k, std::min(out_rows, rows_t - mt * out_rows), r.ks,
                             stage + mt * out_rows * r.ks)) {
                    return false;
                }
            }
            return true;
        };
        // the tile's rows by column tile nt, staged in b, into nt's partials of slice `group`
        const auto multiply = [&](int64_t nt, const uint16_t * b) {
            if (nt >= d.n_tiles) {
                return true;
            }
            for (int64_t mt = 0; mt < m_tiles; mt++) {
                const int64_t tm0 = row0 + mt * out_rows;
                uint16_t *    c   = partials + ((tm0 / out_rows) * d.n_tiles + nt) * pair_part + group * out_cols;
                if (!lv.products(r.ks, b, stage + mt * out_rows * r.ks, c, std::min(out_rows, rows_t - mt * out_rows),
                                 pair_slices * out_cols)) {
                    return false;
                }
            }
            return true;
        };
        if (shared && r.slots == 2) {  // order A
            if (!dequant(col_tile(0, true), b_own) || !cast() || !wait()) {
                return false;
            }
            for (int64_t j = 0; j < r.chunks; j++) {
                if (j + 1 < r.chunks && !dequant(col_tile(j + 1, true), b_own + (j + 1) % 2 * b_slot)) {
                    return false;
                }
                if (!multiply(col_tile(j, true), b_own + j % 2 * b_slot) ||
                    !multiply(col_tile(j, false), b_partner + j % 2 * b_slot) || !wait()) {
                    return false;
                }
            }
            continue;
        }
        if (!cast()) {  // order B
            return false;
        }
        for (int64_t j = 0; j < r.chunks; j++) {
            if (!dequant(col_tile(j, true), b_own) || !wait() || !multiply(col_tile(j, true), b_own)) {
                return false;
            }
            if (!shared && !dequant(col_tile(j, false), b_own)) {
                return false;
            }
            if (!multiply(col_tile(j, false), shared ? b_partner : b_own) || !wait()) {
                return false;
            }
        }
    }
    return true;
}

bool f16_products(const spacemit_tile & tile, ggml_tensor * node, bool kernels) {
    const f16_dims  d = dims_of(node);
    const f16_route r = route_of(d, tile);
    if (!r.pairs && tile.ith >= n_slices) {
        return true;
    }
    const bool          record = spacemit_f16_stats_on() != 0;
    const ggml_tensor * w      = node->src[0];
    const uint8_t *     wb     = static_cast<const uint8_t *>(w->data);
    const float *       x      = static_cast<const float *>(node->src[1]->data);
    uint8_t *           base   = workspace_base(tile.workspace);

    if (record && tile.ith == 0) {
        f16_stats &                 st = stats();
        std::lock_guard<std::mutex> lock(st.mutex);
        st.matmuls++;
        st.pairs += r.pairs ? 1 : 0;
        st.shapes[{ d.k, d.n }]++;
    }
    f16_leaves lv = { node, kernels, record, w->type, {} };
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    if (kernels) {
        spacemit_f16::clear_flags();
    }
#endif
    uint64_t   waits = 0;
    const bool ok    = r.pairs ? products_pairs(tile, d, r, lv, wb, x, base, waits) :
                                 products_plain(tile, d, r, lv, wb, x, base);
    if (record && tile.ith == 0 && waits > 0) {
        f16_stats &                 st = stats();
        std::lock_guard<std::mutex> lock(st.mutex);
        st.pair_waits += waits;
    }
    if (!ok) {
        return false;
    }
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    if (kernels && spacemit_f16::overflow_raised()) {
        return overflow_of_kernels(node, d, r, x, tile, record);
    }
#endif
    if (record && !kernels) {
        f16_stats &                 st = stats();
        std::lock_guard<std::mutex> lock(st.mutex);
        if (st.act_weight.empty() || lv.seen.max_act > st.max_act) {
            st.max_act    = lv.seen.max_act;
            st.act_weight = w->name;
        }
        if (st.sum_weight.empty() || lv.seen.max_sum > st.max_sum) {
            st.max_sum    = lv.seen.max_sum;
            st.sum_weight = w->name;
        }
    }
    return true;
}

// the output's 16 x 32 tiles t = mt * n_tiles + nt in chunks of 4 consecutive ones, chunk c to tile c % nth, each
// adding the route's slices; rows from M on are not written
bool f16_sum(const spacemit_tile & tile, ggml_tensor * node, bool kernels) {
    const f16_dims   d        = dims_of(node);
    const f16_route  r        = route_of(d, tile);
    const uint16_t * partials = reinterpret_cast<const uint16_t *>(workspace_base(tile.workspace));
    float *          out      = static_cast<float *>(node->data);
    const int64_t    n_out    = d.m_tiles * d.n_tiles;
    const int64_t    chunks   = (n_out + sum_chunk - 1) / sum_chunk;
    const int64_t    stride   = d.n * (int64_t) sizeof(float);
    const int64_t    tile_len = out_rows * r.slices * out_cols;  // fp16 partials of one output tile
    GGML_UNUSED(kernels);  // without GGML_FLAGOS_SPACEMIT_IME2
    for (int64_t c = tile.ith; c < chunks; c += tile.nth) {
        for (int64_t t = c * sum_chunk; t < std::min(n_out, (c + 1) * sum_chunk); t++) {
            const int64_t    mt   = t / d.n_tiles;
            const int64_t    nt   = t % d.n_tiles;
            const int64_t    rows = std::min(out_rows, d.m - mt * out_rows);
            const int64_t    cols = std::min(out_cols, d.n - nt * out_cols);
            const uint16_t * pt   = partials + t * tile_len;
            float *          ot   = out + mt * out_rows * d.n + nt * out_cols;
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
            if (kernels) {
                spacemit_f16::reduce_tile(pt, ot, stride, rows, cols, r.slices);
                continue;
            }
#endif
            reduce_ref(pt, ot, stride, rows, cols, r.slices);
        }
    }
    return true;
}

// Direct-FP32 split-N (M <= 256) and split-MN (M > 256) FP16 matmul (ported from mtmd-backend ime.cpp:2056-2221):
// zero partial workspace, zero reduction step, zero barriers.
bool f16_direct_run(const spacemit_tile & tile, ggml_tensor * node, bool kernels) {
    const f16_dims      d      = dims_of(node);
    const ggml_tensor * w      = node->src[0];
    const uint8_t *     wb     = static_cast<const uint8_t *>(w->data);
    const float *       x      = static_cast<const float *>(node->src[1]->data);
    float *             out    = static_cast<float *>(node->data);
    const bool          record = spacemit_f16_stats_on() != 0;

    constexpr size_t min_stage_bytes = (size_t) ((out_rows + out_cols) * 32) * sizeof(uint16_t);
    uint16_t *       stage           = nullptr;
    size_t           stage_bytes     = 0;
    if (tile.tcm != nullptr && tile.tcm_size >= min_stage_bytes) {
        stage       = static_cast<uint16_t *>(tile.tcm);
        stage_bytes = tile.tcm_size;
    } else {
        uint8_t * base = workspace_base(tile.workspace);
        stage          = reinterpret_cast<uint16_t *>(base + (size_t) tile.ith * stage_default);
        stage_bytes    = stage_default;
    }

    if (record && tile.ith == 0) {
        f16_stats &                 st = stats();
        std::lock_guard<std::mutex> lock(st.mutex);
        st.matmuls++;
        st.shapes[{ d.k, d.n }]++;
    }

    f16_leaves lv = { node, kernels, record, w->type, {} };
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
    if (kernels) {
        spacemit_f16::clear_flags();
    }
#endif

    const auto check_hw_overflow = [&]() -> bool {
#if defined(GGML_FLAGOS_SPACEMIT_IME2)
        if (kernels && spacemit_f16::overflow_raised()) {
            for (int64_t m = 0; m < d.m; m++) {
                const float * xr = x + m * d.k;
                for (int64_t i = 0; i < d.k; i++) {
                    if (std::isfinite(xr[i]) && std::isinf(GGML_FP16_TO_FP32(GGML_FP32_TO_FP16(xr[i])))) {
                        return overflow(node, "activation", xr[i], true, record);
                    }
                }
            }
            return overflow(node, "weight", 0.0f, false, record);
        }
#endif
        return true;
    };

    const auto finish_record = [&]() {
        if (record && !kernels) {
            f16_stats &                 st = stats();
            std::lock_guard<std::mutex> lock(st.mutex);
            if (st.act_weight.empty() || lv.seen.max_act > st.max_act) {
                st.max_act    = lv.seen.max_act;
                st.act_weight = w->name;
            }
        }
    };

    const int64_t m_pad    = d.m_pad;
    const int64_t m_tiles  = d.m_tiles;
    const int64_t nt_count = d.n_tiles;

    if (d.m <= direct_split_n_m_max) {
        if ((int64_t) tile.ith >= nt_count) {
            finish_record();
            return true;
        }
        // Fast path 1: keep all padded A rows resident in stage across this worker's N tiles.
        const size_t  kb_res = (stage_bytes / ((size_t) (m_pad + out_cols) * sizeof(uint16_t))) & ~size_t{ 31 };
        const int64_t kb_a   = std::min<int64_t>(d.k, (int64_t) kb_res);
        if (kb_a >= 32 && (size_t) (m_pad + out_cols) * (size_t) kb_a * sizeof(uint16_t) <= stage_bytes) {
            uint16_t * a_tile = stage;
            uint16_t * b_tile = a_tile + m_pad * kb_a;
            for (int64_t k0 = 0; k0 < d.k; k0 += kb_a) {
                const int64_t kk = std::min(kb_a, d.k - k0);
                for (int64_t mt = 0; mt < m_tiles; mt++) {
                    const int64_t tm0 = mt * out_rows;
                    if (!lv.cast(x + tm0 * d.k + k0, d.k, std::min(out_rows, d.m - tm0), kk,
                                 a_tile + mt * out_rows * kb_a)) {
                        return false;
                    }
                }
                for (int64_t nt = tile.ith; nt < nt_count; nt += tile.nth) {
                    const int64_t cols = std::min(out_cols, d.n - nt * out_cols);
                    if (!lv.dequant(wb, d.k, nt, k0, kk, b_tile)) {
                        return false;
                    }
                    for (int64_t mt = 0; mt < m_tiles; mt++) {
                        const int64_t tm0 = mt * out_rows;
                        if (!lv.products_f32(kk, b_tile, a_tile + mt * out_rows * kb_a,
                                             out + tm0 * d.n + nt * out_cols, std::min(out_rows, d.m - tm0), cols, d.n,
                                             k0 != 0)) {
                            return false;
                        }
                    }
                }
            }
            if (!check_hw_overflow()) {
                return false;
            }
            finish_record();
            return true;
        }
        // Fast path 2: keep one B tile resident and stream M groups through A slot.
        const size_t  bytes_per_k  = (size_t) (out_rows + out_cols) * sizeof(uint16_t);
        const int64_t kb           = std::min<int64_t>(d.k, (int64_t) ((stage_bytes / bytes_per_k) & ~size_t{ 31 }));
        const size_t  b_tile_bytes = (size_t) out_cols * (size_t) kb * sizeof(uint16_t);
        const size_t  a_budget     = stage_bytes > b_tile_bytes ? stage_bytes - b_tile_bytes : 0;
        const int64_t m_fit        = kb >= 32 ? (int64_t) ((a_budget / ((size_t) kb * sizeof(uint16_t))) & ~size_t{ 15 }) : 0;
        GGML_ASSERT(m_fit >= out_rows);
        uint16_t * a_tile = stage;
        uint16_t * b_tile = a_tile + m_fit * kb;
        for (int64_t nt = tile.ith; nt < nt_count; nt += tile.nth) {
            const int64_t cols = std::min(out_cols, d.n - nt * out_cols);
            for (int64_t k0 = 0; k0 < d.k; k0 += kb) {
                const int64_t kk = std::min(kb, d.k - k0);
                if (!lv.dequant(wb, d.k, nt, k0, kk, b_tile)) {
                    return false;
                }
                for (int64_t m0 = 0; m0 < d.m; m0 += m_fit) {
                    const int64_t m_count   = std::min(m_fit, d.m - m0);
                    const int64_t m_tiles_g = (m_count + out_rows - 1) / out_rows;
                    for (int64_t mt = 0; mt < m_tiles_g; mt++) {
                        const int64_t tm0 = m0 + mt * out_rows;
                        if (!lv.cast(x + tm0 * d.k + k0, d.k, std::min(out_rows, d.m - tm0), kk,
                                     a_tile + mt * out_rows * kb)) {
                            return false;
                        }
                        if (!lv.products_f32(kk, b_tile, a_tile + mt * out_rows * kb, out + tm0 * d.n + nt * out_cols,
                                             std::min(out_rows, d.m - tm0), cols, d.n, k0 != 0)) {
                            return false;
                        }
                    }
                }
            }
        }
        if (!check_hw_overflow()) {
            return false;
        }
        finish_record();
        return true;
    }

    // Split M/N across workers (M > 256): accumulate K chunks directly into F32 output.
    const size_t  bytes_per_k  = (size_t) (out_rows + out_cols) * sizeof(uint16_t);
    const int64_t kb           = std::min<int64_t>(d.k, (int64_t) ((stage_bytes / bytes_per_k) & ~size_t{ 31 }));
    const size_t  b_tile_bytes = (size_t) out_cols * (size_t) kb * sizeof(uint16_t);
    const size_t  a_budget     = stage_bytes > b_tile_bytes ? stage_bytes - b_tile_bytes : 0;
    const int64_t m_fit        = kb >= 32 ? (int64_t) ((a_budget / ((size_t) kb * sizeof(uint16_t))) & ~size_t{ 15 }) : 0;
    GGML_ASSERT(m_fit >= out_rows);

    const int64_t n_parts = tile.nth >= 4 && tile.nth % 2 == 0 && nt_count >= 2 &&
                                    GGML_PAD((d.m + (int64_t) (tile.nth / 2) - 1) / (int64_t) (tile.nth / 2), out_rows) <= m_fit ?
                                2 :
                                1;
    const int64_t m_parts  = (int64_t) tile.nth / n_parts;
    const int64_t m_group  = (int64_t) tile.ith / n_parts;
    const int64_t n_group  = (int64_t) tile.ith % n_parts;
    const int64_t nt_begin = nt_count * n_group / n_parts;
    const int64_t nt_end   = nt_count * (n_group + 1) / n_parts;
    int64_t       mb_count = std::max<int64_t>((d.m + m_fit - 1) / m_fit, m_parts);
    int64_t       m_block  = 0;
    do {
        m_block = GGML_PAD((d.m + mb_count - 1) / mb_count, out_rows);
        if ((mb_count - 1) * m_block < d.m) {
            break;
        }
        --mb_count;
    } while (mb_count > 1);
    if (m_block > m_fit) {
        m_block  = m_fit;
        mb_count = (d.m + m_block - 1) / m_block;
    }
    uint16_t * a_tile = stage;
    uint16_t * b_tile = a_tile + m_block * kb;
    for (int64_t mb_i = m_group; mb_i < mb_count; mb_i += m_parts) {
        const int64_t mb        = mb_i * m_block;
        const int64_t m_count   = std::min(m_block, d.m - mb);
        const int64_t m_tiles_g = (m_count + out_rows - 1) / out_rows;
        for (int64_t k0 = 0; k0 < d.k; k0 += kb) {
            const int64_t kk = std::min(kb, d.k - k0);
            for (int64_t mt = 0; mt < m_tiles_g; mt++) {
                const int64_t tm0 = mb + mt * out_rows;
                if (!lv.cast(x + tm0 * d.k + k0, d.k, std::min(out_rows, d.m - tm0), kk,
                             a_tile + mt * out_rows * kb)) {
                    return false;
                }
            }
            for (int64_t nt = nt_begin; nt < nt_end; nt++) {
                const int64_t cols = std::min(out_cols, d.n - nt * out_cols);
                if (!lv.dequant(wb, d.k, nt, k0, kk, b_tile)) {
                    return false;
                }
                for (int64_t mt = 0; mt < m_tiles_g; mt++) {
                    const int64_t tm0 = mb + mt * out_rows;
                    if (!lv.products_f32(kk, b_tile, a_tile + mt * out_rows * kb, out + tm0 * d.n + nt * out_cols,
                                         std::min(out_rows, d.m - tm0), cols, d.n, k0 != 0)) {
                        return false;
                    }
                }
            }
        }
    }
    if (!check_hw_overflow()) {
        return false;
    }
    finish_record();
    return true;
}

}  // namespace

uint32_t spacemit_dense_q4_0_threshold() {
    static std::atomic<int>      value{ 0 };
    static std::atomic<uint32_t> seen{ 0 };
    return (uint32_t) spacemit_cached_switch(value, seen, parse_dense_q4_0);
}

uint32_t spacemit_f16_route_pairs() {
    static std::atomic<int>      value{ f16_route_auto };
    static std::atomic<uint32_t> seen{ 0 };
    return (uint32_t) spacemit_cached_switch(value, seen, parse_f16_route);
}

uint32_t spacemit_f16_stats_on() {
    static std::atomic<int>      value{ 0 };
    static std::atomic<uint32_t> seen{ 0 };
    return (uint32_t) spacemit_cached_switch(value, seen, parse_f16_stats);
}

// the same answer for both steps; never TCM or the tile count
bool spacemit_mul_mat_f16_supported(const ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    if (w == nullptr || x == nullptr || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    uint32_t threshold = 0;
    if (w->type == GGML_TYPE_Q4_0) {
        threshold = spacemit_dense_q4_0_threshold();
        if (threshold == 0 || spacemit_weight_layout(w) != spacemit_layout::q4_0_32x256) {
            return false;
        }
    } else if (w->type == GGML_TYPE_Q4_1) {
        threshold = spacemit_dense_q4_1_f16_threshold();
        if (threshold == 0 || spacemit_weight_layout(w) != spacemit_layout::q4_1_min_32x256) {
            return false;
        }
    } else if (w->type == GGML_TYPE_Q4_K) {
        threshold = spacemit_dense_q4_k_f16_threshold();
        if (threshold == 0 || spacemit_weight_layout(w) != spacemit_layout::q4_k_q41_32x32) {
            return false;
        }
    } else {
        return false;
    }
    const int64_t k = x->ne[0];
    const int64_t m = x->ne[1] * x->ne[2] * x->ne[3];
    const int64_t n = w->ne[1];
    return k % (int64_t) spacemit_ime::q4_0_k_block == 0 && k / n_slices <= max_ks && m >= (int64_t) threshold &&
           GGML_PAD(m, out_rows) * GGML_PAD(n, out_cols) <= max_elements;
}

size_t spacemit_mul_mat_f16_workspace(const ggml_tensor * node, uint32_t n_tiles) {
    const uint32_t tiles = std::min<uint32_t>(std::max<uint32_t>(1, n_tiles), (uint32_t) scratch_tiles);
    return partials_bytes(dims_of(node)) + bases_bytes + 64 + tiles * stage_default;
}

bool spacemit_mul_mat_f16_direct_supported(const ggml_tensor * op) {
    if (!spacemit_mul_mat_f16_supported(op)) {
        return false;
    }
    if (op->src[2] != nullptr || op->src[3] != nullptr) {
        return false;
    }
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    if (w->view_src != nullptr || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(op)) {
        return false;
    }
    // Activations convert to F16; accumulation is direct FP32, so any accumulator rank (UNDEFINED, F16, BF16, F32) holds.
    const ggml_prec p1 = ggml_prec_get_src(op, 1);
    if (p1 != GGML_PREC_UNDEFINED && p1 < GGML_PREC_F16) {
        return false;
    }
    const uint32_t mode = spacemit_f16_route_pairs();
    if (mode == f16_route_direct) {
        return true;
    }
    return mode == f16_route_auto && x->ne[0] < direct_split_k_min;
}

size_t spacemit_mul_mat_f16_direct_workspace(const ggml_tensor * node, uint32_t n_tiles) {
    (void) node;
    const uint32_t tiles = std::max<uint32_t>(1, n_tiles);
    return 64 + (size_t) tiles * stage_default;
}

bool spacemit_mul_mat_f16_direct(spacemit_tile * tile, ggml_tensor * node) {
    return f16_direct_run(*tile, node, use_kernels());
}

bool spacemit_mul_mat_f16_products(spacemit_tile * tile, ggml_tensor * node) {
    return f16_products(*tile, node, use_kernels());
}

bool spacemit_mul_mat_f16_sum(spacemit_tile * tile, ggml_tensor * node) {
    return f16_sum(*tile, node, use_kernels());
}

bool spacemit_mul_mat_f16_products_reference(spacemit_tile * tile, ggml_tensor * node) {
    return f16_products(*tile, node, false);
}

bool spacemit_mul_mat_f16_sum_reference(spacemit_tile * tile, ggml_tensor * node) {
    return f16_sum(*tile, node, false);
}

void spacemit_mul_mat_f16_stats_flush() {
    f16_stats &                 st = stats();
    std::lock_guard<std::mutex> lock(st.mutex);
    if (st.matmuls == 0) {
        return;
    }
    std::string path;
    if (spacemit_f16_stats_on() != 0) {
        std::lock_guard<std::mutex> path_lock(g_stats_path_mutex);
        path = g_stats_path;
    }
    if (!path.empty()) {
        if (FILE * f = std::fopen(path.c_str(), "a")) {
            std::fprintf(f, "mul_mat.f16: matmuls %llu (pairs %llu), overflows %llu, threshold %u, pair waits %llu\n",
                         (unsigned long long) st.matmuls, (unsigned long long) st.pairs,
                         (unsigned long long) st.overflows, spacemit_dense_q4_0_threshold(),
                         (unsigned long long) st.pair_waits);
            if (!st.act_weight.empty()) {
                std::fprintf(f, "mul_mat.f16: largest activation %.6g in %s\n", (double) st.max_act,
                             st.act_weight.c_str());
                std::fprintf(f, "mul_mat.f16: largest partial sum %.6g in %s\n", (double) st.max_sum,
                             st.sum_weight.c_str());
            }
            for (const auto & shape : st.shapes) {
                std::fprintf(f, "mul_mat.f16: K %lld N %lld: %llu matmuls\n", (long long) shape.first.first,
                             (long long) shape.first.second, (unsigned long long) shape.second);
            }
            std::fclose(f);
        } else {
            GGML_LOG_WARN("mul_mat.f16: cannot append the stats to %s\n", path.c_str());
        }
    }
    st.matmuls    = 0;
    st.pairs      = 0;
    st.overflows  = 0;
    st.pair_waits = 0;
    st.max_act    = 0.0f;
    st.max_sum    = 0.0f;
    st.act_weight.clear();
    st.sum_weight.clear();
    st.shapes.clear();
}

// dequant_ref's B tile read back as [32 rows][ks] (supports Q4_0 and Q4_1 q4_1_min_32x256)
void spacemit_mul_mat_f16_stage_weights(const ggml_tensor * w, int64_t slice, int64_t col_tile, uint16_t * out) {
    const int64_t         k     = w->ne[0];
    const int64_t         ks    = k / n_slices;
    const int64_t         n_blk = k / 32;
    const uint8_t *       wb    = static_cast<const uint8_t *>(w->data);
    std::vector<uint16_t> b((size_t) (out_cols * ks));
    if (w->type == GGML_TYPE_Q4_1) {
        const uint8_t * tile_p = wb + col_tile * n_blk * q4_1_min_sub_blk;
        const uint8_t * w_q4   = tile_p + (slice * ks / 32) * q4_0_sub_blk;
        const uint8_t * w_m    = tile_p + n_blk * q4_0_sub_blk + (slice * ks / 32) * q4_1_min_m_blk;
        ref_seen        seen;
        dequant_ref_q4_1(w_q4, w_m, ks, b.data(), seen);
    } else if (w->type == GGML_TYPE_Q4_K) {
        ref_seen seen;
        dequant_ref_q41(wb + (col_tile * n_blk + slice * ks / 32) * q4_k_q41_sub_blk, ks, b.data(), seen);
    } else {
        dequant_ref(wb + (col_tile * n_blk + slice * ks / 32) * q4_0_sub_blk, ks, b.data());
    }
    for (int64_t g = 0; g < ks / 8; g++) {
        for (int64_t c = 0; c < out_cols; c++) {
            for (int64_t j = 0; j < 8; j++) {
                out[c * ks + 8 * g + j] = b[(g * out_cols + c) * 8 + j];
            }
        }
    }
}

void spacemit_mul_mat_f16_route(const ggml_tensor * node, uint32_t nth, size_t tcm_size, int64_t * out) {
    static uint8_t      tcm_mark;  // route_of reads only whether there is TCM and its size
    const spacemit_tile tile = { 0, nth, tcm_size > 0 ? &tcm_mark : nullptr, tcm_size, nullptr, 0, nullptr };
    const f16_dims      d    = dims_of(node);
    const f16_route     r    = route_of(d, tile);
    out[0]                   = r.slices;
    out[1]                   = r.pairs ? r.slots : 0;
    out[2]                   = r.pairs ? (d.m + 2 * r.m_fit - 1) / (2 * r.m_fit) : 0;
    out[3]                   = r.pairs ? (r.in_tcm ? 1 : 0) : 0;
}
