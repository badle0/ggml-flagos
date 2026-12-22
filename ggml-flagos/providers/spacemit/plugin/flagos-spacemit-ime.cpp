#include "flagos-spacemit-ime.h"

#include "flagos-spacemit-f16.h"
#include "flagos-spacemit-ime-format.h"
#include "flagos-spacemit-ime-kernels.h"
#include "flagos-spacemit-kernels.h"
#include "flagos-spacemit-weights.h"

#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int64_t nb_cols   = spacemit_ime::row_tile;  // weight rows per IME tile
constexpr int64_t row_align = 4;                       // rows of the 4-row kernel

const mm_format k_q4_0_32x256     = { (int64_t) spacemit_ime::q4_0_k_block,
                                      spacemit_ime::q4_0_act_row_bytes,
                                      spacemit_ime::q4_0_act_row_bytes,
                                      spacemit_ime::q4_0_weight_row_bytes,
                                      spacemit_ime::q4_0_quantize_row,
                                      spacemit_ime::q4_0_quantize_4rows,
                                      spacemit_ime::q4_0_gemm,
                                      nullptr,
                                      nullptr,
                                      0,
                                      0,
                                      0,
                                      0,
                                      nullptr,
                                      false,
                                      nullptr };
// Q8_0 weights, Q4_1 and Q6_K weights requantized to Q8_0 at load, and Q5_0 weights stored as Q8_0 exactly: the same
// layout and kernels (4-row r4_al uses 48 B/row/32w stride; 1-row uses 38 B/row/32w)
const mm_format k_q8_0_32x32      = { (int64_t) spacemit_ime::q8_0_k_block,
                                      spacemit_ime::i8_act_row_stride_bytes,
                                      spacemit_ime::i8_act_row_bytes,
                                      spacemit_ime::q8_0_weight_row_bytes,
                                      spacemit_ime::i8_quantize_row,
                                      spacemit_ime::i8_quantize_4rows,
                                      spacemit_ime::q8_0_gemm,
                                      nullptr,
                                      nullptr,
                                      0,
                                      0,
                                      0,
                                      0,
                                      nullptr,
                                      false,
                                      nullptr };
// 3-D Q4_1 experts (the default): the q4_0 activations and kernels on the tile's q4_0 part, plus the minimum's
// correction (q4_1_min_gemm); only MUL_MAT_ID reaches this layout
const mm_format k_q4_1_min_32x256 = { (int64_t) spacemit_ime::q4_0_k_block,
                                      spacemit_ime::q4_0_act_row_bytes,
                                      spacemit_ime::q4_0_act_row_bytes,
                                      spacemit_ime::q4_1_min_weight_row_bytes,
                                      spacemit_ime::q4_0_quantize_row,
                                      spacemit_ime::q4_0_quantize_4rows,
                                      spacemit_ime::q4_1_min_gemm,
                                      nullptr,
                                      nullptr,
                                      0,
                                      0,
                                      0,
                                      0,
                                      nullptr,
                                      false,
                                      nullptr };
// 3-D Q4_0 experts (unless FLAGOS_SPACEMIT_EXPERT_Q4_0=plain): SpacemiT's fork's signed kernels on groups of 8, 4 or
// 1 rows; one row is the q4_0 1-row pack (the fork's quantize_a_i8_r1_hp writes the same bytes). Only MUL_MAT_ID
// reaches this layout, and every one of its multiplies goes by group
const mm_format k_q4_0s_32x256    = { (int64_t) spacemit_ime::q4_0_k_block,
                                      spacemit_ime::q4_0_act_row_bytes,
                                      spacemit_ime::q4_0_act_row_bytes,
                                      spacemit_ime::q4_0_weight_row_bytes,
                                      spacemit_ime::q4_0_quantize_row,
                                      nullptr,
                                      nullptr,
                                      spacemit_ime::q4_0s_quantize_8rows,
                                      spacemit_ime::q4_0s_quantize_4rows,
                                      spacemit_ime::q4_0s_group_blk_bytes(8),
                                      spacemit_ime::q4_0s_group_blk_bytes(4),
                                      spacemit_ime::q4_0s_group_blk_bytes(1),
                                      spacemit_ime::q8_hp_al_align,
                                      spacemit_ime::q4_0s_gemm,
                                      false,
                                      nullptr };

// Q4_K weights in mtmd-backend's 608-byte Q41Block<32, 32, 2> layout: reuses the i8 activation quantizers
// (1-row 38B/32w, 4-row r4_al 192B/32w) with per-row uint8 zero-point correction
const mm_format k_q4_k_q41_32x32  = { (int64_t) spacemit_ime::q4_k_q41_k_block,
                                      spacemit_ime::i8_act_row_stride_bytes,
                                      spacemit_ime::i8_act_row_bytes,
                                      spacemit_ime::q4_k_q41_weight_row_bytes,
                                      spacemit_ime::i8_quantize_row,
                                      spacemit_ime::i8_quantize_4rows,
                                      spacemit_ime::q4_k_q41_gemm,
                                      nullptr,
                                      nullptr,
                                      0,
                                      0,
                                      0,
                                      0,
                                      nullptr,
                                      false,
                                      nullptr };

// Q5_K weights in mtmd-backend's 736-byte nrow_block_q5_1<32> layout: reuses the i8 activation quantizers
// (1-row 38B/32w, 4-row r4_al 192B/32w) with per-row uint8 zero-point correction
const mm_format k_q5_k_q51_32x32  = { (int64_t) spacemit_ime::q5_k_q51_k_block,
                                      spacemit_ime::i8_act_row_stride_bytes,
                                      spacemit_ime::i8_act_row_bytes,
                                      spacemit_ime::q5_k_q51_weight_row_bytes,
                                      spacemit_ime::i8_quantize_row,
                                      spacemit_ime::i8_quantize_4rows,
                                      spacemit_ime::q5_k_q51_gemm,
                                      nullptr,
                                      nullptr,
                                      0,
                                      0,
                                      0,
                                      0,
                                      nullptr,
                                      false,
                                      nullptr };

const mm_format k_q4_k_native_32x256 = { (int64_t) spacemit_ime::q4_k_native_k_block,
                                         spacemit_ime::i8_act_row_stride_bytes,
                                         spacemit_ime::i8_act_row_bytes,
                                         spacemit_ime::q4_k_native_weight_row_bytes,
                                         spacemit_ime::i8_quantize_row,
                                         spacemit_ime::i8_quantize_4rows,
                                         spacemit_ime::q4_k_native_gemm,
                                         nullptr,
                                         nullptr,
                                         0,
                                         0,
                                         0,
                                         0,
                                         nullptr,
                                         true,
                                         spacemit_ime::q4_k_native_gemm_m2 };

}  // namespace

const mm_format & mm_format_of(const ggml_tensor * w) {
    switch (spacemit_weight_layout(w)) {
        case spacemit_layout::q4_0_32x256:
            return k_q4_0_32x256;
        case spacemit_layout::q4_0s_32x256:
            return k_q4_0s_32x256;
        case spacemit_layout::q4_1_min_32x256:
            return k_q4_1_min_32x256;
        case spacemit_layout::q4_k_q41_32x32:
            return k_q4_k_q41_32x32;
        case spacemit_layout::q5_k_q51_32x32:
            return k_q5_k_q51_32x32;
        case spacemit_layout::q4_k_native_32x256:
            return k_q4_k_native_32x256;
        case spacemit_layout::q4_1_q8_0_32x32:
        case spacemit_layout::q8_0_32x32:
        case spacemit_layout::q6_k_q8_0_32x32:
        case spacemit_layout::q5_0_q8_0_32x32:
        case spacemit_layout::f32_q8_0_32x32:
            return k_q8_0_32x32;
        case spacemit_layout::q6_k_compact_32x256:
        case spacemit_layout::bf16_32x8:
        case spacemit_layout::plain:
            break;
    }
    GGML_ABORT("MUL_MAT weight without an IME layout");
}

bool mm_use_reference() {
    return spacemit_use_reference() || !spacemit_ime::have_ime();
}

namespace {

struct mm_dims {
    const mm_format * f;  // the weight's layout
    int64_t           m;  // activation rows (all batch dimensions flattened; the weight is 2-D)
    int64_t           k;  // row length
    int64_t           n;  // weight rows = output columns
    int64_t           k_blocks;
    int64_t           a_row_bytes;   // quantized activation row stride (covers 4-row groups)
    int64_t           a_1row_bytes;  // quantized 1-row activation size (for m == 1 K-splitting / TCM copy)
    int64_t           b_row_bytes;   // repacked weight row
};

mm_dims mm_dims_of(const ggml_tensor * node) {
    const ggml_tensor * w = node->src[0];
    const ggml_tensor * x = node->src[1];
    mm_dims             d;
    d.f            = &mm_format_of(w);
    d.m            = x->ne[1] * x->ne[2] * x->ne[3];
    d.k            = x->ne[0];
    d.n            = w->ne[1];
    d.k_blocks     = d.k / d.f->k_block;
    d.a_row_bytes  = (int64_t) d.f->act_row_bytes(d.k);
    d.a_1row_bytes = (int64_t) d.f->act_1row_bytes(d.k);
    d.b_row_bytes  = (int64_t) d.f->weight_row_bytes(d.k);
    return d;
}

// FLAGOS_SPACEMIT_MM (fusion-and-splitting.md §7.3): fit,staged, the default since 2026-10-25, takes path B where TCM
// holds the batch's activations next to a 32-column slab, otherwise path A where every tile gets 4 rows, otherwise
// path C, and on path B every tile copies and multiplies its own slabs (gemm_slabs; §7.3, Qwen3-0.6B's run). test-only:
// split, the default until then, for comparisons: ime.cpp's choice of path A and path C where ime.cpp takes path B
// (below 113 rows, and for matrices more than 64 times wider than the rows). The same bytes under both. Parsed once
// (spacemit_cached_switch; the check program resets between its settings); anything else is reported once and ignored
enum class mm_setting { split, fit_staged };

mm_setting parse_mm_setting() {
    const char * v = std::getenv("FLAGOS_SPACEMIT_MM");
    if (v == nullptr || *v == '\0' || std::strcmp(v, "fit,staged") == 0) {
        return mm_setting::fit_staged;
    }
    if (std::strcmp(v, "split") == 0) {
        return mm_setting::split;
    }
    static std::atomic<bool> warned{ false };
    if (!warned.exchange(true)) {
        GGML_LOG_WARN("%s: FLAGOS_SPACEMIT_MM=%s: unknown setting ignored\n", __func__, v);
    }
    return mm_setting::fit_staged;
}

mm_setting mm_setting_from_env() {
    static std::atomic<int>      value{ 0 };
    static std::atomic<uint32_t> seen{ 0 };
    return static_cast<mm_setting>(
        spacemit_cached_switch(value, seen, [] { return static_cast<int>(parse_mm_setting()); }));
}

// Path A's last m % 4 rows, which the quantize step stores one by one and the kernels multiply one call each
// (gemm_rows): dealt to the tiles that have no group in path A's last round (path_a_tail_tile), a tile's rows in one
// call of multiply. In ime.cpp (406-433) they all go to the tile after the last group, which multiplies them one after
// another while the others wait: on the K3 a tile with 2 or 3 such rows takes about 1.4 or 2.05 times as long as a
// full round of path A, one row 0.68 (Qwen3-8B's op counters, fusion-and-splitting.md §7.3). Two rows in two calls
// stream the weights twice: with groups on the other tiles 1.58 rounds, in one call 1.47 (the same counters). The
// rows' bytes and their kernel calls stay the same, so the output does.
// the tile that multiplies leftover row j of path A's r when dealt. g is the tile after the last group, which holds
// them in ime.cpp; tiles g to nth - 1 have no group in the last round. Each takes one row, the first of them two
// consecutive ones when fewer are idle than rows (two rows in one call take less time than a group and a row,
// measured above); a row beyond that goes to tile 0 after its group (with 8 tiles only when m % 32 = 31: tile 7 takes
// two rows, tile 0 the third). A tile's rows are consecutive, so it multiplies them in one call
int64_t path_a_tail_tile(int64_t j, int64_t r, int64_t g, int64_t nth) {
    const int64_t idle  = nth - g;
    const int64_t pairs = std::min(std::max(r - idle, (int64_t) 0), idle);  // the idle tiles that take two rows
    if (j < 2 * pairs) {
        return g + j / 2;
    }
    return j < std::min(r, 2 * idle) ? g + j - pairs : j - 2 * idle;
}

// test-only (spacemit_mm_paths_take)
std::atomic<uint64_t> g_path_a{ 0 }, g_path_b{ 0 }, g_path_c{ 0 };
// test-only (spacemit_mm_tail_take): path A's leftover rows each tile multiplied, and in how many calls
std::atomic<uint64_t> g_tail_rows[SPACEMIT_MAX_TILES], g_tail_calls[SPACEMIT_MAX_TILES];

// rows [0, rows) of a block: 4 rows per kernel call while 4 remain, then 1
void gemm_rows(const uint8_t * qa, const uint8_t * wb, float * c, int64_t rows, int64_t cols, const mm_dims & d,
               bool reference) {
    while (rows > 0) {
        const auto done = (int64_t) d.f->gemm(qa, wb, c, rows, cols, d.k_blocks, d.n, reference);
        qa += done * d.a_row_bytes;
        c += done * d.n;
        rows -= done;
    }
}

// How a single activation row (generation) is multiplied: the weights staged through TCM 32 columns at a time
// (memcpy1d), each slab multiplied there, slabs dealt round-robin to the tiles, and the two tiles of each pair taking
// turns as the in-tree path B does: while one copies its next slab, the other multiplies. Measured on the K3 (plan.md,
// "1-row matmul bandwidth"): staging takes 10% less time per Qwen3-4B token than reading the weights straight from
// DRAM (memcpy1d reads DRAM faster than the kernels' own loads do; the kernels multiply a slab from TCM about three
// times faster than DRAM delivers it), and the turns 5% less again (tg128 8.7 -> 9.2), as fast as the in-tree path.
// Without room in TCM for a 32-column slab the weights are read straight from DRAM, 128 columns per kernel call.
// One activation row, already quantized into the start of the tile's TCM, times all weight rows; false when a pair
// wait failed
bool gemv(const spacemit_tile & tile, const uint8_t * w, float * out, const mm_dims & d, bool reference) {
    const int64_t ith   = tile.ith;
    const int64_t nth   = tile.nth;
    uint8_t *     tcm   = static_cast<uint8_t *>(tile.tcm);
    const int64_t a_off = GGML_PAD(d.a_1row_bytes, 64);
    const int64_t fit   = (int64_t) tile.tcm_size > a_off ?
                              ((int64_t) tile.tcm_size - a_off) / d.b_row_bytes / nb_cols * nb_cols :
                              0;
    const int64_t slab  = std::min(nb_cols, fit);

    if (slab < nb_cols) {
        const int64_t chunk = 4 * nb_cols;
        for (int64_t n0 = ith * chunk; n0 < d.n; n0 += chunk * nth) {
            d.f->gemm(tcm, w + n0 * d.b_row_bytes, out + n0, 1, std::min(d.n - n0, chunk), d.k_blocks, d.n, reference);
        }
        return true;
    }

    // the slab starting at column n0, if there is one: copied into TCM, or multiplied there.
    // Partial trailing 32-row tiles are stored zero-padded to nb_cols, so TCM staging copies the full tile.
    uint8_t *  buf      = tcm + a_off;
    const auto stage    = [&](int64_t n0) {
        if (n0 < d.n) {
            const int64_t copy_cols = GGML_PAD(std::min(d.n - n0, slab), nb_cols);
            spacemit_ime::copy(buf, w + n0 * d.b_row_bytes, copy_cols * d.b_row_bytes);
        }
    };
    const auto multiply = [&](int64_t n0) {
        if (n0 < d.n) {
            d.f->gemm(tcm, buf, out + n0, 1, std::min(d.n - n0, slab), d.k_blocks, d.n, reference);
        }
    };

    // the in-tree path B (ggml-cpu/spacemit/ime.cpp:435-494): the two tiles of a pair take turns. The even one copies
    // its first slab while the odd one waits; then in every round one multiplies while the other copies. Both wait
    // 1 + rounds times, rounds being the even tile's number of slabs (the odd tile may have one slab fewer and still
    // waits in that last round); a tile without a partner (an odd number of tiles) copies and multiplies alone
    const int64_t step    = slab * nth;
    const int64_t first   = (ith & ~int64_t(1)) * slab;  // the even tile's first slab
    const int64_t rounds  = first < d.n ? div_up(d.n - first, step) : 0;
    const bool    even    = ith % 2 == 0;
    const bool    partner = (ith ^ 1) < nth;
    const auto    wait    = [&] { return !partner || spacemit_pair_wait(tile); };
    if (rounds == 0) {
        return true;
    }
    int64_t n0 = ith * slab;
    if (even) {
        stage(n0);
    }
    if (!wait()) {
        return false;
    }
    if (!even) {
        stage(n0);
    }
    for (int64_t r = 0; r < rounds; r++, n0 += step) {
        if (!even && !wait()) {
            return false;
        }
        multiply(n0);
        if (even && !wait()) {
            return false;
        }
        stage(n0 + step);
    }
    return true;
}

// whether gemm_slabs' TCM holds the batch's quantized activations next to a 32-column slab (ime.cpp:438)
bool slabs_hold_activations(const mm_dims & d, size_t tcm_size) {
    return GGML_PAD(d.m * d.a_row_bytes, 64) + nb_cols * d.b_row_bytes <= (int64_t) tcm_size;
}

// path B for several rows (the default where TCM holds the batch's activations next to a slab): the in-tree path B
// (ggml-cpu/spacemit/ime.cpp:435-494; ggml-spacemit's ime.cpp @ 4e782bc likewise) without its pair turns, which leave
// the odd tile one slab's multiply behind the even one (fusion-and-splitting.md §7.3). 32-column weight slabs, dealt
// round-robin to the tiles, are copied into TCM next to the batch's quantized activations and multiplied there for all
// the batch's rows: every tile copies the activations and its first slab, then multiplies each slab and copies its
// next. Every slab is multiplied by gemm_rows over rows 0 to m, the same kernel calls on the same groups of 4 rows and
// blocks of 32 columns as paths A and C
void gemm_slabs(const spacemit_tile & tile, const uint8_t * qa, const uint8_t * w, float * out, const mm_dims & d,
                bool reference) {
    const int64_t ith   = tile.ith;
    const int64_t nth   = tile.nth;
    uint8_t *     tcm   = static_cast<uint8_t *>(tile.tcm);
    uint8_t *     buf   = tcm + GGML_PAD(d.m * d.a_row_bytes, 64);
    const int64_t step  = nb_cols * nth;
    const int64_t n_beg = ith * nb_cols;
    if (n_beg >= d.n) {
        return;
    }
    spacemit_ime::copy(tcm, qa, d.m * d.a_row_bytes);
    spacemit_ime::copy(buf, w + n_beg * d.b_row_bytes, nb_cols * d.b_row_bytes);
    for (int64_t n0 = n_beg; n0 < d.n; n0 += step) {
        gemm_rows(tcm, buf, out + n0, d.m, std::min(d.n - n0, nb_cols), d, reference);
        if (n0 + step < d.n) {
            spacemit_ime::copy(buf, w + (n0 + step) * d.b_row_bytes, nb_cols * d.b_row_bytes);
        }
    }
}

// K3 critical-worker cost model and prefill planner adapted from spacemit-com/llama.cpp@a6d4a241 (v0.2.7,
// ime.cpp:542-705). Searches n_parts in {1,2,4,8} x weight-panel width in {direct, 32, 64, 128} x tile_m in
// {8,16,32,64} for dense Q8_0 prefill batches where M is divisible by (nth * 8).
struct q8_ime2_cost_model {
    static constexpr int64_t bytes_per_kib               = 1024;
    static constexpr int64_t half_ns_per_ns              = 2;
    static constexpr int64_t ps_per_ns                   = 1000;
    static constexpr int64_t excess_bytes_per_ns         = 32;
    static constexpr int64_t pp_quant_ns_per_k32         = 36;
    static constexpr int64_t pp_tcm_ns_per_k32           = 86;
    static constexpr int64_t pp_direct_half_ns_per_k32   = 197;
    static constexpr int64_t pp_dot_fixed_ns             = 120;
    static constexpr int64_t pp_scan_ns_per_k32          = 26;
    static constexpr int64_t pp_copy_fixed_ns            = 610;
    static constexpr int64_t pp_copy_ps_per_byte         = 90;
    static constexpr int64_t pp_extra_stream_ps_per_byte = 12;
    static constexpr int64_t pp_startup_ns_per_stream    = 12000;
    static constexpr int64_t pp_burst_bytes              = 256 * bytes_per_kib;
};

struct q8_ime2_prefill_plan {
    static constexpr int64_t kernel_rows = 8;
    static constexpr int64_t panel_cols  = nb_cols;
    static constexpr int64_t unsplit_n   = 1;

    int64_t n_parts  = unsplit_n;
    int64_t tile_m   = 0;
    int64_t tile_n   = panel_cols;
    bool    direct_b = false;

    bool valid() const { return tile_m != 0; }
};

q8_ime2_prefill_plan plan_q8_ime2_prefill(int64_t m, int64_t n, int64_t k_blocks, int64_t nth, int64_t a_stride,
                                          int64_t b_stride, int64_t tcm) {
    using model = q8_ime2_cost_model;
    constexpr int64_t panel            = q8_ime2_prefill_plan::panel_cols;
    constexpr int64_t mr               = q8_ime2_prefill_plan::kernel_rows;
    constexpr int64_t growth           = 2;
    constexpr int64_t max_tile_m       = 64;
    constexpr int64_t direct_a_divisor = 2;
    constexpr int     direct_width     = 0;
    constexpr int     single_panel     = 1;
    constexpr int     double_panel     = 2;
    constexpr int     quad_panel       = 4;

    q8_ime2_prefill_plan plan;
    const bool           pow2_nth = nth >= 1 && nth <= 8 && (nth & (nth - 1)) == 0;
    if (!pow2_nth || tcm <= 0 || n <= 0 || k_blocks <= 0 || m <= 0 || m % (nth * mr) != 0) {
        return plan;
    }

    const int64_t panel_bytes = panel * b_stride;
    const int64_t rows        = m / nth;
    const int64_t panels      = div_up(n, panel);
    const int64_t calls       = (rows / mr) * panels;
    int64_t       best        = INT64_MAX;
    for (int64_t n_parts = q8_ime2_prefill_plan::unsplit_n; n_parts <= nth; n_parts *= growth) {
        const int64_t local_m = rows * n_parts;
        for (int64_t width : { direct_width, single_panel, double_panel, quad_panel }) {
            const bool    direct = width == direct_width;
            const int64_t tile_n = direct ? panel : width * panel;
            if (direct ? n_parts != q8_ime2_prefill_plan::unsplit_n : n % (tile_n * n_parts) != 0) {
                continue;
            }
            const int64_t b_bytes = width * panel_bytes;
            if (mr * a_stride + b_bytes > tcm) {
                continue;
            }
            const int64_t budget = direct ? tcm / direct_a_divisor : tcm - b_bytes;
            int64_t       tile_m = mr;
            while (tile_m < max_tile_m && local_m % (growth * tile_m) == 0 && growth * tile_m * a_stride <= budget) {
                tile_m *= growth;
            }
            const int64_t quant  = local_m * k_blocks * model::pp_quant_ns_per_k32;
            const int64_t sweeps = (local_m / tile_m) * (panels / n_parts);
            int64_t       cost;
            if (direct) {
                const int64_t dot = model::pp_direct_half_ns_per_k32 * k_blocks / model::half_ns_per_ns;
                cost              = quant + calls * (dot + model::pp_dot_fixed_ns) +
                       sweeps * model::pp_scan_ns_per_k32 * k_blocks;
            } else {
                const int64_t burst         = std::max(panel_bytes, model::pp_burst_bytes / n_parts);
                const int64_t excess        = std::max<int64_t>(0, b_bytes - burst);
                const int64_t extra_streams = n_parts - q8_ime2_prefill_plan::unsplit_n;
                const int64_t ps_per_byte   = model::pp_copy_ps_per_byte +
                                            model::pp_extra_stream_ps_per_byte * extra_streams;
                const int64_t copy = model::pp_copy_fixed_ns + b_bytes * ps_per_byte / model::ps_per_ns +
                                     excess / model::excess_bytes_per_ns;
                const int64_t startup = model::pp_startup_ns_per_stream * n_parts;
                const int64_t dot     = model::pp_tcm_ns_per_k32 * k_blocks + model::pp_dot_fixed_ns;
                cost                  = quant + calls * dot + startup + sweeps / width * copy;
            }
            if (cost < best) {
                best = cost;
                plan = { n_parts, tile_m, tile_n, direct };
            }
        }
    }
    return plan;
}

void run_q8_ime2_prefill(const spacemit_tile & tile, const mm_dims & d, const q8_ime2_prefill_plan & plan,
                         const float * feature, const uint8_t * w, float * out, bool reference) {
    const int64_t ith      = tile.ith;
    const int64_t nth      = tile.nth;
    uint8_t *     tcm      = static_cast<uint8_t *>(tile.tcm);
    if (ith == 0) {
        g_path_a.fetch_add(1, std::memory_order_relaxed);
    }
    const bool    direct_b = plan.direct_b;
    const int64_t n_parts  = plan.n_parts;
    const int64_t rows     = d.m / (nth / n_parts);
    const int64_t tile_m   = plan.tile_m;
    const int64_t tile_n   = plan.tile_n;
    const int64_t a_bytes  = tile_m * d.a_row_bytes;
    const int64_t b_bytes  = direct_b ? 0 : tile_n * d.b_row_bytes;
    uint8_t *     a        = tcm;
    uint8_t *     b        = a + a_bytes;
    const int64_t n0       = (ith % n_parts) * tile_n;
    const int64_t m0       = (ith / n_parts) * (direct_b ? tile_m : rows);
    const int64_t step     = direct_b ? nth : 1;
    for (int64_t offset = 0; offset < rows; offset += tile_m) {
        const int64_t m = m0 + offset * step;
        for (int64_t i = 0; i < tile_m; i += row_align) {
            spacemit_ime::q8_0_quantize_4rows_sym(feature + (m + i) * d.k, (size_t) d.k,
                                                  a + i * d.a_row_bytes, reference);
        }
        for (int64_t n = n0; n < d.n; n += n_parts * tile_n) {
            const int64_t   count = std::min(tile_n, d.n - n);
            const uint8_t * panel = w + n * d.b_row_bytes;
            if (!direct_b) {
                spacemit_ime::copy(b, panel, (size_t) b_bytes);
                panel = b;
            }
            for (int64_t i = 0; i < tile_m; i += q8_ime2_prefill_plan::kernel_rows) {
                spacemit_ime::q8_0_gemm_m8(a + i * d.a_row_bytes, panel, out + (m + i) * d.n + n,
                                           (size_t) count, (size_t) d.k_blocks, (size_t) d.n, reference);
            }
        }
    }
}

}  // namespace

bool spacemit_mul_mat_q8_prefill_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_MUL_MAT || op->src[2] != nullptr || op->src[3] != nullptr) {
        return false;
    }
    if (mm_setting_from_env() != mm_setting::fit_staged) {
        return false;
    }
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    if (w == nullptr || x == nullptr || w->view_src != nullptr || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_is_contiguous(op) ||
        x->ne[0] != w->ne[0] || op->ne[0] != w->ne[1] || op->ne[1] != x->ne[1] || op->ne[2] != x->ne[2] ||
        op->ne[3] != x->ne[3]) {
        return false;
    }
    const ggml_prec p1 = ggml_prec_get_src(op, 1);
    if (p1 != GGML_PREC_UNDEFINED && p1 < GGML_PREC_Q8) {
        return false;
    }
    const spacemit_layout layout = spacemit_weight_layout(w);
    if (layout != spacemit_layout::q8_0_32x32 && layout != spacemit_layout::q4_1_q8_0_32x32 &&
        layout != spacemit_layout::q6_k_q8_0_32x32 && layout != spacemit_layout::q5_0_q8_0_32x32 &&
        layout != spacemit_layout::f32_q8_0_32x32) {
        return false;
    }
#if defined(GGML_FLAGOS_SPACEMIT_SPERT)
    const int64_t tcm_est = 384 * 1024;
#else
    const char *  tv      = std::getenv("FLAGOS_SPACEMIT_TEST_TCM");
    const int64_t tcm_est = tv != nullptr ? (int64_t) std::max(0LL, std::atoll(tv)) : 0;
#endif
    if (tcm_est <= 0) {
        return false;
    }
    const mm_dims d = mm_dims_of(op);
    return plan_q8_ime2_prefill(d.m, d.n, d.k_blocks, 8, d.a_row_bytes, d.b_row_bytes, tcm_est).valid();
}

bool spacemit_mul_mat_q8_prefill(spacemit_tile * tile_p, ggml_tensor * node) {
    const spacemit_tile & tile      = *tile_p;
    const mm_dims         d         = mm_dims_of(node);
    const bool            reference = mm_use_reference();
    if (mm_setting_from_env() == mm_setting::fit_staged && d.f == &k_q8_0_32x32 && tile.tcm != nullptr) {
        const q8_ime2_prefill_plan plan =
            plan_q8_ime2_prefill(d.m, d.n, d.k_blocks, tile.nth, d.a_row_bytes, d.b_row_bytes, (int64_t) tile.tcm_size);
        if (plan.valid()) {
            run_q8_ime2_prefill(tile, d, plan, static_cast<const float *>(node->src[1]->data),
                                static_cast<const uint8_t *>(node->src[0]->data),
                                static_cast<float *>(node->data), reference);
            return true;
        }
    }
    // Safe fallback if runtime tile count or TCM capacity differs from plan-time estimate.
    if (!spacemit_mul_mat_quantize(tile_p, node)) {
        return false;
    }
    if (tile_p->sync != nullptr && !spacemit_tile_sync(*tile_p)) {
        return false;
    }
    return spacemit_mul_mat_gemm(tile_p, node);
}

bool spacemit_mul_mat_int8_plugin_supported(const ggml_tensor * op) {
    if (op == nullptr || op->src[0] == nullptr) {
        return false;
    }
    const spacemit_layout layout = spacemit_weight_layout(op->src[0]);
    return layout != spacemit_layout::q6_k_compact_32x256 && layout != spacemit_layout::bf16_32x8;
}

size_t spacemit_mul_mat_workspace(const ggml_tensor * node, uint32_t n_tiles) {
    (void) n_tiles;
    const mm_dims d = mm_dims_of(node);
    return GGML_PAD((size_t) (d.m * d.a_row_bytes), 64);
}

void spacemit_mm_paths_take(uint64_t * path_a, uint64_t * path_b, uint64_t * path_c) {
    *path_a = g_path_a.exchange(0);
    *path_b = g_path_b.exchange(0);
    *path_c = g_path_c.exchange(0);
}

void spacemit_mm_tail_take(uint64_t * rows, uint64_t * calls, uint32_t n_tiles) {
    for (uint32_t i = 0; i < SPACEMIT_MAX_TILES; i++) {
        const uint64_t v = g_tail_rows[i].exchange(0);
        const uint64_t c = g_tail_calls[i].exchange(0);
        if (i < n_tiles) {
            rows[i]  = v;
            calls[i] = c;
        }
    }
}

// step 1: quantize the activations into the workspace. One row: the tiles split its K blocks. Several rows: the tiles
// split blocks of 4 rows; full blocks are stored interleaved for the 4-row kernel, the last partial block row by row.
bool spacemit_mul_mat_quantize(spacemit_tile * tile_p, ggml_tensor * node) {
    const spacemit_tile & tile = *tile_p;
    const mm_dims d         = mm_dims_of(node);
    const bool    reference = mm_use_reference();
    const float * x         = static_cast<const float *>(node->src[1]->data);
    uint8_t *     qa        = static_cast<uint8_t *>(tile.workspace);

    if (d.m == 1) {
        const int64_t blk_bytes = (int64_t) d.f->act_1row_bytes(d.f->k_block);
        const int64_t per_tile  = div_up(d.k_blocks, tile.nth);
        const int64_t b0        = tile.ith * per_tile;
        const int64_t b1        = std::min(b0 + per_tile, d.k_blocks);
        if (b0 < b1) {
            d.f->quantize_row(x + b0 * d.f->k_block, (b1 - b0) * d.f->k_block, qa + b0 * blk_bytes, reference);
        }
        return true;
    }

    // Fused TCM quantization (Exp E): when dense Q8_0 prefill takes plan_q8_ime2_prefill in step 2, each tile
    // quantizes its private M-tile directly from FP32 into TCM, avoiding DRAM workspace writes and reads.
    if (mm_setting_from_env() == mm_setting::fit_staged && d.f == &k_q8_0_32x32 && tile.tcm != nullptr &&
        plan_q8_ime2_prefill(d.m, d.n, d.k_blocks, tile.nth, d.a_row_bytes, d.b_row_bytes, (int64_t) tile.tcm_size)
            .valid()) {
        return true;
    }

    const int64_t row_blocks = div_up(d.m, row_align);
    const int64_t per_tile   = div_up(row_blocks, tile.nth);
    const int64_t rb_end     = std::min((tile.ith + 1) * per_tile, row_blocks);
    for (int64_t rb = tile.ith * per_tile; rb < rb_end; rb++) {
        const int64_t r0   = rb * row_align;
        const int64_t rows = std::min(row_align, d.m - r0);
        if (rows == row_align) {
            d.f->quantize_4rows(x + r0 * d.k, d.k, qa + r0 * d.a_row_bytes, reference);
        } else {
            for (int64_t r = r0; r < r0 + rows; r++) {
                d.f->quantize_row(x + r * d.k, d.k, qa + r * d.a_row_bytes, reference);
            }
        }
    }
    return true;
}

// step 2: multiply. The path depends only on the shape and the TCM size, which all tiles agree on.
bool spacemit_mul_mat_gemm(spacemit_tile * tile_p, ggml_tensor * node) {
    const spacemit_tile & tile = *tile_p;
    const mm_dims   d         = mm_dims_of(node);
    const bool      reference = mm_use_reference();
    const uint8_t * qa        = static_cast<const uint8_t *>(tile.workspace);
    const uint8_t * w         = static_cast<const uint8_t *>(node->src[0]->data);
    float *         out       = static_cast<float *>(node->data);
    uint8_t *       tcm       = static_cast<uint8_t *>(tile.tcm);
    const int64_t   ith       = tile.ith;
    const int64_t   nth       = tile.nth;

    // one row (generation): the quantized row in TCM, the weights staged through TCM (gemv above)
    if (d.m == 1 && tcm != nullptr && (size_t) d.a_1row_bytes <= tile.tcm_size) {
        spacemit_ime::copy(tcm, qa, d.a_1row_bytes);
        return gemv(tile, w, out, d, reference);
    }

    const bool fit = mm_setting_from_env() == mm_setting::fit_staged;
    // Dense Q8_0 prefill cost-model tiling (Exp D): tile M up to 64 rows in TCM and either stage 1x/2x/4x N32
    // weight panels into remaining TCM or stream N32 panels directly while sharing L2/L3 across cores.
    if (fit && d.f == &k_q8_0_32x32 && tcm != nullptr) {
        const q8_ime2_prefill_plan plan =
            plan_q8_ime2_prefill(d.m, d.n, d.k_blocks, nth, d.a_row_bytes, d.b_row_bytes, (int64_t) tile.tcm_size);
        if (plan.valid()) {
            if (ith == 0) {
                g_path_a.fetch_add(1, std::memory_order_relaxed);
            }
            const bool    direct_b = plan.direct_b;
            const int64_t n_parts  = plan.n_parts;
            const int64_t rows     = d.m / (nth / n_parts);
            const int64_t tile_m   = plan.tile_m;
            const int64_t tile_n   = plan.tile_n;
            const int64_t a_bytes  = tile_m * d.a_row_bytes;
            const int64_t b_bytes  = direct_b ? 0 : tile_n * d.b_row_bytes;
            uint8_t *     a        = tcm;
            uint8_t *     b        = a + a_bytes;
            const int64_t n0       = (ith % n_parts) * tile_n;
            const int64_t m0       = (ith / n_parts) * (direct_b ? tile_m : rows);
            const int64_t step     = direct_b ? nth : 1;
            const float * feature  = static_cast<const float *>(node->src[1]->data);
            for (int64_t offset = 0; offset < rows; offset += tile_m) {
                const int64_t m = m0 + offset * step;
                for (int64_t i = 0; i < tile_m; i += row_align) {
                    spacemit_ime::q8_0_quantize_4rows_sym(feature + (m + i) * d.k, (size_t) d.k,
                                                          a + i * d.a_row_bytes, reference);
                }
                for (int64_t n = n0; n < d.n; n += n_parts * tile_n) {
                    const int64_t   count = std::min(tile_n, d.n - n);
                    const uint8_t * panel = w + n * d.b_row_bytes;
                    if (!direct_b) {
                        spacemit_ime::copy(b, panel, (size_t) b_bytes);
                        panel = b;
                    }
                    for (int64_t i = 0; i < tile_m; i += q8_ime2_prefill_plan::kernel_rows) {
                        spacemit_ime::q8_0_gemm_m8(a + i * d.a_row_bytes, panel, out + (m + i) * d.n + n,
                                                   (size_t) count, (size_t) d.k_blocks, (size_t) d.n, reference);
                    }
                }
            }
            return true;
        }
    }

    // ime.cpp's split: blocks of rows when there are enough for every tile, otherwise columns
    const int64_t m_stride     = d.n / d.m > 64 ? d.m : 16;
    const int64_t m_blocks     = div_up(d.m, m_stride);
    const int64_t max_n_stride = div_up(d.n * m_blocks, nth);
    int64_t       n_stride     = d.n;
    if (max_n_stride < d.n) {
        n_stride = std::min(n_stride, div_up(max_n_stride, nb_cols) * nb_cols);
    }

    // path A (batches with 4 rows for every tile): each tile stages 4 quantized rows in TCM and streams all weights
    // past them, the groups of 4 dealt round-robin to the tiles, the last m % 4 rows one per idle tile, a tile's in
    // one call (path_a_tail_tile). By default whenever every tile gets 4 rows, unless path B holds the activations in
    // TCM; with split only where ime.cpp's split gives every tile all columns
    const bool fit_b  = fit && tcm != nullptr && slabs_hold_activations(d, tile.tcm_size);
    const bool rows_a = fit && !fit_b && d.m >= row_align * nth;
    if (!fit_b && (n_stride == d.n || rows_a) && tcm != nullptr &&
        (size_t) (row_align * d.a_row_bytes) <= tile.tcm_size) {
        if (ith == 0) {
            g_path_a.fetch_add(1, std::memory_order_relaxed);
        }
        const auto multiply = [&](int64_t m0, int64_t rows) {
            spacemit_ime::copy(tcm, qa + m0 * d.a_row_bytes, rows * d.a_row_bytes);
            for (int64_t n0 = 0; n0 < d.n; n0 += nb_cols) {
                gemm_rows(tcm, w + n0 * d.b_row_bytes, out + m0 * d.n + n0, rows, std::min(d.n - n0, nb_cols), d,
                          reference);
            }
        };
        const int64_t m4 = d.m - d.m % row_align;  // the rows in groups of 4
        const int64_t r  = d.m - m4;               // the rows left over
        const int64_t g  = m4 / row_align % nth;   // the tile after the last group
        // Dense Q8_0 8-row staging (Exp B): stage two contiguous 4-row packs in TCM so each weight slab is
        // streamed once per 8 rows instead of once per 4 rows, while preserving exact M4 compute and tails.
        const bool stage_m8 = fit && d.f == &k_q8_0_32x32 && d.m >= 2 * row_align * nth &&
                              (size_t) (2 * row_align * d.a_row_bytes) <= tile.tcm_size;
        if (stage_m8) {
            const int64_t group8 = 2 * row_align;
            const int64_t m8     = d.m - d.m % group8;
            for (int64_t m0 = ith * group8; m0 < m8; m0 += group8 * nth) {
                multiply(m0, group8);
            }
            if (m4 > m8 && ith == (m8 / group8) % nth) {
                multiply(m8, row_align);
            }
        } else {
            for (int64_t m0 = ith * row_align; m0 < m4; m0 += row_align * nth) {
                multiply(m0, row_align);
            }
        }
        // the leftover rows in runs of the same tile, each run in one call (with the rule above, one run per tile)
        for (int64_t j = 0; j < r;) {
            const int64_t t     = path_a_tail_tile(j, r, g, nth);
            int64_t       count = 1;
            while (j + count < r && path_a_tail_tile(j + count, r, g, nth) == t) {
                count++;
            }
            if (t == ith) {
                multiply(m4 + j, count);
                g_tail_rows[ith].fetch_add(count, std::memory_order_relaxed);
                g_tail_calls[ith].fetch_add(1, std::memory_order_relaxed);
            }
            j += count;
        }
        return true;
    }

    // path B (gemm_slabs): by default where TCM holds the activations next to a 32-column slab
    if (fit_b) {
        if (ith == 0) {
            g_path_b.fetch_add(1, std::memory_order_relaxed);
        }
        gemm_slabs(tile, qa, w, out, d, reference);
        return true;
    }

    // path C: (rows, columns) tasks straight from DRAM, ime.cpp's choice only without TCM. By default below 32 rows
    // when TCM cannot hold the activations next to a slab, and without TCM; with split (test-only) it stands in for
    // path B, as it did by default from M2b, which deferred path B, to 2026-10-25 (plan.md, M2b design and its review
    // of 2026-10-21)
    if (ith == 0) {
        g_path_c.fetch_add(1, std::memory_order_relaxed);
    }
    const int64_t tasks_m = div_up(d.m, m_stride);
    const int64_t tasks   = tasks_m * div_up(d.n, n_stride);
    const int64_t per     = div_up(tasks, nth);
    const int64_t t_end   = std::min((ith + 1) * per, tasks);
    for (int64_t t = ith * per; t < t_end; t++) {
        const int64_t m0    = (t % tasks_m) * m_stride;
        const int64_t rows  = std::min(d.m - m0, m_stride);
        const int64_t n0    = (t / tasks_m) * n_stride;
        const int64_t cols  = std::min(d.n - n0, n_stride);
        const int64_t n_blk = rows == 1 ? cols : nb_cols;
        for (int64_t ni = 0; ni < cols; ni += n_blk) {
            gemm_rows(qa + m0 * d.a_row_bytes, w + (n0 + ni) * d.b_row_bytes, out + m0 * d.n + n0 + ni, rows,
                      std::min(cols - ni, n_blk), d, reference);
        }
    }
    return true;
}

bool spacemit_mul_mat_q6_compact_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_MUL_MAT || op->src[2] != nullptr || op->src[3] != nullptr) {
        return false;
    }
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    if (w == nullptr || x == nullptr || w->view_src != nullptr || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    if (spacemit_weight_layout(w) != spacemit_layout::q6_k_compact_32x256) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_is_contiguous(op)) {
        return false;
    }
    // Activations are quantized to int8 (38B/32w) and accumulated in F32.
    const ggml_prec p1 = ggml_prec_get_src(op, 1);
    return p1 == GGML_PREC_UNDEFINED || p1 >= GGML_PREC_Q8;
}

size_t spacemit_mul_mat_q6_compact_workspace(const ggml_tensor * node, uint32_t n_tiles) {
    (void) n_tiles;
    const ggml_tensor * x         = node->src[1];
    const size_t        rows      = (size_t) (x->ne[1] * x->ne[2] * x->ne[3]);
    const size_t        row_bytes = spacemit_ime::i8_act_row_bytes((size_t) x->ne[0]);
    return GGML_PAD(rows * row_bytes, 128);
}

// 1-step generalized q6_compact matmul (ported from mtmd-backend ime.cpp:2592-2680): parallel 1-row i8 activation
// quantization -> intra-step tile->sync() -> TCM activation + paired TCM weight staging -> q6_compact_dot_tile.
bool spacemit_mul_mat_q6_compact(spacemit_tile * tile_p, ggml_tensor * node) {
    const ggml_tensor * w          = node->src[0];
    const ggml_tensor * x          = node->src[1];
    const bool          reference  = mm_use_reference();
    const size_t        k          = (size_t) x->ne[0];
    const size_t        n          = (size_t) w->ne[1];
    const size_t        rows       = (size_t) (x->ne[1] * x->ne[2] * x->ne[3]);
    const size_t        blocks     = k / spacemit_ime::i8_k_block;
    const size_t        k256       = k / spacemit_ime::q6_compact_k_block;
    const size_t        row_bytes  = spacemit_ime::i8_act_row_bytes(k);
    const size_t        tile_bytes = k256 * spacemit_ime::q6_compact_tile_bytes;
    const size_t        a_bytes    = rows * row_bytes;
    const size_t        a_padded   = GGML_PAD(a_bytes, 128);
    const float *       src_x      = static_cast<const float *>(x->data);
    const uint8_t *     weights    = static_cast<const uint8_t *>(w->data);
    float *             out        = static_cast<float *>(node->data);
    uint8_t *           a          = static_cast<uint8_t *>(tile_p->workspace);

    const auto quantize_range = [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end;) {
            const size_t row   = i / blocks;
            const size_t blk   = i % blocks;
            const size_t count = std::min(blocks - blk, end - i);
            spacemit_ime::i8_quantize_row(src_x + row * k + blk * 32, count * 32,
                                          a + i * spacemit_ime::q8_blk_size(32, true), reference);
            i += count;
        }
    };

    const size_t total_blocks = rows * blocks;
    if (tile_p->sync != nullptr) {
        const size_t begin = total_blocks * tile_p->ith / tile_p->nth;
        const size_t end   = total_blocks * (tile_p->ith + 1) / tile_p->nth;
        quantize_range(begin, end);
        if (!spacemit_tile_sync(*tile_p)) {
            return false;
        }
    } else if (tile_p->ith == 0) {
        // Serial host test mode (FLAGOS_SPACEMIT_TEST_THREADS=0) or 1-tile direct call: quantize once on tile 0.
        quantize_range(0, total_blocks);
    }

    const spacemit_tile & tile       = *tile_p;
    const size_t          n_tiles    = div_up(n, spacemit_ime::row_tile);
    const size_t          ith        = tile.ith;
    const size_t          nth        = tile.nth;

    const auto emit_tile = [&](size_t t, const uint8_t * b) {
        const size_t col0 = t * spacemit_ime::row_tile;
        const size_t cols = std::min<size_t>(spacemit_ime::row_tile, n - col0);
        if (cols == spacemit_ime::row_tile) {
            for (size_t row = 0; row < rows; ++row) {
                spacemit_ime::q6_compact_dot_tile(a + row * row_bytes, b, out + row * n + col0, k256, reference);
            }
        } else {
            float tmp[spacemit_ime::row_tile];
            for (size_t row = 0; row < rows; ++row) {
                spacemit_ime::q6_compact_dot_tile(a + row * row_bytes, b, tmp, k256, reference);
                std::memcpy(out + row * n + col0, tmp, cols * sizeof(float));
            }
        }
    };

    // Decide pair-wait participation from the launch-wide raw tcm_size (identical across all tiles), not from
    // per-tile post-alignment usable bytes, so paired tiles never diverge on spacemit_pair_wait() counts.
    if (tile.tcm == nullptr || tile.tcm_size < tile_bytes) {
        for (size_t t = ith; t < n_tiles; t += nth) {
            emit_tile(t, weights + t * tile_bytes);
        }
        return true;
    }

    uint8_t * stage      = static_cast<uint8_t *>(tile.tcm);
    size_t    stage_size = tile.tcm_size;
    const size_t padding = (128u - (reinterpret_cast<uintptr_t>(stage) % 128u)) % 128u;
    if (padding <= stage_size) {
        stage += padding;
        stage_size -= padding;
    } else {
        stage_size = 0;
    }

    const bool stage_weights = tile_bytes <= stage_size;
    if (stage_weights && a_padded <= stage_size - tile_bytes) {
        spacemit_ime::copy(stage, a, a_bytes);
        a = stage;
        stage += a_padded;
        stage_size -= a_padded;
    }

    // Paired TCM weight staging: even and odd tiles of each pair alternate memcpy1d and q6_compact_dot_tile.
    // A tile whose aligned TCM cannot fit a panel still participates in every pair wait and reads weights directly.
    const size_t first   = ith & ~size_t{ 1 };
    const size_t rounds  = first < n_tiles ? div_up(n_tiles - first, nth) : 0;
    const bool   even    = (ith % 2) == 0;
    const bool   partner = (ith ^ 1u) < nth;
    const auto   wait    = [&] { return !partner || spacemit_pair_wait(tile); };
    if (rounds == 0) {
        return true;
    }
    const auto copy_tile = [&](size_t t) {
        if (stage_weights && t < n_tiles) {
            spacemit_ime::copy(stage, weights + t * tile_bytes, tile_bytes);
        }
    };
    const auto dot_tile = [&](size_t t) {
        if (t < n_tiles) {
            emit_tile(t, stage_weights ? stage : (weights + t * tile_bytes));
        }
    };

    size_t t = ith;
    if (even) {
        copy_tile(t);
    }
    if (!wait()) {
        return false;
    }
    if (!even) {
        copy_tile(t);
    }
    for (size_t r = 0; r < rounds; ++r, t += nth) {
        if (!even && !wait()) {
            return false;
        }
        dot_tile(t);
        if (even && !wait()) {
            return false;
        }
        copy_tile(t + nth);
    }
    return true;
}
