#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>

// how a tensor is stored in the provider's buffer (plan.md §2.3)
enum class spacemit_layout {
    plain,            // ggml's own layout
    q4_0_32x256,      // IME layout for Q4_0 matmul weights (lossless, same size)
    q4_1_q8_0_32x32,  // Q4_1 matmul weights requantized to Q8_0 in the q8_0 32x32 layout, as Q6_K (34 bytes per 32
                      // weights, not 20; reads are approximate; fusion-and-splitting.md §7.3, 2026-10-23: the in-tree
                      // route's integer zero point cost Llama-3.2-1B +5.5% perplexity)
    q8_0_32x32,       // IME layout for Q8_0 matmul weights (lossless, same size)
    q6_k_q8_0_32x32,  // Q6_K matmul weights requantized to Q8_0 in the q8_0 32x32 layout (needs more than ggml_nbytes:
                      // 34 bytes per 32 weights, not 26.25; reads are approximate)
    q5_0_q8_0_32x32,  // Q5_0 matmul weights as Q8_0 in the q8_0 32x32 layout, exactly (d (q - 16) is Q8_0's d qs with
                      // qs = q - 16); 34 bytes per 32 weights, not 22; reads restore the GGUF bytes
    q4_1_min_32x256,  // Q4_1 weights (3-D MUL_MAT_ID experts, and 2-D MUL_MAT weights with K % 256 == 0 unless
                      // FLAGOS_SPACEMIT_DENSE_Q4_1=q8): each 32-row tile in the q4_0 32x256 form (Q4_1's d and
                      // nibbles), then the tile's fp16 minimums; d q + m = d (q - 8) + (m + 8 d) for INT8, or exact
                      // fp16(d * q + m) for FP16 prefill (lossless, same size; reads restore the GGUF bytes)
    q4_0s_32x256,     // 3-D Q4_0 MUL_MAT_ID weights (unless FLAGOS_SPACEMIT_EXPERT_Q4_0=plain): the q4_0 32x256 bytes
                      // with every nibble byte ^ 0x88, signed nibbles q - 8 for SpacemiT's fork's kernels (lossless,
                      // same size; reads restore the GGUF bytes)
    f32_q8_0_32x32,   // the F32 MoE router weight (unless FLAGOS_SPACEMIT_ROUTER=f32), quantized to Q8_0 by ggml's
                      // quantizer at load and stored in the q8_0 32x32 layout, as SpacemiT's fork does (lossy; reads
                      // give the stored values d x qs as floats). The allocation stays ggml_nbytes; the packed bytes
                      // use the first 34/128 of it
    q6_k_compact_32x256,  // generalized 2-D Q6_K compact N32/K256 layout (6784 bytes per 32x256 tile = 212 B/row/256w,
                          // lossless both ways; selected under FLAGOS_SPACEMIT_Q6_COMPACT=auto for LM-head / large-N
                          // weights or =all for all 2-D Q6_K weights)
    q4_k_q41_32x32,       // Q4_K weights in mtmd-backend's 608-byte Q41Block<32, 32, 2> layout (19 bytes per row per
                          // 32 weights vs. 18 raw Q4_K; lossy scale/zp folding; 2-D MUL_MAT and 3-D MUL_MAT_ID unless
                          // FLAGOS_SPACEMIT_DENSE_Q4_K=off)
    q5_k_q51_32x32,       // Q5_K weights in mtmd-backend's 736-byte nrow_block_q5_1<32> layout (23 bytes per row per
                          // 32 weights vs. 22 raw Q5_K; lossy integer zero point; 2-D MUL_MAT and 3-D MUL_MAT_ID)
    q4_k_native_32x256,   // lossless 4736-byte N32/K256 Q4_K layout (148 B/row/256w; exact unpack; default for 3-D
                          // ne[2] > 1 Q4_K experts unless FLAGOS_SPACEMIT_Q4_K_LAYOUT=q41)
    bf16_32x8,            // 2-D BF16 weights with ne[0] % 8 == 0 and ne[1] >= 32: lossless [N_pad/32] panels of
                          // [K/8][32][8] uint16_t + 128 B static-scale trailer (4 B/row; trailing rows zero-filled)
};

// decided from the tensor's type, shape and name alone, never from how the buffer is used: test-backend-ops places
// weights in ordinary buffers. supports_op, the buffer functions and the kernels all ask this one function.
// A 3-D tensor (MUL_MAT_ID's experts) takes the layout of its type under the same rule, its ggml_nrows rows stored as
// one 2-D weight's are, so each expert's rows start at a 32-row group; a 3-D Q4_1 tensor takes the q4_1 min layout
// (2-D Q4_1 takes q4_1_min_32x256 when ne[0] % 256 == 0 unless FLAGOS_SPACEMIT_DENSE_Q4_1=q8, else q4_1_q8_0_32x32);
// a 3-D Q4_0 tensor
// takes the q4_0s layout unless FLAGOS_SPACEMIT_EXPERT_Q4_0=plain (2-D Q4_0 keeps q4_0 32x256). An F32 tensor has a
// layout only as the router, unless FLAGOS_SPACEMIT_ROUTER=f32: 2-D, ne[0] % 32 == 0, named *ffn_gate_inp*.weight
// without shexp (the MoE router weight) takes f32_q8_0_32x32. A 4-D tensor never has a layout.
// A view is stored the way its view_src is; it never has a layout of its own. llama.cpp's cache tensors (named
// cache_k_, cache_v_, cache_r_ and cache_s_ before allocation) always keep ggml's layout, whatever their type and shape,
// as they are written row by row (SET_ROWS, CPY, the context shift's ROPE).
spacemit_layout spacemit_weight_layout(const ggml_tensor * t);

// the layout of the storage behind t: a view answers for its source
spacemit_layout spacemit_storage_layout(const ggml_tensor * t);

// bytes the tensor takes in the provider's buffer (the buffer type's get_alloc_size): ggml_nbytes, except for the
// layouts stored as Q8_0 (Q4_1, Q6_K requantized; Q5_0 exactly), which need more. The q4_1 min layout takes exactly
// Q4_1's 20 bytes per 32 weights; the F32 router in Q8_0 keeps ggml_nbytes (more than it uses)
size_t spacemit_weight_alloc_size(const ggml_tensor * t);

// read and write [offset, offset + size) of a tensor in the provider's buffer in ggml's layout, converting repacked
// tensors. Whole-tensor writes repack directly; partial access goes through a temporary copy of the whole tensor.
// The layouts requantized to Q8_0 read back as the nearest Q4_1 or Q6_K (approximate), the F32 router as the stored
// Q8_0 values, and accept only whole-tensor writes and fills (plan.md, M2c.2 design).
void spacemit_tensor_write(ggml_tensor * t, const void * data, size_t offset, size_t size);
void spacemit_tensor_read(const ggml_tensor * t, void * data, size_t offset, size_t size);
void spacemit_tensor_fill(ggml_tensor * t, uint8_t value, size_t offset, size_t size);

// FLAGOS_SPACEMIT_EXPERT_Q4_0 as parsed: 1 m8 (unset, empty or m8, the default: a 3-D Q4_0 weight in the q4_0s layout,
// MUL_MAT_ID with the fork's kernels on an expert's rows in groups of 8, then one of 4 and single rows), 0 plain (q4_0
// 32x256 and the kernels before it, the fallback). Read at registration too, so a bad value's warning shows
uint32_t spacemit_expert_q4_0();

// FLAGOS_SPACEMIT_ROUTER as parsed: 1 q8 (unset, empty or q8, the default: the F32 router weight in the
// f32_q8_0_32x32 layout, run by the 8-bit matmul steps), 0 f32 (the plain path, run by mul_mat.f32, the way back). Read
// at registration too, so a bad value's warning shows
uint32_t spacemit_router_q8();

// FLAGOS_SPACEMIT_DENSE_Q4_1 as parsed (2-D Q4_1 weights with K % 256 == 0):
// f16, unset or empty (default): q4_1_min_32x256 layout, FP16 path from 16 rows;
// f16:<rows> (1 to 4096): q4_1_min_32x256 layout, FP16 path from that many rows;
// int8: q4_1_min_32x256 layout, INT8 path at every row count;
// q8: legacy q4_1_q8_0_32x32 layout (INT8 at every row count).
// Read at registration too, so a bad value's warning shows.
bool     spacemit_dense_q4_1_use_min();
uint32_t spacemit_dense_q4_1_f16_threshold();

// FLAGOS_SPACEMIT_Q6_COMPACT as parsed: 0 off (legacy q6_k_q8_0_32x32), 1 auto (unset/empty/auto, default: 2-D Q6_K
// LM-head or N >= 32768 weights take lossless q6_k_compact_32x256), 2 all (all 2-D Q6_K weights take q6_k_compact).
uint32_t spacemit_q6_compact_mode();

// FLAGOS_SPACEMIT_DENSE_Q4_K as parsed:
// f16, unset or empty (default): q4_k_q41_32x32 layout, FP16 path from 16 rows;
// f16:<rows> (1 to 4096): q4_k_q41_32x32 layout, FP16 path from that many rows;
// int8: q4_k_q41_32x32 layout, INT8 path at every row count;
// off: plain layout (leaves Q4_K on CPU).
bool     spacemit_dense_q4_k_enabled();
uint32_t spacemit_dense_q4_k_f16_threshold();

// test-only: the repacks since the last call that ran on several threads (on either route), and the most ranges one of
// them used. flagos-check-spacemit checks the repack's ranges by it
void spacemit_repack_take(uint64_t * threaded, uint64_t * max_ranges);
// test-only: with spine-runtime (the X100 route) since the last call, the weights repacked through an admitted launch,
// those that fell back to the calling thread (no cores, no stream, launch refused), and the ranges run again on the
// calling thread
void spacemit_repack_x100_take(uint64_t * through_stream, uint64_t * not_through, uint64_t * reran);
