#include "flagos-spacemit-ops.h"

#include "core/flagos-core-backend.h"     // flagos_core_buffer_usable
#include "flagos-spacemit-diagnostics.h"  // spacemit_op_disabled (GGML_FLAGOS_DISABLE_OPS)

#include "ggml-impl.h"

#include <atomic>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

// The core's contract table (plan.md "S1 step 2 spec"): per contract the ggml op, the structural check (operand types,
// shapes, modes and placement, the layout rule through the plugin's tensor_layout) and the step names in order. Every
// name is bound once, at load, to the plugin's kernel entry (spacemit_ops_bind), so this file calls no kernel code and
// includes no kernel header; the kernels' own shape facts are their entries' `supports`.

// an operand is usable when it is not allocated yet (placement time), or lives in our buffer or in host memory
static bool spacemit_buffer_usable(const ggml_tensor * t, ggml_backend_buffer_type_t own_buft) {
    return flagos_core_buffer_usable(t, own_buft, /*accepts_host_buffers=*/true);
}

// F32 with contiguous elements in each row; rows may have any stride
static bool spacemit_f32_rows(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float);
}

// F32 or F16 with contiguous elements in each row; rows may have any stride
static bool spacemit_f32_f16_rows(const ggml_tensor * t) {
    return (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16) && t->nb[0] == ggml_type_size(t->type);
}

// ADD, MUL: src1 repeats over src0 in every dimension, as in ggml-cpu's binary-ops.cpp
static bool spacemit_binary_f32_supported(const ggml_tensor * op, const spacemit_plugin_v1 *,
                                          ggml_backend_buffer_type_t) {
    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];
    return spacemit_f32_rows(op) && spacemit_f32_rows(a) && b->type == GGML_TYPE_F32 && ggml_can_repeat(b, a) &&
           ggml_are_same_shape(a, op);
}

// RMS_NORM: any eps >= 0 (ggml-cpu asserts the same)
static bool spacemit_rms_norm_f32_supported(const ggml_tensor * op, const spacemit_plugin_v1 *,
                                            ggml_backend_buffer_type_t) {
    float eps;
    std::memcpy(&eps, op->op_params, sizeof(float));
    return spacemit_f32_rows(op) && spacemit_f32_rows(op->src[0]) && ggml_are_same_shape(op->src[0], op) && eps >= 0.0f;
}

// ROPE (forward): F32 or F16 rows into rows of the same type (F16: the context shift's ROPE in place on the KV cache,
// src/llama-kv-cache.cpp:1878-1883); modes NORMAL and NEOX; I32 positions, one per token; optional F32 frequency
// factors; the channels past n_dims are copied in pairs, so ne0 is even. IMROPE (Qwen3.5, ggml_rope_multi): four
// positions per token, sections >= 0 with one of the first three > 0 and their sum at most ne0 (ggml-cpu's asserts).
// No offset (op_params 15, ggml_rope_set_offset): the kernels rotate from channel 0
static bool spacemit_rope_supported(const ggml_tensor * op, const spacemit_plugin_v1 *, ggml_backend_buffer_type_t) {
    const ggml_tensor * src0   = op->src[0];
    const ggml_tensor * pos    = op->src[1];
    const ggml_tensor * ff     = op->src[2];
    const int           n_dims = ggml_get_op_params_i32(op, 1);
    const int           mode   = ggml_get_op_params_i32(op, 2);
    const bool          imrope = mode == GGML_ROPE_TYPE_IMROPE;
    bool                sections_ok = !imrope;
    if (imrope) {
        const int32_t * s = (const int32_t *) op->op_params + 11;
        sections_ok       = s[0] >= 0 && s[1] >= 0 && s[2] >= 0 && s[3] >= 0 && (s[0] > 0 || s[1] > 0 || s[2] > 0) &&
                      (int64_t) s[0] + s[1] + s[2] + s[3] <= src0->ne[0];
    }
    return ggml_get_op_params_i32(op, 15) == 0 && spacemit_f32_f16_rows(op) && spacemit_f32_f16_rows(src0) &&
           op->type == src0->type && ggml_are_same_shape(src0, op) &&
           (mode == GGML_ROPE_TYPE_NORMAL || mode == GGML_ROPE_TYPE_NEOX || imrope) && sections_ok && n_dims > 0 &&
           n_dims % 2 == 0 && n_dims <= src0->ne[0] && src0->ne[0] % 2 == 0 && pos->type == GGML_TYPE_I32 &&
           ggml_is_contiguous(pos) && pos->ne[0] >= (imrope ? 4 : 1) * src0->ne[2] &&
           (ff == nullptr || (ff->type == GGML_TYPE_F32 && ggml_is_contiguous(ff) && ff->ne[0] >= n_dims / 2));
}

// the KV cache's types besides F32 and F16 (-ctk, -ctv) that the provider writes from F32 rows, with ggml's reference
// quantizers (from_float_ref): whole blocks, ggml's layout
static bool spacemit_cache_block_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_BF16:
            return true;
        default:
            return false;
    }
}

// SET_ROWS (the KV cache writes, src/llama-kv-cache.cpp:1333, :1368): F32 or F16 rows into F32 or F16 rows, or F32 rows
// into rows of a block type above in whole blocks (an F16 source there stays unclaimed); I64 or I32 indices; never
// into a tensor in an IME layout (op is a view of the destination; the layout rule resolves its view_src)
static bool spacemit_set_rows_supported(const ggml_tensor * op, const spacemit_plugin_v1 * table,
                                        ggml_backend_buffer_type_t) {
    const ggml_tensor * src = op->src[0];
    const ggml_tensor * idx = op->src[1];
    if (op->ne[0] != src->ne[0] || (idx->type != GGML_TYPE_I64 && idx->type != GGML_TYPE_I32) ||
        table->tensor_layout(op) != 0) {
        return false;
    }
    if (spacemit_f32_f16_rows(op)) {
        return spacemit_f32_f16_rows(src);
    }
    return spacemit_cache_block_type(op->type) && spacemit_f32_rows(src) && op->nb[0] == ggml_type_size(op->type) &&
           op->ne[0] % ggml_blck_size(op->type) == 0;
}

// CPY: F32 rows into a contiguous tensor of a block type above, of the same shape, in whole blocks (the context shift's
// write-back into a quantized KV cache, src/llama-kv-cache.cpp:1863-1877); op is ggml_cpy's view of the destination,
// with its ne and nb (ggml.c:3526-3535), never in an IME layout. No other source types, no non-contiguous
// destinations; F32 into F32 is cpy.f32 below
static bool spacemit_cpy_quant_supported(const ggml_tensor * op, const spacemit_plugin_v1 * table,
                                         ggml_backend_buffer_type_t) {
    const ggml_tensor * src = op->src[0];
    return spacemit_cache_block_type(op->type) && spacemit_f32_rows(src) && ggml_are_same_shape(src, op) &&
           ggml_is_contiguous(op) && op->ne[0] % ggml_blck_size(op->type) == 0 && table->tensor_layout(op) == 0;
}

// FILL of F32 (the clear of a recurrent state row, src/llama-graph.cpp build_rs): in place (a view) or into a tensor
// of its own; the source is not read, the rows of the op are written by their strides as ggml-cpu does, so they need
// contiguous elements only; never into an IME layout
static bool spacemit_fill_f32_supported(const ggml_tensor * op, const spacemit_plugin_v1 * table,
                                        ggml_backend_buffer_type_t) {
    const ggml_tensor * src = op->src[0];
    return spacemit_f32_rows(op) && src->type == GGML_TYPE_F32 && ggml_are_same_shape(src, op) &&
           table->tensor_layout(op) == 0;
}

// CPY of F32 into F32, the writes into the recurrent state (src/llama-graph.cpp build_rs, src/models/delta-net-base.cpp),
// never into an IME layout. Source rows contiguous with any row strides, and either a contiguous destination of the same
// element count (the shapes may differ, as ggml allows) or a destination of the same shape with contiguous rows and any
// row strides (the rollback snapshots, delta-net-base.cpp:591-603, with n_rs_seq > 0). No other same-type copy
static bool spacemit_cpy_f32_supported(const ggml_tensor * op, const spacemit_plugin_v1 * table,
                                       ggml_backend_buffer_type_t) {
    const ggml_tensor * src = op->src[0];
    if (op->type != GGML_TYPE_F32 || !spacemit_f32_rows(src) || table->tensor_layout(op) != 0) {
        return false;
    }
    return (ggml_is_contiguous(op) && ggml_nelements(src) == ggml_nelements(op)) ||
           (spacemit_f32_rows(op) && ggml_are_same_shape(src, op));
}

// SCALE of F32 rows into F32 rows of the same shape, in place or not, bias 0 only (the models' scalings, such as
// src/models/models.h build_gdn_l2_norm's); a scale with a bias stays on the CPU
static bool spacemit_scale_f32_supported(const ggml_tensor * op, const spacemit_plugin_v1 *,
                                         ggml_backend_buffer_type_t) {
    float bias;
    std::memcpy(&bias, (const float *) op->op_params + 1, sizeof(float));
    return spacemit_f32_rows(op) && spacemit_f32_rows(op->src[0]) && ggml_are_same_shape(op->src[0], op) &&
           bias == 0.0f;
}

// the largest state side (S_v) gdn.f32 claims: Qwen3.5 uses 128 (plan.md "Qwen3.5 probe"). The kernel's scratch is
// S_v * S_v floats per tile when K > 1, and about as much for K 1 from 16 tokens (the chunkwise form's buffer), taken
// from the shared workspace, so a far larger state would ask for a far larger workspace; such a node stays on the CPU
static constexpr int64_t k_gdn_max_state = 256;

// a GATED_DELTA_NET with the replay of pending tokens: any of its sources, or n_pend set (ggml.h says a backend
// without the replay rejects the op then)
static bool spacemit_gdn_replay(const ggml_tensor * op) {
    return op->src[6] != nullptr || op->src[7] != nullptr || op->src[8] != nullptr || op->src[9] != nullptr ||
           ggml_get_op_params_i32(op, 1) != 0;
}

// GATED_DELTA_NET (the fused Gated DeltaNet step, src/models/delta-net-base.cpp:402 and :567): every operand and the
// output F32 and shaped exactly as ggml_gated_delta_net (ggml/src/ggml-cpu/ops.cpp's kernel reads them so):
//   v [S_v, H, n_tokens, n_seqs] with contiguous rows, the state [S_v, S_v, H, n_seqs] contiguous;
//   the gate g contiguous, scalar (g->ne[0] == 1) or one value per channel (KDA, g->ne[0] == S_v), and beta
//   contiguous with beta->ne[0] == 1, both [*, H, n_tokens, n_seqs];
//   q and k rows of S_v with contiguous rows, one row per (head, token, sequence), repeating over the heads and the
//   sequences as the kernel reads them (iq1 = iv1 % neq1, iq3 = iv3 / (nev3 / neq3)): their head and sequence counts
//   divide H and n_seqs, and they carry every token;
//   K (the snapshot slots, op_params 0) >= 1 and the output contiguous of ggml_gated_delta_net's shape,
//   [S_v * H, n_tokens * n_seqs + K * S_v * n_seqs];
//   no replay (ggml_gated_delta_net_ext's pending tokens, src[6..9] and n_pend in op_params 1), which the kernel does
//   not run.
// An F32 tensor in an IME layout (only the MoE router weight, by name) is refused by spacemit_find_op before any
// contract but MUL_MAT's weight, so no layout check here.
// Anything else is refused and runs on the CPU
static bool spacemit_gdn_f32_supported(const ggml_tensor * op, const spacemit_plugin_v1 *,
                                       ggml_backend_buffer_type_t) {
    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];
    const ggml_tensor * v = op->src[2];
    const ggml_tensor * g = op->src[3];
    const ggml_tensor * b = op->src[4];
    const ggml_tensor * s = op->src[5];
    if (q == nullptr || k == nullptr || v == nullptr || g == nullptr || b == nullptr || s == nullptr ||
        spacemit_gdn_replay(op)) {
        return false;
    }
    if (op->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 ||
        v->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
        s->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous_rows(q) || !ggml_is_contiguous_rows(k) || !ggml_is_contiguous_rows(v) ||
        !ggml_is_contiguous(g) || !ggml_is_contiguous(b) || !ggml_is_contiguous(s) || !ggml_is_contiguous(op)) {
        return false;
    }
    const int64_t S_v      = v->ne[0];
    const int64_t H        = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];
    const int64_t K        = ggml_get_op_params_i32(op, 0);
    if (S_v < 1 || S_v > k_gdn_max_state || H < 1 || n_tokens < 1 || n_seqs < 1 || K < 1) {
        return false;
    }
    if ((g->ne[0] != 1 && g->ne[0] != S_v) || g->ne[1] != H || g->ne[2] != n_tokens || g->ne[3] != n_seqs) {
        return false;
    }
    if (b->ne[0] != 1 || b->ne[1] != H || b->ne[2] != n_tokens || b->ne[3] != n_seqs) {
        return false;
    }
    if (s->ne[0] != S_v || s->ne[1] != S_v || s->ne[2] != H || s->ne[3] != n_seqs) {
        return false;
    }
    for (const ggml_tensor * t : { q, k }) {
        if (t->ne[0] != S_v || t->ne[1] < 1 || t->ne[3] < 1 || t->ne[2] != n_tokens || H % t->ne[1] != 0 ||
            n_seqs % t->ne[3] != 0) {
            return false;
        }
    }
    return op->ne[0] == S_v * H && op->ne[1] == n_tokens * n_seqs + K * S_v * n_seqs && op->ne[2] == 1 &&
           op->ne[3] == 1;
}

// SILU, SIGMOID and SOFTPLUS of F32 rows into F32 rows of the same shape (Qwen3.5's Gated DeltaNet gates and its
// convolution's activation, src/models/qwen35.cpp:253, :366, :374, :398): rows contiguous with any row strides, as
// ggml-cpu's apply_unary_op addresses them. The plain SILU here is not the SWIGLU already claimed (GGML_OP_GLU)
static bool spacemit_unary_f32_rows(const ggml_tensor * op) {
    return spacemit_f32_rows(op) && spacemit_f32_rows(op->src[0]) && ggml_are_same_shape(op->src[0], op);
}

static bool spacemit_silu_f32_supported(const ggml_tensor * op, const spacemit_plugin_v1 *,
                                        ggml_backend_buffer_type_t) {
    return ggml_get_unary_op(op) == GGML_UNARY_OP_SILU && spacemit_unary_f32_rows(op);
}

static bool spacemit_sigmoid_f32_supported(const ggml_tensor * op, const spacemit_plugin_v1 *,
                                           ggml_backend_buffer_type_t) {
    return ggml_get_unary_op(op) == GGML_UNARY_OP_SIGMOID && spacemit_unary_f32_rows(op);
}

static bool spacemit_softplus_f32_supported(const ggml_tensor * op, const spacemit_plugin_v1 *,
                                            ggml_backend_buffer_type_t) {
    return ggml_get_unary_op(op) == GGML_UNARY_OP_SOFTPLUS && spacemit_unary_f32_rows(op);
}

// L2_NORM of F32 rows into F32 rows of the same shape (the convolved queries and keys, src/models/qwen35.cpp:432):
// rows contiguous with any row strides (the model's sources are views of the convolution's output), the op's eps from
// op_params, which ggml-cpu asserts to be >= 0
static bool spacemit_l2_norm_f32_supported(const ggml_tensor * op, const spacemit_plugin_v1 *,
                                           ggml_backend_buffer_type_t) {
    float eps;
    std::memcpy(&eps, op->op_params, sizeof(float));
    return spacemit_unary_f32_rows(op) && eps >= 0.0f;
}

// SSM_CONV of F32 (src/models/qwen35.cpp:395): the shapes ggml_ssm_conv builds and ggml-cpu asserts - a 3-D input
// whose first two dimensions are contiguous, a 2-D contiguous kernel with as many rows as the input's, and a
// contiguous 3-D output [d_inner, n_t, n_s]. The kernel is read in ggml's layout, so it must have no IME layout
static bool spacemit_ssm_conv_f32_supported(const ggml_tensor * op, const spacemit_plugin_v1 * table,
                                            ggml_backend_buffer_type_t) {
    const ggml_tensor * sx = op->src[0];
    const ggml_tensor * c  = op->src[1];
    return op->type == GGML_TYPE_F32 && sx->type == GGML_TYPE_F32 && c->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(op) && table->tensor_layout(c) == 0 && table->tensor_layout(op) == 0 &&
           sx->nb[0] == sizeof(float) && sx->nb[1] == (size_t) sx->ne[0] * sizeof(float) && sx->ne[3] == 1 &&
           ggml_is_contiguous(c) && c->ne[2] == 1 && c->ne[3] == 1 && c->ne[1] == sx->ne[1] &&
           op->ne[0] == sx->ne[1] && op->ne[1] == sx->ne[0] - c->ne[0] + 1 && op->ne[2] == sx->ne[2] &&
           op->ne[3] == 1;
}

// CONCAT along dimension 0 of two F32 sources into a contiguous F32 destination (the convolution's input: the state's
// columns and the transposed projection, src/models/delta-net-base.cpp:470, so the second source is a transposed
// view). Every output element is one source element, read with ggml-cpu's strides, so any source strides work
static bool spacemit_concat_f32_supported(const ggml_tensor * op, const spacemit_plugin_v1 * table,
                                          ggml_backend_buffer_type_t) {
    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];
    return ggml_get_op_params_i32(op, 0) == 0 && op->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32 &&
           b->type == GGML_TYPE_F32 && ggml_is_contiguous(op) && table->tensor_layout(op) == 0 &&
           op->ne[0] == a->ne[0] + b->ne[0] && op->ne[1] == a->ne[1] && op->ne[2] == a->ne[2] &&
           op->ne[3] == a->ne[3] && a->ne[1] == b->ne[1] && a->ne[2] == b->ne[2] && a->ne[3] == b->ne[3];
}

// CONT of F32: a contiguous copy of a source whose rows are contiguous with any row strides (the attention layers'
// gate, src/models/qwen35.cpp:297). GGML_OP_CONT has src[0] only and the op is its own destination, so cpy.f32's
// kernel does it: the source's rows in ggml's order into the packed destination
static bool spacemit_cont_f32_supported(const ggml_tensor * op, const spacemit_plugin_v1 * table,
                                        ggml_backend_buffer_type_t) {
    const ggml_tensor * src = op->src[0];
    return op->type == GGML_TYPE_F32 && spacemit_f32_rows(src) && ggml_is_contiguous(op) &&
           ggml_nelements(src) == ggml_nelements(op) && table->tensor_layout(op) == 0;
}

// DUP of F32 (the mixed batch's embeddings, src/llama-graph.cpp build_inp_embd, a node a token-only batch does not
// compute but the scheduler still places): CONT's form in ggml_dup's own tensor of the source's shape, so cpy.f32 as
// for CONT. ggml_dup_inplace (a view of the source) stays on the CPU: the copy would be onto itself
static bool spacemit_dup_f32_supported(const ggml_tensor * op, const spacemit_plugin_v1 * table,
                                       ggml_backend_buffer_type_t own_buft) {
    return op->view_src == nullptr && ggml_are_same_shape(op->src[0], op) &&
           spacemit_cont_f32_supported(op, table, own_buft);
}

// MUL_MAT and MUL_MAT_ID: whether src1's declared precision (ggml.h [TAG_GGML_PREC], the smallest rank src1 may be
// converted to, F32 > BF16 > F16 > Q8 > Q4, the enum growing as the rank falls) admits the route's conversion to rank
static bool spacemit_src1_rank_ok(const ggml_tensor * op, ggml_prec rank) {
    const ggml_prec p = ggml_prec_get_src(op, 1);
    switch (p) {
        case GGML_PREC_UNDEFINED:
            return true;
        case GGML_PREC_F32:
        case GGML_PREC_BF16:
        case GGML_PREC_F16:
        case GGML_PREC_Q8:
        case GGML_PREC_Q4:
            return p >= rank;
        default:
            return false;
    }
}

// MUL_MAT of an F32 2-D weight by F32 activations (ssm_alpha and ssm_beta, src/models/qwen35.cpp:362, :369, and the
// MoE router under FLAGOS_SPACEMIT_ROUTER=f32): a weight without an IME layout, stored as the file holds it and read in
// ggml's layout, in our buffer or in a host buffer (the router has one by default: spacemit_mul_mat_ime_supported). The
// weight is a tensor of its own, never a view, so a view of an F32 KV cache stays refused; the activations and the
// output are contiguous, and the weight broadcasts over the activations' higher dimensions. No weight or activation
// scale (ggml_mul_mat_ext); it computes and sums in F32, so any precision declaration holds
static bool spacemit_mul_mat_f32_supported(const ggml_tensor * op, const spacemit_plugin_v1 * table,
                                           ggml_backend_buffer_type_t) {
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    return op->src[2] == nullptr && op->src[3] == nullptr && op->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 &&
           x->type == GGML_TYPE_F32 &&
           w->view_src == nullptr && table->tensor_layout(w) == 0 && ggml_is_contiguous(w) && w->ne[2] == 1 &&
           w->ne[3] == 1 && ggml_is_contiguous(x) && ggml_is_contiguous(op) && x->ne[0] == w->ne[0] &&
           op->ne[0] == w->ne[1] && op->ne[1] == x->ne[1] && op->ne[2] == x->ne[2] && op->ne[3] == x->ne[3];
}

// rows of elt-byte elements, evenly spaced over every dimension: ggml-cpu's ARGSORT and CLAMP address row i at
// i * nb[1], which is the row's place only when nb[2] and nb[3] follow from nb[1]
static bool spacemit_flat_rows(const ggml_tensor * t, size_t elt) {
    return t->nb[0] == elt && t->nb[2] == t->nb[1] * (size_t) t->ne[1] && t->nb[3] == t->nb[2] * (size_t) t->ne[2];
}

// The MoE router of Qwen3.6-35B-A3B (build_moe_ffn, src/llama-graph.cpp:1915; plan.md "Qwen3.6-35B-A3B header
// probe"): softmax over the experts, top-k by ARGSORT, the chosen weights summed, clamped and divided by their sum.
// SOFT_MAX of F32 without a mask, sinks or ALiBi (src/llama-graph.cpp:1965): a contiguous source (ggml_soft_max_impl
// asserts it) into a contiguous F32 destination of the same shape, in place or not; any scale
static bool spacemit_soft_max_f32_supported(const ggml_tensor * op, const spacemit_plugin_v1 *,
                                            ggml_backend_buffer_type_t) {
    const ggml_tensor * src = op->src[0];
    float               max_bias;
    std::memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
    return op->type == GGML_TYPE_F32 && src->type == GGML_TYPE_F32 && op->src[1] == nullptr &&
           op->src[2] == nullptr && max_bias == 0.0f && ggml_is_contiguous(src) && ggml_is_contiguous(op) &&
           ggml_are_same_shape(src, op);
}

// ARGSORT of F32 rows into I32 rows of the same shape, ascending or descending (the expert top-k,
// ggml_argsort_top_k, src/llama-graph.cpp:2031; its view of the first k columns is not an op). Flat rows on both sides,
// as ggml-cpu addresses them
static bool spacemit_argsort_f32_supported(const ggml_tensor * op, const spacemit_plugin_v1 *,
                                           ggml_backend_buffer_type_t) {
    const ggml_tensor * src   = op->src[0];
    const int32_t       order = ggml_get_op_params_i32(op, 0);
    return op->type == GGML_TYPE_I32 && src->type == GGML_TYPE_F32 && ggml_are_same_shape(src, op) &&
           spacemit_flat_rows(src, sizeof(float)) && spacemit_flat_rows(op, sizeof(int32_t)) &&
           (order == GGML_SORT_ORDER_ASC || order == GGML_SORT_ORDER_DESC) && src->ne[0] <= INT32_MAX;
}

// SUM_ROWS of F32 rows into F32 [1, ne1, ne2, ne3] (the chosen weights' sum, src/llama-graph.cpp:2059): rows
// contiguous with any row strides on both sides, as ggml-cpu reads them
static bool spacemit_sum_rows_f32_supported(const ggml_tensor * op, const spacemit_plugin_v1 *,
                                            ggml_backend_buffer_type_t) {
    const ggml_tensor * src = op->src[0];
    return spacemit_f32_rows(op) && spacemit_f32_rows(src) && op->ne[0] == 1 && op->ne[1] == src->ne[1] &&
           op->ne[2] == src->ne[2] && op->ne[3] == src->ne[3];
}

// CLAMP of F32 into F32 of the same shape, in place (ggml_clamp's result is a view of its source,
// src/llama-graph.cpp:2063) or not; flat rows on both sides, as ggml-cpu addresses them
static bool spacemit_clamp_f32_supported(const ggml_tensor * op, const spacemit_plugin_v1 *,
                                         ggml_backend_buffer_type_t) {
    const ggml_tensor * src = op->src[0];
    return op->type == GGML_TYPE_F32 && src->type == GGML_TYPE_F32 && ggml_are_same_shape(src, op) &&
           spacemit_flat_rows(src, sizeof(float)) && spacemit_flat_rows(op, sizeof(float));
}

// DIV: the forms ADD and MUL take (the weights by their clamped sum, [n_used, n_tokens] / [1, n_tokens],
// src/llama-graph.cpp:2066)
static bool spacemit_div_f32_supported(const ggml_tensor * op, const spacemit_plugin_v1 * table,
                                       ggml_backend_buffer_type_t own_buft) {
    return spacemit_binary_f32_supported(op, table, own_buft);
}

// GET_ROWS: F32 rows by I32 indices
static bool spacemit_get_rows_f32_supported(const ggml_tensor * op, const spacemit_plugin_v1 *,
                                            ggml_backend_buffer_type_t) {
    return spacemit_f32_rows(op) && spacemit_f32_rows(op->src[0]) && op->src[1]->type == GGML_TYPE_I32 &&
           op->ne[0] == op->src[0]->ne[0];
}

// the block types the token embedding's GET_ROWS takes (ggml-cpu's get_rows_q, ggml's to_float per row)
static bool spacemit_get_rows_block_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return true;
        default:
            return false;
    }
}

// GET_ROWS of quantized rows by I32 indices into F32 rows (the token embedding, src/llama-graph.cpp build_inp_embd):
// contiguous rows of whole blocks, shaped as ggml-cpu's get_rows_q asserts, stored as ggml's blocks. A host buffer
// holds them so; the layout rule answers for our buffer (and for a weight not allocated yet), where an IME layout is
// refused
static bool spacemit_get_rows_quant_supported(const ggml_tensor * op, const spacemit_plugin_v1 * table,
                                              ggml_backend_buffer_type_t) {
    const ggml_tensor *         src    = op->src[0];
    const ggml_tensor *         idx    = op->src[1];
    const ggml_backend_buffer_t buffer = src->view_src != nullptr ? src->view_src->buffer : src->buffer;
    const bool plain = (buffer != nullptr && ggml_backend_buffer_is_host(buffer)) || table->tensor_layout(src) == 0;
    return spacemit_f32_rows(op) && idx->type == GGML_TYPE_I32 && spacemit_get_rows_block_type(src->type) &&
           ggml_is_contiguous(src) && src->nb[0] == ggml_type_size(src->type) &&
           src->ne[0] % ggml_blck_size(src->type) == 0 && op->ne[0] == src->ne[0] && src->ne[2] == idx->ne[1] &&
           ggml_nrows(op) == ggml_nelements(idx) && plain;
}

// GLU: SwiGLU only, split (two tensors) and single-tensor forms; rows addressed as in ggml-cpu (ggml_is_contiguous_1),
// dst shaped as ggml-cpu asserts (the kernels write nrows x nc elements of it)
static bool spacemit_swiglu_f32_supported(const ggml_tensor * op, const spacemit_plugin_v1 *,
                                          ggml_backend_buffer_type_t) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    const bool          dst_shape =
        src1 != nullptr ? ggml_are_same_shape(src0, op) :
                          op->ne[0] == src0->ne[0] / 2 && ggml_nrows(op) == ggml_nrows(src0);
    return ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU && op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
           ggml_is_contiguous_1(src0) && ggml_is_contiguous_1(op) && dst_shape &&
           (src1 == nullptr ||
            (src1->type == GGML_TYPE_F32 && ggml_is_contiguous_1(src1) && ggml_are_same_shape(src0, src1)));
}

// a weight in an IME layout (Q4_0 32x256; Q8_0, Q4_1, Q6_K, Q5_0 and the F32 router unless FLAGOS_SPACEMIT_ROUTER=f32
// in q8_0 32x32), read in that layout: so it must sit in our buffer (or be unallocated at placement time), never in a
// host buffer. The layout comes from the weight's type, shape and name, the plugin's rule through the table
// (tensor_layout, which answers for a view's storage, so a
// view is excluded here): llama.cpp's cache tensors never have one, so a MUL_MAT never reads a quantized KV cache as a
// weight. The answer must not depend on the row count: llama.cpp asks once per weight, at load, with 512 rows
// (plan.md M2b design). A 3-D weight may have a layout (MUL_MAT_ID's experts) but is never a MUL_MAT weight here.
// No weight or activation scale (ggml_mul_mat_ext). The routes' precision rules are their own, below
static bool spacemit_mul_mat_ime_supported(const ggml_tensor * op, const spacemit_plugin_v1 * table,
                                           ggml_backend_buffer_type_t own_buft) {
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    if (op->src[2] != nullptr || op->src[3] != nullptr || w->view_src != nullptr || w->ne[2] != 1 || w->ne[3] != 1 ||
        table->tensor_layout(w) == 0) {
        return false;
    }
    if (w->buffer != nullptr && ggml_backend_buffer_get_type(w->buffer) != own_buft) {
        return false;
    }
    return x->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && ggml_is_contiguous(op);
}

// the FP16 route (plugin/flagos-spacemit-f16.cpp): src1 rounded to F16, the weight dequantized to F16; per slice of K
// the products summed in F32 and the slice's sum stored as F16, the slices then added in F32. So src1 must admit F16
// and the accumulator F16 (the F16 partials); a node refused here goes to the int8 route
static bool spacemit_mul_mat_f16_route_supported(const ggml_tensor * op, const spacemit_plugin_v1 * table,
                                                 ggml_backend_buffer_type_t own_buft) {
    const ggml_prec acc = ggml_prec_get_acc(op);
    return (acc == GGML_PREC_UNDEFINED || acc == GGML_PREC_F16) && spacemit_src1_rank_ok(op, GGML_PREC_F16) &&
           spacemit_mul_mat_ime_supported(op, table, own_buft);
}

// the int8 route: src1 quantized to int8, so it must admit Q8; the integer dot products are scaled and summed in F32,
// which every accumulator declaration admits (ggml-cpu's Q8_0-activation path takes them all as well)
static bool spacemit_mul_mat_int8_supported(const ggml_tensor * op, const spacemit_plugin_v1 * table,
                                            ggml_backend_buffer_type_t own_buft) {
    return spacemit_src1_rank_ok(op, GGML_PREC_Q8) && spacemit_mul_mat_ime_supported(op, table, own_buft);
}

// MUL_MAT_ID (the experts' matmuls, src/llama-graph.cpp build_moe_ffn): the experts' weight [K, N, n_expert] in an IME
// layout, so in our buffer, never a view (the layout rule gives a 3-D weight one when each expert's N rows are whole
// 32-row groups); F32 activations [K, ne11,
// n_tokens] (ne11 1, broadcast, or n_used) and the F32 output contiguous; I32 ids [n_used, n_tokens] with any strides
// (build_moe_ffn's are a view of ARGSORT's output, ggml_argsort_top_k). ggml_mul_mat_id asserts the shapes. As for
// MUL_MAT the answer does not depend on the token count: llama.cpp asks once per weight, at load, with 512 tokens
// (src/llama-model-loader.cpp:938-946). No weight or activation scale (ggml_mul_mat_id_ext); src1 quantized to int8
// as on MUL_MAT's int8 route, so the same precision rule. An id of -1 cannot be seen here: the kernels skip it
static bool spacemit_mul_mat_id_supported(const ggml_tensor * op, const spacemit_plugin_v1 * table,
                                          ggml_backend_buffer_type_t own_buft) {
    const ggml_tensor * w   = op->src[0];
    const ggml_tensor * x   = op->src[1];
    const ggml_tensor * ids = op->src[2];
    if (ids == nullptr || op->src[3] != nullptr || op->src[4] != nullptr || !spacemit_src1_rank_ok(op, GGML_PREC_Q8) ||
        w->view_src != nullptr || w->ne[3] != 1 || table->tensor_layout(w) == 0) {
        return false;
    }
    if (w->buffer != nullptr && ggml_backend_buffer_get_type(w->buffer) != own_buft) {
        return false;
    }
    return x->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 &&
           ggml_is_contiguous(x) && ggml_is_contiguous(op);
}

// the attention contracts' type and shape facts all sit in the kernels' supports today; moving their type part into
// the core is the Q4-vocabulary step (plan.md "S1 design" §1)
static bool spacemit_always(const ggml_tensor *, const spacemit_plugin_v1 *, ggml_backend_buffer_type_t) {
    return true;
}

// one contract: the ggml op it claims, its structural check, and its steps' names in order. Several contracts may
// claim one op (attention's three variants); spacemit_find_op takes the first whose checks pass
struct spacemit_contract {
    ggml_op op;
    bool (*check)(const ggml_tensor * op, const spacemit_plugin_v1 * table, ggml_backend_buffer_type_t own_buft);
    const char * steps[SPACEMIT_MAX_OP_STEPS];
    uint32_t     n_steps;
};

// M2e.3 round 2 (adopted 2026-10-14; the paired split is the default): one-token attention split over the tiles,
// partial results then their merge. The four FLASH_ATTN_EXT contracts are tried in this order and the kernels'
// supports pick one (spacemit_flash_attn_split, which reads the shape and FLAGOS_SPACEMIT_ATTN); first the KV-head split
// for a few tokens, 2 to 8, turned off by FLAGOS_SPACEMIT_ATTN_KVH=off (plan.md "The KV-head split for a
// few tokens, from SpacemiT's fork")
static const spacemit_contract k_contracts[] = {
    { GGML_OP_ADD,             spacemit_binary_f32_supported,   { "add.f32" },                                      1 },
    { GGML_OP_MUL,             spacemit_binary_f32_supported,   { "mul.f32" },                                      1 },
    { GGML_OP_RMS_NORM,        spacemit_rms_norm_f32_supported, { "rms_norm.f32" },                                  1 },
    { GGML_OP_ROPE,            spacemit_rope_supported,         { "rope" },                                          1 },
    { GGML_OP_SET_ROWS,        spacemit_set_rows_supported,     { "set_rows" },                                      1 },
    { GGML_OP_CPY,             spacemit_cpy_quant_supported,    { "cpy.quant" },                                     1 },
    { GGML_OP_CPY,             spacemit_cpy_f32_supported,      { "cpy.f32" },                                       1 },
    { GGML_OP_SCALE,           spacemit_scale_f32_supported,    { "scale.f32" },                                     1 },
    { GGML_OP_GET_ROWS,        spacemit_get_rows_f32_supported, { "get_rows.f32" },                                  1 },
    { GGML_OP_GET_ROWS,        spacemit_get_rows_quant_supported, { "get_rows.quant" },                              1 },
    { GGML_OP_GLU,             spacemit_swiglu_f32_supported,   { "swiglu.f32" },                                    1 },
    // FLAGOS_SPACEMIT_DENSE_Q4_0=f16: tried first, its kernels' supports pick the 2-D Q4_0 nodes it takes
    { GGML_OP_MUL_MAT,         spacemit_mul_mat_f16_route_supported, { "mul_mat.f16.products", "mul_mat.f16.sum" },  2 },
    { GGML_OP_MUL_MAT,         spacemit_mul_mat_int8_supported, { "mul_mat.quantize", "mul_mat.gemm" },              2 },
    { GGML_OP_MUL_MAT_ID,      spacemit_mul_mat_id_supported,   { "mul_mat_id.quantize", "mul_mat_id.gemm" },        2 },
    { GGML_OP_FLASH_ATTN_EXT,  spacemit_always, { "flash_attn.kvh.partial", "flash_attn.kvh.merge" },                2 },
    { GGML_OP_FLASH_ATTN_EXT,  spacemit_always,
      { "flash_attn.split.partial_paired", "flash_attn.split.merge" },                                               2 },
    { GGML_OP_FLASH_ATTN_EXT,  spacemit_always, { "flash_attn.split.partial", "flash_attn.split.merge" },            2 },
    { GGML_OP_FLASH_ATTN_EXT,  spacemit_always, { "flash_attn.ime2.prepack", "flash_attn.ime2.tiled" },              2 },
    { GGML_OP_FLASH_ATTN_EXT,  spacemit_always, { "flash_attn" },                                                    1 },
    { GGML_OP_GATED_DELTA_NET, spacemit_gdn_f32_supported,      { "gdn.f32" },                                       1 },
    // Qwen3.5's Gated DeltaNet layers, the ops beside the state update (plan.md "Step 2 spec", pieces D to G)
    { GGML_OP_UNARY,           spacemit_silu_f32_supported,     { "silu.f32" },                                      1 },
    { GGML_OP_UNARY,           spacemit_sigmoid_f32_supported,  { "sigmoid.f32" },                                   1 },
    { GGML_OP_UNARY,           spacemit_softplus_f32_supported, { "softplus.f32" },                                  1 },
    { GGML_OP_L2_NORM,         spacemit_l2_norm_f32_supported,  { "l2_norm.f32" },                                   1 },
    { GGML_OP_SSM_CONV,        spacemit_ssm_conv_f32_supported, { "ssm_conv.f32" },                                  1 },
    { GGML_OP_CONCAT,          spacemit_concat_f32_supported,   { "concat.f32" },                                    1 },
    { GGML_OP_CONT,            spacemit_cont_f32_supported,     { "cpy.f32" },                                       1 },
    { GGML_OP_DUP,             spacemit_dup_f32_supported,      { "cpy.f32" },                                       1 },
    { GGML_OP_FILL,            spacemit_fill_f32_supported,     { "fill.f32" },                                      1 },
    { GGML_OP_MUL_MAT,         spacemit_mul_mat_f32_supported,  { "mul_mat.f32" },                                   1 },
    // the MoE router's ops (Qwen3.6-35B-A3B, build_moe_ffn)
    { GGML_OP_SOFT_MAX,        spacemit_soft_max_f32_supported, { "soft_max.f32" },                                  1 },
    { GGML_OP_ARGSORT,         spacemit_argsort_f32_supported,  { "argsort.f32" },                                   1 },
    { GGML_OP_SUM_ROWS,        spacemit_sum_rows_f32_supported, { "sum_rows.f32" },                                  1 },
    { GGML_OP_CLAMP,           spacemit_clamp_f32_supported,    { "clamp.f32" },                                     1 },
    { GGML_OP_DIV,             spacemit_div_f32_supported,      { "div.f32" },                                       1 },
};

static constexpr size_t k_n_contracts = sizeof(k_contracts) / sizeof(k_contracts[0]);

static_assert(k_n_contracts == SPACEMIT_MAX_CONTRACTS, "SPACEMIT_MAX_CONTRACTS must count the contracts");

// optional fusion-pass step names bound when present (absent passes simply stay disabled)
static const spacemit_plugin_kernel * spacemit_find_kernel(const spacemit_plugin_kernel * kernels, uint32_t n_kernels,
                                                           const char * name) {
    for (uint32_t k = 0; k < n_kernels; k++) {
        if (kernels[k].name != nullptr && kernels[k].fn != nullptr && std::strcmp(kernels[k].name, name) == 0) {
            return &kernels[k];
        }
    }
    return nullptr;
}

const char * const * spacemit_required_kernels(size_t * n) {
    static const std::vector<const char *> names = [] {
        std::vector<const char *> v;
        const auto add = [&v](const char * name) {
            for (const char * have : v) {
                if (std::strcmp(have, name) == 0) {
                    return;
                }
            }
            v.push_back(name);
        };
        for (const spacemit_contract & contract : k_contracts) {
            for (uint32_t s = 0; s < contract.n_steps; s++) {
                add(contract.steps[s]);
            }
        }
        return v;
    }();
    *n = names.size();
    return names.data();
}

bool spacemit_ops_bind(const spacemit_plugin_v1 * table, spacemit_ops * out, std::string * detail) {
    const auto fail = [detail](const std::string & text) {
        if (detail != nullptr) {
            *detail = text;
        }
        return false;
    };
    if (table == nullptr || out == nullptr) {
        return fail("no plugin table");
    }
    uint32_t                       n_kernels = 0;
    const spacemit_plugin_kernel * kernels   = table->kernels(&n_kernels);
    if (kernels == nullptr) {
        return fail("the plugin offers no kernels");
    }
    out->table = nullptr;
    out->n_ops = 0;
    out->plugin_priority_ops.clear();
    out->plugin_fallback_ops.clear();
    out->conv_pair_concat   = {};
    out->conv_pair_ssm_conv = {};
    out->state_direct       = {};
    out->state_start        = {};
    out->rms_norm_mul       = {};
    out->mmid_reuse         = {};

    const auto bind_required = [&](const char * name) -> const spacemit_plugin_kernel * {
        const spacemit_plugin_kernel * found = spacemit_find_kernel(kernels, n_kernels, name);
        if (found == nullptr) {
            fail(std::string("no kernel ") + name);
        }
        return found;
    };
    const auto bind_optional = [&](const char * name, spacemit_op & slot) {
        if (const spacemit_plugin_kernel * found = spacemit_find_kernel(kernels, n_kernels, name)) {
            slot.steps[0] = found;
            slot.n_steps  = 1;
        }
    };

    for (size_t i = 0; i < k_n_contracts; i++) {
        const spacemit_contract & contract = k_contracts[i];
        spacemit_op &             op       = out->ops[i];
        op.n_steps                         = contract.n_steps;
        for (uint32_t s = 0; s < contract.n_steps; s++) {
            op.steps[s] = bind_required(contract.steps[s]);
            if (op.steps[s] == nullptr) {
                return false;
            }
        }
    }
    bind_optional("concat.f32.tail", out->conv_pair_concat);
    bind_optional("ssm_conv.f32.stashed", out->conv_pair_ssm_conv);
    bind_optional("gated_delta_net.f32.direct", out->state_direct);
    bind_optional("cpy.f32.state_start", out->state_start);
    bind_optional("rms_norm_mul.f32", out->rms_norm_mul);
    bind_optional("mul_mat_id.gemm_reuse", out->mmid_reuse);

    for (uint32_t k = 0; k < n_kernels; k++) {
        const spacemit_plugin_kernel & entry = kernels[k];
        if (entry.name == nullptr || entry.fn == nullptr || (entry.flags & SPACEMIT_KERNEL_FLAG_PRIMARY_OP) == 0) {
            continue;
        }
        if (entry.ggml_op < 0 || entry.ggml_op >= GGML_OP_COUNT) {
            return fail(std::string("invalid ggml_op for PRIMARY_OP kernel ") + entry.name);
        }
        spacemit_ext_op ext = {};
        ext.op              = static_cast<ggml_op>(entry.ggml_op);
        ext.impl.steps[0]   = &entry;
        ext.impl.n_steps    = 1;
        if ((entry.flags & SPACEMIT_KERNEL_FLAG_PRIORITY) != 0) {
            out->plugin_priority_ops.push_back(ext);
        } else {
            out->plugin_fallback_ops.push_back(ext);
        }
    }
    out->table = table;
    out->n_ops = (uint32_t) k_n_contracts;
    return true;
}

static bool spacemit_ext_op_placement_ok(const ggml_tensor * op, const spacemit_plugin_v1 * table,
                                         ggml_backend_buffer_type_t own_buft) {
    // Repacked weight operands must live in our own buffer (or be unallocated at placement time), never a host buffer.
    if (op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * w = op->src[0];
        if (w != nullptr && table->tensor_layout(w) != 0 && w->buffer != nullptr &&
            ggml_backend_buffer_get_type(w->buffer) != own_buft) {
            return false;
        }
    }
    return true;
}

const spacemit_op * spacemit_find_op(const spacemit_ops & ops, const ggml_tensor * op,
                                     ggml_backend_buffer_type_t own_buft) {
    // GGML_FLAGOS_DISABLE_OPS names ops that go back to the CPU: refused here, so supports_op and graph_compute agree
    if (spacemit_op_disabled(op->op)) {
        return nullptr;
    }
    if (ops.table == nullptr || !spacemit_buffer_usable(op, own_buft)) {
        return nullptr;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] != nullptr && !spacemit_buffer_usable(op->src[i], own_buft)) {
            return nullptr;
        }
    }
    // an F32 tensor in an IME layout (the router unless FLAGOS_SPACEMIT_ROUTER=f32) is read only as a MUL_MAT weight;
    // every other contract reads F32 as ggml stores it. tensor_layout answers for a view's storage
    if (op->type == GGML_TYPE_F32 && ops.table->tensor_layout(op) != 0) {
        return nullptr;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        const ggml_tensor * src = op->src[i];
        if (src != nullptr && src->type == GGML_TYPE_F32 && ops.table->tensor_layout(src) != 0 &&
            !(op->op == GGML_OP_MUL_MAT && i == 0)) {
            return nullptr;
        }
    }
    const auto match_ext = [&](const std::vector<spacemit_ext_op> & list) -> const spacemit_op * {
        for (const spacemit_ext_op & ext : list) {
            if (ext.op != op->op) {
                continue;
            }
            if (!spacemit_ext_op_placement_ok(op, ops.table, own_buft)) {
                continue;
            }
            const spacemit_plugin_kernel * step = ext.impl.steps[0];
            if (step->supports == nullptr || step->supports(op)) {
                return &ext.impl;
            }
        }
        return nullptr;
    };
    if (const spacemit_op * prio = match_ext(ops.plugin_priority_ops)) {
        return prio;
    }
    for (uint32_t i = 0; i < ops.n_ops; i++) {
        if (k_contracts[i].op != op->op || !k_contracts[i].check(op, ops.table, own_buft)) {
            continue;
        }
        const spacemit_op & impl    = ops.ops[i];
        bool                claimed = true;
        for (uint32_t s = 0; s < impl.n_steps && claimed; s++) {
            claimed = impl.steps[s]->supports == nullptr || impl.steps[s]->supports(op);
        }
        if (claimed) {
            return &impl;
        }
    }
    return match_ext(ops.plugin_fallback_ops);
}

size_t spacemit_op_workspace(const spacemit_op * op, const ggml_tensor * node, uint32_t n_tiles) {
    if (op == nullptr) {
        return 0;
    }
    const uint32_t tiles = n_tiles > 0 ? n_tiles : 1u;
    size_t         bytes = 0;
    for (uint32_t s = 0; s < op->n_steps; s++) {
        size_t (*const rule)(const ggml_tensor *, uint32_t) = op->steps[s]->workspace_size;
        if (rule == nullptr) {
            continue;
        }
        const size_t size = rule(node, tiles);
        bytes             = size > bytes ? size : bytes;
    }
    return bytes;
}

// the storage a tensor stands for: itself, or the tensor a view views (ggml collapses view chains, so a view of a
// view carries the base and the absolute offset, ggml.c ggml_new_tensor_impl)
static const ggml_tensor * spacemit_base_of(const ggml_tensor * t) {
    return t->view_src != nullptr ? t->view_src : t;
}

void spacemit_graph_index::build(const ggml_cgraph * g) {
    refs.clear();
    if (g == nullptr || g->n_nodes <= 0) {
        return;
    }
    refs.reserve(static_cast<size_t>(g->n_nodes) * 3);
    for (int t = 0; t < g->n_nodes; t++) {
        const ggml_tensor * n = g->nodes[t];
        if (n == nullptr) {
            continue;
        }
        const ggml_tensor * seen[GGML_MAX_SRC + 1];
        int                 n_seen = 0;
        const auto          emit   = [&](const ggml_tensor * b) {
            if (b == nullptr) {
                return;
            }
            for (int k = 0; k < n_seen; k++) {
                if (seen[k] == b) {
                    return;
                }
            }
            seen[n_seen++] = b;
            refs.push_back({ b, t });
        };
        if (n->view_src != nullptr) {
            emit(n->view_src);
        }
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (n->src[i] != nullptr) {
                emit(spacemit_base_of(n->src[i]));
            }
        }
    }
    std::sort(refs.begin(), refs.end(), [](const spacemit_graph_ref & a, const spacemit_graph_ref & b) {
        if (a.base != b.base) {
            return a.base < b.base;
        }
        return a.node_idx < b.node_idx;
    });
}

template <typename Fn>
static bool spacemit_for_each_ref(const spacemit_graph_index & index, const ggml_tensor * base, int min_idx,
                                  int max_idx, Fn && fn) {
    auto it = std::lower_bound(index.refs.begin(), index.refs.end(), spacemit_graph_ref{ base, min_idx },
                               [](const spacemit_graph_ref & a, const spacemit_graph_ref & b) {
                                   if (a.base != b.base) {
                                       return a.base < b.base;
                                   }
                                   return a.node_idx < b.node_idx;
                               });
    for (; it != index.refs.end() && it->base == base && it->node_idx < max_idx; ++it) {
        if (!fn(it->node_idx)) {
            return false;
        }
    }
    return true;
}

static bool spacemit_has_op_at(const spacemit_ops & ops, ggml_backend_buffer_type_t own_buft, const ggml_cgraph * g,
                               const spacemit_op * const * node_ops, int idx) {
    if (node_ops != nullptr) {
        return node_ops[idx] != nullptr;
    }
    return spacemit_find_op(ops, g->nodes[idx], own_buft) != nullptr;
}

// the few-token pieces of the stream are short; 32 is an estimate, not measured
static constexpr int64_t k_conv_pair_min_tokens = 32;

// a tensor viewing the pair's CONCAT c: a window of whole columns among c's last 3 (of L), from row 0
static bool spacemit_conv_pair_window(const ggml_tensor * v, const ggml_tensor * c, int64_t n) {
    const size_t  row   = c->nb[1];
    const int64_t first = (int64_t) ((v->view_offs % row) / c->nb[0]);
    return v->type == c->type && v->nb[0] == c->nb[0] && (v->ne[1] <= 1 || v->nb[1] == row) && v->view_offs < row &&
           v->view_offs % c->nb[0] == 0 && first >= n && first + v->ne[0] <= c->ne[0] && v->ne[1] <= c->ne[1] &&
           v->ne[2] == 1 && v->ne[3] == 1;
}

bool spacemit_conv_pair(const spacemit_ops & ops, ggml_backend_buffer_type_t own_buft, const ggml_cgraph * g, int ci,
                        int * si, const spacemit_graph_index * index, const spacemit_op * const * node_ops) {
    if (ops.conv_pair_concat.n_steps == 0 || ops.conv_pair_ssm_conv.n_steps == 0) {
        return false;
    }
    const ggml_tensor * c = g->nodes[ci];
    if (c->op != GGML_OP_CONCAT || ggml_get_op_params_i32(c, 0) != 0 || c->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(c) || c->ne[2] != 1 || c->ne[3] != 1 || (c->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }
    const ggml_tensor * a = c->src[0];
    const ggml_tensor * b = c->src[1];
    if (a == nullptr || b == nullptr || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || a->ne[0] != 3 ||
        a->ne[1] != c->ne[1] || a->ne[2] != c->ne[2] || b->ne[1] != c->ne[1] || b->ne[2] != c->ne[2] ||
        a->ne[3] != 1 || b->ne[3] != 1 || c->ne[0] != a->ne[0] + b->ne[0]) {
        return false;
    }
    const int64_t n = b->ne[0];
    if (n < k_conv_pair_min_tokens) {
        return false;
    }
    int        conv       = -1;
    const auto check_node = [&](int t) -> bool {
        const ggml_tensor * node = g->nodes[t];
        if (node == c) {
            return true;
        }
        const bool view = node->view_src == c;
        if (view && !spacemit_conv_pair_window(node, c, n)) {
            return false;
        }
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            const ggml_tensor * s = node->src[i];
            if (s == nullptr) {
                continue;
            }
            if (s == c) {
                if (view) {
                    continue;  // a view's source
                }
                if (node->op != GGML_OP_SSM_CONV || i != 0 || conv >= 0 || t <= ci) {
                    return false;  // another consumer, a second SSM_CONV, or one before the CONCAT
                }
                conv = t;
            } else if (s->view_src == c && !spacemit_conv_pair_window(s, c, n)) {
                return false;
            }
        }
        return true;
    };
    if (index != nullptr && c->view_src == nullptr) {
        if (!spacemit_for_each_ref(*index, c, 0, g->n_nodes, check_node)) {
            return false;
        }
    } else {
        for (int t = 0; t < g->n_nodes; t++) {
            if (!check_node(t)) {
                return false;
            }
        }
    }
    if (conv < 0) {
        return false;
    }
    const ggml_tensor * sc = g->nodes[conv];
    const ggml_tensor * w  = sc->src[1];
    if (w == nullptr || w->ne[0] != 4 || sc->type != GGML_TYPE_F32 || !ggml_is_contiguous(sc) ||
        sc->ne[0] != c->ne[1] || sc->ne[1] != n || sc->ne[2] != 1) {
        return false;
    }
    if (!spacemit_has_op_at(ops, own_buft, g, node_ops, ci) || !spacemit_has_op_at(ops, own_buft, g, node_ops, conv)) {
        return false;
    }
    *si = conv;
    return true;
}

static std::atomic<uint64_t> g_conv_pairs{ 0 };

uint64_t spacemit_conv_pairs_take() {
    return g_conv_pairs.exchange(0);
}

void spacemit_conv_pairs_add(uint64_t n) {
    g_conv_pairs += n;
}

// a node that writes nothing: a view, a reshape and the like, or no elements
static bool spacemit_node_empty(const ggml_tensor * t) {
    return ggml_op_is_empty(t->op) || ggml_is_empty(t);
}

// whether node n writes the storage of base or reads it through a source
static bool spacemit_node_touches(const ggml_tensor * n, const ggml_tensor * base) {
    if (spacemit_base_of(n) == base) {
        return true;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (n->src[i] != nullptr && spacemit_base_of(n->src[i]) == base) {
            return true;
        }
    }
    return false;
}

// a persistent F32 tensor (no op, no view source: the cache) of contiguous rows of row_elems floats
static bool spacemit_state_rows(const ggml_tensor * p, int64_t row_elems) {
    return p->op == GGML_OP_NONE && p->view_src == nullptr && p->type == GGML_TYPE_F32 && ggml_is_contiguous(p) &&
           p->ne[0] == row_elems && p->ne[2] == 1 && p->ne[3] == 1;
}

// a view that is exactly one whole row of p, contiguous
static bool spacemit_state_row(const ggml_tensor * v, const ggml_tensor * p) {
    const size_t row = p->nb[1];
    return v->view_src == p && v->type == GGML_TYPE_F32 && ggml_is_contiguous(v) && ggml_nbytes(v) == row &&
           v->view_offs % row == 0 && v->view_offs + row <= ggml_nbytes(p);
}

// a tensor viewing the GATED_DELTA_NET's output: 1 exactly the new state's region, 0 wholly inside the attention
// scores before it, -1 neither (the whole output among them)
static int spacemit_state_region(const ggml_tensor * v, const ggml_tensor * gdn, size_t scores, size_t state) {
    const size_t offs = v == gdn ? 0 : v->view_offs;
    const size_t end  = offs + ggml_nbytes(v);
    if (v->type == gdn->type && offs == scores && end == scores + state && ggml_is_contiguous(v)) {
        return 1;
    }
    return end <= scores ? 0 : -1;
}

bool spacemit_state_pass(const spacemit_ops & ops, ggml_backend_buffer_type_t own_buft, const ggml_cgraph * g, int gi,
                         int * ci, const spacemit_graph_index * index, const spacemit_op * const * node_ops) {
    if (ops.state_direct.n_steps == 0) {
        return false;
    }
    const ggml_tensor * gdn = g->nodes[gi];
    // the step writes no byte of the op's state region, so the op's result is no output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 || ggml_get_op_params_i32(gdn, 0) != 1 ||
        spacemit_gdn_replay(gdn) || (gdn->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }
    const ggml_tensor * v  = gdn->src[2];
    const ggml_tensor * st = gdn->src[5];
    if (v == nullptr || st == nullptr || st->ne[3] != 1 || !spacemit_has_op_at(ops, own_buft, g, node_ops, gi)) {
        return false;
    }
    // gdn.f32 passed, so the state is [S_v, S_v, H, 1] contiguous and the output [S_v * H, n_tokens + S_v] contiguous
    const int64_t S_v         = v->ne[0];
    const int64_t state_elems = S_v * S_v * v->ne[1];
    const size_t  state_bytes = (size_t) state_elems * sizeof(float);
    const size_t  score_bytes = (size_t) (S_v * v->ne[1] * v->ne[2]) * sizeof(float);

    // the state, through views only: a whole row of the cache, which the step overwrites, so it is no output either
    const ggml_tensor * persistent = spacemit_base_of(st);
    if (st == persistent || !ggml_op_is_empty(st->op) || (st->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        !spacemit_state_rows(persistent, state_elems) || !spacemit_state_row(st, persistent)) {
        return false;
    }

    // the one node that reads the op's new state
    int        cpy           = -1;
    const auto check_gdn_ref = [&](int t) -> bool {
        const ggml_tensor * n = g->nodes[t];
        // a node that is a view of the output: it must write nothing, see one region of it, and be no output
        // (ggml_set_output marks a view's source too, so an output view of the scores refuses the pass as well)
        if (n->view_src == gdn && (!ggml_op_is_empty(n->op) || (n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                                   spacemit_state_region(n, gdn, score_bytes, state_bytes) < 0)) {
            return false;
        }
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            const ggml_tensor * s = n->src[i];
            if (s == nullptr || s == n->view_src || spacemit_base_of(s) != gdn) {
                continue;  // a view node's own source is taken above
            }
            const int region = spacemit_state_region(s, gdn, score_bytes, state_bytes);
            if (region < 0 || (region == 1 && (n->op != GGML_OP_CPY || i != 0 || cpy >= 0))) {
                return false;  // a view of neither region, or the new state read by more than one CPY
            }
            if (region == 1) {
                cpy = t;
            }
        }
        return true;
    };
    if (index != nullptr && gdn->view_src == nullptr) {
        if (!spacemit_for_each_ref(*index, gdn, gi + 1, g->n_nodes, check_gdn_ref)) {
            return false;
        }
    } else {
        for (int t = gi + 1; t < g->n_nodes; t++) {
            if (!check_gdn_ref(t)) {
                return false;
            }
        }
    }
    if (cpy < 0) {
        return false;
    }

    // the CPY writes exactly the bytes the op read its state from
    const ggml_tensor * cp = g->nodes[cpy];
    if (cp->type != GGML_TYPE_F32 || spacemit_base_of(cp) != persistent || !spacemit_state_row(cp, persistent) ||
        cp->view_offs != st->view_offs || ggml_nbytes(cp) != state_bytes) {
        return false;
    }
    // the step writes the row at the op's position: a node between the two that reads or writes the cache would see
    // the new state early
    if (index != nullptr && persistent->view_src == nullptr) {
        if (!spacemit_for_each_ref(*index, persistent, gi + 1, cpy, [&](int t) {
                const ggml_tensor * n = g->nodes[t];
                return spacemit_node_empty(n) || !spacemit_node_touches(n, persistent);
            })) {
            return false;
        }
    } else {
        for (int t = gi + 1; t < cpy; t++) {
            const ggml_tensor * n = g->nodes[t];
            if (!spacemit_node_empty(n) && spacemit_node_touches(n, persistent)) {
                return false;
            }
        }
    }
    if (!spacemit_has_op_at(ops, own_buft, g, node_ops, cpy)) {
        return false;
    }
    *ci = cpy;
    return true;
}

bool spacemit_state_start(const spacemit_ops & ops, ggml_backend_buffer_type_t own_buft, const ggml_cgraph * g, int mi,
                          int * fi, int * ri, const spacemit_graph_index * index,
                          const spacemit_op * const * node_ops) {
    if (ops.state_start.n_steps == 0) {
        return false;
    }
    const ggml_tensor * m = g->nodes[mi];
    if (m->op != GGML_OP_CPY || m->type != GGML_TYPE_F32 || m->src[0] == nullptr ||
        (m->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }
    // the move's source, through views only: the whole one-row result of a GET_ROWS of one I32 index
    const ggml_tensor * src = m->src[0];
    const ggml_tensor * r   = spacemit_base_of(src);
    const ggml_tensor * idx = r->src[1];
    if (r->op != GGML_OP_GET_ROWS || r->type != GGML_TYPE_F32 || !ggml_is_contiguous(r) || ggml_nrows(r) != 1 ||
        (r->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || r->src[0] == nullptr || idx == nullptr ||
        idx->type != GGML_TYPE_I32 || ggml_nelements(idx) != 1) {
        return false;
    }
    if (src != r && (!ggml_op_is_empty(src->op) || src->view_offs != 0 || ggml_nbytes(src) != ggml_nbytes(r) ||
                     !ggml_is_contiguous(src))) {
        return false;
    }
    // the rows gathered from: the cache from its start (build_rs' reshape), rows of the gathered row's size; the move
    // writes one whole row of it, so the gathered row and the cell are the same row or disjoint ones
    const ggml_tensor * rows       = r->src[0];
    const ggml_tensor * persistent = spacemit_base_of(rows);
    if (!spacemit_state_rows(persistent, r->ne[0]) || rows->type != GGML_TYPE_F32 || !ggml_is_contiguous(rows) ||
        rows->ne[0] != r->ne[0] || rows->ne[2] != 1 || rows->ne[3] != 1 ||
        (rows != persistent && (!ggml_op_is_empty(rows->op) || rows->view_offs != 0)) ||
        !spacemit_state_row(m, persistent)) {
        return false;
    }

    // back from the move: the gather, then the first other node that touches the cache, which must be the FILL. The
    // step reads the index at the move's position, so nothing between the gather and the move may write it
    const ggml_tensor * idx_base = spacemit_base_of(idx);
    int                 rows_at = -1, fill = -1;
    for (int t = mi - 1; t >= 0 && fill < 0; t--) {
        const ggml_tensor * n = g->nodes[t];
        if (n == r) {
            rows_at = t;
            continue;
        }
        if (spacemit_node_empty(n)) {
            continue;
        }
        if (rows_at < 0 && spacemit_base_of(n) == idx_base) {
            return false;
        }
        if (spacemit_node_touches(n, persistent)) {
            if (rows_at < 0) {
                return false;  // between the gather and the move
            }
            fill = t;
        }
    }
    if (fill < 0) {
        return false;
    }
    // the FILL: +0.0 by bit pattern (-0.0 would leave other bits), in place over exactly the move's destination
    const ggml_tensor * f = g->nodes[fill];
    uint32_t            value;
    std::memcpy(&value, f->op_params, sizeof(value));
    if (f->op != GGML_OP_FILL || f->type != GGML_TYPE_F32 || value != 0 || f->src[0] == nullptr ||
        (f->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || spacemit_base_of(f) != persistent ||
        spacemit_base_of(f->src[0]) != persistent || f->view_offs != f->src[0]->view_offs ||
        f->view_offs != m->view_offs || ggml_nbytes(f) != ggml_nbytes(m) || !ggml_is_contiguous(f)) {
        return false;
    }
    // the gathered row is the move's alone: the step does not write it (build_rs' extra-states view and its CPY are
    // empty for one sequence)
    const auto check_r_ref = [&](int t) -> bool {
        const ggml_tensor * n = g->nodes[t];
        if (n->view_src == r && (n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
        if (n == m || spacemit_node_empty(n)) {
            return true;
        }
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (n->src[i] != nullptr && spacemit_base_of(n->src[i]) == r) {
                return false;
            }
        }
        return true;
    };
    if (index != nullptr && r->view_src == nullptr) {
        if (!spacemit_for_each_ref(*index, r, rows_at + 1, g->n_nodes, check_r_ref)) {
            return false;
        }
    } else {
        for (int t = rows_at + 1; t < g->n_nodes; t++) {
            if (!check_r_ref(t)) {
                return false;
            }
        }
    }
    if (!spacemit_has_op_at(ops, own_buft, g, node_ops, fill) ||
        !spacemit_has_op_at(ops, own_buft, g, node_ops, rows_at) ||
        !spacemit_has_op_at(ops, own_buft, g, node_ops, mi)) {
        return false;
    }
    *fi = fill;
    *ri = rows_at;
    return true;
}

static std::atomic<uint64_t> g_state_passes{ 0 };
static std::atomic<uint64_t> g_state_starts{ 0 };

uint64_t spacemit_state_passes_take() {
    return g_state_passes.exchange(0);
}

void spacemit_state_passes_add(uint64_t n) {
    g_state_passes += n;
}

uint64_t spacemit_state_starts_take() {
    return g_state_starts.exchange(0);
}

void spacemit_state_starts_add(uint64_t n) {
    g_state_starts += n;
}

static bool spacemit_spans_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a->data == nullptr || b->data == nullptr || ggml_is_empty(a) || ggml_is_empty(b)) {
        return false;
    }
    const auto span = [](const ggml_tensor * t, uintptr_t & lo, uintptr_t & hi) {
        lo            = reinterpret_cast<uintptr_t>(t->data);
        size_t extent = ggml_type_size(t->type);
        for (int d = 0; d < GGML_MAX_DIMS; d++) {
            if (t->ne[d] > 1) {
                extent += (size_t) (t->ne[d] - 1) * t->nb[d];
            }
        }
        hi = lo + extent;
    };
    uintptr_t a0 = 0, a1 = 0, b0 = 0, b1 = 0;
    span(a, a0, a1);
    span(b, b0, b1);
    return a0 < b1 && b0 < a1;
}

bool spacemit_mmid_pair(const spacemit_ops & ops, const spacemit_op * op, const ggml_tensor * a, const ggml_tensor * b) {
    if (ops.table == nullptr || ops.mmid_reuse.n_steps != 1 || ops.mmid_reuse.steps[0] == nullptr ||
        op == nullptr || op->n_steps != 2 || op->steps[0] == nullptr || op->steps[1] == nullptr ||
        std::strcmp(op->steps[0]->name, "mul_mat_id.quantize") != 0 ||
        std::strcmp(op->steps[1]->name, "mul_mat_id.gemm") != 0 ||
        a == nullptr || b == nullptr || a->op != GGML_OP_MUL_MAT_ID || b->op != GGML_OP_MUL_MAT_ID ||
        a->src[0] == nullptr || b->src[0] == nullptr || a->src[1] == nullptr || a->src[2] == nullptr) {
        return false;
    }
    if (ops.mmid_reuse.steps[0]->supports != nullptr && !ops.mmid_reuse.steps[0]->supports(b)) {
        return false;
    }
    const ggml_tensor * wa = a->src[0];
    const ggml_tensor * wb = b->src[0];
    return a->src[1] == b->src[1] && a->src[2] == b->src[2] && a->src[1]->ne[1] == 1 &&
           wa->type == wb->type && ggml_are_same_shape(wa, wb) &&
           ops.table->tensor_layout(wa) == ops.table->tensor_layout(wb) &&
           !spacemit_spans_overlap(a, a->src[1]) && !spacemit_spans_overlap(a, a->src[2]);
}

bool spacemit_rms_norm_mul_pair(const spacemit_ops & ops, ggml_backend_buffer_type_t own_buft, const ggml_cgraph * g,
                                int ri, int * mi, const spacemit_graph_index * index,
                                const spacemit_op * const * node_ops) {
    if (ops.rms_norm_mul.n_steps == 0) {
        return false;
    }
    const ggml_tensor * rms = g->nodes[ri];
    if (rms->op != GGML_OP_RMS_NORM || rms->view_src != nullptr || (rms->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        spacemit_node_empty(rms) || (rms->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }
    const ggml_tensor * x = rms->src[0];
    if (x == nullptr || !spacemit_f32_rows(rms) || !spacemit_f32_rows(x) || !ggml_are_same_shape(x, rms)) {
        return false;
    }
    // Locate the immediate next non-empty node: disallowing non-empty nodes strictly between ri and mi guarantees that
    // ggml_gallocr cannot have reused x's buffer for an intervening op.
    int mul_idx = -1;
    for (int t = ri + 1; t < g->n_nodes; t++) {
        const ggml_tensor * n = g->nodes[t];
        if (spacemit_node_empty(n)) {
            continue;
        }
        if (n->op == GGML_OP_MUL && (n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && n->src[0] == rms &&
            n->src[1] != rms) {
            mul_idx = t;
        }
        break;
    }
    if (mul_idx < 0) {
        return false;
    }
    // Verify rms has no views and no consumers in g other than mul->src[0].
    const auto check_rms_ref = [&](int t) -> bool {
        const ggml_tensor * n = g->nodes[t];
        if (n == rms) {
            return true;
        }
        if (n->view_src == rms) {
            return false;
        }
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            const ggml_tensor * s = n->src[i];
            if (s == nullptr) {
                continue;
            }
            if (s->view_src == rms) {
                return false;
            }
            if (s == rms && !(t == mul_idx && i == 0)) {
                return false;
            }
        }
        return true;
    };
    if (index != nullptr) {
        if (!spacemit_for_each_ref(*index, rms, 0, g->n_nodes, check_rms_ref)) {
            return false;
        }
    } else {
        for (int t = 0; t < g->n_nodes; t++) {
            if (!check_rms_ref(t)) {
                return false;
            }
        }
    }
    const ggml_tensor * mul = g->nodes[mul_idx];
    const ggml_tensor * w   = mul->src[1];
    if (w == nullptr || !spacemit_f32_rows(mul) || !spacemit_f32_rows(w) || !ggml_are_same_shape(x, mul) ||
        w->ne[0] != rms->ne[0] || !ggml_can_repeat(w, rms)) {
        return false;
    }
    // Aliasing / gallocr buffer-reuse safety: mul must never alias w, and may alias x only for exact row-aligned
    // in-place execution (pass 1 only reads x; pass 2 and the 4-row fast path read each row before storing it).
    if (spacemit_base_of(mul) == spacemit_base_of(w) || spacemit_spans_overlap(mul, w)) {
        return false;
    }
    const bool same_strides = mul->nb[1] == x->nb[1] && mul->nb[2] == x->nb[2] && mul->nb[3] == x->nb[3];
    if (mul->data != nullptr && x->data != nullptr) {
        if (spacemit_spans_overlap(mul, x) && !(mul->data == x->data && same_strides)) {
            return false;
        }
    } else if (spacemit_base_of(mul) == spacemit_base_of(x) && !(mul->view_offs == x->view_offs && same_strides)) {
        return false;
    }
    if (ops.rms_norm_mul.steps[0] == nullptr ||
        (ops.rms_norm_mul.steps[0]->supports != nullptr && !ops.rms_norm_mul.steps[0]->supports(mul))) {
        return false;
    }
    if (!spacemit_has_op_at(ops, own_buft, g, node_ops, ri) ||
        !spacemit_has_op_at(ops, own_buft, g, node_ops, mul_idx)) {
        return false;
    }
    *mi = mul_idx;
    return true;
}

static std::atomic<uint64_t> g_rms_norm_mul_pairs{ 0 };

uint64_t spacemit_rms_norm_mul_pairs_take() {
    return g_rms_norm_mul_pairs.exchange(0);
}

void spacemit_rms_norm_mul_pairs_add(uint64_t n) {
    g_rms_norm_mul_pairs += n;
}
