#pragma once

#include "flagos-spacemit-plugin.h"  // spacemit_tile, spacemit_step_fn, spacemit_plugin_step

#include "ggml-backend.h"
#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// how the provider runs one op: its steps run in order on every tile with a barrier after each, so a step may read
// what all tiles wrote in the step before; single-step kernels may also synchronize intra-step via tile->sync() (ABI v4)
// or wait on their pair partner via spacemit_pair_wait
constexpr uint32_t SPACEMIT_MAX_OP_STEPS = 2;

// a contract bound to the plugin's kernels: its steps in order, each the plugin's entry under the contract's name
struct spacemit_op {
    const spacemit_plugin_kernel * steps[SPACEMIT_MAX_OP_STEPS];
    uint32_t                       n_steps;
};

// a plugin-declared primary op entry bound dynamically via SPACEMIT_KERNEL_FLAG_PRIMARY_OP (extensible without core edits)
struct spacemit_ext_op {
    ggml_op     op;
    spacemit_op impl;
};

// the number of contracts in the core's table (k_contracts in flagos-spacemit-ops.cpp, which asserts it)
constexpr uint32_t SPACEMIT_MAX_CONTRACTS = 35;

// the core's contracts bound to one plugin's kernel table (spacemit_ops_bind); the table is kept for the layout rule
struct spacemit_ops {
    const spacemit_plugin_v1 *   table = nullptr;
    spacemit_op                  ops[SPACEMIT_MAX_CONTRACTS];  // one per contract, in the contract table's order
    uint32_t                     n_ops = 0;
    std::vector<spacemit_ext_op> plugin_priority_ops;          // PRIMARY_OP | PRIORITY entries checked before core
    std::vector<spacemit_ext_op> plugin_fallback_ops;          // PRIMARY_OP entries checked after core contracts
    // optional L1 fusion-pass steps (n_steps == 0 when a plugin omits a pass kernel):
    // conv_pair_{concat,ssm_conv}, state_direct, state_start, rms_norm_mul
    spacemit_op                  conv_pair_concat   = {};
    spacemit_op                  conv_pair_ssm_conv = {};
    spacemit_op                  state_direct       = {};
    spacemit_op                  state_start        = {};
    spacemit_op                  rms_norm_mul       = {};
    spacemit_op                  mmid_reuse         = {};
};

// binds every contract's step names and optional passes to table->kernels(); false, with detail naming the step, when a
// required contract step is missing (the loader refuses such a plugin first; this is the core's own guard)
bool spacemit_ops_bind(const spacemit_plugin_v1 * table, spacemit_ops * out, std::string * detail);

// the op for a node, or nullptr when the provider does not handle exactly this op, type, shape and placement: enforces
// core safety/disable/placement invariants, then checks plugin priority ops, core contracts, and plugin fallback ops.
// supports_op and graph_compute both call it, so placement and execution cannot disagree.
const spacemit_op * spacemit_find_op(const spacemit_ops & ops, const ggml_tensor * op,
                                     ggml_backend_buffer_type_t own_buft);

// the shared workspace the op needs for node on n_tiles tiles: the largest of its steps' workspace_size(node, n_tiles)
size_t spacemit_op_workspace(const spacemit_op * op, const ggml_tensor * node, uint32_t n_tiles);

// Flat sorted index of (base_tensor -> node_idx) references built once per plan_build() in O(N log N) so fusion
// matchers inspect only the nodes that actually reference a candidate tensor instead of scanning the entire graph.
struct spacemit_graph_ref {
    const ggml_tensor * base;
    int                 node_idx;
};

struct spacemit_graph_index {
    std::vector<spacemit_graph_ref> refs;

    void build(const ggml_cgraph * g);
};

// Two validated, consecutive int8 MUL_MAT_ID nodes can share packed inputs and tile-local routing.
bool spacemit_mmid_pair(const spacemit_ops & ops, const spacemit_op * op, const ggml_tensor * a, const ggml_tensor * b);

// A convolution pair, by the graph's structure alone (no data address): node ci of g is a CONCAT along dimension 0 of
// F32 [3, C, 1] state columns and F32 [n, C, 1] tokens (any strides) into a contiguous F32 [n + 3, C, 1, 1], not an
// output, n >= 32, whose consumers in g are exactly one SSM_CONV after it (*si: its index; the CONCAT its src[0], a
// kernel of width 4, a contiguous F32 [C, n, 1] output) and views of it; and every tensor of g viewing it (a node, or
// a node's source) is a window of whole columns among its last 3 (same type and strides, row 0 on, ne[2] and ne[3]
// 1). Both nodes must pass their contracts (spacemit_find_op), so GGML_FLAGOS_DISABLE_OPS still sends them to the CPU.
// Then the CONCAT's buffer but those columns is the pair's to lay out (flagos-spacemit-seq.cpp): its CONCAT runs
// concat.f32.tail and its SSM_CONV ssm_conv.f32.stashed. ggml's allocator keeps that buffer until its last consumer
// ran and never puts a CONCAT in place of a source. The model: SpacemiT's fork, ssm_conv_concat_fusable (ours admits
// views of the last 3 columns only). Limit, as the fork's: a consumer placed in another backend's split is not in g,
// so not seen; llama.cpp's graphs (delta-net-base.cpp build_conv_state, n_rs_seq 0) have only the two above
bool spacemit_conv_pair(const spacemit_ops & ops, ggml_backend_buffer_type_t own_buft, const ggml_cgraph * g, int ci,
                        int * si, const spacemit_graph_index * index = nullptr,
                        const spacemit_op * const * node_ops = nullptr);

// test-only: the convolution pairs graph_compute expanded since the last call (a trusted plan-cache hit reuses its
// stored steps and counts none), over all backends
uint64_t spacemit_conv_pairs_take();
void     spacemit_conv_pairs_add(uint64_t n);

// A state pass, by the graph's structure alone (no data read): node gi of g is a GATED_DELTA_NET of one sequence with
// K 1, no replay and no output flag, passing gdn.f32, whose state is, through views only, a whole row of a persistent
// F32 tensor (no op, no view source, contiguous, rows of the state's S_v * S_v * H floats), and whose new state one
// CPY after it (*ci: its index) writes back into the same bytes of that tensor. All of: of the op's output only the
// attention scores are read elsewhere, its state region by that one CPY alone; no non-empty node strictly between the
// op and the CPY reads or writes the tensor (the step writes the row at the op's position, so such a node would see
// the new state early); none of the op's result, its state, or a view of the result is a requested output
// (GGML_TENSOR_FLAG_OUTPUT; ggml_set_output marks a view's source too); and the CPY passes its contract
// (spacemit_find_op), so GGML_FLAGOS_DISABLE_OPS still sends both nodes to the CPU.
// Then the one step gated_delta_net.f32.direct, at the op's position and running on the CPY node, reads the state in
// the row and writes the new state into the same row, and the CPY emits no step (2 MiB a layer on Qwen3.6-35B). Nodes
// before the op that read or write the tensor run before the step in both orders and keep their own steps. The
// model: src/llama-graph.cpp build_rs, whose readers read the state from a view of the cache, with
// src/models/delta-net-base.cpp build_recurrent_attn (the !rs_replay branch).
// Limit, as the convolution pair's: a consumer placed in another backend's split is not in g, so not seen
bool spacemit_state_pass(const spacemit_ops & ops, ggml_backend_buffer_type_t own_buft, const ggml_cgraph * g, int gi,
                         int * ci, const spacemit_graph_index * index = nullptr,
                         const spacemit_op * const * node_ops = nullptr);

// A state start, by the graph's structure alone (no data read): build_rs' clear, gather and move of one row of a
// persistent F32 tensor (the recurrent state and the convolution state alike), anchored at node mi of g, the move: a
// CPY of F32 whose destination is a whole contiguous row of the tensor (no op, no view source) and whose source is,
// through views only, the whole one-row result of a GET_ROWS before it (*ri) of an I32 index of one element over a
// contiguous view of the tensor from its start whose rows are of that size, the move being the gathered row's only
// non-empty reader; before that a FILL (*fi) of F32 in place on a view of the tensor, of +0.0 by bit pattern,
// over exactly the move's destination bytes; no other non-empty node between the FILL and the move reads or writes
// the tensor, nor between the GET_ROWS and the move writes the index; none of the three nodes nor a view of the
// gathered row a requested output; all three pass their contracts.
// Then the FILL and the GET_ROWS emit no steps and the one step cpy.f32.state_start runs on the move: it reads the
// index at run time (the plan cache may reuse the plan with other input data) and stores +0.0 over the row when the
// gathered row is the cell itself (what llama.cpp builds at a sequence's start), else copies the gathered row in,
// which is what the three nodes leave in the cell in their own order. Independent of the state pass: both may apply
// to one tensor in one graph. Limit, as the state pass's: a reader of the gathered row in another split is not seen
bool spacemit_state_start(const spacemit_ops & ops, ggml_backend_buffer_type_t own_buft, const ggml_cgraph * g, int mi,
                          int * fi, int * ri, const spacemit_graph_index * index = nullptr,
                          const spacemit_op * const * node_ops = nullptr);

// test-only: the state passes and the state starts graph_compute expanded since the last call (a trusted plan-cache
// hit reuses its stored steps and counts none), over all backends
uint64_t spacemit_state_passes_take();
void     spacemit_state_passes_add(uint64_t n);
uint64_t spacemit_state_starts_take();
void     spacemit_state_starts_add(uint64_t n);

// A fused RMS_NORM + MUL pair, by graph structure and allocated buffer ranges: node ri of g is an RMS_NORM (F32 rows,
// not a view, not an output, passing its contract) whose sole consumer in g (with no views of it) is the next non-empty
// node mi > ri, an F32 MUL with mul->src[0] == rms and mul->src[1] != rms, passing both its contract and the plugin's
// rms_norm_mul.f32 supports check (FLAGOS_SPACEMIT_RMS_NORM_MUL), with contiguous F32 rows of matching ne[0] and
// ggml_can_repeat(w, rms). Buffer aliasing is checked: mul must not overlap w, and may overlap x only for exact
// row-aligned in-place execution. Then ri emits no step and mi runs rms_norm_mul.f32 on mul.
// Limit, as the other passes': a consumer of rms placed in another backend's split is not in g, so not seen.
bool spacemit_rms_norm_mul_pair(const spacemit_ops & ops, ggml_backend_buffer_type_t own_buft, const ggml_cgraph * g,
                                int ri, int * mi, const spacemit_graph_index * index = nullptr,
                                const spacemit_op * const * node_ops = nullptr);

// test-only: the RMS_NORM + MUL pairs graph_compute expanded since the last call (a trusted plan-cache hit reuses its
// stored steps and counts none), over all backends
uint64_t spacemit_rms_norm_mul_pairs_take();
void     spacemit_rms_norm_mul_pairs_add(uint64_t n);

// the kernels spacemit_ops_bind binds, each name once: every step of the contracts, then the passes' steps; *n their
// count. The loader refuses a plugin whose kernels() misses a required entry.
const char * const * spacemit_required_kernels(size_t * n);
