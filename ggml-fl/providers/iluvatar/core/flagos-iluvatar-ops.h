#pragma once

#include "flagos-iluvatar-manifest.h"
#include "flagos-iluvatar-plugin.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct iluvatar_bound_kernel {
    iluvatar_manifest_kernel spec;
    iluvatar_plugin_module * mod    = nullptr;
    iluvatar_plugin_kernel * kernel = nullptr;
    uint64_t                 id_num = 0;
};

struct iluvatar_rope_table_key {
    int32_t  n_dims        = 0;
    uint32_t freq_base_b   = 0;
    uint32_t freq_scale_b  = 0;
    uint32_t ext_factor_b  = 0;
    uint32_t attn_factor_b = 0;
    uint32_t beta_fast_b   = 0;
    uint32_t beta_slow_b   = 0;
    int32_t  n_ctx_orig    = 0;
    int32_t  truncate      = 1;

    bool operator==(const iluvatar_rope_table_key & o) const {
        return n_dims == o.n_dims && freq_base_b == o.freq_base_b && freq_scale_b == o.freq_scale_b &&
               ext_factor_b == o.ext_factor_b && attn_factor_b == o.attn_factor_b &&
               beta_fast_b == o.beta_fast_b && beta_slow_b == o.beta_slow_b &&
               n_ctx_orig == o.n_ctx_orig && truncate == o.truncate;
    }
};

struct iluvatar_rope_table_key_hash {
    size_t operator()(const iluvatar_rope_table_key & k) const noexcept {
        uint64_t h = 1469598103934665603ULL;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix(static_cast<uint64_t>(k.n_dims));
        mix(k.freq_base_b);
        mix(k.freq_scale_b);
        mix(k.ext_factor_b);
        mix(k.attn_factor_b);
        mix(k.beta_fast_b);
        mix(k.beta_slow_b);
        mix(static_cast<uint64_t>(k.n_ctx_orig));
        mix(static_cast<uint64_t>(k.truncate));
        return static_cast<size_t>(h);
    }
};

struct iluvatar_rope_table_entry {
    iluvatar_plugin_buffer * cos_buf      = nullptr;
    iluvatar_plugin_buffer * sin_buf      = nullptr;
    iluvatar_plugin_buffer * cos_sin_buf  = nullptr;  // packed [max_pos, n_dims] for M-RoPE / IMRoPE
    uint64_t                 cos_addr     = 0;
    uint64_t                 sin_addr     = 0;
    uint64_t                 cos_sin_addr = 0;
    int32_t                  max_pos      = 0;
    int32_t                  half_dim     = 0;
};

// Device-owned helper buffers and runtime autotune winner cache.
struct iluvatar_runtime_resources {
    const iluvatar_plugin_v1 * table                  = nullptr;
    iluvatar_plugin_device *   dev                    = nullptr;
    iluvatar_plugin_buffer *   zero_buf               = nullptr;
    uint64_t                   zero_addr              = 0;
    // Static identity metadata buffers for dense W4A16/W8A16 MUL_MAT via fused_moe_kernel_gptq_awq
    // (zero per-launch alignment overhead and 100% CoreX graph-capture compatible).
    iluvatar_plugin_buffer *   dense_sorted_ids_buf   = nullptr;
    uint64_t                   dense_sorted_ids_addr  = 0;
    iluvatar_plugin_buffer *   dense_expert_ids_buf   = nullptr;
    uint64_t                   dense_expert_ids_addr  = 0;
    iluvatar_plugin_buffer *   dense_num_padded_buf   = nullptr;
    uint64_t                   dense_num_padded_addr  = 0;
    int32_t                    dense_max_tokens       = 0;
    int32_t                    default_max_pos        = 40960;

    mutable std::mutex                                                                     mu;
    std::unordered_map<iluvatar_rope_table_key, iluvatar_rope_table_entry, iluvatar_rope_table_key_hash> rope_tables;
    // Key: "v2|<arch>|<bundle_sha16>|<tune_group>|<shape_key>|s<stride_hash>" -> winning kernel id
    std::unordered_map<std::string, std::string>                                           autotune_cache;
    std::string                                                                            autotune_cache_path;
    std::string                                                                            cache_arch;
    std::string                                                                            cache_bundle_tag;

    // Read-only pre-sorted kernel lookup index built once at device init to avoid O(N_kernels) scans per op.
    std::array<std::vector<const iluvatar_bound_kernel *>, GGML_OP_COUNT>                  op_kernels;
    std::unordered_map<std::string, std::vector<const iluvatar_bound_kernel *>>            attn_variant_kernels;
    bool                                                                                   kernel_index_ready = false;
};

enum class iluvatar_autotune_mode {
    off,
    auto_mode,
    on,
};

iluvatar_autotune_mode iluvatar_get_autotune_mode();

// Ensures a cached device cos/sin table exists for the requested ggml ROPE parameters.
bool iluvatar_get_or_create_rope_table(iluvatar_runtime_resources * res, const ggml_tensor * node,
                                       uint64_t * out_cos_addr, uint64_t * out_sin_addr, int64_t * out_stride_s);

// Ensures a cached packed [max_pos, n_dims] ([cos, sin]) table exists for M-RoPE / IMRoPE.
bool iluvatar_get_or_create_mrope_cache(iluvatar_runtime_resources * res, const ggml_tensor * node,
                                        uint64_t * out_cos_sin_addr);

void iluvatar_runtime_resources_build_index(iluvatar_runtime_resources * res,
                                            const std::vector<iluvatar_bound_kernel> & kernels);
void iluvatar_runtime_resources_load_cache(iluvatar_runtime_resources * res);
void iluvatar_runtime_resources_save_winner(iluvatar_runtime_resources * res, const std::string & cache_key,
                                            const std::string & kernel_id);
void iluvatar_runtime_resources_destroy(iluvatar_runtime_resources * res);

struct iluvatar_plan_step {
    iluvatar_launch_desc launch = {};
};

struct iluvatar_ws_patch {
    int32_t arg_idx = -1;
    size_t  ws_off  = 0;
};

static constexpr size_t ILUVATAR_MAX_WS_PATCHES = 12;

struct iluvatar_plan_step_meta {
    const ggml_tensor *           node                = nullptr;
    const iluvatar_bound_kernel * bound               = nullptr;
    const char *                  label               = "";
    uint64_t                      id_num              = 0;
    size_t                        arg_offset          = 0;
    uint32_t                      n_args              = 0;
    uint32_t                      n_ws_patches        = 0;
    iluvatar_ws_patch             ws_patches[ILUVATAR_MAX_WS_PATCHES];
    int32_t                       global_scratch_idx  = -1;
    int32_t                       profile_scratch_idx = -1;
    size_t                        global_scratch_off  = 0;
    size_t                        profile_scratch_off = 0;
};

// Candidate launch for C++ runtime cuEvent autotuning (multi-config tune.group).
struct iluvatar_tune_candidate_plan {
    const iluvatar_bound_kernel * bound               = nullptr;
    iluvatar_launch_desc          launch              = {};
    std::vector<iluvatar_launch_arg> args;
    uint32_t                      n_ws_patches        = 0;
    iluvatar_ws_patch             ws_patches[ILUVATAR_MAX_WS_PATCHES];
    int32_t                       global_scratch_idx  = -1;
    int32_t                       profile_scratch_idx = -1;
    size_t                        global_scratch_off  = 0;
    size_t                        profile_scratch_off = 0;
};

struct iluvatar_pending_tune {
    size_t                                     step_idx = 0;
    std::string                                cache_key;  // "v2|<arch>|<bundle_sha16>|<tune_group>|<shape_key>|s<stride_hash>"
    std::vector<iluvatar_tune_candidate_plan>  candidates;
};

// Graph-level plan-build state for persistent workspace slicing and cross-node cache reuse
// (activation dtype casts and prefill_v2 mask schedules) with strict write-overlap invalidation.
struct iluvatar_plan_build_state {
    size_t         persistent_ws_end = 0;

    bool           has_cast       = false;
    uint64_t       cast_src_addr  = 0;
    size_t         cast_src_bytes = 0;
    enum ggml_type cast_src_dt    = GGML_TYPE_COUNT;
    enum ggml_type cast_dst_dt    = GGML_TYPE_COUNT;
    int64_t        cast_ne        = 0;
    size_t         cast_ws_off    = 0;
    size_t         cast_ws_cap    = 0;

    bool           has_mask_sched       = false;
    uint64_t       mask_addr            = 0;
    size_t         mask_bytes           = 0;
    enum ggml_type mask_dt              = GGML_TYPE_COUNT;
    int64_t        mask_s1              = 0;
    int64_t        mask_q_ctx           = 0;
    int64_t        mask_kv_ctx          = 0;
    uint32_t       mask_tile_m          = 0;
    uint32_t       mask_tile_n          = 0;
    size_t         mask_zero_range_off  = 0;
    size_t         mask_partial_idx_off = 0;
    size_t         mask_zero_range_cap  = 0;
    size_t         mask_partial_idx_cap = 0;
};

// Returns true iff `op` is supported by the bound FlagGems AOT kernels.
bool iluvatar_supports_op(const std::vector<iluvatar_bound_kernel> & kernels,
                          ggml_backend_buffer_type_t own_buft, const ggml_tensor * op,
                          const iluvatar_runtime_resources * res = nullptr);

// Appends one or more executable plan steps for `node` (and any runtime autotune candidates).
bool iluvatar_plan_append_node(const std::vector<iluvatar_bound_kernel> & kernels,
                               iluvatar_runtime_resources * res, ggml_backend_buffer_type_t own_buft,
                               const ggml_tensor * node, size_t buffer_alignment,
                               std::vector<iluvatar_plan_step> & out_steps,
                               std::vector<iluvatar_launch_arg> & out_args,
                               std::vector<iluvatar_plan_step_meta> & out_meta,
                               std::vector<iluvatar_pending_tune> & out_pending_tunes, size_t * out_node_ws,
                               iluvatar_plan_build_state * plan_state = nullptr);
