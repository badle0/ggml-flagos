// FlagOS provider for the SpacemiT K3 AI cores (A100, CPUs 8-15): thin adapter over core/flagos-core-backend.
// One IGPU device with a buffer type and a backend; the plugin (libflagos-provider-spacemit) holds the buffers,
// the kernels, and the launches on the AI cores.

#include "flagos-spacemit-api.h"
#include "flagos-spacemit-diagnostics.h"
#include "flagos-spacemit-loader.h"
#include "flagos-spacemit-ops.h"
#include "flagos-spacemit-plan.h"
#include "flagos-spacemit-stats.h"

#include "core/flagos-core-backend.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

constexpr uint64_t SPACEMIT_PROVIDER_ID      = 0x53504D5400000001ULL;  // "SPMT", 1
constexpr uint64_t SPACEMIT_DEVICE_UUID_HI   = 0x53504D544B330000ULL;  // "SPMTK3"
constexpr uint64_t SPACEMIT_DEVICE_UUID_LO   = 0x0000000041000002ULL;
constexpr uint64_t SPACEMIT_MEMORY_DOMAIN_ID = 0x53504D544B330001ULL;  // K3 DRAM, shared with the X100 cores
constexpr size_t   SPACEMIT_BUFFER_ALIGNMENT = 64;

constexpr int32_t SPACEMIT_STATE_NONE  = -1;
constexpr int32_t SPACEMIT_STATE_SKIP  = -2;
constexpr int32_t SPACEMIT_STATE_START = -3;

struct spacemit_stream_handle {
    spacemit_plugin_stream * stream = nullptr;
    spacemit_run_stats_store stats;
};

struct spacemit_plan_payload {
    std::vector<const spacemit_op *>  node_op;
    spacemit_graph_index              graph_index;
    std::vector<uint8_t>              conv_role;
    std::vector<int32_t>              state_role;
    std::vector<uint8_t>              rms_norm_mul_role;
    std::vector<spacemit_plugin_step> steps;
    std::vector<const char *>         names;
    size_t                            workspace_size = 0;
};

struct spacemit_adapter_context {
    std::string                     runtime;
    std::string                     target;
    uint32_t                        vector_bits         = 0;
    uint32_t                        n_ai_cores          = 0;
    spacemit_plugin *               plugin              = nullptr;
    const spacemit_plugin_v1 *      table               = nullptr;
    spacemit_plugin_device *        dev                 = nullptr;
    spacemit_run_stats_attach_fn    attach              = nullptr;
    spacemit_switches_generation_fn switches_generation = nullptr;
    spacemit_ops                    ops;
    flagos_core_device_context      core_dev;
};

std::mutex               g_mutex;
bool                     g_probed  = false;
bool                     g_present = false;
spacemit_adapter_context g_device;

const ggml_guid k_backend_guid = { 0x46, 0x6c, 0x61, 0x67, 0x4f, 0x53, 0x2d, 0x53,
                                   0x50, 0x4d, 0x54, 0x00, 0x00, 0x00, 0x00, 0x01 };

enum flagos_core_status to_core_status(enum spacemit_status s) {
    switch (s) {
        case SPACEMIT_STATUS_SUCCESS:          return FLAGOS_CORE_STATUS_SUCCESS;
        case SPACEMIT_STATUS_FAILED:           return FLAGOS_CORE_STATUS_FAILED;
        case SPACEMIT_STATUS_UNSUPPORTED:      return FLAGOS_CORE_STATUS_UNSUPPORTED;
        case SPACEMIT_STATUS_ALLOC_FAILED:     return FLAGOS_CORE_STATUS_ALLOC_FAILED;
        case SPACEMIT_STATUS_INVALID_ARGUMENT: return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    return FLAGOS_CORE_STATUS_FAILED;
}

bool data_ready(const ggml_tensor * node) {
    if (node->data == nullptr) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (node->src[i] != nullptr && node->src[i]->data == nullptr) {
            return false;
        }
    }
    return true;
}

//
// flagos_core_runtime_ops callbacks for SpacemiT K3
//

enum flagos_core_status rt_device_memory(void * p, void * dev, size_t * free, size_t * total) {
    auto * d = static_cast<spacemit_adapter_context *>(p);
    return to_core_status(d->table->device_memory(static_cast<spacemit_plugin_device *>(dev), free, total));
}

enum flagos_core_status rt_buffer_alloc(void * p, void * dev, size_t size, void ** out) {
    auto *                   d   = static_cast<spacemit_adapter_context *>(p);
    spacemit_plugin_buffer * buf = nullptr;
    const enum spacemit_status s = d->table->buffer_alloc(static_cast<spacemit_plugin_device *>(dev), size, &buf);
    *out                         = buf;
    return to_core_status(s);
}

void rt_buffer_free(void * p, void * buf) {
    auto * d = static_cast<spacemit_adapter_context *>(p);
    d->table->buffer_free(static_cast<spacemit_plugin_buffer *>(buf));
}

void * rt_buffer_base(void * p, void * buf) {
    auto * d = static_cast<spacemit_adapter_context *>(p);
    return d->table->buffer_base(static_cast<spacemit_plugin_buffer *>(buf));
}

enum flagos_core_status rt_buffer_clear(void * p, void * buf, uint8_t value, size_t) {
    auto * d = static_cast<spacemit_adapter_context *>(p);
    return to_core_status(d->table->buffer_clear(static_cast<spacemit_plugin_buffer *>(buf), value));
}

enum flagos_core_status rt_tensor_set(void * p, ggml_tensor * storage, const void * data, size_t soff, size_t sz) {
    auto * d = static_cast<spacemit_adapter_context *>(p);
    return to_core_status(d->table->tensor_set(storage, data, soff, sz));
}

enum flagos_core_status rt_tensor_get(void * p, const ggml_tensor * storage, void * data, size_t soff, size_t sz) {
    auto * d = static_cast<spacemit_adapter_context *>(p);
    return to_core_status(d->table->tensor_get(storage, data, soff, sz));
}

enum flagos_core_status rt_tensor_fill(void * p, ggml_tensor * storage, uint8_t val, size_t soff, size_t sz) {
    auto * d = static_cast<spacemit_adapter_context *>(p);
    return to_core_status(d->table->tensor_fill(storage, val, soff, sz));
}

uint32_t rt_tensor_layout(void * p, const ggml_tensor * t) {
    auto * d = static_cast<spacemit_adapter_context *>(p);
    return d->table->tensor_layout(t);
}

size_t rt_tensor_alloc_size(void * p, const ggml_tensor * t) {
    auto * d = static_cast<spacemit_adapter_context *>(p);
    return d->table->tensor_alloc_size(t);
}

enum flagos_core_status rt_stream_create(void * p, void * dev, void ** out) {
    auto *                   d      = static_cast<spacemit_adapter_context *>(p);
    spacemit_plugin_stream * stream = nullptr;
    const enum spacemit_status s =
        d->table->stream_create(static_cast<spacemit_plugin_device *>(dev), d->n_ai_cores, &stream);
    if (s != SPACEMIT_STATUS_SUCCESS || stream == nullptr) {
        return to_core_status(s != SPACEMIT_STATUS_SUCCESS ? s : SPACEMIT_STATUS_FAILED);
    }
    auto * sh  = new spacemit_stream_handle;
    sh->stream = stream;
    *out       = sh;
    return FLAGOS_CORE_STATUS_SUCCESS;
}

void rt_stream_destroy(void * p, void * stream) {
    auto * d  = static_cast<spacemit_adapter_context *>(p);
    auto * sh = static_cast<spacemit_stream_handle *>(stream);
    if (sh == nullptr) {
        return;
    }
    if (sh->stream != nullptr) {
        d->table->stream_destroy(sh->stream);
    }
    delete sh;
}

enum flagos_core_status rt_stream_synchronize(void * p, void * stream) {
    auto * d  = static_cast<spacemit_adapter_context *>(p);
    auto * sh = static_cast<spacemit_stream_handle *>(stream);
    return to_core_status(d->table->stream_synchronize(sh != nullptr ? sh->stream : nullptr));
}

bool rt_supports_op(void * p, const ggml_tensor * op) {
    auto * d = static_cast<spacemit_adapter_context *>(p);
    return spacemit_find_op(d->ops, op, &d->core_dev.buffer_type) != nullptr;
}

void * rt_plan_create(void *) {
    return new spacemit_plan_payload;
}

void rt_plan_destroy(void *, void * plan) {
    delete static_cast<spacemit_plan_payload *>(plan);
}

void rt_plan_reset(void *, void * plan) {
    auto * pl = static_cast<spacemit_plan_payload *>(plan);
    pl->steps.clear();
    pl->names.clear();
    pl->workspace_size = 0;
}

bool rt_plan_build(void * p, void * plan_opaque, ggml_cgraph * cgraph, bool want_names,
                   flagos_core_plan_summary * out) {
    auto * d  = static_cast<spacemit_adapter_context *>(p);
    auto * pl = static_cast<spacemit_plan_payload *>(plan_opaque);
    auto * bt = &d->core_dev.buffer_type;

    const int  n_nodes  = ggml_graph_n_nodes(cgraph);
    const auto computed = [](const ggml_tensor * node) {
        return !ggml_op_is_empty(node->op) && !ggml_is_empty(node) && (node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    };

    // Fail-closed contract check first (single pass also detects which fusion families exist in cgraph).
    pl->node_op.assign(static_cast<size_t>(n_nodes), nullptr);
    bool has_ssm_conv = false, has_fill = false, has_gdn = false, has_rms_norm = false;
    for (int i = 0; i < n_nodes; i++) {
        ggml_tensor * node = ggml_graph_node(cgraph, i);
        has_ssm_conv       = has_ssm_conv || node->op == GGML_OP_SSM_CONV;
        has_fill           = has_fill || node->op == GGML_OP_FILL;
        has_gdn            = has_gdn || node->op == GGML_OP_GATED_DELTA_NET;
        has_rms_norm       = has_rms_norm || node->op == GGML_OP_RMS_NORM;
        if (!computed(node)) {
            continue;
        }
        const spacemit_op * op = spacemit_find_op(d->ops, node, bt);
        if (op == nullptr) {
            GGML_LOG_ERROR("FlagOS SpacemiT: no kernel for %s (%s)\n", ggml_op_desc(node), node->name);
            return false;
        }
        if (!data_ready(node)) {
            GGML_LOG_ERROR("FlagOS SpacemiT: %s (%s) has an unallocated operand\n", ggml_op_desc(node), node->name);
            return false;
        }
        pl->node_op[i] = op;
    }

    const spacemit_graph_index * index = nullptr;
    if (has_ssm_conv || has_fill || has_gdn || has_rms_norm) {
        pl->graph_index.build(cgraph);
        index = &pl->graph_index;
    }
    const spacemit_op * const * node_ops = pl->node_op.data();

    uint64_t n_pairs = 0, n_passes = 0, n_starts = 0, n_rms_pairs = 0;
    pl->conv_role.clear();
    if (has_ssm_conv) {
        pl->conv_role.assign(static_cast<size_t>(n_nodes), 0);
        for (int i = 0; i < n_nodes; i++) {
            int si = -1;
            if (ggml_graph_node(cgraph, i)->op == GGML_OP_CONCAT && node_ops[i] != nullptr &&
                spacemit_conv_pair(d->ops, bt, cgraph, i, &si, index, node_ops) && node_ops[si] != nullptr &&
                pl->conv_role[si] == 0) {
                pl->conv_role[i]  = 1;
                pl->conv_role[si] = 2;
                n_pairs++;
            }
        }
    }

    pl->state_role.clear();
    if (has_fill || has_gdn) {
        pl->state_role.assign(static_cast<size_t>(n_nodes), SPACEMIT_STATE_NONE);
    }
    for (int i = 0; has_fill && i < n_nodes; i++) {
        int f = -1, r = -1;
        if (ggml_graph_node(cgraph, i)->op == GGML_OP_CPY && node_ops[i] != nullptr &&
            pl->state_role[i] == SPACEMIT_STATE_NONE &&
            spacemit_state_start(d->ops, bt, cgraph, i, &f, &r, index, node_ops) && node_ops[f] != nullptr &&
            node_ops[r] != nullptr && pl->state_role[f] == SPACEMIT_STATE_NONE &&
            pl->state_role[r] == SPACEMIT_STATE_NONE) {
            pl->state_role[i] = SPACEMIT_STATE_START;
            pl->state_role[f] = SPACEMIT_STATE_SKIP;
            pl->state_role[r] = SPACEMIT_STATE_SKIP;
            n_starts++;
        }
    }
    for (int i = 0; has_gdn && i < n_nodes; i++) {
        int c = -1;
        if (ggml_graph_node(cgraph, i)->op == GGML_OP_GATED_DELTA_NET && node_ops[i] != nullptr &&
            pl->state_role[i] == SPACEMIT_STATE_NONE &&
            spacemit_state_pass(d->ops, bt, cgraph, i, &c, index, node_ops) && node_ops[c] != nullptr &&
            pl->state_role[c] == SPACEMIT_STATE_NONE) {
            pl->state_role[i] = c;
            pl->state_role[c] = SPACEMIT_STATE_SKIP;
            n_passes++;
        }
    }

    pl->rms_norm_mul_role.clear();
    if (has_rms_norm) {
        pl->rms_norm_mul_role.assign(static_cast<size_t>(n_nodes), 0);
        for (int i = 0; i < n_nodes; i++) {
            int mi = -1;
            if (ggml_graph_node(cgraph, i)->op == GGML_OP_RMS_NORM && node_ops[i] != nullptr &&
                pl->rms_norm_mul_role[i] == 0 &&
                spacemit_rms_norm_mul_pair(d->ops, bt, cgraph, i, &mi, index, node_ops) && node_ops[mi] != nullptr &&
                pl->rms_norm_mul_role[mi] == 0) {
                pl->rms_norm_mul_role[i]  = 1;
                pl->rms_norm_mul_role[mi] = 2;
                n_rms_pairs++;
            }
        }
    }

    pl->steps.clear();
    pl->names.clear();
    pl->workspace_size = 0;
    const auto expand = [&](ggml_tensor * node, const spacemit_op * op, ggml_tensor * own) {
        for (uint32_t s = 0; s < op->n_steps; s++) {
            pl->steps.push_back({ op->steps[s]->fn, node });
            if (want_names) {
                pl->names.push_back(op->steps[s]->name);
            }
        }
        pl->workspace_size = std::max(pl->workspace_size, spacemit_op_workspace(op, own, d->n_ai_cores));
    };
    for (int i = 0; i < n_nodes; i++) {
        const spacemit_op * op = pl->node_op[i];
        if (op == nullptr) {
            continue;
        }
        ggml_tensor * node  = ggml_graph_node(cgraph, i);
        if (node->op == GGML_OP_MUL_MAT_ID && op->n_steps == 2 && d->ops.mmid_reuse.n_steps != 0) {
            int j = i + 1;
            while (j < n_nodes && pl->node_op[j] == nullptr) {
                ++j;
            }
            if (j < n_nodes && pl->node_op[j] == op &&
                spacemit_mmid_pair(d->ops, op, node, ggml_graph_node(cgraph, j))) {
                ggml_tensor * other = ggml_graph_node(cgraph, j);
                expand(node, op, node);
                expand(other, &d->ops.mmid_reuse, other);
                i = j;
                continue;
            }
        }
        const int32_t state = pl->state_role.empty() ? SPACEMIT_STATE_NONE : pl->state_role[i];
        if (state == SPACEMIT_STATE_SKIP) {
            continue;
        }
        if (state == SPACEMIT_STATE_START) {
            expand(node, &d->ops.state_start, node);
            continue;
        }
        if (state != SPACEMIT_STATE_NONE) {
            expand(ggml_graph_node(cgraph, state), &d->ops.state_direct, node);
            continue;
        }
        const uint8_t rms_role = pl->rms_norm_mul_role.empty() ? 0 : pl->rms_norm_mul_role[i];
        if (rms_role == 1) {
            continue;
        }
        if (rms_role == 2) {
            expand(node, &d->ops.rms_norm_mul, node);
            continue;
        }
        const uint8_t role = pl->conv_role.empty() ? 0 : pl->conv_role[i];
        expand(node, role == 1 ? &d->ops.conv_pair_concat : role == 2 ? &d->ops.conv_pair_ssm_conv : op, node);
    }
    spacemit_conv_pairs_add(n_pairs);
    spacemit_state_passes_add(n_passes);
    spacemit_state_starts_add(n_starts);
    spacemit_rms_norm_mul_pairs_add(n_rms_pairs);

    out->n_steps        = pl->steps.size();
    out->workspace_size = pl->workspace_size;
    out->has_names      = pl->names.size() == pl->steps.size();
    return true;
}

void rt_plan_diag_steps(void *, void * plan_opaque, std::vector<flagos_core_diag_step> & out) {
    const auto * pl = static_cast<const spacemit_plan_payload *>(plan_opaque);
    out             = spacemit_diag_steps_from(pl->steps, pl->names);
}

enum flagos_core_status rt_replay(void * p, void * stream_opaque, void * plan_opaque, size_t first, size_t count,
                                  void *, void * ws_base, size_t ws_size, uint32_t flags) {
    auto *         d        = static_cast<spacemit_adapter_context *>(p);
    auto *         sh       = static_cast<spacemit_stream_handle *>(stream_opaque);
    const auto *   pl       = static_cast<const spacemit_plan_payload *>(plan_opaque);
    const uint32_t sp_flags = (flags & FLAGOS_CORE_REPLAY_SYNC_LAUNCH) != 0 ? SPACEMIT_REPLAY_SYNC_LAUNCH : 0u;
    return to_core_status(d->table->replay(sh->stream, pl->steps.data() + first, static_cast<uint32_t>(count), ws_base,
                                           ws_size, sp_flags));
}

uint64_t rt_config_word(void * p) {
    auto * d = static_cast<spacemit_adapter_context *>(p);
    return d->switches_generation != nullptr ? d->switches_generation() : 0;
}

void rt_stats_attach(void * p, void * stream_opaque, flagos_core_run_stats * core_stats) {
    auto * d  = static_cast<spacemit_adapter_context *>(p);
    auto * sh = static_cast<spacemit_stream_handle *>(stream_opaque);
    if (d->attach == nullptr) {
        return;
    }
    if (core_stats != nullptr) {
        sh->stats.reset(core_stats->stride, core_stats->max_tiles);
        d->attach(sh->stream, &sh->stats);
    } else {
        d->attach(sh->stream, nullptr);
    }
}

void rt_stats_finish(void *, void * stream_opaque, flagos_core_run_stats * core_stats) {
    auto * sh = static_cast<spacemit_stream_handle *>(stream_opaque);
    if (core_stats != nullptr) {
        *core_stats = spacemit_run_stats_to_core(sh->stats);
    }
}

//
// probe
//

void spacemit_host_log(int level, const char * text) {
    ggml_log_internal((enum ggml_log_level) level, "%s\n", text);
}

bool spacemit_probe_impl(ggml_backend_reg_t owner_reg) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_probed) {
        return g_present;
    }
    g_probed = true;

    const char * disable = std::getenv("FLAGOS_SPACEMIT_DISABLE");
    if (disable != nullptr && std::strcmp(disable, "0") != 0) {
        GGML_LOG_INFO("FlagOS SpacemiT: provider disabled by FLAGOS_SPACEMIT_DISABLE\n");
        return false;
    }

    static std::string      plugin_dir;
    static spacemit_host_v1 host;
    const std::string       path = spacemit_plugin_default_path();
    const size_t            cut  = path.find_last_of('/');
    plugin_dir                   = cut != std::string::npos ? path.substr(0, cut) : std::string(".");
    host.struct_size             = sizeof(spacemit_host_v1);
    host.log                     = spacemit_host_log;
    host.plugin_dir              = plugin_dir.c_str();

    spacemit_plugin *          plugin     = nullptr;
    std::string                detail;
    size_t                     n_required = 0;
    const char * const *       required   = spacemit_required_kernels(&n_required);
    const spacemit_load_result loaded     = spacemit_plugin_load(nullptr, host, required, n_required, &plugin, &detail);
    if (loaded != spacemit_load_result::ok) {
        if (loaded == spacemit_load_result::no_device) {
            GGML_LOG_DEBUG("FlagOS SpacemiT: no device: %s (%s)\n", detail.c_str(), path.c_str());
        } else {
            GGML_LOG_WARN("FlagOS SpacemiT: the plugin %s was not loaded: %s\n", path.c_str(), detail.c_str());
        }
        return false;
    }

    const spacemit_plugin_v1 * table  = spacemit_plugin_table(plugin);
    spacemit_plugin_device *   pdev   = nullptr;
    enum spacemit_status       status = table->device_open(0, &pdev);
    if (status != SPACEMIT_STATUS_SUCCESS) {
        GGML_LOG_WARN("FlagOS SpacemiT: the plugin's device 0 did not open: %s\n", spacemit_status_name(status));
        spacemit_plugin_unload(plugin);
        return false;
    }
    spacemit_plugin_device_props props = {};
    props.struct_size                  = sizeof(props);
    status                             = table->device_props(pdev, &props);
    if (status != SPACEMIT_STATUS_SUCCESS) {
        GGML_LOG_WARN("FlagOS SpacemiT: the plugin's device properties are not available: %s\n",
                      spacemit_status_name(status));
        table->device_close(pdev);
        spacemit_plugin_unload(plugin);
        return false;
    }
    if (props.vector_bits == 0 || props.target == nullptr) {
        GGML_LOG_WARN("FlagOS SpacemiT: the plugin's device properties lack the vector width or the target\n");
        table->device_close(pdev);
        spacemit_plugin_unload(plugin);
        return false;
    }
    if (!spacemit_ops_bind(table, &g_device.ops, &detail)) {
        GGML_LOG_WARN("FlagOS SpacemiT: the plugin's kernels do not bind to the core's contracts: %s\n", detail.c_str());
        table->device_close(pdev);
        spacemit_plugin_unload(plugin);
        return false;
    }

    g_device.runtime     = props.runtime != nullptr ? props.runtime : "none";
    g_device.target      = props.target;
    g_device.vector_bits = props.vector_bits;
    g_device.n_ai_cores  = props.n_tiles;
    g_device.plugin      = plugin;
    g_device.table       = table;
    g_device.dev         = pdev;

    void * attach_sym = table->get_proc_address("spacemit_run_stats_attach");
    void * gen_sym    = table->get_proc_address("spacemit_switches_generation");
    static_assert(sizeof(g_device.attach) == sizeof(attach_sym), "function pointer size mismatch");
    static_assert(sizeof(g_device.switches_generation) == sizeof(gen_sym), "function pointer size mismatch");
    std::memcpy(&g_device.attach, &attach_sym, sizeof(g_device.attach));
    std::memcpy(&g_device.switches_generation, &gen_sym, sizeof(g_device.switches_generation));

    flagos_core_device_context & cd = g_device.core_dev;
    cd.name                         = "FlagOS:SpacemiT:0";
    cd.description                  = props.description != nullptr ? props.description : "";
    cd.buft_name                    = "FlagOS:SpacemiT";
    cd.log_prefix                   = "FlagOS SpacemiT";
    cd.ordinal                      = 0;
    cd.n_tiles                      = props.n_tiles;
    cd.dev_type                     = GGML_BACKEND_DEVICE_TYPE_IGPU;
    cd.buffer_alignment             = SPACEMIT_BUFFER_ALIGNMENT;
    std::memcpy(&cd.backend_guid, &k_backend_guid, sizeof(k_backend_guid));
    cd.mem_caps  = { /* .mmap_support = */ false, /* .buffer_from_host_ptr = */ false,
                     /* .accepts_host_buffers = */ true };
    cd.exec_caps = { /* .replay_is_synchronous = */ true,
                     /* .serialize_runs = */ true,
                     /* .async_ggml_cap = */ false,
                     /* .host_buffer_cap = */ false,
                     /* .events_cap = */ false,
                     /* .fast_async_host_input_cap = */ false,
                     /* .require_step_counters_for_stats = */ true };
    cd.provider_ctx = &g_device;
    cd.plugin_dev   = pdev;

    flagos_core_runtime_ops & rt = cd.ops;
    rt                           = {};
    rt.device_memory             = rt_device_memory;
    rt.buffer_alloc              = rt_buffer_alloc;
    rt.buffer_free               = rt_buffer_free;
    rt.buffer_base        = rt_buffer_base;
    rt.buffer_clear       = rt_buffer_clear;
    rt.tensor_set         = rt_tensor_set;
    rt.tensor_get         = rt_tensor_get;
    rt.tensor_fill        = rt_tensor_fill;
    rt.tensor_layout      = rt_tensor_layout;
    rt.tensor_alloc_size  = rt_tensor_alloc_size;
    rt.stream_create      = rt_stream_create;
    rt.stream_destroy     = rt_stream_destroy;
    rt.stream_synchronize = rt_stream_synchronize;
    rt.supports_op        = rt_supports_op;
    rt.plan_create        = rt_plan_create;
    rt.plan_destroy       = rt_plan_destroy;
    rt.plan_reset         = rt_plan_reset;
    rt.plan_build         = rt_plan_build;
    rt.plan_diag_steps    = rt_plan_diag_steps;
    rt.replay             = rt_replay;
    rt.config_word        = g_device.switches_generation != nullptr ? rt_config_word : nullptr;
    rt.stats_attach       = g_device.attach != nullptr ? rt_stats_attach : nullptr;
    rt.stats_finish       = g_device.attach != nullptr ? rt_stats_finish : nullptr;
    rt.step_label         = spacemit_step_label;

    if (!flagos_core_device_init(&cd, owner_reg)) {
        GGML_LOG_WARN("FlagOS SpacemiT: failed to initialize shared core device\n");
        table->device_close(pdev);
        spacemit_plugin_unload(plugin);
        return false;
    }

    g_present = true;
    return true;
}

//
// flagos_provider_v1 callbacks
//

bool spacemit_probe(ggml_backend_reg_t owner_reg) {
    return spacemit_probe_impl(owner_reg);
}

size_t spacemit_device_count() {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_present ? 1 : 0;
}

ggml_backend_dev_t spacemit_device_get(size_t index) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_present && index == 0 ? &g_device.core_dev.device : nullptr;
}

bool spacemit_device_identity(size_t index, flagos_device_identity * identity) {
    if (identity == nullptr || index != 0) {
        return false;
    }
    *identity = {
        /* .provider_id      = */ SPACEMIT_PROVIDER_ID,
        /* .uuid_hi          = */ SPACEMIT_DEVICE_UUID_HI,
        /* .uuid_lo          = */ SPACEMIT_DEVICE_UUID_LO,
        /* .memory_domain_id = */ SPACEMIT_MEMORY_DOMAIN_ID,
        /* .ordinal          = */ 0,
    };
    return true;
}

bool spacemit_device_caps(size_t index, flagos_device_caps * caps) {
    if (caps == nullptr || index != 0) {
        return false;
    }
    *caps = {
        /* .kind       = */ flagos_provider_kind::cpu_accelerator,
        /* .memory     = */ FLAGOS_MEMORY_HOST_VISIBLE | FLAGOS_MEMORY_UNIFIED_COHERENT,
        /* .execution  = */ 0,
        /* .aot_format = */ nullptr,
    };
    return true;
}

bool spacemit_device_profile(size_t index, flagos_device_profile * profile) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (profile == nullptr || index != 0 || !g_present) {
        return false;
    }
    *profile                   = {};
    profile->struct_size       = sizeof(flagos_device_profile);
    profile->version           = 1;
    profile->engine            = flagos_engine_kind::cpu;
    profile->features          = FLAGOS_FEATURE_SIMD | FLAGOS_FEATURE_FP16 | FLAGOS_FEATURE_INT8 |
                                 FLAGOS_FEATURE_MATRIX | FLAGOS_FEATURE_UNIFIED_MEMORY;
    profile->vector_bits       = g_device.vector_bits;
    profile->lane_count        = g_device.vector_bits / 32;
    profile->concurrency       = g_device.n_ai_cores;
    profile->memory_domain_id  = SPACEMIT_MEMORY_DOMAIN_ID;
    profile->vendor            = "SpacemiT";
    profile->architecture      = "a100";
    profile->microarchitecture = "rvv1024-ime2";
    profile->target            = g_device.target.c_str();
    profile->runtime           = g_device.runtime.c_str();
    profile->aot_format        = nullptr;
    return flagos_device_profile_is_valid(profile);
}

bool spacemit_is_backend(ggml_backend_t backend) {
    return flagos_core_is_backend(&g_device.core_dev, backend);
}

bool spacemit_set_device(size_t index) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_present && index == 0;
}

int spacemit_get_device() {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_present ? 0 : -1;
}

int spacemit_score() {
    return spacemit_probe_impl(nullptr) ? 1 : 0;
}

}  // namespace

std::string spacemit_step_label(const std::vector<flagos_core_diag_step> & steps, size_t i) {
    const flagos_core_diag_step & step = steps[i];
    const char * const            name = step.name != nullptr ? step.name : "";
    const ggml_tensor *           n    = step.node;
    const long long               r    = static_cast<long long>(ggml_nrows(n));
    char                          buf[192];
    switch (n->op) {
        case GGML_OP_MUL_MAT:
            std::snprintf(buf, sizeof(buf), "MUL_MAT.%s %s %s m%lld",
                          std::strcmp(name, "mul_mat.quantize") == 0     ? "quantize" :
                          std::strcmp(name, "mul_mat.gemm") == 0         ? "gemm" :
                          std::strcmp(name, "mul_mat.f16.products") == 0 ? "f16.products" :
                          std::strcmp(name, "mul_mat.f16.sum") == 0      ? "f16.sum" :
                          std::strncmp(name, "mul_mat.", 8) == 0         ? name + 8 :
                                                                           name,
                          flagos_core_tensor_role(n->src[0]).c_str(), ggml_type_name(n->src[0]->type),
                          static_cast<long long>(ggml_nrows(n->src[1])));
            break;
        case GGML_OP_MUL_MAT_ID:
            std::snprintf(buf, sizeof(buf), "MUL_MAT_ID.%s r%lld",
                          std::strcmp(name, "mul_mat_id.quantize") == 0 ? "quantize" : "gemm", r);
            break;
        case GGML_OP_RMS_NORM:
            {
                std::string role = "-";
                for (size_t j = i + 1; j < steps.size() && j <= i + 8; j++) {
                    if (steps[j].node->op == GGML_OP_MUL && steps[j].node->src[0] == n) {
                        role = flagos_core_tensor_role(steps[j].node->src[1]);
                        break;
                    }
                }
                std::snprintf(buf, sizeof(buf), "RMS_NORM %s r%lld", role.c_str(), r);
                break;
            }
        case GGML_OP_MUL:
            if (std::strcmp(name, "rms_norm_mul.f32") == 0) {
                std::snprintf(buf, sizeof(buf), "RMS_NORM_MUL %s r%lld", flagos_core_tensor_role(n->src[1]).c_str(), r);
            } else {
                std::snprintf(buf, sizeof(buf), "MUL %s r%lld", flagos_core_tensor_role(n->src[1]).c_str(), r);
            }
            break;
        case GGML_OP_ROPE:
            std::snprintf(buf, sizeof(buf), "ROPE %s r%lld",
                          n->src[0]->op == GGML_OP_MUL ? flagos_core_tensor_role(n->src[0]->src[1]).c_str() : "-", r);
            break;
        case GGML_OP_SET_ROWS:
            std::snprintf(buf, sizeof(buf), "SET_ROWS %s r%lld", flagos_core_tensor_role(n->src[2]).c_str(),
                          static_cast<long long>(ggml_nrows(n->src[0])));
            break;
        case GGML_OP_ADD:
            {
                std::string role = "-";
                for (int k = 0; k < 2 && role == "-"; k++) {
                    const ggml_tensor * s = n->src[k];
                    if (s->op == GGML_OP_GET_ROWS) {
                        s = s->src[0];
                    }
                    if (s->op == GGML_OP_MUL_MAT) {
                        role = "after " + flagos_core_tensor_role(s->src[0]);
                    }
                }
                std::snprintf(buf, sizeof(buf), "ADD %s r%lld", role.c_str(), r);
                break;
            }
        case GGML_OP_GLU:
            std::snprintf(buf, sizeof(buf), "GLU %s r%lld", ggml_glu_op_name(ggml_get_glu_op(n)), r);
            break;
        case GGML_OP_GET_ROWS:
            if (std::strcmp(name, "get_rows.quant") == 0) {
                std::snprintf(buf, sizeof(buf), "GET_ROWS %s %s r%lld", flagos_core_tensor_role(n->src[0]).c_str(),
                              ggml_type_name(n->src[0]->type), r);
            } else {
                std::snprintf(buf, sizeof(buf), "GET_ROWS r%lld", r);
            }
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            std::snprintf(buf, sizeof(buf), "FLASH_ATTN_EXT.%s q%lld kv%lld",
                          std::strcmp(name, "flash_attn") == 0              ? "one-step" :
                          std::strcmp(name, "flash_attn.split.merge") == 0  ? "merge" :
                          std::strcmp(name, "flash_attn.kvh.partial") == 0  ? "kvh-partial" :
                          std::strcmp(name, "flash_attn.kvh.merge") == 0    ? "kvh-merge" :
                          std::strcmp(name, "flash_attn.ime2.prepack") == 0 ? "ime2-prepack" :
                          std::strcmp(name, "flash_attn.ime2.tiled") == 0   ? "ime2-tiled" :
                                                                              "partial",
                          static_cast<long long>(n->src[0]->ne[1]), static_cast<long long>(n->src[1]->ne[1]));
            break;
        case GGML_OP_CONCAT:
            std::snprintf(buf, sizeof(buf), "CONCAT%s r%lld", std::strcmp(name, "concat.f32.tail") == 0 ? ".tail" : "",
                          r);
            break;
        case GGML_OP_SSM_CONV:
            std::snprintf(buf, sizeof(buf), "SSM_CONV%s r%lld",
                          std::strcmp(name, "ssm_conv.f32.stashed") == 0 ? ".stashed" : "", r);
            break;
        case GGML_OP_CPY:
            if (std::strcmp(name, "gated_delta_net.f32.direct") == 0) {
                std::snprintf(buf, sizeof(buf), "GATED_DELTA_NET.direct r%lld",
                              static_cast<long long>(ggml_nrows(n->src[0]->view_src)));
            } else {
                std::snprintf(buf, sizeof(buf), "CPY%s r%lld",
                              std::strcmp(name, "cpy.f32.state_start") == 0 ? ".state_start" : "", r);
            }
            break;
        default:
            std::snprintf(buf, sizeof(buf), "%s r%lld", ggml_op_name(n->op), r);
            break;
    }
    return buf;
}

const spacemit_plugin * spacemit_device_plugin(ggml_backend_dev_t dev) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return dev == &g_device.core_dev.device ? g_device.plugin : nullptr;
}

spacemit_plugin_device * spacemit_device_plugin_device(ggml_backend_dev_t dev) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return dev == &g_device.core_dev.device ? g_device.dev : nullptr;
}

const flagos_provider_v1 * flagos_spacemit_provider() {
    static const flagos_provider_v1 provider = {
        /* .api_version        = */ FLAGOS_PROVIDER_API_VERSION,
        /* .struct_size        = */ sizeof(flagos_provider_v1),
        /* .identity           = */ { SPACEMIT_PROVIDER_ID, "SpacemiT", 1 },
        /* .probe              = */ spacemit_probe,
        /* .device_count       = */ spacemit_device_count,
        /* .device_get         = */ spacemit_device_get,
        /* .device_identity    = */ spacemit_device_identity,
        /* .device_caps        = */ spacemit_device_caps,
        /* .is_backend         = */ spacemit_is_backend,
        /* .set_device         = */ spacemit_set_device,
        /* .get_device         = */ spacemit_get_device,
        /* .score              = */ spacemit_score,
        /* .get_device_profile = */ spacemit_device_profile,
    };
    return &provider;
}
