// FlagOS provider for the Iluvatar BI-V150 GPU: thin adapter over core/flagos-core-backend.
// Loads libflagos-provider-iluvatar via dlopen and dispatches FlagTree AOT cubin kernels
// described by manifest.json through the frozen C11 typed-launch ABI v1.

#include "flagos-iluvatar-api.h"
#include "flagos-iluvatar-ext.h"
#include "flagos-iluvatar-loader.h"
#include "flagos-iluvatar-manifest.h"
#include "flagos-iluvatar-ops.h"
#include "flagos-iluvatar-plugin.h"
#include "flagos-iluvatar-weights.h"

#include "core/flagos-core-backend.h"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace {

constexpr uint64_t ILUVATAR_PROVIDER_ID       = 0x494C555600000001ULL;  // "ILUV", 1
constexpr uint64_t ILUVATAR_DEFAULT_UUID_HI   = 0x494C555642495631ULL;  // "ILUVBIV1"
constexpr uint64_t ILUVATAR_DEFAULT_UUID_LO   = 0x0000000000000150ULL;
constexpr uint64_t ILUVATAR_MEMORY_DOMAIN_ID  = 0x494C555600010000ULL;
constexpr size_t   ILUVATAR_BUFFER_ALIGNMENT  = 256;

const ggml_guid k_backend_guid = { 0x46, 0x6c, 0x61, 0x67, 0x4f, 0x53, 0x2d, 0x49,
                                   0x4c, 0x55, 0x56, 0x00, 0x00, 0x00, 0x00, 0x01 };

enum class iluvatar_graph_capture_mode {
    off,
    auto_mode,
    on,
};

iluvatar_graph_capture_mode get_graph_capture_mode() {
    const char * v = std::getenv("GGML_FLAGOS_GRAPH_CAPTURE");
    if (v == nullptr || v[0] == '\0' || std::strcmp(v, "auto") == 0 || std::strcmp(v, "AUTO") == 0) {
        return iluvatar_graph_capture_mode::auto_mode;
    }
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0 ||
        std::strcmp(v, "false") == 0) {
        return iluvatar_graph_capture_mode::off;
    }
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0 ||
        std::strcmp(v, "true") == 0) {
        return iluvatar_graph_capture_mode::on;
    }
    static std::string last_warned;
    if (last_warned != v) {
        last_warned = v;
        GGML_LOG_WARN("FlagOS Iluvatar: GGML_FLAGOS_GRAPH_CAPTURE=%s is not auto, on, or off; using auto\n", v);
    }
    return iluvatar_graph_capture_mode::auto_mode;
}

struct iluvatar_stream_wrap {
    iluvatar_plugin_stream *             stream          = nullptr;
    uint64_t                             stream_id       = 0;
    flagos_core_run_stats *              attached_stats  = nullptr;
    std::vector<iluvatar_plugin_event *> events;
    size_t                               executed_steps  = 0;
    size_t                               recorded_steps  = 0;
    uint64_t                             launches_issued = 0;
    uint64_t                             graph_captures  = 0;
    uint64_t                             graph_replays   = 0;
    double                               host_launch_us  = 0.0;
};

struct iluvatar_plan_payload {
    std::vector<iluvatar_plan_step>      steps;
    std::vector<iluvatar_launch_arg>     args;
    std::vector<iluvatar_plan_step_meta> meta;
    std::vector<iluvatar_pending_tune>   pending_tunes;
    size_t                               workspace_size     = 0;
    iluvatar_plugin_graph_exec *         captured_exec      = nullptr;
    uint64_t                             captured_stream_id = 0;
    uint64_t                             captured_ws_addr   = 0;
    uint32_t                             replay_count       = 0;
    bool                                 capture_failed     = false;
};

struct iluvatar_alloc_record {
    iluvatar_plugin_buffer * buf  = nullptr;
    size_t                   size = 0;
};

struct iluvatar_adapter_context {
    iluvatar_plugin *                         plugin      = nullptr;
    const iluvatar_plugin_v1 *                table       = nullptr;
    const iluvatar_profile_v1 *               profile     = nullptr;
    const iluvatar_graph_v1 *                 graph       = nullptr;
    const iluvatar_graph_stats_v1 *           graph_stats = nullptr;
    iluvatar_plugin_device *                  dev      = nullptr;
    iluvatar_device_info                      dev_info = {};
    std::string                               runtime;
    std::string                               arch;
    std::string                               target;
    std::vector<iluvatar_bound_kernel>        kernels;
    iluvatar_runtime_resources                resources;
    flagos_core_device_context                core_dev;
    std::mutex                                alloc_mu;
    std::map<uintptr_t, iluvatar_alloc_record> allocs;
};

std::mutex               g_mutex;
std::atomic<uint64_t>    g_next_stream_id{ 1 };
bool                     g_probed  = false;
bool                     g_present = false;
iluvatar_adapter_context g_device;

void invalidate_plan_graph(const iluvatar_graph_v1 * graph, iluvatar_plan_payload * pl) {
    if (pl == nullptr) {
        return;
    }
    if (pl->captured_exec != nullptr && graph != nullptr) {
        graph->graph_destroy(pl->captured_exec);
    }
    pl->captured_exec      = nullptr;
    pl->captured_stream_id = 0;
    pl->captured_ws_addr   = 0;
    pl->replay_count       = 0;
    pl->capture_failed     = false;
}

enum flagos_core_status to_core_status(enum iluvatar_status s) {
    switch (s) {
        case ILUVATAR_STATUS_SUCCESS:          return FLAGOS_CORE_STATUS_SUCCESS;
        case ILUVATAR_STATUS_FAILED:           return FLAGOS_CORE_STATUS_FAILED;
        case ILUVATAR_STATUS_UNSUPPORTED:      return FLAGOS_CORE_STATUS_UNSUPPORTED;
        case ILUVATAR_STATUS_ALLOC_FAILED:     return FLAGOS_CORE_STATUS_ALLOC_FAILED;
        case ILUVATAR_STATUS_INVALID_ARGUMENT: return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    return FLAGOS_CORE_STATUS_FAILED;
}

bool data_ready(const ggml_tensor * node) {
    if (node->data == nullptr) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (node->src[i] != nullptr && node->src[i]->data == nullptr) {
            return false;
        }
    }
    return true;
}

//
// flagos_core_runtime_ops callbacks for Iluvatar BI-V150
//

enum flagos_core_status rt_device_memory(void * p, void * dev, size_t * free_mem, size_t * total_mem) {
    auto * d = static_cast<iluvatar_adapter_context *>(p);
    return to_core_status(d->table->device_memory(static_cast<iluvatar_plugin_device *>(dev), free_mem, total_mem));
}

enum flagos_core_status rt_buffer_alloc(void * p, void * dev, size_t size, void ** out) {
    auto *                     d   = static_cast<iluvatar_adapter_context *>(p);
    iluvatar_plugin_buffer *   buf = nullptr;
    const enum iluvatar_status s   = d->table->buffer_alloc(static_cast<iluvatar_plugin_device *>(dev), size, &buf);
    if (s == ILUVATAR_STATUS_SUCCESS && buf != nullptr && size > 0) {
        void * base = d->table->buffer_base(buf);
        if (base != nullptr) {
            std::lock_guard<std::mutex> lock(d->alloc_mu);
            d->allocs[reinterpret_cast<uintptr_t>(base)] = { buf, size };
        }
    }
    *out = buf;
    return to_core_status(s);
}

void rt_buffer_free(void * p, void * buf) {
    auto * d    = static_cast<iluvatar_adapter_context *>(p);
    auto * pbuf = static_cast<iluvatar_plugin_buffer *>(buf);
    if (pbuf != nullptr) {
        void * base = d->table->buffer_base(pbuf);
        if (base != nullptr) {
            std::lock_guard<std::mutex> lock(d->alloc_mu);
            d->allocs.erase(reinterpret_cast<uintptr_t>(base));
        }
    }
    d->table->buffer_free(pbuf);
}

bool resolve_device_alloc(iluvatar_adapter_context * d, const void * ptr, size_t len,
                          iluvatar_plugin_buffer ** out_buf, size_t * out_off) {
    if (d == nullptr || ptr == nullptr || out_buf == nullptr || out_off == nullptr) {
        return false;
    }
    const uintptr_t             addr = reinterpret_cast<uintptr_t>(ptr);
    std::lock_guard<std::mutex> lock(d->alloc_mu);
    auto                        it = d->allocs.upper_bound(addr);
    if (it == d->allocs.begin()) {
        return false;
    }
    --it;
    const uintptr_t               base = it->first;
    const iluvatar_alloc_record & rec  = it->second;
    if (addr < base) {
        return false;
    }
    const size_t off = static_cast<size_t>(addr - base);
    if (off > rec.size || len > rec.size - off) {
        return false;
    }
    *out_buf = rec.buf;
    *out_off = off;
    return true;
}

uint32_t rt_tensor_layout(void *, const ggml_tensor * t) {
    return static_cast<uint32_t>(iluvatar_tensor_layout(t));
}

size_t rt_tensor_alloc_size(void *, const ggml_tensor * t) {
    return iluvatar_tensor_alloc_size(t);
}

enum flagos_core_status rt_tensor_set(void * p, ggml_tensor * storage, const void * data, size_t soff, size_t sz) {
    auto * d = static_cast<iluvatar_adapter_context *>(p);
    if (d == nullptr || storage == nullptr || storage->data == nullptr || data == nullptr) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    if (sz == 0) {
        return FLAGOS_CORE_STATUS_SUCCESS;
    }
    iluvatar_weight_geometry geom;
    if (!iluvatar_tensor_weight_geometry(storage, &geom)) {
        iluvatar_plugin_buffer * buf     = nullptr;
        size_t                   buf_off = 0;
        if (!resolve_device_alloc(d, storage->data, soff + sz, &buf, &buf_off)) {
            return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
        }
        return to_core_status(d->table->mem_write(buf, buf_off + soff, data, sz));
    }
    const size_t logical_bytes = ggml_nbytes(storage);
    if (soff > logical_bytes || sz > logical_bytes - soff) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    iluvatar_plugin_buffer * buf     = nullptr;
    size_t                   buf_off = 0;
    if (!resolve_device_alloc(d, storage->data, geom.alloc_bytes, &buf, &buf_off)) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    std::vector<uint8_t> packed(geom.alloc_bytes);
    if (soff == 0 && sz == logical_bytes) {
        if (!iluvatar_weight_pack(geom, data, packed.data())) {
            return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
        }
        return to_core_status(d->table->mem_write(buf, buf_off, packed.data(), packed.size()));
    }
    // Partial update: read current packed storage, unpack, patch logical slice, repack, and write back.
    const enum iluvatar_status rd = d->table->mem_read(buf, buf_off, packed.data(), packed.size());
    if (rd != ILUVATAR_STATUS_SUCCESS) {
        return to_core_status(rd);
    }
    std::vector<uint8_t> whole(logical_bytes);
    if (!iluvatar_weight_unpack(geom, packed.data(), whole.data())) {
        return FLAGOS_CORE_STATUS_FAILED;
    }
    std::memcpy(whole.data() + soff, data, sz);
    if (!iluvatar_weight_pack(geom, whole.data(), packed.data())) {
        return FLAGOS_CORE_STATUS_FAILED;
    }
    return to_core_status(d->table->mem_write(buf, buf_off, packed.data(), packed.size()));
}

enum flagos_core_status rt_tensor_get(void * p, const ggml_tensor * storage, void * data, size_t soff, size_t sz) {
    auto * d = static_cast<iluvatar_adapter_context *>(p);
    if (d == nullptr || storage == nullptr || storage->data == nullptr || data == nullptr) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    if (sz == 0) {
        return FLAGOS_CORE_STATUS_SUCCESS;
    }
    iluvatar_weight_geometry geom;
    if (!iluvatar_tensor_weight_geometry(storage, &geom)) {
        iluvatar_plugin_buffer * buf     = nullptr;
        size_t                   buf_off = 0;
        if (!resolve_device_alloc(d, storage->data, soff + sz, &buf, &buf_off)) {
            return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
        }
        return to_core_status(d->table->mem_read(buf, buf_off + soff, data, sz));
    }
    const size_t logical_bytes = ggml_nbytes(storage);
    if (soff > logical_bytes || sz > logical_bytes - soff) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    iluvatar_plugin_buffer * buf     = nullptr;
    size_t                   buf_off = 0;
    if (!resolve_device_alloc(d, storage->data, geom.alloc_bytes, &buf, &buf_off)) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    std::vector<uint8_t>       packed(geom.alloc_bytes);
    const enum iluvatar_status rd = d->table->mem_read(buf, buf_off, packed.data(), packed.size());
    if (rd != ILUVATAR_STATUS_SUCCESS) {
        return to_core_status(rd);
    }
    if (soff == 0 && sz == logical_bytes) {
        return iluvatar_weight_unpack(geom, packed.data(), data) ? FLAGOS_CORE_STATUS_SUCCESS
                                                                 : FLAGOS_CORE_STATUS_FAILED;
    }
    std::vector<uint8_t> whole(logical_bytes);
    if (!iluvatar_weight_unpack(geom, packed.data(), whole.data())) {
        return FLAGOS_CORE_STATUS_FAILED;
    }
    std::memcpy(data, whole.data() + soff, sz);
    return FLAGOS_CORE_STATUS_SUCCESS;
}

enum flagos_core_status rt_tensor_fill(void * p, ggml_tensor * storage, uint8_t val, size_t soff, size_t sz) {
    auto * d = static_cast<iluvatar_adapter_context *>(p);
    if (d == nullptr || storage == nullptr || storage->data == nullptr) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    if (sz == 0) {
        return FLAGOS_CORE_STATUS_SUCCESS;
    }
    iluvatar_weight_geometry geom;
    if (!iluvatar_tensor_weight_geometry(storage, &geom)) {
        iluvatar_plugin_buffer * buf     = nullptr;
        size_t                   buf_off = 0;
        if (!resolve_device_alloc(d, storage->data, soff + sz, &buf, &buf_off)) {
            return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
        }
        return to_core_status(d->table->mem_fill(buf, buf_off + soff, val, sz));
    }
    const size_t logical_bytes = ggml_nbytes(storage);
    if (soff > logical_bytes || sz > logical_bytes - soff) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    std::vector<uint8_t> fill_bytes(sz, val);
    return rt_tensor_set(p, storage, fill_bytes.data(), soff, sz);
}

void * rt_buffer_base(void * p, void * buf) {
    auto * d = static_cast<iluvatar_adapter_context *>(p);
    return d->table->buffer_base(static_cast<iluvatar_plugin_buffer *>(buf));
}

enum flagos_core_status rt_buffer_clear(void * p, void * buf, uint8_t value, size_t size) {
    auto * d = static_cast<iluvatar_adapter_context *>(p);
    return to_core_status(d->table->buffer_clear(static_cast<iluvatar_plugin_buffer *>(buf), value, size));
}

enum flagos_core_status rt_mem_write(void * p, void * buf, size_t off, const void * src, size_t sz) {
    auto * d = static_cast<iluvatar_adapter_context *>(p);
    return to_core_status(d->table->mem_write(static_cast<iluvatar_plugin_buffer *>(buf), off, src, sz));
}

enum flagos_core_status rt_mem_read(void * p, void * buf, size_t off, void * dst, size_t sz) {
    auto * d = static_cast<iluvatar_adapter_context *>(p);
    return to_core_status(d->table->mem_read(static_cast<iluvatar_plugin_buffer *>(buf), off, dst, sz));
}

enum flagos_core_status rt_mem_fill(void * p, void * buf, size_t off, uint8_t val, size_t sz) {
    auto * d = static_cast<iluvatar_adapter_context *>(p);
    return to_core_status(d->table->mem_fill(static_cast<iluvatar_plugin_buffer *>(buf), off, val, sz));
}

enum flagos_core_status rt_mem_copy_d2d(void * p, void * dst, size_t doff, void * src, size_t soff, size_t sz) {
    auto * d = static_cast<iluvatar_adapter_context *>(p);
    return to_core_status(d->table->mem_copy_d2d(static_cast<iluvatar_plugin_buffer *>(dst), doff,
                                                 static_cast<iluvatar_plugin_buffer *>(src), soff, sz));
}

enum flagos_core_status rt_stream_create(void * p, void * dev, void ** out) {
    auto *                   d      = static_cast<iluvatar_adapter_context *>(p);
    iluvatar_plugin_stream * stream = nullptr;
    const enum iluvatar_status s = d->table->stream_create(static_cast<iluvatar_plugin_device *>(dev), &stream);
    if (s != ILUVATAR_STATUS_SUCCESS || stream == nullptr) {
        *out = nullptr;
        return to_core_status(s != ILUVATAR_STATUS_SUCCESS ? s : ILUVATAR_STATUS_FAILED);
    }
    auto * sw     = new iluvatar_stream_wrap;
    sw->stream    = stream;
    sw->stream_id = g_next_stream_id.fetch_add(1, std::memory_order_relaxed);
    *out          = sw;
    return FLAGOS_CORE_STATUS_SUCCESS;
}

void rt_stream_destroy(void * p, void * stream_opaque) {
    auto * d  = static_cast<iluvatar_adapter_context *>(p);
    auto * sw = static_cast<iluvatar_stream_wrap *>(stream_opaque);
    if (sw == nullptr) {
        return;
    }
    if (d->profile != nullptr) {
        for (iluvatar_plugin_event * ev : sw->events) {
            if (ev != nullptr) {
                d->profile->event_destroy(ev);
            }
        }
    }
    sw->events.clear();
    if (sw->stream != nullptr) {
        d->table->stream_destroy(sw->stream);
    }
    delete sw;
}

enum flagos_core_status rt_stream_synchronize(void * p, void * stream_opaque) {
    auto * d  = static_cast<iluvatar_adapter_context *>(p);
    auto * sw = static_cast<iluvatar_stream_wrap *>(stream_opaque);
    return to_core_status(d->table->stream_synchronize(sw != nullptr ? sw->stream : nullptr));
}

bool rt_supports_op(void * p, const ggml_tensor * op) {
    auto * d = static_cast<iluvatar_adapter_context *>(p);
    ggml_backend_buffer_type_t own_buft = const_cast<ggml_backend_buffer_type_t>(&d->core_dev.buffer_type);
    return iluvatar_supports_op(d->kernels, own_buft, op, &d->resources);
}

void * rt_plan_create(void *) {
    return new iluvatar_plan_payload;
}

void rt_plan_destroy(void * p, void * plan) {
    auto * d  = static_cast<iluvatar_adapter_context *>(p);
    auto * pl = static_cast<iluvatar_plan_payload *>(plan);
    invalidate_plan_graph(d->graph, pl);
    delete pl;
}

void rt_plan_reset(void * p, void * plan) {
    auto * d  = static_cast<iluvatar_adapter_context *>(p);
    auto * pl = static_cast<iluvatar_plan_payload *>(plan);
    invalidate_plan_graph(d->graph, pl);
    pl->steps.clear();
    pl->args.clear();
    pl->meta.clear();
    pl->pending_tunes.clear();
    pl->workspace_size = 0;
}

bool rt_plan_build(void * p, void * plan_opaque, ggml_cgraph * cgraph, bool /*want_names*/,
                   flagos_core_plan_summary * out) {
    auto * d  = static_cast<iluvatar_adapter_context *>(p);
    auto * pl = static_cast<iluvatar_plan_payload *>(plan_opaque);

    const int                  n_nodes  = ggml_graph_n_nodes(cgraph);
    ggml_backend_buffer_type_t own_buft = const_cast<ggml_backend_buffer_type_t>(&d->core_dev.buffer_type);

    // Fail-closed: build into temporary vectors first; commit only after every node validates.
    std::vector<iluvatar_plan_step>      next_steps;
    std::vector<iluvatar_launch_arg>     next_args;
    std::vector<iluvatar_plan_step_meta> next_meta;
    std::vector<iluvatar_pending_tune>   next_tunes;
    iluvatar_plan_build_state            plan_state;
    size_t                               max_ws = 0;

    next_steps.reserve(static_cast<size_t>(n_nodes));
    next_meta.reserve(static_cast<size_t>(n_nodes));

    for (int i = 0; i < n_nodes; ++i) {
        ggml_tensor * node = ggml_graph_node(cgraph, i);
        if (ggml_op_is_empty(node->op) || ggml_is_empty(node)) {
            continue;
        }
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (!data_ready(node)) {
            return false;
        }
        size_t node_ws = 0;
        if (!iluvatar_plan_append_node(d->kernels, &d->resources, own_buft, node, ILUVATAR_BUFFER_ALIGNMENT,
                                       next_steps, next_args, next_meta, next_tunes, &node_ws, &plan_state)) {
            return false;
        }
        if (node_ws > max_ws) {
            max_ws = node_ws;
        }
    }

    invalidate_plan_graph(d->graph, pl);
    pl->steps          = std::move(next_steps);
    pl->args           = std::move(next_args);
    pl->meta           = std::move(next_meta);
    pl->pending_tunes  = std::move(next_tunes);
    pl->workspace_size = max_ws;
    for (size_t i = 0; i < pl->steps.size(); ++i) {
        pl->steps[i].launch.args = pl->meta[i].n_args > 0 ? pl->args.data() + pl->meta[i].arg_offset : nullptr;
    }

    if (out != nullptr) {
        out->n_steps        = pl->steps.size();
        out->workspace_size = pl->workspace_size;
        out->has_names      = true;
    }
    return true;
}

void rt_plan_diag_steps(void *, void * plan_opaque, std::vector<flagos_core_diag_step> & out) {
    auto * pl = static_cast<iluvatar_plan_payload *>(plan_opaque);
    out.clear();
    out.reserve(pl->meta.size());
    for (const iluvatar_plan_step_meta & m : pl->meta) {
        out.push_back({ m.id_num, m.node, m.label });
    }
}

void rt_stats_attach(void *, void * stream_opaque, flagos_core_run_stats * stats) {
    auto * sw = static_cast<iluvatar_stream_wrap *>(stream_opaque);
    if (sw == nullptr) {
        return;
    }
    sw->attached_stats  = stats;
    sw->executed_steps  = 0;
    sw->recorded_steps  = 0;
    sw->launches_issued = 0;
    sw->graph_captures  = 0;
    sw->graph_replays   = 0;
    sw->host_launch_us  = 0.0;
}

void rt_stats_finish(void * p, void * stream_opaque, flagos_core_run_stats * stats) {
    auto * d  = static_cast<iluvatar_adapter_context *>(p);
    auto * sw = static_cast<iluvatar_stream_wrap *>(stream_opaque);
    if (d == nullptr || sw == nullptr || stats == nullptr) {
        return;
    }
    stats->n_steps        = sw->executed_steps;
    stats->launches       = sw->launches_issued;
    stats->graph_captures = sw->graph_captures;
    stats->graph_replays  = sw->graph_replays;
    stats->launch_us      = sw->host_launch_us;
    if (d->profile == nullptr || sw->recorded_steps == 0 || stats->kernel_ns == nullptr || stats->max_tiles == 0) {
        return;
    }
    const size_t n = std::min(sw->recorded_steps, stats->stride);
    stats->n_steps = n;
    stats->n_tiles = 1;
    for (size_t i = 0; i < n; ++i) {
        float ms = 0.0f;
        if (i + 1 < sw->events.size() &&
            d->profile->event_elapsed_ms(sw->events[i], sw->events[i + 1], &ms) == ILUVATAR_STATUS_SUCCESS &&
            ms >= 0.0f) {
            const double ns = static_cast<double>(ms) * 1e6;
            stats->kernel_ns[i] =
                ns >= static_cast<double>(UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(ns);
        } else {
            stats->kernel_ns[i] = 0;
        }
        if (stats->step_barrier_ns != nullptr) {
            stats->step_barrier_ns[i] = 0;
        }
    }
}

std::string rt_step_label(const std::vector<flagos_core_diag_step> & steps, size_t index) {
    if (index < steps.size() && steps[index].name != nullptr && steps[index].name[0] != '\0') {
        return steps[index].name;
    }
    return "unknown";
}

void apply_tune_winner_to_step(iluvatar_plan_payload * pl, size_t step_idx,
                               const iluvatar_tune_candidate_plan & win) {
    iluvatar_plan_step &      s = pl->steps[step_idx];
    iluvatar_plan_step_meta & m = pl->meta[step_idx];

    if (win.args.size() == m.n_args) {
        std::memcpy(pl->args.data() + m.arg_offset, win.args.data(), win.args.size() * sizeof(iluvatar_launch_arg));
    } else {
        m.arg_offset = pl->args.size();
        m.n_args     = static_cast<uint32_t>(win.args.size());
        pl->args.insert(pl->args.end(), win.args.begin(), win.args.end());
        // Refresh all step launch arg pointers in case pl->args reallocated.
        for (size_t k = 0; k < pl->steps.size(); ++k) {
            pl->steps[k].launch.args =
                pl->meta[k].n_args > 0 ? pl->args.data() + pl->meta[k].arg_offset : nullptr;
        }
    }

    s.launch                 = win.launch;
    s.launch.args            = m.n_args > 0 ? pl->args.data() + m.arg_offset : nullptr;
    m.bound                  = win.bound;
    m.label                  = win.bound->spec.id.c_str();
    m.id_num                 = win.bound->id_num;
    m.n_ws_patches           = win.n_ws_patches;
    for (uint32_t w = 0; w < win.n_ws_patches; ++w) {
        m.ws_patches[w] = win.ws_patches[w];
    }
    m.global_scratch_idx     = win.global_scratch_idx;
    m.profile_scratch_idx    = win.profile_scratch_idx;
    m.global_scratch_off     = win.global_scratch_off;
    m.profile_scratch_off    = win.profile_scratch_off;
}

enum flagos_core_status benchmark_and_select_candidate(iluvatar_adapter_context * d, iluvatar_stream_wrap * sw,
                                                       iluvatar_plan_payload * pl, size_t tune_idx, uint64_t ws_addr) {
    iluvatar_pending_tune & pt = pl->pending_tunes[tune_idx];
    if (d->profile == nullptr || pt.candidates.size() <= 1) {
        return FLAGOS_CORE_STATUS_SUCCESS;
    }

    // Check whether an earlier step in this same plan already cached the winner.
    {
        std::lock_guard<std::mutex> lock(d->resources.mu);
        auto                        it = d->resources.autotune_cache.find(pt.cache_key);
        if (it != d->resources.autotune_cache.end()) {
            for (const iluvatar_tune_candidate_plan & cp : pt.candidates) {
                if (cp.bound->spec.id == it->second) {
                    apply_tune_winner_to_step(pl, pt.step_idx, cp);
                    return FLAGOS_CORE_STATUS_SUCCESS;
                }
            }
        }
    }

    iluvatar_plugin_event * ev_start = nullptr;
    iluvatar_plugin_event * ev_end   = nullptr;
    if (d->profile->event_create(d->dev, &ev_start) != ILUVATAR_STATUS_SUCCESS ||
        d->profile->event_create(d->dev, &ev_end) != ILUVATAR_STATUS_SUCCESS) {
        if (ev_start != nullptr) { d->profile->event_destroy(ev_start); }
        if (ev_end != nullptr)   { d->profile->event_destroy(ev_end); }
        GGML_LOG_WARN("FlagOS Iluvatar autotune: profiling events unavailable for %s; retaining default kernel without caching\n",
                      pt.cache_key.c_str());
        return FLAGOS_CORE_STATUS_SUCCESS;
    }

    size_t               best_idx        = 0;
    float                best_ms         = 1e30f;
    bool                 any_ok          = false;
    bool                 launch_failed   = false;
    enum iluvatar_status last_launch_err = ILUVATAR_STATUS_SUCCESS;
    enum iluvatar_status sync_err        = ILUVATAR_STATUS_SUCCESS;

    for (size_t c = 0; c < pt.candidates.size(); ++c) {
        iluvatar_tune_candidate_plan & cp = pt.candidates[c];
        std::vector<iluvatar_launch_arg> trial_args = cp.args;
        for (uint32_t w = 0; w < cp.n_ws_patches; ++w) {
            trial_args[static_cast<size_t>(cp.ws_patches[w].arg_idx)].v.ptr_addr = ws_addr + cp.ws_patches[w].ws_off;
        }
        if (cp.global_scratch_idx >= 0) {
            trial_args[static_cast<size_t>(cp.global_scratch_idx)].v.ptr_addr =
                cp.bound->spec.launch.global_scratch_bytes > 0 ? ws_addr + cp.global_scratch_off : 0;
        }
        if (cp.profile_scratch_idx >= 0) {
            trial_args[static_cast<size_t>(cp.profile_scratch_idx)].v.ptr_addr =
                cp.bound->spec.launch.profile_scratch_bytes > 0 ? ws_addr + cp.profile_scratch_off : 0;
        }
        iluvatar_launch_desc desc = cp.launch;
        desc.args                 = trial_args.empty() ? nullptr : trial_args.data();
        desc.flags                = 0;

        // 1 warmup + 3 timed iterations on live tensor/workspace inputs.
        const enum iluvatar_status st_warm = d->table->launch_batch(sw->stream, &desc, 1);
        if (st_warm != ILUVATAR_STATUS_SUCCESS) {
            launch_failed   = true;
            last_launch_err = st_warm;
            continue;
        }
        if (d->profile->event_record(ev_start, sw->stream) != ILUVATAR_STATUS_SUCCESS) {
            continue;
        }
        bool ok = true;
        for (int rep = 0; rep < 3; ++rep) {
            const enum iluvatar_status st_rep = d->table->launch_batch(sw->stream, &desc, 1);
            if (st_rep != ILUVATAR_STATUS_SUCCESS) {
                launch_failed   = true;
                last_launch_err = st_rep;
                ok              = false;
                break;
            }
        }
        if (!ok) {
            continue;
        }
        if (d->profile->event_record(ev_end, sw->stream) != ILUVATAR_STATUS_SUCCESS) {
            continue;
        }
        const enum iluvatar_status st_sync = d->table->stream_synchronize(sw->stream);
        if (st_sync != ILUVATAR_STATUS_SUCCESS) {
            sync_err = st_sync;
            break;
        }
        float ms = 0.0f;
        if (d->profile->event_elapsed_ms(ev_start, ev_end, &ms) == ILUVATAR_STATUS_SUCCESS &&
            std::isfinite(ms) && ms >= 0.0f) {
            if (!any_ok || ms < best_ms) {
                best_ms  = ms;
                best_idx = c;
                any_ok   = true;
            }
        }
    }

    d->profile->event_destroy(ev_start);
    d->profile->event_destroy(ev_end);

    if (sync_err != ILUVATAR_STATUS_SUCCESS) {
        GGML_LOG_ERROR("FlagOS Iluvatar autotune: stream synchronization failed during %s; aborting without caching\n",
                       pt.cache_key.c_str());
        return to_core_status(sync_err);
    }
    if (!any_ok) {
        if (launch_failed) {
            GGML_LOG_ERROR("FlagOS Iluvatar autotune: all %zu candidates failed to launch for %s; aborting without caching\n",
                           pt.candidates.size(), pt.cache_key.c_str());
            return to_core_status(last_launch_err);
        }
        GGML_LOG_WARN("FlagOS Iluvatar autotune: timing unavailable for %s; retaining default kernel without caching\n",
                      pt.cache_key.c_str());
        return FLAGOS_CORE_STATUS_SUCCESS;
    }

    const iluvatar_tune_candidate_plan & winner = pt.candidates[best_idx];
    apply_tune_winner_to_step(pl, pt.step_idx, winner);
    iluvatar_runtime_resources_save_winner(&d->resources, pt.cache_key, winner.bound->spec.id);

    if (iluvatar_get_autotune_mode() == iluvatar_autotune_mode::on) {
        GGML_LOG_INFO("FlagOS Iluvatar autotune: %s -> %s (%.3f ms / 3 reps)\n",
                      pt.cache_key.c_str(), winner.bound->spec.id.c_str(), static_cast<double>(best_ms));
    }
    return FLAGOS_CORE_STATUS_SUCCESS;
}

enum flagos_core_status replay_steps_direct(iluvatar_adapter_context * d, iluvatar_stream_wrap * sw,
                                            iluvatar_plan_payload * pl, size_t first, size_t count,
                                            uint64_t ws_addr, uint32_t launch_flags, bool record_events,
                                            bool run_autotune) {
    iluvatar_plugin_stream * stream = sw->stream;
    std::vector<iluvatar_launch_desc> batch;
    batch.reserve(record_events ? 1 : count);

    auto flush_batch = [&]() -> enum flagos_core_status {
        if (batch.empty()) {
            return FLAGOS_CORE_STATUS_SUCCESS;
        }
        const enum iluvatar_status st = d->table->launch_batch(stream, batch.data(), batch.size());
        sw->launches_issued += 1;
        batch.clear();
        return to_core_status(st);
    };

    if (record_events) {
        if (sw->events.size() < count + 1) {
            const size_t old_n = sw->events.size();
            sw->events.resize(count + 1, nullptr);
            for (size_t e = old_n; e < count + 1; ++e) {
                if (d->profile->event_create(d->dev, &sw->events[e]) != ILUVATAR_STATUS_SUCCESS) {
                    record_events = false;
                    break;
                }
            }
        }
        if (record_events &&
            d->profile->event_record(sw->events[0], stream) != ILUVATAR_STATUS_SUCCESS) {
            record_events = false;
        }
    }

    size_t tune_cursor = 0;
    for (size_t idx = 0; idx < count; ++idx) {
        const size_t i = first + idx;
        if (run_autotune) {
            while (tune_cursor < pl->pending_tunes.size() && pl->pending_tunes[tune_cursor].step_idx < i) {
                ++tune_cursor;
            }
            if (tune_cursor < pl->pending_tunes.size() && pl->pending_tunes[tune_cursor].step_idx == i) {
                // Flush preceding steps so workspace inputs are live before cuEvent candidate benchmarking.
                const enum flagos_core_status f_st = flush_batch();
                if (f_st != FLAGOS_CORE_STATUS_SUCCESS) {
                    return f_st;
                }
                const enum flagos_core_status t_st =
                    benchmark_and_select_candidate(d, sw, pl, tune_cursor, ws_addr);
                if (t_st != FLAGOS_CORE_STATUS_SUCCESS) {
                    return t_st;
                }
                ++tune_cursor;
            }
        }

        const iluvatar_plan_step_meta &  m = pl->meta[i];
        iluvatar_plan_step &             s = pl->steps[i];
        const iluvatar_manifest_launch & l = m.bound->spec.launch;
        for (uint32_t w = 0; w < m.n_ws_patches; ++w) {
            pl->args[m.arg_offset + static_cast<size_t>(m.ws_patches[w].arg_idx)].v.ptr_addr =
                ws_addr + m.ws_patches[w].ws_off;
        }
        if (m.global_scratch_idx >= 0) {
            pl->args[m.arg_offset + static_cast<size_t>(m.global_scratch_idx)].v.ptr_addr =
                l.global_scratch_bytes > 0 ? ws_addr + m.global_scratch_off : 0;
        }
        if (m.profile_scratch_idx >= 0) {
            pl->args[m.arg_offset + static_cast<size_t>(m.profile_scratch_idx)].v.ptr_addr =
                l.profile_scratch_bytes > 0 ? ws_addr + m.profile_scratch_off : 0;
        }
        s.launch.flags = launch_flags;
        batch.push_back(s.launch);
        if (record_events) {
            const enum flagos_core_status f_st = flush_batch();
            if (f_st != FLAGOS_CORE_STATUS_SUCCESS) {
                return f_st;
            }
            if (d->profile->event_record(sw->events[idx + 1], stream) != ILUVATAR_STATUS_SUCCESS) {
                record_events = false;
            }
        }
    }

    const enum flagos_core_status final_st = flush_batch();
    if (final_st == FLAGOS_CORE_STATUS_SUCCESS && record_events) {
        sw->recorded_steps = count;
    }
    return final_st;
}

enum flagos_core_status rt_replay(void * p, void * stream_opaque, void * plan_opaque, size_t first, size_t count,
                                  void * /*ws_buf*/, void * ws_base, size_t ws_size, uint32_t flags) {
    auto * d  = static_cast<iluvatar_adapter_context *>(p);
    auto * pl = static_cast<iluvatar_plan_payload *>(plan_opaque);
    auto * sw = static_cast<iluvatar_stream_wrap *>(stream_opaque);
    if (count == 0) {
        return FLAGOS_CORE_STATUS_SUCCESS;
    }
    if (sw == nullptr || sw->stream == nullptr || first > pl->steps.size() || count > pl->steps.size() - first) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    if (pl->workspace_size > 0 && (ws_base == nullptr || ws_size < pl->workspace_size)) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }

    const auto     t0           = std::chrono::steady_clock::now();
    const uint64_t ws_addr      = ws_base != nullptr ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ws_base)) : 0;
    const bool     sync_launch  = (flags & FLAGOS_CORE_REPLAY_SYNC_LAUNCH) != 0;
    const uint32_t launch_flags = sync_launch ? FLAGOS_ILUVATAR_LAUNCH_SYNC : 0;
    // Per-step cuEvent profiling disables CoreX stream graph capture, so only enable it when
    // GGML_FLAGOS_OP_STATS explicitly requests per-step kernel timings; lightweight GGML_FLAGOS_STATS
    // keeps graph capture active and reports graph_captures / graph_replays counters.
    const bool     want_events  = sw->attached_stats != nullptr && d->profile != nullptr &&
                                  (flags & FLAGOS_CORE_REPLAY_STEP_TIMING) != 0;
    const bool     full_plan    = (first == 0 && count == pl->steps.size());

    const bool has_pending_tunes = !pl->pending_tunes.empty() && d->profile != nullptr;
    const iluvatar_graph_capture_mode gmode = get_graph_capture_mode();
    const bool allow_graph = d->graph != nullptr && full_plan && !sync_launch && !want_events &&
                             !has_pending_tunes && !pl->capture_failed &&
                             (gmode == iluvatar_graph_capture_mode::on ||
                              (gmode == iluvatar_graph_capture_mode::auto_mode && count >= 4));

    if (pl->captured_exec != nullptr &&
        (!allow_graph || pl->captured_stream_id != sw->stream_id || pl->captured_ws_addr != ws_addr)) {
        invalidate_plan_graph(d->graph, pl);
    }

    if (allow_graph && pl->captured_exec != nullptr) {
        const enum iluvatar_status lst = d->graph->graph_launch(pl->captured_exec, sw->stream);
        sw->launches_issued += 1;
        if (lst == ILUVATAR_STATUS_SUCCESS) {
            sw->executed_steps += count;
            sw->graph_replays += 1;
        }
        sw->host_launch_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        return to_core_status(lst);
    }

    // In auto mode, wait until a cached plan has been executed once before capturing so one-shot or
    // multi-split fallback graphs never pay cuStreamBeginCapture/cuGraphInstantiate overhead.
    const bool should_capture =
        allow_graph && (gmode == iluvatar_graph_capture_mode::on || pl->replay_count >= 1);

    if (should_capture) {
        if (d->graph->capture_begin(sw->stream) == ILUVATAR_STATUS_SUCCESS) {
            const uint64_t launches_before = sw->launches_issued;
            const enum flagos_core_status r_st =
                replay_steps_direct(d, sw, pl, first, count, ws_addr, /*launch_flags=*/0,
                                    /*record_events=*/false, /*run_autotune=*/false);
            sw->launches_issued = launches_before;
            iluvatar_plugin_graph_exec * exec = nullptr;
            const enum iluvatar_status   e_st = d->graph->capture_end(sw->stream, &exec);
            if (r_st == FLAGOS_CORE_STATUS_SUCCESS && e_st == ILUVATAR_STATUS_SUCCESS && exec != nullptr) {
                pl->captured_exec      = exec;
                pl->captured_stream_id = sw->stream_id;
                pl->captured_ws_addr   = ws_addr;
                const enum iluvatar_status lst = d->graph->graph_launch(exec, sw->stream);
                sw->launches_issued += 1;
                if (lst == ILUVATAR_STATUS_SUCCESS) {
                    sw->executed_steps += count;
                    sw->graph_captures += 1;
                }
                sw->host_launch_us +=
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                return to_core_status(lst);
            }
            if (exec != nullptr) {
                d->graph->graph_destroy(exec);
            }
        }
        // CoreX stream capture failed or unsupported for this plan: fall back permanently to eager replay.
        pl->capture_failed = true;
    }

    const enum flagos_core_status st =
        replay_steps_direct(d, sw, pl, first, count, ws_addr, launch_flags, want_events, has_pending_tunes);
    if (st == FLAGOS_CORE_STATUS_SUCCESS) {
        sw->executed_steps += count;
        if (full_plan) {
            if (has_pending_tunes) {
                pl->pending_tunes.clear();
            }
            if (pl->replay_count < UINT32_MAX) {
                pl->replay_count += 1;
            }
        }
    }
    sw->host_launch_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    return st;
}

//
// Probe
//

void unload_bound_kernels(const iluvatar_plugin_v1 * table, std::vector<iluvatar_bound_kernel> & kernels) {
    if (table != nullptr) {
        for (iluvatar_bound_kernel & bk : kernels) {
            if (bk.mod != nullptr) {
                table->module_unload(bk.mod);
                bk.mod    = nullptr;
                bk.kernel = nullptr;
            }
        }
    }
    kernels.clear();
}

bool iluvatar_probe_impl(ggml_backend_reg_t owner_reg) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_probed) {
        if (g_present && owner_reg != nullptr) {
            g_device.core_dev.device.reg = owner_reg;
        }
        return g_present;
    }
    g_probed = true;

    const char * disable = std::getenv("FLAGOS_ILUVATAR_DISABLE");
    if (disable != nullptr && std::strcmp(disable, "0") != 0) {
        GGML_LOG_INFO("FlagOS Iluvatar: provider disabled by FLAGOS_ILUVATAR_DISABLE\n");
        return false;
    }

    const std::string          path = iluvatar_plugin_default_path();
    iluvatar_plugin *          plugin = nullptr;
    std::string                detail;
    const iluvatar_load_result loaded = iluvatar_plugin_load(nullptr, &plugin, &detail);
    if (loaded != iluvatar_load_result::ok) {
        if (loaded == iluvatar_load_result::no_device) {
            GGML_LOG_DEBUG("FlagOS Iluvatar: no device: %s (%s)\n", detail.c_str(), path.c_str());
        } else {
            GGML_LOG_WARN("FlagOS Iluvatar: plugin %s was not loaded: %s\n", path.c_str(), detail.c_str());
        }
        return false;
    }

    const iluvatar_plugin_v1 * table  = iluvatar_plugin_table(plugin);
    iluvatar_plugin_device *   pdev   = nullptr;
    enum iluvatar_status       status = table->device_open(0, &pdev);
    if (status != ILUVATAR_STATUS_SUCCESS || pdev == nullptr) {
        GGML_LOG_WARN("FlagOS Iluvatar: device 0 failed to open: %s\n", iluvatar_status_name(status));
        iluvatar_plugin_unload(plugin);
        return false;
    }

    iluvatar_device_info info = {};
    info.struct_size          = sizeof(info);
    status                    = table->device_info(pdev, &info);
    if (status != ILUVATAR_STATUS_SUCCESS || info.arch[0] == '\0' || info.warp_size == 0) {
        GGML_LOG_WARN("FlagOS Iluvatar: device 0 info unavailable: %s\n", iluvatar_status_name(status));
        table->device_close(pdev);
        iluvatar_plugin_unload(plugin);
        return false;
    }

    const std::string manifest_path = iluvatar_resolve_manifest_path(iluvatar_plugin_path(plugin), info.arch);
    iluvatar_manifest manifest;
    if (!iluvatar_manifest_load(manifest_path, info.arch, info.warp_size, &manifest, &detail)) {
        GGML_LOG_WARN("FlagOS Iluvatar: failed to load AOT manifest (%s): %s\n", manifest_path.c_str(),
                      detail.c_str());
        table->device_close(pdev);
        iluvatar_plugin_unload(plugin);
        return false;
    }

    std::vector<iluvatar_bound_kernel> bound;
    bound.reserve(manifest.kernels.size());
    for (size_t i = 0; i < manifest.kernels.size(); ++i) {
        iluvatar_bound_kernel bk;
        bk.spec   = std::move(manifest.kernels[i]);
        bk.id_num = static_cast<uint64_t>(i + 1);
        status    = table->module_load_data(pdev, bk.spec.artifact_bytes.data(), bk.spec.artifact_bytes.size(),
                                            &bk.mod);
        // plugin_module_load_data copies the image before cuModuleLoadData; release host bytes immediately.
        std::vector<uint8_t>().swap(bk.spec.artifact_bytes);
        if (status != ILUVATAR_STATUS_SUCCESS || bk.mod == nullptr) {
            GGML_LOG_WARN("FlagOS Iluvatar: failed to load module for kernel '%s': %s\n", bk.spec.id.c_str(),
                          iluvatar_status_name(status));
            continue;
        }
        status = table->kernel_get(bk.mod, bk.spec.symbol.c_str(), &bk.kernel);
        if (status != ILUVATAR_STATUS_SUCCESS || bk.kernel == nullptr) {
            GGML_LOG_WARN("FlagOS Iluvatar: symbol '%s' not found for kernel '%s': %s\n", bk.spec.symbol.c_str(),
                          bk.spec.id.c_str(), iluvatar_status_name(status));
            table->module_unload(bk.mod);
            continue;
        }
        bound.push_back(std::move(bk));
    }

    if (bound.empty()) {
        GGML_LOG_WARN("FlagOS Iluvatar: no AOT kernels bound from manifest %s\n", manifest_path.c_str());
        table->device_close(pdev);
        iluvatar_plugin_unload(plugin);
        return false;
    }

    const iluvatar_profile_v1 *     profile_tbl     = nullptr;
    const iluvatar_graph_v1 *       graph_tbl       = nullptr;
    const iluvatar_graph_stats_v1 * graph_stats_tbl = nullptr;
    if (table->get_proc_address != nullptr) {
        const auto * pcand =
            static_cast<const iluvatar_profile_v1 *>(table->get_proc_address(FLAGOS_ILUVATAR_PROFILE_V1_NAME));
        if (pcand != nullptr && pcand->api_version == FLAGOS_ILUVATAR_PROFILE_API_VERSION &&
            pcand->struct_size >= sizeof(iluvatar_profile_v1) && pcand->event_create != nullptr &&
            pcand->event_destroy != nullptr && pcand->event_record != nullptr && pcand->event_elapsed_ms != nullptr) {
            profile_tbl = pcand;
        }
        const auto * gcand =
            static_cast<const iluvatar_graph_v1 *>(table->get_proc_address(FLAGOS_ILUVATAR_GRAPH_V1_NAME));
        if (gcand != nullptr && gcand->api_version == FLAGOS_ILUVATAR_GRAPH_API_VERSION &&
            gcand->struct_size >= sizeof(iluvatar_graph_v1) && gcand->capture_begin != nullptr &&
            gcand->capture_end != nullptr && gcand->graph_launch != nullptr && gcand->graph_destroy != nullptr) {
            graph_tbl = gcand;
        }
        const auto * gscand = static_cast<const iluvatar_graph_stats_v1 *>(
            table->get_proc_address(FLAGOS_ILUVATAR_GRAPH_STATS_V1_NAME));
        if (gscand != nullptr && gscand->api_version == FLAGOS_ILUVATAR_GRAPH_STATS_API_VERSION &&
            gscand->struct_size >= sizeof(iluvatar_graph_stats_v1) && gscand->get != nullptr &&
            gscand->reset != nullptr) {
            graph_stats_tbl = gscand;
        }
    }

    // Allocate persistent 16-byte device zero constant (for FlagGems 4D addcmul-based MUL)
    // and static dense-WNA16 identity routing buffers (for Q4_0/Q8_0 dense MUL_MAT).
    iluvatar_plugin_buffer * zero_buf             = nullptr;
    iluvatar_plugin_buffer * dense_sorted_ids_buf = nullptr;
    iluvatar_plugin_buffer * dense_expert_ids_buf = nullptr;
    iluvatar_plugin_buffer * dense_num_padded_buf = nullptr;
    constexpr int32_t        k_dense_max_tokens   = 65536;
    constexpr int32_t        k_dense_max_blocks   = k_dense_max_tokens / 16;  // BLOCK_SIZE_M >= 16

    auto cleanup_probe_bufs = [&]() {
        if (dense_num_padded_buf != nullptr) { table->buffer_free(dense_num_padded_buf); }
        if (dense_expert_ids_buf != nullptr) { table->buffer_free(dense_expert_ids_buf); }
        if (dense_sorted_ids_buf != nullptr) { table->buffer_free(dense_sorted_ids_buf); }
        if (zero_buf != nullptr)             { table->buffer_free(zero_buf); }
    };

    if (table->buffer_alloc(pdev, 16, &zero_buf) != ILUVATAR_STATUS_SUCCESS || zero_buf == nullptr ||
        table->buffer_clear(zero_buf, 0, 16) != ILUVATAR_STATUS_SUCCESS) {
        GGML_LOG_WARN("FlagOS Iluvatar: failed to allocate persistent device zero constant\n");
        cleanup_probe_bufs();
        unload_bound_kernels(table, bound);
        table->device_close(pdev);
        iluvatar_plugin_unload(plugin);
        return false;
    }

    std::vector<int32_t> h_sorted_ids(static_cast<size_t>(k_dense_max_tokens));
    for (int32_t i = 0; i < k_dense_max_tokens; ++i) {
        h_sorted_ids[static_cast<size_t>(i)] = i;
    }
    const int32_t h_num_padded = k_dense_max_tokens;
    if (table->buffer_alloc(pdev, h_sorted_ids.size() * sizeof(int32_t), &dense_sorted_ids_buf) !=
            ILUVATAR_STATUS_SUCCESS ||
        dense_sorted_ids_buf == nullptr ||
        table->mem_write(dense_sorted_ids_buf, 0, h_sorted_ids.data(), h_sorted_ids.size() * sizeof(int32_t)) !=
            ILUVATAR_STATUS_SUCCESS ||
        table->buffer_alloc(pdev, static_cast<size_t>(k_dense_max_blocks) * sizeof(int32_t), &dense_expert_ids_buf) !=
            ILUVATAR_STATUS_SUCCESS ||
        dense_expert_ids_buf == nullptr ||
        table->buffer_clear(dense_expert_ids_buf, 0, static_cast<size_t>(k_dense_max_blocks) * sizeof(int32_t)) !=
            ILUVATAR_STATUS_SUCCESS ||
        table->buffer_alloc(pdev, sizeof(int32_t), &dense_num_padded_buf) != ILUVATAR_STATUS_SUCCESS ||
        dense_num_padded_buf == nullptr ||
        table->mem_write(dense_num_padded_buf, 0, &h_num_padded, sizeof(h_num_padded)) != ILUVATAR_STATUS_SUCCESS) {
        GGML_LOG_WARN("FlagOS Iluvatar: failed to allocate persistent dense-WNA16 helper buffers\n");
        cleanup_probe_bufs();
        unload_bound_kernels(table, bound);
        table->device_close(pdev);
        iluvatar_plugin_unload(plugin);
        return false;
    }

    size_t free_mem = 0, total_mem = 0;
    table->device_memory(pdev, &free_mem, &total_mem);

    g_device.plugin                          = plugin;
    g_device.table                           = table;
    g_device.profile                         = profile_tbl;
    g_device.graph                           = graph_tbl;
    g_device.graph_stats                     = graph_stats_tbl;
    g_device.dev                             = pdev;
    g_device.dev_info                        = info;
    g_device.runtime                         = info.runtime[0] != '\0' ? std::string(info.runtime) : std::string("corex");
    g_device.arch                            = info.arch;
    g_device.target                          = info.arch;
    g_device.kernels                         = std::move(bound);
    iluvatar_runtime_resources_build_index(&g_device.resources, g_device.kernels);
    g_device.resources.table                 = table;
    g_device.resources.dev                   = pdev;
    g_device.resources.zero_buf              = zero_buf;
    g_device.resources.zero_addr             = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(table->buffer_base(zero_buf)));
    g_device.resources.dense_sorted_ids_buf  = dense_sorted_ids_buf;
    g_device.resources.dense_sorted_ids_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(table->buffer_base(dense_sorted_ids_buf)));
    g_device.resources.dense_expert_ids_buf  = dense_expert_ids_buf;
    g_device.resources.dense_expert_ids_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(table->buffer_base(dense_expert_ids_buf)));
    g_device.resources.dense_num_padded_buf  = dense_num_padded_buf;
    g_device.resources.dense_num_padded_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(table->buffer_base(dense_num_padded_buf)));
    g_device.resources.dense_max_tokens      = k_dense_max_tokens;
    const bool is_mock_dev = std::strstr(info.name, "mock") != nullptr;
    g_device.resources.default_max_pos  = (!is_mock_dev && total_mem >= (4ULL << 30)) ? 65536 : 16384;
    g_device.resources.cache_arch       = g_device.arch;
    g_device.resources.cache_bundle_tag = manifest.manifest_sha256.size() >= 16
                                              ? manifest.manifest_sha256.substr(0, 16)
                                              : manifest.manifest_sha256;
    iluvatar_runtime_resources_load_cache(&g_device.resources);

    GGML_LOG_INFO("FlagOS Iluvatar: loaded %zu FlagGems (%s, commit=%s, autotune=%s) AOT kernels for %s\n",
                  g_device.kernels.size(),
                  manifest.flaggems_backend.empty() ? "_iluvatar" : manifest.flaggems_backend.c_str(),
                  manifest.flaggems_commit.empty() ? "unknown" : manifest.flaggems_commit.c_str(),
                  manifest.autotune_mode.empty() ? "offline" : manifest.autotune_mode.c_str(),
                  g_device.arch.c_str());

    flagos_core_device_context & cd = g_device.core_dev;
    cd.name                         = "FlagOS:Iluvatar:0";
    cd.description                  = info.name[0] != '\0' ? std::string(info.name) : std::string("Iluvatar BI-V150");
    cd.buft_name                    = "FlagOS:Iluvatar";
    cd.log_prefix                   = "FlagOS Iluvatar";
    cd.device_id                    = info.pci_bus_id;
    cd.ordinal                      = 0;
    cd.n_tiles                      = profile_tbl != nullptr ? 1 : 0;
    cd.dev_type                     = GGML_BACKEND_DEVICE_TYPE_GPU;
    cd.buffer_alignment             = ILUVATAR_BUFFER_ALIGNMENT;
    std::memcpy(&cd.backend_guid, &k_backend_guid, sizeof(k_backend_guid));
    cd.mem_caps  = { /* .mmap_support = */ false,
                     /* .buffer_from_host_ptr = */ false,
                     /* .accepts_host_buffers = */ false };
    cd.exec_caps = { /* .replay_is_synchronous = */ false,
                     /* .serialize_runs = */ true,
                     /* .async_ggml_cap = */ false,
                     /* .host_buffer_cap = */ false,
                     /* .events_cap = */ false,
                     /* .fast_async_host_input_cap = */ false,
                     /* .require_step_counters_for_stats = */ false };
    cd.provider_ctx = &g_device;
    cd.plugin_dev   = pdev;

    flagos_core_runtime_ops & rt = cd.ops;
    rt                           = {};
    rt.device_memory             = rt_device_memory;
    rt.buffer_alloc              = rt_buffer_alloc;
    rt.buffer_free               = rt_buffer_free;
    rt.buffer_base               = rt_buffer_base;
    rt.buffer_clear              = rt_buffer_clear;
    rt.mem_write                 = rt_mem_write;
    rt.mem_read                  = rt_mem_read;
    rt.mem_fill                  = rt_mem_fill;
    rt.mem_copy_d2d              = rt_mem_copy_d2d;
    rt.tensor_set                = rt_tensor_set;
    rt.tensor_get                = rt_tensor_get;
    rt.tensor_fill               = rt_tensor_fill;
    rt.tensor_layout             = rt_tensor_layout;
    rt.tensor_alloc_size         = rt_tensor_alloc_size;
    rt.stream_create             = rt_stream_create;
    rt.stream_destroy            = rt_stream_destroy;
    rt.stream_synchronize        = rt_stream_synchronize;
    rt.supports_op               = rt_supports_op;
    rt.plan_create               = rt_plan_create;
    rt.plan_destroy              = rt_plan_destroy;
    rt.plan_reset                = rt_plan_reset;
    rt.plan_build                = rt_plan_build;
    rt.plan_diag_steps           = rt_plan_diag_steps;
    rt.replay                    = rt_replay;
    if (profile_tbl != nullptr) {
        rt.stats_attach = rt_stats_attach;
        rt.stats_finish = rt_stats_finish;
        rt.step_label   = rt_step_label;
    }

    if (!flagos_core_device_init(&cd, owner_reg)) {
        GGML_LOG_WARN("FlagOS Iluvatar: failed to initialize shared core device\n");
        iluvatar_runtime_resources_destroy(&g_device.resources);
        unload_bound_kernels(table, g_device.kernels);
        table->device_close(pdev);
        iluvatar_plugin_unload(plugin);
        g_device.plugin = nullptr;
        g_device.table  = nullptr;
        g_device.dev    = nullptr;
        return false;
    }

    g_present = true;
    return true;
}

//
// flagos_provider_v1 callbacks
//

bool iluvatar_probe(ggml_backend_reg_t owner_reg) {
    return iluvatar_probe_impl(owner_reg);
}

size_t iluvatar_device_count() {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_present ? 1 : 0;
}

ggml_backend_dev_t iluvatar_device_get(size_t index) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_present && index == 0 ? &g_device.core_dev.device : nullptr;
}

bool iluvatar_device_identity(size_t index, flagos_device_identity * identity) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (identity == nullptr || index != 0 || !g_present) {
        return false;
    }
    const uint64_t uuid_hi = g_device.dev_info.uuid_hi != 0 ? g_device.dev_info.uuid_hi : ILUVATAR_DEFAULT_UUID_HI;
    const uint64_t uuid_lo = g_device.dev_info.uuid_lo != 0 ? g_device.dev_info.uuid_lo : ILUVATAR_DEFAULT_UUID_LO;
    *identity              = {
        /* .provider_id      = */ ILUVATAR_PROVIDER_ID,
        /* .uuid_hi          = */ uuid_hi,
        /* .uuid_lo          = */ uuid_lo,
        /* .memory_domain_id = */ ILUVATAR_MEMORY_DOMAIN_ID,
        /* .ordinal          = */ 0,
    };
    return true;
}

bool iluvatar_device_caps(size_t index, flagos_device_caps * caps) {
    if (caps == nullptr || index != 0) {
        return false;
    }
    *caps = {
        /* .kind       = */ flagos_provider_kind::gpu,
        /* .memory     = */ FLAGOS_MEMORY_DEVICE_LOCAL,
        /* .execution  = */ FLAGOS_EXECUTION_ASYNC_QUEUE | FLAGOS_EXECUTION_AOT_MODULE,
        /* .aot_format = */ "cubin",
    };
    return true;
}

bool iluvatar_device_profile(size_t index, flagos_device_profile * profile) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (profile == nullptr || index != 0 || !g_present) {
        return false;
    }
    *profile                   = {};
    profile->struct_size       = sizeof(flagos_device_profile);
    profile->version           = 1;
    profile->engine            = flagos_engine_kind::gpu;
    profile->features          = FLAGOS_FEATURE_FP16 | FLAGOS_FEATURE_BF16 |
                                 (g_device.dev_info.warp_size == 64 ? FLAGOS_FEATURE_WAVE64 : FLAGOS_FEATURE_WAVE32);
    profile->vector_bits       = g_device.dev_info.warp_size * 32u;
    profile->lane_count        = g_device.dev_info.warp_size;
    profile->concurrency       = g_device.dev_info.sm_count;
    profile->memory_domain_id  = ILUVATAR_MEMORY_DOMAIN_ID;
    profile->vendor            = "Iluvatar";
    profile->architecture      = "corex";
    profile->microarchitecture = g_device.arch.c_str();
    profile->target            = g_device.target.c_str();
    profile->runtime           = g_device.runtime.c_str();
    profile->aot_format        = "cubin";
    return flagos_device_profile_is_valid(profile);
}

bool iluvatar_is_backend(ggml_backend_t backend) {
    return flagos_core_is_backend(&g_device.core_dev, backend);
}

bool iluvatar_set_device(size_t index) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_present && index == 0;
}

int iluvatar_get_device() {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_present ? 0 : -1;
}

int iluvatar_score() {
    return iluvatar_probe_impl(nullptr) ? 1 : 0;
}

}  // namespace

bool flagos_iluvatar_graph_stats_get(iluvatar_graph_stats * out) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_present || g_device.graph_stats == nullptr || out == nullptr) {
        return false;
    }
    g_device.graph_stats->get(out);
    return true;
}

bool flagos_iluvatar_graph_stats_reset() {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_present || g_device.graph_stats == nullptr) {
        return false;
    }
    g_device.graph_stats->reset();
    return true;
}

size_t flagos_iluvatar_retained_artifact_bytes() {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_present) {
        return 0;
    }
    size_t total = 0;
    for (const iluvatar_bound_kernel & bk : g_device.kernels) {
        total += bk.spec.artifact_bytes.capacity();
    }
    return total;
}

const flagos_provider_v1 * flagos_iluvatar_provider() {
    static const flagos_provider_v1 provider = {
        /* .api_version        = */ FLAGOS_PROVIDER_API_VERSION,
        /* .struct_size        = */ sizeof(flagos_provider_v1),
        /* .identity           = */ { ILUVATAR_PROVIDER_ID, "Iluvatar", 1 },
        /* .probe              = */ iluvatar_probe,
        /* .device_count       = */ iluvatar_device_count,
        /* .device_get         = */ iluvatar_device_get,
        /* .device_identity    = */ iluvatar_device_identity,
        /* .device_caps        = */ iluvatar_device_caps,
        /* .is_backend         = */ iluvatar_is_backend,
        /* .set_device         = */ iluvatar_set_device,
        /* .get_device         = */ iluvatar_get_device,
        /* .score              = */ iluvatar_score,
        /* .get_device_profile = */ iluvatar_device_profile,
    };
    return &provider;
}
