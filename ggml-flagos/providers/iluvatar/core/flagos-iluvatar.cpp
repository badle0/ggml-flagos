// FlagOS provider for the Iluvatar BI-V150 GPU: thin adapter over core/flagos-core-backend.
// Loads libflagos-provider-iluvatar via dlopen and dispatches FlagTree AOT cubin kernels
// described by manifest.json through the frozen C11 typed-launch ABI v1.

#include "flagos-iluvatar-api.h"
#include "flagos-iluvatar-loader.h"
#include "flagos-iluvatar-manifest.h"
#include "flagos-iluvatar-plugin.h"

#include "core/flagos-core-backend.h"
#include "ggml-impl.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

struct iluvatar_bound_kernel {
    iluvatar_manifest_kernel spec;
    iluvatar_plugin_module * mod    = nullptr;
    iluvatar_plugin_kernel * kernel = nullptr;
    uint64_t                 id_num = 0;
};

struct iluvatar_plan_step_meta {
    const ggml_tensor *          node                = nullptr;
    const iluvatar_bound_kernel * bound              = nullptr;
    size_t                       arg_offset          = 0;
    uint32_t                     n_args              = 0;
    int32_t                      global_scratch_idx  = -1;
    int32_t                      profile_scratch_idx = -1;
    size_t                       global_scratch_off  = 0;
    size_t                       profile_scratch_off = 0;
};

struct iluvatar_plan_payload {
    std::vector<iluvatar_launch_desc>    steps;
    std::vector<iluvatar_launch_arg>     args;
    std::vector<iluvatar_plan_step_meta> meta;
    size_t                               workspace_size = 0;
};

struct iluvatar_adapter_context {
    iluvatar_plugin *                  plugin   = nullptr;
    const iluvatar_plugin_v1 *         table    = nullptr;
    iluvatar_plugin_device *           dev      = nullptr;
    iluvatar_device_info               dev_info = {};
    std::string                        runtime;
    std::string                        arch;
    std::string                        target;
    std::vector<iluvatar_bound_kernel> kernels;
    flagos_core_device_context         core_dev;
};

std::mutex               g_mutex;
bool                     g_probed  = false;
bool                     g_present = false;
iluvatar_adapter_context g_device;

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

size_t align_up(size_t value, size_t alignment) {
    const size_t a = std::max(alignment, ILUVATAR_BUFFER_ALIGNMENT);
    return ((value + a - 1) / a) * a;
}

void tensor_root_and_offset(const ggml_tensor * t, const ggml_tensor ** out_root, size_t * out_off) {
    size_t              off = 0;
    const ggml_tensor * cur = t;
    while (cur != nullptr && cur->view_src != nullptr) {
        off += cur->view_offs;
        cur = cur->view_src;
    }
    *out_root = cur;
    *out_off  = off;
}

bool has_partial_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    const size_t na = ggml_nbytes(a);
    const size_t nb = ggml_nbytes(b);
    if (na == 0 || nb == 0) {
        return false;
    }

    const ggml_tensor * ra = nullptr;
    const ggml_tensor * rb = nullptr;
    size_t              oa = 0;
    size_t              ob = 0;
    tensor_root_and_offset(a, &ra, &oa);
    tensor_root_and_offset(b, &rb, &ob);
    if (ra != nullptr && ra == rb && oa != ob) {
        if (oa < ob + nb && ob < oa + na) {
            return true;
        }
    }

    if (a->data != nullptr && b->data != nullptr && a->data != b->data) {
        const uintptr_t pa = reinterpret_cast<uintptr_t>(a->data);
        const uintptr_t pb = reinterpret_cast<uintptr_t>(b->data);
        if (pa < pb + nb && pb < pa + na) {
            return true;
        }
    }
    return false;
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

const iluvatar_bound_kernel * find_bound_kernel(const iluvatar_adapter_context & d, const ggml_tensor * op) {
    if (op == nullptr) {
        return nullptr;
    }
    ggml_backend_buffer_type_t own_buft = const_cast<ggml_backend_buffer_type_t>(&d.core_dev.buffer_type);
    if (!flagos_core_buffer_usable(op, own_buft, /*accepts_host_buffers=*/false)) {
        return nullptr;
    }

    for (const iluvatar_bound_kernel & bk : d.kernels) {
        const iluvatar_manifest_kernel &   k = bk.spec;
        const iluvatar_manifest_contract & c = k.contract;
        if (op->op != k.op || op->type != c.dtype_dst) {
            continue;
        }

        if (op->op == GGML_OP_ADD) {
            if (c.dtype_src.size() != 2 || op->src[0] == nullptr || op->src[1] == nullptr) {
                continue;
            }
            const ggml_tensor * s0 = op->src[0];
            const ggml_tensor * s1 = op->src[1];
            if (s0->type != c.dtype_src[0] || s1->type != c.dtype_src[1]) {
                continue;
            }
            if (!flagos_core_buffer_usable(s0, own_buft, /*accepts_host_buffers=*/false) ||
                !flagos_core_buffer_usable(s1, own_buft, /*accepts_host_buffers=*/false)) {
                continue;
            }
            if (c.same_shape && (!ggml_are_same_shape(s0, s1) || !ggml_are_same_shape(op, s0))) {
                continue;
            }
            if (c.contiguous && (!ggml_is_contiguous(op) || !ggml_is_contiguous(s0) || !ggml_is_contiguous(s1))) {
                continue;
            }
            const int64_t ne = ggml_nelements(op);
            if (ne <= 0 || ne > c.max_ne) {
                continue;
            }
            if (has_partial_overlap(op, s0) || has_partial_overlap(op, s1)) {
                continue;
            }
            return &bk;
        }
    }
    return nullptr;
}

//
// flagos_core_runtime_ops callbacks for Iluvatar BI-V150
//

enum flagos_core_status rt_device_memory(void * p, void * dev, size_t * free_mem, size_t * total_mem) {
    auto * d = static_cast<iluvatar_adapter_context *>(p);
    return to_core_status(d->table->device_memory(static_cast<iluvatar_plugin_device *>(dev), free_mem, total_mem));
}

enum flagos_core_status rt_buffer_alloc(void * p, void * dev, size_t size, void ** out) {
    auto *                   d   = static_cast<iluvatar_adapter_context *>(p);
    iluvatar_plugin_buffer * buf = nullptr;
    const enum iluvatar_status s = d->table->buffer_alloc(static_cast<iluvatar_plugin_device *>(dev), size, &buf);
    *out                         = buf;
    return to_core_status(s);
}

void rt_buffer_free(void * p, void * buf) {
    auto * d = static_cast<iluvatar_adapter_context *>(p);
    d->table->buffer_free(static_cast<iluvatar_plugin_buffer *>(buf));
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
    auto *                     d      = static_cast<iluvatar_adapter_context *>(p);
    iluvatar_plugin_stream *   stream = nullptr;
    const enum iluvatar_status s = d->table->stream_create(static_cast<iluvatar_plugin_device *>(dev), &stream);
    *out                         = stream;
    return to_core_status(s);
}

void rt_stream_destroy(void * p, void * stream) {
    auto * d = static_cast<iluvatar_adapter_context *>(p);
    d->table->stream_destroy(static_cast<iluvatar_plugin_stream *>(stream));
}

enum flagos_core_status rt_stream_synchronize(void * p, void * stream) {
    auto * d = static_cast<iluvatar_adapter_context *>(p);
    return to_core_status(d->table->stream_synchronize(static_cast<iluvatar_plugin_stream *>(stream)));
}

bool rt_supports_op(void * p, const ggml_tensor * op) {
    auto * d = static_cast<iluvatar_adapter_context *>(p);
    return find_bound_kernel(*d, op) != nullptr;
}

void * rt_plan_create(void *) {
    return new iluvatar_plan_payload;
}

void rt_plan_destroy(void *, void * plan) {
    delete static_cast<iluvatar_plan_payload *>(plan);
}

void rt_plan_reset(void *, void * plan) {
    auto * pl = static_cast<iluvatar_plan_payload *>(plan);
    pl->steps.clear();
    pl->args.clear();
    pl->meta.clear();
    pl->workspace_size = 0;
}

bool rt_plan_build(void * p, void * plan_opaque, ggml_cgraph * cgraph, bool /*want_names*/,
                   flagos_core_plan_summary * out) {
    auto * d  = static_cast<iluvatar_adapter_context *>(p);
    auto * pl = static_cast<iluvatar_plan_payload *>(plan_opaque);

    const int n_nodes = ggml_graph_n_nodes(cgraph);

    // Fail-closed: build into temporary vectors first; commit only after every node validates.
    std::vector<iluvatar_launch_desc>    next_steps;
    std::vector<iluvatar_launch_arg>     next_args;
    std::vector<iluvatar_plan_step_meta> next_meta;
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
        const iluvatar_bound_kernel * bk = find_bound_kernel(*d, node);
        if (bk == nullptr || !data_ready(node)) {
            return false;
        }

        const iluvatar_manifest_kernel & k  = bk->spec;
        const int64_t                    ne = ggml_nelements(node);
        const uint64_t                   gx = (static_cast<uint64_t>(ne) + k.launch.block_elems - 1) /
                                              k.launch.block_elems;
        if (gx == 0 || gx > UINT32_MAX) {
            return false;
        }

        iluvatar_plan_step_meta meta = {};
        meta.node                    = node;
        meta.bound                   = bk;
        meta.arg_offset              = next_args.size();
        meta.n_args                  = static_cast<uint32_t>(k.args.size());

        // Compute per-step scratch layout (steps execute sequentially on one stream, so workspace is reused).
        size_t step_ws = 0;
        if (k.launch.global_scratch_bytes > 0) {
            meta.global_scratch_off = 0;
            step_ws                 = static_cast<size_t>(gx) * k.launch.num_ctas * k.launch.global_scratch_bytes;
        }
        if (k.launch.profile_scratch_bytes > 0) {
            meta.profile_scratch_off = align_up(step_ws, k.launch.profile_scratch_align);
            step_ws                  = meta.profile_scratch_off +
                                       static_cast<size_t>(gx) * k.launch.num_ctas * k.launch.profile_scratch_bytes;
        }
        if (step_ws > max_ws) {
            max_ws = step_ws;
        }

        for (size_t ai = 0; ai < k.args.size(); ++ai) {
            const iluvatar_manifest_arg & ma  = k.args[ai];
            iluvatar_launch_arg           arg = {};
            arg.kind                          = ma.kind;
            switch (ma.role) {
                case iluvatar_arg_role::src0:
                    arg.v.ptr_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(node->src[0]->data));
                    break;
                case iluvatar_arg_role::src1:
                    arg.v.ptr_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(node->src[1]->data));
                    break;
                case iluvatar_arg_role::dst:
                    arg.v.ptr_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(node->data));
                    break;
                case iluvatar_arg_role::nelements:
                    if (ma.kind == ILUVATAR_ARG_I64) {
                        arg.v.i64 = ne;
                    } else {
                        if (ne > INT32_MAX) {
                            return false;
                        }
                        arg.v.i32 = static_cast<int32_t>(ne);
                    }
                    break;
                case iluvatar_arg_role::global_scratch:
                    arg.v.ptr_addr          = 0;
                    meta.global_scratch_idx = static_cast<int32_t>(ai);
                    break;
                case iluvatar_arg_role::profile_scratch:
                    arg.v.ptr_addr           = 0;
                    meta.profile_scratch_idx = static_cast<int32_t>(ai);
                    break;
            }
            next_args.push_back(arg);
        }

        iluvatar_launch_desc desc = {};
        desc.kernel               = bk->kernel;
        desc.grid_x               = static_cast<uint32_t>(gx);
        desc.grid_y               = 1;
        desc.grid_z               = 1;
        desc.block_x              = k.launch.block_x;
        desc.block_y              = k.launch.block_y;
        desc.block_z              = k.launch.block_z;
        desc.shared_mem_bytes     = k.launch.shared_mem_bytes;
        desc.n_args               = meta.n_args;
        next_steps.push_back(desc);
        next_meta.push_back(meta);
    }

    pl->steps          = std::move(next_steps);
    pl->args           = std::move(next_args);
    pl->meta           = std::move(next_meta);
    pl->workspace_size = max_ws;
    for (size_t i = 0; i < pl->steps.size(); ++i) {
        pl->steps[i].args = pl->meta[i].n_args > 0 ? pl->args.data() + pl->meta[i].arg_offset : nullptr;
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
        out.push_back({ m.bound->id_num, m.node, m.bound->spec.id.c_str() });
    }
}

enum flagos_core_status rt_replay(void * p, void * stream, void * plan_opaque, size_t first, size_t count,
                                  void * /*ws_buf*/, void * ws_base, size_t ws_size, uint32_t flags) {
    auto * d  = static_cast<iluvatar_adapter_context *>(p);
    auto * pl = static_cast<iluvatar_plan_payload *>(plan_opaque);
    if (count == 0) {
        return FLAGOS_CORE_STATUS_SUCCESS;
    }
    if (first > pl->steps.size() || count > pl->steps.size() - first) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    if (pl->workspace_size > 0 && (ws_base == nullptr || ws_size < pl->workspace_size)) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }

    const uint64_t ws_addr      = ws_base != nullptr ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ws_base)) : 0;
    const uint32_t launch_flags = (flags & FLAGOS_CORE_REPLAY_SYNC_LAUNCH) != 0 ? FLAGOS_ILUVATAR_LAUNCH_SYNC : 0;

    for (size_t i = first; i < first + count; ++i) {
        const iluvatar_plan_step_meta & m = pl->meta[i];
        const iluvatar_manifest_launch & l = m.bound->spec.launch;
        if (m.global_scratch_idx >= 0) {
            pl->args[m.arg_offset + static_cast<size_t>(m.global_scratch_idx)].v.ptr_addr =
                l.global_scratch_bytes > 0 ? ws_addr + m.global_scratch_off : 0;
        }
        if (m.profile_scratch_idx >= 0) {
            pl->args[m.arg_offset + static_cast<size_t>(m.profile_scratch_idx)].v.ptr_addr =
                l.profile_scratch_bytes > 0 ? ws_addr + m.profile_scratch_off : 0;
        }
        pl->steps[i].flags = launch_flags;
    }

    return to_core_status(d->table->launch_batch(static_cast<iluvatar_plugin_stream *>(stream),
                                                 pl->steps.data() + first, count));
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

    g_device.plugin   = plugin;
    g_device.table    = table;
    g_device.dev      = pdev;
    g_device.dev_info = info;
    g_device.runtime  = info.runtime[0] != '\0' ? std::string(info.runtime) : std::string("corex");
    g_device.arch     = info.arch;
    g_device.target   = info.arch;
    g_device.kernels  = std::move(bound);

    flagos_core_device_context & cd = g_device.core_dev;
    cd.name                         = "FlagOS:Iluvatar:0";
    cd.description                  = info.name[0] != '\0' ? std::string(info.name) : std::string("Iluvatar BI-V150");
    cd.buft_name                    = "FlagOS:Iluvatar";
    cd.log_prefix                   = "FlagOS Iluvatar";
    cd.device_id                    = info.pci_bus_id;
    cd.ordinal                      = 0;
    cd.n_tiles                      = 0;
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

    if (!flagos_core_device_init(&cd, owner_reg)) {
        GGML_LOG_WARN("FlagOS Iluvatar: failed to initialize shared core device\n");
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
