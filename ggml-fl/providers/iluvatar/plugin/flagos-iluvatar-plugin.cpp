// Iluvatar BI-V150 CoreX Driver API plugin (libflagos-provider-iluvatar.{so,dylib}).
// Implements the frozen C11 typed-launch ABI v1 strictly over <cuda.h> Driver API.
// Zero test #ifdefs and zero test-only exports: runs identically on BI-V150 (CoreX libcuda.so.1)
// and on non-CoreX hosts when linked against tests/mock_corex/mock_corex_driver.cpp.

#include "../core/flagos-iluvatar-ext.h"
#include "../core/flagos-iluvatar-plugin.h"

#include <cuda.h>

#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

struct iluvatar_plugin_device {
    uint32_t  ordinal = 0;
    CUdevice  cu_dev  = 0;
    CUcontext cu_ctx  = nullptr;
};

struct iluvatar_plugin_buffer {
    iluvatar_plugin_device * dev  = nullptr;
    CUdeviceptr              dptr = 0;
    size_t                   size = 0;
};

struct iluvatar_plugin_stream {
    iluvatar_plugin_device * dev       = nullptr;
    CUstream                 cu_stream = nullptr;
};

struct iluvatar_plugin_module {
    iluvatar_plugin_device *              dev    = nullptr;
    CUmodule                              cu_mod = nullptr;
    std::vector<iluvatar_plugin_kernel *> kernels;
};

struct iluvatar_plugin_kernel {
    iluvatar_plugin_module * mod   = nullptr;
    CUfunction               cu_fn = nullptr;
};

struct iluvatar_plugin_event {
    iluvatar_plugin_device * dev      = nullptr;
    CUevent                  cu_event = nullptr;
};

struct iluvatar_plugin_graph_exec {
    iluvatar_plugin_device * dev     = nullptr;
    CUgraphExec              cu_exec = nullptr;
};

namespace {

constexpr size_t k_min_alloc_bytes = 256;

enum iluvatar_status map_cu_error(CUresult st) {
    if (st == CUDA_SUCCESS) {
        return ILUVATAR_STATUS_SUCCESS;
    }
    if (st == CUDA_ERROR_OUT_OF_MEMORY) {
        return ILUVATAR_STATUS_ALLOC_FAILED;
    }
    if (st == CUDA_ERROR_INVALID_VALUE) {
        return ILUVATAR_STATUS_INVALID_ARGUMENT;
    }
    return ILUVATAR_STATUS_FAILED;
}

bool bind_ctx(iluvatar_plugin_device * dev) {
    return dev != nullptr && dev->cu_ctx != nullptr && cuCtxSetCurrent(dev->cu_ctx) == CUDA_SUCCESS;
}

bool check_range(const iluvatar_plugin_buffer * buf, size_t off, size_t size) {
    return buf != nullptr && buf->dptr != 0 && off <= buf->size && size <= buf->size - off;
}

void infer_arch_name(int cc_major, int cc_minor, char * out, size_t out_sz) {
    if (cc_major == 7 && cc_minor == 0) {
        std::snprintf(out, out_sz, "ivcore10");
    } else if (cc_major == 7 && cc_minor == 1) {
        std::snprintf(out, out_sz, "ivcore11");
    } else if (cc_major == 8 && cc_minor == 0) {
        std::snprintf(out, out_sz, "ivcore20");
    } else if (cc_major == 9 && cc_minor == 0) {
        std::snprintf(out, out_sz, "ivcore30");
    } else {
        std::snprintf(out, out_sz, "ivcore%d%d", cc_major, cc_minor);
    }
}

enum iluvatar_status plugin_device_probe(uint32_t * out_count) {
    if (out_count == nullptr) {
        return ILUVATAR_STATUS_INVALID_ARGUMENT;
    }
    *out_count = 0;
    if (cuInit(0) != CUDA_SUCCESS) {
        return ILUVATAR_STATUS_SUCCESS;
    }
    int count = 0;
    if (cuDeviceGetCount(&count) != CUDA_SUCCESS || count <= 0) {
        return ILUVATAR_STATUS_SUCCESS;
    }
    *out_count = static_cast<uint32_t>(count);
    return ILUVATAR_STATUS_SUCCESS;
}

enum iluvatar_status plugin_device_open(uint32_t ordinal, iluvatar_plugin_device ** out_dev) {
    if (out_dev == nullptr) {
        return ILUVATAR_STATUS_INVALID_ARGUMENT;
    }
    *out_dev = nullptr;

    CUresult st = cuInit(0);
    if (st != CUDA_SUCCESS) {
        return map_cu_error(st);
    }
    CUdevice dev = 0;
    st           = cuDeviceGet(&dev, static_cast<int>(ordinal));
    if (st != CUDA_SUCCESS) {
        return map_cu_error(st);
    }
    CUcontext ctx = nullptr;
    st            = cuDevicePrimaryCtxRetain(&ctx, dev);
    if (st != CUDA_SUCCESS) {
        return map_cu_error(st);
    }
    st = cuCtxSetCurrent(ctx);
    if (st != CUDA_SUCCESS) {
        cuDevicePrimaryCtxRelease(dev);
        return map_cu_error(st);
    }

    auto * h   = new iluvatar_plugin_device;
    h->ordinal = ordinal;
    h->cu_dev  = dev;
    h->cu_ctx  = ctx;
    *out_dev   = h;
    return ILUVATAR_STATUS_SUCCESS;
}

void plugin_device_close(iluvatar_plugin_device * dev) {
    if (dev == nullptr) {
        return;
    }
    cuDevicePrimaryCtxRelease(dev->cu_dev);
    delete dev;
}

enum iluvatar_status plugin_device_info(iluvatar_plugin_device * dev, struct iluvatar_device_info * out_info) {
    if (dev == nullptr || out_info == nullptr || out_info->struct_size < sizeof(struct iluvatar_device_info)) {
        return ILUVATAR_STATUS_INVALID_ARGUMENT;
    }
    if (!bind_ctx(dev)) {
        return ILUVATAR_STATUS_FAILED;
    }

    const uint32_t saved_size = out_info->struct_size;
    std::memset(out_info, 0, sizeof(*out_info));
    out_info->struct_size = saved_size;
    out_info->ordinal     = dev->ordinal;

    int cc_major = 0, cc_minor = 0, sm_count = 0, warp_size = 0;
    if (cuDeviceGetAttribute(&cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev->cu_dev) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev->cu_dev) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev->cu_dev) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&warp_size, CU_DEVICE_ATTRIBUTE_WARP_SIZE, dev->cu_dev) != CUDA_SUCCESS) {
        return ILUVATAR_STATUS_FAILED;
    }

    out_info->cc_major  = cc_major > 0 ? static_cast<uint32_t>(cc_major) : 0;
    out_info->cc_minor  = cc_minor >= 0 ? static_cast<uint32_t>(cc_minor) : 0;
    out_info->sm_count  = sm_count > 0 ? static_cast<uint32_t>(sm_count) : 0;
    out_info->warp_size = warp_size > 0 ? static_cast<uint32_t>(warp_size) : 0;

    size_t total_bytes = 0;
    if (cuDeviceTotalMem(&total_bytes, dev->cu_dev) == CUDA_SUCCESS) {
        out_info->total_mem_bytes = static_cast<uint64_t>(total_bytes);
    }

    if (cuDeviceGetName(out_info->name, static_cast<int>(sizeof(out_info->name)), dev->cu_dev) != CUDA_SUCCESS ||
        out_info->name[0] == '\0') {
        std::snprintf(out_info->name, sizeof(out_info->name), "Iluvatar BI-V150");
    }
    infer_arch_name(cc_major, cc_minor, out_info->arch, sizeof(out_info->arch));

    if (cuDeviceGetPCIBusId(out_info->pci_bus_id, static_cast<int>(sizeof(out_info->pci_bus_id)), dev->cu_dev) !=
        CUDA_SUCCESS) {
        out_info->pci_bus_id[0] = '\0';
    }

    int drv_ver = 0;
    if (cuDriverGetVersion(&drv_ver) == CUDA_SUCCESS && drv_ver > 0) {
        std::snprintf(out_info->runtime, sizeof(out_info->runtime), "corex-cu%d.%d", drv_ver / 1000,
                      (drv_ver % 1000) / 10);
    } else {
        std::snprintf(out_info->runtime, sizeof(out_info->runtime), "corex");
    }

    out_info->uuid_hi = 0x494C555642495631ULL;
    out_info->uuid_lo = (static_cast<uint64_t>(out_info->cc_major) << 32) |
                        (static_cast<uint64_t>(out_info->cc_minor) << 24) |
                        static_cast<uint64_t>(dev->ordinal + 1u);
    return ILUVATAR_STATUS_SUCCESS;
}

enum iluvatar_status plugin_device_memory(iluvatar_plugin_device * dev, size_t * out_free, size_t * out_total) {
    if (dev == nullptr) {
        return ILUVATAR_STATUS_INVALID_ARGUMENT;
    }
    if (!bind_ctx(dev)) {
        return ILUVATAR_STATUS_FAILED;
    }
    size_t   f  = 0;
    size_t   t  = 0;
    CUresult st = cuMemGetInfo(&f, &t);
    if (st != CUDA_SUCCESS) {
        return map_cu_error(st);
    }
    if (out_free != nullptr) {
        *out_free = f;
    }
    if (out_total != nullptr) {
        *out_total = t;
    }
    return ILUVATAR_STATUS_SUCCESS;
}

enum iluvatar_status plugin_buffer_alloc(iluvatar_plugin_device * dev, size_t size, iluvatar_plugin_buffer ** out_buf) {
    if (dev == nullptr || out_buf == nullptr) {
        return ILUVATAR_STATUS_INVALID_ARGUMENT;
    }
    *out_buf = nullptr;
    if (!bind_ctx(dev)) {
        return ILUVATAR_STATUS_FAILED;
    }
    const size_t alloc_size = size > 0 ? size : k_min_alloc_bytes;
    CUdeviceptr  dptr       = 0;
    CUresult     st         = cuMemAlloc(&dptr, alloc_size);
    if (st != CUDA_SUCCESS || dptr == 0) {
        return map_cu_error(st != CUDA_SUCCESS ? st : CUDA_ERROR_OUT_OF_MEMORY);
    }
    auto * b = new iluvatar_plugin_buffer;
    b->dev   = dev;
    b->dptr  = dptr;
    b->size  = alloc_size;
    *out_buf = b;
    return ILUVATAR_STATUS_SUCCESS;
}

void plugin_buffer_free(iluvatar_plugin_buffer * buf) {
    if (buf == nullptr) {
        return;
    }
    if (buf->dptr != 0 && bind_ctx(buf->dev)) {
        cuMemFree(buf->dptr);
    }
    delete buf;
}

void * plugin_buffer_base(iluvatar_plugin_buffer * buf) {
    return buf != nullptr ? reinterpret_cast<void *>(static_cast<uintptr_t>(buf->dptr)) : nullptr;
}

enum iluvatar_status plugin_buffer_clear(iluvatar_plugin_buffer * buf, uint8_t value, size_t size) {
    if (buf == nullptr) {
        return ILUVATAR_STATUS_INVALID_ARGUMENT;
    }
    const size_t n = size > 0 ? size : buf->size;
    if (n == 0) {
        return ILUVATAR_STATUS_SUCCESS;
    }
    if (!check_range(buf, 0, n)) {
        return ILUVATAR_STATUS_INVALID_ARGUMENT;
    }
    if (!bind_ctx(buf->dev)) {
        return ILUVATAR_STATUS_FAILED;
    }
    CUresult st = cuMemsetD8(buf->dptr, value, n);
    if (st == CUDA_SUCCESS) {
        st = cuStreamSynchronize(nullptr);
    }
    return map_cu_error(st);
}

enum iluvatar_status plugin_mem_write(iluvatar_plugin_buffer * buf, size_t off, const void * src, size_t size) {
    if (size == 0) {
        return ILUVATAR_STATUS_SUCCESS;
    }
    if (src == nullptr || !check_range(buf, off, size)) {
        return ILUVATAR_STATUS_INVALID_ARGUMENT;
    }
    if (!bind_ctx(buf->dev)) {
        return ILUVATAR_STATUS_FAILED;
    }
    CUresult st = cuMemcpyHtoD(buf->dptr + off, src, size);
    if (st == CUDA_SUCCESS) {
        st = cuStreamSynchronize(nullptr);
    }
    return map_cu_error(st);
}

enum iluvatar_status plugin_mem_read(iluvatar_plugin_buffer * buf, size_t off, void * dst, size_t size) {
    if (size == 0) {
        return ILUVATAR_STATUS_SUCCESS;
    }
    if (dst == nullptr || !check_range(buf, off, size)) {
        return ILUVATAR_STATUS_INVALID_ARGUMENT;
    }
    if (!bind_ctx(buf->dev)) {
        return ILUVATAR_STATUS_FAILED;
    }
    return map_cu_error(cuMemcpyDtoH(dst, buf->dptr + off, size));
}

enum iluvatar_status plugin_mem_fill(iluvatar_plugin_buffer * buf, size_t off, uint8_t value, size_t size) {
    if (size == 0) {
        return ILUVATAR_STATUS_SUCCESS;
    }
    if (!check_range(buf, off, size)) {
        return ILUVATAR_STATUS_INVALID_ARGUMENT;
    }
    if (!bind_ctx(buf->dev)) {
        return ILUVATAR_STATUS_FAILED;
    }
    CUresult st = cuMemsetD8(buf->dptr + off, value, size);
    if (st == CUDA_SUCCESS) {
        st = cuStreamSynchronize(nullptr);
    }
    return map_cu_error(st);
}

enum iluvatar_status plugin_mem_copy_d2d(iluvatar_plugin_buffer * dst, size_t dst_off, iluvatar_plugin_buffer * src,
                                         size_t src_off, size_t size) {
    if (size == 0) {
        return ILUVATAR_STATUS_SUCCESS;
    }
    if (!check_range(dst, dst_off, size) || !check_range(src, src_off, size) || dst->dev != src->dev) {
        return ILUVATAR_STATUS_INVALID_ARGUMENT;
    }
    if (!bind_ctx(dst->dev)) {
        return ILUVATAR_STATUS_FAILED;
    }
    CUresult st = cuMemcpyDtoD(dst->dptr + dst_off, src->dptr + src_off, size);
    if (st == CUDA_SUCCESS) {
        st = cuStreamSynchronize(nullptr);
    }
    return map_cu_error(st);
}

enum iluvatar_status plugin_stream_create(iluvatar_plugin_device * dev, iluvatar_plugin_stream ** out_stream) {
    if (dev == nullptr || out_stream == nullptr) {
        return ILUVATAR_STATUS_INVALID_ARGUMENT;
    }
    *out_stream = nullptr;
    if (!bind_ctx(dev)) {
        return ILUVATAR_STATUS_FAILED;
    }
    CUstream cu_s = nullptr;
    CUresult st   = cuStreamCreate(&cu_s, CU_STREAM_DEFAULT);
    if (st != CUDA_SUCCESS) {
        return map_cu_error(st);
    }
    auto * s     = new iluvatar_plugin_stream;
    s->dev       = dev;
    s->cu_stream = cu_s;
    *out_stream  = s;
    return ILUVATAR_STATUS_SUCCESS;
}

void plugin_stream_destroy(iluvatar_plugin_stream * stream) {
    if (stream == nullptr) {
        return;
    }
    if (bind_ctx(stream->dev) && stream->cu_stream != nullptr) {
        cuStreamDestroy(stream->cu_stream);
    }
    delete stream;
}

enum iluvatar_status plugin_stream_synchronize(iluvatar_plugin_stream * stream) {
    if (stream == nullptr || stream->cu_stream == nullptr) {
        return ILUVATAR_STATUS_INVALID_ARGUMENT;
    }
    if (!bind_ctx(stream->dev)) {
        return ILUVATAR_STATUS_FAILED;
    }
    return map_cu_error(cuStreamSynchronize(stream->cu_stream));
}

enum iluvatar_status plugin_module_load_data(iluvatar_plugin_device * dev, const void * data, size_t size,
                                             iluvatar_plugin_module ** out_mod) {
    if (dev == nullptr || data == nullptr || size == 0 || out_mod == nullptr) {
        return ILUVATAR_STATUS_INVALID_ARGUMENT;
    }
    *out_mod = nullptr;
    if (!bind_ctx(dev)) {
        return ILUVATAR_STATUS_FAILED;
    }
    std::vector<uint8_t> image(size + 1, 0);
    std::memcpy(image.data(), data, size);

    CUmodule cu_mod = nullptr;
    CUresult st     = cuModuleLoadData(&cu_mod, image.data());
    if (st != CUDA_SUCCESS || cu_mod == nullptr) {
        return map_cu_error(st != CUDA_SUCCESS ? st : CUDA_ERROR_UNKNOWN);
    }
    auto * m  = new iluvatar_plugin_module;
    m->dev    = dev;
    m->cu_mod = cu_mod;
    *out_mod  = m;
    return ILUVATAR_STATUS_SUCCESS;
}

void plugin_module_unload(iluvatar_plugin_module * mod) {
    if (mod == nullptr) {
        return;
    }
    for (iluvatar_plugin_kernel * k : mod->kernels) {
        delete k;
    }
    mod->kernels.clear();
    if (mod->cu_mod != nullptr && bind_ctx(mod->dev)) {
        cuModuleUnload(mod->cu_mod);
    }
    delete mod;
}

enum iluvatar_status plugin_kernel_get(iluvatar_plugin_module * mod, const char * symbol,
                                       iluvatar_plugin_kernel ** out_kernel) {
    if (mod == nullptr || symbol == nullptr || *symbol == '\0' || out_kernel == nullptr) {
        return ILUVATAR_STATUS_INVALID_ARGUMENT;
    }
    *out_kernel = nullptr;
    if (!bind_ctx(mod->dev)) {
        return ILUVATAR_STATUS_FAILED;
    }
    CUfunction fn = nullptr;
    CUresult   st = cuModuleGetFunction(&fn, mod->cu_mod, symbol);
    if (st != CUDA_SUCCESS || fn == nullptr) {
        return map_cu_error(st != CUDA_SUCCESS ? st : CUDA_ERROR_NOT_FOUND);
    }
    auto * k = new iluvatar_plugin_kernel;
    k->mod   = mod;
    k->cu_fn = fn;
    mod->kernels.push_back(k);
    *out_kernel = k;
    return ILUVATAR_STATUS_SUCCESS;
}

struct packed_arg_slot {
    union {
        CUdeviceptr ptr;
        int32_t     i32;
        int64_t     i64;
        float       f32;
        double      f64;
        int16_t     i16;
        int8_t      i8;
    } u;
};

enum iluvatar_status plugin_launch_batch(iluvatar_plugin_stream * stream, const struct iluvatar_launch_desc * steps,
                                         size_t count) {
    if (count == 0) {
        return ILUVATAR_STATUS_SUCCESS;
    }
    if (stream == nullptr || stream->cu_stream == nullptr || steps == nullptr) {
        return ILUVATAR_STATUS_INVALID_ARGUMENT;
    }
    if (!bind_ctx(stream->dev)) {
        return ILUVATAR_STATUS_FAILED;
    }

    std::vector<packed_arg_slot> storage;
    std::vector<void *>          params;

    for (size_t i = 0; i < count; ++i) {
        const struct iluvatar_launch_desc & s = steps[i];
        if (s.kernel == nullptr || s.kernel->cu_fn == nullptr || s.grid_x == 0 || s.grid_y == 0 || s.grid_z == 0 ||
            s.block_x == 0 || s.block_y == 0 || s.block_z == 0 || (s.n_args > 0 && s.args == nullptr)) {
            return ILUVATAR_STATUS_INVALID_ARGUMENT;
        }

        storage.resize(s.n_args);
        params.resize(s.n_args);
        for (uint32_t a = 0; a < s.n_args; ++a) {
            const struct iluvatar_launch_arg & arg = s.args[a];
            switch (arg.kind) {
                case ILUVATAR_ARG_PTR_DEVICE:
                    storage[a].u.ptr = static_cast<CUdeviceptr>(arg.v.ptr_addr);
                    params[a]        = &storage[a].u.ptr;
                    break;
                case ILUVATAR_ARG_I32:
                    storage[a].u.i32 = arg.v.i32;
                    params[a]        = &storage[a].u.i32;
                    break;
                case ILUVATAR_ARG_I64:
                    storage[a].u.i64 = arg.v.i64;
                    params[a]        = &storage[a].u.i64;
                    break;
                case ILUVATAR_ARG_F32:
                    storage[a].u.f32 = arg.v.f32;
                    params[a]        = &storage[a].u.f32;
                    break;
                case ILUVATAR_ARG_F64:
                    storage[a].u.f64 = arg.v.f64;
                    params[a]        = &storage[a].u.f64;
                    break;
                case ILUVATAR_ARG_I16:
                    storage[a].u.i16 = arg.v.i16;
                    params[a]        = &storage[a].u.i16;
                    break;
                case ILUVATAR_ARG_I8:
                    storage[a].u.i8 = arg.v.i8;
                    params[a]       = &storage[a].u.i8;
                    break;
                default:
                    return ILUVATAR_STATUS_INVALID_ARGUMENT;
            }
        }

        CUresult st = cuLaunchKernel(s.kernel->cu_fn, s.grid_x, s.grid_y, s.grid_z, s.block_x, s.block_y, s.block_z,
                                     s.shared_mem_bytes, stream->cu_stream, s.n_args > 0 ? params.data() : nullptr,
                                     nullptr);
        if (st != CUDA_SUCCESS) {
            return map_cu_error(st);
        }
        if ((s.flags & FLAGOS_ILUVATAR_LAUNCH_SYNC) != 0) {
            st = cuStreamSynchronize(stream->cu_stream);
            if (st != CUDA_SUCCESS) {
                return map_cu_error(st);
            }
        }
    }
    return ILUVATAR_STATUS_SUCCESS;
}

enum iluvatar_status profile_event_create(iluvatar_plugin_device * dev, iluvatar_plugin_event ** out_event) {
    if (dev == nullptr || out_event == nullptr) {
        return ILUVATAR_STATUS_INVALID_ARGUMENT;
    }
    *out_event = nullptr;
    if (!bind_ctx(dev)) {
        return ILUVATAR_STATUS_FAILED;
    }
    CUevent        ev = nullptr;
    const CUresult st = cuEventCreate(&ev, CU_EVENT_DEFAULT);
    if (st != CUDA_SUCCESS || ev == nullptr) {
        return map_cu_error(st != CUDA_SUCCESS ? st : CUDA_ERROR_UNKNOWN);
    }
    auto * wrap    = new iluvatar_plugin_event;
    wrap->dev      = dev;
    wrap->cu_event = ev;
    *out_event     = wrap;
    return ILUVATAR_STATUS_SUCCESS;
}

void profile_event_destroy(iluvatar_plugin_event * event) {
    if (event == nullptr) {
        return;
    }
    if (event->dev != nullptr && event->cu_event != nullptr && bind_ctx(event->dev)) {
        cuEventDestroy(event->cu_event);
    }
    delete event;
}

enum iluvatar_status profile_event_record(iluvatar_plugin_event * event, iluvatar_plugin_stream * stream) {
    if (event == nullptr || event->cu_event == nullptr || stream == nullptr || stream->cu_stream == nullptr) {
        return ILUVATAR_STATUS_INVALID_ARGUMENT;
    }
    if (!bind_ctx(stream->dev)) {
        return ILUVATAR_STATUS_FAILED;
    }
    return map_cu_error(cuEventRecord(event->cu_event, stream->cu_stream));
}

enum iluvatar_status profile_event_elapsed_ms(iluvatar_plugin_event * start, iluvatar_plugin_event * end,
                                              float * out_ms) {
    if (start == nullptr || start->cu_event == nullptr || end == nullptr || end->cu_event == nullptr ||
        out_ms == nullptr) {
        return ILUVATAR_STATUS_INVALID_ARGUMENT;
    }
    if (!bind_ctx(start->dev)) {
        return ILUVATAR_STATUS_FAILED;
    }
    float          ms = 0.0f;
    const CUresult st = cuEventElapsedTime(&ms, start->cu_event, end->cu_event);
    if (st != CUDA_SUCCESS) {
        return map_cu_error(st);
    }
    *out_ms = ms;
    return ILUVATAR_STATUS_SUCCESS;
}

const iluvatar_profile_v1 k_profile_table = {
    /* .api_version      = */ FLAGOS_ILUVATAR_PROFILE_API_VERSION,
    /* .struct_size      = */ sizeof(iluvatar_profile_v1),
    /* .event_create     = */ profile_event_create,
    /* .event_destroy    = */ profile_event_destroy,
    /* .event_record     = */ profile_event_record,
    /* .event_elapsed_ms = */ profile_event_elapsed_ms,
};

std::atomic<uint64_t> g_graph_capture_begins{ 0 };
std::atomic<uint64_t> g_graph_capture_ends{ 0 };
std::atomic<uint64_t> g_graph_instantiations{ 0 };
std::atomic<uint64_t> g_graph_launches{ 0 };
std::atomic<uint64_t> g_graph_destroys{ 0 };

enum iluvatar_status graph_capture_begin(iluvatar_plugin_stream * stream) {
    if (stream == nullptr || stream->cu_stream == nullptr) {
        return ILUVATAR_STATUS_INVALID_ARGUMENT;
    }
    if (!bind_ctx(stream->dev)) {
        return ILUVATAR_STATUS_FAILED;
    }
    const CUresult st = cuStreamBeginCapture(stream->cu_stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
    if (st == CUDA_SUCCESS) {
        g_graph_capture_begins.fetch_add(1, std::memory_order_relaxed);
    }
    return map_cu_error(st);
}

enum iluvatar_status graph_capture_end(iluvatar_plugin_stream * stream, iluvatar_plugin_graph_exec ** out_exec) {
    if (stream == nullptr || stream->cu_stream == nullptr || out_exec == nullptr) {
        return ILUVATAR_STATUS_INVALID_ARGUMENT;
    }
    *out_exec = nullptr;
    if (!bind_ctx(stream->dev)) {
        return ILUVATAR_STATUS_FAILED;
    }
    CUgraph        graph = nullptr;
    const CUresult est   = cuStreamEndCapture(stream->cu_stream, &graph);
    if (est != CUDA_SUCCESS || graph == nullptr) {
        return map_cu_error(est != CUDA_SUCCESS ? est : CUDA_ERROR_UNKNOWN);
    }
    g_graph_capture_ends.fetch_add(1, std::memory_order_relaxed);
    CUgraphExec exec = nullptr;
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
    const CUresult ist = cuGraphInstantiate(&exec, graph, 0);
#else
    const CUresult ist = cuGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
#endif
    cuGraphDestroy(graph);
    if (ist != CUDA_SUCCESS || exec == nullptr) {
        return map_cu_error(ist != CUDA_SUCCESS ? ist : CUDA_ERROR_UNKNOWN);
    }
    g_graph_instantiations.fetch_add(1, std::memory_order_relaxed);
    auto * wrap   = new iluvatar_plugin_graph_exec;
    wrap->dev     = stream->dev;
    wrap->cu_exec = exec;
    *out_exec     = wrap;
    return ILUVATAR_STATUS_SUCCESS;
}

enum iluvatar_status graph_launch(iluvatar_plugin_graph_exec * exec, iluvatar_plugin_stream * stream) {
    if (exec == nullptr || exec->cu_exec == nullptr || stream == nullptr || stream->cu_stream == nullptr) {
        return ILUVATAR_STATUS_INVALID_ARGUMENT;
    }
    if (!bind_ctx(stream->dev)) {
        return ILUVATAR_STATUS_FAILED;
    }
    const CUresult st = cuGraphLaunch(exec->cu_exec, stream->cu_stream);
    if (st == CUDA_SUCCESS) {
        g_graph_launches.fetch_add(1, std::memory_order_relaxed);
    }
    return map_cu_error(st);
}

void graph_destroy(iluvatar_plugin_graph_exec * exec) {
    if (exec == nullptr) {
        return;
    }
    if (exec->dev != nullptr && exec->cu_exec != nullptr && bind_ctx(exec->dev)) {
        cuGraphExecDestroy(exec->cu_exec);
        g_graph_destroys.fetch_add(1, std::memory_order_relaxed);
    }
    delete exec;
}

void graph_stats_get(iluvatar_graph_stats * out) {
    if (out == nullptr) {
        return;
    }
    out->capture_begins       = g_graph_capture_begins.load(std::memory_order_relaxed);
    out->capture_ends         = g_graph_capture_ends.load(std::memory_order_relaxed);
    out->graph_instantiations = g_graph_instantiations.load(std::memory_order_relaxed);
    out->graph_launches       = g_graph_launches.load(std::memory_order_relaxed);
    out->graph_destroys       = g_graph_destroys.load(std::memory_order_relaxed);
}

void graph_stats_reset(void) {
    g_graph_capture_begins.store(0, std::memory_order_relaxed);
    g_graph_capture_ends.store(0, std::memory_order_relaxed);
    g_graph_instantiations.store(0, std::memory_order_relaxed);
    g_graph_launches.store(0, std::memory_order_relaxed);
    g_graph_destroys.store(0, std::memory_order_relaxed);
}

const iluvatar_graph_v1 k_graph_table = {
    /* .api_version   = */ FLAGOS_ILUVATAR_GRAPH_API_VERSION,
    /* .struct_size   = */ sizeof(iluvatar_graph_v1),
    /* .capture_begin = */ graph_capture_begin,
    /* .capture_end   = */ graph_capture_end,
    /* .graph_launch  = */ graph_launch,
    /* .graph_destroy = */ graph_destroy,
};

const iluvatar_graph_stats_v1 k_graph_stats_table = {
    /* .api_version = */ FLAGOS_ILUVATAR_GRAPH_STATS_API_VERSION,
    /* .struct_size = */ sizeof(iluvatar_graph_stats_v1),
    /* .get         = */ graph_stats_get,
    /* .reset       = */ graph_stats_reset,
};

void * plugin_get_proc_address(const char * name) {
    if (name == nullptr) {
        return nullptr;
    }
    if (std::strcmp(name, FLAGOS_ILUVATAR_PROFILE_V1_NAME) == 0) {
        return const_cast<iluvatar_profile_v1 *>(&k_profile_table);
    }
    if (std::strcmp(name, FLAGOS_ILUVATAR_GRAPH_V1_NAME) == 0) {
        return const_cast<iluvatar_graph_v1 *>(&k_graph_table);
    }
    if (std::strcmp(name, FLAGOS_ILUVATAR_GRAPH_STATS_V1_NAME) == 0) {
        return const_cast<iluvatar_graph_stats_v1 *>(&k_graph_stats_table);
    }
    return nullptr;
}

const iluvatar_plugin_v1 k_plugin_table = {
    /* .api_version        = */ FLAGOS_ILUVATAR_PLUGIN_API_VERSION,
    /* .struct_size        = */ sizeof(iluvatar_plugin_v1),
    /* .device_probe       = */ plugin_device_probe,
    /* .device_open        = */ plugin_device_open,
    /* .device_close       = */ plugin_device_close,
    /* .device_info        = */ plugin_device_info,
    /* .device_memory      = */ plugin_device_memory,
    /* .buffer_alloc       = */ plugin_buffer_alloc,
    /* .buffer_free        = */ plugin_buffer_free,
    /* .buffer_base        = */ plugin_buffer_base,
    /* .buffer_clear       = */ plugin_buffer_clear,
    /* .mem_write          = */ plugin_mem_write,
    /* .mem_read           = */ plugin_mem_read,
    /* .mem_fill           = */ plugin_mem_fill,
    /* .mem_copy_d2d       = */ plugin_mem_copy_d2d,
    /* .stream_create      = */ plugin_stream_create,
    /* .stream_destroy     = */ plugin_stream_destroy,
    /* .stream_synchronize = */ plugin_stream_synchronize,
    /* .module_load_data   = */ plugin_module_load_data,
    /* .module_unload      = */ plugin_module_unload,
    /* .kernel_get         = */ plugin_kernel_get,
    /* .launch_batch       = */ plugin_launch_batch,
    /* .get_proc_address   = */ plugin_get_proc_address,
};

}  // namespace

extern "C" FLAGOS_ILUVATAR_PLUGIN_EXPORT const iluvatar_plugin_v1 * flagos_iluvatar_plugin_v1(void) {
    return &k_plugin_table;
}
