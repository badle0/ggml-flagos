// Test-only CoreX Driver API mock for running the unmodified flagos-iluvatar-plugin.cpp
// on non-CoreX hosts (e.g. macOS CI). Maps device buffers with PROT_NONE via mmap so any
// accidental host dereference triggers an immediate SIGSEGV, stores real bytes in a shadow
// table, and executes reference kernels by symbol name directly from cuLaunchKernel params[].

#include "cuda.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {

#ifndef FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT
#    define FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT 1
#endif

constexpr uint64_t k_total_vram_bytes = 32ULL << 30;
constexpr int      k_mock_ctx_token   = 0x1;
constexpr int      k_mock_stream_tok  = 0x2;

struct shadow_allocation {
    void *               guard_addr = nullptr;
    size_t               mmap_size  = 0;
    size_t               req_size   = 0;
    std::vector<uint8_t> bytes;
};

struct mock_function {
    std::string symbol;
};

struct mock_module {
    bool                         loaded = true;
    std::vector<mock_function *> fns;
};

std::mutex                                  g_mu;
std::map<uintptr_t, shadow_allocation>      g_allocs;
size_t                                      g_allocated_bytes = 0;
CUcontext                                   g_current_ctx     = nullptr;

size_t page_align(size_t n) {
    const long ps = ::sysconf(_SC_PAGESIZE);
    const size_t p = ps > 0 ? static_cast<size_t>(ps) : 4096u;
    return ((n + p - 1) / p) * p;
}

// Finds the shadow allocation covering [addr, addr + size) and returns pointer into shadow bytes.
uint8_t * resolve_shadow_locked(CUdeviceptr addr, size_t size) {
    if (addr == 0) {
        return nullptr;
    }
    const uintptr_t p = static_cast<uintptr_t>(addr);
    auto            it = g_allocs.upper_bound(p);
    if (it == g_allocs.begin()) {
        return nullptr;
    }
    --it;
    const uintptr_t base = it->first;
    shadow_allocation & a = it->second;
    if (p < base) {
        return nullptr;
    }
    const size_t off = static_cast<size_t>(p - base);
    if (off > a.req_size || size > a.req_size - off) {
        return nullptr;
    }
    return a.bytes.data() + off;
}

}  // namespace

extern "C" {

CUresult cuInit(unsigned int) {
    return CUDA_SUCCESS;
}

CUresult cuDriverGetVersion(int * driverVersion) {
    if (driverVersion == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *driverVersion = 10020;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetCount(int * count) {
    if (count == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *count = FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGet(CUdevice * device, int ordinal) {
    if (device == nullptr || ordinal < 0 || ordinal >= FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT) {
        return CUDA_ERROR_NO_DEVICE;
    }
    *device = ordinal;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetName(char * name, int len, CUdevice dev) {
    if (name == nullptr || len <= 0 || dev < 0 || dev >= FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    std::snprintf(name, static_cast<size_t>(len), "Iluvatar BI-V150 (host mock)");
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetAttribute(int * pi, CUdevice_attribute attrib, CUdevice dev) {
    if (pi == nullptr || dev < 0 || dev >= FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    switch (attrib) {
        case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: *pi = 7; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: *pi = 1; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT:     *pi = 16; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_WARP_SIZE:                *pi = 64; return CUDA_SUCCESS;
    }
    return CUDA_ERROR_INVALID_VALUE;
}

CUresult cuDeviceTotalMem(size_t * bytes, CUdevice dev) {
    if (bytes == nullptr || dev < 0 || dev >= FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *bytes = static_cast<size_t>(k_total_vram_bytes);
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetPCIBusId(char * pciBusId, int len, CUdevice dev) {
    if (pciBusId == nullptr || len <= 0 || dev < 0 || dev >= FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    std::snprintf(pciBusId, static_cast<size_t>(len), "0000:16:00.0");
    return CUDA_SUCCESS;
}

CUresult cuDevicePrimaryCtxRetain(CUcontext * pctx, CUdevice dev) {
    if (pctx == nullptr || dev < 0 || dev >= FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *pctx = const_cast<int *>(&k_mock_ctx_token);
    return CUDA_SUCCESS;
}

CUresult cuDevicePrimaryCtxRelease(CUdevice) {
    return CUDA_SUCCESS;
}

CUresult cuCtxSetCurrent(CUcontext ctx) {
    std::lock_guard<std::mutex> lock(g_mu);
    g_current_ctx = ctx;
    return CUDA_SUCCESS;
}

CUresult cuMemGetInfo(size_t * free_mem, size_t * total_mem) {
    std::lock_guard<std::mutex> lock(g_mu);
    const size_t total = static_cast<size_t>(k_total_vram_bytes);
    if (total_mem != nullptr) {
        *total_mem = total;
    }
    if (free_mem != nullptr) {
        *free_mem = g_allocated_bytes < total ? total - g_allocated_bytes : 0;
    }
    return CUDA_SUCCESS;
}

CUresult cuMemAlloc(CUdeviceptr * dptr, size_t bytesize) {
    if (dptr == nullptr || bytesize == 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const size_t map_sz = page_align(bytesize);
    void *       guard  = ::mmap(nullptr, map_sz, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (guard == MAP_FAILED) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    std::lock_guard<std::mutex> lock(g_mu);
    shadow_allocation a;
    a.guard_addr = guard;
    a.mmap_size  = map_sz;
    a.req_size   = bytesize;
    a.bytes.assign(bytesize, 0);
    const uintptr_t key = reinterpret_cast<uintptr_t>(guard);
    g_allocs[key]       = std::move(a);
    g_allocated_bytes += bytesize;
    *dptr = static_cast<CUdeviceptr>(key);
    return CUDA_SUCCESS;
}

CUresult cuMemFree(CUdeviceptr dptr) {
    if (dptr == 0) {
        return CUDA_SUCCESS;
    }
    std::lock_guard<std::mutex> lock(g_mu);
    const uintptr_t key = static_cast<uintptr_t>(dptr);
    auto            it  = g_allocs.find(key);
    if (it == g_allocs.end()) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    g_allocated_bytes -= it->second.req_size;
    ::munmap(it->second.guard_addr, it->second.mmap_size);
    g_allocs.erase(it);
    return CUDA_SUCCESS;
}

CUresult cuMemsetD8(CUdeviceptr dstDevice, unsigned char uc, size_t N) {
    if (N == 0) {
        return CUDA_SUCCESS;
    }
    std::lock_guard<std::mutex> lock(g_mu);
    uint8_t * dst = resolve_shadow_locked(dstDevice, N);
    if (dst == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    std::memset(dst, uc, N);
    return CUDA_SUCCESS;
}

CUresult cuMemcpyHtoD(CUdeviceptr dstDevice, const void * srcHost, size_t ByteCount) {
    if (ByteCount == 0) {
        return CUDA_SUCCESS;
    }
    if (srcHost == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    std::lock_guard<std::mutex> lock(g_mu);
    uint8_t * dst = resolve_shadow_locked(dstDevice, ByteCount);
    if (dst == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    std::memcpy(dst, srcHost, ByteCount);
    return CUDA_SUCCESS;
}

CUresult cuMemcpyDtoH(void * dstHost, CUdeviceptr srcDevice, size_t ByteCount) {
    if (ByteCount == 0) {
        return CUDA_SUCCESS;
    }
    if (dstHost == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    std::lock_guard<std::mutex> lock(g_mu);
    const uint8_t * src = resolve_shadow_locked(srcDevice, ByteCount);
    if (src == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    std::memcpy(dstHost, src, ByteCount);
    return CUDA_SUCCESS;
}

CUresult cuMemcpyDtoD(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) {
    if (ByteCount == 0) {
        return CUDA_SUCCESS;
    }
    std::lock_guard<std::mutex> lock(g_mu);
    uint8_t *       dst = resolve_shadow_locked(dstDevice, ByteCount);
    const uint8_t * src = resolve_shadow_locked(srcDevice, ByteCount);
    if (dst == nullptr || src == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    std::memmove(dst, src, ByteCount);
    return CUDA_SUCCESS;
}

CUresult cuStreamCreate(CUstream * phStream, unsigned int) {
    if (phStream == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *phStream = const_cast<int *>(&k_mock_stream_tok);
    return CUDA_SUCCESS;
}

CUresult cuStreamDestroy(CUstream) {
    return CUDA_SUCCESS;
}

CUresult cuStreamSynchronize(CUstream) {
    return CUDA_SUCCESS;
}

CUresult cuModuleLoadData(CUmodule * module, const void * image) {
    if (module == nullptr || image == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *module = new mock_module;
    return CUDA_SUCCESS;
}

CUresult cuModuleUnload(CUmodule hmod) {
    auto * m = static_cast<mock_module *>(hmod);
    if (m != nullptr) {
        for (mock_function * fn : m->fns) {
            delete fn;
        }
        delete m;
    }
    return CUDA_SUCCESS;
}

CUresult cuModuleGetFunction(CUfunction * hfunc, CUmodule hmod, const char * name) {
    if (hfunc == nullptr || hmod == nullptr || name == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (std::strcmp(name, "flagos_add_f32_kernel") != 0) {
        return CUDA_ERROR_NOT_FOUND;
    }
    auto * m   = static_cast<mock_module *>(hmod);
    auto * fn  = new mock_function;
    fn->symbol = name;
    m->fns.push_back(fn);
    *hfunc = fn;
    return CUDA_SUCCESS;
}

CUresult cuLaunchKernel(CUfunction f,
                        unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                        unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                        unsigned int /*sharedMemBytes*/, CUstream hStream,
                        void ** kernelParams, void ** /*extra*/) {
    if (f == nullptr || hStream == nullptr || kernelParams == nullptr || gridDimX == 0 || gridDimY == 0 ||
        gridDimZ == 0 || blockDimX == 0 || blockDimY == 0 || blockDimZ == 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const auto * fn = static_cast<const mock_function *>(f);
    if (fn->symbol != "flagos_add_f32_kernel") {
        return CUDA_ERROR_NOT_FOUND;
    }

    // Verify exact 6-arg FlagTree iluvatar3.6 ABI proven by Probe A:
    // [0] ptr x, [1] ptr y, [2] ptr out, [3] i32 n, [4] ptr global_scratch, [5] ptr profile_scratch
    if (kernelParams[0] == nullptr || kernelParams[1] == nullptr || kernelParams[2] == nullptr ||
        kernelParams[3] == nullptr || kernelParams[4] == nullptr || kernelParams[5] == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    const CUdeviceptr d_x   = *static_cast<const CUdeviceptr *>(kernelParams[0]);
    const CUdeviceptr d_y   = *static_cast<const CUdeviceptr *>(kernelParams[1]);
    const CUdeviceptr d_out = *static_cast<const CUdeviceptr *>(kernelParams[2]);
    const int32_t     n     = *static_cast<const int32_t *>(kernelParams[3]);
    const CUdeviceptr d_s0  = *static_cast<const CUdeviceptr *>(kernelParams[4]);
    const CUdeviceptr d_s1  = *static_cast<const CUdeviceptr *>(kernelParams[5]);
    if (n <= 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    std::lock_guard<std::mutex> lock(g_mu);
    if (g_current_ctx == nullptr) {
        return CUDA_ERROR_UNKNOWN;
    }
    const size_t nbytes = static_cast<size_t>(n) * sizeof(float);
    uint8_t *    px     = resolve_shadow_locked(d_x, nbytes);
    uint8_t *    py     = resolve_shadow_locked(d_y, nbytes);
    uint8_t *    pout   = resolve_shadow_locked(d_out, nbytes);
    if (px == nullptr || py == nullptr || pout == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (d_s0 != 0 && resolve_shadow_locked(d_s0, 1) == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (d_s1 != 0 && resolve_shadow_locked(d_s1, 1) == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    for (int32_t i = 0; i < n; ++i) {
        float vx = 0.0f;
        float vy = 0.0f;
        std::memcpy(&vx, px + static_cast<size_t>(i) * sizeof(float), sizeof(float));
        std::memcpy(&vy, py + static_cast<size_t>(i) * sizeof(float), sizeof(float));
        const float sum = vx + vy;
        std::memcpy(pout + static_cast<size_t>(i) * sizeof(float), &sum, sizeof(float));
    }
    return CUDA_SUCCESS;
}

}  // extern "C"
