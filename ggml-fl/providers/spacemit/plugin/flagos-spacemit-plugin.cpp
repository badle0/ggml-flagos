// The SpacemiT K3 plugin's table (plan.md "S1 step 1 spec" §3): the device, the buffers on huge pages with the repack
// inside set and get, the stream, the capture replay and the kernels, each member a thin wrapper over the code that
// was in flagos-spacemit.cpp or is in the files beside this one. Built as its own library,
// libflagos-provider-spacemit.so (plugin.cmake), which the core loads through its entry symbol.

#include "../core/flagos-spacemit-plugin.h"
#include "flagos-spacemit-test-api.h"  // the test-only names of get_proc_address

#include "flagos-spacemit-attn.h"
#include "flagos-spacemit-exec.h"
#include "flagos-spacemit-f16.h"
#include "flagos-spacemit-gdn.h"
#include "flagos-spacemit-ime.h"
#include "flagos-spacemit-ime-id.h"
#include "flagos-spacemit-kernels.h"
#include "flagos-spacemit-moe.h"
#include "flagos-spacemit-qsa-ops.h"
#include "flagos-spacemit-qwen4.h"
#include "flagos-spacemit-seq.h"
#include "flagos-spacemit-weights.h"

#include "ggml-impl.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>

#if defined(__linux__)
#    include <unistd.h>
#endif
#if !defined(_WIN32)
#    include <sys/mman.h>
#endif
#if defined(GGML_FLAGOS_SPACEMIT_HOST_TEST_DEVICE) && defined(__APPLE__)
#    include <sys/sysctl.h>
#endif

// the handles the core holds opaquely
struct spacemit_plugin_device {
    uint32_t    n_tiles = 0;
    std::string description;
    // one executor, and with it one core grant, for all the device's streams (plan.md "S2 spec", step 2): the first
    // stream creates it, the last one's destroy frees it. Its runs need no lock here: the core's run_mutex keeps
    // them one at a time
    std::mutex                         streams_mutex;
    std::unique_ptr<spacemit_executor> executor;
    uint32_t                           executor_tiles = 0;
    uint32_t                           n_streams      = 0;
};

struct spacemit_plugin_stream {
    spacemit_plugin_device * dev      = nullptr;  // outlives its streams
    spacemit_executor *      executor = nullptr;  // the device's
    spacemit_run_options     options;             // this backend context's, for its runs
};

struct spacemit_plugin_buffer {
    void * data   = nullptr;
    size_t size   = 0;
    size_t mapped = 0;  // > 0: data is a mapping of this many bytes (spacemit_map_huge), else from ggml_aligned_malloc
};

namespace {

constexpr uint32_t SPACEMIT_A100_VECTOR_BITS = 1024;

//
// probe: a K3 is detected by its A100 cores in /proc/cpuinfo and the AI-thread gate
//

uint32_t spacemit_count_ai_cores() {
#if defined(GGML_FLAGOS_SPACEMIT_HOST_TEST_DEVICE)
    return 8;  // simulated device (tests only, non-riscv64 builds): the K3's 8 AI cores
#elif defined(__linux__) && defined(__riscv)
    constexpr uint64_t a100_marchid = 0x8000000041000002ULL;
    std::ifstream      cpuinfo("/proc/cpuinfo");
    std::string   line;
    uint32_t      count = 0;
    while (std::getline(cpuinfo, line)) {
        if (line.rfind("marchid", 0) != 0) {
            continue;
        }
        const size_t colon = line.find(':');
        if (colon != std::string::npos && std::strtoull(line.c_str() + colon + 1, nullptr, 16) == a100_marchid) {
            count++;
        }
    }
    return count;
#else
    return 0;
#endif
}

bool spacemit_ai_gate_available() {
#if defined(GGML_FLAGOS_SPACEMIT_HOST_TEST_DEVICE)
    return true;
#elif defined(__linux__)
    return access("/proc/set_ai_thread", W_OK) == 0;
#else
    return false;
#endif
}

//
// memory: host memory on huge pages where the system has them, else 64-byte aligned; Q4_0, Q4_1, Q8_0, Q6_K and Q5_0
// matmul weights (2-D, and 3-D experts) are stored in IME
// layouts (flagos-spacemit-weights.h), a Q4_1, Q6_K or Q5_0 weight in more than ggml_nbytes
// (tensor_alloc_size). set, get and fill work in ggml's layout within ggml_nbytes; only the repack and its inverse
// touch the stored bytes beyond it.
//

#if defined(MADV_HUGEPAGE)
constexpr size_t SPACEMIT_HUGE_PAGE = size_t(2) << 20;

// memory on 2 MiB transparent huge pages, as the in-tree path keeps its weights (ggml-cpu/spacemit/spine_mem_pool.cpp,
// HPAGE): the K3 gives them only on request (madvise). Measured on the K3 (plan.md, "1-row matmul bandwidth"): with the
// weights on huge pages, Qwen3-4B generates about 1% faster (the in-tree path: 2%). Whole huge pages from a huge page
// boundary; nullptr if the mapping fails. If madvise is refused, the memory keeps the default pages.
void * spacemit_map_huge(size_t size, size_t & mapped) {
    constexpr size_t huge = SPACEMIT_HUGE_PAGE;
    const size_t     len  = GGML_PAD(size, huge);
    void *           raw  = mmap(nullptr, len + huge, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
        return nullptr;
    }
    // one huge page more than needed, trimmed at both ends to start on a huge page boundary
    uint8_t * base = static_cast<uint8_t *>(raw);
    uint8_t * data = reinterpret_cast<uint8_t *>(GGML_PAD(reinterpret_cast<uintptr_t>(base), huge));
    if (data > base) {
        munmap(base, (size_t) (data - base));
    }
    munmap(data + len, huge - (size_t) (data - base));
    if (madvise(data, len, MADV_HUGEPAGE) != 0) {
        GGML_LOG_DEBUG("FlagOS SpacemiT: madvise(MADV_HUGEPAGE) failed (errno %d); default pages\n", errno);
    }
    mapped = len;
    return data;
}
#endif

//
// the table's members
//

uint32_t plugin_device_count(void) {
    const uint32_t n_ai_cores = spacemit_count_ai_cores();
    if (n_ai_cores == 0) {
        return 0;
    }
    if (!spacemit_ai_gate_available()) {
        GGML_LOG_WARN("FlagOS SpacemiT: %u A100 cores found but /proc/set_ai_thread is not writable\n", n_ai_cores);
        return 0;
    }
    return 1;
}

enum spacemit_status plugin_device_open(uint32_t index, spacemit_plugin_device ** dev) {
    if (index != 0 || dev == nullptr) {
        return SPACEMIT_STATUS_INVALID_ARGUMENT;
    }
    const uint32_t n_ai_cores = spacemit_count_ai_cores();
    auto *         d          = new spacemit_plugin_device;
    d->n_tiles                = n_ai_cores;
#if defined(GGML_FLAGOS_SPACEMIT_HOST_TEST_DEVICE)
    d->description = "simulated SpacemiT K3 device for tests (" + std::to_string(n_ai_cores) + " tiles)";
#else
    d->description = "SpacemiT K3 A100 AI cores (" + std::to_string(n_ai_cores) + ")";
#endif
    *dev = d;
    // the plugin's own switch, read at registration: first read in llama.cpp's trial load, its warning would be hidden
    spacemit_flash_attn_read_switch();
    spacemit_qsa_read_switch();
    (void) spacemit_expert_q4_0();
    (void) spacemit_router_q8();
    (void) spacemit_dense_q4_0_threshold();
    (void) spacemit_dense_q4_1_f16_threshold();
    (void) spacemit_dense_q4_k_f16_threshold();
    (void) spacemit_q6_compact_mode();
    (void) spacemit_rms_norm_mul_supported(nullptr);
    (void) spacemit_f16_route_pairs();
    (void) spacemit_f16_stats_on();
    (void) spacemit_argsort_stats_on();
    return SPACEMIT_STATUS_SUCCESS;
}

void plugin_device_close(spacemit_plugin_device * dev) {
    delete dev;
}

// the TCM one tile gets: the K3's block per core (k3-hardware.md §2), or the host executor's stand-in
// (FLAGOS_SPACEMIT_TEST_TCM). Informational in S1: the tiles still agree their TCM size at a launch's first barrier
size_t plugin_tcm_bytes_per_tile() {
#if defined(GGML_FLAGOS_SPACEMIT_SPERT)
    return 384 * 1024;
#else
    const char * value = std::getenv("FLAGOS_SPACEMIT_TEST_TCM");
    return value != nullptr ? (size_t) std::max(0LL, std::atoll(value)) : 0;
#endif
}

enum spacemit_status plugin_device_props(spacemit_plugin_device * dev, spacemit_plugin_device_props * out) {
    if (dev == nullptr || out == nullptr || out->struct_size < sizeof(spacemit_plugin_device_props)) {
        return SPACEMIT_STATUS_INVALID_ARGUMENT;
    }
    out->n_tiles            = dev->n_tiles;
    out->vector_bits        = SPACEMIT_A100_VECTOR_BITS;
    out->tcm_bytes_per_tile = plugin_tcm_bytes_per_tile();
    out->target             = "riscv64-a100-ime2";
#if defined(GGML_FLAGOS_SPACEMIT_SPERT)
    out->runtime = "spine-runtime";
#else
    out->runtime = "none";
#endif
    out->description = dev->description.c_str();
    return SPACEMIT_STATUS_SUCCESS;
}

// the AI cores use the same DRAM as the CPU cores
enum spacemit_status plugin_device_memory(spacemit_plugin_device * dev, size_t * free, size_t * total) {
    if (dev == nullptr || free == nullptr || total == nullptr) {
        return SPACEMIT_STATUS_INVALID_ARGUMENT;
    }
    *free  = 0;
    *total = 0;
#if defined(__linux__)
    std::ifstream meminfo("/proc/meminfo");
    std::string   line;
    while (std::getline(meminfo, line)) {
        const size_t value_kib = std::strtoull(line.c_str() + line.find(':') + 1, nullptr, 10);
        if (line.rfind("MemTotal:", 0) == 0) {
            *total = value_kib * 1024;
        } else if (line.rfind("MemAvailable:", 0) == 0) {
            *free = value_kib * 1024;
        }
    }
#elif defined(GGML_FLAGOS_SPACEMIT_HOST_TEST_DEVICE) && defined(__APPLE__)
    // simulated device on a Mac: the host's memory size; free memory is not tracked
    uint64_t bytes = 0;
    size_t   len   = sizeof(bytes);
    if (sysctlbyname("hw.memsize", &bytes, &len, nullptr, 0) == 0) {
        *free  = bytes;
        *total = bytes;
    }
#endif
    return SPACEMIT_STATUS_SUCCESS;
}

// Buffers of at least one huge page go on huge pages; a smaller one would gain nothing and still take a whole one
// (about 0.75 ms to fault in on the K3)
enum spacemit_status plugin_buffer_alloc(spacemit_plugin_device * dev, size_t size, spacemit_plugin_buffer ** buf) {
    if (dev == nullptr || buf == nullptr) {
        return SPACEMIT_STATUS_INVALID_ARGUMENT;
    }
    void * data   = nullptr;
    size_t mapped = 0;
    if (size > 0) {
#if defined(MADV_HUGEPAGE)
        if (size >= SPACEMIT_HUGE_PAGE) {
            data = spacemit_map_huge(size, mapped);
        }
#endif
        if (data == nullptr) {
            data = ggml_aligned_malloc(size);
        }
        if (data == nullptr) {
            GGML_LOG_ERROR("FlagOS SpacemiT: failed to allocate a %zu-byte buffer\n", size);
            return SPACEMIT_STATUS_ALLOC_FAILED;
        }
    }
    auto * b  = new spacemit_plugin_buffer;
    b->data   = data;
    b->size   = size;
    b->mapped = mapped;
    *buf      = b;
    return SPACEMIT_STATUS_SUCCESS;
}

void plugin_buffer_free(spacemit_plugin_buffer * buf) {
    if (buf == nullptr) {
        return;
    }
    if (buf->mapped > 0) {
#if defined(MADV_HUGEPAGE)
        munmap(buf->data, buf->mapped);
#endif
    } else if (buf->data != nullptr) {
        ggml_aligned_free(buf->data, buf->size);
    }
    delete buf;
}

void * plugin_buffer_base(spacemit_plugin_buffer * buf) {
    return buf != nullptr ? buf->data : nullptr;
}

enum spacemit_status plugin_buffer_clear(spacemit_plugin_buffer * buf, uint8_t value) {
    if (buf == nullptr) {
        return SPACEMIT_STATUS_INVALID_ARGUMENT;
    }
    if (buf->size == 0) {
        return SPACEMIT_STATUS_SUCCESS;
    }
    if (buf->data == nullptr) {
        return SPACEMIT_STATUS_INVALID_ARGUMENT;
    }
    std::memset(buf->data, value, buf->size);
    return SPACEMIT_STATUS_SUCCESS;
}

uint32_t plugin_tensor_layout(const struct ggml_tensor * t) {
    return static_cast<uint32_t>(spacemit_storage_layout(t));  // a view answers for its source
}

size_t plugin_tensor_alloc_size(const struct ggml_tensor * t) {
    return spacemit_weight_alloc_size(t);
}

enum spacemit_status plugin_tensor_set(struct ggml_tensor * t, const void * data, size_t offset, size_t size) {
    spacemit_tensor_write(t, data, offset, size);
    return SPACEMIT_STATUS_SUCCESS;
}

enum spacemit_status plugin_tensor_get(const struct ggml_tensor * t, void * data, size_t offset, size_t size) {
    spacemit_tensor_read(t, data, offset, size);
    return SPACEMIT_STATUS_SUCCESS;
}

enum spacemit_status plugin_tensor_fill(struct ggml_tensor * t, uint8_t value, size_t offset, size_t size) {
    spacemit_tensor_fill(t, value, offset, size);
    return SPACEMIT_STATUS_SUCCESS;
}

// test-only: FLAGOS_SPACEMIT_TEST_FAIL_NODE=n makes tile 0 report a failure at step n. Read per stream, so one
// context's forced failure leaves another's runs alone
int64_t spacemit_test_fail_step() {
    const char * value = std::getenv("FLAGOS_SPACEMIT_TEST_FAIL_NODE");
    return value != nullptr ? std::atoll(value) : -1;
}

enum spacemit_status plugin_stream_create(spacemit_plugin_device * dev, uint32_t n_tiles,
                                          spacemit_plugin_stream ** stream) {
    if (dev == nullptr || stream == nullptr || n_tiles == 0 || n_tiles > SPACEMIT_MAX_TILES) {
        return SPACEMIT_STATUS_INVALID_ARGUMENT;
    }
    std::lock_guard<std::mutex> lock(dev->streams_mutex);
    if (dev->executor != nullptr && dev->executor_tiles != n_tiles) {
        GGML_LOG_ERROR("FlagOS SpacemiT: stream tile count %u conflicts with active device executor (%u tiles)\n",
                       n_tiles, dev->executor_tiles);
        return SPACEMIT_STATUS_INVALID_ARGUMENT;
    }
    if (dev->executor == nullptr) {
        dev->executor = spacemit_executor_create(n_tiles);
        if (dev->executor == nullptr) {
            return SPACEMIT_STATUS_ALLOC_FAILED;
        }
        dev->executor_tiles = n_tiles;
    }
    dev->n_streams++;
    GGML_LOG_DEBUG("FlagOS SpacemiT: backend uses %s\n", dev->executor->name());
    auto * s             = new spacemit_plugin_stream;
    s->dev               = dev;
    s->executor          = dev->executor.get();
    s->options.fail_step = spacemit_test_fail_step();
    *stream              = s;
    return SPACEMIT_STATUS_SUCCESS;
}

void plugin_stream_destroy(spacemit_plugin_stream * stream) {
    if (stream == nullptr) {
        return;
    }
    spacemit_plugin_device * dev = stream->dev;
    delete stream;
    spacemit_mul_mat_f16_stats_flush();  // test-only (FLAGOS_SPACEMIT_F16_STATS)
    spacemit_argsort_stats_flush();      // diagnostic/test (FLAGOS_SPACEMIT_ARGSORT_STATS)
    // the reset stays under the mutex, so a stream_create at the same time waits until the grant is released
    std::lock_guard<std::mutex> lock(dev->streams_mutex);
    if (--dev->n_streams == 0) {
        dev->executor.reset();
        dev->executor_tiles = 0;
    }
}

// the replay waits for its launches, so there is nothing left to synchronize
enum spacemit_status plugin_stream_synchronize(spacemit_plugin_stream * stream) {
    return stream != nullptr ? SPACEMIT_STATUS_SUCCESS : SPACEMIT_STATUS_INVALID_ARGUMENT;
}

const spacemit_plugin_kernel * plugin_kernels(uint32_t * count) {
    static const spacemit_plugin_kernel kernels[] = {
        { "add.f32", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_add_f32, nullptr, nullptr },
        { "mul.f32", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_mul_f32, nullptr, nullptr },
        { "rms_norm.f32", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_rms_norm_f32, nullptr, nullptr },
        { "rope", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_rope, nullptr, spacemit_rope_workspace },
        { "set_rows", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_set_rows, nullptr, nullptr },
        { "cpy.quant", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_cpy_quant, nullptr, nullptr },
        { "get_rows.f32", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_get_rows_f32, nullptr, nullptr },
        { "get_rows.quant", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_get_rows_quant, nullptr, nullptr },
        { "swiglu.f32", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_swiglu_f32, nullptr, nullptr },
        { "mul_mat.quantize", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_mul_mat_quantize,
          spacemit_mul_mat_int8_plugin_supported, spacemit_mul_mat_workspace },
        { "mul_mat.gemm", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_mul_mat_gemm, spacemit_mul_mat_int8_plugin_supported,
          spacemit_mul_mat_workspace },
        { "mul_mat.q8_prefill", (int32_t) GGML_OP_MUL_MAT,
          SPACEMIT_KERNEL_FLAG_PRIMARY_OP | SPACEMIT_KERNEL_FLAG_PRIORITY | SPACEMIT_KERNEL_FLAG_USES_SYNC,
          spacemit_mul_mat_q8_prefill, spacemit_mul_mat_q8_prefill_supported, spacemit_mul_mat_workspace },
        { "mul_mat.q6_compact", (int32_t) GGML_OP_MUL_MAT,
          SPACEMIT_KERNEL_FLAG_PRIMARY_OP | SPACEMIT_KERNEL_FLAG_PRIORITY | SPACEMIT_KERNEL_FLAG_USES_SYNC,
          spacemit_mul_mat_q6_compact, spacemit_mul_mat_q6_compact_supported, spacemit_mul_mat_q6_compact_workspace },
        { "mul_mat.bf16", (int32_t) GGML_OP_MUL_MAT,
          SPACEMIT_KERNEL_FLAG_PRIMARY_OP | SPACEMIT_KERNEL_FLAG_PRIORITY | SPACEMIT_KERNEL_FLAG_USES_SYNC,
          spacemit_kernel_mul_mat_bf16, spacemit_mul_mat_bf16_supported, spacemit_mul_mat_bf16_workspace },
        { "mul_mat.f16.direct", (int32_t) GGML_OP_MUL_MAT,
          SPACEMIT_KERNEL_FLAG_PRIMARY_OP | SPACEMIT_KERNEL_FLAG_PRIORITY, spacemit_mul_mat_f16_direct,
          spacemit_mul_mat_f16_direct_supported, spacemit_mul_mat_f16_direct_workspace },
        { "mul_mat.f16.products", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_mul_mat_f16_products,
          spacemit_mul_mat_f16_supported, spacemit_mul_mat_f16_workspace },
        { "mul_mat.f16.sum", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_mul_mat_f16_sum, spacemit_mul_mat_f16_supported,
          spacemit_mul_mat_f16_workspace },
        { "mul_mat_id.quantize", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_mul_mat_id_quantize, nullptr,
          spacemit_mul_mat_id_workspace },
        { "mul_mat_id.gemm", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_mul_mat_id_gemm, nullptr,
          spacemit_mul_mat_id_workspace },
        { "mul_mat_id.gemm_reuse", -1, SPACEMIT_KERNEL_FLAG_FUSION_PASS, spacemit_mul_mat_id_gemm_reuse, nullptr,
          spacemit_mul_mat_id_workspace },
        { "flash_attn", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_flash_attn,
          spacemit_flash_attn_one_step_supported, nullptr },
        { "flash_attn.split.partial", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_flash_attn_split_partial,
          spacemit_flash_attn_split_supported, spacemit_flash_attn_split_workspace },
        { "flash_attn.split.partial_paired", -1, SPACEMIT_KERNEL_FLAG_NONE,
          spacemit_kernel_flash_attn_split_partial_paired, spacemit_flash_attn_split_paired_supported,
          spacemit_flash_attn_split_workspace },
        { "flash_attn.split.merge", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_flash_attn_split_merge,
          spacemit_flash_attn_split_any_supported, spacemit_flash_attn_split_workspace },
        { "flash_attn.kvh.partial", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_flash_attn_kvh_partial,
          spacemit_flash_attn_kvh_supported, spacemit_flash_attn_kvh_workspace },
        { "flash_attn.kvh.merge", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_flash_attn_kvh_merge,
          spacemit_flash_attn_kvh_supported, spacemit_flash_attn_kvh_workspace },
        { "flash_attn.ime2.prepack", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_flash_attn_ime2_prepack,
          spacemit_flash_attn_ime2_prepack_supported, spacemit_flash_attn_ime2_prepack_workspace },
        { "flash_attn.ime2.tiled", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_flash_attn_ime2_tiled,
          spacemit_flash_attn_ime2_prepack_supported, spacemit_flash_attn_ime2_prepack_workspace },
        { "scale.f32", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_scale_f32, nullptr, nullptr },
        { "cpy.f32", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_cpy_f32, nullptr, nullptr },
        { "fill.f32", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_fill_f32, nullptr, nullptr },
        // optional L1 fusion-pass steps
        { "cpy.f32.state_start", -1, SPACEMIT_KERNEL_FLAG_FUSION_PASS, spacemit_kernel_cpy_f32_state_start, nullptr,
          nullptr },
        { "rms_norm_mul.f32", -1, SPACEMIT_KERNEL_FLAG_FUSION_PASS, spacemit_kernel_rms_norm_mul_f32,
          spacemit_rms_norm_mul_supported, nullptr },
        { "gdn.f32", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_gated_delta_net, nullptr, spacemit_gdn_workspace },
        { "gated_delta_net.f32.direct", -1, SPACEMIT_KERNEL_FLAG_FUSION_PASS, spacemit_kernel_gated_delta_net_direct,
          nullptr, spacemit_gdn_workspace },
        { "silu.f32", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_silu_f32, nullptr, nullptr },
        { "sigmoid.f32", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_sigmoid_f32, nullptr, nullptr },
        { "softplus.f32", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_softplus_f32, nullptr, nullptr },
        { "l2_norm.f32", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_l2_norm_f32, nullptr, nullptr },
        { "ssm_conv.f32", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_ssm_conv_f32, nullptr, nullptr },
        { "concat.f32", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_concat_f32, nullptr, nullptr },
        { "concat.f32.tail", -1, SPACEMIT_KERNEL_FLAG_FUSION_PASS, spacemit_kernel_concat_f32_tail, nullptr, nullptr },
        { "ssm_conv.f32.stashed", -1, SPACEMIT_KERNEL_FLAG_FUSION_PASS, spacemit_kernel_ssm_conv_f32_stashed, nullptr,
          spacemit_ssm_conv_stashed_workspace },
        { "mul_mat.f32", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_mul_mat_f32, nullptr, nullptr },
        { "soft_max.f32", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_soft_max_f32, nullptr, nullptr },
        { "argsort.f32", -1, SPACEMIT_KERNEL_FLAG_USES_SYNC, spacemit_kernel_argsort_f32, nullptr, nullptr },
        { "sum_rows.f32", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_sum_rows_f32, nullptr, nullptr },
        { "clamp.f32", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_clamp_f32, nullptr, nullptr },
        { "div.f32", -1, SPACEMIT_KERNEL_FLAG_NONE, spacemit_kernel_div_f32, nullptr, nullptr },
        // ABI v4 PRIMARY_OP Qwen4 ops and fallback extensions
        { "repeat.f32_f16", (int32_t) GGML_OP_REPEAT, SPACEMIT_KERNEL_FLAG_PRIMARY_OP, spacemit_kernel_repeat,
          spacemit_repeat_supported, nullptr },
        { "abs.f32", (int32_t) GGML_OP_UNARY, SPACEMIT_KERNEL_FLAG_PRIMARY_OP, spacemit_kernel_abs_f32,
          spacemit_abs_f32_supported, nullptr },
        { "sqrt.f32", (int32_t) GGML_OP_SQRT, SPACEMIT_KERNEL_FLAG_PRIMARY_OP, spacemit_kernel_sqrt_f32,
          spacemit_sqrt_f32_supported, nullptr },
        { "sgn.f32", (int32_t) GGML_OP_UNARY, SPACEMIT_KERNEL_FLAG_PRIMARY_OP, spacemit_kernel_sgn_f32,
          spacemit_sgn_f32_supported, nullptr },
        { "conv_2d_dw.f32", (int32_t) GGML_OP_CONV_2D_DW, SPACEMIT_KERNEL_FLAG_PRIMARY_OP,
          spacemit_kernel_conv_2d_dw_f32, spacemit_conv_2d_dw_f32_supported, nullptr },
        { "dsv4_hc_pre.f32", (int32_t) GGML_OP_DSV4_HC_PRE, SPACEMIT_KERNEL_FLAG_PRIMARY_OP,
          spacemit_kernel_dsv4_hc_pre_f32, spacemit_dsv4_hc_pre_f32_supported, nullptr },
        { "dsv4_hc_post.f32", (int32_t) GGML_OP_DSV4_HC_POST, SPACEMIT_KERNEL_FLAG_PRIMARY_OP,
          spacemit_kernel_dsv4_hc_post_f32, spacemit_dsv4_hc_post_f32_supported, nullptr },
        { "lightning_indexer.f32", (int32_t) GGML_OP_LIGHTNING_INDEXER, SPACEMIT_KERNEL_FLAG_PRIMARY_OP,
          spacemit_kernel_lightning_indexer_f32, spacemit_lightning_indexer_f32_supported,
          spacemit_lightning_indexer_f32_workspace },
        { "top_k.f32", (int32_t) GGML_OP_TOP_K, SPACEMIT_KERNEL_FLAG_PRIMARY_OP, spacemit_kernel_top_k_f32,
          spacemit_top_k_f32_supported, spacemit_top_k_f32_workspace },
        { "top_k_mask.f16_f32", (int32_t) GGML_OP_TOP_K_MASK, SPACEMIT_KERNEL_FLAG_PRIMARY_OP,
          spacemit_kernel_top_k_mask, spacemit_top_k_mask_supported, nullptr },
        { "get_rows.f16_bf16", (int32_t) GGML_OP_GET_ROWS, SPACEMIT_KERNEL_FLAG_PRIMARY_OP,
          spacemit_kernel_get_rows_f16_bf16, spacemit_get_rows_f16_bf16_supported, nullptr },
        { "get_rows.iq4_nl", (int32_t) GGML_OP_GET_ROWS, SPACEMIT_KERNEL_FLAG_PRIMARY_OP,
          spacemit_kernel_get_rows_iq4_nl, spacemit_get_rows_iq4_nl_supported, nullptr },
        { "cont.strided", (int32_t) GGML_OP_CONT, SPACEMIT_KERNEL_FLAG_PRIMARY_OP, spacemit_kernel_cont_strided,
          spacemit_cont_strided_supported, nullptr },
        { "fill.f16", (int32_t) GGML_OP_FILL, SPACEMIT_KERNEL_FLAG_PRIMARY_OP, spacemit_kernel_fill_f16,
          spacemit_fill_f16_supported, nullptr },
        { "pad.f32", (int32_t) GGML_OP_PAD, SPACEMIT_KERNEL_FLAG_PRIMARY_OP, spacemit_kernel_pad_f32,
          spacemit_pad_f32_supported, nullptr },
        { "top_k_rows", (int32_t) GGML_OP_CUSTOM, SPACEMIT_KERNEL_FLAG_PRIMARY_OP, spacemit_kernel_top_k_rows,
          spacemit_top_k_rows_supported, spacemit_top_k_rows_workspace },
        // Phase 3 recurrent replay (gdn.f32.replay + concat.f32.dim1; PRIMARY_OP without PRIORITY -> fallback table)
        { "gdn.f32.replay", (int32_t) GGML_OP_GATED_DELTA_NET, SPACEMIT_KERNEL_FLAG_PRIMARY_OP,
          spacemit_kernel_gated_delta_net_replay, spacemit_gdn_replay_supported, spacemit_gdn_replay_workspace },
        { "concat.f32.dim1", (int32_t) GGML_OP_CONCAT, SPACEMIT_KERNEL_FLAG_PRIMARY_OP,
          spacemit_kernel_concat_f32_dim1, spacemit_concat_f32_dim1_supported, nullptr },
    };
    if (count != nullptr) {
        *count = sizeof(kernels) / sizeof(kernels[0]);
    }
    return kernels;
}

// the captured steps of one split: one launch with a barrier after every step, each tile running every step
// (plan.md §2.4). The test-only flag runs one launch per step instead (E3a)
enum spacemit_status plugin_replay(spacemit_plugin_stream * stream, const spacemit_plugin_step * steps,
                                   uint32_t n_steps, void * workspace, size_t workspace_size, uint32_t flags) {
    if (stream == nullptr || (steps == nullptr && n_steps > 0)) {
        return SPACEMIT_STATUS_INVALID_ARGUMENT;
    }
    bool ok = true;
    try {
        if ((flags & SPACEMIT_REPLAY_SYNC_LAUNCH) != 0) {
            // the same steps in the same order on the same workspace, so the same outputs: a launch ends on every
            // tile before the next starts, as the barrier after a step does inside one launch
            for (uint32_t i = 0; i < n_steps && ok; i++) {
                ok = stream->executor->run(steps + i, 1, workspace, workspace_size, stream->options);
            }
        } else {
            ok = stream->executor->run(steps, n_steps, workspace, workspace_size, stream->options);
        }
    } catch (...) {
        GGML_LOG_ERROR("FlagOS SpacemiT: the launch threw an exception\n");
        return SPACEMIT_STATUS_FAILED;
    }
    return ok ? SPACEMIT_STATUS_SUCCESS : SPACEMIT_STATUS_FAILED;
}

// test-only (E3c): where the tiles of this stream's launches note their times, or nullptr
void spacemit_run_stats_attach(spacemit_plugin_stream * stream, struct spacemit_run_stats * stats) {
    if (stream != nullptr) {
        stream->options.stats = stats;
    }
}

// what is not contract (plan.md "S1 design" §2, A2): the test counters, by their current names
void * plugin_get_proc_address(const char * name) {
    if (name == nullptr) {
        return nullptr;
    }
    if (std::strcmp(name, "spacemit_steps_take") == 0) {
        return reinterpret_cast<void *>(static_cast<spacemit_steps_take_fn>(spacemit_steps_take));
    }
    if (std::strcmp(name, "spacemit_executors_take") == 0) {
        return reinterpret_cast<void *>(static_cast<spacemit_executors_take_fn>(spacemit_executors_take));
    }
    if (std::strcmp(name, "spacemit_mm_paths_take") == 0) {
        return reinterpret_cast<void *>(static_cast<spacemit_mm_paths_take_fn>(spacemit_mm_paths_take));
    }
    if (std::strcmp(name, "spacemit_mm_tail_take") == 0) {
        return reinterpret_cast<void *>(static_cast<spacemit_mm_tail_take_fn>(spacemit_mm_tail_take));
    }
    if (std::strcmp(name, "spacemit_mmid_m8_take") == 0) {
        return reinterpret_cast<void *>(static_cast<spacemit_mmid_m8_take_fn>(spacemit_mmid_m8_take));
    }
    if (std::strcmp(name, "spacemit_mmid_m2_take") == 0) {
        return reinterpret_cast<void *>(static_cast<spacemit_mmid_m2_take_fn>(spacemit_mmid_m2_take));
    }
    if (std::strcmp(name, "spacemit_attn_paths_take") == 0) {
        return reinterpret_cast<void *>(static_cast<spacemit_attn_paths_take_fn>(spacemit_attn_paths_take));
    }
    if (std::strcmp(name, "spacemit_attn_ime2_paths_take") == 0) {
        return reinterpret_cast<void *>(static_cast<spacemit_attn_ime2_paths_take_fn>(spacemit_attn_ime2_paths_take));
    }
    if (std::strcmp(name, "spacemit_attn_kv_rows_paths_take") == 0) {
        using fn = void (*)(uint64_t *, uint64_t *, uint64_t *);
        return reinterpret_cast<void *>(static_cast<fn>(spacemit_attn_kv_rows_paths_take));
    }
    if (std::strcmp(name, "spacemit_embd_paths_take") == 0) {
        return reinterpret_cast<void *>(static_cast<spacemit_embd_paths_take_fn>(spacemit_embd_paths_take));
    }
    if (std::strcmp(name, "spacemit_gdn_paths_take") == 0) {
        return reinterpret_cast<void *>(static_cast<spacemit_gdn_paths_take_fn>(spacemit_gdn_paths_take));
    }
    if (std::strcmp(name, "spacemit_indexer_paths_take") == 0) {
        return reinterpret_cast<void *>(static_cast<spacemit_indexer_paths_take_fn>(spacemit_indexer_paths_take));
    }
    if (std::strcmp(name, "spacemit_repack_take") == 0) {
        return reinterpret_cast<void *>(static_cast<spacemit_repack_take_fn>(spacemit_repack_take));
    }
    if (std::strcmp(name, "spacemit_repack_x100_take") == 0) {
        return reinterpret_cast<void *>(static_cast<spacemit_repack_x100_take_fn>(spacemit_repack_x100_take));
    }
    if (std::strcmp(name, "spacemit_run_stats_attach") == 0) {
        return reinterpret_cast<void *>(static_cast<spacemit_run_stats_attach_fn>(spacemit_run_stats_attach));
    }
    if (std::strcmp(name, "spacemit_switches_reset") == 0) {
        return reinterpret_cast<void *>(static_cast<spacemit_switches_reset_fn>(spacemit_switches_reset));
    }
    if (std::strcmp(name, "spacemit_switches_generation") == 0) {
        return reinterpret_cast<void *>(static_cast<spacemit_switches_generation_fn>(spacemit_switches_generation));
    }
    if (std::strcmp(name, "spacemit_mul_mat_f16_stage_weights") == 0) {
        return reinterpret_cast<void *>(spacemit_mul_mat_f16_stage_weights);
    }
    if (std::strcmp(name, "spacemit_mul_mat_f16_route") == 0) {
        return reinterpret_cast<void *>(spacemit_mul_mat_f16_route);
    }
    if (std::strcmp(name, "spacemit_mul_mat_f16_products_reference") == 0) {
        return reinterpret_cast<void *>(static_cast<spacemit_step_fn>(spacemit_mul_mat_f16_products_reference));
    }
    if (std::strcmp(name, "spacemit_mul_mat_f16_sum_reference") == 0) {
        return reinterpret_cast<void *>(static_cast<spacemit_step_fn>(spacemit_mul_mat_f16_sum_reference));
    }
    if (std::strcmp(name, "spacemit_argsort_stats_take") == 0) {
        return reinterpret_cast<void *>(static_cast<spacemit_argsort_stats_take_fn>(spacemit_argsort_stats_take));
    }
    return nullptr;
}

// the host's, unused so far: the plugin logs through ggml-base's logger, one in the process with the core's; copied,
// never a pointer to the caller's table, which may be a local of the caller (the check program's second load). Only
// the first call sets them: the core's own load at registration is always the first caller
void (*g_log)(int level, const char * text) = nullptr;
std::string g_host_dir;

}  // namespace

const spacemit_plugin_v1 * flagos_spacemit_plugin_v1(const spacemit_host_v1 * host) {
    if (host == nullptr || host->struct_size < sizeof(spacemit_host_v1)) {
        return nullptr;
    }
    if (g_log == nullptr) {
        g_log      = host->log;
        g_host_dir = host->plugin_dir != nullptr ? host->plugin_dir : "";
    }

    static const spacemit_plugin_v1 plugin = {
        /* .api_version        = */ FLAGOS_SPACEMIT_PLUGIN_API_VERSION,
        /* .struct_size        = */ sizeof(spacemit_plugin_v1),
        /* .device_count       = */ plugin_device_count,
        /* .device_open        = */ plugin_device_open,
        /* .device_close       = */ plugin_device_close,
        /* .device_props       = */ plugin_device_props,
        /* .device_memory      = */ plugin_device_memory,
        /* .buffer_alloc       = */ plugin_buffer_alloc,
        /* .buffer_free        = */ plugin_buffer_free,
        /* .buffer_base        = */ plugin_buffer_base,
        /* .tensor_layout      = */ plugin_tensor_layout,
        /* .tensor_alloc_size  = */ plugin_tensor_alloc_size,
        /* .tensor_set         = */ plugin_tensor_set,
        /* .tensor_get         = */ plugin_tensor_get,
        /* .tensor_fill        = */ plugin_tensor_fill,
        /* .stream_create      = */ plugin_stream_create,
        /* .stream_destroy     = */ plugin_stream_destroy,
        /* .stream_synchronize = */ plugin_stream_synchronize,
        /* .kernels            = */ plugin_kernels,
        /* .replay             = */ plugin_replay,
        /* .get_proc_address   = */ plugin_get_proc_address,
        /* .buffer_clear       = */ plugin_buffer_clear,
    };
    return &plugin;
}
