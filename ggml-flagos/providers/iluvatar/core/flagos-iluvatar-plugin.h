#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FLAGOS_ILUVATAR_PLUGIN_API_VERSION 1u
#define FLAGOS_ILUVATAR_PLUGIN_ENTRY       "flagos_iluvatar_plugin_v1"

#define FLAGOS_ILUVATAR_LAUNCH_SYNC        (1u << 0)

#if defined(_WIN32)
#    define FLAGOS_ILUVATAR_PLUGIN_EXPORT __declspec(dllexport)
#else
#    define FLAGOS_ILUVATAR_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

enum iluvatar_status {
    ILUVATAR_STATUS_SUCCESS          = 0,
    ILUVATAR_STATUS_FAILED           = 1,
    ILUVATAR_STATUS_UNSUPPORTED      = 2,
    ILUVATAR_STATUS_ALLOC_FAILED     = 3,
    ILUVATAR_STATUS_INVALID_ARGUMENT = 4,
};

typedef struct iluvatar_plugin_device iluvatar_plugin_device;
typedef struct iluvatar_plugin_buffer iluvatar_plugin_buffer;
typedef struct iluvatar_plugin_stream iluvatar_plugin_stream;
typedef struct iluvatar_plugin_module iluvatar_plugin_module;
typedef struct iluvatar_plugin_kernel iluvatar_plugin_kernel;

struct iluvatar_device_info {
    uint32_t struct_size;
    uint32_t ordinal;
    uint32_t cc_major;
    uint32_t cc_minor;
    uint32_t sm_count;
    uint32_t warp_size;
    uint64_t total_mem_bytes;
    uint64_t uuid_hi;
    uint64_t uuid_lo;
    char     name[128];
    char     arch[32];
    char     pci_bus_id[64];
    char     runtime[64];
};

enum iluvatar_arg_kind {
    ILUVATAR_ARG_PTR_DEVICE = 0,
    ILUVATAR_ARG_I32        = 1,
    ILUVATAR_ARG_I64        = 2,
    ILUVATAR_ARG_F32        = 3,
    ILUVATAR_ARG_F64        = 4,
    ILUVATAR_ARG_I16        = 5,
    ILUVATAR_ARG_I8         = 6,
};

struct iluvatar_launch_arg {
    enum iluvatar_arg_kind kind;
    uint32_t               reserved;
    union {
        uint64_t ptr_addr;
        int32_t  i32;
        int64_t  i64;
        float    f32;
        double   f64;
        int16_t  i16;
        int8_t   i8;
    } v;
};

struct iluvatar_launch_desc {
    iluvatar_plugin_kernel *           kernel;
    uint32_t                           grid_x;
    uint32_t                           grid_y;
    uint32_t                           grid_z;
    uint32_t                           block_x;
    uint32_t                           block_y;
    uint32_t                           block_z;
    uint32_t                           shared_mem_bytes;
    const struct iluvatar_launch_arg * args;
    uint32_t                           n_args;
    uint32_t                           flags;
};

typedef struct iluvatar_plugin_v1 {
    uint32_t api_version;
    uint32_t struct_size;

    /* Device lifecycle and telemetry */
    enum iluvatar_status (*device_probe)(uint32_t * out_count);
    enum iluvatar_status (*device_open)(uint32_t ordinal, iluvatar_plugin_device ** out_dev);
    void                 (*device_close)(iluvatar_plugin_device * dev);
    enum iluvatar_status (*device_info)(iluvatar_plugin_device * dev, struct iluvatar_device_info * out_info);
    enum iluvatar_status (*device_memory)(iluvatar_plugin_device * dev, size_t * out_free, size_t * out_total);

    /* Device-owned buffers and plain byte-offset transfers (no ggml_tensor *) */
    enum iluvatar_status (*buffer_alloc)(iluvatar_plugin_device * dev, size_t size, iluvatar_plugin_buffer ** out_buf);
    void                 (*buffer_free)(iluvatar_plugin_buffer * buf);
    void *               (*buffer_base)(iluvatar_plugin_buffer * buf);
    enum iluvatar_status (*buffer_clear)(iluvatar_plugin_buffer * buf, uint8_t value, size_t size);
    enum iluvatar_status (*mem_write)(iluvatar_plugin_buffer * buf, size_t off, const void * src, size_t size);
    enum iluvatar_status (*mem_read)(iluvatar_plugin_buffer * buf, size_t off, void * dst, size_t size);
    enum iluvatar_status (*mem_fill)(iluvatar_plugin_buffer * buf, size_t off, uint8_t value, size_t size);
    enum iluvatar_status (*mem_copy_d2d)(iluvatar_plugin_buffer * dst, size_t dst_off,
                                         iluvatar_plugin_buffer * src, size_t src_off, size_t size);

    /* Streams */
    enum iluvatar_status (*stream_create)(iluvatar_plugin_device * dev, iluvatar_plugin_stream ** out_stream);
    void                 (*stream_destroy)(iluvatar_plugin_stream * stream);
    enum iluvatar_status (*stream_synchronize)(iluvatar_plugin_stream * stream);

    /* AOT module loading and typed-launch execution */
    enum iluvatar_status (*module_load_data)(iluvatar_plugin_device * dev, const void * data, size_t size,
                                             iluvatar_plugin_module ** out_mod);
    void                 (*module_unload)(iluvatar_plugin_module * mod);
    enum iluvatar_status (*kernel_get)(iluvatar_plugin_module * mod, const char * symbol,
                                       iluvatar_plugin_kernel ** out_kernel);
    enum iluvatar_status (*launch_batch)(iluvatar_plugin_stream * stream,
                                         const struct iluvatar_launch_desc * steps, size_t count);

    /* Extension hook (required member; returns NULL for unknown names).
     * Resolves optional C11 tables such as flagos_iluvatar_blas_v1,
     * flagos_iluvatar_profile_v1, and flagos_iluvatar_graph_v1. */
    void *               (*get_proc_address)(const char * name);
} iluvatar_plugin_v1;

typedef const iluvatar_plugin_v1 * (*iluvatar_plugin_entry_fn)(void);

#ifdef __cplusplus
}
#endif
