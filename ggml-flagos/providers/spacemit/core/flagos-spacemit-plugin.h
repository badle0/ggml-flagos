#pragma once

// The core-plugin interface of the SpacemiT K3 provider: a pure C11 function table with opaque handles and a version,
// exported by the plugin through one entry symbol and loaded with dlopen.
//
// The core (compiled into libggml-flagos, built without libspert and without the IME2 toolchain) keeps the ggml
// vtables, the contract check, the op-to-steps expansion, the workspace and the capture driver, the plan cache and the
// diagnostics. The plugin keeps the device and its facts, the buffers with the repack inside set and get, the stream,
// the launch with the capture replay, the per-tile services and the kernels.
//
// C11: both sides include this file, and the test plugins of tests/plugins are C. ggml tensors cross as pointers,
// which holds while the plugin is built alongside the core; if built independently, the fields the kernels read become
// a descriptor.

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
#    define FLAGOS_SPACEMIT_PLUGIN_EXPORT __attribute__((visibility("default")))
#else
#    define FLAGOS_SPACEMIT_PLUGIN_EXPORT
#endif

// the core accepts exactly this version (the loader's check, as ggml's backend loader checks its API version)
#define FLAGOS_SPACEMIT_PLUGIN_API_VERSION 4

typedef struct spacemit_plugin_device spacemit_plugin_device;  // opaque to the core
typedef struct spacemit_plugin_stream spacemit_plugin_stream;
typedef struct spacemit_plugin_buffer spacemit_plugin_buffer;

struct ggml_tensor;  // crosses as a pointer (in-tree plugin, one build)

// plugin status codes matching flagos_status (flagos-registry.h)
enum spacemit_status {
    SPACEMIT_STATUS_SUCCESS = 0,
    SPACEMIT_STATUS_FAILED,            // a kernel returned false, or the runtime failed the launch
    SPACEMIT_STATUS_UNSUPPORTED,       // a contract, a layout or an access the plugin does not handle
    SPACEMIT_STATUS_ALLOC_FAILED,      // a buffer, the workspace or TCM
    SPACEMIT_STATUS_INVALID_ARGUMENT,  // a null handle, a range outside the tensor
};

// what the core gives the plugin at the entry: its logger and the directory the plugin was loaded from
typedef struct {
    uint32_t struct_size;
    void (*log)(int level, const char * text);  // level: an enum ggml_log_level value
    const char * plugin_dir;
} spacemit_host_v1;

// the device facts the core reports (its description, the profile) and the tiles of a launch
typedef struct {
    uint32_t     struct_size;
    uint32_t     n_tiles;
    uint32_t     vector_bits;  // the profile's; the core refuses a device with 0
    size_t       tcm_bytes_per_tile;
    const char * target;  // the profile's; the core refuses a device with NULL
    const char * runtime;
    const char * description;
} spacemit_plugin_device_props;

struct spacemit_pairs;  // the pair waits of one launch, the plugin's (flagos-spacemit-exec.cpp)

struct spacemit_tile;

// Intra-step barrier across all nth tiles of a launch: synchronizes all tiles and refreshes tile->tcm from the active
// worker's shared buffer (preserving spert.hpp's post-barrier shared_buffer validity rule). Every tile of a launch
// must reach each sync() call uniformly; returns false if the barrier failed, TCM shrank, or the launch has failed.
typedef bool (*spacemit_tile_sync_fn)(struct spacemit_tile * tile);

// one AI-core tile of a launch: tile ith of nth, with that core's TCM and the workspace all tiles share.
// All tiles of a launch see the same tcm_size (0 and tcm == NULL when any tile lacks TCM), so they take the
// same kernel path.
typedef struct spacemit_tile {
    uint32_t                ith;
    uint32_t                nth;
    void *                  tcm;            // refreshed by sync() after every barrier
    size_t                  tcm_size;
    void *                  workspace;
    size_t                  workspace_size;
    struct spacemit_pairs * pairs;          // for spacemit_pair_wait
    spacemit_tile_sync_fn   sync;           // NULL only under explicit serial host test mode
    void *                  sync_ctx;       // opaque executor state for sync()
} spacemit_tile;

// computes this tile's share of one step of a node; false means the node failed and the graph fails
typedef bool (*spacemit_step_fn)(spacemit_tile * tile, struct ggml_tensor * node);

// optional flags describing a plugin-exported kernel entry
enum spacemit_kernel_flags {
    SPACEMIT_KERNEL_FLAG_NONE        = 0,
    SPACEMIT_KERNEL_FLAG_PRIMARY_OP  = 1u << 0,  // plugin-declared GGML_OP step (extensible without core edits)
    SPACEMIT_KERNEL_FLAG_FUSION_PASS = 1u << 1,  // optional L1 fusion target
    SPACEMIT_KERNEL_FLAG_USES_SYNC   = 1u << 2,  // calls tile->sync() internally
    SPACEMIT_KERNEL_FLAG_PRIORITY    = 1u << 3,  // evaluated before built-in core contracts for the same ggml_op
};

// one kernel the plugin offers, found by the core under its contract name (or bound dynamically via PRIMARY_OP)
typedef struct {
    const char *     name;  // the step's contract name, "mul_mat.gemm"
    int32_t          ggml_op;  // enum ggml_op when SPACEMIT_KERNEL_FLAG_PRIMARY_OP is set, else -1
    uint32_t         flags;    // bitmask of enum spacemit_kernel_flags
    spacemit_step_fn fn;
    bool (*supports)(const struct ggml_tensor * op);  // the kernel's shape facts, or NULL
    size_t (*workspace_size)(const struct ggml_tensor * node, uint32_t n_tiles);  // shared workspace bytes, or NULL
} spacemit_plugin_kernel;

// one step of a captured split: the kernel and the node it runs on; every step gets the whole workspace
typedef struct {
    spacemit_step_fn     fn;
    struct ggml_tensor * node;
} spacemit_plugin_step;

// flags of replay()
enum {
    SPACEMIT_REPLAY_SYNC_LAUNCH = 1u << 0,  // one step per launch, the host waiting for each (diagnostic/test mode)
};

struct spacemit_run_stats;  // diagnostic per-step clock reads, filled by the plugin's tiles

// Test/diagnostic extensions (not part of the stable contract): test counters and per-tile clock reads, resolved by
// name through get_proc_address, one typedef per name. The current plugin resolves its known diagnostic and test
// entry points in release builds too (plugin_get_proc_address) and returns NULL for unknown names; callers must still
// tolerate NULL from any plugin that omits them. Here the two the core resolves; the names only the check program
// resolves are in plugin/flagos-spacemit-test-api.h
typedef void (*spacemit_run_stats_attach_fn)(spacemit_plugin_stream * stream, struct spacemit_run_stats * stats);
// test-only: the kernel switches' generation, which every reset moves; the core's plan cache keys on it
// (configuration word), so a switch that changes the step list cannot reuse a cached plan
typedef uint32_t (*spacemit_switches_generation_fn)(void);

typedef struct {
    uint32_t api_version;  // ABI version and struct size header (matches flagos_provider_v1)
    uint32_t struct_size;
    /* device */
    uint32_t (*device_count)(void);
    enum spacemit_status (*device_open)(uint32_t index, spacemit_plugin_device ** dev);  // the probe; no runtime start
    void (*device_close)(spacemit_plugin_device * dev);
    enum spacemit_status (*device_props)(spacemit_plugin_device * dev, spacemit_plugin_device_props * out);
    enum spacemit_status (*device_memory)(spacemit_plugin_device * dev, size_t * free, size_t * total);
    /* memory: buffers on huge pages from 2 MiB, 64-byte alignment, size 0 allowed */
    enum spacemit_status (*buffer_alloc)(spacemit_plugin_device * dev, size_t size, spacemit_plugin_buffer ** buf);
    void (*buffer_free)(spacemit_plugin_buffer * buf);
    void * (*buffer_base)(spacemit_plugin_buffer * buf);
    /* tensors: the layout rule and the repack inside (flagos-spacemit-weights.h:28-44) */
    uint32_t (*tensor_layout)(const struct ggml_tensor * t);  // 0 plain, else a layout id; a view answers for its storage
    size_t (*tensor_alloc_size)(const struct ggml_tensor * t);
    enum spacemit_status (*tensor_set)(struct ggml_tensor * t, const void * data, size_t offset, size_t size);
    enum spacemit_status (*tensor_get)(const struct ggml_tensor * t, void * data, size_t offset, size_t size);
    enum spacemit_status (*tensor_fill)(struct ggml_tensor * t, uint8_t value, size_t offset, size_t size);
    /* stream: one handle per backend context, sharing the device's executor and core grant, held until the last
       handle is destroyed; a device outlives its streams */
    enum spacemit_status (*stream_create)(spacemit_plugin_device * dev, uint32_t n_tiles,
                                          spacemit_plugin_stream ** stream);
    void (*stream_destroy)(spacemit_plugin_stream * stream);
    enum spacemit_status (*stream_synchronize)(spacemit_plugin_stream * stream);
    /* kernels and the capture replay */
    const spacemit_plugin_kernel * (*kernels)(uint32_t * count);
    enum spacemit_status (*replay)(spacemit_plugin_stream * stream, const spacemit_plugin_step * steps,
                                   uint32_t n_steps, void * workspace, size_t workspace_size, uint32_t flags);
    /* what is not contract: the names above and the test-only ones. A required member; it may answer NULL */
    void * (*get_proc_address)(const char * name);
    /* whole-buffer clear owned by the plugin, replacing host std::memset in the core */
    enum spacemit_status (*buffer_clear)(spacemit_plugin_buffer * buf, uint8_t value);
} spacemit_plugin_v1;

#ifdef __cplusplus
extern "C" {
#endif

// the entry symbol: NULL when the host table is missing or too short
FLAGOS_SPACEMIT_PLUGIN_EXPORT const spacemit_plugin_v1 * flagos_spacemit_plugin_v1(const spacemit_host_v1 * host);

// as flagos_status_name (flagos-registry.cpp:41-51); defined by the core
const char * spacemit_status_name(enum spacemit_status status);

#ifdef __cplusplus
}
#endif
