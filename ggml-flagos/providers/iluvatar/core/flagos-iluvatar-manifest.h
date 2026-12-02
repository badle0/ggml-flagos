#pragma once

#include "flagos-iluvatar-plugin.h"
#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

enum class iluvatar_arg_role {
    src0,
    src1,
    dst,
    nelements,
    global_scratch,
    profile_scratch,
};

struct iluvatar_manifest_arg {
    iluvatar_arg_role      role  = iluvatar_arg_role::src0;
    enum iluvatar_arg_kind kind  = ILUVATAR_ARG_PTR_DEVICE;
    uint32_t               bytes = 0;
};

struct iluvatar_manifest_contract {
    enum ggml_type              dtype_dst  = GGML_TYPE_F32;
    std::vector<enum ggml_type> dtype_src;
    bool                        contiguous = true;
    bool                        same_shape = true;
    int64_t                     max_ne     = 2147483647LL;
};

struct iluvatar_manifest_launch {
    uint32_t block_x               = 256;
    uint32_t block_y               = 1;
    uint32_t block_z               = 1;
    uint32_t num_warps             = 4;
    uint32_t num_ctas              = 1;
    uint32_t block_elems           = 256;
    uint32_t shared_mem_bytes      = 0;
    size_t   global_scratch_bytes  = 0;
    size_t   global_scratch_align  = 1;
    size_t   profile_scratch_bytes = 0;
    size_t   profile_scratch_align = 1;
};

struct iluvatar_manifest_kernel {
    std::string                        id;
    enum ggml_op                       op = GGML_OP_NONE;
    std::string                        artifact;
    std::string                        format;
    std::string                        sha256;
    std::string                        symbol;
    iluvatar_manifest_contract         contract;
    iluvatar_manifest_launch           launch;
    std::vector<iluvatar_manifest_arg> args;
    std::vector<uint8_t>               artifact_bytes;
};

struct iluvatar_manifest {
    uint32_t                              schema_version = 0;
    std::string                           target_backend;
    std::string                           target_arch;
    uint32_t                              target_cc_major  = 0;
    uint32_t                              target_cc_minor  = 0;
    uint32_t                              target_warp_size = 0;
    std::string                           compiler_name;
    std::string                           compiler_version;
    std::vector<iluvatar_manifest_kernel> kernels;
};

// Lowercase 64-character SHA-256 hex digest (self-contained, no OpenSSL link required).
std::string iluvatar_sha256_hex(const uint8_t * data, size_t size);

// Resolves manifest.json path using GGML_FLAGOS_KERNEL_DIR (strict override when set), else
// <lib_dir>/../share/ggml/flagos/iluvatar/<arch>/manifest.json or
// <lib_dir>/share/ggml/flagos/iluvatar/<arch>/manifest.json.
std::string iluvatar_resolve_manifest_path(const char * plugin_path, const char * arch);

// Loads, parses, and validates manifest.json + its referenced cubin artifacts.
bool iluvatar_manifest_load(const std::string & manifest_path, const char * expected_arch,
                            uint32_t expected_warp_size, iluvatar_manifest * out, std::string * detail);
