#pragma once

#include "flagos-iluvatar-manifest.h"
#include "flagos-iluvatar-plugin.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <vector>

struct iluvatar_bound_kernel {
    iluvatar_manifest_kernel spec;
    iluvatar_plugin_module * mod    = nullptr;
    iluvatar_plugin_kernel * kernel = nullptr;
    uint64_t                 id_num = 0;
};

struct iluvatar_plan_step_meta {
    const ggml_tensor *           node                = nullptr;
    const iluvatar_bound_kernel * bound               = nullptr;
    size_t                        arg_offset          = 0;
    uint32_t                      n_args              = 0;
    int32_t                       global_scratch_idx  = -1;
    int32_t                       profile_scratch_idx = -1;
    size_t                        global_scratch_off  = 0;
    size_t                        profile_scratch_off = 0;
};

// Finds the best bound AOT kernel matching `op` (fail-closed: returns nullptr if unsupported).
const iluvatar_bound_kernel * iluvatar_find_bound_kernel(const std::vector<iluvatar_bound_kernel> & kernels,
                                                         ggml_backend_buffer_type_t                 own_buft,
                                                         const ggml_tensor *                        op);

// Materializes launch geometry, scratch workspace size, and typed ABI arguments for `node`.
bool iluvatar_build_launch_step(const iluvatar_bound_kernel * bk, const ggml_tensor * node, size_t buffer_alignment,
                                std::vector<iluvatar_launch_arg> & out_args, iluvatar_launch_desc * out_desc,
                                iluvatar_plan_step_meta * out_meta, size_t * out_step_ws);
