#pragma once

#include "flagos-iluvatar-blas.h"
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

enum class iluvatar_step_kind {
    kernel,
    blas_gemm,
};

struct iluvatar_plan_step {
    iluvatar_step_kind   kind   = iluvatar_step_kind::kernel;
    iluvatar_launch_desc launch = {};
    iluvatar_gemm_desc   gemm   = {};
};

struct iluvatar_plan_step_meta {
    const ggml_tensor *           node                = nullptr;
    const iluvatar_bound_kernel * bound               = nullptr;
    const char *                  label               = "";
    uint64_t                      id_num              = 0;
    size_t                        arg_offset          = 0;
    uint32_t                      n_args              = 0;
    int32_t                       ws_arg_idx          = -1;
    size_t                        ws_arg_off          = 0;
    int32_t                       global_scratch_idx  = -1;
    int32_t                       profile_scratch_idx = -1;
    size_t                        global_scratch_off  = 0;
    size_t                        profile_scratch_off = 0;
    bool                          gemm_a_uses_ws      = false;
    size_t                        gemm_a_ws_off       = 0;
    bool                          gemm_b_uses_ws      = false;
    size_t                        gemm_b_ws_off       = 0;
};

// Returns true iff `op` is supported by the bound AOT kernels and optional BLAS extension (fail-closed).
bool iluvatar_supports_op(const std::vector<iluvatar_bound_kernel> & kernels, const iluvatar_blas_v1 * blas,
                          ggml_backend_buffer_type_t own_buft, const ggml_tensor * op);

// Appends one or more executable plan steps (AOT kernel launches and/or BLAS GEMM calls) for `node`.
bool iluvatar_plan_append_node(const std::vector<iluvatar_bound_kernel> & kernels, const iluvatar_blas_v1 * blas,
                               ggml_backend_buffer_type_t own_buft, const ggml_tensor * node, size_t buffer_alignment,
                               std::vector<iluvatar_plan_step> & out_steps,
                               std::vector<iluvatar_launch_arg> & out_args,
                               std::vector<iluvatar_plan_step_meta> & out_meta, size_t * out_node_ws);
