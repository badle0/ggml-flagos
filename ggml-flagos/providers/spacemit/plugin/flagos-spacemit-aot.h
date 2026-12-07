#pragma once

#include "flagos-spacemit-tile.h"

#include <cstddef>
#include <cstdint>

// Opt-in FlagGems AOT investigation path for SpacemiT K3 (default off).
//
// Controlled by:
//   FLAGOS_SPACEMIT_AOT=off|all|<comma-separated ops>
//     ops: add, mul, scale, clamp, silu, sigmoid, silu_all, sigmoid_all
//   GGML_FLAGOS_SPACEMIT_KERNEL_DIR=<dir>  (strict override: <dir>/manifest.json or <dir>/spacemit/a100/manifest.json)
//   GGML_FLAGOS_KERNEL_DIR=<dir>           (strict override: <dir>/spacemit/a100/manifest.json)
//
// Fail-closed: if any manifest, SHA-256, ELF64 EM_RISCV, ABI arg schema, or symbol check fails, the bundle is refused
// and all AOT kernels stay inactive (ops remain on native kernels). Zero runtime Python or Triton dependency.

void spacemit_aot_set_host_dir(const char * dir);
void spacemit_aot_read_switch();
bool spacemit_aot_is_active();

// Test-only: counts AOT kernel executions (tile 0) since the last call.
void spacemit_aot_paths_take(uint64_t * add, uint64_t * mul, uint64_t * scale, uint64_t * clamp, uint64_t * silu,
                             uint64_t * sigmoid);

// Test-only: validates a manifest file and its artifacts without mutating the active provider state.
// On non-riscv64 hosts, allow_host_mock=true permits format="host-test-so" and runs dlopen/dlsym on host mock libs.
bool spacemit_aot_validate_manifest_file(const char * manifest_path, bool allow_host_mock, char * err_buf,
                                         size_t err_buf_size);

// Plugin kernel table entries (supports + In-Launch step execution).
bool spacemit_aot_add_f32_supported(const ggml_tensor * op);
bool spacemit_aot_mul_f32_supported(const ggml_tensor * op);
bool spacemit_aot_scale_f32_supported(const ggml_tensor * op);
bool spacemit_aot_clamp_f32_supported(const ggml_tensor * op);
bool spacemit_aot_silu_f32_supported(const ggml_tensor * op);
bool spacemit_aot_sigmoid_f32_supported(const ggml_tensor * op);

bool spacemit_kernel_add_f32_aot(const spacemit_tile * tile, ggml_tensor * dst);
bool spacemit_kernel_mul_f32_aot(const spacemit_tile * tile, ggml_tensor * dst);
bool spacemit_kernel_scale_f32_aot(const spacemit_tile * tile, ggml_tensor * dst);
bool spacemit_kernel_clamp_f32_aot(const spacemit_tile * tile, ggml_tensor * dst);
bool spacemit_kernel_silu_f32_aot(const spacemit_tile * tile, ggml_tensor * dst);
bool spacemit_kernel_sigmoid_f32_aot(const spacemit_tile * tile, ggml_tensor * dst);
