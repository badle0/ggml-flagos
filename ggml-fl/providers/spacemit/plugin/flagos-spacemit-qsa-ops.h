#pragma once

#include "flagos-spacemit-tile.h"

#include <cstddef>
#include <cstdint>

// Policy for FLASH_ATTN_EXT with src[5] (kv_rows) and ggml_internal_top_k_rows:
//   off       (or 0): refuse all kv_rows attention and ggml_internal_top_k_rows
//   qsa (default, or on/1): allow QSA (non-input / custom) kv_rows; refuse upstream unified-KV input tensors so
//                           non-QSA llama-server keeps dense FLASH_ATTN_EXT parity with llama-completion
//   supported             : also allow unified-KV input tensors when IME2 supports (DK, DV) and hkv_k == hkv_v
//   all                   : allow all kv_rows shapes, including shapes routed to the scalar reference
enum class spacemit_kv_rows_mode : int {
    off       = 0,
    qsa       = 1,
    supported = 2,
    all       = 3,
};

// Runtime toggle FLAGOS_SPACEMIT_QSA_KV_ROWS=all|supported|qsa|off (default: qsa; legacy on/1 -> qsa, 0 -> off).
// Read once at device open via spacemit_qsa_read_switch(); reset by spacemit_switches_reset().
spacemit_kv_rows_mode spacemit_qsa_kv_rows_mode();
bool                  spacemit_qsa_kv_rows_enabled();
void                  spacemit_qsa_read_switch();

// Index + 1 of the last entry in rows[0..n_rows) satisfying 0 <= rows[i] < n_cells, or 0 if none.
// Scans backward with RVV 1.0 (e32m4) on K3 (VLEN 1024, !spacemit_use_reference()) and scalar otherwise.
int64_t spacemit_kv_rows_active_len(const int32_t * rows, int64_t n_rows, int64_t n_cells);

// GGML_OP_PAD (pad.f32): F32, full 4-D lp0..rp3 (including negative crop), circular=0/1.
bool spacemit_pad_f32_supported(const ggml_tensor * op);
bool spacemit_kernel_pad_f32(spacemit_tile * tile, ggml_tensor * dst);

// GGML_OP_CUSTOM ("ggml_internal_top_k_rows"): I32 cell list and F16/F32 mask, n_group in 1..32.
bool   spacemit_top_k_rows_supported(const ggml_tensor * op);
size_t spacemit_top_k_rows_workspace(const ggml_tensor * node, uint32_t n_tiles);
bool   spacemit_kernel_top_k_rows(spacemit_tile * tile, ggml_tensor * dst);
