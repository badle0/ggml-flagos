#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>

enum class iluvatar_weight_layout : uint32_t {
    plain          = 0,
    q4_0_w4a16_g32 = 1,
    q8_0_w8a16_g32 = 2,
};

// Physical byte layout of a repacked W4A16/W8A16 tensor inside device VRAM:
//   [0, w_bytes)                            : packed uint8 weights [E, K_pack, N] (N-contiguous)
//   [scales_offset, scales_offset + s_bytes): fp16 scales          [E, K / 32, N] (N-contiguous)
struct iluvatar_weight_geometry {
    iluvatar_weight_layout layout        = iluvatar_weight_layout::plain;
    int64_t                k             = 0;  // logical K (ne[0], multiple of 32)
    int64_t                n             = 0;  // logical N (ne[1])
    int64_t                e             = 0;  // logical E (ne[2], 1 for 2D dense)
    int64_t                k_pack        = 0;  // K/2 for Q4_0, K for Q8_0
    int64_t                k_groups      = 0;  // K/32
    size_t                 w_bytes       = 0;
    size_t                 scales_offset = 0;  // 256-byte aligned start of FP16 scales
    size_t                 s_bytes       = 0;
    size_t                 alloc_bytes   = 0;  // scales_offset + s_bytes
};

// Returns the custom layout ID for `t` (resolving through view_src to base storage).
// Returns iluvatar_weight_layout::plain (0) for all non-eligible tensors (caches, token_embd,
// non-contiguous tensors, or when FLAGOS_ILUVATAR_REPACK=0).
iluvatar_weight_layout iluvatar_tensor_layout(const ggml_tensor * t);

// Populates geometry for a repacked tensor; returns false when layout == plain.
bool iluvatar_tensor_weight_geometry(const ggml_tensor * t, iluvatar_weight_geometry * out);

// Physical byte size required in the Iluvatar device buffer for `t`.
size_t iluvatar_tensor_alloc_size(const ggml_tensor * t);

// Lossless host-side pack/unpack between GGML block_q4_0 / block_q8_0 and Iluvatar split WNA16 layout.
// `packed_dst` / `packed_src` must have at least `geom.alloc_bytes` bytes;
// `ggml_src` / `ggml_dst` must have `ggml_nbytes(storage)` bytes.
bool iluvatar_weight_pack(const iluvatar_weight_geometry & geom, const void * ggml_src, void * packed_dst);
bool iluvatar_weight_unpack(const iluvatar_weight_geometry & geom, const void * packed_src, void * ggml_dst);
