#pragma once

// The test-only names the plugin answers through get_proc_address and only the check program resolves, one typedef
// per name (the core's two are in the interface header). C11, as that header
#include "../core/flagos-spacemit-plugin.h"

#include <stdint.h>

typedef uint64_t (*spacemit_steps_take_fn)(void);
// test-only: the executors created since the last call; a device's streams share one
typedef uint64_t (*spacemit_executors_take_fn)(void);
typedef void (*spacemit_mm_paths_take_fn)(uint64_t * path_a, uint64_t * path_b, uint64_t * path_c);
// test-only: the one-step attention calls since the last call by the kernel that ran (tiled, one-chunk, reference)
typedef void (*spacemit_attn_paths_take_fn)(uint64_t * tiled, uint64_t * one_chunk, uint64_t * reference);
// test-only: the IME2 tiled attention calls since the last call (1-step TCM, 2-step shared KV prepack)
typedef void (*spacemit_attn_ime2_paths_take_fn)(uint64_t * tcm, uint64_t * prepack);
// test-only: the quantized lookups (get_rows.quant) since the last call
typedef void (*spacemit_embd_paths_take_fn)(uint64_t * calls);
// test-only: the gdn.f32 tile calls that had rows since the last call by the form they ran (reference, RVV fused
// recurrence, RVV two-pass recurrence, chunkwise prefill, TCM prefill)
typedef void (*spacemit_gdn_paths_take_fn)(uint64_t * reference, uint64_t * fused, uint64_t * two_pass, uint64_t * chunk,
                                           uint64_t * tcm);
typedef void (*spacemit_mm_tail_take_fn)(uint64_t * rows, uint64_t * calls, uint32_t n_tiles);
// test-only: the weight repacks since the last take that ran on several ranges (threads or X100 tiles), and the most
// ranges one of them used
typedef void (*spacemit_repack_take_fn)(uint64_t * threaded, uint64_t * max_ranges);
// test-only: with spine-runtime (the X100 route), the weights repacked through an admitted X100 launch, those that
// fell back to the calling thread and the ranges rerun there since the last take
typedef void (*spacemit_repack_x100_take_fn)(uint64_t * through_stream, uint64_t * not_through, uint64_t * reran);
// test-only: the plugin parses its switches (FLAGOS_SPACEMIT_MM, ATTN, ATTN_KVH, EXPERT_Q4_0) once; a test that
// changes them inside one process calls this so the next read parses again
typedef void (*spacemit_switches_reset_fn)(void);
// test/diagnostic: whether the opt-in FlagGems AOT bundle is active (FLAGOS_SPACEMIT_AOT != off and bundle loaded)
typedef bool (*spacemit_aot_active_fn)(void);
// test-only: counts In-Launch AOT kernel executions (tile 0) since the last call
typedef void (*spacemit_aot_paths_take_fn)(uint64_t * add, uint64_t * mul, uint64_t * scale, uint64_t * clamp,
                                           uint64_t * silu, uint64_t * sigmoid);
// test-only: fail-closed manifest + artifact validator (does not mutate active plugin AOT state)
typedef bool (*spacemit_aot_validate_manifest_fn)(const char * manifest_path, bool allow_host_mock, char * err_buf,
                                                  size_t err_buf_size);
