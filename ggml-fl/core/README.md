# FlagOS Shared Core (`ggml-flagos/core/`)

This directory holds the provider-neutral L0 runtime layer compiled into
`libggml-flagos.so`. It links zero vendor SDKs and is shared by thin
per-vendor provider adapters under `ggml-flagos/providers/<vendor>/`.

## Architecture Layers

1. **Common (`ggml-flagos/flagos-*.{h,cpp}`, `ggml-flagos.h`)**
   - Public FlagOS registry, provider descriptors (`flagos_provider_v1`),
     device identity/profile validation, and target selection
     (`flagos_select_provider_v1`).
   - Each vendor registers an explicit thin adapter so distinct per-vendor
     `provider_id`, provider name, and local `ordinal` are preserved.
2. **Shared Core (`ggml-flagos/core/`)**
   - `flagos-core-backend.{h,cpp}`: ggml device, buffer type, buffer, and
     backend vtables wired through the internal C++ `flagos_core_runtime_ops`
     callback table using opaque handles (`dev`, `buf`, `stream`, `plan`).
   - `flagos-core-plan.{h,cpp}`: 1-slot `uid_trust` / `none` graph plan key
     and hit/miss counters.
   - `flagos-core-diagnostics.{h,cpp}`: diagnostic `GGML_FLAGOS_*` switches
     (`DISABLE_OPS`, `TRACE_LAUNCH`, `SYNC_LAUNCH`, `STATS`, `OP_STATS`),
     launch step tracing, and per-graph / per-op JSON counter writers.
   - `flagos-core-loader.{h,cpp}`: `dlopen` / `dlsym` / `dlclose` helper,
     per-provider (`GGML_FLAGOS_<VENDOR>_PROVIDER_PATH`) and global
     (`GGML_FLAGOS_PROVIDER_PATH`) overrides + sibling `dladdr` discovery, and
     `-Wpedantic`-clean required-member validation.
   - `flagos-core-status.h`, `flagos-core-stats.h`: C11-clean status enum and
     run-statistics descriptor.
3. **Provider Adapters & Plugins (`ggml-flagos/providers/<vendor>/`)**
   - Adapter (`core/`): binds vendor identity, capabilities, contracts, and
     plugin calls onto `flagos_core_device_context`.
   - Plugin (`plugin/`): standalone shared library (`libflagos-provider-<vendor>.{so,dylib}`)
     loaded via `dlopen`; the only binary allowed to link vendor SDKs.

### SpacemiT planning and execution

The [SpacemiT adapter](../providers/spacemit/core/flagos-spacemit.cpp) validates
computed nodes and records their selected operations before it emits steps.
For graphs with fusion candidates it indexes tensor references by base tensor
and node position. This index supports dependency checks during plan construction.
The shared plan cache still holds one entry.

Two consecutive computed `MUL_MAT_ID` projections can use one activation pack
and two GEMMs. The [pair check](../providers/spacemit/core/flagos-spacemit-ops.cpp)
requires the same activation and expert-ID tensors, a singleton activation
dimension `ne[1]`, matching weight types, shapes and layouts, and a compatible
reuse kernel. The first output must be disjoint from both shared inputs.

The [plugin executor](../providers/spacemit/plugin/flagos-spacemit-exec.cpp)
rejects invalid tile counts and releases oversized SPERT grants. Streams sharing
an executor must request the same tile count. Tiles agree on a common scratch
capacity and refresh their TCM views after negotiation, intra-step synchronization
and non-final step barriers. Compact `Q6_K` uses that common capacity to decide
whether paired tiles wait for each other.

In a parallel launch, a kernel failure or loss of the agreed scratch capacity
makes the tiles stop at the same grid barrier. If the runtime barrier itself
fails, the executor reports failure without issuing another wait. Kernel
selection and tile synchronization remain provider-local.

## Core Invariants

### 1. Zero Host Dereferences on Device Memory
- `core/` never calls `std::memset`, `std::memcpy`, or `ggml_aligned_malloc`
  on backend buffer memory.
- Whole-buffer clear calls `ops.buffer_clear`.
- Workspace memory is always allocated via `ops.buffer_alloc` /
  `ops.buffer_free` / `ops.buffer_base` (freeing the previous workspace
  before growing to avoid 2x peak device memory).

### 2. Three Separate Memory Capabilities
`flagos_core_memory_caps` keeps three capabilities independent rather than
collapsing them into one unified/discrete boolean:
- `mmap_support`: reported in `ggml_backend_dev_props::caps.mmap_support`.
- `buffer_from_host_ptr`: reported in `ggml_backend_dev_props::caps.buffer_from_host_ptr`.
- `accepts_host_buffers`: gates `supports_buft()` and `flagos_core_buffer_usable()`
  for host-memory operands.

### 3. Single Tensor-View Address Rule
`ggml_backend_view_init` sets `tensor->data = (char *) view_src->data + view_offs`.
- **Plain byte-offset path** (`tensor_layout == 0` and `ops.mem_*` provided):
  `core/` computes `buf_off = (tensor->data - buffer_base) + offset` with
  overflow-safe bounds checks and passes `(buf, buf_off, ptr_or_val, size)`.
  Plugins must not add `view_offs` again.
- **Custom-layout path** (`ops.tensor_*` provided, e.g., repacked weights):
  `core/` walks `view_src` to the base storage tensor, accumulates
  `storage_off = sum(view_offs) + offset`, and passes
  `(storage, ptr_or_val, storage_off, size)`.
- Zero-byte transfers return immediately as no-ops.

### 4. Safe Optional D2D `cpy_tensor`
When `ops.mem_copy_d2d == nullptr`, `ggml_backend_buffer_i::cpy_tensor` is
left `nullptr`. When wired, `core/` verifies same buffer type, non-null
buffer contexts (guarding 0-byte dummy buffers), matching `free_buffer`
vtable function (guarding foreign non-host buffers), plain layout (`0`),
overflow-safe bounds, and non-overlapping same-buffer ranges, returning
`false` on any mismatch so `ggml` falls back to host-staged copy.

### 5. Completion, Synchronization, and Teardown
- `ggml_backend_i::synchronize` is always wired to `ops.stream_synchronize`.
- When `exec_caps.replay_is_synchronous == false`, `core/` synchronizes the
  stream at the end of `graph_compute` (and after each step under
  `GGML_FLAGOS_TRACE_LAUNCH=1` + `GGML_FLAGOS_SYNC_LAUNCH=1`) before stopping
  host `GGML_FLAGOS_STATS` timers or returning.
- `plan_build` is fail-closed: refusing an unsupported or unallocated graph
  must leave any previously cached plan and key untouched.
- Backend destruction enforces strict teardown ordering:
  `stream_synchronize` -> `plan_destroy` -> free workspace -> `stream_destroy`.

## Environment Switches

- `GGML_FLAGOS_DISABLE_OPS=<op>[,<op>]`: refuse named ggml ops so the
  scheduler leaves them on CPU.
- `GGML_FLAGOS_TRACE_LAUNCH=1`: log each step and launch status.
- `GGML_FLAGOS_SYNC_LAUNCH=1`: execute one step per launch.
- `GGML_FLAGOS_STATS=<path>|-|1`: emit per-graph JSON counters at exit,
  keyed per `"device"` (including `graph_captures` and `graph_replays`; works
  with host-only metrics when `stats_attach == nullptr` and
  `require_step_counters_for_stats == false`).
- `GGML_FLAGOS_OP_STATS=<path>|-|1`: emit per-op JSON counters at exit, keyed
  per `"device"`, requesting `FLAGOS_CORE_REPLAY_STEP_TIMING` when
  provider-attached step timing is available (multi-tile clocks on SpacemiT,
  or single-stream `cuEvent` timing on Iluvatar, which disables CoreX graph
  capture while enabled).
- `GGML_FLAGOS_PLAN=uid-trust|none`: control 1-slot plan caching (falls back
  to deprecated `FLAGOS_SPACEMIT_PLAN` with a warning when unset).
- `GGML_FLAGOS_<VENDOR>_PROVIDER_PATH=<path>`: per-provider plugin path
  override (`GGML_FLAGOS_SPACEMIT_PROVIDER_PATH`,
  `GGML_FLAGOS_ILUVATAR_PROVIDER_PATH`; takes precedence over
  `GGML_FLAGOS_PROVIDER_PATH`, no fallback).
- `GGML_FLAGOS_PROVIDER_PATH=<path>`: global plugin library path override
  (no fallback).

For provider-specific switches handled in `providers/<vendor>/`, see
[README.md](../../README.md#provider-switches).

## Deferred Scope (Future Stages)

The following items remain provider-local or deferred until shared across
multiple GPU providers with concrete hardware measurements:
- Promoting Iluvatar's provider-local C11 typed-launch plugin ABI, AOT kernel
  manifest schema, cuEvent profiling, and stream graph capture extensions into
  a cross-vendor GPU layer inside `core/`.
- Asynchronous cross-stream GPU execution (`flagos_core_exec_caps`:
  `async_ggml_cap`, `host_buffer_cap`, `events_cap`,
  `fast_async_host_input_cap`, and the currently null `ggml_backend_i` vtable
  slots `set_tensor_async`, `get_tensor_async`, `cpy_tensor_async`,
  `event_record`, `event_wait`; copy vs compute stream overlap, pinned host
  buffers).
- Multi-slot plan cache resizing.
- Multi-GPU enumeration and arbitrary third-party dynamic plugin discovery.

