# Contributing to ggml-flagos

Thank you for contributing to **ggml-flagos**! This guide covers local setup, architectural
invariants enforced in review, bumping the pinned `llama.cpp` base, and adding a new FlagOS
hardware provider.

## Local Setup & Verification

Clone with the unmodified `llama.cpp` submodule:

```bash
git clone --recurse-submodules https://github.com/flagos-ai/ggml-flagos.git
cd ggml-flagos
```

Every PR that touches core, build, or provider code should pass the host test suite with
fatal warnings enabled (no accelerator hardware required):

```bash
cmake -S . -B build-host -DCMAKE_BUILD_TYPE=Release \
  -DGGML_FATAL_WARNINGS=ON \
  -DGGML_FLAGOS_SPACEMIT=ON  -DFLAGOS_SPACEMIT_HOST_TEST_DEVICE=ON \
  -DGGML_FLAGOS_ILUVATAR=ON  -DFLAGOS_ILUVATAR_HOST_TEST_DEVICE=ON
cmake --build build-host -j --target ggml-flagos flagos-checks
ctest --test-dir build-host -L flagos --output-on-failure
```

> On macOS, add `-DGGML_METAL=OFF -DGGML_BLAS=OFF` to isolate the simulated FlagOS devices.

Also verify pure-C11 compatibility whenever changing the C entry header (`ggml-flagos.h`) or C11 plugin/core ABI headers (the other three installed headers `flagos-provider.h`, `flagos-registry.h`, and `flagos-target.h` are C++):

```bash
cc -std=c11 -Wall -Wextra -Wpedantic -Werror -fsyntax-only \
  -Iggml-flagos -Illama.cpp/ggml/include -x c - <<< '#include "ggml-flagos.h"'
```

When modifying `ggml-flagos/core/` or memory/lifetime code, also run under AddressSanitizer
and UndefinedBehaviorSanitizer:

```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DGGML_SANITIZE_ADDRESS=ON -DGGML_SANITIZE_UNDEFINED=ON \
  -DGGML_FLAGOS_SPACEMIT=ON  -DFLAGOS_SPACEMIT_HOST_TEST_DEVICE=ON \
  -DGGML_FLAGOS_ILUVATAR=ON  -DFLAGOS_ILUVATAR_HOST_TEST_DEVICE=ON
cmake --build build-asan -j --target ggml-flagos flagos-checks
ctest --test-dir build-asan -L flagos --output-on-failure
```

---

## Architecture & Review Invariants

Every pull request is checked against these boundaries:

1. **Zero patches to `llama.cpp/`:** The `llama.cpp/` submodule must stay unmodified upstream.
   Do not commit local patches inside `llama.cpp/`.
2. **Zero vendor SDKs in `libggml-flagos.so`:** `libggml-flagos.so` contains only the FlagOS
   registry, shared L0 core (`ggml-flagos/core/`), and thin provider adapters. Vendor SDKs
   and drivers (`libspert`, CoreX `libcuda`, etc.) may link **only** into their
   sibling `dlopen` plugin (`libflagos-provider-<vendor>.{so,dylib}`).
3. **C11-pure plugin ABIs & single exported symbol:** Each plugin ABI header must compile
   cleanly as C11 (`-std=c11 -Wall -Wextra -Wpedantic -Werror`), and the plugin shared library
   must hide all internal symbols (`C_VISIBILITY_PRESET hidden`, `CXX_VISIBILITY_PRESET hidden`)
   and export only its versioned entry function (`flagos_<vendor>_plugin_v1`).
4. **Zero host dereferences of device memory in `core/`:** `ggml-flagos/core/` must never call
   `memcpy`/`memset` or dereference backend buffer addresses directly; all buffer operations
   go through the provider's `flagos_core_runtime_ops` callbacks (verified by `PROT_NONE`
   guard mappings in `flagos-check-core` and `flagos-check-iluvatar`). See
   [`ggml-flagos/core/README.md`](ggml-flagos/core/README.md) for the full list of L0 invariants.
5. **Measured results only:** When reporting performance or accuracy in PR descriptions, docs,
   or benchmarks, report reproduced numbers with hardware, model/quant, pinned `llama.cpp`
   tag, exact flags, and matched baselines. Report ties and regressions alongside wins.

---

## Bumping the Pinned `llama.cpp` Base

When advancing the `llama.cpp` release tag (currently `b13186`), update all five locations
together so prebuilt UI tags, scripts, and docs stay in sync:

1. Advance the `llama.cpp` submodule pointer (`git -C llama.cpp checkout <tag>`).
2. Update `FLAGOS_LLAMA_UI_VERSION` in [`CMakeLists.txt`](CMakeLists.txt).
3. Update `UI_VERSION` in:
   - [`ggml-flagos/providers/spacemit/tools/spacemit_check.py`](ggml-flagos/providers/spacemit/tools/spacemit_check.py)
   - [`ggml-flagos/providers/iluvatar/tools/iluvatar_check.py`](ggml-flagos/providers/iluvatar/tools/iluvatar_check.py)
4. Update the `llama.cpp` badge and pinned-tag references in both [`README.md`](README.md) and [`README_cn.md`](README_cn.md).

Verify with a clean host build (`-DGGML_FATAL_WARNINGS=ON`), `ctest -L flagos`, and on-board
acceptance runs before merging.

---

## Adding a New FlagOS Provider

To add support for a new hardware target under `ggml-flagos/providers/<vendor>/`:

1. **Build wiring:**
   - Add `option(GGML_FLAGOS_<VENDOR> ... OFF)` in root [`CMakeLists.txt`](CMakeLists.txt).
   - Provide `provider.cmake` (adapter sources + `GGML_FLAGOS_HAVE_<VENDOR>`), `plugin.cmake`
     (standalone `SHARED` library `flagos-provider-<vendor>` installed beside `libggml-flagos.so`),
     and `tests.cmake` (C11 negative-loader plugins + any mock AOT assets).
   - Hook the provider into [`ggml-flagos/CMakeLists.txt`](ggml-flagos/CMakeLists.txt) (including
     `FLAGOS_CHECK_TARGETS` and `add_test(... LABELS "flagos")`) and
     [`ggml-flagos/flagos-registry.cpp`](ggml-flagos/flagos-registry.cpp).
2. **Thin adapter over `core/`:**
   - Bind device/buffer/stream/plan callbacks onto `flagos_core_device_context`
     (`ggml-flagos/core/flagos-core-backend.h`).
   - Load the sibling plugin via `flagos_core_default_plugin_path("flagos-provider-<vendor>",
     "GGML_FLAGOS_<VENDOR>_PROVIDER_PATH")` and `flagos_core_dl_open`.
   - Support `FLAGOS_<VENDOR>_DISABLE=1` at probe time.
3. **Host testability & negative checks:**
   - Ship a host test mode (`-DFLAGOS_<VENDOR>_HOST_TEST_DEVICE=ON`) that compiles and runs
     without the vendor SDK installed (using `PROT_NONE` guard memory for discrete devices).
   - Include a C11 loader negative matrix (`bad-version`, `short-struct`, `null-member`,
     `no-device`, `no-entry`) built with `-std=c11 -Wall -Wextra -Wpedantic -Werror`.
4. **Documentation:** Update both [`README.md`](README.md) and [`README_cn.md`](README_cn.md) with build/run instructions, supported
   quantizations/ops, and runtime switches.

---

## Licensing

New contributions to `ggml-flagos` are licensed under **Apache License 2.0** (see
[`LICENSE`](LICENSE)). Any kernel code ported from upstream `llama.cpp` must retain its
provenance note and follow upstream `llama.cpp`'s MIT License (see
[`licenses/LICENSE-llama.cpp`](licenses/LICENSE-llama.cpp)).
