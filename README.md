<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0"></a>
  <a href="https://github.com/ggml-org/llama.cpp/releases/tag/b13186"><img src="https://img.shields.io/badge/llama.cpp-b13186-4B5563" alt="llama.cpp b13186"></a>
  <a href="#supported-today"><img src="https://img.shields.io/badge/providers-SpacemiT%20K3%20%7C%20Iluvatar%20BI--V150-0E7490" alt="Providers: SpacemiT K3 | Iluvatar BI-V150"></a>
  <a href="https://github.com/flagos-ai"><img src="https://img.shields.io/badge/ecosystem-FlagOS-1F2937" alt="FlagOS Ecosystem"></a>
</p>

<h1 align="center">ggml-flagos</h1>

<p align="center"><b>English</b> · <a href="README_cn.md">简体中文</a></p>

<p align="center"><b>An out-of-tree <a href="https://github.com/flagos-ai">FlagOS</a> ggml backend for unmodified <a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a> — shared L0 runtime core, isolated <code>dlopen</code> vendor plugins.</b></p>

`ggml-flagos` builds a single dynamically loaded ggml backend (`libggml-flagos.so`) and
per-vendor hardware provider plugins (`libflagos-provider-<vendor>.{so,dylib}`) against
unmodified upstream `llama.cpp` (pinned to release tag `b13186`). Stock `llama.cpp` binaries
(`llama-bench`, `llama-completion`, `llama-perplexity`, `llama-server`, `test-backend-ops`)
load it at runtime through `GGML_BACKEND_PATH` with zero patches to `llama.cpp`.

The architectural contract is the **plugin boundary**: `libggml-flagos.so` links zero vendor
SDKs. Hardware runtimes, drivers, and AOT kernel bundles live strictly behind C11 `dlopen`
plugin ABIs so new FlagOS hardware targets can be added without modifying `llama.cpp` or
coupling the shared core to vendor toolchains.

- [Why ggml-flagos](#why-ggml-flagos)
- [See it work](#see-it-work) · [SpacemiT K3](#spacemit-k3-riscv64) · [Iluvatar BI-V150](#iluvatar-bi-v150-ivcore11)
- [Supported today](#supported-today) · [Runtime configuration](#runtime-configuration)
- [Validation harnesses](#validation-harnesses) · [Install](#install)
- [Repository layout](#repository-layout) · [Community & License](#community)

---

## Why ggml-flagos

| | |
| --- | --- |
| **Drop-in for stock `llama.cpp`** | Builds out-of-tree against unmodified `llama.cpp` (`b13186`) and loads into stock binaries via `GGML_BACKEND_PATH`. No forked runtime or custom model loader. |
| **Zero vendor SDKs in the core** | `libggml-flagos.so` contains the FlagOS registry, shared L0 backend/plan/diagnostics/loader layer, and thin vendor adapters. Vendor libraries (`libspert`, CoreX `libcuda`) link only into sibling `dlopen` plugins. |
| **Native & FlagGems AOT execution** | **SpacemiT K3** executes RVV 1.0 + IME2 kernels (plugin ABI v4, whole-graph single-launch) on A100 AI cores via `spine-runtime`. **Iluvatar BI-V150** dispatches [FlagGems](https://github.com/flagos-ai/FlagGems) (`_iluvatar`) and `FlagGems-vllm` kernels compiled offline via [FlagTree](https://github.com/flagos-ai/FlagTree) `triton.compile(ASTSource)` with autotuning and CoreX graph capture. |
| **Host-testable without hardware** | Both providers ship host test devices — a multi-tile K3 simulator and a below-plugin `PROT_NONE` mock CoreX driver that catches any accidental host dereference of device memory — so core, loader, and op-dispatch tests run on any Linux or macOS machine. |
| **Reproducible acceptance harnesses** | Provider scripts (`spacemit_check.py`, `spacemit_ttft.py`, `iluvatar_check.py`) verify link/symbol hygiene, `test-backend-ops`, CPU perplexity/KLD parity, multi-slot `llama-server` runs, and throughput. |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg">
    <img alt="ggml-flagos Architecture: Stock llama.cpp, Shared L0 Core, C11 dlopen ABI Boundary, and Isolated Vendor Plugins" src="docs/assets/architecture-light.svg" width="100%">
  </picture>
</p>

For L0 core invariants (zero host dereferences on device memory, memory capability flags,
tensor-view addressing, synchronization, and teardown ordering), see
[`ggml-flagos/core/README.md`](ggml-flagos/core/README.md).

---

## See it work

No accelerator hardware required. Build both providers in host test mode on Linux or macOS,
run the unit suites, and inspect the devices through stock `llama.cpp` tools:

```bash
git clone --recurse-submodules https://github.com/flagos-ai/ggml-flagos.git
cd ggml-flagos

cmake -S . -B build-host -DCMAKE_BUILD_TYPE=Release \
  -DGGML_FLAGOS_SPACEMIT=ON  -DFLAGOS_SPACEMIT_HOST_TEST_DEVICE=ON \
  -DGGML_FLAGOS_ILUVATAR=ON  -DFLAGOS_ILUVATAR_HOST_TEST_DEVICE=ON
cmake --build build-host -j --target \
  ggml-flagos flagos-checks test-backend-ops llama-bench
```

> On macOS, add `-DGGML_METAL=OFF -DGGML_BLAS=OFF` to test the simulated FlagOS devices in
> isolation. To reuse an existing local `llama.cpp` checkout at `b13186` instead of the
> submodule, pass `-DFLAGOS_LLAMA_CPP_DIR=/path/to/llama.cpp`.

Run the core and provider checks via CTest:

```bash
ctest --test-dir build-host -L flagos --output-on-failure
```

Load `libggml-flagos.so` into stock `llama.cpp` via `GGML_BACKEND_PATH` (the backend locates
sibling `libflagos-provider-*.{so,dylib}` plugins automatically beside itself):

```bash
GGML_BACKEND_PATH="$PWD/build-host/bin/libggml-flagos.so" \
  ./build-host/bin/llama-bench --list-devices

GGML_BACKEND_PATH="$PWD/build-host/bin/libggml-flagos.so" \
  ./build-host/bin/test-backend-ops test -b FlagOS:SpacemiT:0 -o ADD
```

---

## Build and run on hardware

### SpacemiT K3 (`riscv64`)

**Requirements:**
- GCC >= 15 with SpacemiT IME2 instructions (`-march=rv64gcv_zfh_zvfh_zba_zicbop_xsmtvdotii`)
- `spine-runtime` (`libspert`, tested against `0.6.3` / `0.7.2`)
- Do not combine `GGML_FLAGOS_SPACEMIT=ON` with `GGML_CPU_RISCV64_SPACEMIT=ON` in the same
  build (both claim K3 TCM resources)

**Build:**

```bash
cmake -S . -B build-spacemit -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_FLAGOS_SPACEMIT=ON -DGGML_FLAGOS_ILUVATAR=OFF \
  -DFLAGOS_SPACEMIT_SPERT_DIR="$HOME/spine-runtime"
cmake --build build-spacemit --target \
  ggml-flagos flagos-provider-spacemit \
  flagos-check-provider flagos-check-target \
  flagos-check-registry flagos-check-core flagos-check-spacemit \
  test-backend-ops llama-bench llama-completion llama-perplexity llama-server
```

**Run:**

```bash
GGML_BACKEND_PATH="$PWD/build-spacemit/bin/libggml-flagos.so" \
  ./build-spacemit/bin/llama-bench --list-devices

GGML_BACKEND_PATH="$PWD/build-spacemit/bin/libggml-flagos.so" \
  ./build-spacemit/bin/test-backend-ops test -b FlagOS:SpacemiT:0

GGML_BACKEND_PATH="$PWD/build-spacemit/bin/libggml-flagos.so" \
  ./build-spacemit/bin/llama-completion -m /path/to/model.gguf -ngl 999 -p "Hello" -n 64
```

**K3 Performance vs. Stock `llama.cpp` CPU Mode (`-t 8`):**

All metrics below are measured on SpacemiT K3 (`FlagOS:SpacemiT:0`, plugin ABI v4, 100% layer offload, `graph splits = 1`) and reported as percentage throughput gains over stock `llama.cpp` (`b13186`) CPU execution (`-t 8`) on the same board:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/spacemit-k3-perf-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/spacemit-k3-perf-light.svg">
    <img alt="SpacemiT K3 Throughput Percentage Gain vs. Stock llama.cpp CPU Mode (-t 8)" src="docs/assets/spacemit-k3-perf-light.svg" width="100%">
  </picture>
</p>

| Model | `pp128` | `pp512 @ d4096` | `tg128` | `tg32 @ d1024` | `tg32 @ d4096` | PPL Δ vs. CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-0.6B-Q4_0` | **+715%** | **+294%** | **+113%** | **+89%** | **+378%** | `-0.06%` |
| `Qwen3-4B-Q4_0` | **+1,111%** | **+477%** | **+123%** | **+126%** | **+454%** | `-0.39%` |
| `Qwen3-4B-Q4_K_M` | **+996%** | **+494%** | **+105%** | **+120%** | **+405%** | `+2.94%` |

**K3 End-to-End `llama-server` Serving (`c = 1`, `FlagOS:SpacemiT:0`):**

Measured on SpacemiT K3 (`FlagOS:SpacemiT:0`, plugin ABI v4, `-t 8 -np 1 -c 8704 --cache-ram 0`, 100% layer offload, `graph splits = 1`, `repeats = 3`) via `spacemit_ttft.py` (`grid` `239/239` PASS, `decode` `9/9` PASS). All three models are measured on `llama.cpp` `b13186` (`d3178706c`; `Qwen3.6-35B-A3B-UD-Q4_K_M` uses `Q5_K` `i8i5`). `pp` rates are computed from `grid` (`d = 0`) server `prompt_ms p50`; `tg128` and decode latencies are from `decode` (`tail = 4`, `n_predict = 128`, `cache_prompt = True`, `ignore_eos = True`). Full per-depth latency tables are in [`TESTING.md`](TESTING.md#32-spacemit-k3-端到端-llama-server-服务评测):

| Model | `llama.cpp` | `pp128` | `pp512` | `pp2048` | `pp4095` | `tg128 (d0)` | `tg128 @ d1024` | `tg128 @ d4096` | KV Buffer | Peak SoC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B-Q4_0` | `b13186` | **253.1 t/s** | **268.1 t/s** | **176.7 t/s** | **119.4 t/s** | **11.52 t/s** | **9.89 t/s** | **7.82 t/s** | `1,224.0 MiB` | `60.0 °C` |
| `Qwen3.6-35B-A3B-Q4_0` | `b13186` | **87.1 t/s** | **120.2 t/s** | **121.6 t/s** | **117.9 t/s** | **10.59 t/s** | **10.42 t/s** | **10.09 t/s** | `170.0 MiB` | `58.0 °C` |
| `Qwen3.6-35B-A3B-UD-Q4_K_M` | `b13186` | **59.2 t/s** | **73.1 t/s** | **74.1 t/s** | **72.8 t/s** | **8.45 t/s** | **8.37 t/s** | **8.15 t/s** | `170.0 MiB` | `57.0 °C` |

| Model | `TPOT p50 (d0 / d1k / d4k)` | `ITL p50 / p95 / p99 @ d4k` | `E2E p50 (d0 / d1k / d4k)` | `TTFT p50 (d4k t=38 / d8k t=110)` |
| --- | ---: | ---: | ---: | ---: |
| `Qwen3-4B-Q4_0` | `86.79 / 101.07 / 127.93 ms` | `127.7 / 132.6 / 133.8 ms` | `11.14 / 12.99 / 16.51 s` | `824.4 / 3,005.5 ms` |
| `Qwen3.6-35B-A3B-Q4_0` | `94.39 / 95.97 / 99.15 ms` | `97.8 / 102.6 / 105.2 ms` | `12.18 / 12.43 / 12.85 s` | `950.1 / 1,816.0 ms` |
| `Qwen3.6-35B-A3B-UD-Q4_K_M` | `118.29 / 119.53 / 122.66 ms` | `121.5 / 126.3 / 130.1 ms` | `15.26 / 15.46 / 15.89 s` | `1,130.7 / 2,433.0 ms` |

- **Plugin ABI v4:** Whole-graph single-launch execution with intra-step `tile->sync()`, `n_tiles`-aware workspace sizing, and plugin-registered `PRIMARY_OP` dispatch so new kernels and weight layouts (`BF16` IME2, lossless 3-D `q4_k_native_32x256`, `Q4_K`, `Q5_K`, compact `Q6_K` LM-head, direct FP16, chunk-32 IME2 `GATED_DELTA_NET`, `D=256` pipelined FlashAttention, and Qwen4 sparse attention / `LIGHTNING_INDEXER` / `TOP_K` / `DSV4_HC_*`) live strictly inside `providers/spacemit/plugin/` with zero `core/` changes.
- **Broad model offload (`llama.cpp` `b13186`):** All three dense models above pass full acceptance (`graph splits = 1`), alongside Hybrid GDN (`Qwen3.5`), 35B MoE (`Qwen3.6-35B-A3B-Q4_0` `11/11` PASS, `pp128 +512%` / `tg32 +110%` vs. CPU `-t 8`, KLD `0.0065`; `Qwen3.6-35B-A3B-UD-Q4_K_M` `11/11` PASS, `pp128 +517%` / `tg32 +131%` vs. CPU `-t 8`, KLD `0.0117`), and **Qwen4-35B-A3B** (`qwen4exp`, `--load-mode mmap --lazy-mode on -fit off` on 32 GB K3: `Q4_0` `11/11` PASS, `pp128 +688%` / `tg32 +117%` vs. CPU `-t 8`, PPL `-0.57%`, KLD `0.0399`; `Q4_K_M` `11/11` PASS, `pp128 +747%` / `tg32 +105%` vs. CPU `-t 8`, PPL `-1.04%`, KLD `0.0239`). Full Qwen4 and cross-model regression logs are in [`docs/spacemit-qwen4-results.md`](docs/spacemit-qwen4-results.md).

> For our empirical evaluation comparing FlagGems AOT (`spine-triton`) against native RVV 1.0 + IME2 kernels on K3 (and why native RVV/IME2 remains the default for this release), see [`docs/spacemit-flaggems-aot-investigation.md`](docs/spacemit-flaggems-aot-investigation.md).

### Iluvatar BI-V150 (`ivcore11`)

**Requirements:**
- Iluvatar CoreX SDK (default `/usr/local/corex`, tested against `4.5.0`; override with
  `-DFLAGOS_ILUVATAR_COREX_DIR=/path/to/corex`) — the plugin links only `libcuda.so` (zero `libcublas`, zero `libcudart`)
- [FlagTree](https://github.com/flagos-ai/FlagTree) + [FlagGems](https://github.com/flagos-ai/FlagGems) (`_iluvatar` backend; optionally `FlagGems-vllm` `release/mr100-w4a16-r2` for `GATED_DELTA_NET` and MoE routing) + PyTorch in a Python environment on the
  CoreX host (matching the [FlagOS `iluvatar-corex4.5.0` runtime](https://flagos-ai.github.io/release-info/runtime/iluvatar-corex4.5.0/): `torch==2.10.0+corex.4.5.0`, `flag_gems==5.4.0`, `flagtree==0.7.1a1+iluvatar3.6` / `triton==3.6.0`, or upstream `FlagGems` `master`) to compile & autotune the offline AOT `.cubin` kernel bundle via `triton.compile`

**1. Compile & autotune the FlagGems (`_iluvatar`) AOT kernel bundle:**

```bash
# On FlagOS CoreX 4.5.0 containers with the pinned runtime venv:
unset PYTHONPATH && source /opt/flagos-venv/bin/activate && export PYTHONPATH=/opt/flagtree

python ggml-flagos/providers/iluvatar/tools/compile_kernels.py \
  --autotune-mode offline \
  --out-dir "$HOME/flagos-iluvatar-kernels" --verify
```

Pass `--flaggems-src /path/to/FlagGems` if compiling from a local FlagGems source checkout rather than the installed package, `--flaggems-ext-src /path/to/FlagGems-vllm` to also compile extension kernels (`GATED_DELTA_NET` and MoE `moe_align_block_size`), `--no-runtime-dim-shim` to disable the trial runtime-dim AST adapter for dynamic non-tile dims, `--autotune-mode multi-config --autotune-top-k 3` to emit top-K `.cubin` candidates per shape bucket for runtime `cuEvent` tie-breaking (`GGML_FLAGOS_AUTOTUNE=on`), or `--filter-id <prefix1,prefix2> --update-bundle` to incrementally rebuild selected kernel families in an existing bundle. This writes `$HOME/flagos-iluvatar-kernels/iluvatar/ivcore11/manifest.json` (`schema_version: 2`) and the verified SHA-256 `.cubin` artifacts (base FlagGems `5.4.0` offline: `236` kernels; historical offline single-config with `FlagGems-vllm` + `providers/iluvatar/tools/kernels/`: `342` kernels; current measured `multi-config top-k=3` bundle on `flag_gems==5.3.5` + `FlagGems-vllm` + `providers/iluvatar/tools/kernels/`: `2,812` kernels).

**2. Build `ggml-flagos` with the Iluvatar provider:**

```bash
cmake -S . -B build-iluvatar -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=OFF -DGGML_NATIVE=OFF \
  -DGGML_FLAGOS_SPACEMIT=OFF -DGGML_FLAGOS_ILUVATAR=ON
cmake --build build-iluvatar --target \
  ggml-flagos flagos-provider-iluvatar \
  flagos-check-provider flagos-check-target \
  flagos-check-registry flagos-check-core flagos-check-iluvatar \
  test-backend-ops llama-bench llama-completion llama-perplexity llama-server
```

**3. Run:**

Point `GGML_FLAGOS_KERNEL_DIR` to the compiled bundle root (or place the bundle at
`<prefix>/share/ggml/flagos/iluvatar/ivcore11/` for automatic discovery relative to the
installed plugin):

```bash
export GGML_BACKEND_PATH="$PWD/build-iluvatar/bin/libggml-flagos.so"
export GGML_FLAGOS_KERNEL_DIR="$HOME/flagos-iluvatar-kernels"

./build-iluvatar/bin/llama-bench --list-devices
./build-iluvatar/bin/test-backend-ops test -b FlagOS:Iluvatar:0
./build-iluvatar/bin/llama-completion -m /path/to/model.gguf -ngl 999 -p "Hello" -n 64
```

**BI-V150 End-to-End `llama-server` Serving (`FlagOS:Iluvatar:0`, `2,812` AOT kernels):**

Measured on Iluvatar BI-V150 (`ivcore11`, CoreX 4.5.0, `llama.cpp` `b13186`, `flag_gems==5.3.5`, zero `libcublas`, `-ngl 999 -fa on -ub 1024 --cache-ram 0 --no-cache-prompt --override-kv qwen3.context_length=int:40960`, `g = 1024`, `24/24` cold-start runs PASS, `37/37` layers offloaded, `graph splits = [2]`). Full 24-row tables are in [`docs/iluvatar-mentor-w4a16-exp-20261215.md`](docs/iluvatar-mentor-w4a16-exp-20261215.md) and [`TESTING.md`](TESTING.md#41-iluvatar-bi-v150-长上下文-llama-server-服务评测2812-多配置-aot-算子包):

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/iluvatar-biv150-perf-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/iluvatar-biv150-perf-light.svg">
    <img alt="Iluvatar BI-V150 End-to-End llama-server Prefill and Decode Throughput" src="docs/assets/iluvatar-biv150-perf-light.svg" width="100%">
  </picture>
</p>

| Model | `c` | `TTFT p50 (p=1k / 4k / 32k)` | `TPOT p50 (p=1k / 4k / 32k)` | `Per-Req (p=1k / 32k)` | `Total Out (p=1k / 32k)` | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B-Q4_0-pure` | `1` | `323.0 / 845.6 / 13,947.2 ms` | `12.78 / 14.49 / 31.58 ms` | **78.23 / 31.67 t/s** | **76.34 / 22.13 t/s** | `7,474 MiB` |
| `Qwen3-4B-Q4_0-pure` | `2` | `512.7 / 1,614.2 / 13,316.8 ms` | `19.42 / 22.85 / 55.29 ms` | **51.49 / 14.64 t/s** | **100.43 / 24.44 t/s** | `12,262 MiB` |
| `Qwen3-4B-f16` | `1` | `180.8 / 885.1 / 12,176.2 ms` | `20.77 / 22.48 / 39.63 ms` | **48.14 / 25.24 t/s** | **47.77 / 19.42 t/s** | `12,972 MiB` |
| `Qwen3-4B-f16` | `2` | `701.3 / 1,046.5 / 12,479.5 ms` | `24.87 / 28.39 / 60.78 ms` | **40.20 / 13.77 t/s** | **78.30 / 23.41 t/s** | `17,760 MiB` |

---

## Supported today

### Hardware providers

| Provider | Device name | Execution stack | `MUL_MAT` weight types | Validated model classes |
| --- | --- | --- | --- | --- |
| **SpacemiT K3** (A100 AI cores) | `FlagOS:SpacemiT:0` | `spine-runtime` (`libspert`) + RVV 1.0 / IME2 (INT8/INT4/INT5 + FP16 dense `Q4_0`/`Q4_1`/`Q4_K` + lossless `BF16` & 3-D `q4_k_native_32x256` + compact `Q6_K` LM-head, ABI v4) | `Q4_0`, `Q4_1`, `Q4_K`, `Q5_0`, `Q5_K`, `Q8_0`, `Q6_K`, `BF16`, `F32` (plus 3-D expert `MUL_MAT_ID` for MoE) | Dense `Q4_0` / `Q4_K_M` (Llama / Qwen3), Hybrid GDN (Qwen3.5), MoE (`Qwen3.6-35B-A3B`), QSA + Hybrid GDN + MoE (`Qwen4-35B-A3B` `Q4_0` / `Q4_K_M`; MTP replay functional at `splits = 1`) |
| **Iluvatar BI-V150** (`ivcore11`) | `FlagOS:Iluvatar:0` | CoreX Driver API (`libcuda.so` only) + FlagGems (`_iluvatar`), `FlagGems-vllm` & `tools/kernels/` AOT `.cubin` (`triton.compile` + CoreX SME + autotune) + CoreX graph capture | `F32`, `F16`, `BF16` (`linear_kernel` with CoreX SME, `mv_ws` small-M GEMV, `mv_kernel`, `bmm_kernel`), plus `Q4_0` (W4A16 decode & 2-step dequant+linear prefill) & `Q8_0` (W8A16) via load-time lossless repacking (and 3-D expert `MUL_MAT_ID` for MoE) | Dense FP16 (`Qwen3-0.6B/4B-F16`), Dense `Q4_0`/`Q8_0` (`Qwen3-0.6B/4B-Q4_0`, `Qwen3-0.6B-Q8_0`), MoE `Q4_0` (`OLMoE-1B-7B-Q4_0`), Hybrid GDN (`Qwen3.5-0.8B-Q8_0`) |

> **SpacemiT K3 load-time weight conversion behavior:** `Q4_0`, `Q5_0`, `Q8_0`, and `BF16` (`bf16_32x8` with static-scale panel trailer) repack losslessly. `Q4_1` is lossless in `q4_1_min_32x256` (3-D experts and 2-D weights with `K % 256 == 0` unless `FLAGOS_SPACEMIT_DENSE_Q4_1=q8`) and lossy (`Q8_0` requantization) otherwise. `Q4_K` defaults to lossless `q4_k_native_32x256` (`4736 B` per `32x256` tile) for 3-D `MUL_MAT_ID` experts (`FLAGOS_SPACEMIT_Q4_K_LAYOUT=native`, opt-out `=q41`), and uses lossy `Q41Block<32, 32, 2>` for 2-D dense `Q4_K`; `Q5_K` uses lossy integer zero-point conversion (`nrow_block_q5_1<32>`). `Q6_K` uses lossless `q6_k_compact_32x256` for LM-head / `N >= 32768` weights under default `FLAGOS_SPACEMIT_Q6_COMPACT=auto` (or all 2-D `Q6_K` under `=all`), and lossy `Q8_0` requantization otherwise. `F32` MoE router weights (`*ffn_gate_inp*.weight`) are quantized to `Q8_0` by default (lossy; set `FLAGOS_SPACEMIT_ROUTER=f32` to keep plain `F32`).

### Operator coverage

| Category | SpacemiT K3 (`FlagOS:SpacemiT:0`, 40 ops) | Iluvatar BI-V150 (`FlagOS:Iluvatar:0`, FlagGems `_iluvatar`) |
| --- | --- | --- |
| **Elementwise & activations** | `ADD`, `MUL`, `SCALE`, `FILL` (`F32`/`F16`), `CLAMP`, `DIV`, `ABS`, `SQRT`, `SGN`, `SWIGLU`, `SILU`, `SIGMOID`, `SOFTPLUS` | `ADD`, `MUL`, `SCALE`, `FILL`, `CLAMP`, `DIV`, `SWIGLU`, `SILU`, `SIGMOID`, `SOFTPLUS`, `GELU`, `GELU_ERF`, `RELU` |
| **Normalization & softmax** | `RMS_NORM` (+ fused `RMS_NORM+MUL`), `L2_NORM`, `SOFT_MAX`, `SUM_ROWS`, `DSV4_HC_PRE`, `DSV4_HC_POST` | `RMS_NORM`, `NORM` (LayerNorm), `L2_NORM`, `SOFT_MAX`, `SUM_ROWS` |
| **Positional & attention** | `ROPE`, `FLASH_ATTN_EXT` (`F16` K/V, head dim up to 256, IME2 `vfwmadot` tiled prefill, `D=256` KV prepack & pipelined decode, QSA `kv_rows`), `LIGHTNING_INDEXER` (head-folded IME2), `TOP_K`, `TOP_K_MASK`, `ggml_internal_top_k_rows` | `ROPE` (`NORMAL`, `NEOX`, `MROPE`, `IMROPE`), `FLASH_ATTN_EXT` (`F16`/`F32` K/V `d=64, 128, 256`; `BF16` K/V `d=64, 128`; scheduled CoreX-SME prefill v2 + GQA-grouped masked Split-KV decode) |
| **Recurrent / state-space** | `SSM_CONV`, `CONV_2D_DW`, `GATED_DELTA_NET` (chunk-32 IME2 `c_qk` prefill, delayed-update RVV, 10-input replay for MTP/rollback) | `SSM_CONV`, `GATED_DELTA_NET` (via FlagGems `_iluvatar` + `FlagGems-vllm`) |
| **Projections & MoE** | `MUL_MAT`, `MUL_MAT_ID`, `MUL_MAT_HADAMARD`, `ARGSORT` | `MUL_MAT` (`F32`/`F16`/`BF16` + W4A16 `Q4_0` / W8A16 `Q8_0`), `MUL_MAT_ID` (dense + W4A16/W8A16 MoE), `ARGSORT` |
| **Tensor & indexing** | `GET_ROWS` (`F32`/`F16`/`BF16`/quantized incl. `IQ4_NL`), `SET_ROWS`, `CPY`, `CONT` (`F32`/`F16`/`BF16`/`I32`/`I16`), `DUP`, `CONCAT` (dim `0`/`1`), `REPEAT`, `PAD` | `GET_ROWS`, `SET_ROWS`, `CPY`, `CONT`, `DUP`, `CONCAT` (native or `_copy_kernel` fallback) |

Unsupported ops automatically fall back to `ggml-cpu` via `ggml_backend_sched`.

---

## Runtime configuration

### Core switches (`libggml-flagos.so`)

| Variable | Values | Effect |
| --- | --- | --- |
| `GGML_BACKEND_PATH` | `/path/to/libggml-flagos.so` | Tells stock `llama.cpp` to dynamically load the FlagOS backend. |
| `GGML_FLAGOS_PROVIDER_PATH` | `/path/to/libflagos-provider-*.{so,dylib}` | Global plugin path override (no fallback; per-provider overrides below take precedence). |
| `GGML_FLAGOS_DISABLE_OPS` | `OP1[,OP2,...]` | Refuse named ggml ops (e.g. `FLASH_ATTN_EXT`) so the scheduler leaves them on CPU. |
| `GGML_FLAGOS_PLAN` | `uid-trust` (default) \| `none` | Control 1-slot compiled graph plan caching (deprecated fallback: `FLAGOS_SPACEMIT_PLAN`, warns once). |
| `GGML_FLAGOS_STATS` | `<path>` \| `-` \| `1` | Emit lightweight per-graph JSON execution counters at process exit (including `graph_captures` and `graph_replays`; does not disable CoreX graph capture). |
| `GGML_FLAGOS_OP_STATS` | `<path>` \| `-` \| `1` | Emit per-op JSON execution counters at exit (enables per-step GPU `cuEvent` timing on Iluvatar, which disables CoreX graph capture). |
| `GGML_FLAGOS_KERNEL_VARIANTS` | `0` | Force portable scalar reference kernels on SpacemiT K3 (to isolate kernel vs. tiling issues). |
| `GGML_FLAGOS_TRACE_LAUNCH` | `1` | Log each dispatched step and launch status. |
| `GGML_FLAGOS_SYNC_LAUNCH` | `1` | Execute and synchronize one step per launch (for isolation/debugging). |

### Provider switches

| Variable | Provider | Effect |
| --- | --- | --- |
| `FLAGOS_SPACEMIT_DISABLE` | SpacemiT | Set to `1` to disable the SpacemiT provider at probe time. |
| `GGML_FLAGOS_SPACEMIT_PROVIDER_PATH` | SpacemiT | Override the SpacemiT plugin `.so`/`.dylib` path directly (takes precedence over `GGML_FLAGOS_PROVIDER_PATH`). |
| `FLAGOS_SPACEMIT_DENSE_Q4_0` | SpacemiT | Dense `Q4_0` route: `f16` (default, FP16 prefill from 16 rows), `f16:<rows>` (`1..4096`), or `int8`. |
| `FLAGOS_SPACEMIT_DENSE_Q4_1` | SpacemiT | Dense `Q4_1` (`K % 256 == 0`) layout/route: `f16` (default, lossless `q4_1_min_32x256` with FP16 from 16 rows), `f16:<rows>`, `int8`, or `q8` (legacy `q4_1_q8_0_32x32`). |
| `FLAGOS_SPACEMIT_DENSE_Q4_K` | SpacemiT | 2-D `Q4_K` execution route (`Q41Block<32, 32, 2>`): `f16` (default, FP16 prefill from 16 rows), `f16:<rows>`, `int8`, or `off` (setting `off` also moves 3-D `Q4_K` experts to CPU). |
| `FLAGOS_SPACEMIT_Q4_K_LAYOUT` | SpacemiT | 3-D `Q4_K` MoE expert layout: `native` (default, lossless `q4_k_native_32x256`) or `q41` (legacy lossy `Q41Block<32, 32, 2>`). |
| `FLAGOS_SPACEMIT_EXPERT_Q4_0` | SpacemiT | 3-D `Q4_0` MoE expert layout/route: `m8` (default, signed `q4_0s_32x256`) or `plain` (`q4_0_32x256`). |
| `FLAGOS_SPACEMIT_ROUTER` | SpacemiT | `F32` MoE router weight layout: `q8` (default, quantized to `Q8_0` at load) or `f32` (plain `F32`). |
| `FLAGOS_SPACEMIT_Q6_COMPACT` | SpacemiT | Lossless compact `Q6_K` LM-head layout: `auto` (default, `N >= 32768` or output/embedding weights), `all`, or `off`. |
| `FLAGOS_SPACEMIT_BF16` | SpacemiT | 2-D `BF16` matmul route (`bf16_32x8`): `ime2` (default, `vfwmadot` IME2 prefill + RVV decode) or `rvv`. |
| `FLAGOS_SPACEMIT_GDN_CHUNK` | SpacemiT | `GATED_DELTA_NET` prefill chunk-32 IME2 mode: `c_qk` (default, `2^11` scaled Q/K residual), `c_s`, `d_qks`, or `off` (RVV delayed-update). |
| `FLAGOS_SPACEMIT_INDEXER` | SpacemiT | `LIGHTNING_INDEXER` route: `ime2` (default, head-folded IME2) or `rvv`. |
| `FLAGOS_SPACEMIT_QSA_KV_ROWS` | SpacemiT | `FLASH_ATTN_EXT` `kv_rows` policy: `qsa` (default, QSA custom `kv_rows` only; preserves dense unified-KV `llama-server` parity), `supported`, `all`, or `off`. |
| `FLAGOS_SPACEMIT_F16_ROUTE` | SpacemiT | Dense FP16 matmul route: `auto` (default, 1-step direct FP32 for `K < 2048`), `pairs`, `plain`, or `direct`. |
| `FLAGOS_SPACEMIT_RMS_NORM_MUL` | SpacemiT | Fused `RMS_NORM+MUL` pass: `on` (default) or `off`. |
| `FLAGOS_ILUVATAR_DISABLE` | Iluvatar | Set to `1` to disable the Iluvatar provider at probe time. |
| `GGML_FLAGOS_ILUVATAR_PROVIDER_PATH` | Iluvatar | Override the Iluvatar plugin `.so`/`.dylib` path directly (takes precedence over `GGML_FLAGOS_PROVIDER_PATH`). |
| `GGML_FLAGOS_KERNEL_DIR` | Iluvatar | Directory containing `manifest.json` (`schema_version: 2`, directly or under `iluvatar/<arch>/`). |
| `GGML_FLAGOS_AUTOTUNE` | Iluvatar | Runtime `cuEvent` multi-config autotuner: `auto` (default), `on`, or `off`. |
| `GGML_FLAGOS_AUTOTUNE_CACHE` | Iluvatar | Optional file path to load/save runtime autotuner winners across runs. |
| `GGML_FLAGOS_GRAPH_CAPTURE` | Iluvatar | CoreX graph capture mode: `auto` (default, hit-gated), `on`, or `off`. |
| `FLAGOS_ILUVATAR_REPACK` | Iluvatar | Set to `0`/`off`/`false` to disable load-time `Q4_0`/`Q8_0` split weight repacking (falls back to CPU for quantized weights). |
| `FLAGOS_ILUVATAR_W4_WORDS_V2` | Iluvatar | FP16-VALU dense `Q4_0` decode GEMV (`M <= FLAGOS_ILUVATAR_W4_WORDS_MAX_M`, default `4`): `1` (default) or `0`. |
| `FLAGOS_ILUVATAR_Q4_DEQUANT_PREFILL` | Iluvatar | 2-step `dequant_q4_0_f16` + `linear_f16` prefill (`M >= FLAGOS_ILUVATAR_Q4_DEQUANT_MIN_M`, default `5`): `1` (default) or `0`. |
| `FLAGOS_ILUVATAR_MV_WS` | Iluvatar | Warp-specialized small-`M` (`M = 1, 2`) FP16/BF16 GEMV: `1` (default) or `0`. |
| `FLAGOS_ILUVATAR_ATTN_GQA` | Iluvatar | GQA-grouped masked Split-KV decode FlashAttention (`FLAGOS_ILUVATAR_ATTN_SPLITK_FORCE` overrides split count): `1` (default) or `0`. |
| `FLAGOS_ILUVATAR_ATTN_SPLITK_MAX_Q` | Iluvatar | Max query length routed to Split-KV decode FlashAttention: integer `1..65536` (default `8`), or `0`/`off` to disable Split-KV decode. |
| `FLAGOS_ILUVATAR_ATTN_PREFILL_CUSTOM` | Iluvatar | Custom Triton prefill FlashAttention: `1` (default) or `0`/`off` (falls back to FlagGems `_attn_fwd`). |
| `FLAGOS_ILUVATAR_ATTN_PREFILL_V2` | Iluvatar | Scheduled `dirKT` CoreX-SME prefill FlashAttention v2: `1` (default) or `0`. |
| `FLAGOS_ILUVATAR_CONTIG_ELEMWISE` | Iluvatar | Contiguous 1D flat / row-broadcast fast paths for `CPY`, `MUL`, `ADD`, and `SWIGLU`: `1` (default) or `0`. |
| `FLAGOS_ILUVATAR_PLAN_CACHE_REUSE` | Iluvatar | Reuse `F32 -> F16` activation casts and `KQ_mask` prefill schedules across a compiled graph plan: `1` (default) or `0`. |

---

## Validation harnesses

Both providers ship zero-dependency (Python stdlib) acceptance scripts for on-hardware
verification, checking link/symbol hygiene, unit tests, `test-backend-ops`, CPU
perplexity/KLD parity, `llama-server` multi-slot parity, and `llama-bench` throughput.
[TESTING.md](TESTING.md) inventories what each test layer — host CI, K3 quick CI, and
the per-provider acceptance suites — actually runs:

```bash
# SpacemiT K3 acceptance, TTFT grid & single-stream decode latency suites
python3 ggml-flagos/providers/spacemit/tools/spacemit_check.py \
  --build-dir build-spacemit --model /path/to/model.gguf --ppl-text /path/to/ppl.txt

python3 ggml-flagos/providers/spacemit/tools/spacemit_ttft.py \
  --build-dir build-spacemit --model /path/to/model.gguf --cases grid,decode --repeats 3

# Iluvatar BI-V150 acceptance suite (supports --model, --model-q4, --model-q8, --model-moe, --model-qwen35)
python3 ggml-flagos/providers/iluvatar/tools/iluvatar_check.py \
  --build-dir build-iluvatar --kernel-dir "$HOME/flagos-iluvatar-kernels" \
  --model /path/to/model.gguf --ppl-text /path/to/wikitext-2.raw
```

---

## Install

To install only `libggml-flagos.so`, enabled `libflagos-provider-*.{so,dylib}` plugins
(placed side by side), and the FlagOS public headers:

```bash
cmake --install build-spacemit/ggml-flagos --prefix /path/to/prefix
```

For Iluvatar, placing the compiled AOT kernel bundle under
`/path/to/prefix/share/ggml/flagos/iluvatar/<arch>/` lets the installed plugin locate
`manifest.json` automatically without setting `GGML_FLAGOS_KERNEL_DIR`.

To install `llama.cpp` and `ggml-flagos` together, build all targets first (or configure with
`-DLLAMA_TESTS_INSTALL=OFF`) and run:

```bash
cmake --install build-spacemit --prefix /path/to/prefix
```

---

## Repository layout

| Directory | Contents |
| --- | --- |
| [`CMakeLists.txt`](CMakeLists.txt) | Out-of-tree superbuild integrating the `llama.cpp/` submodule and `ggml-flagos/` |
| [`ggml-flagos/`](ggml-flagos/) | Public FlagOS registry, provider/target descriptors, and shared unit tests |
| [`ggml-flagos/core/`](ggml-flagos/core/) | Provider-neutral L0 runtime layer (backend vtables, plan cache, diagnostics, `dlopen` loader) — see [`core/README.md`](ggml-flagos/core/README.md) |
| [`ggml-flagos/providers/spacemit/`](ggml-flagos/providers/spacemit/) | SpacemiT K3 thin adapter, `spine-runtime` + RVV/IME2 plugin (ABI v4), unit checks, and K3 acceptance/TTFT/op-bench tools |
| [`ggml-flagos/providers/iluvatar/`](ggml-flagos/providers/iluvatar/) | Iluvatar BI-V150 thin adapter, CoreX Driver (`libcuda`) plugin, FlagGems AOT kernel compiler (`triton.compile` + autotune), `PROT_NONE` mock driver, and acceptance harness |
| [`ggml-flagos/tests/`](ggml-flagos/tests/) | Provider-neutral tests (`flagos-check-{provider,target,registry,core}`) |
| `llama.cpp/` | Unmodified upstream `llama.cpp` git submodule pinned to release tag `b13186` |

---

## Community

- **Issues:** <https://github.com/flagos-ai/ggml-flagos/issues> — bug reports, new provider
  proposals, and build/test questions. Include the CMake configure command, target hardware,
  and full `GGML_FLAGOS_TRACE_LAUNCH=1` or test log when reporting a failure.
- **Contributing:** [`CONTRIBUTING.md`](CONTRIBUTING.md) — build/test workflow, ABI and
  link-hygiene invariants, bumping `llama.cpp`, and adding a new provider.
- **FlagOS Ecosystem:** [FlagOS on GitHub](https://github.com/flagos-ai) ·
  [FlagTree](https://github.com/flagos-ai/FlagTree) ·
  [FlagMega](https://github.com/flagos-ai/FlagMega)

## License

Apache License 2.0. See [`LICENSE`](LICENSE).

Ported SpacemiT / ggml kernel routines under `ggml-flagos/providers/spacemit/plugin/` follow
upstream [`llama.cpp`](https://github.com/ggml-org/llama.cpp)'s MIT License (see
[`licenses/LICENSE-llama.cpp`](licenses/LICENSE-llama.cpp)).
