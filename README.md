<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0"></a>
  <a href="https://github.com/ggml-org/llama.cpp/releases/tag/v1.2.0"><img src="https://img.shields.io/badge/llama.cpp-v1.2.0-4B5563" alt="llama.cpp v1.2.0"></a>
  <a href="#supported-today"><img src="https://img.shields.io/badge/providers-SpacemiT%20K3%20%7C%20Iluvatar%20BI--V150-0E7490" alt="Providers: SpacemiT K3 | Iluvatar BI-V150"></a>
  <a href="https://github.com/flagos-ai"><img src="https://img.shields.io/badge/ecosystem-FlagOS-1F2937" alt="FlagOS Ecosystem"></a>
</p>

<h1 align="center">ggml-fl</h1>

<p align="center"><b>English</b> · <a href="README_cn.md">简体中文</a></p>

<p align="center"><b>Hardware acceleration for llama.cpp in the FlagOS ecosystem</b></p>

ggml-fl lets you run GGUF models on hardware supported by [FlagOS](https://github.com/flagos-ai) using the standard [llama.cpp](https://github.com/ggml-org/llama.cpp) tools. Generate text locally with `llama-completion`, serve requests with `llama-server`, or measure throughput with `llama-bench`.

The same application can use different hardware through ggml, the tensor library behind llama.cpp. ggml-fl implements ggml’s backend interface and loads at runtime. Hardware developers can add and optimize kernels without modifying upstream llama.cpp.

> **Current version** · This project pins llama.cpp **v1.2.0** (`b13368`).
>
> **FlagOS 2.3 acceptance** · Cloud SpacemiT K3 passed hardware acceptance with llama.cpp `b13186`. The Iluvatar CoreX provider for BI-V150 remains a work in progress (WIP). This round used a mock CoreX driver on the host. The BI-V150 hardware measurements below come from earlier tests.

- [How it works](#how-it-works) · [Backend architecture](#backend-architecture)
- [See it work](#see-it-work) · [SpacemiT K3](#spacemit-k3-riscv64) · [Iluvatar BI-V150](#iluvatar-bi-v150-ivcore11)
- [Supported today](#supported-today) · [Runtime configuration](#runtime-configuration)
- [Testing guide](TESTING.md) · [Validation harnesses](#validation-harnesses) · [Install](#install)
- [Repository layout](#repository-layout) · [Community & License](#community)

---

## How it works

When you send a chat message, the model processes the prompt (prefill) and then generates one token at a time (decode). Both stages follow the same path.

1. **llama.cpp builds a computation graph.** It uses ggml to describe operations such as matrix multiplication and attention, along with the tensors each operation needs.
2. **ggml schedules the work.** The scheduler splits the graph across available backends, including ggml-fl and the CPU, based on device configuration, tensor placement and operator support.
3. **ggml-fl executes its part of the graph.** A hardware adapter selects kernels and prepares an execution plan. The provider plugin submits the work to the device. llama.cpp uses the results to select the next token.

## Backend architecture

ggml-fl is an out-of-tree backend that builds against unmodified llama.cpp. Set `GGML_BACKEND_PATH` to `libggml-fl.so` to load the backend from a stock llama.cpp executable. By default, the backend looks for provider plugins in the same directory.

| Component | Responsibility |
| --- | --- |
| Shared runtime core (L0) | Registers devices, manages buffers, caches execution plans and collects diagnostics. |
| Hardware adapter | Reports operator support to ggml and translates each graph split into execution steps for the device. |
| Provider plugin | The backend loads each plugin with `dlopen` and calls it through a versioned C11 interface. Only the corresponding `libflagos-provider-<vendor>.so` links the vendor SDK, keeping the shared backend independent of vendor libraries. |

**SpacemiT K3** runs RVV 1.0 and IME2 kernels on A100 AI cores through SPERT. By default, the plugin (ABI v4) submits each graph split in one launch.

**Iluvatar BI-V150** uses CoreX to run kernels compiled ahead of time with [FlagTree](https://github.com/flagos-ai/FlagTree), with support for autotuning and CoreX graph capture. Kernel sources include [FlagGems](https://github.com/flagos-ai/FlagGems), optional FlagGems-vllm kernels and local Triton implementations.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg">
    <img alt="ggml-fl Architecture: Stock llama.cpp, Shared L0 Core, C11 dlopen ABI Boundary, and Isolated Vendor Plugins" src="docs/assets/architecture-light.svg" width="100%">
  </picture>
</p>

The [core architecture guide](ggml-fl/core/README.md) explains how the runtime handles device memory, tensor views, synchronization and resource cleanup.

---

## See it work

You can test both providers on Linux or macOS without accelerator hardware. The K3 simulator and mock CoreX driver let you check device discovery and operator dispatch. Use real hardware for performance measurements.

```bash
git clone --recurse-submodules https://github.com/flagos-ai/ggml-fl.git
cd ggml-fl

cmake -S . -B build-host -DCMAKE_BUILD_TYPE=Release \
  -DGGML_FLAGOS_SPACEMIT=ON  -DFLAGOS_SPACEMIT_HOST_TEST_DEVICE=ON \
  -DGGML_FLAGOS_ILUVATAR=ON  -DFLAGOS_ILUVATAR_HOST_TEST_DEVICE=ON
cmake --build build-host -j --target \
  ggml-fl flagos-checks test-backend-ops llama-bench
```

> On macOS, add `-DGGML_METAL=OFF -DGGML_BLAS=OFF` to test the simulated FlagOS devices in
> isolation. To reuse an existing local `llama.cpp` checkout at `v1.2.0` instead of the
> submodule, pass `-DFLAGOS_LLAMA_CPP_DIR=/path/to/llama.cpp`.

Run the core, provider and SpacemiT executor checks (host and mock SPERT) via CTest.

```bash
(cd build-host && ctest -L flagos --no-tests=error --output-on-failure)
```

Load `libggml-fl.so` into stock `llama.cpp` via `GGML_BACKEND_PATH` (the backend locates
sibling `libflagos-provider-*.{so,dylib}` plugins automatically beside itself):

```bash
GGML_BACKEND_PATH="$PWD/build-host/bin/libggml-fl.so" \
  ./build-host/bin/llama-bench --list-devices

GGML_BACKEND_PATH="$PWD/build-host/bin/libggml-fl.so" \
  ./build-host/bin/test-backend-ops test -b FlagOS:SpacemiT:0 -o ADD
```

---

## Build and run on hardware

### SpacemiT K3 (`riscv64`)

**Requirements:**
- GCC >= 15 with SpacemiT IME2 instructions (`-march=rv64gcv_zfh_zvfh_zba_zicbop_xsmtvdotii`)
- [SpacemiT spine-runtime 0.7.2](https://github.com/spacemit-com/spine-runtime/releases/tag/0.7.2) (`libspert`) for FlagOS 2.3. Earlier tests also used `0.6.3`.
  The example assumes you extracted the Linux riscv64 SDK under `$HOME`. For a system installation, set `FLAGOS_SPACEMIT_SPERT_DIR` to the installation prefix, such as `/usr/local`. See [SDK download and checksum](TESTING.md#2-environment-setup).
- Do not combine `GGML_FLAGOS_SPACEMIT=ON` with `GGML_CPU_RISCV64_SPACEMIT=ON` in the same
  build (both claim K3 TCM resources)

**Build:**

```bash
cmake -S . -B build-spacemit -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_FLAGOS_SPACEMIT=ON -DGGML_FLAGOS_ILUVATAR=OFF \
  -DFLAGOS_SPACEMIT_SPERT_DIR="$HOME/spine-runtime.riscv64.0.7.2"
cmake --build build-spacemit --target \
  ggml-fl flagos-provider-spacemit \
  flagos-checks \
  test-backend-ops llama-bench llama-completion llama-perplexity llama-server
```

**Run:**

```bash
GGML_BACKEND_PATH="$PWD/build-spacemit/bin/libggml-fl.so" \
  ./build-spacemit/bin/llama-bench --list-devices

GGML_BACKEND_PATH="$PWD/build-spacemit/bin/libggml-fl.so" \
  ./build-spacemit/bin/test-backend-ops test -b FlagOS:SpacemiT:0

GGML_BACKEND_PATH="$PWD/build-spacemit/bin/libggml-fl.so" \
  ./build-spacemit/bin/llama-completion -m /path/to/model.gguf -ngl 999 -p "Hello" -n 64
```

**How K3 runs a graph**

The SpacemiT adapter checks each operation and builds a tensor reference index when planning fusions. The ABI v4 plugin normally runs each graph split in one launch. It validates tile counts, refreshes each worker’s scratch memory (TCM) after synchronization and stops tiles together on a kernel failure.

- **Dense prefill.** For eligible `Q8_0` layouts, the plugin selects tile and panel sizes to fit TCM. One step packs activations and runs the eight-row IME2 kernel. Other shapes retain the standard paths.
- **Mixture of experts.** Compatible consecutive gate and up projections share packed activations. By default, K3 losslessly repacks 3-D `Q4_K` expert weights into `q4_k_native_32x256` at load time without requantization. The native kernel can process eight activation rows at once and pair rows in the tail.
- **Routing and attention.** A single descending `ARGSORT` row of 256 scores can use all eight tiles. Ties and NaNs use the scalar sort. Flash Attention can share prepacked K/V for single-stream `D=128` prefill with 32 query heads, 8 KV heads and at least 64 query rows. Single-token decode and `D=256` keep their existing paths.

**FlagOS 2.3 on cloud K3 · 2026-12-22**

At `5e89a45` with SPERT 0.7.2 and `llama.cpp b13186`, the quick suite passed 59/59 checks. The separate model checks passed 60/60 across four models. Both 4B runs checked cache behavior and four-slot functionality, leaving concurrent performance unmeasured. The original model acceptance runs skipped cache and server checks for both 35B variants. The single-slot measurements below were separate.

**Throughput gain over stock `llama.cpp` on the same board’s CPU.** `llama-bench` used eight threads, Flash Attention and an empty context with three repetitions and microbatch 128. PP128 processes 128 prompt tokens. TG32 generates 32 tokens in a separate test. Both sides used `-lm none` for 4B and lazy mmap for 35B.

| GGUF model | PP128 vs CPU | TG32 vs CPU |
| --- | ---: | ---: |
| `Qwen3-4B-Q4_0` | +1,133.83% | +119.62% |
| `Qwen3-4B-Q4_K_M` | +1,174.34% | +114.65% |
| `Qwen3.6-35B-A3B-UD-Q4_K_M` | +674.46% | +119.13% |
| `Qwen_Qwen3.6-35B-A3B-Q4_0` | +599.50% | +143.02% |

**[4B throughput gains over CPU by starting depth](docs/spacemit-k3-benchmarks.md#4b-深度对比).** Each variant passed 6/6 checks in a separate depth run. Each side used microbatch 512 with one sample per cell. Depth d counts tokens already in context. Generation slowed on both sides at greater depth, more sharply on CPU.

| 4B quantization | TG32 d0 | TG32 d1024 | TG32 d4096 | PP512 d4096 |
| --- | ---: | ---: | ---: | ---: |
| Q4_0 | +113.78% | +123.48% | +438.45% | +693.87% |
| Q4_K_M | +115.89% | +116.63% | +411.46% | +749.61% |

**4B `Q4_K_M` quality.** In the four-chunk acceptance run, forced and automatic Flash Attention each triggered a PPL warning (+2.82% vs CPU). Mean batch KLD was 0.040083. Both metrics met the +5% and 0.05 limits. Fast mode skipped single-token KLD.

A separate eight-chunk check covered microbatches of 512 and 1. At 512, PPL on `5e89a45` was +1.62% relative to the CPU’s final PPL (10.4350) and +3.53% relative to the KL tool’s reconstructed reference (10.242750). The acceptance script uses the CPU’s final PPL as its denominator.

**Throughput vs FlagOS `afcde02`.** Nine depth-zero `llama-bench` comparisons covered four variants with lazy mmap. On 4B, `Q4_0` PP512 rose 8.41% and `Q4_K_M` PP128 rose 17.29%. TG32 was effectively flat (+0.27% and −0.08%, respectively). On 35B, PP128 rose 26.07% for `UD-Q4_K_M` and 11.23% for `Q4_0`.

**Process time.** In a separate 35B `Q4_0` probe, time outside the timed PP128 sample averaged 49.7 s on `afcde02` and 57.9 s on `5e89a45`. The cause remains open. See [measurements and reproduction commands](docs/spacemit-k3-benchmarks.md#flagos-23-云端-k3-实测).

**[Single-slot HTTP serving](docs/spacemit-k3-benchmarks.md#单槽位服务实测) · absolute results on `5e89a45`.** Both 4B variants completed the full prompt grid. The first two metrics use 512 fresh tokens, with server prompt time for throughput and client time to first data for TTFT. Decode adds four fresh tokens to each cached depth and generates 128 tokens. Each cell reports the median of three runs.

| 4B quantization | Server PP512 (tokens/s) | Client TTFT (ms) | Client decode d0 / d1024 / d4096 (tokens/s) |
| --- | ---: | ---: | ---: |
| Q4_0 | 281.64 | 1819.43 | 11.68 / 10.01 / 7.91 |
| Q4_K_M | 242.78 | 2110.51 | 10.03 / 8.77 / 7.12 |

With 4096 cached tokens and 110 new tokens, both variants exceeded the tool’s 1 s target for first data (medians of 1304.34 and 1422.77 ms).

Each 35B variant handled just [two short requests](docs/spacemit-k3-benchmarks.md#35b-短请求) at d0 with four fresh tokens and 32 generated tokens. We did not sweep 35B prompt lengths or measure concurrent throughput. [Five supplemental functional checks](docs/spacemit-k3-benchmarks.md#补充功能检查) are separate from model acceptance.

**Historical K3 throughput vs. stock `llama.cpp` CPU (`-t 8`)**

These `b13186` results come from `spacemit_check.py --depth` at `eef0d2c` on K3 (`FlagOS:SpacemiT:0`, ABI v4, full offload, one graph split). Gains compare `llama-bench` throughput with the same board’s CPU. `d` is the initial context depth in tokens. The last column gives the change in perplexity.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/spacemit-k3-perf-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/spacemit-k3-perf-light.svg">
    <img alt="SpacemiT K3 Throughput Percentage Gain vs. Stock llama.cpp CPU Mode (-t 8)" src="docs/assets/spacemit-k3-perf-light.svg" width="100%">
  </picture>
</p>

| Model | `pp128 @ d0` | `pp512 @ d4096` | `tg128 @ d0` | `tg32 @ d1024` | `tg32 @ d4096` | PPL Δ vs. CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-0.6B-Q4_0` | **+715%** | **+294%** | **+113%** | **+89%** | **+378%** | `-0.06%` |
| `Qwen3-4B-Q4_0` | **+1,111%** | **+477%** | **+123%** | **+126%** | **+454%** | `-0.39%` |
| `Qwen3-4B-Q4_K_M` | **+996%** | **+494%** | **+105%** | **+120%** | **+405%** | `+2.94%` |

**Historical K3 `llama-server` serving (`c = 1`, `FlagOS:SpacemiT:0`)**

The `b13186` runs used `spacemit_ttft.py` with `-t 8 -np 1 -c 8704 --cache-ram 0`, full offload, one split and three repeats (`grid` 239/239, `decode` 9/9). Both `Q4_0` rows were measured on 2026-12-18 at `0ba8905`. The `UD-Q4_K_M` row dates to 2026-12-16–17, before native 3-D `Q4_K` and chunk-32 Gated DeltaNet. Prompt rates use median server `prompt_ms` at depth zero. Decode uses a four-token tail, 128 generated tokens, prompt caching and `ignore_eos`. See [per-depth results](docs/spacemit-k3-benchmarks.md#k3-历史单路服务).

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

**Historical model acceptance (`b13186`)**

[Model results](docs/spacemit-qwen4-results.md) distinguish two K3 environments. The percentages below compare PP128 and TG32 with stock CPU (`-t 8`), respectively.

- **Cloud K3** (`34eec88` / `c18c26f`, SPERT 0.6.3). Qwen3.6-35B-A3B passed 11/11 checks for each model. `Q4_0` recorded +512% / +110% and mean KLD 0.0065. `UD-Q4_K_M` recorded +517% / +131% and mean KLD 0.0117.
- **Physical 32 GB K3** (`83e735e`, `--lazy-mmap`). Qwen4-35B-A3B (`qwen4exp`) passed 11/11 checks for each model. `Q4_0` recorded +688% / +117%, PPL −0.57% and mean KLD 0.0399. `Q4_K_M` recorded +747% / +105%, PPL −1.04% and mean KLD 0.0239.

### Iluvatar BI-V150 (`ivcore11`)

**Requirements:**
- Iluvatar CoreX SDK (default `/usr/local/corex`, tested against `4.5.0`; override with
  `-DFLAGOS_ILUVATAR_COREX_DIR=/path/to/corex`) — the plugin links only `libcuda.so` (zero `libcublas`, zero `libcudart`)
- [FlagTree](https://github.com/flagos-ai/FlagTree) + [FlagGems](https://github.com/flagos-ai/FlagGems) (`_iluvatar` backend; optionally `FlagGems-vllm` for `GATED_DELTA_NET` and MoE routing) + PyTorch in a Python environment on the
  CoreX host (matching the [FlagOS `iluvatar-corex4.5.0` runtime](https://flagos-ai.github.io/release-info/runtime/iluvatar-corex4.5.0/): `torch==2.10.0+corex.4.5.0`, `flag_gems==5.4.0`, `flagtree==0.7.1a1+iluvatar3.6` / `triton==3.6.0`, or upstream `FlagGems` `master`) to compile & autotune the offline AOT `.cubin` kernel bundle via `triton.compile`

**1. Compile & autotune the FlagGems (`_iluvatar`) AOT kernel bundle:**

```bash
# On FlagOS CoreX 4.5.0 containers with the pinned runtime venv:
unset PYTHONPATH && source /opt/flagos-venv/bin/activate && export PYTHONPATH=/opt/flagtree

python ggml-fl/providers/iluvatar/tools/compile_kernels.py \
  --flaggems-ext-src <path-to-FlagGems-vllm> \
  --autotune-mode multi-config --autotune-top-k 3 \
  --out-dir "$HOME/flagos-iluvatar-kernels" --verify
```

Pass `--flaggems-src /path/to/FlagGems` if compiling from a local FlagGems source checkout rather than the installed package, omit `--flaggems-ext-src` if you do not need extension kernels (`GATED_DELTA_NET` and MoE `moe_align_block_size`), use `--autotune-mode offline` for a smaller single-config bundle instead of `multi-config --autotune-top-k 3` (which emits top-K `.cubin` candidates per shape bucket for runtime `cuEvent` tie-breaking under `GGML_FLAGOS_AUTOTUNE=on`), pass `--no-runtime-dim-shim` to disable the trial runtime-dim AST adapter for dynamic non-tile dims, or pass `--filter-id <prefix1,prefix2> --update-bundle` to incrementally rebuild selected kernel families in an existing bundle. This writes `$HOME/flagos-iluvatar-kernels/iluvatar/ivcore11/manifest.json` (`schema_version: 2`) and the verified SHA-256 `.cubin` artifacts (the measured `multi-config top-k=3` bundle built on `flag_gems==5.3.5` + `FlagGems-vllm` + `providers/iluvatar/tools/kernels/` contains `2,812` kernels; current FlagOS `iluvatar-corex4.5.0` containers ship `flag_gems==5.4.0`), and `--verify` validates the compiled kernels against PyTorch reference outputs on the GPU.

**2. Build `ggml-fl` with the Iluvatar provider:**

```bash
cmake -S . -B build-iluvatar -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=OFF -DGGML_NATIVE=OFF \
  -DGGML_FLAGOS_SPACEMIT=OFF -DGGML_FLAGOS_ILUVATAR=ON
cmake --build build-iluvatar --target \
  ggml-fl flagos-provider-iluvatar \
  flagos-check-provider flagos-check-target \
  flagos-check-registry flagos-check-core flagos-check-iluvatar \
  test-backend-ops llama-bench llama-completion llama-perplexity llama-server
```

**3. Run:**

Point `GGML_FLAGOS_KERNEL_DIR` to the compiled bundle root (or place the bundle at
`<prefix>/share/ggml/flagos/iluvatar/ivcore11/` for automatic discovery relative to the
installed plugin):

```bash
export GGML_BACKEND_PATH="$PWD/build-iluvatar/bin/libggml-fl.so"
export GGML_FLAGOS_KERNEL_DIR="$HOME/flagos-iluvatar-kernels"

./build-iluvatar/bin/llama-bench --list-devices
./build-iluvatar/bin/test-backend-ops test -b FlagOS:Iluvatar:0
./build-iluvatar/bin/llama-completion -m /path/to/model.gguf -ngl 999 -p "Hello" -n 64
```

Three earlier [model acceptance runs](docs/iluvatar-biv150-benchmarks.md#6-historical-bi-v150-model-acceptance) on BI-V150 hardware passed 96/96 checks across seven configurations. The cold-start serving runs below were counted separately.

**Historical BI-V150 `llama-server` serving (2026-12, `0ba8905`, `FlagOS:Iluvatar:0`, 2,812 AOT kernels)**

The host mock checks integration only. These measurements used BI-V150 hardware (`ivcore11`, CoreX 4.5.0, `llama.cpp` `b13186`, `flag_gems==5.3.5`, zero `libcublas`, `-ngl 999 -fa on -ub 1024 --cache-ram 0 --no-cache-prompt --override-kv qwen3.context_length=int:40960`, `g = 1024`, `24/24` cold-start runs PASS, `37/37` layers offloaded, `graph splits = [2]`). See the full results in [`docs/iluvatar-biv150-benchmarks.md`](docs/iluvatar-biv150-benchmarks.md).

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

| Provider | Device name | Execution stack | `MUL_MAT` weight types | Model classes tested across revisions |
| --- | --- | --- | --- | --- |
| **SpacemiT K3** (A100 AI cores) | `FlagOS:SpacemiT:0` | `spine-runtime` (`libspert`) + RVV 1.0 / IME2 (INT8/INT4/INT5 + FP16 dense `Q4_0`/`Q4_1`/`Q4_K` + lossless `BF16` & 3-D `q4_k_native_32x256` + compact `Q6_K` LM-head, ABI v4) | `Q4_0`, `Q4_1`, `Q4_K`, `Q5_0`, `Q5_K`, `Q8_0`, `Q6_K`, `BF16`, `F32` (plus 3-D expert `MUL_MAT_ID` for MoE) | Dense `Q4_0` / `Q4_K_M` (Llama / Qwen3), Hybrid GDN (Qwen3.5), MoE (`Qwen3.6-35B-A3B`), QSA + Hybrid GDN + MoE (`Qwen4-35B-A3B` `Q4_0` / `Q4_K_M`; MTP replay functional at `splits = 1`) |
| **Iluvatar BI-V150** (`ivcore11`, WIP) | `FlagOS:Iluvatar:0` | CoreX Driver API (`libcuda.so` only) + FlagGems (`_iluvatar`), `FlagGems-vllm` & `tools/kernels/` AOT `.cubin` (`triton.compile` + CoreX SME + autotune) + CoreX graph capture | `F32`, `F16`, `BF16` (`linear_kernel` with CoreX SME, `mv_ws` small-M GEMV, `mv_kernel`, `bmm_kernel`), plus `Q4_0` (W4A16 decode & 2-step dequant+linear prefill) & `Q8_0` (W8A16) via load-time lossless repacking (and 3-D expert `MUL_MAT_ID` for MoE) | Dense FP16 (`Qwen3-0.6B/4B-F16`), Dense `Q4_0`/`Q8_0` (`Qwen3-0.6B/4B-Q4_0`, `Qwen3-0.6B-Q8_0`), MoE `Q4_0` (`OLMoE-1B-7B-Q4_0`), Hybrid GDN (`Qwen3.5-0.8B-Q8_0`) |

> **SpacemiT K3 load-time weight conversion behavior:** `Q4_0`, `Q5_0`, `Q8_0`, and `BF16` (`bf16_32x8` with static-scale panel trailer) repack losslessly. `Q4_1` is lossless in `q4_1_min_32x256` for 3-D experts with `K % 256 == 0` (falling back to `plain` otherwise) and for 2-D weights with `K % 256 == 0` (unless `FLAGOS_SPACEMIT_DENSE_Q4_1=q8`); 2-D `Q4_1` weights with `N % 32 == 0, K % 32 == 0` otherwise use lossy `Q8_0` requantization (`q4_1_q8_0_32x32`). `Q4_K` defaults to lossless `q4_k_native_32x256` (`4736 B` per `32x256` tile) for 3-D `MUL_MAT_ID` experts (`FLAGOS_SPACEMIT_Q4_K_LAYOUT=native`, opt-out `=q41`), and uses lossy `Q41Block<32, 32, 2>` for 2-D dense `Q4_K`; `Q5_K` uses lossy integer zero-point conversion (`nrow_block_q5_1<32>`). `Q6_K` uses lossless `q6_k_compact_32x256` for `output.weight` / `token_embd.weight` or `N >= 32768` weights under default `FLAGOS_SPACEMIT_Q6_COMPACT=auto` (or all 2-D `Q6_K` under `=all`), and lossy `Q8_0` requantization otherwise. 2-D `F32` MoE router weights (`*ffn_gate_inp*.weight`, excluding `shexp`, with `N % 32 == 0, K % 32 == 0`) are quantized to `Q8_0` by default (lossy; set `FLAGOS_SPACEMIT_ROUTER=f32` to keep plain `F32`).

### Operator coverage

| Category | SpacemiT K3 (`FlagOS:SpacemiT:0`, 40 ops) | Iluvatar BI-V150 (`FlagOS:Iluvatar:0`, 31 ops, FlagGems `_iluvatar`) |
| --- | --- | --- |
| **Elementwise & activations** | `ADD`, `MUL`, `SCALE`, `FILL` (`F32`/`F16`), `CLAMP`, `DIV`, `ABS`, `SQRT`, `SGN`, `SWIGLU`, `SILU`, `SIGMOID`, `SOFTPLUS` | `ADD`, `MUL`, `SCALE`, `FILL`, `CLAMP`, `DIV`, `SWIGLU`, `SILU`, `SIGMOID`, `SOFTPLUS`, `GELU`, `GELU_ERF`, `RELU` |
| **Normalization & softmax** | `RMS_NORM` (+ fused `RMS_NORM+MUL`), `L2_NORM`, `SOFT_MAX`, `SUM_ROWS`, `DSV4_HC_PRE`, `DSV4_HC_POST` | `RMS_NORM`, `NORM` (LayerNorm), `L2_NORM`, `SOFT_MAX`, `SUM_ROWS` |
| **Positional & attention** | `ROPE`, `FLASH_ATTN_EXT` (`F16` K/V, head dim up to 256, IME2 `vfwmadot` tiled prefill, shared KV prepacking for eligible `D=128` and `D=256` prefill, `D=256` pipelined decode, QSA `kv_rows`), `LIGHTNING_INDEXER` (head-folded IME2), `TOP_K`, `TOP_K_MASK`, `ggml_internal_top_k_rows` | `ROPE` (`NORMAL`, `NEOX`, `MROPE`, `IMROPE`), `FLASH_ATTN_EXT` (`F16` K/V `d=64, 128, 256`; `BF16` K/V `d=64, 128`; `F32` K/V `d=64, 128` (`g=1, 2, 4`); mask-scheduled CoreX-SME prefill v2 for `F16`/`BF16` `d=64, 128` + GQA-grouped masked Split-KV decode for `F16`/`BF16`) |
| **Recurrent / state-space** | `SSM_CONV`, `CONV_2D_DW`, `GATED_DELTA_NET` (chunk-32 IME2 `c_qk` prefill, delayed-update RVV, 10-input replay for MTP/rollback) | `SSM_CONV`, `GATED_DELTA_NET` (via FlagGems `_iluvatar` + `FlagGems-vllm`) |
| **Projections & MoE** | `MUL_MAT`, `MUL_MAT_ID`, `MUL_MAT_HADAMARD`, `ARGSORT` | `MUL_MAT` (`F32`/`F16`/`BF16` + W4A16 `Q4_0` / W8A16 `Q8_0`), `MUL_MAT_ID` (dense + W4A16/W8A16 MoE), `ARGSORT` |
| **Tensor & indexing** | `GET_ROWS` (`F32`/`F16`/`BF16`/quantized incl. `IQ4_NL`), `SET_ROWS`, `CPY`, `CONT` (`F32`/`F16`/`BF16`/`I32`/`I16`), `DUP`, `CONCAT` (dim `0`/`1`), `REPEAT`, `PAD` | `GET_ROWS`, `SET_ROWS`, `CPY`, `CONT`, `DUP`, `CONCAT` (native or `_copy_kernel` fallback) |

Operator names above follow `test-backend-ops` case naming. Unsupported ops automatically fall back to `ggml-cpu` via `ggml_backend_sched`.

---

## Runtime configuration

### Core switches (`libggml-fl.so`)

| Variable | Values | Effect |
| --- | --- | --- |
| `GGML_BACKEND_PATH` | `/path/to/libggml-fl.so` | Tells stock `llama.cpp` to dynamically load the FlagOS backend. |
| `GGML_FLAGOS_PROVIDER_PATH` | `/path/to/libflagos-provider-*.{so,dylib}` | Global plugin path override (no fallback; per-provider overrides below take precedence). |
| `GGML_FLAGOS_DISABLE_OPS` | `OP1[,OP2,...]` | Refuse named ggml ops (e.g. `FLASH_ATTN_EXT`) so the scheduler leaves them on CPU. |
| `GGML_FLAGOS_PLAN` | `uid-trust` (default) \| `none` | Control 1-slot compiled graph plan caching (deprecated fallback: `FLAGOS_SPACEMIT_PLAN`, warns once). |
| `GGML_FLAGOS_STATS` | `<path>` \| `-` \| `1` | Emit lightweight per-graph JSON execution counters at process exit (including `graph_captures` and `graph_replays`; does not disable CoreX graph capture). |
| `GGML_FLAGOS_OP_STATS` | `<path>` \| `-` \| `1` | Emit per-op JSON execution counters at exit (enables per-step GPU `cuEvent` timing on Iluvatar, which disables CoreX graph capture). |
| `GGML_FLAGOS_TRACE_LAUNCH` | `1` | Log each dispatched step and launch status. |
| `GGML_FLAGOS_SYNC_LAUNCH` | `1` | Execute and synchronize one step per launch (for isolation/debugging). |

### Provider switches

| Variable | Provider | Effect |
| --- | --- | --- |
| `FLAGOS_SPACEMIT_DISABLE` | SpacemiT | Set to `1` to disable the SpacemiT provider at probe time. |
| `GGML_FLAGOS_SPACEMIT_PROVIDER_PATH` | SpacemiT | Override the SpacemiT plugin `.so`/`.dylib` path directly (takes precedence over `GGML_FLAGOS_PROVIDER_PATH`). |
| `GGML_FLAGOS_KERNEL_VARIANTS` | SpacemiT | Set to `0` to force portable scalar reference kernels on SpacemiT K3 (to isolate kernel vs. tiling issues). |
| `FLAGOS_SPACEMIT_MM` | SpacemiT | Dense matmul scheduling. `fit,staged` (default) enables TCM planning for eligible `Q8_0` prefill. Leave this variable unset for normal use. `split` is a **test-only** option for comparing schedules. |
| `FLAGOS_SPACEMIT_ARGSORT_STATS` | SpacemiT | Optional routing diagnostics. Use `stderr`, `-` or `1` for standard error, or a file path to append. Streams share counters, which flush on stream destruction. Leave unset for timing. |
| `FLAGOS_SPACEMIT_DENSE_Q4_0` | SpacemiT | Dense `Q4_0` route: `f16` (default, FP16 prefill from 16 rows), `f16:<rows>` (`1..4096`), or `int8`. |
| `FLAGOS_SPACEMIT_DENSE_Q4_1` | SpacemiT | Dense `Q4_1` (`K % 256 == 0`) layout/route: `f16` (default, lossless `q4_1_min_32x256` with FP16 from 16 rows), `f16:<rows>`, `int8`, or `q8` (legacy `q4_1_q8_0_32x32`). |
| `FLAGOS_SPACEMIT_DENSE_Q4_K` | SpacemiT | 2-D `Q4_K` execution route (`Q41Block<32, 32, 2>`): `f16` (default, FP16 prefill from 16 rows), `f16:<rows>`, `int8`, or `off` (setting `off` also moves 3-D `Q4_K` experts to CPU). |
| `FLAGOS_SPACEMIT_Q4_K_LAYOUT` | SpacemiT | 3-D `Q4_K` MoE expert layout: `native` (default, lossless `q4_k_native_32x256`) or `q41` (legacy lossy `Q41Block<32, 32, 2>`). |
| `FLAGOS_SPACEMIT_EXPERT_Q4_0` | SpacemiT | 3-D `Q4_0` MoE expert layout/route: `m8` (default, signed `q4_0s_32x256`) or `plain` (`q4_0_32x256`). |
| `FLAGOS_SPACEMIT_ROUTER` | SpacemiT | `F32` MoE router weight layout: `q8` (default, quantized to `Q8_0` at load) or `f32` (plain `F32`). |
| `FLAGOS_SPACEMIT_Q6_COMPACT` | SpacemiT | Lossless compact `Q6_K` LM-head layout: `auto` (default, `output.weight` / `token_embd.weight` or `N >= 32768`), `all`, or `off`. |
| `FLAGOS_SPACEMIT_BF16` | SpacemiT | 2-D `BF16` matmul route (`bf16_32x8`): `ime2` (default, `vfwmadot` IME2 prefill + RVV decode), `rvv`, or `ref`. |
| `FLAGOS_SPACEMIT_GDN_CHUNK` | SpacemiT | `GATED_DELTA_NET` prefill chunk-32 IME2 mode: `c_qk` (default, `2^11` scaled Q/K residual), `c_s`, `d_qks`, or `off` (RVV delayed-update). |
| `FLAGOS_SPACEMIT_INDEXER` | SpacemiT | `LIGHTNING_INDEXER` route: `ime2` (default, head-folded IME2), `rvv`, or `ref`. |
| `FLAGOS_SPACEMIT_HC` | SpacemiT | `DSV4_HC_PRE` / `DSV4_HC_POST` RVV path: `opt` / `128` (default), `opt256` / `256`, or `legacy` / `64`. |
| `FLAGOS_SPACEMIT_TOP_K` | SpacemiT | `TOP_K` / `TOP_K_MASK` route: `rvv` / `on` (default) or `ref` / `off`. |
| `FLAGOS_SPACEMIT_QSA_KV_ROWS` | SpacemiT | `FLASH_ATTN_EXT` `kv_rows` policy: `qsa` (default, QSA custom `kv_rows` only; preserves dense unified-KV `llama-server` parity), `supported`, `all`, or `off`. |
| `FLAGOS_SPACEMIT_F16_ROUTE` | SpacemiT | Dense FP16 matmul route: `auto` (default, 1-step direct FP32 for `K < 2048`), `pairs`, `plain`, or `direct`. |
| `FLAGOS_SPACEMIT_RMS_NORM_MUL` | SpacemiT | Fused `RMS_NORM+MUL` pass: `on` (default) or `off`. |
| `FLAGOS_ILUVATAR_DISABLE` | Iluvatar | Set to `1` to disable the Iluvatar provider at probe time. |
| `GGML_FLAGOS_ILUVATAR_PROVIDER_PATH` | Iluvatar | Override the Iluvatar plugin `.so`/`.dylib` path directly (takes precedence over `GGML_FLAGOS_PROVIDER_PATH`). |
| `GGML_FLAGOS_KERNEL_DIR` | Iluvatar | Directory containing `manifest.json` (`schema_version: 2`, directly or under `iluvatar/<arch>/`). |
| `GGML_FLAGOS_AUTOTUNE` | Iluvatar | Runtime `cuEvent` multi-config autotuner: `auto` (default), `on`, or `off`. |
| `GGML_FLAGOS_AUTOTUNE_CACHE` | Iluvatar | Optional file path to load/save versioned (`v2\|<arch>\|<bundle>\|<group>\|<shape>\|<stride>`) runtime autotuner winners across runs. |
| `GGML_FLAGOS_GRAPH_CAPTURE` | Iluvatar | CoreX graph capture mode: `auto` (default, hit-gated), `on`, or `off`. |
| `FLAGOS_ILUVATAR_REPACK` | Iluvatar | Set to `0`/`off`/`false` to disable load-time `Q4_0`/`Q8_0` split weight repacking (falls back to CPU for quantized weights). |
| `GGML_FLAGOS_ROPE_MAX_POS` | Iluvatar | Override precomputed RoPE cos/sin table length: integer `64..131072` (default `65536` on BI-V150; `16384` on mock or `< 4 GiB` devices). |

---

## Validation harnesses

For independent cloud K3 testing, use [TESTING.md](TESTING.md) for commands and pass criteria.
Record your observations in a copy of the [CSV worksheet](docs/spacemit-k3-test-results.csv) (Chinese headers and case descriptions).
The [K3 benchmark report](docs/spacemit-k3-benchmarks.md) gives results and reproduction commands in Chinese.

Both providers use Python’s standard library to run unit tests, `test-backend-ops`,
CPU perplexity and KLD comparisons, multi-slot `llama-server` response checks and
`llama-bench`. The K3 script checks the loaded plugin path. The Iluvatar script
also checks library dependencies. Verify exported symbols separately.
See [CI coverage](TESTING.md#9-ci-coverage) for the automated checks.

```bash
# General K3 examples. The script defaults to TG128. The test guide uses --bench-gen 32 for TG32.
python3 ggml-fl/providers/spacemit/tools/spacemit_check.py \
  --build-dir build-spacemit --model /path/to/model.gguf --ppl-text /path/to/ppl.txt

python3 ggml-fl/providers/spacemit/tools/spacemit_ttft.py \
  --build-dir build-spacemit --model /path/to/model.gguf --cases grid,decode --repeats 3

# Iluvatar BI-V150 acceptance suite (supports --model, --model-q4, --model-q8, --model-moe, --model-qwen35)
python3 ggml-fl/providers/iluvatar/tools/iluvatar_check.py \
  --build-dir build-iluvatar --kernel-dir "$HOME/flagos-iluvatar-kernels" \
  --model /path/to/model.gguf --ppl-text /path/to/wikitext-2.raw
```

---

## Install

To install only `libggml-fl.so`, enabled `libflagos-provider-*.{so,dylib}` plugins
(placed side by side), and the FlagOS public headers:

```bash
cmake --install build-spacemit/ggml-fl --prefix /path/to/prefix
```

For Iluvatar, placing the compiled AOT kernel bundle under
`/path/to/prefix/share/ggml/flagos/iluvatar/<arch>/` lets the installed plugin locate
`manifest.json` automatically without setting `GGML_FLAGOS_KERNEL_DIR`.

To install `llama.cpp` and `ggml-fl` together, build all targets first (or configure with
`-DLLAMA_TESTS_INSTALL=OFF`) and run:

```bash
cmake --install build-spacemit --prefix /path/to/prefix
```

---

## Repository layout

| Directory | Contents |
| --- | --- |
| [`CMakeLists.txt`](CMakeLists.txt) | Out-of-tree superbuild integrating the `llama.cpp/` submodule and `ggml-fl/` |
| [`ggml-fl/`](ggml-fl/) | Public FlagOS registry, provider/target descriptors, and shared unit tests |
| [`ggml-fl/core/`](ggml-fl/core/) | Provider-neutral L0 runtime layer (backend vtables, plan cache, diagnostics, `dlopen` loader) — see [`core/README.md`](ggml-fl/core/README.md) |
| [`ggml-fl/providers/spacemit/`](ggml-fl/providers/spacemit/) | SpacemiT K3 thin adapter, `spine-runtime` + RVV/IME2 plugin (ABI v4), unit checks, and K3 acceptance/TTFT/op-bench tools |
| [`ggml-fl/providers/iluvatar/`](ggml-fl/providers/iluvatar/) | Iluvatar BI-V150 thin adapter, CoreX Driver (`libcuda`) plugin, FlagGems AOT kernel compiler (`triton.compile` + autotune), `PROT_NONE` mock driver, and acceptance harness |
| [`ggml-fl/tests/`](ggml-fl/tests/) | Provider-neutral tests (`flagos-check-{provider,target,registry,core}`) |
| `llama.cpp/` | Unmodified upstream `llama.cpp` git submodule pinned to release tag `v1.2.0` |

---

## Community

- **Issues:** <https://github.com/flagos-ai/ggml-fl/issues> — bug reports, new provider
  proposals, and build/test questions. Include the CMake configure command, target hardware,
  and full `GGML_FLAGOS_TRACE_LAUNCH=1` or test log when reporting a failure.
- **Contributing:** [`CONTRIBUTING.md`](CONTRIBUTING.md) — build/test workflow, ABI and
  link-hygiene invariants, bumping `llama.cpp`, and adding a new provider.
- **FlagOS Ecosystem:** [FlagOS on GitHub](https://github.com/flagos-ai) ·
  [FlagTree](https://github.com/flagos-ai/FlagTree) ·
  [FlagMega](https://github.com/flagos-ai/FlagMega)

## License

Apache License 2.0. See [`LICENSE`](LICENSE).

Ported SpacemiT / ggml kernel routines under `ggml-fl/providers/spacemit/plugin/` from
upstream `llama.cpp` / `spacemit-com/llama.cpp` follow upstream
[`llama.cpp`](https://github.com/ggml-org/llama.cpp)'s MIT License (see
[`licenses/LICENSE-llama.cpp`](licenses/LICENSE-llama.cpp)).
