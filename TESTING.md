# Testing

`ggml-flagos` is validated in four layers, from cheap per-push checks on simulated
devices to a full on-hardware acceptance suite. This page inventories what each layer
runs. For how to invoke a layer locally, see the
[Validation harnesses](README.md#validation-harnesses) section of the README.

| Layer | Trigger | Hardware | Typical runtime |
| --- | --- | --- | --- |
| [Host CI](#1-host-ci-every-push) | every push | none — simulated devices | ~25 min |
| [SpacemiT K3 quick CI](#2-spacemit-k3-quick-ci-every-push) | every push, after host CI | K3 self-hosted runner | ~25 min |
| [SpacemiT K3 deep acceptance](#3-spacemit-k3-deep-acceptance-manual) | manual `workflow_dispatch` | K3 board | ~1 h (0.6B) / ~2 h (4B) |
| [Iluvatar BI-V150 acceptance](#4-iluvatar-bi-v150-acceptance-manual) | manual script | BI-V150 or mock device | model-dependent |

---

## 1. Host CI (every push)

Runs on GitHub-hosted `ubuntu-latest` and `macos-latest` with both providers configured
for host test devices (`FLAGOS_SPACEMIT_HOST_TEST_DEVICE`, `FLAGOS_ILUVATAR_HOST_TEST_DEVICE`)
— the SpacemiT serial K3 simulator and the Iluvatar mock CoreX driver, so no hardware is
needed.

| Check | Contents |
| --- | --- |
| `flagos-check-core` | registry, multi-provider routing, plan cache, diagnostics |
| `flagos-check-provider` | provider ABI contract checks |
| `flagos-check-registry` | device enumeration and selection |
| `flagos-check-target` | target capability descriptors |
| `flagos-check-spacemit` (Linux only) | bit-exact provider checks against the CPU |
| `flagos-check-iluvatar` | Iluvatar provider checks (both OSes) |
| `test-backend-ops -o ADD` | one smoke op per FlagOS backend (known gap: only `ADD` today; the simulated devices can compute the full op set, so extending this to the full matrix is tracked) |
| stock `llama.cpp` load | `test-backend-ops -o ADD` through `GGML_BACKEND_PATH` into unpatched binaries |

## 2. SpacemiT K3 quick CI (every push)

The `SpacemiT K3 (hardware)` job in `ci.yml`, gated on the host-test matrix passing:
core checks, `list-devices`, then `spacemit_check.py --quick` — the tool/ABI checks, the
operator support assertion, the operator listing, and a bench — but no model runs.
Failures preserve their logs in `~/ci-quick-logs-$GITHUB_RUN_ID` on the runner.

## 3. SpacemiT K3 deep acceptance (manual)

`workflow_dispatch` of **SpacemiT K3 acceptance** (`.github/workflows/spacemit-acceptance.yml`).
Runs the full `spacemit_check.py` suite per model; the dispatch input `model` selects one
leg (`Qwen3-0.6B-Q4_0` / `Qwen3-4B-Q4_0`) or both (`all`). Models are staged on the board
once (`~/models/`); logs are preserved in `~/ci-acceptance-logs-$MODEL`. A full run is
**63 checks** per model:

**Tool / ABI (6):** `flagos-check-core`, `-provider`, `-registry`, `-target`,
`-spacemit` (device matmul/gemv/rows/cache/attention/layer/stream precision probes),
`test-backend-ops support` — the device must claim exactly the 28-op contract: on the
current build 4727 op cases claimed (and 20378 cases of unlisted ops correctly not
claimed).

**Operator matrix (34 + 1):** every op and graph of `test-backend-ops`, each twice —
the provider run and a `GGML_FLAGOS_KERNEL_VARIANTS=0` reference-kernel rerun. Real-device
case counts (identical to the host simulator, so the claimed contract is device-neutral):

| Op | Cases | Op | Cases | Op | Cases |
| --- | --- | --- | --- | --- | --- |
| MUL_MAT | 146 | ROPE | 524 | ADD / MUL | 58 / 48 |
| MUL_MAT_ID | 286 | SOFT_MAX | 24 | RMS_NORM | 61 |
| FLASH_ATTN_EXT | 2260 | ARGSORT | 98 | SET_ROWS / GET_ROWS | 219 / 63 |
| TOPK_MOE | 504 | CONCAT | 22 | SWIGLU | 12 |
| RMS_NORM_MUL_ROPE | 336 | SSM_CONV | 75 | CPY / CONT | 73 / 17 |
| GATED_DELTA_NET | 81 | DIV | 47 | SILU / SIGMOID / SOFTPLUS | 4 / 5 / 5 |
| MUL_MAT_HADAMARD | 13 | L2_NORM | 21 | SCALE / CLAMP / DUP / FILL | 2 / 3 / 2 / 6 |
| SUM_ROWS | 11 | ADD_RMS_NORM | 25 | RMS_NORM_MUL_ADD | 71 |
| ROPE_SET_ROWS | 51 | | | | |

**Model end-to-end (~22):** `llama-completion` with the provider and CPU-only:
weight/KV placement on the provider (IGPU offload of every layer), `-fa auto` keeps flash
attention on the provider, a token takes 1 graph split, greedy-generation speed; Q8_0 KV
cache and context-shift runs; multi-slot `llama-server` (4 slots, unified KV cache, prompt
cache reuse, `--cache-reuse` KV shifting, short-follow-up parity, greedy reply equals
`llama-completion`'s); perplexity within 1% of the CPU (`-fa on`, `-fa auto`, ops disabled
by name); KL divergence against the CPU in two batch configurations; `llama-bench`
provider vs CPU throughput.

**Model choice matters:** the acceptance models are `Qwen3-0.6B-Q4_0` and `Qwen3-4B-Q4_0`
(pure `Q4_0` quantizations). Mixed `_K` quantizations (`Q4_K_M`, `Q5_K_M`, …) contain
`q4_K`/`q5_K` weights, which have **no K3 IME layout** — those `MUL_MAT`s fall back to
the CPU (repacked), every layer's graph splits ~8×, and the placement/split checks above
fail even though numerics stay correct. Pure `q4_0` / `q5_0` / `q6_K` / `q8_0` model
files all fully offload (`q4_1`, `q6_K`, `q5_0` and the F32 router are requantized to
`Q8_0` IME layouts at load).

## 4. Iluvatar BI-V150 acceptance (manual)

`iluvatar_check.py` on the board, or on any host against the mock CoreX driver:

- **STAGE2 ops (15):** `ADD`, `MUL`, `RMS_NORM`, `SWIGLU`, `SCALE`, `FILL`, `CPY`, `CONT`,
  `DUP`, `GET_ROWS`, `SET_ROWS`, `ROPE`, `SOFT_MAX`, `MUL_MAT`, `FLASH_ATTN_EXT`
- **STAGE3 ops (9):** `SILU`, `SIGMOID`, `SOFTPLUS`, `CONCAT`, `L2_NORM`, `SSM_CONV`,
  `SSM_CONV_BIAS_SILU`, `SSM_CONV_CONCAT_FUSION`, `GATED_DELTA_NET`
- **STAGE2 graphs (4):** `RMS_NORM_MUL_ADD`, `ADD_RMS_NORM`, `RMS_NORM_MUL_ROPE`,
  `ROPE_SET_ROWS`
- link hygiene (`readelf -d`): the core must link zero vendor SDKs; the plugin links
  `libcuda`/`libcublas` directly
- model run, perplexity, and KLD parity against the CPU, plus `llama-bench`
