# SpacemiT K3 FlagGems AOT Investigation

This report summarizes an end-to-end engineering investigation evaluating whether AOT-compiled [FlagGems](https://github.com/FlagOpen/FlagGems) Triton kernels (compiled via `spine-triton`) can complement or replace the native RVV/IME2 kernels in the `ggml-flagos` SpacemiT K3 provider.

**Status & Decision:** An opt-in AOT prototype (`FLAGOS_SPACEMIT_AOT=off` by default) was implemented and verified on K3 hardware on an experimental branch (`exp/aot`). **AOT is intentionally not adopted into `main` for this release.** Technical feasibility is proven end-to-end, but current `spine-triton` and FlagGems limitations make native RVV/IME2 decisively faster on the compute-heavy operators that dominate LLM inference.

---

## 1. Environment & Scope

- **Hardware:** SpacemiT K3 (8x A100 AI cores, RVV 1024-bit, IME2, `arch_id=0xA064`, 384 KiB TCM per tile)
- **Runtime:** `spine-runtime` (`libspert.so.0.6.3`, `SONAME: libspert.so.1`)
- **Compiler & Kernels:** `triton==3.6.0+spacemit.b1` (`spine-triton`), `FlagGems @ 24c288c6` (`_spacemit` backend)
- **Model Evaluated End-to-End:** `Qwen3-0.6B-Q4_0` (`llama.cpp` stock `b12828`, `-t 8 -fa 1 -lm none`, 6 rotated rounds + 8-chunk WikiText-2 KLD against single-threaded `b12828` CPU logits)

---

## 2. Technical Feasibility (Proven on K3)

1. **Zero-Python Offline AOT Compilation:** 27 / 29 audited unmodified FlagGems kernels compiled cleanly offline for `AICPUTarget(arch='spacemit-a100', arch_id='0xA064')`. Each compiled Tier-1 `.so` is ~9 KB and links only `libc.so.6` and `ld-linux-riscv64-lp64d.so.1` (zero `libpython`, zero `libSpineTritonRuntime`; `spine_grid` resolves via already-loaded `libspert.so.1`).
2. **In-Launch `spert::Context*` Reuse:** `spine-triton` kernels accept the live `spert::Context*` pointer as argument 0 and `StridedMemRefType<char, 0>` descriptors (`{allocated, aligned, offset}`). Invoking persistent `Grid{8}` AOT kernels directly inside `ggml-flagos`'s existing per-split `Grid{8}` wave avoids a second `spert::Stream::launch`, saving **`7.18–7.77 us/step`** (`ADD 2560x1`: `9.55 us` split -> `2.37 us` in-launch; raw `Grid{8}` launch is `7.79 us`, `Grid{64}` is `27.44 us`, `Grid{512}` is `184.75 us`).
3. **TCM Coexistence & Fail-Closed Loading:** A 1,000-iteration chained stress test alternating native IME2 TCM kernels and AOT kernels passed with `0` errors, `0` TCM shrinks, and `0` `/dev/tcm` leaks. The prototype loader verifies manifest JSON schema, SHA-256 digests, ELF64 `ET_DYN` + `EM_RISCV` headers, exact C ABI argument schemas, and `dlsym` symbols fail-closed (12/12 negative cases rejected on both host and K3).

---

## 3. Isolated K3 Micro-Benchmarks (True 2D Shapes, Apples-to-Apples)

| Op & Shape | FlagGems Kernel | AOT NMSE | Native (us) | Best AOT (us) | Native / AOT | Observation |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `SCALE F32 2048x1` / `2048x501` | `mul_kernel_ts` | `0.00e+00` | `10.1` / `369.0` | `8.2` / `283.9` | **`1.24x` / `1.30x`** | Native is scalar C++; Triton emits RVV |
| `CLAMP F32 2048x1` / `2048x501` | `clamp_kernel` | `0.00e+00` | `10.4` / `369.4` | `8.2` / `294.6` | **`1.26x` / `1.25x`** | Native is scalar C++; Triton emits RVV |
| `MUL F32 9728x1` / `9728x128` / `2048x501` | `mul_kernel_tt` | `0.00e+00` | `11.2` / `670.8` / `554.4` | `10.2` / `577.0` / `467.3` | **`1.10x` / `1.16x` / `1.19x`** | Pure 1D streaming bandwidth win |
| `SILU F32 8192x1` / `8192x501` | `silu_forward_kernel` | `5.5e-17` | `38.5` / `1940.0` | `15.3` / `3829.3` | **`2.51x` / `0.51x`** | `nrows==1` uses 8 vs 1 core; native RVV `2.0x` faster on multi-row |
| `SIGMOID F32 2048x1` / `2048x501` | `sigmoid_forward_kernel` | `1.8e-16` | `17.5` / `568.6` | `10.7` / `917.5` | **`1.65x` / `0.62x`** | Same 1-row vs multi-row crossover (`1.6x` native win at 501 rows) |
| `ADD F32 2560x1` / `2560x128` / `2048x501` | `add_kernel_tt` | `0.00e+00` | `10.3` / `112.4` / `552.0` | `8.7` / `192.4` / `484.7` | **`1.18x` / `0.58x` / `1.14x`** | Mixed: native wins mid-size; AOT wins large streaming |
| `DIV F32 2048x501` | `div_kernel_tt` | `0.00e+00` | `576.0` | `598.0` | `0.96x` | Native RVV wins |
| `SOFT_MAX F32 501x256` | triton / rvisa | `7.8e-14` | `54.8` | `145.2` / `161.2` | **`0.38x` / `0.34x`** | Native RVV `2.6–2.9x` faster |
| `SUM_ROWS F32 501x8` | rvisa / block | `0.00e+00` | `13.1` | `28.7` / `105.0` | **`0.46x` / `0.13x`** | Native RVV `2.2–8.0x` faster |
| `RMS_NORM+MUL F32 128x2560` | `rms_norm_kernel` | `0.00e+00` | `221.1` | `1084.5` | **`0.20x`** | Native RVV `4.9x` faster |
| `MUL_MAT F32 501x2048x256` / `1x2048x256` | `mm_smt` / `mv` | `9.0e-13` | `9278` / `66.5` | `43317` / `790.1` | **`0.21x` / `0.08x`** | Native RVV `4.7–11.9x` faster (`mm_tldot`: `0.03x`) |
| `FLASH_ATTN M=1 KV=4096` | `attn_m1_fused` | `4.5e-08` | `1168.7` | `4925.1` (`+12013` adapt) | **`0.24x`** | Native RVV `4.2x` faster (`14.5x` with KV repack) |
| `FLASH_ATTN Q=512 KV=512` / `KV=4608` | `_attn_fwd` (IME2) | `7.0e-08` | `10534` / `168336` | `83394` / `886182` (`+64.6 ms` adapt) | **`0.13x` / `0.19x`** | Native IME2 `5.3–7.9x` faster before layout adaptation |

**F16 Matmul (`K=2560, N=2560`):** `mm_smt_f16` (`M=128`) measured `59.12 ms` (`28.4 GFLOPS`; `29.7 GFLOPS` contiguous `B` vs `27.5 GFLOPS` transposed `B`), while `mv_rvisa_f16` (`M=1`) measured `782 us` (`16.8 GFLOPS`).

---

## 4. End-to-End Prototype Results (`Qwen3-0.6B-Q4_0`, K3)

The 6 Tier-1 pointwise kernels (`ADD`, `MUL`, `SCALE`, `CLAMP`, 1-row `SILU`, 1-row `SIGMOID`) were integrated behind `FLAGOS_SPACEMIT_AOT` while keeping all other operators on native RVV/IME2.

### Correctness & Parity
- **`flagos-check-spacemit --expect-device --full`:** PASS with `AOT=off`; PASS with `AOT=add,mul,scale,silu,sigmoid`. With `AOT=all`, only `CLAMP(NaN)` differed (`NMSE=0.613`; see Section 5).
- **`test-backend-ops` (`ADD`, `MUL`, `SCALE`, `CLAMP`, `SILU`, `SIGMOID`):** **120 / 120 PASS** under `FLAGOS_SPACEMIT_AOT=all,silu_all,sigmoid_all`.
- **Greedy completion & 8-chunk KLD (`Qwen3-0.6B-Q4_0` vs 1-thread `b12828` CPU base):** byte-identical greedy output and identical KLD to 6 decimal places (`Mean KLD 0.002866`, `Max KLD 0.247878`, `Same top-p 96.373 +/- 0.414%` for both `off` and `all`), with `0` `/dev/tcm` leaks.

### Whole-Model Speed (6 Rotated Rounds, tok/s) & `GGML_FLAGOS_OP_STATS`

| Test | `AOT=off` median | `AOT=all` median | Delta (`all/off`) | `OP_STATS` Explanation (`ADD.aot` vs native `ADD`) |
| :--- | :---: | :---: | :---: | :--- |
| `pp128` (`d=0`) | `1042.62` | `1026.92` | `-1.51%` | `ADD` (`131K` floats): `ADD.aot` `1.38x` slower (`2.07% -> 2.80%` graph share) |
| `pp512` (`d=0`) | `898.05` | `905.95` | `+0.88%` | `ADD` (`524K` floats): `ADD.aot` **`1.24x` faster** (`3.25% -> 2.70%` graph share) |
| `tg32` (`d=0`) | `58.52` | `57.84` | `-1.17%` | `ADD` (`1K` floats): `ADD.aot` `2.03x` slower (`0.87% -> 1.71%` graph share) |
| `pp128@d4096` | `196.20` | `195.35` | `-0.43%` | Native slightly faster; attention dominates at `d=4096` |
| `pp512@d4096` | `190.30` | `190.09` | `-0.11%` | Within run-to-run spread |
| `tg32@d4096` | `20.50` | `20.37` | `-0.65%` | Native `+0.66%` |

**Amdahl Ceiling:** Even on a dense `0.6B` model, all AOT-dispatched pointwise ops account for only **`2.5%–2.8%`** of graph time, while `MUL_MAT`, `FLASH_ATTN_EXT`, `RMS_NORM`, `ROPE`, `SWIGLU`, and broadcast `MUL` remain `>97%` native RVV/IME2.

---

## 5. Actionable Feedback for Upstream `spine-triton` & FlagGems

Re-evaluating AOT adoption in `ggml-flagos` becomes attractive once these five gaps are addressed upstream:

1. **`spine-triton` `b0 -> b1` TCM allocation regression:** In `triton==3.6.0+spacemit.b1`, `--enable-always-tls` is a deprecated no-op and `mm_smt_kernel` / `_attn_fwd` lower scratch buffers to glibc DRAM `@malloc` (`172 KB`, `16 KB`) instead of on-chip `spine_thread_tcm_malloc`, capping F16 `mm_smt` at `~28–30 GFLOPS`.
2. **Quantized matmul & layout-native FlashAttention:** LLM inference on K3 spends `>80%` of time in quantized `Q4_0`/`Q4_1`/`Q8_0`/`Q6_K` GEMM/GEMV and IME2 FlashAttention. FlagGems currently covers only FP16/FP32 matmuls and expects `[B, H, KV, D]` KV tensors rather than `llama.cpp`'s `[KV, Hkv, D]` cache layout.
3. **Small-tensor pointwise overhead:** Persistent `BLOCK_SIZE=512, NUM_CTAS=8` kernels launch only 2 active blocks for `ne=1024` decode tensors while all 8 CTAs pay `spine_grid` + `make_block_ptr` prologue cost (`2.0x` slower than a thin RVV loop on `r=1`, `1.38x` slower on `r=128`, winning only at `ne >= 512K`).
4. **Missing `hypot` libdevice symbol (`spine-triton b1`):** Unmodified `import flag_gems` fails at `flag_gems/ops/_foreach_complex_math.py:25` (`AttributeError: module 'triton.language.extra.cpu.libdevice' has no attribute 'hypot'`).
5. **`CLAMP(NaN)` semantics (`_spacemit/ops/clamp.py:244`):** `tl.minimum(maxi, tl.maximum(mini, a))` lowers to RVV IEEE `vfmax`/`vfmin` and maps `NaN -> mini`, whereas `ggml_compute_forward_clamp_f32` (`MAX(MIN(x, max), min)`) maps `NaN -> maxi` and PyTorch `torch.clamp` propagates `NaN -> NaN`.
