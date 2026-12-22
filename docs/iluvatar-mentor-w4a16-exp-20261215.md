# Iluvatar BI-V150 long-context serving and model acceptance (2026-12)

> **FlagOS 2.3 includes the Iluvatar CoreX provider as a work in progress (WIP).** This round used a mock CoreX driver on the host to check loading, memory access and operator dispatch. Hardware qualification covered cloud SpacemiT K3 only. BI-V150 hardware was outside this round.
>
> The serving measurements and [96/96 model acceptance checks](#6-historical-bi-v150-model-acceptance) below come from earlier BI-V150 hardware runs. The host checks provide no new BI-V150 performance data.

## 1. Environment & Provenance

- **Hardware:** Iluvatar BI-V150 (`32 GiB` HBM, `ivcore11`, 16 SMs, `128 KiB` shared memory/SM; measured HBM copy ceiling `588.8 GB/s`, FP16 GEMM ceiling `94.6 TFLOPS`, ridge `160.7 FLOP/Byte`).
- **Software stack:** CoreX `4.5.0` (`libcuda.so` only, zero `libcublas`, zero `libcudart`), `torch==2.10.0+corex.4.5.0`, `triton==3.6.0`, `flag_gems==5.3.5` (`_iluvatar`), unmodified `llama.cpp` `b13186` (`d317870`, `ggml-flagos` `0ba8905`; historical `342`-kernel baseline comparison measured on `b12828`).
- **AOT bundle:** `2,812` Triton AOT `.cubin` kernels (`--autotune-mode multi-config --autotune-top-k 3`, combining FlagGems `_iluvatar` + `ggml-flagos/providers/iluvatar/tools/kernels/`).
- **Workload:** `Qwen3-4B-f16.gguf` (`7.49 GiB`) and `Qwen3-4B-Q4_0-pure.gguf` (`2.11 GiB`), `long-ctx-4b` serving grid (`p ∈ {1024, 2048, 4096, 8192, 16384, 32768}`, `g = 1024`, `c ∈ {1, 2}`), `-ngl 999 -fa on -ub 1024 --cache-ram 0 --no-cache-prompt --override-kv qwen3.context_length=int:40960`, `cache_prompt=false`, `ignore_eos=true`, `temperature=0`, `stream=true`.

## 2. Key Optimization Stages

The seven `FLAGOS_ILUVATAR_*` environment variables below were experimental switches
used during optimization. Commit `485ffcb` removed them. Their names remain here
to document the experiments and have no effect on current dispatch.

1. **Quantized `Q4_0` & Small-`M` FP16 Projections (`tools/kernels/mentor_w4a16_words.py`, `q4_0_dequant_f16.py`, `f16_mv_small_m.py`):**
   - K-contiguous `Q4_0` load-time repacking + FP16-VALU dense `Q4_0` decode GEMV (`M <= 4`, `FLAGOS_ILUVATAR_W4_WORDS_V2`).
   - 2-step `dequant_q4_0_f16` + `linear_f16` prefill (`FLAGOS_ILUVATAR_Q4_DEQUANT_PREFILL`), replacing `fused_moe_kernel_gptq_awq` for dense prefill.
   - Warp-specialized small-`M` (`M = 1, 2`) FP16/BF16 GEMV (`FLAGOS_ILUVATAR_MV_WS`).
2. **CoreX SME & Constexpr Unit Strides for AOT GEMM (`tools/compile_kernels.py`):**
   - Fixed Triton 3.6.0 `ASTSource` AOT parity with Python JIT by passing `i32` strides, `constexpr` unit inner strides, `tt.divisibility` attributes, and `options["use_sme"]`.
   - Cut 36-layer `linear_f16` (`M = 1024`) from `895.8 ms` to `92.3 ms` (`9.71x`, `80.4 TFLOPS` = `85.0%` of peak).
3. **GQA-Grouped Masked Split-KV Decode & Scheduled Prefill FlashAttention v2 (`tools/kernels/masked_attn_decode_splitk.py`):**
   - Replaced per-Q-head decode with GQA-grouped `tl.dot` Split-KV decode (`FLAGOS_ILUVATAR_ATTN_GQA`), cutting decode KV slope `29.8x–31.0x` vs. pre-optimization `main` (`342`-kernel bundle) (`17.95 → 0.60 ms/1k` at `c = 1`, `35.59 → 1.15 ms/1k` at `c = 2`).
   - Added 2-stage mask tile classifier/scheduler (`attn_mask_classify_v2` + `attn_mask_schedule_v2`) + direct-transposed-K (`dirKT`) CoreX-SME prefill FlashAttention v2 (`FLAGOS_ILUVATAR_ATTN_PREFILL_V2`), cutting 36-layer prefill attention at `n_kv = 16384` from `1,962 ms` to `202.4 ms` (`9.73x`).
4. **Contiguous Elementwise Fast Paths & Graph-Plan Reuse (`tools/kernels/contig_elemwise.py`, `core/flagos-iluvatar-ops.cpp`):**
   - Added contiguous 1D flat / row-broadcast kernels for `CPY`, `MUL`, `ADD`, and `SWIGLU` (`FLAGOS_ILUVATAR_CONTIG_ELEMWISE`), cutting combined 4-op `rows = 1024` time from `185.45 ms` to `29.24 ms` (`6.34x`).
   - Added graph-plan reuse (`FLAGOS_ILUVATAR_PLAN_CACHE_REUSE`) with byte-range write-overlap invalidation to reuse `F32 -> F16` activation casts across fan-out projections (`321 → 214` calls/chunk, `14.95 → 7.64–8.11 ms`) and `KQ_mask` prefill schedules across all 36 layers (`36+36 → 1+1` launches, `7.18 → 0.23 ms` at `n_kv = 16384`).
   - Indexed kernel lookup by `(op, variant)` in `flagos-iluvatar-ops.cpp` to eliminate plan-cache miss scan overhead, and added incremental `--filter-id` / `--update-bundle` support in `compile_kernels.py`.

## 3. CoreX `ivcore11` / Triton 3.6.0 AOT Engineering Rules

1. Always verify `ASTSource` AOT parity against Python JIT (`i32` strides, `constexpr` unit strides, `tt.divisibility`, and `options["use_sme"]`).
2. Avoid `tl.trans()` on `tl.dot()` operands loaded from global memory; load transposed directly (`dirKT`).
3. Keep scalar base advances separate from 2D tile offsets to preserve CoreX SME and contiguity analysis.
4. Keep shared memory `<= 65,536 B` (`64 KiB`) to sustain `2 CTAs/SM` on BI-V150's `128 KiB/SM` shared memory.
5. Hoist data-dependent mask branching out of `tl.dot` loops into lightweight tile-schedule kernels (`ZeroRange` + `PartialIdx`).
6. Order GQA grids head-first (`(Hq, n_q_blocks)`) for L2 reuse.

## 4. End-to-End 24-Row `llama-server` Results (`long-ctx-4b`, `--server-ub 1024`)

All `24/24` runs passed (`Cold OK = PASS`, `37/37` layers offloaded, `Graph Splits = [2]`). Peak VRAM and startup:
- `Qwen3-4B-f16`: `c = 1` `12,972 MiB` (`5.0 s`), `c = 2` `17,760 MiB` (`5.0 s`).
- `Qwen3-4B-Q4_0-pure`: `c = 1` `7,474 MiB` (`4.0 s`), `c = 2` `12,262 MiB` (`4.0 s`).

Speedup columns compare against historical pre-optimization `main` (`342`-kernel AOT bundle on `b12828`) on the same BI-V150 hardware, so they reflect combined kernel optimizations and the `b12828 -> b13186` `llama.cpp` bump rather than kernel-only isolation.

| Model | `c` | Prompt | Rep | TTFT p50 / p95 (ms) | TTFT vs `342`-kernel | TPOT p50 (ms) | TPOT vs `342`-kernel | ITL p50 / p95 / p99 (ms) | E2E p50 (ms) | Per-Req (`t/s`) | Total Out (`t/s`) | Decode BW (`%` of `588.8 GB/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B-f16` | 1 | 1024 | 3 | `180.8 / 257.0` | `12.18x` | `20.77` | `2.66x` | `20.74 / 20.96 / 21.20` | `21434.3` | `48.14` | `47.77` | `398.0 GB/s` (`67.6%`) |
| `Qwen3-4B-f16` | 1 | 2048 | 3 | `448.0 / 569.5` | `10.21x` | `21.37` | `3.41x` | `21.30 / 21.55 / 22.08` | `22238.8` | `46.80` | `46.04` | `393.8 GB/s` (`66.9%`) |
| `Qwen3-4B-f16` | 1 | 4096 | 2 | `885.1 / 952.0` | `11.14x` | `22.48` | `4.82x` | `22.44 / 22.68 / 23.11` | `23877.2` | `44.46` | `42.73` | `387.8 GB/s` (`65.9%`) |
| `Qwen3-4B-f16` | 1 | 8192 | 2 | `1704.3 / 2149.9` | `13.29x` | `24.69` | `7.25x` | `24.69 / 24.96 / 25.07` | `27064.1` | `40.34` | `37.36` | `377.6 GB/s` (`64.1%`) |
| `Qwen3-4B-f16` | 1 | 16384 | 1 | `4307.2 / 4307.2` | `13.23x` | `30.34` | `10.60x` | `30.27 / 30.52 / 30.72` | `35340.2` | `32.96` | `28.97` | `347.1 GB/s` (`58.9%`) |
| `Qwen3-4B-f16` | 1 | 32768 | 1 | `12176.2 / 12176.2` | `13.36x` | `39.63` | `15.41x` | `39.55 / 39.80 / 40.71` | `52714.2` | `25.24` | `19.42` | `326.7 GB/s` (`55.5%`) |
| `Qwen3-4B-f16` | 2 | 1024 | 3 | `701.3 / 815.5` | `6.18x` | `24.87` | `4.52x` | `24.88 / 25.26 / 25.45` | `26149.1` | `40.20` | `78.30` | `341.5 GB/s` (`58.0%`) |
| `Qwen3-4B-f16` | 2 | 2048 | 3 | `795.5 / 1448.4` | `5.76x` | `26.06` | `5.67x` | `25.99 / 26.43 / 26.84` | `27771.7` | `37.72` | `73.58` | `337.5 GB/s` (`57.3%`) |
| `Qwen3-4B-f16` | 2 | 4096 | 2 | `1046.5 / 1955.5` | `9.42x` | `28.39` | `7.69x` | `28.31 / 28.67 / 30.42` | `30575.2` | `34.41` | `66.06` | `331.0 GB/s` (`56.2%`) |
| `Qwen3-4B-f16` | 2 | 8192 | 2 | `2416.1 / 4431.0` | `9.37x` | `32.95` | `10.90x` | `32.84 / 33.34 / 39.76` | `37409.9` | `28.88` | `53.69` | `321.9 GB/s` (`54.7%`) |
| `Qwen3-4B-f16` | 2 | 16384 | 1 | `4758.2 / 9360.3` | `11.98x` | `43.16` | `14.89x` | `43.28 / 43.76 / 49.80` | `53224.4` | `21.11` | `38.26` | `301.7 GB/s` (`51.2%`) |
| `Qwen3-4B-f16` | 2 | 32768 | 1 | `12479.5 / 25286.2` | `13.03x` | `60.78` | `19.96x` | `60.92 / 61.83 / 68.55` | `86769.0` | `13.77` | `23.41` | `293.7 GB/s` (`49.9%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 1024 | 3 | `323.0 / 334.1` | `8.17x` | `12.78` | `11.14x` | `12.80 / 12.99 / 13.42` | `13410.8` | `78.23` | `76.34` | `195.0 GB/s` (`33.1%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 2048 | 3 | `409.0 / 440.3` | `13.55x` | `13.36` | `11.97x` | `13.37 / 13.55 / 13.69` | `14081.4` | `74.82` | `72.70` | `197.8 GB/s` (`33.6%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 4096 | 2 | `845.6 / 1003.1` | `13.71x` | `14.49` | `13.48x` | `14.51 / 14.70 / 15.21` | `15717.3` | `68.79` | `64.66` | `203.2 GB/s` (`34.5%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 8192 | 2 | `2081.0 / 2140.8` | `12.54x` | `16.74` | `15.89x` | `16.73 / 16.95 / 17.03` | `19208.5` | `59.61` | `53.03` | `212.0 GB/s` (`36.0%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 16384 | 1 | `4643.6 / 4643.6` | `13.84x` | `22.32` | `18.32x` | `22.28 / 22.50 / 22.68` | `27479.4` | `44.80` | `37.25` | `213.1 GB/s` (`36.2%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 32768 | 1 | `13947.2 / 13947.2` | `12.76x` | `31.58` | `22.13x` | `31.49 / 31.84 / 32.29` | `46250.9` | `31.67` | `22.13` | `227.1 GB/s` (`38.6%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 1024 | 3 | `512.7 / 621.2` | `10.16x` | `19.42` | `8.94x` | `19.43 / 19.80 / 19.95` | `20385.0` | `51.49` | `100.43` | `140.0 GB/s` (`23.8%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 2048 | 3 | `652.2 / 1123.4` | `8.38x` | `20.64` | `10.12x` | `20.63 / 20.97 / 21.52` | `22014.0` | `47.73` | `92.83` | `146.3 GB/s` (`24.9%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 4096 | 2 | `1614.2 / 2793.2` | `7.24x` | `22.85` | `12.22x` | `22.87 / 23.23 / 24.03` | `25361.3` | `42.19` | `78.25` | `158.6 GB/s` (`26.9%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 8192 | 2 | `2320.6 / 4415.9` | `11.28x` | `27.27` | `15.42x` | `27.29 / 27.66 / 32.58` | `31912.0` | `34.30` | `63.47` | `177.2 GB/s` (`30.1%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 16384 | 1 | `4556.8 / 9532.7` | `14.02x` | `37.74` | `18.68x` | `37.90 / 38.34 / 44.70` | `47918.2` | `23.59` | `42.53` | `192.1 GB/s` (`32.6%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 32768 | 1 | `13316.8 / 27210.9` | `13.27x` | `55.29` | `23.10x` | `55.50 / 56.38 / 63.33` | `83216.5` | `14.64` | `24.44` | `218.5 GB/s` (`37.1%`) |

## 5. Historical Verification Gates

- **Host (macOS):** Pure C11 header check (`-std=c11 -Wall -Wextra -Wpedantic -Werror`), Release `ctest -L flagos`, ASan+UBSan `ctest -L flagos` (0 sanitizer / `PROT_NONE` diagnostics), and mock-driver `test-backend-ops` (`CPY`, `MUL`, `SWIGLU`, `ADD`).
- **BI-V150 (`2,812` kernels, `b13186`):** `flagos-check-iluvatar --expect-device`, `iluvatar_check.py` `test-backend-ops` (`4,073/4,073` PASS across 31 ops + 5 `PREC_SRC1` suites + 4 chained graphs), and `24/24` `long-ctx-4b` `llama-server` cold-start runs.

## 6. Historical BI-V150 model acceptance

Three earlier `iluvatar_check.py` runs on BI-V150 hardware passed **96/96 checks across seven model configurations**. Each configuration below identifies its shared run. Count each run once.

| Run | Configurations | Checks passed |
| --- | --- | ---: |
| A | Three Qwen3 0.6B variants | 40/40 |
| B | Two Qwen3 4B variants | 28/28 |
| C | OLMoE and Qwen3.5 0.8B | 28/28 |

These runs used CoreX 4.5.0, stock `llama.cpp b13186` and a multi-configuration bundle of **2,812** Triton AOT kernels (`multi-config top-k=3`) from `flag_gems==5.3.5`, `FlagGems-vllm` and local Triton kernels. The older single-configuration bundle had 342 kernels.

- **Operators.** FlagGems covered 31 operators and five `PREC_SRC1` cases. The operators were `ADD`, `MUL`, `DIV`, `CLAMP`, `RMS_NORM`, `NORM`, `L2_NORM`, `SWIGLU`, `SCALE`, `FILL`, `CPY`, `CONT`, `DUP`, `GET_ROWS`, `SET_ROWS`, `ROPE` (including `MROPE` and `IMROPE`), `SOFT_MAX`, `SUM_ROWS`, `ARGSORT`, `MUL_MAT` (F32, F16, BF16, W4A16 Q4_0 and W8A16 Q8_0), `MUL_MAT_ID` (dense and W4A16/W8A16 MoE), `FLASH_ATTN_EXT`, `GATED_DELTA_NET`, `SSM_CONV`, `SILU`, `SIGMOID`, `SOFTPLUS`, `GELU`, `GELU_ERF`, `RELU` and `CONCAT` (native or `_copy_kernel` fallback). Precision cases covered `MUL_MAT_PREC_SRC1_{BF16,BF16_SRC0,F32}` and `MUL_MAT_ID_PREC_SRC1_{BF16,F32}`.
- **Graphs.** Four chained cases covered `RMS_NORM_MUL_ADD`, `ADD_RMS_NORM`, `RMS_NORM_MUL_ROPE` and `ROPE_SET_ROWS`. Hardware `test-backend-ops` passed **4,073/4,073** cases on `b13186` and **3,751/3,751** on `b12828`. Host CI uses `ADD` for the `test-backend-ops` smoke check.
- **Linkage.** The `readelf -d` and `ldd` checks require a core free of vendor SDKs and a plugin linked directly only to `libcuda` among vendor libraries. Neither `libcublas` nor `libcudart` may appear even transitively.
- **Placement.** The runs reported `splits=['2']` with `-fa on/auto/off` and verified fallback when disabling `FLASH_ATTN_EXT` or `GATED_DELTA_NET`.
- **Quality and throughput.** PPL and KLD used a CPU reference. The `llama-bench` rates below used matching settings with `GGML_FLAGOS_AUTOTUNE_CACHE` enabled.
- **Serving.** The four-slot smoke check (`llama-server -np 4 --cache-reuse 256`) compared two rounds of serial requests for consistency. Section 4 separately reports long-context serving at `c = 1` and `c = 2`.

| Model | Type | Run | PPL change vs CPU (`-fa on` / `-fa auto`) | Mean KLD (512 tokens / `-ub 1`) | `llama-bench` (`pp128` / `tg128`) | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `Qwen3-0.6B-F16.gguf` | Dense FP16 | A | `+0.00%` (21.7322 vs 21.7321) / `-0.00%` | `0.000001` / `0.000000` | `10,911.20 t/s` / `199.07 t/s` | Graph capture `1.21x` (`199.78` vs `165.21 t/s`), four-slot serial smoke check |
| `Qwen3-4B-f16.gguf` | Dense FP16 | B | `+0.00%` (14.6582 vs 14.6579) / `+0.00%` | `0.000002` / `0.000001` | `1,952.18 t/s` / `51.44 t/s` | `splits=['2']`, four-slot serial smoke check |
| `Qwen3-0.6B-Q4_0-pure.gguf` | Dense `Q4_0` | A | `-0.13%` (24.5012 vs 24.5341) / `-0.13%` | `0.001519` / `0.001522` | `10,070.39 t/s` / `245.98 t/s` | Graph capture `1.31x` (`245.61` vs `187.82 t/s`), four-slot serial smoke check |
| `Qwen3-4B-Q4_0-pure.gguf` | Dense `Q4_0` | B | `+0.04%` (15.3267 vs 15.3202) / `+0.03%` | `0.000984` / `0.000986` | `1,552.78 t/s` / `86.09 t/s` | `splits=['2']`, four-slot serial smoke check |
| `Qwen3-0.6B-Q8_0.gguf` | Dense `Q8_0` | A | `+0.08%` (21.6725 vs 21.6550) / `+0.08%` | `0.001469` / `0.001474` | `1,699.86 t/s` / `32.01 t/s` | Graph capture `1.05x` (`32.17` vs `30.55 t/s`), 8-chunk PPL/KLD |
| `OLMoE-1B-7B-Q4_0-pure.gguf` | MoE `Q4_0` (`E=64, top_k=8`) | C | `+0.08%` (8.9711 vs 8.9638) / `+0.08%` | `0.006650` / `0.006717` | `797.09 t/s` / `169.80 t/s` | `splits=['2']`, `--chunks 4` |
| `Qwen3.5-0.8B-Q8_0.gguf` | Hybrid GDN `Q8_0` | C | `+0.18%` (16.2124 vs 16.1838) / `+0.18%` | `0.000844` / `0.000843` | `1,301.10 t/s` / `27.11 t/s` | `DISABLE_OPS=GATED_DELTA_NET` fallback and four-slot serial smoke check |

**Q4_0 model files.** A GGUF quantized with an importance matrix can promote early `ffn_down` tensors to `Q4_1` and `output.weight` to `Q6_K`. On this configuration those tensors fell back to the CPU and increased graph splits. Pure `Q4_0` weights produced with `llama-quantize --allow-requantize --pure <in.gguf> <out-pure.gguf> Q4_0` allowed full GPU offload (`splits=[2]`).
