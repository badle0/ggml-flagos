# Iluvatar BI-V150 Long-Context Serving Optimization Summary (2026-12)

## 1. Environment & Provenance

- **Hardware:** Iluvatar BI-V150 (`32 GiB` HBM, `ivcore11`, 16 SMs, `128 KiB` shared memory/SM; measured HBM copy ceiling `588.8 GB/s`, FP16 GEMM ceiling `94.6 TFLOPS`, ridge `160.7 FLOP/Byte`).
- **Software stack:** CoreX `4.5.0` (`libcuda.so` only, zero `libcublas`, zero `libcudart`), `torch==2.10.0+corex.4.5.0`, `triton==3.6.0`, `flag_gems==5.3.5` (`_iluvatar`), unmodified `llama.cpp` `b12828`.
- **AOT bundle:** `2,812` Triton AOT `.cubin` kernels (`--autotune-mode multi-config --autotune-top-k 3`, combining FlagGems `_iluvatar` + `ggml-flagos/providers/iluvatar/tools/kernels/`).
- **Workload:** `Qwen3-4B-f16.gguf` (`7.49 GiB`) and `Qwen3-4B-Q4_0-pure.gguf` (`2.11 GiB`), `long-ctx-4b` serving grid (`p ∈ {1024, 2048, 4096, 8192, 16384, 32768}`, `g = 1024`, `c ∈ {1, 2}`), `-ngl 999 -fa on -ub 1024 --cache-ram 0 --no-cache-prompt --override-kv qwen3.context_length=int:40960`, `cache_prompt=false`, `ignore_eos=true`, `temperature=0`, `stream=true`.

## 2. Key Optimization Stages

1. **Quantized `Q4_0` & Small-`M` FP16 Projections (`tools/kernels/mentor_w4a16_words.py`, `q4_0_dequant_f16.py`, `f16_mv_small_m.py`):**
   - K-contiguous `Q4_0` load-time repacking + FP16-VALU dense `Q4_0` decode GEMV (`M <= 4`, `FLAGOS_ILUVATAR_W4_WORDS_V2`).
   - 2-step `dequant_q4_0_f16` + `linear_f16` prefill (`FLAGOS_ILUVATAR_Q4_DEQUANT_PREFILL`), replacing `fused_moe_kernel_gptq_awq` for dense prefill.
   - Warp-specialized small-`M` (`M = 1, 2`) FP16/BF16 GEMV (`FLAGOS_ILUVATAR_MV_WS`).
2. **CoreX SME & Constexpr Unit Strides for AOT GEMM (`tools/compile_kernels.py`):**
   - Fixed Triton 3.6.0 `ASTSource` AOT parity with Python JIT by passing `i32` strides, `constexpr` unit inner strides, `tt.divisibility` attributes, and `options["use_sme"]`.
   - Cut 36-layer `linear_f16` (`M = 1024`) from `895.8 ms` to `92.3 ms` (`9.71x`, `80.4 TFLOPS` = `85.0%` of peak).
3. **GQA-Grouped Masked Split-KV Decode & Scheduled Prefill FlashAttention v2 (`tools/kernels/masked_attn_decode_splitk.py`):**
   - Replaced per-Q-head decode with GQA-grouped `tl.dot` Split-KV decode (`FLAGOS_ILUVATAR_ATTN_GQA`), cutting decode KV slope `29.8x–31.0x` vs. pre-optimization `main` (`342k`) (`17.95 → 0.60 ms/1k` at `c = 1`, `35.59 → 1.15 ms/1k` at `c = 2`).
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
- `Qwen3-4B-f16`: `c = 1` `12,962 MiB` (`5.0 s`), `c = 2` `17,750 MiB` (`5.0 s`).
- `Qwen3-4B-Q4_0-pure`: `c = 1` `7,464 MiB` (`4.0 s`), `c = 2` `12,252 MiB` (`4.0 s`).

Speedup columns compare against pre-optimization `main` (`342k` AOT bundle) on the same BI-V150 hardware.

| Model | `c` | Prompt | Rep | TTFT p50 / p95 (ms) | TTFT vs `342k` | TPOT p50 (ms) | TPOT vs `342k` | ITL p50 / p95 / p99 (ms) | E2E p50 (ms) | Per-Req (`t/s`) | Total Out (`t/s`) | Decode BW (`%` of `588.8 GB/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B-f16` | 1 | 1024 | 3 | `205.6 / 238.3` | `10.71x` | `20.73` | `2.66x` | `20.72 / 20.83 / 21.27` | `21412.7` | `48.24` | `47.81` | `398.7 GB/s` (`67.7%`) |
| `Qwen3-4B-f16` | 1 | 2048 | 3 | `405.2 / 508.8` | `11.29x` | `21.30` | `3.42x` | `21.30 / 21.41 / 21.69` | `22177.3` | `46.95` | `46.16` | `395.2 GB/s` (`67.1%`) |
| `Qwen3-4B-f16` | 1 | 4096 | 2 | `816.3 / 905.0` | `12.08x` | `22.38` | `4.84x` | `22.40 / 22.49 / 22.64` | `23713.9` | `44.68` | `43.01` | `389.6 GB/s` (`66.2%`) |
| `Qwen3-4B-f16` | 1 | 8192 | 2 | `1835.3 / 1855.6` | `12.34x` | `24.63` | `7.27x` | `24.65 / 24.75 / 24.90` | `27038.8` | `40.59` | `37.84` | `378.5 GB/s` (`64.3%`) |
| `Qwen3-4B-f16` | 1 | 16384 | 1 | `4266.7 / 4266.7` | `13.36x` | `30.18` | `10.66x` | `30.17 / 30.34 / 30.44` | `35141.4` | `33.13` | `29.13` | `348.9 GB/s` (`59.3%`) |
| `Qwen3-4B-f16` | 1 | 32768 | 1 | `12045.4 / 12045.4` | `13.51x` | `39.31` | `15.53x` | `39.21 / 39.55 / 39.62` | `52256.0` | `25.44` | `19.59` | `329.3 GB/s` (`55.9%`) |
| `Qwen3-4B-f16` | 2 | 1024 | 3 | `470.1 / 624.7` | `9.22x` | `24.72` | `4.55x` | `24.81 / 25.00 / 25.67` | `25752.9` | `40.46` | `79.51` | `343.5 GB/s` (`58.3%`) |
| `Qwen3-4B-f16` | 2 | 2048 | 3 | `542.5 / 957.9` | `8.44x` | `25.84` | `5.71x` | `25.99 / 26.11 / 26.36` | `27310.5` | `38.18` | `74.82` | `340.3 GB/s` (`57.8%`) |
| `Qwen3-4B-f16` | 2 | 4096 | 2 | `837.2 / 1772.2` | `11.78x` | `28.09` | `7.77x` | `28.18 / 28.31 / 31.75` | `30349.1` | `34.66` | `67.28` | `334.6 GB/s` (`56.8%`) |
| `Qwen3-4B-f16` | 2 | 8192 | 2 | `1762.4 / 3680.6` | `12.85x` | `32.51` | `11.05x` | `32.68 / 32.79 / 37.15` | `36797.0` | `29.22` | `55.44` | `326.2 GB/s` (`55.4%`) |
| `Qwen3-4B-f16` | 2 | 16384 | 1 | `4327.2 / 8919.0` | `13.17x` | `42.88` | `14.99x` | `43.05 / 43.42 / 49.57` | `52496.6` | `21.24` | `38.79` | `303.7 GB/s` (`51.6%`) |
| `Qwen3-4B-f16` | 2 | 32768 | 1 | `12035.2 / 25282.9` | `13.51x` | `60.30` | `20.12x` | `60.41 / 61.35 / 67.97` | `86281.4` | `13.78` | `23.54` | `296.1 GB/s` (`50.3%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 1024 | 3 | `213.6 / 215.9` | `12.36x` | `12.78` | `11.14x` | `12.80 / 12.88 / 13.08` | `13283.0` | `78.27` | `77.07` | `195.0 GB/s` (`33.1%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 2048 | 3 | `412.3 / 430.5` | `13.44x` | `13.32` | `12.01x` | `13.35 / 13.44 / 13.50` | `14041.6` | `75.06` | `72.90` | `198.4 GB/s` (`33.7%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 4096 | 2 | `868.9 / 890.1` | `13.34x` | `14.44` | `13.52x` | `14.49 / 14.59 / 14.65` | `15643.3` | `69.00` | `65.13` | `203.9 GB/s` (`34.6%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 8192 | 2 | `1843.0 / 1936.5` | `14.16x` | `16.72` | `15.91x` | `16.75 / 16.84 / 16.90` | `18956.0` | `59.78` | `53.75` | `212.2 GB/s` (`36.0%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 16384 | 1 | `4604.1 / 4604.1` | `13.96x` | `22.21` | `18.41x` | `22.18 / 22.37 / 22.46` | `27320.1` | `45.03` | `37.47` | `214.2 GB/s` (`36.4%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 32768 | 1 | `12597.6 / 12597.6` | `14.12x` | `31.47` | `22.21x` | `31.38 / 31.69 / 31.77` | `44791.7` | `31.78` | `22.85` | `227.9 GB/s` (`38.7%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 1024 | 3 | `427.1 / 641.5` | `12.19x` | `19.35` | `8.97x` | `19.48 / 19.60 / 19.96` | `20309.0` | `51.66` | `100.72` | `140.5 GB/s` (`23.9%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 2048 | 3 | `588.8 / 1058.4` | `9.28x` | `20.53` | `10.17x` | `20.65 / 20.79 / 21.54` | `21839.0` | `47.91` | `93.58` | `147.1 GB/s` (`25.0%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 4096 | 2 | `1001.7 / 1937.6` | `11.66x` | `22.78` | `12.26x` | `22.88 / 23.04 / 23.88` | `24994.5` | `42.47` | `81.12` | `159.1 GB/s` (`27.0%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 8192 | 2 | `1951.8 / 3980.1` | `13.41x` | `27.13` | `15.50x` | `27.32 / 27.43 / 32.05` | `31620.0` | `34.48` | `64.55` | `178.1 GB/s` (`30.2%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 16384 | 1 | `4626.6 / 9545.0` | `13.81x` | `37.51` | `18.79x` | `37.71 / 38.07 / 43.96` | `47699.8` | `23.75` | `42.73` | `193.2 GB/s` (`32.8%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 32768 | 1 | `12817.0 / 26888.4` | `13.79x` | `54.98` | `23.23x` | `55.13 / 56.06 / 62.32` | `82565.9` | `14.67` | `24.63` | `219.7 GB/s` (`37.3%`) |

## 5. Verification Gates

- **Host (macOS):** Pure C11 header check (`-std=c11 -Wall -Wextra -Wpedantic -Werror`), Release `ctest -L flagos`, ASan+UBSan `ctest -L flagos` (0 sanitizer / `PROT_NONE` diagnostics), and mock-driver `test-backend-ops` (`CPY`, `MUL`, `SWIGLU`, `ADD`).
- **BI-V150 (`2,812` kernels):** `flagos-check-iluvatar --expect-device`, `test-backend-ops -b FlagOS:Iluvatar:0`, and `24/24` `long-ctx-4b` `llama-server` cold-start runs.
