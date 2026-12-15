# Iluvatar BI-V150 Multi-Config and Commit 1 W4A16 `_words` Experimental Benchmark Report (2026-12-15)

This report records directly observed measurements on Iluvatar BI-V150 (`32 GiB`, `ivcore11`, CoreX 4.5.0) on experimental branch `exp/iluvatar-mentor-w4a16` (`llama.cpp` pinned at `b13186`, commit `d3178706c44cca43ac5f4c37b60715f9aa254938`).

- **Commit 1:** `9b53f18` (`feat(iluvatar): port mentor W4A16 _words decode kernel (M=1..4) and K-contiguous Q4_0 layout`)
- **Correctness check on BI-V150:** `test-backend-ops` (`MUL_MAT,MUL_MAT_ID`) `2/2 backends passed`

---

## 1. Measured BI-V150 Hardware Ceilings

Hardware: Iluvatar BI-V150 (`32 GiB`, `ivcore11`, CoreX 4.5.0).

| Metric | Workload | Measured Value | Notes |
| :--- | :--- | :---: | :--- |
| HBM copy bandwidth | PyTorch `512 MiB` R+W | `588.8 GB/s` | Reference bandwidth ceiling for utilization percentages below |
| FP16 GEMM throughput | `torch`/cuBLAS `4096^3` | `94.6 TFLOPS` | Ridge point `160.7 FLOP/Byte` |
| FP16 GEMM (`Qwen3-4B` prefill shape) | `torch`/cuBLAS `M=512, 9728x2560` | `0.367 ms` (`69.6 TFLOPS`) | `73.5%` of `94.6 TFLOPS` |

---

## 2. Isolated Single-Op Python Microbenchmarks (`Qwen3-4B` Shapes)

Measured via `triton.testing.do_bench`. Bandwidth percentages are relative to the measured `588.8 GB/s` HBM copy ceiling.

### 2.1 W4A16 Decode (`M = 1`)

| Shape | Current `gptq_awq` | Mentor `_words [bn8_w64_nw4]` | Mentor `_direct [bn2_b128_nw4]` | Mentor `_dot` |
| :--- | :--- | :--- | :--- | :--- |
| `q/o_proj (2560x2560)` | `169.7 us` (`21.7 GB/s`, `3.7%`) | `26.9 us` (`137.1 GB/s`, `23.3%`, `6.31x`) | `46.2 us` (`79.8 GB/s`, `13.6%`) | `[bn32_bk64_nw2]`: `107.6 us` (`34.3 GB/s`, `5.8%`) |
| `gate/up (9728x2560)` | `247.3 us` (`56.6 GB/s`, `9.6%`) | `82.8 us` (`169.1 GB/s`, `28.7%`, `2.99x`) | `140.3 us` (`99.9 GB/s`, `17.0%`) | `[bn64_bk32_nw4]`: `189.2 us` (`74.0 GB/s`, `12.6%`) |
| `down_proj (2560x9728)` | `619.5 us` (`22.6 GB/s`, `3.8%`) | `82.5 us` (`169.7 GB/s`, `28.8%`, `7.51x`) | `146.4 us` (`95.7 GB/s`, `16.3%`) | `[bn64_bk32_nw4]`: `395.9 us` (`35.4 GB/s`, `6.0%`) |
| `lm_head (151936x2560)` | `3279.2 us` (`66.7 GB/s`, `11.3%`) | `1090.3 us` (`200.7 GB/s`, `34.1%`, `3.01x`) | — | — |

### 2.2 W4A16 Prefill (`M = 512, 9728x2560`)

| Kernel & Weight Layout | Latency | Throughput | Delta |
| :--- | :---: | :---: | :---: |
| `gptq_awq [1, K/2, N]` | `2.522 ms` | `10.11 TFLOPS` | baseline |
| `gptq_awq [1, N, K/2]` | `2.011 ms` | `12.68 TFLOPS` | `+25.4%` |

### 2.3 FP16 Prefill (`M = 512, 9728x2560`)

- Mentor `qwen4_tle_gemm`: failed to compile (`iluvatar TLE alloc does not support nv_mma_shared_layout=True`).

### 2.4 Decode Attention (`Q = 1, Hq = 32, Hkv = 8, D = 128`)

Kernel: upstream `FlagGems` `flash_api.mha_fwd` Split-KV.

| KV Length | Latency / Layer | Latency / 36 Layers | Effective BW | % of `588.8 GB/s` |
| :---: | :---: | :---: | :---: | :---: |
| `kv=1024` | `135.2 us/L` | `4.87 ms/36L` | `31.0 GB/s` | `5.3%` |
| `kv=4096` | `446.6 us/L` | `16.08 ms/36L` | `37.6 GB/s` | `6.4%` |
| `kv=16384` | `1687.4 us/L` | `60.75 ms/36L` | `39.8 GB/s` | `6.8%` |
| `kv=32768` | `3344.8 us/L` | `120.41 ms/36L` | `40.1 GB/s` | `6.8%` |

---

## 3. End-to-End `llama-bench` Progression

Flags: `-ngl 999 -fa 1 -ub 128 -p 128,512 -n 128 -r 3`.

| Model (Size) | Configuration (Kernel Count) | `pp128` (t/s) | `pp512` (t/s) | `tg128` (t/s) | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Qwen3-4B-f16` (`7.49 GiB`) | `offline` (`236k`) | `468.75` | `456.22` | `32.06` | — |
| `Qwen3-4B-f16` (`7.49 GiB`) | `multi-config` (`906k`) | `624.27` (`+33.2%`) | `570.76` (`+25.1%`) | `33.31` (`+3.9%`) | `tg128`: `268.2 GB/s` (`45.6%` of `588.8 GB/s`) |
| `Qwen3-4B-Q4_0-pure` (`2.11 GiB`) | `offline` (`342k`) | `269.29` | `269.45` | `8.46` | — |
| `Qwen3-4B-Q4_0-pure` (`2.11 GiB`) | `multi-config` (`906k`) | `335.41` (`+24.6%`) | `320.44` (`+18.9%`) | `9.25` (`+9.3%`) | `tg128`: `21.0 GB/s` (`3.57%` of `588.8 GB/s`) |
| `Qwen3-4B-Q4_0-pure` (`2.11 GiB`) | Commit 1 `_words + [E,N,K/2] + mc` (`942k`, `9b53f18`) | `464.45` (`1.72x` vs off, `+38.5%` vs mc) | `416.25` (`1.54x` vs off, `+29.9%` vs mc) | `42.19` (`23.70 ms/tok`, `4.99x` vs off, `4.56x` vs mc, `1.27x` faster than F16 `mc`) | `pp128`: `3.37-3.73 TFLOPS` (`3.6-4.0%`); `pp512`: `3.02-3.35 TFLOPS` (`3.2-3.5%`); `tg128`: `96.0 GB/s` (`16.3%` of `588.8 GB/s`); `test-backend-ops` `MUL_MAT,MUL_MAT_ID` `2/2 backends passed` |

---

## 4. End-to-End `llama-server` Progression

Flags: `-ngl 999 -fa on -ub 512 --cache-ram 0 --no-cache-prompt`, `gen=128`, `r=3`, `Cold OK=PASS`.

### 4.1 `multi-config` (`906k`) Baseline (`Qwen3-4B-f16` and `Qwen3-4B-Q4_0-pure`)

| Model | Concurrency (`c`) | Prompt (`p`) | TTFT (ms) | TPOT (ms) | Agg (t/s) | Cold OK |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-4B-f16` (`mc`) | `1` | `128` | `235.0/240.1` | `30.41` | `31.29` | `PASS` |
| `Qwen3-4B-f16` (`mc`) | `1` | `512` | `679.3/1086.9` | `38.94` | `22.75` | `PASS` |
| `Qwen3-4B-f16` (`mc`) | `1` | `2048` | `2986.0/3526.0` | `65.45` | `11.33` | `PASS` |
| `Qwen3-4B-f16` (`mc`) | `4` | `128` | `735.2/1287.9` | `70.13` | `50.73` | `PASS` |
| `Qwen3-4B-f16` (`mc`) | `4` | `512` | `2677.4/3809.6` | `101.30` | `33.63` | `PASS` |
| `Qwen3-4B-f16` (`mc`) | `4` | `2048` | `10297.1/14341.4` | `174.76` | `14.49` | `PASS` |
| `Qwen3-4B-Q4_0-pure` (`mc`) | `1` | `128` | `603.0/610.6` | `108.50` | `8.90` | `PASS` |
| `Qwen3-4B-Q4_0-pure` (`mc`) | `1` | `512` | `1508.1/1733.7` | `117.14` | `7.81` | `PASS` |
| `Qwen3-4B-Q4_0-pure` (`mc`) | `1` | `2048` | `5466.1/5560.4` | `143.63` | `5.40` | `PASS` |
| `Qwen3-4B-Q4_0-pure` (`mc`) | `4` | `128` | `1502.5/2353.7` | `119.86` | `29.35` | `PASS` |
| `Qwen3-4B-Q4_0-pure` (`mc`) | `4` | `512` | `5170.4/5958.3` | `146.66` | `21.20` | `PASS` |
| `Qwen3-4B-Q4_0-pure` (`mc`) | `4` | `2048` | `17321.3/24048.6` | `227.84` | `9.90` | `PASS` |

### 4.2 Commit 1 `Qwen3-4B-Q4_0-pure` (`942k`, `_words + mc`, `9b53f18`)

- **Placement:** `-ngl 999`
- **Startup & Peak VRAM:**
  - `c=1`: Peak VRAM `2854 MiB`, Startup `3.0s` (vs. prior `9.0-10.5s`)
  - `c=4`: Peak VRAM `3966 MiB`, Startup `3.5s` (vs. prior `9.0-10.5s`)

| Concurrency (`c`) | Prompt (`p`) | Startup | Peak VRAM | Cold OK | TTFT (ms) | SrvP (ms) | TPOT (ms) | ITL (ms) | E2E (ms) | PerReq (t/s) | Agg (t/s) | Effective BW / Speedup |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `1` | `128` | `3.0s` | `2854 MiB` | `PASS` | `379.3/464.0` | `378.1` | `24.00` | `23.86/23.93/31.48` | `3427.6` | `41.66` | `37.33` | `4.56x` vs off, `4.19x` vs mc; `95.6 GB/s` (`16.2%`) |
| `1` | `512` | `3.0s` | `2854 MiB` | `PASS` | `1165.4/1612.6` | `1163.8` | `32.60` | `32.44/32.55/40.21` | `5306.2` | `30.67` | `24.12` | `72.1 GB/s` (`12.2%`) |
| `1` | `2048` | `3.0s` | `2854 MiB` | `PASS` | `4899.9/5309.7` | `4896.6` | `59.12` | `58.96/59.13/66.96` | `12408.2` | `16.91` | `10.31` | `43.6 GB/s` (`7.4%`) |
| `4` | `128` | `3.5s` | `3966 MiB` | `PASS` | `1257.9/1805.3` | `854.9` | `73.89` | `71.26/71.48/81.82` | `10641.6` | `13.53` | `48.10` | `32.2 GB/s` (`5.5%`) |
| `4` | `512` | `3.5s` | `3966 MiB` | `PASS` | `4750.3/5709.2` | `4155.2` | `97.40` | `97.22/97.39/108.05` | `17198.5` | `10.27` | `29.76` | `26.7 GB/s` (`4.5%`) |
| `4` | `2048` | `3.5s` | `3966 MiB` | `PASS` | `16792.0/22861.8` | `6067.6` | `175.60` | `175.24/175.46/285.74` | `42580.9` | `4.64` | `11.97` | `20.0 GB/s` (`3.4%`) |

### 4.3 Observed Remaining Bottlenecks

- **`c=1`:** KV slope is `18.73 ms/1k` (`1.34%` of `588.8 GB/s`) vs. non-KV `d=0` TPOT `20.49 ms`.
- **`c=4`:** KV slope is `54.25 ms/1k` and non-KV `d=0` TPOT is `63.72 ms` (`3.11x` of `c=1` due to `route = program_id(1)` reloading weights 4x).


---

## 5. Commit 2: Masked Split-KV Decode FlashAttention Results (`81ce280`, `1803k` `multi-config`)

- **Commit 2:** `81ce280` (`feat(iluvatar): add masked Split-KV decode FlashAttention (Q_CTX=1..8)`)
- **Kernel bundle:** `/root/flagos-iluvatar-kernels-c2-mc` (`1803` AOT kernels, `autotune=multi-config`, `top-k=3`, `commit=pkg-5.3.5`)
- **Correctness check on BI-V150:**
  - `test-backend-ops -b FlagOS:Iluvatar:0 -o FLASH_ATTN_EXT`: `455/456` on initial cold-cache sweep (all Commit 2 decode `nb <= 8` cases passed); the single prefill case (`nb=320, g=8, kv=1024, mask=1`, Route 2 `_attn_fwd`) passed `7/7` isolated re-runs (`5/5` cold-cache + `2/2` warm/`AUTOTUNE=off`).

### 5.1 `llama-bench` Depth Scaling (`-ngl 999 -fa 1 -ub 128 -p 0 -n 32 -r 1`)

| Model | Test | Earlier `offline` (`t/s`) | Commit 2 (`t/s`) | Commit 2 (`ms/tok`) | Speedup vs. `offline` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Qwen3-4B-Q4_0-pure` (`2.11 GiB`) | `tg32` (`d=0`) | `8.46` (`tg128`) | `51.75` | `19.32` | `6.12x` |
| `Qwen3-4B-Q4_0-pure` | `tg32 @ d1024` | `7.36` | `45.12` | `22.16` | `6.13x` |
| `Qwen3-4B-Q4_0-pure` | `tg32 @ d4096` | `5.30` | `34.33` | `29.13` | `6.48x` |
| `Qwen3-4B-Q4_0-pure` | `tg32 @ d16384` | — | `18.42` | `54.29` | — |
| `Qwen3-4B-Q4_0-pure` | `tg32 @ d32768` | — | `11.55` | `86.58` | — |
| `Qwen3-4B-f16` (`7.49 GiB`) | `tg32` (`d=0`) | `32.06` (`tg128`) | `39.82` | `25.11` | `1.24x` |
| `Qwen3-4B-f16` | `tg32 @ d1024` | `20.36` | `35.77` | `27.96` | `1.76x` |
| `Qwen3-4B-f16` | `tg32 @ d4096` | `9.76` | `28.74` | `34.79` | `2.94x` |
| `Qwen3-4B-f16` | `tg32 @ d16384` | — | `16.76` | `59.67` | — |
| `Qwen3-4B-f16` | `tg32 @ d32768` | — | `10.92` | `91.58` | — |

### 5.2 Exact Commit 2 vs. Commit 1 A/B (`Qwen3-4B-Q4_0-pure`, Same Binary & Bundle)

- Short-context (`-p 128,512 -n 128 -r 3`):
  - `pp128`: `464.45 ± 11.67` (Commit 1) vs. `448.93 ± 36.89` (Commit 2, `-3.3%`, within spread)
  - `pp512`: `416.25 ± 13.87` (Commit 1) vs. `404.54 ± 16.49` (Commit 2, `-2.8%`, within spread)
  - `tg128`: `42.19 ± 0.06` (`23.70 ms`) → **`51.72 ± 0.09 t/s`** (`19.33 ms`, **`+22.6%`**, `117.2 GB/s` = `19.9%` of `588.8 GB/s`)
- Depth A/B (`FLAGOS_ILUVATAR_ATTN_SPLITK_MAX_Q=0` vs. default `8`, `-p 0 -n 32 -d 0,1024,4096 -r 1`):

| Test | `offline` (`342k`) | Commit 1 (`MAX_Q=0`) | Commit 2 (`MAX_Q=8`) | Commit 2 vs. Commit 1 | Cumulative vs. `offline` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `tg32` (`d=0`) | `8.46` (`tg128`) | `41.84` (`23.90 ms`) | `51.75` (`19.32 ms`) | `1.24x` (`-4.58 ms`) | `6.12x` |
| `tg32 @ d1024` | `7.36` (`135.92 ms`) | `23.83` (`41.96 ms`) | `45.12` (`22.16 ms`) | `1.89x` (`-19.80 ms`) | `6.13x` |
| `tg32 @ d4096` | `5.30` (`188.84 ms`) | `10.45` (`95.69 ms`) | `34.33` (`29.13 ms`) | `3.29x` (`-66.56 ms`) | `6.48x` |

### 5.3 Long-Context `llama-server` (`long-ctx-4b`, `p = 1k..32k`, `g = 1024`, `c = 1, 2`)

Flags: `-ngl 999 -fa on -ub 512 --cache-ram 0 --no-cache-prompt --override-kv qwen3.context_length=int:40960`, `cache_prompt=false`, `ignore_eos=true`, `temperature=0`, `stream=true`. All `24/24` runs: `Cold OK = PASS`, `37/37` layers offloaded, `Graph Splits = [2]`.

- **Startup & Peak VRAM:**
  - `Qwen3-4B-f16`: `c1` `n_ctx=34048`, `12892 MiB`, `4.5 s`; `c2` `n_ctx=68096`, `17688 MiB`, `4.5 s`
  - `Qwen3-4B-Q4_0-pure`: `c1` `n_ctx=34048`, `7378 MiB`, `3.5 s` (vs. `9.0 s`); `c2` `n_ctx=68096`, `12162 MiB`, `3.5 s` (vs. `9.5 s`)

| Model | `c` | Prompt | Rep | TTFT p50 / p95 (ms) | TPOT p50 (ms) | ITL p50 / p95 / p99 (ms) | E2E p50 (ms) | Per-Req (`t/s`) | Total Out (`t/s`) | TPOT Speedup vs. `offline` | Decode BW (`%` of `588.8 GB/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B-f16` | 1 | 1024 | 3 | `1561.5 / 1965.3` | `28.54` | `28.65 / 29.27 / 29.53` | `30742.6` | `35.03` | `33.30` | `1.94x` | `289.7 GB/s` (`49.2%`) |
| `Qwen3-4B-f16` | 1 | 2048 | 3 | `3180.3 / 3329.6` | `30.73` | `30.87 / 31.49 / 31.57` | `34630.0` | `32.54` | `29.57` | `2.37x` | `274.0 GB/s` (`46.5%`) |
| `Qwen3-4B-f16` | 1 | 4096 | 2 | `6986.3 / 7371.8` | `35.04` | `35.40 / 35.51 / 35.58` | `42835.0` | `28.52` | `23.68` | `3.09x` | `248.9 GB/s` (`42.3%`) |
| `Qwen3-4B-f16` | 1 | 8192 | 2 | `16553.0 / 18426.9` | `43.49` | `43.85 / 43.98 / 44.05` | `61041.9` | `22.98` | `16.27` | `4.12x` | `214.4 GB/s` (`36.4%`) |
| `Qwen3-4B-f16` | 1 | 16384 | 1 | `52306.1 / 52306.1` | `59.39` | `59.34 / 59.50 / 59.65` | `113062.6` | `16.84` | `9.06` | `5.42x` | `177.4 GB/s` (`30.1%`) |
| `Qwen3-4B-f16` | 1 | 32768 | 1 | `168663.9 / 168663.9` | `91.28` | `91.28 / 91.70 / 91.89` | `262043.3` | `10.96` | `3.91` | `6.69x` | `141.9 GB/s` (`24.1%`) |
| `Qwen3-4B-f16` | 2 | 1024 | 3 | `2810.7 / 3028.9` | `60.24` | `60.56 / 61.70 / 61.90` | `64432.5` | `16.60` | `31.78` | `1.87x` | `141.0 GB/s` (`24.0%`) |
| `Qwen3-4B-f16` | 2 | 2048 | 3 | `3293.5 / 7209.8` | `64.76` | `64.71 / 66.08 / 66.25` | `72490.8` | `14.76` | `28.22` | `2.28x` | `135.8 GB/s` (`23.1%`) |
| `Qwen3-4B-f16` | 2 | 4096 | 2 | `7004.7 / 14231.0` | `72.71` | `73.52 / 73.77 / 74.55` | `88448.8` | `12.56` | `23.12` | `3.00x` | `129.3 GB/s` (`22.0%`) |
| `Qwen3-4B-f16` | 2 | 8192 | 2 | `16468.9 / 34075.9` | `88.76` | `89.61 / 89.97 / 97.25` | `124044.6` | `9.52` | `16.40` | `4.05x` | `119.5 GB/s` (`20.3%`) |
| `Qwen3-4B-f16` | 2 | 16384 | 1 | `44495.5 / 92399.7` | `118.39` | `118.71 / 118.91 / 128.35` | `212955.8` | `6.07` | `9.59` | `5.43x` | `110.0 GB/s` (`18.7%`) |
| `Qwen3-4B-f16` | 2 | 32768 | 1 | `137787.0 / 287474.1` | `177.97` | `179.13 / 179.55 / 245.35` | `467973.0` | `3.10` | `4.36` | `6.82x` | `100.3 GB/s` (`17.0%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 1024 | 3 | `2445.5 / 2770.3` | `22.73` | `22.84 / 23.46 / 24.18` | `25686.4` | `44.00` | `39.86` | `6.26x` | `109.6 GB/s` (`18.6%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 2048 | 3 | `5013.3 / 5031.3` | `24.89` | `25.05 / 25.65 / 25.72` | `30477.0` | `40.17` | `33.59` | `6.43x` | `106.2 GB/s` (`18.0%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 4096 | 2 | `10679.4 / 10795.7` | `29.22` | `29.57 / 29.69 / 30.01` | `40567.0` | `34.22` | `25.16` | `6.68x` | `100.8 GB/s` (`17.1%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 8192 | 2 | `24160.5 / 24275.7` | `37.63` | `38.01 / 38.13 / 38.20` | `62660.3` | `26.56` | `16.30` | `7.07x` | `94.3 GB/s` (`16.0%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 16384 | 1 | `60205.5 / 60205.5` | `53.56` | `53.55 / 53.70 / 53.78` | `114999.6` | `18.67` | `8.90` | `7.63x` | `88.8 GB/s` (`15.1%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 32768 | 1 | `170135.2 / 170135.2` | `85.42` | `85.48 / 85.91 / 86.39` | `257518.4` | `11.71` | `3.98` | `8.18x` | `84.0 GB/s` (`14.3%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 1024 | 3 | `4740.1 / 4947.8` | `40.27` | `40.58 / 41.78 / 42.19` | `45938.5` | `24.83` | `44.57` | `4.31x` | `67.5 GB/s` (`11.5%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 2048 | 3 | `5080.2 / 10705.7` | `44.73` | `44.72 / 46.04 / 46.18` | `55870.6` | `20.15` | `36.63` | `4.67x` | `67.5 GB/s` (`11.5%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 4096 | 2 | `10860.8 / 21771.0` | `52.60` | `53.31 / 53.64 / 54.40` | `75312.3` | `15.84` | `27.11` | `5.31x` | `68.9 GB/s` (`11.7%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 8192 | 2 | `24232.3 / 49016.4` | `68.59` | `69.31 / 69.74 / 75.17` | `118877.6` | `10.83` | `17.18` | `6.13x` | `70.5 GB/s` (`12.0%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 16384 | 1 | `59945.8 / 121080.5` | `98.30` | `98.59 / 98.78 / 106.40` | `221136.7` | `6.35` | `9.24` | `7.17x` | `73.7 GB/s` (`12.5%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 32768 | 1 | `170551.4 / 343115.9` | `158.07` | `159.16 / 159.57 / 174.81` | `503352.8` | `3.07` | `4.06` | `8.08x` | `76.4 GB/s` (`13.0%`) |

- **KV-scaling slope (`p=1024 → 32768`):**
  - `c=1`: `17.95 → 2.02 ms/1k` (`8.88x`) on `Q4_0`; `17.91 → 2.02 ms/1k` (`8.85x`) on `F16` (`74.8 GB/s` marginal KV BW).
  - `c=2`: `35.59 → 3.80 ms/1k` (`9.37x`) on `Q4_0`; `35.50 → 3.80 ms/1k` (`9.35x`) on `F16` (`79.5 GB/s` marginal KV BW).
- **Regression noted:** `Qwen3-4B-f16 c=1 p=32768` TTFT increased `+3.7%` (`162,684.6 → 168,663.9 ms`), while `c=2 p=32768` TTFT decreased `-15.3%` (`162,655.1 → 137,787.0 ms`).

### 5.4 Per-Kernel Profile (`GGML_FLAGOS_OP_STATS`, `Qwen3-4B-Q4_0-pure`, `-ub 128`)

- **Decode `d=0` (`n_kv=256`, `21.634 ms` profiled across `1,013` steps):**
  - `moe_wna16_words_q4_0_tk1_k512__bn8_w64_nw2` (`253` calls): `15.981 ms` (`73.9%`, `141.6 GB/s`)
  - `attn_masked_decode_splitk` (`36` calls, `sk4`, `bkv32_w4_s1`) + `reduce` (`36` calls): `0.691 + 0.193 = 0.884 ms` (`4.1%`)
  - Other 13 ops (`688` calls): `4.769 ms` (`22.0%`)
- **Decode `d=16384` (`n_kv=16640`, `55.607 ms` profiled across `1,013` steps):**
  - `attn_masked_decode_splitk` (`36` calls, `sk32`, `bkv32_w2_s1`): `34.573 ms` (`62.2%`, `69.9 GB/s` apparent = `279.5 GB/s` raw with `4x` redundant GQA KV reads) + `reduce`: `0.241 ms` (`0.4%`)
  - `moe_wna16_words_q4_0_tk1_k512__bn8_w64_nw2` (`253` calls): `15.991 ms` (`28.8%`)
  - Other 13 ops (`688` calls): `4.802 ms` (`8.6%`)
- **Prefill `rows=128, n_kv=16128` (`719.666 ms` profiled across `1,534` steps):**
  - `attn_prefill_f16_d128_g4_mf16_all__bm128_bn128_w8_s1` (`36` calls): `447.559 ms` (`62.2%`)
  - `moe_wna16_q4_0_tk1_m_mid` (`249` calls): `220.515 ms` (`30.6%`)
  - `cpy_f32_to_f16` (`357`) + `cpy_f16_to_f32` (`249`): `27.733 ms` (`3.9%`)
  - `flagos-stats.txt` (`rows=128, kv=4096`): `56/98` plan misses, `1,614 ms` total `plan_lookup_us` (`~28.8 ms` per miss).
