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


---

## 6. Non-Kernel Sweep & C++ Runtime Dispatch Tuning (Phases 0–4, 2026-12-16)

Commits on `exp/iluvatar-mentor-w4a16`:
- `cadf1d0` (`perf(iluvatar): index kernel lookup by op/variant and add SPLIT_K force override`)
- `117e43b` (`perf(iluvatar): use SPLIT_K=32 for n_kv>=4096 and fix Case 13c fallback mask`)
- **BI-V150 correctness check:** `flagos-check-iluvatar --expect-device` passed (`1,803` kernels, Cases 1–13e including `FLAGOS_ILUVATAR_ATTN_SPLITK_FORCE`).

### 6.1 Phase 1: `--autotune-top-k 99` (`3,148k`) vs. `top-k 3` (`1,803k`) (Warm Cache)

Diff of `Qwen3-4B` runtime autotune caches: `8/164` (`4.9%`) shared shape keys changed winner (`0` on `Q4_0` matmul/attention; `5` on `mv_f16`; `1` each on `get_rows`, `rms_norm`, `swiglu_split`).

| Model | Test (`-ub 128`, `-fa 1`) | `top-k=3` (`1,803k`, Pre-3B) | `top-k=99` (`3,148k`, Pre-3B) | `top-k=3` (Post-3B) | `top-k=99` (Post-3B) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Qwen3-4B Q4_0` | `pp128` (`-r 3`) | `464.16 ± 12.06` | `464.79 ± 11.54` | — | — |
| `Qwen3-4B Q4_0` | `pp512` (`-r 3`) | `405.37 ± 32.92` | `373.84 ± 14.86` | `443.76 ± 2.72` (`+9.5%`) | `433.49 ± 12.23` (`+16.0%`) |
| `Qwen3-4B Q4_0` | `tg128` (`-r 3`) | `51.69 ± 0.10` | `51.66 ± 0.07` | `51.67 ± 0.11` | `51.70 ± 0.08` |
| `Qwen3-4B F16` | `pp128` (`-r 3`) | `622.58 ± 17.14` | `625.12 ± 20.45` | — | — |
| `Qwen3-4B F16` | `pp512` (`-r 3`) | `542.39 ± 26.26` | `480.02 ± 24.36` | `569.90 ± 1.72` (`+5.1%`) | `559.27 ± 19.52` (`+16.5%`) |
| `Qwen3-4B F16` | `tg128` (`-r 3`) | `39.81 ± 0.08` | `40.59 ± 0.06` (`+2.0%`) | `39.76 ± 0.05` | `40.61 ± 0.05` (`+2.1%`) |

- Depth sweep (`top-k=99` warm, `-ub 128`, `-r 1`): `Q4_0` `tg32 @ d=0/1k/4k/16k/32k` = `51.77 / 44.78 / 34.35 / 18.51 / 11.64 t/s` (`-0.8%` to `+0.8%` vs. `top-k=3`); `F16` = `40.63 / 36.21 / 28.93 / 16.80 / 10.95 t/s` (`+0.3%` to `+2.0%`).
- Retained bundle: `flagos-iluvatar-kernels-c2-mc` (`top-k=3`, `1,803` kernels).

### 6.2 Phase 2: Serving & Runtime Flag Sweep (`flagos-iluvatar-kernels-c2-mc`)

- **2A. Microbatch `-ub` sweep (`-b 2048`, `-fa 1`, `-r 1`, `t/s`):**

| Model | Test | `-ub 128` | `-ub 512` | `-ub 1024` | `-ub 2048` | `-ub 1024` vs `-ub 512` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B Q4_0` | `pp1024` | `411.76` | `436.69` | **`454.80`** | `448.31` | `+4.1%` |
| `Qwen3-4B Q4_0` | `pp4096` | `353.00` | `383.12` | **`402.27`** | `395.17` | `+5.0%` |
| `Qwen3-4B Q4_0` | `pp16384` | `255.73` | `269.95` | **`277.78`** | `276.76` | `+2.9%` |
| `Qwen3-4B F16` | `pp1024` | `486.82` | `736.04` | **`774.30`** | `767.94` | `+5.2%` |
| `Qwen3-4B F16` | `pp4096` | `450.13` | `567.55` | **`638.27`** | `605.88` | `+12.5%` |
| `Qwen3-4B F16` | `pp16384` | `316.42` | `371.09` | **`376.29`** | `362.50` | `+1.4%` |

- **2B. `GGML_FLAGOS_GRAPH_CAPTURE` (`Q4_0`, `-ub 128`):** `auto` beat `off` across all decode points (`tg128`: `51.69` vs `47.58 t/s`, `+8.6%`; `tg32 @ d=0/4096/16384`: `51.75 / 34.33 / 18.42` vs `48.05 / 33.00 / 18.09 t/s`) and tied on `pp512` (`405.37` vs `404.97 t/s`).
- **2C. KV cache dtype (`Q4_0`, `-ub 128`):** `f16/f16` (`51.73 / 34.48 / 18.56 t/s` at `d=0/4096/16384`) beat `bf16/bf16` (`51.26 / 34.36 / 18.28 t/s`). Mixed `f16/bf16` and `bf16/f16` fell back to CPU (`0.09–1.47 t/s`) because `supports_flash_attn` requires `k->type == v->type`.
- **2D. `FLAGOS_ILUVATAR_W4_WORDS_MAX_M=8` (`Q4_0`, `-ub 128`):** `pp2 = 58.98 ± 6.37`, `pp4 = 71.98 ± 4.73`, `pp8 = 78.89 ± 2.86 t/s`.

### 6.3 Phase 3B: Pre-Sorted Op/Variant Kernel Index (`GGML_FLAGOS_STATS`, `Q4_0`, `-ub 128`, `d=0,16384`)

| Bucket | `plan_misses` | Phase 0 `plan_lookup_us` | Phase 3B `plan_lookup_us` | Per-Miss (P0 → P3B) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `rows=1, kv=0` | 2 | `92.51 ms` | `83.53 ms` | `46.26 → 41.76 ms` | `1.11x` (`-9.7%`, includes RoPE init) |
| `rows=1, kv=4096` | 1 | `7.62 ms` | `2.72 ms` | `7.62 → 2.72 ms` | `2.80x` (`-64.3%`) |
| `rows=128, kv=0` | 3 | `222.26 ms` | `12.65 ms` | `74.09 → 4.22 ms` | `17.57x` (`-94.3%`) |
| `rows=128, kv=1024` | 13 | `367.61 ms` | `59.36 ms` | `28.28 → 4.57 ms` | `6.19x` (`-83.9%`) |
| `rows=128, kv=4096` | 56 | `1,979.47 ms` | `252.92 ms` | `35.35 → 4.52 ms` | `7.83x` (`-87.2%`) |
| **Prefill total (`rows=128`)** | **72** | **`2,569.34 ms`** | **`324.93 ms`** | **`35.69 → 4.51 ms`** | **`7.91x` (`-87.4%`, `-2.24 s`)** |

- Total prefill `graph_us` dropped `61.595 → 59.084 s` (`-2.511 s`, `-4.1%`); `pp512` (`-ub 128`, `-r 3`) increased `+9.5%` on `Q4_0` (`405.37 → 443.76 t/s`) and `+5.1%` on `F16` (`542.39 → 569.90 t/s`), narrowing the `top-k=99` vs. `top-k=3` prefill gap from `-7.8% / -11.5%` to `-2.3% / -1.9%`.

### 6.4 Phase 3A: `FLAGOS_ILUVATAR_ATTN_SPLITK_FORCE` Sweep (`Qwen3-4B Q4_0`, `-ub 1024`, `tg32`, `t/s`)

| Depth | `SPLIT_K=1` | `SPLIT_K=4` | `SPLIT_K=8` | `SPLIT_K=16` | `SPLIT_K=32` | Best |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `d=0` (`n_kv=256`) | `50.91` | **`51.76`** | `51.34` | `51.25` | `50.92` | `4` (`+1.7%` vs `1`) |
| `d=1024` | `34.79` | `44.32` | **`45.59`** | `45.24` | `45.42` | `8` (`+31.0%` vs `1`, `+2.9%` vs `4`) |
| `d=4096` | — | `32.53` | `35.05` | `34.78` | **`35.17`** | `32` (`+1.1%` vs `16`) |
| `d=16384` | — | `15.81` | `18.25` | `18.39` | **`18.64`** | `32` (`+1.4%` vs `16`) |
| `d=32768` | — | `9.38` | `11.14` | `11.34` | **`11.71`** | `32` (`+3.3%` vs `16`) |

- Updated cutoff in `117e43b`: `n_kv >= 4096 -> SPLIT_K=32` (replacing `16`), `>= 1024 -> 8`, `>= 256 -> 4`, else `1`.

### 6.5 Phase 4: Maxed Non-Kernel `llama-server` (`long-ctx-4b`, `--server-ub 1024`, `p = 1k..32k`, `g = 1024`, `c = 1, 2`)

Flags: `-ngl 999 -fa on -ub 1024 --cache-ram 0 --no-cache-prompt --override-kv qwen3.context_length=int:40960`, `cache_prompt=false`, `ignore_eos=true`, `temperature=0`, `stream=true`. All `24/24` runs: `Cold OK = PASS`, `37/37` layers offloaded, `Graph Splits = [2]`.

- **Startup & Peak VRAM (vs. Commit 2 `-ub 512`):**
  - `Qwen3-4B-f16`: `c1` `n_ctx=34048`, `13044 MiB` (`+152 MiB`), `4.5 s`; `c2` `n_ctx=68096`, `17828 MiB` (`+140 MiB`), `4.5 s`
  - `Qwen3-4B-Q4_0-pure`: `c1` `n_ctx=34048`, `7530 MiB` (`+152 MiB`), `3.5 s`; `c2` `n_ctx=68096`, `12314 MiB` (`+152 MiB`), `3.5 s`

| Model | `c` | Prompt | Rep | TTFT p50 / p95 (ms) | TTFT p50 Δ vs C2 | TPOT p50 (ms) | TPOT Δ vs C2 | ITL p50 / p95 / p99 (ms) | E2E p50 (ms) | Per-Req (`t/s`) | Total Out (`t/s`) | Out Δ vs C2 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B-f16` | 1 | 1024 | 3 | `1330.0 / 1336.5` | `-14.8%` | `28.50` | `-0.1%` | `28.63 / 29.28 / 29.43` | `30490.1` | `35.08` | `33.58` | `+0.8%` |
| `Qwen3-4B-f16` | 1 | 2048 | 3 | `2842.1 / 2855.8` | `-10.6%` | `30.70` | `-0.1%` | `30.87 / 31.50 / 31.64` | `34250.5` | `32.57` | `29.89` | `+1.1%` |
| `Qwen3-4B-f16` | 1 | 4096 | 2 | `6478.0 / 6677.7` | `-7.3%` | `34.89` | `-0.4%` | `35.16 / 35.35 / 35.53` | `42167.7` | `28.65` | `24.16` | `+2.0%` |
| `Qwen3-4B-f16` | 1 | 8192 | 2 | `15756.7 / 15945.6` | `-4.8%` | `43.22` | `-0.6%` | `43.18 / 43.32 / 43.41` | `59968.9` | `23.14` | `17.02` | `+4.6%` |
| `Qwen3-4B-f16` | 1 | 16384 | 1 | `43327.7 / 43327.7` | `-17.2%` | `59.36` | `-0.1%` | `59.39 / 59.54 / 59.64` | `104057.0` | `16.85` | `9.84` | `+8.6%` |
| `Qwen3-4B-f16` | 1 | 32768 | 1 | `135107.9 / 135107.9` | `-19.9%` | `91.20` | `-0.1%` | `91.30 / 91.77 / 91.89` | `228410.1` | `10.96` | `4.48` | `+14.6%` |
| `Qwen3-4B-f16` | 2 | 1024 | 3 | `2627.5 / 3186.2` | `-6.5%` | `60.17` | `-0.1%` | `60.54 / 61.69 / 62.02` | `64221.7` | `16.61` | `31.89` | `+0.3%` |
| `Qwen3-4B-f16` | 2 | 2048 | 3 | `2961.3 / 6552.8` | `-10.1%` | `64.71` | `-0.1%` | `64.69 / 66.07 / 66.28` | `72080.6` | `14.80` | `28.38` | `+0.6%` |
| `Qwen3-4B-f16` | 2 | 4096 | 2 | `6454.0 / 13477.1` | `-7.9%` | `72.16` | `-0.8%` | `72.85 / 73.19 / 74.24` | `86994.9` | `12.71` | `23.46` | `+1.5%` |
| `Qwen3-4B-f16` | 2 | 8192 | 2 | `16051.9 / 33506.0` | `-2.5%` | `87.92` | `-0.9%` | `88.10 / 88.29 / 92.98` | `121944.7` | `9.65` | `16.59` | `+1.2%` |
| `Qwen3-4B-f16` | 2 | 16384 | 1 | `43527.4 / 92209.0` | `-2.2%` | `118.25` | `-0.1%` | `118.70 / 118.87 / 127.12` | `212632.7` | `6.05` | `9.61` | `+0.2%` |
| `Qwen3-4B-f16` | 2 | 32768 | 1 | `134895.6 / 289196.2` | `-2.1%` | `177.84` | `-0.1%` | `179.18 / 179.63 / 189.05` | `469569.3` | `3.06` | `4.35` | `-0.2%` |
| `Qwen3-4B-Q4_0-pure` | 1 | 1024 | 3 | `2225.6 / 2227.8` | `-9.0%` | `22.70` | `-0.1%` | `22.84 / 23.47 / 23.69` | `25442.2` | `44.06` | `40.24` | `+1.0%` |
| `Qwen3-4B-Q4_0-pure` | 1 | 2048 | 3 | `4668.0 / 4730.8` | `-6.9%` | `24.88` | `-0.0%` | `25.06 / 25.69 / 25.74` | `30150.8` | `40.19` | `33.96` | `+1.1%` |
| `Qwen3-4B-Q4_0-pure` | 1 | 4096 | 2 | `10052.3 / 10053.3` | `-5.9%` | `29.06` | `-0.5%` | `29.34 / 29.54 / 29.63` | `39781.8` | `34.36` | `25.71` | `+2.2%` |
| `Qwen3-4B-Q4_0-pure` | 1 | 8192 | 2 | `22936.1 / 23265.0` | `-5.1%` | `37.37` | `-0.7%` | `37.36 / 37.48 / 37.58` | `61209.3` | `26.73` | `16.65` | `+2.1%` |
| `Qwen3-4B-Q4_0-pure` | 1 | 16384 | 1 | `57874.3 / 57874.3` | `-3.9%` | `53.53` | `-0.1%` | `53.55 / 53.70 / 53.81` | `112637.6` | `18.68` | `9.09` | `+2.1%` |
| `Qwen3-4B-Q4_0-pure` | 1 | 32768 | 1 | `163454.7 / 163454.7` | `-3.9%` | `85.41` | `-0.0%` | `85.48 / 85.95 / 86.11` | `250825.0` | `11.71` | `4.08` | `+2.5%` |
| `Qwen3-4B-Q4_0-pure` | 2 | 1024 | 3 | `4353.5 / 4467.2` | `-8.2%` | `40.20` | `-0.2%` | `40.56 / 41.76 / 41.96` | `45481.1` | `24.87` | `45.02` | `+1.0%` |
| `Qwen3-4B-Q4_0-pure` | 2 | 2048 | 3 | `4911.7 / 10330.4` | `-3.3%` | `44.69` | `-0.1%` | `44.69 / 46.03 / 46.14` | `55206.5` | `20.30` | `37.05` | `+1.1%` |
| `Qwen3-4B-Q4_0-pure` | 2 | 4096 | 2 | `10049.5 / 20239.4` | `-7.5%` | `52.04` | `-1.1%` | `52.72 / 53.04 / 53.36` | `73361.0` | `16.16` | `27.87` | `+2.8%` |
| `Qwen3-4B-Q4_0-pure` | 2 | 8192 | 2 | `22920.2 / 46378.3` | `-5.4%` | `67.87` | `-1.0%` | `67.99 / 68.19 / 73.18` | `115568.2` | `11.05` | `17.69` | `+3.0%` |
| `Qwen3-4B-Q4_0-pure` | 2 | 16384 | 1 | `57762.6 / 116624.0` | `-3.6%` | `98.22` | `-0.1%` | `98.55 / 98.75 / 106.05` | `216612.1` | `6.44` | `9.43` | `+2.1%` |
| `Qwen3-4B-Q4_0-pure` | 2 | 32768 | 1 | `164298.7 / 331310.3` | `-3.7%` | `158.01` | `-0.0%` | `159.14 / 159.56 / 167.72` | `491496.4` | `3.13` | `4.15` | `+2.2%` |

- **Wins, ties, and regressions vs. Commit 2 (`-ub 512`):**
  - Cold TTFT `p50` improved on all `24/24` rows (`-2.1%` to `-19.9%` on `F16`, `-3.3%` to `-9.0%` on `Q4_0`), resolving Commit 2's `F16 c=1 p=32k` TTFT regression (`168.66 → 135.11 s`, `-19.9%`).
  - TPOT `p50` improved `-0.4%` to `-1.1%` across `p=4k` and `p=8k` (`n_kv >= 4096 -> SPLIT_K=32`) and tied (`-0.0%` to `-0.2%`) elsewhere.
  - ITL `p99` dropped `-23.0%` on `F16 c=2 p=32k` (`245.35 → 189.05 ms`) and `-4.1%` on `Q4_0 c=2 p=32k` (`174.81 → 167.72 ms`).
  - `Total Out` improved on `23/24` rows (`+0.2%` to `+14.6%`); `F16 c=2 p=32k` ticked `-0.2%` (`4.36 → 4.35 t/s`) due to `p95` TTFT `287.47 → 289.20 s` (`+0.6%`).


---

## 7. GQA-Grouped `tl.dot` Decode & NaN-Safe Tile-Skipping Prefill FlashAttention (2026-12-16)

Commits on `exp/iluvatar-mentor-w4a16`:
- `29e5948` (`feat(iluvatar): add GQA-grouped tl.dot masked Split-KV decode FlashAttention`)
- `1d3a826` (`fix(iluvatar): add NaN-safe tile-skipping prefill FlashAttention kernel`)
- **Bundle:** `/root/flagos-iluvatar-kernels-gqa-mc` (`2,712` kernels, `autotune=multi-config`, `top-k=3`, `commit=pkg-5.3.5`).
- **BI-V150 correctness gates:** `flagos-check-iluvatar --expect-device` passed (Cases 1–13g including `sk=64/128`, `FLAGOS_ILUVATAR_ATTN_GQA=0`, per-head mask fallback, and deterministic leading `128x64` `-inf` prefill blocks); `test-backend-ops -b FlagOS:Iluvatar:0 -o FLASH_ATTN_EXT` passed.

### 7.1 Segment 1: Isolated Python Microbenchmark (`Qwen3-4B`: `Hq=32, Hkv=8, g=4, D=128`, Stage 1 + Stage 2)

All 5 parity cases (unmasked, masked half, `c=2` disjoint halves, all-masked slot 0, `KV=16384 sk=64`) passed with `max_diff <= 4.89e-05` (`gqa_dot`) and `<= 7.08e-08` (`gqa4_fma`).

| Workload (`F16` KV + Mask) | `gqa4_fma` (`us/L` / `ms/36L`) | `gqa_dot` (`us/L` / `ms/36L`) | `gqa_dot` Best Config | `gqa_dot` Unique KV BW (`%` of `588.8 GB/s`) |
| :--- | ---: | ---: | :--- | ---: |
| `c1 KV=1024` | `54.3` / `1.96 ms` | `33.1` / `1.19 ms` | `sk16_bkv32_w2` | `126.7 GB/s` (`21.5%`) |
| `c1 KV=4096` | `157.2` / `5.66 ms` | `78.9` / `2.84 ms` | `sk16_bkv32_w2` | `212.5 GB/s` (`36.1%`) |
| `c1 KV=16384` | `524.0` / `18.86 ms` | `235.4` / `8.48 ms` | `sk128_bkv32_w2` | `285.0 GB/s` (`48.4%`) |
| `c1 KV=32768` | `1016.2` / `36.58 ms` | `428.4` / `15.42 ms` | `sk128_bkv32_w2` | `313.3 GB/s` (`53.2%`) |
| `c2 KV=32768` (50% mask) | `1083.8` / `39.02 ms` | `496.4` / `17.87 ms` | `sk64_bkv32_w2` | `270.4 GB/s` (`45.9%`) |
| `c2 KV=65536` (50% mask) | `2129.5` / `76.66 ms` | `966.1` / `34.78 ms` | `sk64_bkv32_w2` | `277.9 GB/s` (`47.2%`) |

### 7.2 Segment 3: Same-Bundle `llama-bench` A/B Gates (`2,712` kernels, `-fa 1 -ub 1024`)

- **Decode depth A/B (`FLAGOS_ILUVATAR_ATTN_GQA=0` vs. `=1` warm, `-p 0 -n 32 -r 1`, `t/s`):**

| Model | Depth | `GQA=0` (`t/s`) | `GQA=1` (`t/s`, warm) | Speedup |
| :--- | ---: | ---: | ---: | ---: |
| `Qwen3-4B Q4_0` | `d=0` (`tg32`) | `51.70` | `52.27` | `1.01x` (`+1.1%`) |
| `Qwen3-4B Q4_0` | `d=1024` | `45.46` | `49.58` | `1.09x` (`+9.1%`) |
| `Qwen3-4B Q4_0` | `d=4096` | `35.24` | `45.92` | `1.30x` (`+30.3%`) |
| `Qwen3-4B Q4_0` | `d=16384` | `18.65` | `33.89` | `1.82x` (`+81.7%`) |
| `Qwen3-4B Q4_0` | `d=32768` | `11.70` | `25.84` | `2.21x` (`+120.9%`) |
| `Qwen3-4B F16` | `d=0` (`tg32`) | `39.83` | `40.19` | `1.01x` (`+0.9%`) |
| `Qwen3-4B F16` | `d=1024` | `36.14` | `38.80` | `1.07x` (`+7.4%`) |
| `Qwen3-4B F16` | `d=4096` | `29.39` | `36.22` | `1.23x` (`+23.2%`) |
| `Qwen3-4B F16` | `d=16384` | `16.85` | `28.29` | `1.68x` (`+67.9%`) |
| `Qwen3-4B F16` | `d=32768` | `10.96` | `22.49` | `2.05x` (`+105.2%`) |

- **Prefill A/B (`FLAGOS_ILUVATAR_ATTN_PREFILL_CUSTOM=0` vs. `=1` warm, `-b 2048 -ub 1024 -n 0 -r 1`, `t/s`):**

| Model | Test | Upstream (`PREFILL_CUSTOM=0`) | Custom Tile-Skip (`PREFILL_CUSTOM=1`, warm) | Delta |
| :--- | :--- | ---: | ---: | ---: |
| `Qwen3-4B Q4_0` | `pp1024` | `443.79` | `461.38` | `+4.0%` (`1.04x`) |
| `Qwen3-4B Q4_0` | `pp4096` | `410.15` | `445.82` | `+8.7%` (`1.09x`) |
| `Qwen3-4B Q4_0` | `pp16384` | `283.43` | `333.67` | `+17.7%` (`1.18x`) |
| `Qwen3-4B F16` | `pp1024` | `736.38` | `792.70` | `+7.6%` (`1.08x`) |
| `Qwen3-4B F16` | `pp4096` | `624.41` | `732.82` | `+17.4%` (`1.17x`) |
| `Qwen3-4B F16` | `pp16384` | `376.46` | `480.21` | `+27.6%` (`1.28x`) |

- **Decode `d=16384` op profile (`GGML_FLAGOS_OP_STATS`, `Qwen3-4B Q4_0`, `36` layers):**
  - `n_kv=256` (`d=0`): `0.496 ms` (`gqa_splitk sk4`) + `0.191 ms` (`reduce sk4`) = `0.687 ms` (vs. `0.884 ms`, `1.29x`).
  - `n_kv=16640` (`d=16384`): `10.196 ms` (`gqa_splitk sk128__bkv32_w4_s1`) + `0.536 ms` (`reduce sk128`) = `10.732 ms` (vs. `34.814 ms`, `3.24x`, `-24.082 ms/tok`, `228.6 GB/s` = `38.8%` of `588.8 GB/s`).

### 7.3 Segment 4: End-to-End `llama-server` (`long-ctx-4b`, `--server-ub 1024`, `p = 1k..32k`, `g = 1024`, `c = 1, 2`)

Flags: `-ngl 999 -fa on -ub 1024 --cache-ram 0 --no-cache-prompt --override-kv qwen3.context_length=int:40960`, `cache_prompt=false`, `ignore_eos=true`, `temperature=0`, `stream=true`. All `24/24` runs: `Cold OK = PASS`, `37/37` layers offloaded, `Graph Splits = [2]`.

- **Startup & Peak VRAM (vs. Phase 4 `-ub 1024`):**
  - `Qwen3-4B-f16`: `c1` `12898 MiB` (`-146 MiB`), `4.5 s`; `c2` `17686 MiB` (`-142 MiB`), `5.0 s` (`+0.5 s`)
  - `Qwen3-4B-Q4_0-pure`: `c1` `7384 MiB` (`-146 MiB`), `4.0 s` (`+0.5 s`); `c2` `12172 MiB` (`-142 MiB`), `4.0 s` (`+0.5 s`)

| Model | `c` | Prompt | Rep | TTFT p50 / p95 (ms) | TTFT Δ vs P4 | TPOT p50 (ms) | TPOT vs P4 | ITL p50 / p95 / p99 (ms) | E2E p50 (ms) | Per-Req (`t/s`) | Total Out (`t/s`) | Out Δ vs P4 | Decode BW (`%` of `588.8 GB/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B-f16` | 1 | 1024 | 3 | `1282.2 / 1374.3` | `-3.6%` | `26.10` | `1.09x` | `26.11 / 26.30 / 27.20` | `27981.8` | `38.32` | `36.59` | `+9.0%` | `316.7 GB/s` (`53.8%`) |
| `Qwen3-4B-f16` | 1 | 2048 | 3 | `2594.9 / 3054.9` | `-8.7%` | `26.68` | `1.15x` | `26.68 / 26.86 / 27.54` | `29899.8` | `37.48` | `34.24` | `+14.6%` | `315.5 GB/s` (`53.6%`) |
| `Qwen3-4B-f16` | 1 | 4096 | 2 | `5839.4 / 6044.6` | `-9.9%` | `27.79` | `1.26x` | `27.81 / 27.93 / 28.66` | `34275.3` | `35.98` | `29.70` | `+22.9%` | `313.8 GB/s` (`53.3%`) |
| `Qwen3-4B-f16` | 1 | 8192 | 2 | `13425.6 / 13915.3` | `-14.8%` | `30.04` | `1.44x` | `30.03 / 30.23 / 32.37` | `44176.1` | `33.27` | `22.94` | `+34.8%` | `310.4 GB/s` (`52.7%`) |
| `Qwen3-4B-f16` | 1 | 16384 | 1 | `34560.2 / 34560.2` | `-20.2%` | `35.57` | `1.67x` | `35.53 / 35.70 / 35.81` | `70951.7` | `28.11` | `14.43` | `+46.6%` | `296.1 GB/s` (`50.3%`) |
| `Qwen3-4B-f16` | 1 | 32768 | 1 | `101028.1 / 101028.1` | `-25.2%` | `44.72` | `2.04x` | `44.57 / 44.93 / 45.12` | `146772.0` | `22.36` | `6.98` | `+55.8%` | `289.5 GB/s` (`49.2%`) |
| `Qwen3-4B-f16` | 2 | 1024 | 3 | `2402.8 / 2678.7` | `-8.6%` | `55.58` | `1.08x` | `55.65 / 55.88 / 56.65` | `59260.7` | `17.99` | `34.56` | `+8.4%` | `152.8 GB/s` (`26.0%`) |
| `Qwen3-4B-f16` | 2 | 2048 | 3 | `2666.0 / 5639.6` | `-10.0%` | `56.64` | `1.14x` | `56.74 / 56.97 / 57.65` | `63208.8` | `16.89` | `32.36` | `+14.0%` | `155.3 GB/s` (`26.4%`) |
| `Qwen3-4B-f16` | 2 | 4096 | 2 | `5938.6 / 11970.4` | `-8.0%` | `58.75` | `1.23x` | `58.84 / 59.08 / 60.00` | `71575.8` | `15.53` | `28.43` | `+21.2%` | `160.0 GB/s` (`27.2%`) |
| `Qwen3-4B-f16` | 2 | 8192 | 2 | `13216.6 / 27362.7` | `-17.7%` | `63.16` | `1.39x` | `63.33 / 63.62 / 68.69` | `91540.9` | `13.09` | `22.27` | `+34.2%` | `167.9 GB/s` (`28.5%`) |
| `Qwen3-4B-f16` | 2 | 16384 | 1 | `34515.8 / 71710.5` | `-20.7%` | `73.46` | `1.61x` | `73.79 / 74.19 / 83.65` | `146516.2` | `9.13` | `13.94` | `+45.1%` | `177.3 GB/s` (`30.1%`) |
| `Qwen3-4B-f16` | 2 | 32768 | 1 | `101108.1 / 212394.1` | `-25.0%` | `90.76` | `1.96x` | `91.23 / 92.15 / 120.02` | `304461.5` | `5.03` | `6.71` | `+54.3%` | `196.7 GB/s` (`33.4%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 1024 | 3 | `2130.3 / 2160.2` | `-4.3%` | `20.24` | `1.12x` | `20.24 / 20.35 / 20.68` | `22844.8` | `49.40` | `44.82` | `+11.4%` | `123.1 GB/s` (`20.9%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 2048 | 3 | `4569.6 / 4571.0` | `-2.1%` | `20.80` | `1.20x` | `20.78 / 20.91 / 21.53` | `25814.5` | `48.08` | `39.66` | `+16.8%` | `127.0 GB/s` (`21.6%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 4096 | 2 | `9199.2 / 9200.5` | `-8.5%` | `21.92` | `1.33x` | `21.92 / 22.04 / 22.19` | `31624.8` | `45.62` | `32.37` | `+25.9%` | `134.3 GB/s` (`22.8%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 8192 | 2 | `20562.1 / 20568.9` | `-10.4%` | `24.15` | `1.55x` | `24.16 / 24.28 / 24.42` | `45278.4` | `41.39` | `22.61` | `+35.8%` | `146.9 GB/s` (`25.0%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 16384 | 1 | `48919.8 / 48919.8` | `-15.5%` | `29.68` | `1.80x` | `29.64 / 29.83 / 30.02` | `79280.4` | `33.70` | `12.91` | `+42.0%` | `160.3 GB/s` (`27.2%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 32768 | 1 | `130073.1 / 130073.1` | `-20.4%` | `38.86` | `2.20x` | `38.75 / 39.09 / 39.31` | `169823.8` | `25.74` | `6.03` | `+47.8%` | `184.6 GB/s` (`31.3%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 1024 | 3 | `4197.0 / 4198.4` | `-3.6%` | `35.53` | `1.13x` | `35.56 / 35.87 / 36.52` | `40542.3` | `28.15` | `50.51` | `+12.2%` | `76.5 GB/s` (`13.0%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 2048 | 3 | `4374.5 / 8815.3` | `-10.9%` | `36.64` | `1.22x` | `36.69 / 36.98 / 37.12` | `46238.2` | `24.45` | `44.25` | `+19.4%` | `82.4 GB/s` (`14.0%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 4096 | 2 | `9595.8 / 18970.6` | `-4.5%` | `38.85` | `1.34x` | `38.92 / 39.21 / 39.49` | `58488.5` | `20.88` | `34.88` | `+25.2%` | `93.3 GB/s` (`15.8%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 8192 | 2 | `20420.9 / 41174.3` | `-10.9%` | `43.28` | `1.57x` | `43.38 / 43.68 / 49.20` | `85310.1` | `15.78` | `23.96` | `+35.4%` | `111.6 GB/s` (`19.0%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 16384 | 1 | `49003.3 / 98260.9` | `-15.2%` | `53.61` | `1.83x` | `53.83 / 54.25 / 61.66` | `152815.2` | `9.85` | `13.38` | `+41.9%` | `135.2 GB/s` (`23.0%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 32768 | 1 | `130518.5 / 261930.8` | `-20.6%` | `71.04` | `2.22x` | `71.34 / 72.30 / 79.85` | `333919.0` | `5.03` | `6.12` | `+47.5%` | `170.0 GB/s` (`28.9%`) |

- **KV-scaling slope (`p=1024 → 32768`):**
  - `c=1`: `0.587 ms/1k` on both `F16` and `Q4_0` (`257.4 GB/s` = `43.7%` of `588.8 GB/s`; `3.44x` flatter than Commit 2's `2.02 ms/1k` and `30.6x` flatter than `offline`'s `17.95 ms/1k`).
  - `c=2`: `1.108 ms/1k` on `F16` (`272.5 GB/s` = `46.3%`) and `1.119 ms/1k` on `Q4_0` (`270.0 GB/s` = `45.8%`; `3.40x–3.43x` flatter than Commit 2's `3.80 ms/1k`).

---

## 8. Round 2 GEMM/GEMV Kernels & CoreX SME AOT Fix (2026-12-17)

Commits on `exp/iluvatar-mentor-w4a16`:
- `5f8f7b4` (`feat(iluvatar): add --filter-id and --update-bundle incremental AOT bundle updates`)
- `5ee3c7a` (`feat(iluvatar): wire FP16-VALU Q4_0 decode, 2-step Q4_0 prefill, and F16 small-M GEMV`)
- `711992e` (`fix(iluvatar): guard optional _iluvatar.utils.pointwise_dynamic import in compile_kernels.py`)
- `285c579` (`perf(iluvatar): enable CoreX SME and constexpr unit strides for AOT linear_evenk`)
- **Bundle:** `/root/flagos-iluvatar-kernels-r2-mc` (`2,760` kernels, `autotune=multi-config`, `top-k=3`, `commit=pkg-5.3.5`).
- **BI-V150 correctness gates:**
  - `flagos-check-iluvatar --expect-device`: PASS
  - `test-backend-ops -b FlagOS:Iluvatar:0 -o MUL_MAT`: `1184/1184` PASS
  - `test-backend-ops -b FlagOS:Iluvatar:0 -o MUL_MAT_ID`: `468/468` PASS

### 8.1 CoreX SME AOT Fix Root Cause & Isolated Microbenchmark (`M=1024, N=9728, K=2560`)

- Original `compile_kernels.py` compiled `linear_*_evenk_*` via `ASTSource` with runtime `i64` `stride_ik/wk/on`, `i64` outer strides, `attrs=None`, and `use_sme=0` (`7544.5 us`, `shared=32768 B` on `bm256_bn256_bk32_w16_s2`).
- Moving `stride_ik=1, stride_wk=1, stride_on=1` into `constexprs` (`16 → 13` LLIR params) reduced latency to `1735.4 us` (`4.35x`). Adding `tt.divisibility=4` on `(0,1,2,3,6,7,9)` reduced it to `1511.1 us` (`4.99x`). Switching outer strides (`stride_im`, `stride_wn`, `stride_om`, `stride_bn`) to `i32` with `options={"use_sme": 3}` enabled CoreX SME (`shared=65536 B`), reaching `606.3 us` (`12.44x`, `84.1 TFLOPS` = `88.9%` of measured `94.6 TFLOPS` peak; odd `M=37, N=130, K=640` parity `rel_l2 = 4.86e-7`).
- Runtime dispatch guards `even_k=1` in `flagos-iluvatar-ops.cpp` (`linear_even_k_sme_ok`) with unit inner strides, `K % 32 == 0`, 4-divisible `i32` outer strides, and `INT32_MAX` product checks, falling back to `even_k=0` (`genk`, `i64` strides, `use_sme=0`) otherwise.

### 8.2 `llama-bench` Warm Results (`2,760` Kernels, `-ngl 999 -fa 1 -ub 1024 -r 1`)

Comparison is against Section 7.2 (`2,712` kernels, GQA + tile-skip, `-ub 1024`).

| Model | Test | Section 7.2 (`2,712k`) | Round 2 + SME (`2,760k`) | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| `Qwen3-4B Q4_0` | `pp1024` | `461.38 t/s` | `2349.01 t/s` | `5.09x` |
| `Qwen3-4B Q4_0` | `pp4096` | `445.82 t/s` | `1612.27 t/s` | `3.62x` |
| `Qwen3-4B Q4_0` | `pp16384` | `333.67 t/s` | `755.30 t/s` | `2.26x` |
| `Qwen3-4B Q4_0` | `tg32` (`d=0`) | `52.27 t/s` | `79.39 t/s` | `1.52x` |
| `Qwen3-4B Q4_0` | `tg32 @ d1024` | `49.58 t/s` | `73.50 t/s` | `1.48x` |
| `Qwen3-4B Q4_0` | `tg32 @ d4096` | `45.92 t/s` | `65.39 t/s` | `1.42x` |
| `Qwen3-4B Q4_0` | `tg32 @ d16384` | `33.89 t/s` | `43.50 t/s` | `1.28x` |
| `Qwen3-4B Q4_0` | `tg32 @ d32768` | `25.84 t/s` | `30.95 t/s` | `1.20x` |
| `Qwen3-4B F16` | `pp1024` | `792.70 t/s` | `2448.22 t/s` | `3.09x` |
| `Qwen3-4B F16` | `pp4096` | `732.82 t/s` | `1686.59 t/s` | `2.30x` |
| `Qwen3-4B F16` | `pp16384` | `480.21 t/s` | `768.50 t/s` | `1.60x` |
| `Qwen3-4B F16` | `tg32` (`d=0`) | `40.19 t/s` | `49.01 t/s` | `1.22x` |
| `Qwen3-4B F16` | `tg32 @ d1024` | `38.80 t/s` | `46.85 t/s` | `1.21x` |
| `Qwen3-4B F16` | `tg32 @ d4096` | `36.22 t/s` | `43.28 t/s` | `1.19x` |
| `Qwen3-4B F16` | `tg32 @ d16384` | `28.29 t/s` | `32.36 t/s` | `1.14x` |
| `Qwen3-4B F16` | `tg32 @ d32768` | `22.49 t/s` | `24.85 t/s` | `1.10x` |

### 8.3 Live Per-Op Breakdown (`GGML_FLAGOS_OP_STATS`, `-p 1024 -n 32 -ub 1024`)

- **`Q4_0` decode (`rows=1`, `32` steady-state graphs, `n=1013` ops):** total `14.96 ms` (`-6.67 ms` vs. `21.63 ms`, `1.45x`).
  - `w4a16_dense_fp16` (`253` matmuls): `9.50 ms` (`5.10 ms` `bn16_w64_nw4` + `2.76 ms` `bn8_w128_nw4` + `0.92 ms` `k1024` + `0.73 ms` `lm_head`; down from `15.98 ms`, `1.68x`, `238.2 GB/s` = `40.5%` of `588.8 GB/s`).
- **`F16` decode (`rows=1`, `32` steady-state graphs, `n=1013` ops):** total `22.46 ms`.
  - `mv_ws_f16_f32_m1_evenk` (`253` matmuls): `16.96 ms` (`14.05 ms` `bn1_bk256_w2_s2` + `2.91 ms` `bn2_bk512_w4_s2`; `474.3 GB/s` = `80.6%` of `588.8 GB/s`).
- **`Q4_0` prefill (`rows=1024`, `n=1475` ops):** total `419.37 ms` (down from `1224.61 ms` pre-SME, `2.92x`).
  - `linear_f16_out_f32_evenk_m_large` (`n=249`): `92.25 ms` (`51.03 ms` `bm256_bn256_bk32_w16_s2` + `41.22 ms` `bm256_bn256_bk64_w16_s2`; down from `895.83 ms`, `9.71x`).
  - `dequant_q4_0_f16_evenk` (`n=249`): `19.72 ms`.
  - Remaining top prefill ops: `attn_masked_prefill_f16_mf16_d128_g4` (`104.89 ms`, `n=36`), `cpy_f32_to_f16_rank4` (`89.70 ms`, `n=321`), `mul_f32_rank4` (`43.37 ms`, `n=143`), `swiglu_f32_split_rank4` (`35.80 ms`, `n=35`), `cpy_f32_to_f32_rank4` (`16.25 ms`, `n=72`).
- **`F16` prefill (`rows=1024`, `n=1226` ops):** total `402.12 ms` (down from `1205.4 ms` pre-SME, `3.00x`).
  - `linear_f16_out_f32_evenk_m_large` (`n=249`): `92.37 ms` (`51.17 ms` + `41.20 ms`).
  - Remaining top prefill ops: `attn_masked_prefill` (`106.23 ms`), `cpy_f32_to_f16_rank4` (`89.79 ms`), `mul_f32_rank4` (`43.39 ms`), `swiglu_f32_split_rank4` (`35.81 ms`), `cpy_f32_to_f32_rank4` (`16.26 ms`).

### 8.4 End-to-End `llama-server` (`long-ctx-4b`, `--server-ub 1024`, `p = 1k..32k`, `g = 1024`, `c = 1, 2`)

Flags: `-ngl 999 -fa on -ub 1024 --cache-ram 0 --no-cache-prompt --override-kv qwen3.context_length=int:40960`, `cache_prompt=false`, `ignore_eos=true`, `temperature=0`, `stream=true`. All `24/24` runs: `Cold OK = PASS`, `37/37` layers offloaded, `Graph Splits = [2]`. Deltas are vs. Section 7.3 (`2,712` kernels, GQA + tile-skip).

- **Startup & Peak VRAM (vs. Section 7.3):**
  - `Qwen3-4B-f16`: `c1` `12898 MiB` (`0 MiB`), `4.5 s`; `c2` `17690 MiB` (`+4 MiB`), `5.0 s`
  - `Qwen3-4B-Q4_0-pure`: `c1` `7452 MiB` (`+68 MiB`), `4.0 s`; `c2` `12240 MiB` (`+68 MiB`), `4.0 s` (reusable `<= 47.5 MiB` `dequant_q4_0_f16` workspace + kernel table growth)

| Model | `c` | Prompt | Rep | TTFT p50 / p95 (ms) | TTFT Δ vs S7 | TPOT p50 (ms) | TPOT vs S7 | ITL p50 / p95 / p99 (ms) | E2E p50 (ms) | Per-Req (`t/s`) | Total Out (`t/s`) | Out Δ vs S7 | Decode BW (`%` of `588.8 GB/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B-f16` | 1 | 1024 | 3 | `609.5 / 687.5` | `-52.5%` | `21.63` | `1.21x` | `21.61 / 21.79 / 22.03` | `22762.4` | `46.24` | `44.98` | `+22.9%` | `382.1 GB/s` (`64.9%`) |
| `Qwen3-4B-f16` | 1 | 2048 | 3 | `1170.9 / 1226.2` | `-54.9%` | `22.27` | `1.20x` | `22.23 / 22.44 / 22.61` | `23868.7` | `44.90` | `42.89` | `+25.3%` | `377.9 GB/s` (`64.2%`) |
| `Qwen3-4B-f16` | 1 | 4096 | 2 | `2776.8 / 3283.1` | `-52.4%` | `23.42` | `1.19x` | `23.41 / 23.62 / 23.77` | `26734.7` | `42.58` | `37.49` | `+26.2%` | `372.3 GB/s` (`63.2%`) |
| `Qwen3-4B-f16` | 1 | 8192 | 2 | `6819.6 / 7209.3` | `-49.2%` | `25.73` | `1.17x` | `25.67 / 25.91 / 26.14` | `33143.2` | `38.86` | `30.54` | `+33.1%` | `362.3 GB/s` (`61.5%`) |
| `Qwen3-4B-f16` | 1 | 16384 | 1 | `21688.3 / 21688.3` | `-37.2%` | `31.34` | `1.13x` | `31.30 / 31.50 / 31.67` | `53752.5` | `31.90` | `19.05` | `+32.0%` | `336.0 GB/s` (`57.1%`) |
| `Qwen3-4B-f16` | 1 | 32768 | 1 | `76496.3 / 76496.3` | `-24.3%` | `40.50` | `1.10x` | `40.41 / 40.84 / 41.13` | `117924.3` | `24.69` | `8.68` | `+24.4%` | `319.7 GB/s` (`54.3%`) |
| `Qwen3-4B-f16` | 2 | 1024 | 3 | `794.0 / 807.3` | `-67.0%` | `26.32` | `2.11x` | `26.32 / 26.70 / 26.97` | `27734.1` | `37.99` | `73.83` | `+113.6%` | `322.7 GB/s` (`54.8%`) |
| `Qwen3-4B-f16` | 2 | 2048 | 3 | `1306.6 / 2372.9` | `-51.0%` | `27.50` | `2.06x` | `27.44 / 27.83 / 28.79` | `30279.9` | `35.17` | `67.48` | `+108.5%` | `319.8 GB/s` (`54.3%`) |
| `Qwen3-4B-f16` | 2 | 4096 | 2 | `2743.9 / 5266.5` | `-53.8%` | `29.71` | `1.98x` | `29.65 / 30.04 / 31.30` | `35304.9` | `31.23` | `57.54` | `+102.4%` | `316.3 GB/s` (`53.7%`) |
| `Qwen3-4B-f16` | 2 | 8192 | 2 | `7552.6 / 14874.1` | `-42.9%` | `34.20` | `1.85x` | `34.14 / 34.56 / 39.70` | `49391.8` | `24.37` | `41.06` | `+84.4%` | `310.1 GB/s` (`52.7%`) |
| `Qwen3-4B-f16` | 2 | 16384 | 1 | `21782.4 / 43991.2` | `-36.9%` | `44.64` | `1.65x` | `44.73 / 45.33 / 53.66` | `89353.6` | `15.14` | `22.84` | `+63.8%` | `291.7 GB/s` (`49.5%`) |
| `Qwen3-4B-f16` | 2 | 32768 | 1 | `75267.9 / 151210.8` | `-25.6%` | `62.26` | `1.46x` | `62.41 / 63.44 / 73.94` | `214191.7` | `7.36` | `9.53` | `+42.0%` | `286.8 GB/s` (`48.7%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 1024 | 3 | `447.0 / 820.0` | `-79.0%` | `13.87` | `1.46x` | `13.82 / 14.11 / 14.95` | `14631.0` | `72.12` | `69.97` | `+56.1%` | `179.6 GB/s` (`30.5%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 2048 | 3 | `1090.5 / 1314.1` | `-76.1%` | `14.41` | `1.44x` | `14.40 / 14.57 / 15.13` | `15845.3` | `69.38` | `64.61` | `+62.9%` | `183.4 GB/s` (`31.1%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 4096 | 2 | `2479.5 / 2614.4` | `-73.0%` | `15.50` | `1.41x` | `15.49 / 15.67 / 15.83` | `18361.0` | `64.41` | `55.42` | `+71.2%` | `190.0 GB/s` (`32.3%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 8192 | 2 | `6942.9 / 7057.7` | `-66.2%` | `17.73` | `1.36x` | `17.73 / 17.99 / 18.09` | `25079.6` | `56.22` | `40.54` | `+79.3%` | `200.1 GB/s` (`34.0%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 16384 | 1 | `22246.9 / 22246.9` | `-54.5%` | `23.33` | `1.27x` | `23.28 / 23.49 / 23.63` | `46109.0` | `42.87` | `22.20` | `+72.0%` | `203.9 GB/s` (`34.6%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 32768 | 1 | `77051.5 / 77051.5` | `-40.8%` | `32.66` | `1.19x` | `32.57 / 32.89 / 33.15` | `110465.6` | `30.62` | `9.27` | `+53.7%` | `219.6 GB/s` (`37.3%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 1024 | 3 | `840.8 / 843.8` | `-80.0%` | `20.87` | `1.70x` | `20.92 / 21.23 / 21.45` | `22192.1` | `47.92` | `92.26` | `+82.7%` | `130.2 GB/s` (`22.1%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 2048 | 3 | `1071.4 / 2146.6` | `-75.5%` | `22.02` | `1.66x` | `22.06 / 22.42 / 22.64` | `24582.6` | `43.48` | `83.25` | `+88.1%` | `137.1 GB/s` (`23.3%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 4096 | 2 | `2643.2 / 5313.4` | `-72.5%` | `24.32` | `1.60x` | `24.33 / 24.71 / 25.85` | `29918.3` | `37.38` | `67.82` | `+94.4%` | `149.0 GB/s` (`25.3%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 8192 | 2 | `7474.8 / 15069.4` | `-63.4%` | `28.78` | `1.50x` | `28.79 / 29.20 / 36.75` | `43551.2` | `28.11` | `46.00` | `+92.0%` | `167.9 GB/s` (`28.5%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 16384 | 1 | `21650.7 / 44232.8` | `-55.8%` | `39.01` | `1.37x` | `39.14 / 39.53 / 47.61` | `83912.7` | `16.43` | `24.33` | `+81.8%` | `185.8 GB/s` (`31.6%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 32768 | 1 | `76797.7 / 153457.0` | `-41.2%` | `56.83` | `1.25x` | `57.02 / 58.01 / 67.83` | `211013.7` | `7.62` | `9.68` | `+58.2%` | `212.6 GB/s` (`36.1%`) |

- **KV-scaling slope (`p=1024 → 32768`):**
  - `c=1`: `0.609 ms/1k` on `F16` (`248.1 GB/s` = `42.1%`), `0.606 ms/1k` on `Q4_0` (`249.1 GB/s` = `42.3%`).
  - `c=2`: `1.159 ms/1k` on `F16` (`260.5 GB/s` = `44.2%`), `1.160 ms/1k` on `Q4_0` (`260.3 GB/s` = `44.2%`).

---

## 9. Scheduled `dirKT` + CoreX SME Prefill FlashAttention v2 (2026-12-17)

Commit on `exp/iluvatar-mentor-w4a16`:
- `9c94de8` (`perf(iluvatar): add scheduled dirKT CoreX-SME prefill FlashAttention v2`)
- **Bundle:** `/root/flagos-iluvatar-kernels-r2-mc` (`2,795` kernels, `+35` v2 prefill/scheduler cubins, `autotune=multi-config`, `top-k=3`, `commit=pkg-5.3.5`).
- **Correctness gates:**
  - Local macOS: C11 header check PASS; Release `ctest` `6/6` PASS; `test-backend-ops -o FLASH_ATTN_EXT` `477/477` PASS; ASan+UBSan `ctest` `6/6` PASS; `test_update_bundle.py` `9/9` PASS.
  - BI-V150: `flagos-check-iluvatar --expect-device` (including Case 13h) PASS; `test-backend-ops -b FlagOS:Iluvatar:0 -o FLASH_ATTN_EXT` `456/456` PASS.

### 9.1 Isolated Ablation Progression (`Q=1024, KV=16384`, `Hq=32, Hkv=8, D=128`, `F16` KV + `F16` Mask)

Hardware context (`torch.cuda.get_device_properties(0)`): `16` SMs, warp size `64`, `131072 B` (`128 KiB`) shared memory per SM/block. PyTorch SDPA (`F16`) reference ceiling: `3647.9 us` (`131.32 ms/36L`, `73.00 TFLOPS`).

| Variant | Latency / Layer | `36` Layers | Shared Mem | `use_sme` | Speedup vs. v1 AOT |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Prior v1 AOT (`tl.trans(k)`, `i64`, `attrs=None`, `use_sme=0`, `128x64 w8 s1`) | `54498.8 us` | `1961.96 ms` | `49152 B` | `0` | `1.00x` |
| Prior v1 + `i32` + `use_sme=47` (still `tl.trans(k)` + per-tile mask) | `24234.8 us` | `872.45 ms` | `49152 B` | `47` | `2.25x` |
| Direct `K^T` load (`dirKT`) unmasked `128x64 w8 s1` (`exp2`, `i32`, `sme=15`) | `7380.2 us` | `265.69 ms` | `49152 B` | `15` | `7.38x` |
| `dirKT` `128x128 w8 s1` (2 CTAs/SM) + `h-first` grid + `l_ij = sum(p)` before `tl.dot(p,v,acc)` | `5693.1 us` | `204.95 ms` | `65536 B` | `79` | `9.57x` |
| Scheduled v2 (`ZeroRange` + `PartialIdx`), fused `k_start` scalar base advance, AOT `attrs=div16, use_sme=7` | `5598.8 us` | `201.56 ms` | `65536 B` | `7` | `9.73x` |

### 9.2 Same-Bundle `llama-bench` A/B (`FLAGOS_ILUVATAR_ATTN_PREFILL_V2=0` vs. `=1`, `-ngl 999 -fa 1 -ub 1024 -n 0 -r 1`)

| Model | Test | Prior v1 (`V2=0`) | New v2 (`V2=1`) | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| `Qwen3-4B Q4_0` | `pp1024` | `2339.72 t/s` | `2455.50 t/s` | `1.05x` |
| `Qwen3-4B Q4_0` | `pp4096` | `1495.10 t/s` | `2694.36 t/s` | `1.80x` |
| `Qwen3-4B Q4_0` | `pp16384` | `737.03 t/s` | `1831.51 t/s` | `2.49x` |
| `Qwen3-4B Q4_0` | `pp32768` | `433.95 t/s` | `1780.02 t/s` | `4.10x` |
| `Qwen3-4B F16` | `pp1024` | `2449.77 t/s` | `2567.49 t/s` | `1.05x` |
| `Qwen3-4B F16` | `pp4096` | `1714.40 t/s` | `3004.17 t/s` | `1.75x` |
| `Qwen3-4B F16` | `pp16384` | `770.21 t/s` | `2420.95 t/s` | `3.14x` |
| `Qwen3-4B F16` | `pp32768` | `429.49 t/s` | `1854.33 t/s` | `4.32x` |

### 9.3 Live Per-Op `GGML_FLAGOS_OP_STATS` (`Qwen3-4B Q4_0`, `rows=1024`, 36 layers)

- `n_kv = 1024`: `attn_masked_prefill_v2` = `12.68 ms` (down from `104.89 ms`, `8.27x`); total chunk GPU time = `328.61 ms` (down from `419.37 ms`).
- `n_kv = 16384` (final chunk of `pp16384`): `attn_masked_prefill_v2` = `202.37 ms` + `attn_mask_classify_v2_mf16` = `6.95 ms` (`209.32 ms` combined vs. `~1962 ms` v1 AOT, `9.37x`); total chunk GPU time = `562.03 ms`.

### 9.4 Targeted `llama-server` TTFT Verification (`p=1k, 4k, 16k, 32k`, `g=128`, `c=1, 2`, `r=1`, `-ub 1024`)

All `16/16` runs: `Cold OK = PASS`, `37/37` layers offloaded, `Graph Splits = [2]`. TTFT deltas are vs. Section 8.4 (`2,760` kernels).

| Model | `c` | Prompt | Section 8.4 TTFT p50 / p95 (ms) | New v2 TTFT p50 / p95 (ms) | TTFT p50 Δ | TTFT Speedup | New TPOT p50 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B-f16` | 1 | 1024 | `609.5 / 687.5` | `369.5 / 369.5` | `-39.4%` | `1.65x` | `21.63` |
| `Qwen3-4B-f16` | 1 | 4096 | `2776.8 / 3283.1` | `1376.9 / 1376.9` | `-50.4%` | `2.02x` | `23.31` |
| `Qwen3-4B-f16` | 1 | 16384 | `21688.3 / 21688.3` | `6799.3 / 6799.3` | `-68.6%` | `3.19x` | `31.29` |
| `Qwen3-4B-f16` | 1 | 32768 | `76496.3 / 76496.3` | `19404.8 / 19404.8` | `-74.6%` | `3.94x` | `40.36` |
| `Qwen3-4B-f16` | 2 | 1024 | `794.0 / 807.3` | `413.5 / 907.7` | `-47.9%` | `1.92x` | `26.15` |
| `Qwen3-4B-f16` | 2 | 4096 | `2743.9 / 5266.5` | `1391.6 / 2926.2` | `-49.3%` | `1.97x` | `29.54` |
| `Qwen3-4B-f16` | 2 | 16384 | `21782.4 / 43991.2` | `7486.0 / 15223.2` | `-65.6%` | `2.91x` | `43.56` |
| `Qwen3-4B-f16` | 2 | 32768 | `75267.9 / 151210.8` | `18286.7 / 37159.0` | `-75.7%` | `4.12x` | `59.76` |
| `Qwen3-4B-Q4_0-pure` | 1 | 1024 | `447.0 / 820.0` | `568.8 / 568.8` | `+27.2%` (`r=1` cold) | `0.79x` | `13.75` |
| `Qwen3-4B-Q4_0-pure` | 1 | 4096 | `2479.5 / 2614.4` | `1470.6 / 1470.6` | `-40.7%` | `1.69x` | `15.38` |
| `Qwen3-4B-Q4_0-pure` | 1 | 16384 | `22246.9 / 22246.9` | `7296.2 / 7296.2` | `-67.2%` | `3.05x` | `23.15` |
| `Qwen3-4B-Q4_0-pure` | 1 | 32768 | `77051.5 / 77051.5` | `18752.0 / 18752.0` | `-75.7%` | `4.11x` | `32.61` |
| `Qwen3-4B-Q4_0-pure` | 2 | 1024 | `840.8 / 843.8` | `952.1 / 953.7` | `+13.2%` (`r=1` cold) | `0.88x` | `20.64` |
| `Qwen3-4B-Q4_0-pure` | 2 | 4096 | `2643.2 / 5313.4` | `1474.6 / 3057.2` | `-44.2%` | `1.79x` | `24.08` |
| `Qwen3-4B-Q4_0-pure` | 2 | 16384 | `21650.7 / 44232.8` | `7203.4 / 15216.7` | `-66.7%` | `3.01x` | `37.98` |
| `Qwen3-4B-Q4_0-pure` | 2 | 32768 | `76797.7 / 153457.0` | `18574.0 / 37953.6` | `-75.8%` | `4.13x` | `53.96` |

---

## 10. Contiguous Elementwise Fast Paths & Graph-Plan Reuse (`2,812` Kernels, 2026-12-17)

Commits on `exp/iluvatar-mentor-w4a16`:
- `54cc258` (`perf(iluvatar): add contiguous flat/rowbcast elementwise fast paths for CPY, MUL, and SwiGLU`)
- `deb5fb6` (`perf(iluvatar): reuse activation casts and mask schedules across graph plan and add ADD rowbcast`)
- **Bundle:** `/root/flagos-iluvatar-kernels-r2-mc` (`2,812` kernels: `+14` flat/rowbcast CPY/MUL/SwiGLU + `+3` `add_*_rowbcast` cubins).
- **Correctness gates:**
  - Local macOS: C11 header check PASS; Release `ctest` `6/6` PASS; `test-backend-ops` `CPY 168/168`, `MUL 98/98`, `SWIGLU 8/8`, `ADD 100/100` PASS; ASan+UBSan `ctest` `6/6` PASS (0 sanitizer/`PROT_NONE` issues).
  - BI-V150: `flagos-check-iluvatar --expect-device` (including Case 14 & Case 14b) PASS; `test-backend-ops -b FlagOS:Iluvatar:0` `CPY 168/168`, `MUL 98/98`, `SWIGLU 8/8`, `ADD 100/100` PASS.

### 10.1 Combined Per-Op `GGML_FLAGOS_OP_STATS` Progression (`Qwen3-4B Q4_0`, `rows=1024`, 36 Layers)

- `cpy_f32_to_f16`: `89.84 ms` (`rank4`, `n=321`) → `14.95 ms` (`flat`, `n=321`) → `7.64–8.11 ms` (`flat` + plan cast reuse, `n=214`, `11.1x–11.8x`).
- `mul_f32` row-broadcast: `43.50 ms` (`rank4`, `n=143`) → `4.10 ms` (`mul_f32_rowbcast`, `n=143`, `10.6x`).
- `swiglu_f32_split`: `35.83 ms` (`rank4`, `n=35`) → `7.22 ms` (`swiglu_f32_split_flat`, `n=36`, `4.96x`).
- `cpy_f32_to_f32`: `16.29 ms` (`rank4`, `n=72`) → `2.96 ms` (`cpy_f32_to_f32_flat`, `n=72`, `5.49x`).
- `attn_mask_classify_v2` + `attn_mask_schedule_v2` (`n_kv=16384`): `~7.18 ms` (`n=36+36`) → `0.23 ms` (`n=1+1`, `-70` launches/chunk).
- Total `rows=1024` launches dropped `1547 → 1370` (`-177`/chunk); total `pp1024` GPU time dropped `328.61 ms → 166.25 ms` (`1.98x`); `rows=1` decode dropped `14.96 ms → 13.92 ms`.

### 10.2 Full 24-Row `llama-server` End-to-End Serving (`long-ctx-4b`, `--server-ub 1024`, `p=1k..32k`, `g=1024`, `c=1, 2`)

Flags: `-ngl 999 -fa on -ub 1024 --cache-ram 0 --no-cache-prompt --override-kv qwen3.context_length=int:40960`, `cache_prompt=false`, `ignore_eos=true`, `temperature=0`, `stream=true`. All `24/24` runs: `Cold OK = PASS`, `37/37` layers offloaded, `Graph Splits = [2]`. Deltas are vs. Section 8.4 (`2,760` kernels, prior to FA v2 + contiguous elementwise + plan reuse).

- **Startup & Peak VRAM (vs. Section 8.4):**
  - `Qwen3-4B-f16`: `c1` `12962 MiB` (`+64 MiB`), `5.0 s`; `c2` `17750 MiB` (`+60 MiB`), `5.0 s`
  - `Qwen3-4B-Q4_0-pure`: `c1` `7464 MiB` (`+12 MiB`), `4.0 s`; `c2` `12252 MiB` (`+12 MiB`), `4.0 s`

| Model | `c` | Prompt | Rep | TTFT p50 / p95 (ms) | TTFT vs Section 8.4 | TPOT p50 (ms) | TPOT vs Section 8.4 | ITL p50 / p95 / p99 (ms) | E2E p50 (ms) | Per-Req (`t/s`) | Total Out (`t/s`) | Out Δ vs Section 8.4 | Decode BW (`%` of `588.8 GB/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B-f16` | 1 | 1024 | 3 | `205.6 / 238.3` | `2.96x` | `20.73` | `1.04x` | `20.72 / 20.83 / 21.27` | `21412.7` | `48.24` | `47.81` | `+6.3%` | `398.7 GB/s` (`67.7%`) |
| `Qwen3-4B-f16` | 1 | 2048 | 3 | `405.2 / 508.8` | `2.89x` | `21.30` | `1.05x` | `21.30 / 21.41 / 21.69` | `22177.3` | `46.95` | `46.16` | `+7.6%` | `395.2 GB/s` (`67.1%`) |
| `Qwen3-4B-f16` | 1 | 4096 | 2 | `816.3 / 905.0` | `3.40x` | `22.38` | `1.05x` | `22.40 / 22.49 / 22.64` | `23713.9` | `44.68` | `43.01` | `+14.7%` | `389.6 GB/s` (`66.2%`) |
| `Qwen3-4B-f16` | 1 | 8192 | 2 | `1835.3 / 1855.6` | `3.72x` | `24.63` | `1.04x` | `24.65 / 24.75 / 24.90` | `27038.8` | `40.59` | `37.84` | `+23.9%` | `378.5 GB/s` (`64.3%`) |
| `Qwen3-4B-f16` | 1 | 16384 | 1 | `4266.7 / 4266.7` | `5.08x` | `30.18` | `1.04x` | `30.17 / 30.34 / 30.44` | `35141.4` | `33.13` | `29.13` | `+52.9%` | `348.9 GB/s` (`59.3%`) |
| `Qwen3-4B-f16` | 1 | 32768 | 1 | `12045.4 / 12045.4` | `6.35x` | `39.31` | `1.03x` | `39.21 / 39.55 / 39.62` | `52256.0` | `25.44` | `19.59` | `+125.7%` | `329.3 GB/s` (`55.9%`) |
| `Qwen3-4B-f16` | 2 | 1024 | 3 | `470.1 / 624.7` | `1.69x` | `24.72` | `1.06x` | `24.81 / 25.00 / 25.67` | `25752.9` | `40.46` | `79.51` | `+7.7%` | `343.5 GB/s` (`58.3%`) |
| `Qwen3-4B-f16` | 2 | 2048 | 3 | `542.5 / 957.9` | `2.41x` | `25.84` | `1.06x` | `25.99 / 26.11 / 26.36` | `27310.5` | `38.18` | `74.82` | `+10.9%` | `340.3 GB/s` (`57.8%`) |
| `Qwen3-4B-f16` | 2 | 4096 | 2 | `837.2 / 1772.2` | `3.28x` | `28.09` | `1.06x` | `28.18 / 28.31 / 31.75` | `30349.1` | `34.66` | `67.28` | `+16.9%` | `334.6 GB/s` (`56.8%`) |
| `Qwen3-4B-f16` | 2 | 8192 | 2 | `1762.4 / 3680.6` | `4.29x` | `32.51` | `1.05x` | `32.68 / 32.79 / 37.15` | `36797.0` | `29.22` | `55.44` | `+35.0%` | `326.2 GB/s` (`55.4%`) |
| `Qwen3-4B-f16` | 2 | 16384 | 1 | `4327.2 / 8919.0` | `5.03x` | `42.88` | `1.04x` | `43.05 / 43.42 / 49.57` | `52496.6` | `21.24` | `38.79` | `+69.8%` | `303.7 GB/s` (`51.6%`) |
| `Qwen3-4B-f16` | 2 | 32768 | 1 | `12035.2 / 25282.9` | `6.25x` | `60.30` | `1.03x` | `60.41 / 61.35 / 67.97` | `86281.4` | `13.78` | `23.54` | `+147.0%` | `296.1 GB/s` (`50.3%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 1024 | 3 | `213.6 / 215.9` | `2.09x` | `12.78` | `1.09x` | `12.80 / 12.88 / 13.08` | `13283.0` | `78.27` | `77.07` | `+10.1%` | `195.0 GB/s` (`33.1%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 2048 | 3 | `412.3 / 430.5` | `2.64x` | `13.32` | `1.08x` | `13.35 / 13.44 / 13.50` | `14041.6` | `75.06` | `72.90` | `+12.8%` | `198.4 GB/s` (`33.7%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 4096 | 2 | `868.9 / 890.1` | `2.85x` | `14.44` | `1.07x` | `14.49 / 14.59 / 14.65` | `15643.3` | `69.00` | `65.13` | `+17.5%` | `203.9 GB/s` (`34.6%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 8192 | 2 | `1843.0 / 1936.5` | `3.77x` | `16.72` | `1.06x` | `16.75 / 16.84 / 16.90` | `18956.0` | `59.78` | `53.75` | `+32.6%` | `212.2 GB/s` (`36.0%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 16384 | 1 | `4604.1 / 4604.1` | `4.83x` | `22.21` | `1.05x` | `22.18 / 22.37 / 22.46` | `27320.1` | `45.03` | `37.47` | `+68.8%` | `214.2 GB/s` (`36.4%`) |
| `Qwen3-4B-Q4_0-pure` | 1 | 32768 | 1 | `12597.6 / 12597.6` | `6.12x` | `31.47` | `1.04x` | `31.38 / 31.69 / 31.77` | `44791.7` | `31.78` | `22.85` | `+146.5%` | `227.9 GB/s` (`38.7%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 1024 | 3 | `427.1 / 641.5` | `1.97x` | `19.35` | `1.08x` | `19.48 / 19.60 / 19.96` | `20309.0` | `51.66` | `100.72` | `+9.2%` | `140.5 GB/s` (`23.9%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 2048 | 3 | `588.8 / 1058.4` | `1.82x` | `20.53` | `1.07x` | `20.65 / 20.79 / 21.54` | `21839.0` | `47.91` | `93.58` | `+12.4%` | `147.1 GB/s` (`25.0%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 4096 | 2 | `1001.7 / 1937.6` | `2.64x` | `22.78` | `1.07x` | `22.88 / 23.04 / 23.88` | `24994.5` | `42.47` | `81.12` | `+19.6%` | `159.1 GB/s` (`27.0%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 8192 | 2 | `1951.8 / 3980.1` | `3.83x` | `27.13` | `1.06x` | `27.32 / 27.43 / 32.05` | `31620.0` | `34.48` | `64.55` | `+40.3%` | `178.1 GB/s` (`30.2%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 16384 | 1 | `4626.6 / 9545.0` | `4.68x` | `37.51` | `1.04x` | `37.71 / 38.07 / 43.96` | `47699.8` | `23.75` | `42.73` | `+75.6%` | `193.2 GB/s` (`32.8%`) |
| `Qwen3-4B-Q4_0-pure` | 2 | 32768 | 1 | `12817.0 / 26888.4` | `5.99x` | `54.98` | `1.03x` | `55.13 / 56.06 / 62.32` | `82565.9` | `14.67` | `24.63` | `+154.4%` | `219.7 GB/s` (`37.3%`) |
