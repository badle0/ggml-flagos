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
