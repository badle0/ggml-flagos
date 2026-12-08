# Head-to-Head Report: `FlagOS:SpacemiT:0` vs. `SPACEMIT0`

- **Generated:** 2026-12-08T03:38:16.257609+00:00
- **Host:** `k3` (`riscv64`, `Linux`)
- **Targets:** `FlagOS:SpacemiT:0` (FlagOS) vs. `SPACEMIT0` (baseline)
- **Speedup convention:** `> 1.00x` = **`FlagOS:SpacemiT:0` faster**, `< 1.00x` = **`SPACEMIT0` faster** (regression flag `< 0.95x`).

## 1. Executive Summary

- **Cold-DRAM Op Micro-Bench (`ops`):** 174 comparable cases — **94 FlagOS wins** (>=1.05x), **39 parity**, **41 regressions** (<0.95x), overall geometric mean **1.18x**.
  - Per-suite geomean: `elem`: **1.42x** (45 cases), `fa`: **1.20x** (18 cases), `gdn`: **1.29x** (17 cases), `mm`: **0.92x** (63 cases), `mmid`: **1.03x** (24 cases), `repack`: **3.59x** (7 cases)

| Model | Metric | `FlagOS:SpacemiT:0` | `SPACEMIT0` | Speedup |
| --- | --- | ---: | ---: | ---: |
| `Qwen3-0.6B-Q4_0.gguf` | `pp128` | 1038.64 t/s | 1201.22 t/s | **0.86x** (REGR) |
| `Qwen3-0.6B-Q4_0.gguf` | `pp512` | 895.94 t/s | 1053.40 t/s | **0.85x** (REGR) |
| `Qwen3-0.6B-Q4_0.gguf` | `tg128` | 57.31 t/s | 51.92 t/s | **1.10x** (FlagOS) |
| `Qwen3-0.6B-Q4_0.gguf` | `tg32@d0` | 58.63 t/s | 54.74 t/s | **1.07x** (FlagOS) |
| `Qwen3-0.6B-Q4_0.gguf` | `tg32@d1024` | 36.32 t/s | 27.05 t/s | **1.34x** (FlagOS) |
| `Qwen3-0.6B-Q4_0.gguf` | `tg32@d4096` | 20.49 t/s | 11.49 t/s | **1.78x** (FlagOS) |
| `Qwen3-0.6B-Q4_0.gguf` | `pp512@d4096` | 191.50 t/s | 198.59 t/s | 0.96x |
| `Qwen3-0.6B-Q4_0.gguf` | `load_ms` | 2196.91 ms | 3403.54 ms | **1.55x** (FlagOS) |
| `Qwen3-4B-Q4_0.gguf` | `pp128` | 226.81 t/s | 242.65 t/s | **0.93x** (REGR) |
| `Qwen3-4B-Q4_0.gguf` | `pp512` | 230.20 t/s | 254.81 t/s | **0.90x** (REGR) |
| `Qwen3-4B-Q4_0.gguf` | `tg128` | 11.12 t/s | 10.20 t/s | **1.09x** (FlagOS) |
| `Qwen3-4B-Q4_0.gguf` | `tg32@d0` | 11.24 t/s | 10.36 t/s | **1.09x** (FlagOS) |
| `Qwen3-4B-Q4_0.gguf` | `tg32@d1024` | 9.74 t/s | 8.26 t/s | **1.18x** (FlagOS) |
| `Qwen3-4B-Q4_0.gguf` | `tg32@d4096` | 7.74 t/s | 5.41 t/s | **1.43x** (FlagOS) |
| `Qwen3-4B-Q4_0.gguf` | `pp512@d4096` | 66.95 t/s | 69.79 t/s | 0.96x |
| `Qwen3-4B-Q4_0.gguf` | `load_ms` | 4899.01 ms | 9059.26 ms | **1.85x** (FlagOS) |

## 3. Cold-DRAM Per-Op Micro-Benchmark Scoreboard (`ops`)

### Top FlagOS Wins

| Case | Op | `FlagOS:SpacemiT:0` (us) | `SPACEMIT0` (us) | Speedup |
| --- | --- | ---: | ---: | ---: |
| `repack_q4_1_2048x512x256` | `REPACK` | 60013.2 | 393292.0 | **6.55x** (FlagOS) |
| `repack_q6_K_2560x9728` | `REPACK` | 52127.3 | 267252.3 | **5.13x** (FlagOS) |
| `repack_q5_0_2560x9728` | `REPACK` | 9520.2 | 48717.9 | **5.12x** (FlagOS) |
| `repack_q8_0_2560x9728` | `REPACK` | 4769.8 | 23411.8 | **4.91x** (FlagOS) |
| `repack_q4_0_2048x512x256` | `REPACK` | 69542.4 | 256180.4 | **3.68x** (FlagOS) |
| `fa_f16_d128_hq32_hkv8_q8_kv4096_causal` | `FLASH_ATTN_EXT` | 21574.9 | 67664.1 | **3.14x** (FlagOS) |
| `repack_q4_0_2560x9728` | `REPACK` | 5987.1 | 16863.0 | **2.82x** (FlagOS) |
| `fa_f16_d128_hq32_hkv8_q1_kv4096_causal` | `FLASH_ATTN_EXT` | 1100.8 | 2784.0 | **2.53x** (FlagOS) |
| `elem_clamp_8_m1` | `CLAMP` | 12.3 | 29.1 | **2.36x** (FlagOS) |
| `gdn_softplus_16_m1` | `SOFTPLUS` | 12.8 | 30.2 | **2.36x** (FlagOS) |

### Largest Regressions / Gaps vs. Baseline

| Case | Op | `FlagOS:SpacemiT:0` (us) | `SPACEMIT0` (us) | Speedup |
| --- | --- | ---: | ---: | ---: |
| `mm_q4_1_2560x9728_m512` | `MUL_MAT` | 47574.3 | 8166.7 | **0.17x** (REGR) |
| `elem_rms_norm_mul_2560_m512` | `RMS_NORM+MUL` | 1887.1 | 389.9 | **0.21x** (REGR) |
| `mm_q4_1_2560x9728_m128` | `MUL_MAT` | 11823.9 | 2933.1 | **0.25x** (REGR) |
| `mm_q4_0_9728x2560_m31` | `MUL_MAT` | 3093.1 | 1406.5 | **0.45x** (REGR) |
| `elem_rms_norm_mul_2560_m128` | `RMS_NORM+MUL` | 170.0 | 77.9 | **0.46x** (REGR) |
| `mm_q4_1_2560x9728_m31` | `MUL_MAT` | 3245.1 | 1643.4 | **0.51x** (REGR) |
| `mm_q4_0_1024x3072_m512` | `MUL_MAT` | 3674.8 | 2075.3 | **0.56x** (REGR) |
| `mm_q4_1_2560x9728_m32` | `MUL_MAT` | 2868.4 | 1624.6 | **0.57x** (REGR) |
| `fa_f16_d256_hq16_hkv2_q4_kv4096_causal` | `FLASH_ATTN_EXT` | 5444.7 | 3303.3 | **0.61x** (REGR) |
| `mm_q4_1_2560x9728_m1` | `MUL_MAT` | 881.1 | 567.6 | **0.64x** (REGR) |

### Op Support / Capability Differences

| Case | Op | Type | `FlagOS:SpacemiT:0` | `SPACEMIT0` |
| --- | --- | --- | --- | --- |
| `elem_get_rows_q6_K_2560_m1` | `GET_ROWS` | `q6_K` | SUPPORTED (20.2 us) | UNSUPPORTED |
| `elem_get_rows_q4_0_2560_m1` | `GET_ROWS` | `q4_0` | SUPPORTED (17.9 us) | UNSUPPORTED |
| `elem_set_rows_q8_0_1024_m1` | `SET_ROWS` | `q8_0` | SUPPORTED (14.5 us) | UNSUPPORTED |
| `elem_get_rows_q6_K_2560_m128` | `GET_ROWS` | `q6_K` | SUPPORTED (142.5 us) | UNSUPPORTED |
| `elem_get_rows_q4_0_2560_m128` | `GET_ROWS` | `q4_0` | SUPPORTED (104.5 us) | UNSUPPORTED |
| `elem_set_rows_q8_0_1024_m128` | `SET_ROWS` | `q8_0` | SUPPORTED (313.3 us) | UNSUPPORTED |
| `elem_get_rows_q6_K_2560_m512` | `GET_ROWS` | `q6_K` | SUPPORTED (686.6 us) | UNSUPPORTED |
| `elem_get_rows_q4_0_2560_m512` | `GET_ROWS` | `q4_0` | SUPPORTED (401.4 us) | UNSUPPORTED |
| `elem_set_rows_q8_0_1024_m512` | `SET_ROWS` | `q8_0` | SUPPORTED (1382.0 us) | UNSUPPORTED |

### Suite `mm`

| Case | `FlagOS:SpacemiT:0` us | `SPACEMIT0` us | Speedup | `FlagOS:SpacemiT:0` GB/s | `SPACEMIT0` GB/s | NMSE (F / B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mm_q4_0_2560x9728_m1` | 455.1 | 583.6 | **1.28x** (FlagOS) | 30.89 | 24.09 | 1.8e-06 / 3.1e-08 |
| `mm_q4_0_2560x9728_m2` | 527.9 | 570.6 | **1.08x** (FlagOS) | 26.72 | 24.72 | 1.6e-06 / 3.4e-08 |
| `mm_q4_0_2560x9728_m4` | 517.6 | 580.6 | **1.12x** (FlagOS) | 27.44 | 24.46 | 2.4e-05 / 3.5e-08 |
| `mm_q4_0_2560x9728_m8` | 622.8 | 1352.8 | **2.17x** (FlagOS) | 23.12 | 10.65 | 2.2e-05 / 1.4e-05 |
| `mm_q4_0_2560x9728_m16` | 951.3 | 1377.3 | **1.45x** (FlagOS) | 15.55 | 10.74 | 2.2e-05 / 1.4e-05 |
| `mm_q4_0_2560x9728_m31` | 1815.3 | 1491.0 | **0.82x** (REGR) | 8.56 | 10.42 | 2.1e-05 / 1.4e-05 |
| `mm_q4_0_2560x9728_m32` | 1427.7 | 1460.2 | 1.02x | 10.91 | 10.67 | 1.4e-05 / 1.4e-05 |
| `mm_q4_0_2560x9728_m64` | 1819.0 | 1904.3 | 1.05x | 9.43 | 9.01 | 1.4e-05 / 1.4e-05 |
| `mm_q4_0_2560x9728_m128` | 2655.7 | 2770.1 | 1.04x | 7.64 | 7.33 | 1.4e-05 / 1.4e-05 |
| `mm_q4_0_2560x9728_m512` | 7604.9 | 8061.4 | **1.06x** (FlagOS) | 5.15 | 4.86 | 1.4e-05 / 1.4e-05 |
| `mm_q4_0_1024x3072_m1` | 90.5 | 115.5 | **1.28x** (FlagOS) | 19.74 | 15.46 | 2.0e-06 / 2.7e-08 |
| `mm_q4_0_2560x2560_m1` | 140.2 | 181.5 | **1.29x** (FlagOS) | 26.44 | 20.42 | 1.9e-06 / 3.2e-08 |
| `mm_q4_0_9728x2560_m1` | 501.3 | 627.8 | **1.25x** (FlagOS) | 28.04 | 22.39 | 1.9e-06 / 3.4e-08 |
| `mm_q4_1_2560x9728_m1` | 881.1 | 567.6 | **0.64x** (REGR) | 17.72 | 27.51 | 1.3e-05 / 6.3e-03 |
| `mm_q5_0_2560x9728_m1` | 868.6 | 971.9 | **1.12x** (FlagOS) | 19.77 | 17.67 | 3.1e-08 / 3.1e-08 |
| `mm_q6_K_2560x9728_m1` | 867.3 | 973.6 | **1.12x** (FlagOS) | 23.61 | 21.03 | 3.6e-05 / 3.6e-05 |
| `mm_q8_0_2560x9728_m1` | 872.7 | 982.7 | **1.13x** (FlagOS) | 30.38 | 26.98 | 3.1e-08 / 3.1e-08 |
| `mm_f32_2048x256_m1_router` | 44.3 | 62.6 | **1.41x** (FlagOS) | 47.56 | 33.64 | 3.0e-05 / 3.0e-05 |
| `mm_q4_0_1024x3072_m4` | 106.5 | 122.5 | **1.15x** (FlagOS) | 17.22 | 14.98 | 2.3e-05 / 3.1e-08 |
| `mm_q4_0_2560x2560_m4` | 175.9 | 190.9 | **1.09x** (FlagOS) | 21.43 | 19.74 | 2.4e-05 / 3.5e-08 |
| `mm_q4_0_9728x2560_m4` | 683.6 | 688.1 | 1.01x | 20.78 | 20.64 | 2.4e-05 / 3.2e-08 |
| `mm_q4_1_2560x9728_m4` | 1013.7 | 1468.9 | **1.45x** (FlagOS) | 15.55 | 10.73 | 1.4e-05 / 5.2e-03 |
| `mm_q5_0_2560x9728_m4` | 999.0 | 957.5 | 0.96x | 17.34 | 18.09 | 3.5e-08 / 3.5e-08 |
| `mm_q6_K_2560x9728_m4` | 1003.2 | 999.3 | 1.00x | 20.56 | 20.64 | 3.9e-05 / 3.9e-05 |
| `mm_q8_0_2560x9728_m4` | 999.2 | 965.5 | 0.97x | 26.68 | 27.61 | 3.5e-08 / 3.5e-08 |
| `mm_f32_2048x256_m4_router` | 64.5 | 78.0 | **1.21x** (FlagOS) | 33.09 | 27.35 | 2.7e-05 / 2.7e-05 |
| `mm_q4_0_1024x3072_m31` | 266.6 | 271.0 | 1.02x | 8.54 | 8.40 | 2.1e-05 / 1.4e-05 |
| `mm_q4_0_2560x2560_m31` | 550.6 | 461.6 | **0.84x** (REGR) | 7.85 | 9.36 | 2.1e-05 / 1.4e-05 |
| `mm_q4_0_9728x2560_m31` | 3093.1 | 1406.5 | **0.45x** (REGR) | 5.02 | 11.04 | 2.1e-05 / 1.4e-05 |
| `mm_q4_1_2560x9728_m31` | 3245.1 | 1643.4 | **0.51x** (REGR) | 5.27 | 10.40 | 1.4e-05 / 5.7e-03 |
| `mm_q5_0_2560x9728_m31` | 3205.3 | 2531.9 | **0.79x** (REGR) | 5.82 | 7.36 | 3.5e-08 / 3.5e-08 |
| `mm_q6_K_2560x9728_m31` | 3211.1 | 2518.7 | **0.78x** (REGR) | 6.84 | 8.72 | 3.8e-05 / 3.8e-05 |
| `mm_q8_0_2560x9728_m31` | 3201.3 | 2519.2 | **0.79x** (REGR) | 8.74 | 11.11 | 3.5e-08 / 3.5e-08 |
| `mm_f32_2048x256_m31_router` | 126.5 | 153.5 | **1.21x** (FlagOS) | 18.84 | 15.52 | 2.8e-05 / 2.8e-05 |
| `mm_q4_0_1024x3072_m32` | 265.9 | 211.4 | **0.79x** (REGR) | 8.62 | 10.85 | 1.4e-05 / 1.4e-05 |
| `mm_q4_0_2560x2560_m32` | 407.5 | 430.0 | **1.06x** (FlagOS) | 10.66 | 10.10 | 1.4e-05 / 1.4e-05 |
| `mm_q4_0_9728x2560_m32` | 1291.3 | 1293.0 | 1.00x | 12.07 | 12.05 | 1.4e-05 / 1.4e-05 |
| `mm_q4_1_2560x9728_m32` | 2868.4 | 1624.6 | **0.57x** (REGR) | 5.97 | 10.55 | 1.4e-05 / 5.7e-03 |
| `mm_q5_0_2560x9728_m32` | 2853.1 | 2237.9 | **0.78x** (REGR) | 6.55 | 8.35 | 3.4e-08 / 3.4e-08 |
| `mm_q6_K_2560x9728_m32` | 2881.6 | 2248.1 | **0.78x** (REGR) | 7.64 | 9.79 | 3.8e-05 / 3.8e-05 |
| `mm_q8_0_2560x9728_m32` | 2848.5 | 2255.0 | **0.79x** (REGR) | 9.84 | 12.43 | 3.4e-08 / 3.4e-08 |
| `mm_f32_2048x256_m32_router` | 118.7 | 141.3 | **1.19x** (FlagOS) | 20.15 | 16.93 | 2.9e-05 / 2.9e-05 |
| `mm_q4_0_1024x3072_m128` | 530.4 | 383.2 | **0.72x** (REGR) | 7.29 | 10.09 | 1.4e-05 / 1.4e-05 |
| `mm_q4_0_2560x2560_m128` | 767.1 | 794.9 | 1.04x | 8.22 | 7.94 | 1.4e-05 / 1.4e-05 |
| `mm_q4_0_9728x2560_m128` | 2420.4 | 2546.8 | **1.05x** (FlagOS) | 8.39 | 7.97 | 1.4e-05 / 1.4e-05 |
| `mm_q4_1_2560x9728_m128` | 11823.9 | 2933.1 | **0.25x** (REGR) | 1.85 | 7.45 | 1.4e-05 / 5.7e-03 |
| `mm_q5_0_2560x9728_m128` | 11855.0 | 10634.4 | **0.90x** (REGR) | 1.97 | 2.20 | 3.5e-08 / 3.5e-08 |
| `mm_q6_K_2560x9728_m128` | 11845.4 | 10617.1 | **0.90x** (REGR) | 2.26 | 2.52 | 3.8e-05 / 3.8e-05 |
| `mm_q8_0_2560x9728_m128` | 11863.7 | 10634.2 | **0.90x** (REGR) | 2.76 | 3.08 | 3.5e-08 / 3.5e-08 |
| `mm_f32_2048x256_m128_router` | 358.8 | 323.8 | **0.90x** (REGR) | 9.13 | 10.12 | 2.9e-05 / 2.9e-05 |
| `mm_q4_0_1024x3072_m512` | 3674.8 | 2075.3 | **0.56x** (REGR) | 2.76 | 4.89 | 1.4e-05 / 1.4e-05 |
| `mm_q4_0_2560x2560_m512` | 2239.4 | 2280.4 | 1.02x | 6.33 | 6.21 | 1.4e-05 / 1.4e-05 |
| `mm_q4_0_9728x2560_m512` | 9177.4 | 9739.0 | **1.06x** (FlagOS) | 4.27 | 4.02 | 1.4e-05 / 1.4e-05 |
| `mm_q4_1_2560x9728_m512` | 47574.3 | 8166.7 | **0.17x** (REGR) | 0.86 | 4.99 | 1.4e-05 / 5.6e-03 |
| `mm_q5_0_2560x9728_m512` | 47478.2 | 41688.8 | **0.88x** (REGR) | 0.89 | 1.01 | 3.5e-08 / 3.5e-08 |
| `mm_q6_K_2560x9728_m512` | 47522.6 | 41713.5 | **0.88x** (REGR) | 0.96 | 1.09 | 3.8e-05 / 3.8e-05 |
| `mm_q8_0_2560x9728_m512` | 47527.6 | 41653.7 | **0.88x** (REGR) | 1.09 | 1.24 | 3.5e-08 / 3.5e-08 |
| `mm_f32_2048x256_m512_router` | 1278.5 | 1054.4 | **0.82x** (REGR) | 5.33 | 6.46 | 2.8e-05 / 2.8e-05 |
| `mm_q4_0_2560x151936_m1_head` | 7025.7 | 8853.8 | **1.26x** (FlagOS) | 31.23 | 24.78 | 1.8e-06 / 3.2e-08 |
| `mm_q6_K_2560x151936_m1_head` | 13463.9 | 14094.7 | 1.05x | 23.74 | 22.68 | 3.8e-05 / 3.8e-05 |
| `mm_q4_0_2560x151936_m4_head` | 7781.8 | 8665.7 | **1.11x** (FlagOS) | 28.43 | 25.53 | 2.3e-05 / 3.5e-08 |
| `mm_q6_K_2560x151936_m4_head` | 14961.6 | 13750.0 | **0.92x** (REGR) | 21.49 | 23.38 | 3.8e-05 / 3.8e-05 |
| `mm_q6_K_2048x248320_m1_q36head` | 17501.2 | 13195.8 | **0.75x** (REGR) | 23.89 | 31.69 | 3.8e-05 / 2.5e-05 |

### Suite `mmid`

| Case | `FlagOS:SpacemiT:0` us | `SPACEMIT0` us | Speedup | `FlagOS:SpacemiT:0` GB/s | `SPACEMIT0` GB/s | NMSE (F / B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mmid_q4_0_2048x512x256_u8_t1_uniform` | 203.5 | 192.0 | **0.94x** (REGR) | 23.31 | 24.70 | 5.1e-07 / 5.1e-07 |
| `mmid_q4_0_512x2048x256_u8_t1_uniform` | 193.7 | 194.9 | 1.01x | 24.78 | 24.63 | 5.2e-07 / 5.2e-07 |
| `mmid_q4_1_2048x512x256_u8_t1_uniform` | 252.9 | 190.0 | **0.75x** (REGR) | 20.83 | 27.72 | 2.6e-06 / 5.4e-03 |
| `mmid_q4_0_2048x512x256_u8_t4_uniform` | 626.8 | 650.2 | 1.04x | 27.45 | 26.46 | 5.3e-07 / 5.3e-07 |
| `mmid_q4_0_2048x512x256_u8_t4_clustered` | 206.5 | 260.5 | **1.26x** (FlagOS) | 23.32 | 18.49 | 2.1e-05 / 2.1e-05 |
| `mmid_q4_0_2048x512x256_u8_t4_skewed` | 470.6 | 524.2 | **1.11x** (FlagOS) | 27.78 | 24.94 | 5.4e-07 / 5.4e-07 |
| `mmid_q4_0_512x2048x256_u8_t4_uniform` | 652.2 | 697.9 | **1.07x** (FlagOS) | 26.73 | 24.98 | 5.3e-07 / 3.0e-06 |
| `mmid_q4_1_2048x512x256_u8_t4_uniform` | 729.3 | 657.6 | **0.90x** (REGR) | 26.20 | 29.05 | 1.8e-06 / 5.8e-03 |
| `mmid_q4_0_2048x512x256_u8_t32_uniform` | 3630.2 | 4262.4 | **1.17x** (FlagOS) | 26.05 | 22.19 | 3.1e-06 / 1.1e-05 |
| `mmid_q4_0_2048x512x256_u8_t32_clustered` | 652.2 | 750.0 | **1.15x** (FlagOS) | 15.68 | 13.63 | 2.5e-05 / 2.5e-05 |
| `mmid_q4_0_2048x512x256_u8_t32_skewed` | 2624.2 | 2855.5 | **1.09x** (FlagOS) | 21.65 | 19.90 | 1.4e-05 / 1.7e-05 |
| `mmid_q4_0_512x2048x256_u8_t32_uniform` | 3810.6 | 3875.7 | 1.02x | 25.30 | 24.87 | 3.1e-06 / 1.1e-05 |
| `mmid_q4_1_2048x512x256_u8_t32_uniform` | 4417.1 | 3982.1 | **0.90x** (REGR) | 23.77 | 26.36 | 4.5e-06 / 5.4e-03 |
| `mmid_q4_0_2048x512x256_u8_t128_uniform` | 6095.2 | 7049.6 | **1.16x** (FlagOS) | 24.71 | 21.36 | 1.4e-05 / 2.1e-05 |
| `mmid_q4_0_2048x512x256_u8_t128_clustered` | 2206.0 | 2815.2 | **1.28x** (FlagOS) | 18.54 | 14.53 | 2.5e-05 / 2.5e-05 |
| `mmid_q4_0_2048x512x256_u8_t128_skewed` | 5651.7 | 5996.3 | **1.06x** (FlagOS) | 19.65 | 18.53 | 1.8e-05 / 2.1e-05 |
| `mmid_q4_0_512x2048x256_u8_t128_uniform` | 6235.6 | 6921.1 | **1.11x** (FlagOS) | 25.33 | 22.82 | 1.4e-05 / 2.1e-05 |
| `mmid_q4_1_2048x512x256_u8_t128_uniform` | 9793.4 | 7829.4 | **0.80x** (REGR) | 17.05 | 21.33 | 1.5e-05 / 5.7e-03 |
| `mmid_q6_K_2048x512x256_u8_t1_uniform` | 345.8 | 355.3 | 1.03x | 19.97 | 19.44 | 3.9e-05 / 3.9e-05 |
| `mmid_q6_K_2048x512x256_u8_t32_uniform` | 6565.2 | 6762.0 | 1.03x | 20.95 | 20.34 | 3.8e-05 / 3.8e-05 |
| `mmid_q8_0_2048x512x256_u8_t1_uniform` | 361.2 | 352.6 | 0.98x | 24.75 | 25.35 | 3.3e-08 / 3.3e-08 |
| `mmid_q8_0_2048x512x256_u8_t32_uniform` | 6554.9 | 6769.8 | 1.03x | 27.14 | 26.28 | 3.3e-08 / 3.3e-08 |
| `mmid_q5_0_2048x512x256_u8_t1_uniform` | 358.1 | 358.0 | 1.00x | 16.17 | 16.18 | 3.3e-08 / 3.3e-08 |
| `mmid_q5_0_2048x512x256_u8_t32_uniform` | 6531.8 | 7279.7 | **1.11x** (FlagOS) | 17.67 | 15.85 | 3.3e-08 / 3.3e-08 |

### Suite `fa`

| Case | `FlagOS:SpacemiT:0` us | `SPACEMIT0` us | Speedup | `FlagOS:SpacemiT:0` GB/s | `SPACEMIT0` GB/s | NMSE (F / B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fa_f16_d128_hq32_hkv8_q1_kv256_causal` | 107.6 | 208.2 | **1.94x** (FlagOS) | 10.05 | 5.19 | 6.0e-06 / 6.0e-06 |
| `fa_f16_d128_hq32_hkv8_q1_kv1024_causal` | 371.2 | 796.2 | **2.14x** (FlagOS) | 11.39 | 5.31 | 2.6e-10 / 2.2e-05 |
| `fa_f16_d128_hq32_hkv8_q1_kv4096_causal` | 1100.8 | 2784.0 | **2.53x** (FlagOS) | 15.27 | 6.04 | 2.5e-10 / 9.6e-05 |
| `fa_f16_d128_hq32_hkv8_q1_kv8192_causal` | 2085.8 | 4676.6 | **2.24x** (FlagOS) | 16.10 | 7.18 | 2.3e-10 / 1.7e-04 |
| `fa_f16_d128_hq32_hkv8_q2_kv4096_causal` | 3102.6 | 3139.7 | 1.01x | 5.43 | 5.36 | 9.0e-05 / 9.0e-05 |
| `fa_f16_d128_hq32_hkv8_q4_kv4096_causal` | 3934.0 | 3995.3 | 1.02x | 4.30 | 4.23 | 9.3e-05 / 9.3e-05 |
| `fa_f16_d128_hq32_hkv8_q8_kv4096_causal` | 21574.9 | 67664.1 | **3.14x** (FlagOS) | 0.79 | 0.25 | 8.9e-05 / 8.9e-05 |
| `fa_f16_d128_hq32_hkv8_q128_kv128_causal` | 899.6 | 904.0 | 1.00x | 5.25 | 5.22 | 1.9e-08 / 1.9e-08 |
| `fa_f16_d128_hq32_hkv8_q128_kv128_nomask` | 1000.4 | 1008.6 | 1.01x | 4.72 | 4.68 | 3.0e-08 / 3.0e-08 |
| `fa_f16_d128_hq32_hkv8_q128_kv4096_causal` | 36769.1 | 36581.9 | 0.99x | 0.57 | 0.57 | 3.6e-08 / 3.6e-08 |
| `fa_f16_d128_hq32_hkv8_q512_kv512_causal` | 10168.7 | 10093.5 | 0.99x | 1.86 | 1.87 | 2.1e-08 / 2.1e-08 |
| `fa_f16_d128_hq32_hkv8_q512_kv512_nomask` | 15422.4 | 15220.9 | 0.99x | 1.22 | 1.24 | 3.1e-08 / 3.1e-08 |
| `fa_f16_d128_hq32_hkv8_q512_kv4608_causal` | 160451.8 | 159288.7 | 0.99x | 0.22 | 0.22 | 3.6e-08 / 3.6e-08 |
| `fa_f16_d256_hq16_hkv2_q1_kv1024_causal` | 256.9 | 206.7 | **0.80x** (REGR) | 8.29 | 10.30 | 2.4e-10 / 5.6e-06 |
| `fa_f16_d256_hq16_hkv2_q1_kv4096_causal` | 736.7 | 584.4 | **0.79x** (REGR) | 11.43 | 14.41 | 2.3e-10 / 2.2e-05 |
| `fa_f16_d256_hq16_hkv2_q4_kv4096_causal` | 5444.7 | 3303.3 | **0.61x** (REGR) | 1.56 | 2.58 | 2.2e-05 / 2.2e-05 |
| `fa_f16_d256_hq16_hkv2_q128_kv128_causal` | 539.0 | 549.4 | 1.02x | 8.27 | 8.11 | 1.9e-08 / 1.9e-08 |
| `fa_f16_d256_hq16_hkv2_q512_kv512_causal` | 4288.1 | 4159.2 | 0.97x | 4.16 | 4.29 | 2.1e-08 / 2.1e-08 |

### Suite `gdn`

| Case | `FlagOS:SpacemiT:0` us | `SPACEMIT0` us | Speedup | `FlagOS:SpacemiT:0` GB/s | `SPACEMIT0` GB/s | NMSE (F / B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gdn_sv128_h16_t1` | 55.6 | 81.2 | **1.46x** (FlagOS) | 38.32 | 26.23 | 5.7e-17 / 5.7e-17 |
| `gdn_sv128_h16_t4` | 156.1 | 192.2 | **1.23x** (FlagOS) | 14.28 | 11.60 | 2.2e-16 / 2.2e-16 |
| `gdn_sv128_h16_t16` | 1664.9 | 2136.3 | **1.28x** (FlagOS) | 1.57 | 1.23 | 1.9e-16 / 1.9e-16 |
| `gdn_sv128_h16_t128` | 4331.6 | 3703.4 | **0.85x** (REGR) | 1.45 | 1.70 | 1.7e-16 / 1.7e-16 |
| `gdn_ssm_conv_d4096_k4_t1` | 23.7 | 40.0 | **1.68x** (FlagOS) | 6.21 | 3.69 | 0.0e+00 / 2.5e-15 |
| `gdn_ssm_conv_d4096_k4_t16` | 131.5 | 144.7 | **1.10x** (FlagOS) | 4.86 | 4.42 | 2.6e-15 / 2.6e-15 |
| `gdn_ssm_conv_d4096_k4_t128` | 757.2 | 757.3 | 1.00x | 5.69 | 5.69 | 2.7e-15 / 2.7e-15 |
| `gdn_concat_ssm_conv_d4096_t1` | 44.8 | 35.7 | **0.80x** (REGR) | 3.29 | 4.13 | 0.0e+00 / 2.9e-15 |
| `gdn_concat_ssm_conv_d4096_t128` | 425.1 | 329.0 | **0.77x** (REGR) | 10.14 | 13.10 | 2.6e-15 / 2.6e-15 |
| `gdn_l2_norm_128x16_m1` | 13.2 | 30.5 | **2.31x** (FlagOS) | 1.24 | 0.54 | 0.0e+00 / 0.0e+00 |
| `gdn_silu_4096_m1` | 26.8 | 32.0 | **1.20x** (FlagOS) | 1.22 | 1.02 | 0.0e+00 / 0.0e+00 |
| `gdn_sigmoid_4096_m1` | 27.0 | 31.6 | **1.17x** (FlagOS) | 1.21 | 1.04 | 1.2e-15 / 1.2e-15 |
| `gdn_softplus_16_m1` | 12.8 | 30.2 | **2.36x** (FlagOS) | 0.01 | 0.00 | 3.5e-17 / 3.5e-17 |
| `gdn_l2_norm_128x16_m128` | 81.2 | 125.3 | **1.54x** (FlagOS) | 25.81 | 16.74 | 0.0e+00 / 0.0e+00 |
| `gdn_silu_4096_m128` | 252.2 | 313.5 | **1.24x** (FlagOS) | 16.63 | 13.38 | 0.0e+00 / 0.0e+00 |
| `gdn_sigmoid_4096_m128` | 254.0 | 316.2 | **1.24x** (FlagOS) | 16.51 | 13.26 | 1.2e-15 / 1.2e-15 |
| `gdn_softplus_16_m128` | 17.5 | 31.6 | **1.81x** (FlagOS) | 0.94 | 0.52 | 1.1e-15 / 1.1e-15 |

### Suite `elem`

| Case | `FlagOS:SpacemiT:0` us | `SPACEMIT0` us | Speedup | `FlagOS:SpacemiT:0` GB/s | `SPACEMIT0` GB/s | NMSE (F / B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `elem_rms_norm_2560_m1` | 13.7 | 29.5 | **2.15x** (FlagOS) | 1.49 | 0.69 | 0.0e+00 / 0.0e+00 |
| `elem_rms_norm_mul_2560_m1` | 15.0 | 30.5 | **2.03x** (FlagOS) | 2.05 | 1.01 | 0.0e+00 / 2.2e-14 |
| `elem_rope_norm_128x32_m1` | 24.5 | 41.2 | **1.69x** (FlagOS) | 1.34 | 0.79 | 7.9e-16 / 7.9e-16 |
| `elem_rope_neox_128x32_m1` | 19.0 | 36.1 | **1.90x** (FlagOS) | 1.72 | 0.91 | 0.0e+00 / 0.0e+00 |
| `elem_swiglu_9728_m1` | 17.5 | 34.5 | **1.97x** (FlagOS) | 6.66 | 3.38 | 0.0e+00 / 0.0e+00 |
| `elem_add_2560_m1` | 13.0 | 29.7 | **2.28x** (FlagOS) | 2.36 | 1.03 | 0.0e+00 / 0.0e+00 |
| `elem_mul_2560_m1` | 13.0 | 29.4 | **2.27x** (FlagOS) | 2.37 | 1.04 | 0.0e+00 / 0.0e+00 |
| `elem_mul_bcast_2560_m1` | 13.0 | 29.5 | **2.28x** (FlagOS) | 2.37 | 1.04 | 0.0e+00 / 0.0e+00 |
| `elem_soft_max_256_m1` | 13.1 | 28.8 | **2.20x** (FlagOS) | 0.16 | 0.07 | 0.0e+00 / 0.0e+00 |
| `elem_argsort_256_m1` | 31.7 | 47.3 | **1.49x** (FlagOS) | 0.06 | 0.04 | 0.0e+00 / 0.0e+00 |
| `elem_sum_rows_8_m1` | 12.6 | 29.3 | **2.33x** (FlagOS) | 0.00 | 0.00 | 0.0e+00 / 0.0e+00 |
| `elem_clamp_8_m1` | 12.3 | 29.1 | **2.36x** (FlagOS) | 0.01 | 0.00 | 0.0e+00 / 0.0e+00 |
| `elem_div_8_m1` | 13.0 | 29.7 | **2.29x** (FlagOS) | 0.01 | 0.00 | 0.0e+00 / 0.0e+00 |
| `elem_get_rows_f32_2560_m1` | 13.0 | 30.3 | **2.32x** (FlagOS) | 1.57 | 0.68 | 0.0e+00 / 0.0e+00 |
| `elem_get_rows_q6_K_2560_m1` | 20.2 | - | - | 0.61 | - | 0.0e+00 / - |
| `elem_get_rows_q4_0_2560_m1` | 17.9 | - | - | 0.65 | - | 0.0e+00 / - |
| `elem_set_rows_f16_1024_m1` | 13.0 | 30.0 | **2.30x** (FlagOS) | 0.47 | 0.20 | 0.0e+00 / 0.0e+00 |
| `elem_set_rows_q8_0_1024_m1` | 14.5 | - | - | 0.36 | - | 0.0e+00 / - |
| `elem_rms_norm_2560_m128` | 127.6 | 218.9 | **1.72x** (FlagOS) | 20.54 | 11.98 | 2.5e-15 / 2.5e-15 |
| `elem_rms_norm_mul_2560_m128` | 170.0 | 77.9 | **0.46x** (REGR) | 15.48 | 33.78 | 1.6e-15 / 4.4e-15 |
| `elem_rope_norm_128x32_m128` | 1131.6 | 1155.0 | 1.02x | 3.71 | 3.63 | 7.9e-16 / 7.9e-16 |
| `elem_rope_neox_128x32_m128` | 505.1 | 546.9 | **1.08x** (FlagOS) | 8.30 | 7.67 | 0.0e+00 / 0.0e+00 |
| `elem_swiglu_9728_m128` | 653.1 | 678.5 | 1.04x | 22.88 | 22.02 | 0.0e+00 / 0.0e+00 |
| `elem_add_2560_m128` | 172.7 | 191.4 | **1.11x** (FlagOS) | 22.77 | 20.54 | 0.0e+00 / 0.0e+00 |
| `elem_mul_2560_m128` | 178.5 | 188.4 | **1.06x** (FlagOS) | 22.03 | 20.87 | 0.0e+00 / 0.0e+00 |
| `elem_mul_bcast_2560_m128` | 68.2 | 78.1 | **1.14x** (FlagOS) | 38.56 | 33.70 | 0.0e+00 / 0.0e+00 |
| `elem_soft_max_256_m128` | 23.3 | 39.5 | **1.70x** (FlagOS) | 11.26 | 6.63 | 3.3e-15 / 3.3e-15 |
| `elem_argsort_256_m128` | 352.5 | 382.4 | **1.08x** (FlagOS) | 0.74 | 0.69 | 0.0e+00 / 0.0e+00 |
| `elem_sum_rows_8_m128` | 13.7 | 30.1 | **2.20x** (FlagOS) | 0.34 | 0.15 | 1.6e-15 / 1.6e-15 |
| `elem_clamp_8_m128` | 14.1 | 30.3 | **2.14x** (FlagOS) | 0.58 | 0.27 | 0.0e+00 / 0.0e+00 |
| `elem_div_8_m128` | 16.8 | 32.4 | **1.93x** (FlagOS) | 0.52 | 0.27 | 0.0e+00 / 0.0e+00 |
| `elem_get_rows_f32_2560_m128` | 71.7 | 89.8 | **1.25x** (FlagOS) | 36.58 | 29.18 | 0.0e+00 / 0.0e+00 |
| `elem_get_rows_q6_K_2560_m128` | 142.5 | - | - | 11.08 | - | 0.0e+00 / - |
| `elem_get_rows_q4_0_2560_m128` | 104.5 | - | - | 14.31 | - | 0.0e+00 / - |
| `elem_set_rows_f16_1024_m128` | 23.0 | 39.1 | **1.70x** (FlagOS) | 34.26 | 20.10 | 0.0e+00 / 0.0e+00 |
| `elem_set_rows_q8_0_1024_m128` | 313.3 | - | - | 2.12 | - | 0.0e+00 / - |
| `elem_rms_norm_2560_m512` | 1030.1 | 1067.6 | 1.04x | 10.18 | 9.82 | 2.2e-15 / 2.2e-15 |
| `elem_rms_norm_mul_2560_m512` | 1887.1 | 389.9 | **0.21x** (REGR) | 5.56 | 26.92 | 2.2e-15 / 4.1e-15 |
| `elem_rope_norm_128x32_m512` | 4520.7 | 4599.3 | 1.02x | 3.71 | 3.65 | 8.1e-16 / 8.1e-16 |
| `elem_rope_neox_128x32_m512` | 2099.2 | 2026.7 | 0.97x | 7.99 | 8.28 | 0.0e+00 / 0.0e+00 |
| `elem_swiglu_9728_m512` | 3126.6 | 3251.5 | 1.04x | 19.12 | 18.38 | 0.0e+00 / 0.0e+00 |
| `elem_add_2560_m512` | 833.5 | 865.3 | 1.04x | 18.87 | 18.18 | 0.0e+00 / 0.0e+00 |
| `elem_mul_2560_m512` | 837.2 | 914.3 | **1.09x** (FlagOS) | 18.79 | 17.20 | 0.0e+00 / 0.0e+00 |
| `elem_mul_bcast_2560_m512` | 549.1 | 638.4 | **1.16x** (FlagOS) | 19.11 | 16.44 | 0.0e+00 / 0.0e+00 |
| `elem_soft_max_256_m512` | 53.6 | 70.1 | **1.31x** (FlagOS) | 19.57 | 14.95 | 3.6e-15 / 3.6e-15 |
| `elem_argsort_256_m512` | 1382.4 | 1443.0 | 1.04x | 0.76 | 0.73 | 0.0e+00 / 0.0e+00 |
| `elem_sum_rows_8_m512` | 16.2 | 32.3 | **2.00x** (FlagOS) | 1.14 | 0.57 | 2.2e-15 / 2.2e-15 |
| `elem_clamp_8_m512` | 18.8 | 32.5 | **1.73x** (FlagOS) | 1.74 | 1.01 | 0.0e+00 / 0.0e+00 |
| `elem_div_8_m512` | 27.2 | 40.4 | **1.49x** (FlagOS) | 1.28 | 0.86 | 0.0e+00 / 0.0e+00 |
| `elem_get_rows_f32_2560_m512` | 478.4 | 503.4 | **1.05x** (FlagOS) | 21.92 | 20.83 | 0.0e+00 / 0.0e+00 |
| `elem_get_rows_q6_K_2560_m512` | 686.6 | - | - | 9.20 | - | 0.0e+00 / - |
| `elem_get_rows_q4_0_2560_m512` | 401.4 | - | - | 14.90 | - | 0.0e+00 / - |
| `elem_set_rows_f16_1024_m512` | 147.4 | 162.9 | **1.11x** (FlagOS) | 21.34 | 19.31 | 0.0e+00 / 0.0e+00 |
| `elem_set_rows_q8_0_1024_m512` | 1382.0 | - | - | 1.92 | - | 3.4e-10 / - |

### Suite `repack`

| Case | `FlagOS:SpacemiT:0` us | `SPACEMIT0` us | Speedup | `FlagOS:SpacemiT:0` GB/s | `SPACEMIT0` GB/s | NMSE (F / B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `repack_q4_0_2560x9728` | 5987.1 | 16863.0 | **2.82x** (FlagOS) | 2.34 | 0.83 | - / - |
| `repack_q4_1_2560x9728` | 32481.2 | 28512.2 | **0.88x** (REGR) | 0.48 | 0.55 | - / - |
| `repack_q5_0_2560x9728` | 9520.2 | 48717.9 | **5.12x** (FlagOS) | 1.80 | 0.35 | - / - |
| `repack_q6_K_2560x9728` | 52127.3 | 267252.3 | **5.13x** (FlagOS) | 0.39 | 0.08 | - / - |
| `repack_q8_0_2560x9728` | 4769.8 | 23411.8 | **4.91x** (FlagOS) | 5.55 | 1.13 | - / - |
| `repack_q4_0_2048x512x256` | 69542.4 | 256180.4 | **3.68x** (FlagOS) | 2.17 | 0.59 | - / - |
| `repack_q4_1_2048x512x256` | 60013.2 | 393292.0 | **6.55x** (FlagOS) | 2.80 | 0.43 | - / - |

## 5. `llama-server` TTFT & ITL Grid (`ttft`)

| Model | Kind | Depth | Tail | `FlagOS:SpacemiT:0` (ms) | `SPACEMIT0` (ms) | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-0.6B-Q4_0.gguf` | `cold` | 0 | 1 | 18.9 | 20.6 | **1.09x** (FlagOS) |
| `Qwen3-0.6B-Q4_0.gguf` | `cold` | 0 | 4 | 23.8 | 23.3 | 0.98x |
| `Qwen3-0.6B-Q4_0.gguf` | `cold` | 0 | 32 | 53.7 | 56.8 | **1.06x** (FlagOS) |
| `Qwen3-0.6B-Q4_0.gguf` | `cold` | 0 | 128 | 126.1 | 112.4 | **0.89x** (REGR) |
| `Qwen3-0.6B-Q4_0.gguf` | `cold` | 0 | 512 | 584.2 | 481.1 | **0.82x** (REGR) |
| `Qwen3-0.6B-Q4_0.gguf` | `cached` | 1024 | 1 | 30.9 | 39.8 | **1.29x** (FlagOS) |
| `Qwen3-0.6B-Q4_0.gguf` | `cached` | 1024 | 4 | 49.3 | 49.9 | 1.01x |
| `Qwen3-0.6B-Q4_0.gguf` | `cached` | 1024 | 64 | 134.3 | 125.9 | **0.94x** (REGR) |
| `Qwen3-0.6B-Q4_0.gguf` | `itl` | 1024 | 4 | 30.4 | 39.1 | **1.29x** (FlagOS) |
| `Qwen3-0.6B-Q4_0.gguf` | `cached` | 4096 | 1 | 56.6 | 94.2 | **1.67x** (FlagOS) |
| `Qwen3-0.6B-Q4_0.gguf` | `cached` | 4096 | 4 | 125.6 | 125.6 | 1.00x |
| `Qwen3-0.6B-Q4_0.gguf` | `cached` | 4096 | 64 | 340.4 | 330.3 | 0.97x |
| `Qwen3-0.6B-Q4_0.gguf` | `itl` | 4096 | 4 | 51.8 | 89.8 | **1.73x** (FlagOS) |
| `Qwen3-4B-Q4_0.gguf` | `cold` | 0 | 1 | 89.6 | 96.8 | **1.08x** (FlagOS) |
| `Qwen3-4B-Q4_0.gguf` | `cold` | 0 | 4 | 109.0 | 113.6 | 1.04x |
| `Qwen3-4B-Q4_0.gguf` | `cold` | 0 | 32 | 246.9 | 262.6 | **1.06x** (FlagOS) |
| `Qwen3-4B-Q4_0.gguf` | `cold` | 0 | 128 | 564.5 | 518.0 | **0.92x** (REGR) |
| `Qwen3-4B-Q4_0.gguf` | `cold` | 0 | 512 | 2223.2 | 1960.0 | **0.88x** (REGR) |
| `Qwen3-4B-Q4_0.gguf` | `cached` | 1024 | 1 | 104.9 | 121.8 | **1.16x** (FlagOS) |
| `Qwen3-4B-Q4_0.gguf` | `cached` | 1024 | 4 | 147.1 | 149.8 | 1.02x |
| `Qwen3-4B-Q4_0.gguf` | `cached` | 1024 | 64 | 486.9 | 468.7 | 0.96x |
| `Qwen3-4B-Q4_0.gguf` | `itl` | 1024 | 4 | 104.7 | 122.3 | **1.17x** (FlagOS) |
| `Qwen3-4B-Q4_0.gguf` | `cached` | 4096 | 1 | 135.2 | 193.3 | **1.43x** (FlagOS) |
| `Qwen3-4B-Q4_0.gguf` | `cached` | 4096 | 4 | 258.4 | 258.3 | 1.00x |
| `Qwen3-4B-Q4_0.gguf` | `cached` | 4096 | 64 | 1014.0 | 994.0 | 0.98x |
| `Qwen3-4B-Q4_0.gguf` | `itl` | 4096 | 4 | 131.9 | 186.5 | **1.41x** (FlagOS) |

## 6. FlagOS Op-Level Attribution (`GGML_FLAGOS_OP_STATS`) & Switch Ablations

### `Qwen3-0.6B-Q4_0.gguf` — `pp128` (wall `122762.4 us`, kernel `120593.3 us`, launch `123227.3 us`, graphs=1)

| Step Label | Count | Wall (us) | Kernel (us) | Busy (us) | % Wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| `FLASH_ATTN_EXT.one-step q128 kv256` | 28 | 17291.2 | 17061.8 | 17241.6 | 14.1% |
| `MUL_MAT.f16.products ffn_gate q4_0 m128` | 27 | 9643.0 | 9552.1 | 9649.1 | 7.9% |
| `MUL_MAT.f16.products ffn_up q4_0 m128` | 27 | 9537.8 | 9421.3 | 9524.7 | 7.8% |
| `MUL_MAT.f16.products ffn_down q4_0 m128` | 24 | 7539.6 | 7484.7 | 7526.7 | 6.1% |
| `ROPE attn_q_norm r2048` | 28 | 7051.7 | 6969.4 | 7033.4 | 5.7% |
| `MUL_MAT.f16.products attn_q q4_0 m128` | 28 | 6935.2 | 6844.4 | 6921.3 | 5.6% |
| `MUL_MAT.f16.products attn_output q4_0 m128` | 28 | 6465.3 | 6355.1 | 6450.1 | 5.3% |
| `GLU SWIGLU r128` | 27 | 6176.8 | 6127.5 | 6163.2 | 5.0% |
| `MUL_MAT.gemm token_embd q6_K m1` | 1 | 5379.1 | 5373.8 | 5378.2 | 4.4% |
| `MUL_MAT.gemm ffn_down q4_1 m128` | 3 | 4469.3 | 4466.3 | 4467.1 | 3.6% |

### `Qwen3-0.6B-Q4_0.gguf` — `tg128` (wall `17336.2 us`, kernel `16231.0 us`, launch `17667.1 us`, graphs=128)

| Step Label | Count | Wall (us) | Kernel (us) | Busy (us) | % Wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| `MUL_MAT.gemm token_embd q6_K m1` | 1 | 5295.9 | 5280.2 | 5295.0 | 30.5% |
| `MUL_MAT.gemm ffn_gate q4_0 m1` | 28 | 1770.2 | 1702.9 | 1757.3 | 10.2% |
| `MUL_MAT.gemm ffn_up q4_0 m1` | 28 | 1745.5 | 1680.4 | 1732.5 | 10.1% |
| `MUL_MAT.gemm ffn_down q4_0 m1` | 25 | 1637.5 | 1518.2 | 1625.2 | 9.4% |
| `MUL_MAT.gemm attn_output q4_0 m1` | 28 | 1258.6 | 1162.6 | 1245.6 | 7.3% |
| `MUL_MAT.gemm attn_q q4_0 m1` | 28 | 1200.6 | 1140.5 | 1187.4 | 6.9% |
| `FLASH_ATTN_EXT.one-step q1 kv256` | 28 | 1018.1 | 976.1 | 1004.6 | 5.9% |
| `MUL_MAT.gemm attn_v q4_0 m1` | 28 | 652.2 | 599.9 | 639.3 | 3.8% |
| `MUL_MAT.gemm attn_k q4_0 m1` | 28 | 646.3 | 595.6 | 633.6 | 3.7% |
| `MUL_MAT.gemm ffn_down q4_1 m1` | 3 | 398.8 | 361.5 | 397.2 | 2.3% |

### `Qwen3-0.6B-Q4_0.gguf` — `pp512` (wall `574754.0 us`, kernel `562185.2 us`, launch `575500.0 us`, graphs=1)

| Step Label | Count | Wall (us) | Kernel (us) | Busy (us) | % Wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| `FLASH_ATTN_EXT.one-step q512 kv512` | 28 | 153661.3 | 153294.2 | 153638.5 | 26.7% |
| `GLU SWIGLU r512` | 27 | 32801.2 | 31613.0 | 32782.1 | 5.7% |
| `ROPE attn_q_norm r8192` | 28 | 27620.5 | 27383.2 | 27593.3 | 4.8% |
| `MUL_MAT.f16.products ffn_gate q4_0 m512` | 27 | 25823.9 | 25586.0 | 25808.5 | 4.5% |
| `MUL_MAT.f16.products ffn_up q4_0 m512` | 27 | 25643.6 | 25450.2 | 25626.6 | 4.5% |
| `MUL_MAT.f16.products ffn_down q4_0 m512` | 24 | 24981.3 | 23926.4 | 24965.3 | 4.3% |
| `MUL_MAT.f16.products attn_output q4_0 m512` | 28 | 21819.2 | 19161.9 | 21794.4 | 3.8% |
| `RMS_NORM attn_q_norm r8192` | 28 | 19990.8 | 16859.7 | 19971.7 | 3.5% |
| `MUL_MAT.f16.products attn_q q4_0 m512` | 28 | 19601.6 | 19346.8 | 19585.5 | 3.4% |
| `MUL_MAT.gemm ffn_down q4_1 m512` | 3 | 17980.4 | 17976.6 | 17977.1 | 3.1% |

### `Qwen3-0.6B-Q4_0.gguf` — `tg32@d4096` (wall `48389.8 us`, kernel `46351.8 us`, launch `48756.5 us`, graphs=31)

| Step Label | Count | Wall (us) | Kernel (us) | Busy (us) | % Wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| `FLASH_ATTN_EXT.partial q1 kv4352` | 28 | 31855.1 | 30896.7 | 31830.6 | 65.8% |
| `MUL_MAT.gemm token_embd q6_K m1` | 1 | 5236.0 | 5225.0 | 5235.0 | 10.8% |
| `MUL_MAT.gemm ffn_gate q4_0 m1` | 28 | 1722.6 | 1657.2 | 1709.3 | 3.6% |
| `MUL_MAT.gemm ffn_up q4_0 m1` | 28 | 1718.7 | 1654.0 | 1704.0 | 3.6% |
| `MUL_MAT.gemm ffn_down q4_0 m1` | 25 | 1626.4 | 1506.8 | 1614.1 | 3.4% |
| `MUL_MAT.gemm attn_output q4_0 m1` | 28 | 1232.1 | 1139.3 | 1219.5 | 2.5% |
| `MUL_MAT.gemm attn_q q4_0 m1` | 28 | 1184.2 | 1124.9 | 1170.9 | 2.4% |
| `MUL_MAT.gemm attn_v q4_0 m1` | 28 | 652.0 | 599.6 | 639.3 | 1.3% |
| `MUL_MAT.gemm attn_k q4_0 m1` | 28 | 636.8 | 586.6 | 623.3 | 1.3% |
| `MUL_MAT.gemm ffn_down q4_1 m1` | 3 | 375.2 | 338.2 | 373.8 | 0.8% |

### `Qwen3-4B-Q4_0.gguf` — `pp128` (wall `558187.6 us`, kernel `552303.0 us`, launch `559123.4 us`, graphs=1)

| Step Label | Count | Wall (us) | Kernel (us) | Busy (us) | % Wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| `MUL_MAT.f16.products ffn_gate q4_0 m128` | 35 | 73931.7 | 73727.3 | 73901.6 | 13.2% |
| `MUL_MAT.f16.products ffn_up q4_0 m128` | 35 | 73728.5 | 73603.0 | 73699.5 | 13.2% |
| `MUL_MAT.f16.products ffn_down q4_0 m128` | 31 | 65039.5 | 63938.9 | 65012.7 | 11.7% |
| `MUL_MAT.gemm ffn_down q4_1 m128` | 4 | 46063.9 | 46055.7 | 46057.0 | 8.3% |
| `FLASH_ATTN_EXT.one-step q128 kv256` | 36 | 46008.6 | 45295.6 | 45987.4 | 8.2% |
| `MUL_MAT.f16.products attn_q q4_0 m128` | 36 | 33382.4 | 33100.5 | 33354.4 | 6.0% |
| `MUL_MAT.f16.products attn_output q4_0 m128` | 36 | 32710.1 | 32197.7 | 32684.1 | 5.9% |
| `GLU SWIGLU r128` | 35 | 23519.9 | 23442.0 | 23496.1 | 4.2% |
| `MUL_MAT.f16.sum ffn_gate q4_0 m128` | 35 | 17098.4 | 16934.8 | 17076.1 | 3.1% |
| `MUL_MAT.f16.sum ffn_up q4_0 m128` | 35 | 17017.9 | 16889.6 | 16995.5 | 3.0% |

### `Qwen3-4B-Q4_0.gguf` — `tg128` (wall `89836.5 us`, kernel `86592.7 us`, launch `90371.5 us`, graphs=128)

| Step Label | Count | Wall (us) | Kernel (us) | Busy (us) | % Wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| `MUL_MAT.gemm ffn_gate q4_0 m1` | 36 | 16713.6 | 16467.2 | 16687.3 | 18.6% |
| `MUL_MAT.gemm ffn_up q4_0 m1` | 36 | 16478.0 | 16264.5 | 16452.3 | 18.3% |
| `MUL_MAT.gemm ffn_down q4_0 m1` | 32 | 15715.9 | 15115.1 | 15693.7 | 17.5% |
| `MUL_MAT.gemm token_embd q6_K m1` | 1 | 13691.1 | 13627.8 | 13690.0 | 15.2% |
| `MUL_MAT.gemm attn_output q4_0 m1` | 36 | 7447.1 | 7156.2 | 7425.3 | 8.3% |
| `MUL_MAT.gemm attn_q q4_0 m1` | 36 | 7144.2 | 6960.6 | 7121.7 | 8.0% |
| `MUL_MAT.gemm ffn_down q4_1 m1` | 4 | 4003.2 | 3466.9 | 3999.5 | 4.5% |
| `MUL_MAT.gemm attn_v q4_0 m1` | 36 | 1986.7 | 1821.5 | 1968.7 | 2.2% |
| `MUL_MAT.gemm attn_k q4_0 m1` | 36 | 1945.4 | 1833.0 | 1927.3 | 2.2% |
| `FLASH_ATTN_EXT.one-step q1 kv256` | 36 | 1538.6 | 1484.9 | 1518.4 | 1.7% |

### `Qwen3-4B-Q4_0.gguf` — `pp512` (wall `2224051.8 us`, kernel `2194029.8 us`, launch `2225477.2 us`, graphs=1)

| Step Label | Count | Wall (us) | Kernel (us) | Busy (us) | % Wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| `FLASH_ATTN_EXT.one-step q512 kv512` | 36 | 395961.9 | 395437.0 | 395934.2 | 17.8% |
| `MUL_MAT.f16.products ffn_down q4_0 m512` | 31 | 255434.1 | 253218.2 | 255402.8 | 11.5% |
| `MUL_MAT.f16.products ffn_gate q4_0 m512` | 35 | 196718.9 | 196182.9 | 196689.4 | 8.8% |
| `MUL_MAT.f16.products ffn_up q4_0 m512` | 35 | 196561.8 | 194853.4 | 196531.9 | 8.8% |
| `MUL_MAT.gemm ffn_down q4_1 m512` | 4 | 185260.0 | 185252.1 | 185253.0 | 8.3% |
| `GLU SWIGLU r512` | 35 | 105284.7 | 102351.2 | 105252.3 | 4.7% |
| `MUL_MAT.f16.products attn_output q4_0 m512` | 36 | 103068.5 | 102096.9 | 103039.7 | 4.6% |
| `MUL_MAT.f16.products attn_q q4_0 m512` | 36 | 90720.4 | 90503.7 | 90692.5 | 4.1% |
| `RMS_NORM attn_q_norm r16384` | 36 | 80238.6 | 65988.5 | 80208.5 | 3.6% |
| `MUL_MAT.f16.sum ffn_gate q4_0 m512` | 35 | 68448.4 | 68168.8 | 68419.3 | 3.1% |

### `Qwen3-4B-Q4_0.gguf` — `tg32@d4096` (wall `129121.0 us`, kernel `124605.7 us`, launch `129719.7 us`, graphs=31)

| Step Label | Count | Wall (us) | Kernel (us) | Busy (us) | % Wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| `FLASH_ATTN_EXT.partial q1 kv4352` | 36 | 40440.1 | 39153.0 | 40408.3 | 31.3% |
| `MUL_MAT.gemm ffn_gate q4_0 m1` | 36 | 16609.5 | 16362.3 | 16584.5 | 12.9% |
| `MUL_MAT.gemm ffn_up q4_0 m1` | 36 | 16430.8 | 16215.5 | 16406.4 | 12.7% |
| `MUL_MAT.gemm ffn_down q4_0 m1` | 32 | 15616.2 | 15021.0 | 15593.7 | 12.1% |
| `MUL_MAT.gemm token_embd q6_K m1` | 1 | 13655.8 | 13587.8 | 13654.5 | 10.6% |
| `MUL_MAT.gemm attn_output q4_0 m1` | 36 | 7412.6 | 7120.0 | 7391.6 | 5.7% |
| `MUL_MAT.gemm attn_q q4_0 m1` | 36 | 7126.4 | 6941.4 | 7104.0 | 5.5% |
| `MUL_MAT.gemm ffn_down q4_1 m1` | 4 | 3999.4 | 3466.1 | 3995.6 | 3.1% |
| `MUL_MAT.gemm attn_v q4_0 m1` | 36 | 1990.4 | 1826.6 | 1973.1 | 1.5% |
| `MUL_MAT.gemm attn_k q4_0 m1` | 36 | 1962.7 | 1846.4 | 1942.6 | 1.5% |

### FlagOS Switch Ablations (`pp128` / `tg128`)

| Model | Switch | `pp128` (t/s) | `tg128` (t/s) |
| --- | --- | ---: | ---: |
| `Qwen3-0.6B-Q4_0.gguf` | `default` | 1039.90 | 57.24 |
| `Qwen3-0.6B-Q4_0.gguf` | `FLAGOS_SPACEMIT_DENSE_Q4_0=int8` | 740.54 | 56.92 |
| `Qwen3-0.6B-Q4_0.gguf` | `FLAGOS_SPACEMIT_MM=split` | 1034.50 | 57.35 |
| `Qwen3-0.6B-Q4_0.gguf` | `FLAGOS_SPACEMIT_ATTN_KVH=off` | 1034.75 | 57.29 |
| `Qwen3-0.6B-Q4_0.gguf` | `GGML_FLAGOS_SYNC_LAUNCH=1` | 944.97 | 36.44 |
| `Qwen3-4B-Q4_0.gguf` | `default` | 227.63 | 11.10 |
| `Qwen3-4B-Q4_0.gguf` | `FLAGOS_SPACEMIT_DENSE_Q4_0=int8` | 107.39 | 11.12 |
| `Qwen3-4B-Q4_0.gguf` | `FLAGOS_SPACEMIT_MM=split` | 226.45 | 11.02 |
| `Qwen3-4B-Q4_0.gguf` | `FLAGOS_SPACEMIT_ATTN_KVH=off` | 225.13 | 11.09 |
| `Qwen3-4B-Q4_0.gguf` | `GGML_FLAGOS_SYNC_LAUNCH=1` | 219.33 | 9.51 |

## 7. Provenance, Offload Verification & Hygiene Appendix

| Model | Target | Offloaded | Graph Splits | Buffers | 1-tok Wall (s) |
| --- | --- | --- | --- | --- | ---: |
| `Qwen3-0.6B-Q4_0.gguf` | `FlagOS:SpacemiT:0` | 29/29 | `1` | FlagOS:SpacemiT model 398.65 MiB, FlagOS:SpacemiT KV 4480.00 MiB, FlagOS:SpacemiT compute 302.75 MiB | 3.21 |
| `Qwen3-4B-Q4_0.gguf` | `FlagOS:SpacemiT:0` | 37/37 | `1` | FlagOS:SpacemiT model 2391.43 MiB, FlagOS:SpacemiT KV 5760.00 MiB, FlagOS:SpacemiT compute 311.75 MiB | 6.01 |
| `Qwen3-0.6B-Q4_0.gguf` | `SPACEMIT0` | accel/auto | `3` | SPACEMIT model 407.69 MiB, SPACEMIT KV 4480.00 MiB, SPACEMIT compute 300.75 MiB | 4.40 |
| `Qwen3-4B-Q4_0.gguf` | `SPACEMIT0` | accel/auto | `3` | SPACEMIT model 2455.57 MiB, SPACEMIT KV 5760.00 MiB, SPACEMIT compute 306.75 MiB | 10.15 |

- **FlagOS repo SHA:** `8efcd72f766637318ede32757f33c5000fa6234f` (dirty=True)
- **llama.cpp submodule SHA:** `2881150433e320c3167fd54745d37b993863da2c`
- **mtmd-backend SHA:** `ed76dac392be421a051ee0cd8c38320cd3985aeb` (ref=`v0.2.6`)
- **CPU governor:** `userspace`
- **TCM final check:** `{'checked': False, 'marked': None, 'detail': 'tcmtest unavailable'}`
- **Initial thermals (C):** `{'thermal_zone0:thermal_top': 47.0, 'thermal_zone1:thermal_vpu': 45.0, 'thermal_zone2:thermal_gpu': 48.0, 'thermal_zone3:thermal_cluster0': 49.0, 'thermal_zone4:thermal_cluster1': 45.0, 'thermal_zone5:thermal_cluster2': 48.0, 'thermal_zone6:thermal_cluster3': 45.0}`
- **Final thermals (C):** `{'thermal_zone0:thermal_top': 53.0, 'thermal_zone1:thermal_vpu': 51.0, 'thermal_zone2:thermal_gpu': 54.0, 'thermal_zone3:thermal_cluster0': 55.0, 'thermal_zone4:thermal_cluster1': 51.0, 'thermal_zone5:thermal_cluster2': 55.0, 'thermal_zone6:thermal_cluster3': 51.0}`

