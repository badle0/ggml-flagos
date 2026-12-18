# SpacemiT K3 Qwen4-35B-A3B (`qwen4exp`) Verification & Optimization Results

This document records the directly measured host and physical SpacemiT K3 verification, acceptance, KLD isolation, and operator-profiling results merged into `main` across Phase 0+1 (`d261230`), Phase 2 (`57e9f46..035f9fa`), Stage 3 (`9a66c53`), lossless 3-D `Q4_K` & acceptance hardening (`d41941c..83e735e` + `spacemit_check.py` cooldown flags `d62dea0`), and cross-model regression (`34eec88`, `c18c26f`). Acceptance thresholds enforced throughout are one-sided PPL `<= +5.0%` vs CPU, mean KLD `<= 0.050`, `graph splits = 1`, and matched throughput `>= 0.95x`.

---

## 1. Environment & Provenance

- **Date:** `2026-12-16` (Phase 0+1) to `2026-12-18` (Phase 2, Stage 3, lossless 3-D `Q4_K`, and cross-model regression)
- **Initial Phase 0+1 Commit on `main`:** `d261230` (originally developed on `feat/spacemit-qwen4` from `6b139da` and rebased onto `56f9408`)
- **Pinned `llama.cpp`:** `b13186` (`d3178706c44cca43ac5f4c37b60715f9aa254938`), unmodified
- **Core / ABI Impact:** Zero changes to `ggml-flagos/core/`, `ggml-flagos/providers/spacemit/core/`, or `flagos-spacemit-plugin.h` (ABI v4 `PRIMARY_OP` only)
- **Hardware:** SpacemiT K3 (`FlagOS:SpacemiT:0`, 8 A100 AI cores, RVV 1024-bit, IME2, `32059 MiB` total RAM, `/mnt/nvme` SSD)
- **Perplexity Corpus:** WikiText-2 `wiki.test.raw` (`ggml-org/ci` `wikitext-2-raw-v1.zip`), 4 chunks, `-c 512` (`--fast-ppl`)
- **Models Evaluated:**
  - `Qwen4-35B-A3B-Q4_0.gguf` (`29.95 GiB`, `56.38 B` params)
  - `ggml-org-Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` (`30.63 GiB`, `55.52 B` params, `4.74 BPW`, 3 shards: `11M`, `27G`, `4.6G`)
- **32 GB K3 Memory Flags:** `--load-mode mmap --lazy-mode on -fit off` (and `-lm mmap -lzm on` for `llama-bench`) keep `per_layer_token_embd.weight` (`10986 MiB`) lazy-read on demand.

---

## 2. Host & K3 Unit/Operator Verification (`d261230`)

- **macOS `arm64` host (simulated 8-tile device, `-DGGML_FATAL_WARNINGS=ON -DGGML_METAL=OFF -DGGML_BLAS=OFF`):**
  - Release `ctest -L flagos`: `6/6` passed (`32.73 s`).
  - `flagos-check-spacemit --expect-device --full` and `GGML_FLAGOS_KERNEL_VARIANTS=0`: passed (`qwen4`: `74` partial-N32 matmuls, max NMSE `4.00e-05` <= `5e-04`; `30` BF16 matmuls, max NMSE `0.00e+00` <= `1e-04`; `80` op cases; mini Qwen4 graph `splits=1`, NMSE `2.21e-05` <= `1e-03`).
  - ASan + UBSan (`build-host-asan`) `ctest -L flagos`: `6/6` passed (`138.20 s`, `0` sanitizer findings).
  - Pure C11 header checks (`-std=c11 -Wall -Wextra -Wpedantic -Werror` on `ggml-flagos.h` and `providers/spacemit/core/flagos-spacemit-plugin.h`): passed.
  - Exported symbols (`nm -gU build-host/bin/libflagos-provider-spacemit.dylib`): single symbol `_flagos_spacemit_plugin_v1`.
  - `test-backend-ops support -b FlagOS:SpacemiT:0`: exact `38`-op match (`6292` claimed cases) with `spacemit_check.OPS`.
- **Physical SpacemiT K3 (`build-spacemit`, `Release`):**
  - `python3 ggml-flagos/providers/spacemit/tools/spacemit_check.py --quick --build-dir build-spacemit`: **`54/54` checks passed** (includes `flagos-check-*`, `flagos-check-spacemit --full`, reference mode `GGML_FLAGOS_KERNEL_VARIANTS=0`, `FLAGOS_SPACEMIT_DISABLE=1`, 38-op support contract, `test-backend-ops` on all 38 ops + 5 graphs in both native and reference modes, and the unit benchmark).

---

## 3. Physical K3 Model Acceptance (`d261230`)

Exact invocation per model:

```bash
python3 ggml-flagos/providers/spacemit/tools/spacemit_check.py \
  --build-dir build-spacemit --model-only \
  --lazy-mmap --skip-cache --skip-server \
  --fast-ppl --cpu-threads 8 --bench-gen 32 \
  --cpu-ppl-cache "$HOME/ci-cache/ppl" \
  --model <MODEL_GGUF> \
  --ppl-text "$HOME/ppl.txt"
```

### Summary (`llama-bench`: `-t 8 -p 128 -n 32 -ub 128 -fa 1 -lm mmap -lzm on -r 3`)

| Model | Result | Offload / Splits | Model Buffer (MiB) | KV / Compute (MiB) | PPL (Provider vs CPU `-t 8`) | PPL Delta | `-fa auto` vs `-fa on` | `DISABLE_OPS=FLASH_ATTN_EXT` (2 chunks) | Mean KLD (`512-tok`, limit `<= 0.050`) | Peak Temp |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | --- | --- | ---: |
| `Qwen4-35B-A3B-Q4_0` | `11/11` PASS | `42/42`, `splits = 1` | `18998.44` | `80.00` + `20.00` / `519.66` | `5.9496` vs `5.9038` | `+0.78%` | `+0.00%` | `splits = 21`, `5.3721` vs `5.3921` (`-0.37%`) | `0.037986 ± 0.005225` (PASS) | `65.0 C` |
| `ggml-org-Q4_K_M` | `10/11` (KLD FAIL) | `41/41`, `splits = 1` | `20830.74` | `80.00` + `20.00` / `519.66` | `5.6551` vs `5.5590` | `+1.73%` | `+0.00%` | `splits = 21`, `5.1031` vs `5.0724` (`+0.61%`) | `0.074354 ± 0.006384` (FAIL) | `65.0 C` |

- `llama-completion` greedy smoke (`-p "The capital of France is" -n 32 --temp 0 -no-cnv -t 8 -c 4096`):
  - `Q4_0`: differs from CPU after `79` characters; `8.97 t/s` (provider) vs `3.4 t/s` (CPU).
  - `Q4_K_M`: differs from CPU after `47` characters; `6.12 t/s` (provider) vs `3.09 t/s` (CPU).
- In both models, `resolve_fused_ops` kept `Flash Attention enabled` with `1` graph split (`layers = 40`); `Flash Attention over K/V rows` (`src[5]`) is not yet implemented (deferred to Phase 2A).

### Throughput (`spacemit_check.py` `llama-bench`, `-t 8 -p 128 -n 32 -ub 128 -fa 1 -lm mmap -lzm on -r 3`)

| Model | Metric | Provider (t/s) | CPU `-t 8` (t/s) | Speedup | Gain vs CPU |
| --- | --- | ---: | ---: | ---: | ---: |
| `Qwen4-35B-A3B-Q4_0` | `pp128` | `81.04` | `12.11` | `6.69x` | `+569.2%` |
| `Qwen4-35B-A3B-Q4_0` | `tg32` | `8.84` | `4.04` | `2.19x` | `+118.8%` |
| `ggml-org-Q4_K_M` | `pp128` | `22.80` | `7.35` | `3.10x` | `+210.2%` |
| `ggml-org-Q4_K_M` | `tg32` | `6.08` | `3.12` | `1.95x` | `+94.9%` |

---

## 4. `Q4_K_M` KLD Isolation Probes

Using the cached 4-chunk CPU `-t 8` logits (`--kl-divergence`, `-c 512 --chunks 4 -t 8 -fa on --load-mode mmap --lazy-mode on -fit off`):

| Run | Mean KLD (`<= 0.050`) | Delta vs Default |
| --- | ---: | --- |
| Default (`q4_k_q41_32x32` on provider) | `0.074354 ± 0.006384` | — |
| `FLAGOS_SPACEMIT_DENSE_Q4_K=off` (`Q4_K` on CPU) | `0.025490 ± 0.002302` | `-0.048864` (`-65.7%`, PASS) |
| `GGML_FLAGOS_DISABLE_OPS=MUL_MAT` (dense `MUL_MAT` incl. `bf16`/`q8_0` on CPU) | `0.073928 ± 0.005576` | `-0.000426` (`-0.6%`) |

The excess KLD in `Q4_K_M` (`0.048864` of `0.074354`) is isolated to the pre-existing lossy `q4_k_q41_32x32` layout on `main` (`Q4_K` keeps the `ne[1] % 32 == 0` gate in `flagos-spacemit-weights.cpp`, and `repack_q4_k_q41` is unchanged for `nr == 32`).

---

## 5. `GGML_FLAGOS_OP_STATS` Phase 1 Baseline (for Phase 2 Optimization)

Collected on K3 with `llama-bench -ngl 99 -lm mmap -lzm on -t 8 -p 128 -n 32 -r 2` (prior to the guard-only hardening edits in `d261230`; kernel math unchanged).

### `Q4_0` Top Contributors

- **`pp128` (`rows=128`, `graphs=2`, `total_wall_ms = 1574.38 ms`):**
  - `MUL_MAT_ID.gemm r1024` (`n=117`): `357.90 ms` (`22.7%`)
  - `GATED_DELTA_NET.direct r256` (`n=30`): `203.55 ms` (`12.9%`)
  - `MUL_MAT.bf16` visible (`indexer.q_proj` `138.44 ms` + `indexer.k_proj` `35.30 ms`, `n=20`): `173.74 ms` (`11.0%`)
  - `DSV4_HC_PRE r128` (`57.18 ms`, `n=79`) + `DSV4_HC_POST r512` (`45.85 ms`, `n=78`): `103.03 ms` (`6.5%`)
  - `attn_qkv_gate q4_0` (`f16.products` `66.51 ms` + `f16.sum` `20.71 ms`, `n=30`): `87.22 ms` (`5.5%`)
  - `MUL_MAT_ID.quantize r1024` (`n=117`): `77.08 ms` (`4.9%`)
- **`tg32` steady-state (`rows=1`, `graphs=61`, `total_wall_ms = 129.08 ms`):**
  - `MUL_MAT_ID.gemm r8` (`n=120`): `24.54 ms` (`19.0%`)
  - `MUL_MAT.gemm attn_qkv_gate q4_0 m1` (`n=30`): `14.62 ms` (`11.3%`)
  - `MUL_MAT.q6_compact output q6_K m1` (`n=1`): `13.45 ms` (`10.4%`)
  - `GET_ROWS token_embd q4_0 r1` (`10.71 ms`, `8.3%`) + `GET_ROWS per_layer_token_embd q4_0 r16` (`6.83 ms`, `5.3%`): `17.54 ms` (`13.6%`)
  - `ssm_out` (`q8_0` `n=14` `5.98 ms` + `q4_0` `n=16` `4.09 ms`): `10.07 ms` (`7.8%`)
  - `GATED_DELTA_NET.direct r129` (`n=30`): `4.81 ms` (`3.7%`)
  - `MUL_MAT.bf16` visible (`indexer.k_proj` `2.27 ms` + `indexer.q_proj` `2.24 ms`, `n=20`): `4.51 ms` (`3.5%`)

### `Q4_K_M` Top Contributors

- **`pp128` (`rows=128`, `graphs=2`, `total_wall_ms = 5651.29 ms`):**
  - `MUL_MAT.bf16` visible in top 15: **`3619.86 ms` (`64.1%`)**
    - `hc_ffn_down_inject bf16 m128` (`n=39`): `2155.40 ms` (`38.1%`, `55.27 ms`/call)
    - `hc_ffn_up bf16 m128` (`n=39`): `1079.71 ms` (`19.1%`, `27.68 ms`/call)
    - `ssm_beta_alpha bf16 m128` (`n=30`): `247.47 ms` (`4.4%`, `8.25 ms`/call)
    - `indexer.q_proj bf16 m128` (`n=10`): `137.28 ms` (`2.4%`, `13.73 ms`/call)
  - `MUL_MAT_ID.gemm r1024` (`n=117`): `602.85 ms` (`10.7%`)
  - `MUL_MAT.gemm attn_qkv_gate q8_0 m128` (`n=30`): `304.67 ms` (`5.4%`)
  - `GATED_DELTA_NET.direct r256` (`n=30`): `205.11 ms` (`3.6%`)
  - `MUL_MAT.gemm ssm_out q8_0 m128` (`n=30`): `103.27 ms` (`1.8%`)
  - Same-shape reference in the same run: `hc_attn_down_inject q8_0 m128` (`n=40`) took `40.97 ms` (`1.02 ms`/call) vs `hc_ffn_down_inject bf16 m128` at `55.27 ms`/call (`54.0x` per call).
- **`tg32` steady-state (`rows=1`, `graphs=61`, `total_wall_ms = 168.67 ms`):**
  - `MUL_MAT_ID.gemm r8` (`n=120`): `27.74 ms` (`16.4%`)
  - `MUL_MAT.gemm attn_qkv_gate q8_0 m1` (`n=30`): `27.70 ms` (`16.4%`)
  - `MUL_MAT.gemm output q8_0 m1` (`n=1`): `17.97 ms` (`10.7%`)
  - `MUL_MAT.bf16` visible in top 15: **`29.28 ms` (`17.4%`)** (`hc_ffn_down_inject` `15.66 ms` / `9.3%`, `hc_ffn_up` `9.16 ms` / `5.4%`, `indexer.k_proj` `2.24 ms` / `1.3%`, `indexer.q_proj` `2.22 ms` / `1.3%`)
  - `MUL_MAT.gemm ssm_out q8_0 m1` (`n=30`): `12.54 ms` (`7.4%`)
  - `GET_ROWS r16` (`n=1`): `6.49 ms` (`3.8%`)
  - Same-shape references in the same run: `hc_attn_down_inject q8_0 m1` (`n=40`) took `4.48 ms` vs `hc_ffn_down_inject bf16 m1` `15.66 ms` (`3.50x`); `hc_attn_up q8_0 m1` (`n=40`) took `3.39 ms` vs `hc_ffn_up bf16 m1` `9.16 ms` (`2.70x`).

None of the other newly added Qwen4 ops (`CONV_2D_DW`, `LIGHTNING_INDEXER`, `TOP_K`, `TOP_K_MASK`, `REPEAT`, `CONT`, `FILL`, `ABS`, `SQRT`, `SGN`) appeared in the top 15 at `p=128, n=32`.

---

## 6. Phase 2, Stage 3 & Lossless 3-D `Q4_K` Progression (`57e9f46..83e735e`)

All changes remained confined to `ggml-flagos/providers/spacemit/plugin/`, `tests/check_spacemit.cpp`, and `tools/spacemit_check.py` (zero edits to `llama.cpp/`, `ggml-flagos/core/`, or plugin ABI v4).

| Stage | Commit (`main`) | Scope & Measured K3 Impact |
| --- | --- | --- |
| Phase 2A | `57e9f46`, `13d3d4b`, `d5e65ea` | `kv_rows` sparse attention (`FLASH_ATTN_EXT` `src[5]`), `PAD`, `ggml_internal_top_k_rows`, unified-KV `kv_rows` gating and `hkv >= 4` split threshold tuning. |
| Stage 2B | `ba39a34` | Lossless `BF16` `K8 N32` layout + `vfwmadot` IME2 prefill + static scaling; `Q4_K_M` `pp128` `22.58 -> 60.58 t/s` (`2.683x`), `OP_STATS` BF16 `3619.86 -> 56.45 ms` (`64.1x`). |
| Stage 2C | `06101a3` | Head-folded IME2 `LIGHTNING_INDEXER`; `test-backend-ops` `288/288`; `Q4_0` `pp512 @ d8192` `LIGHTNING_INDEXER` `1027.50 -> 25.28 ms` (`40.64x`), `4K` PPL `7.5313` vs `7.5274` (`+0.05%`), Mean KLD `0.015393 ± 0.000675`. |
| Stage 2D.1 | `c834884` | Bit-exact delayed rank-one update + stride-`Hk` pairing for `GATED_DELTA_NET`; `Q4_0` `OP_STATS` `GATED_DELTA_NET` `pp128` `205.06 -> 186.82 ms` (`1.098x`), `pp512` `598.77 -> 518.93 ms` (`1.154x`). |
| Stage 2E | `42853ad` | `DSV4_HC_PRE` fast sigmoid + `DSV4_HC_POST` 4-stream reuse (`chunk=128, e32m4`); `Q4_0` `OP_STATS` `HC_sum` `pp128` `102.12 -> 70.92 ms` (`1.440x`), `pp512` `459.23 -> 251.57 ms` (`1.825x`). |
| Stage 2D.2 | `9994cfc` | Chunk-32 IME2 `GATED_DELTA_NET` (`c_qk` scaled `2^11`); `Q4_0` `OP_STATS` `GATED_DELTA_NET` `pp128` `186.40 -> 111.11 ms` (`1.678x`), `pp512` `517.68 -> 419.20 ms` (`1.235x`). |
| Stage 2F | `035f9fa` | RVV `e32m8` ordered-`i32` quickselect for `TOP_K`; `test-backend-ops` `534/534`; `Q4_0` `pp512 @ d8192` `TOP_K` `73.39 -> 50.59 ms` (`1.451x`), `pp512 @ d8192 = 99.19 t/s`. |
| Stage 3 | `9a66c53` | `gdn.f32.replay` (10-input replay GDN) and `concat.f32.dim1` for recurrent rollback and MTP (`test-backend-ops` `CONCAT` `29/29`, `GATED_DELTA_NET` `98/98`; `draft-mtp` target `splits = 1`, draft `splits = 1`). |
| Lossless 3-D `Q4_K` & hardening | `d41941c`, `c7b9f8b`, `83e735e` | Lossless `q4_k_native_32x256` (`4736 B` / `32x256` tile) + 1-row / 4-row IME2 kernels for 3-D `Q4_K` experts (default `native`, opt-out `FLAGOS_SPACEMIT_Q4_K_LAYOUT=q41`); edge-case guards, `evaluate_perf_gate()` baseline key iteration fix, and edge-case regression tests (`macOS` Release `6/6` in `26.23 s`, ASan+UBSan `6/6` in `113.91 s`, K3 unit/op correctness passed). |

---

## 7. Final K3 Acceptance & Throughput (`83e735e` + `--cooldown-s 20 --cooldown-temp 65`)

Measured on `2026-12-18` on the same NVMe SpacemiT K3 host (`2.2 GHz`, `userspace` governor, `/home/baai/ppl.txt`, cached 4-chunk CPU `-t 8` baselines).

Exact invocation per model:

```bash
python3 -u ggml-flagos/providers/spacemit/tools/spacemit_check.py \
  --build-dir build-spacemit --model-only \
  --lazy-mmap --skip-cache --skip-server \
  --fast-ppl --cpu-threads 8 --bench-gen 32 \
  --cooldown-s 20 --cooldown-temp 65 \
  --cpu-ppl-cache "$HOME/ci-cache/ppl" \
  --model <MODEL_GGUF> \
  --ppl-text "$HOME/ppl.txt"
```

### Official `spacemit_check.py` Acceptance Summary

| Model | Result | Offload / Splits | Model Buffer (MiB) | KV / Compute (MiB) | PPL (Provider vs CPU `-t 8`) | PPL Delta | `-fa auto` vs `-fa on` | `DISABLE_OPS=FLASH_ATTN_EXT` (2 chunks) | Mean KLD (`512-tok`, limit `<= 0.050`) | Peak Temp |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | --- | --- | ---: |
| `Qwen4-35B-A3B-Q4_0` | `11/11` PASS | `42/42`, `splits = 1` | `18998.50` | `80.00` + `20.00` / `535.58` | `5.8704` vs `5.9038` | `-0.57%` | `+0.00%` | `splits = 21`, `5.4299` vs `5.3879` (`+0.78%`) | `0.039860 ± 0.006140` (PASS) | `67.0 C` |
| `ggml-org-Q4_K_M` | `11/11` PASS | `41/41`, `splits = 1` | `20369.60` | `80.00` + `20.00` / `535.58` | `5.5011` vs `5.5590` | `-1.04%` | `+0.00%` | `splits = 21`, `4.8660` vs `4.8748` (`-0.18%`) | `0.023946 ± 0.002426` (PASS) | `67.0 C` |

- `llama-completion` greedy smoke (`-p "The capital of France is" -n 32 --temp 0 -no-cnv -t 8 -c 4096`):
  - `Q4_0`: differs from CPU after `79` characters; `9.22 t/s` (provider) vs `4.15 t/s` (CPU).
  - `Q4_K_M`: differs from CPU after `119` characters; `6.8 t/s` (provider) vs `3.26 t/s` (CPU).

### Throughput (`spacemit_check.py` `llama-bench`, `-t 8 -p 128 -n 32 -ub 128 -fa 1 -lm mmap -lzm on -r 3`)

| Model | Metric | Phase 1 (`d261230`) | Final (`83e735e`) | Phase 2 Gain | CPU `-t 8` | Final vs CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Qwen4-35B-A3B-Q4_0` | `pp128` | `81.04 t/s` | `98.99 t/s` | `+22.2%` (`1.222x`) | `12.57 t/s` | `7.87x` (`+687.5%`) |
| `Qwen4-35B-A3B-Q4_0` | `tg32` | `8.84 t/s` | `9.08 t/s` | `+2.7%` (`1.027x`) | `4.19 t/s` | `2.17x` (`+116.7%`) |
| `ggml-org-Q4_K_M` | `pp128` | `22.80 t/s` | `64.01 t/s` | `+180.7%` (`2.807x`) | `7.56 t/s` | `8.46x` (`+746.7%`) |
| `ggml-org-Q4_K_M` | `tg32` | `6.08 t/s` | `6.78 t/s` | `+11.5%` (`1.115x`) | `3.31 t/s` | `2.05x` (`+104.8%`) |

### Matched `Q4_K_M` `native` vs `q41` Throughput (`llama-bench -ngl 99 -lm mmap -lzm on -t 8 -p 128,512 -n 32 -r 3`)

| Metric | `native` (`q4_k_native_32x256`) | `q41` (`FLAGOS_SPACEMIT_Q4_K_LAYOUT=q41`) | `native / q41` | `>= 0.95x` Gate |
| --- | ---: | ---: | ---: | --- |
| `pp128` | `63.71 ± 0.68 t/s` | `66.00 ± 0.65 t/s` | `0.965x` (`-3.47%`) | PASS |
| `pp512` | `68.16 ± 0.10 t/s` | `69.60 ± 0.21 t/s` | `0.979x` (`-2.07%`) | PASS |
| `tg32` | `6.73 ± 0.03 t/s` | `6.61 ± 0.03 t/s` | `1.018x` (`+1.82%`) | PASS |

---

## 8. `Q4_K_M` KLD Isolation Matrix (`83e735e`)

Measured on K3 against the same CPU `-t 8` reference logits (`/mnt/nvme/k3_dec005_q4km_cpu.logits`, CPU PPL `5.5590 ± 0.44352`, `-c 512 --chunks 4 --load-mode mmap --lazy-mode on -fit off -t 8`):

| Run | Configuration | Mean KLD (`<= 0.050`) | Median KLD | Same top p |
| --- | --- | ---: | ---: | ---: |
| 1 | `native` (default: `BF16=ime2`, `GDN=c_qk`, `INDEXER=ime2`) | `0.023946 ± 0.002426` | `0.005483` | `94.412 ± 0.720 %` |
| 2 | `FLAGOS_SPACEMIT_Q4_K_LAYOUT=q41` | `0.073565 ± 0.005883` | `0.020889` | `89.608 ± 0.956 %` |
| 3 | `native` + `FLAGOS_SPACEMIT_BF16=rvv` | `0.025540 ± 0.002490` | `0.005532` | `95.000 ± 0.683 %` |
| 4 | `native` + `FLAGOS_SPACEMIT_GDN_CHUNK=c_s` | `0.023438 ± 0.002521` | `0.005628` | `95.000 ± 0.683 %` |
| 5 | `native` + `FLAGOS_SPACEMIT_GDN_CHUNK=d_qks` | `0.025691 ± 0.002772` | `0.005673` | `93.725 ± 0.760 %` |
| 6 | `native` + `FLAGOS_SPACEMIT_GDN_CHUNK=off` | `0.024087 ± 0.002300` | `0.005549` | `94.412 ± 0.720 %` |
| 7 | `native` + `FLAGOS_SPACEMIT_INDEXER=rvv` | `0.023946 ± 0.002426` | `0.005483` | `94.412 ± 0.720 %` |
| 8 | `native` + `BF16=rvv` + `GDN=off` + `INDEXER=rvv` | `0.023090 ± 0.001730` | `0.005510` | `94.216 ± 0.731 %` |

- `q4_k_native_32x256` reduced Mean KLD `3.07x` (`0.073565 -> 0.023946`) and reduced model buffer size by `461.14 MiB` (`20830.74 -> 20369.60 MiB`).
- Runs 3–6 and 8 stayed within `1` standard error of Run 1 (`0.023090–0.025691`), showing no measurable KLD penalty from `BF16` IME2 or `GDN` `c_qk` on this corpus. Run 7 (`INDEXER=rvv`) was identical to Run 1 at `-c 512` (where `512 <= 2048` top-k does not prune blocks); `LIGHTNING_INDEXER` IME2 accuracy is tested by the `4K` run in Section 6 (`06101a3`, Mean KLD `0.015393`).
- Note on `Qwen4-35B-A3B-Q4_0` (`0.039860 ± 0.006140`): Phase 1 (`d261230`, prior to `kv_rows`, `BF16` IME2, `LIGHTNING_INDEXER` IME2, and chunk-32 IME2 GDN) already measured `0.037986 ± 0.005225` (`+0.001874`, `0.3` stderr), while PPL is `-0.57%` vs CPU; per-op KLD ablation on `Q4_0` has not yet been run.

---

## 9. Stage 3 MTP Verification (`Q4_0`) & Deferred Items

Measured with `llama-cli -m Qwen4-35B-A3B-Q4_0.gguf -ngl 99 --load-mode mmap --lazy-mode on -fit off -c 4096 -t 8 -p "The capital of France is" -n 64 --temp 0 --single-turn`:

| Run | Prompt (t/s) | Generation (t/s) | Observed Behavior |
| --- | ---: | ---: | --- |
| `--spec-type none` (FlagOS) | `27.0` | `9.1` | Coherent greedy completion (`Paris.`). |
| `--spec-type draft-mtp --spec-draft-n-max 2` (FlagOS) | `22.8` | `8.1` | Coherent completion (`Paris.`); `splits = 1` on target and draft; diverges from `spec=none` at token 4 of thinking (`sent` vs `said`). |
| `--spec-type draft-mtp --spec-draft-n-max 2` (`GGML_FLAGOS_DISABLE_OPS=GATED_DELTA_NET`, CPU GDN) | `21.4` | `7.7` | Coherent completion (`Paris.`); diverges from `spec=none` at token 15 (`sentence` vs `prompt`). |

Deferred follow-ups:
- **`gdn.f32.replay` prefill fast path & MTP profiling:** On K3 AI cores (1024-bit RVV, `__riscv_vlenb() == 128`, `vsetvlmax_e32m8() == 256`), `use_rvv` is active at `S_v = 128`, but when `rs_replay` is enabled (`--spec-type draft-mtp`), prompt prefill emits `gdn.f32.replay` (per-token RVV) and bypasses chunk-32 IME2 `gdn_chunk32_ime2_head`. Profile `--spec-type draft-mtp` with `GGML_FLAGOS_OP_STATS` before implementing a prefill fast path.
- **Qwen4 `llama-server` validation:** All Qwen4 acceptance runs used `--skip-server`; multi-slot `llama-server` validation on Qwen4 remains to be run.
- **IME2 attention `P * V` `2^14` probability scaling:** Evaluate as a separate commit because it affects existing models on `main`.

---

## 10. Cross-Model Regression (`34eec88`, `c18c26f`, Cloud K3)

Measured on `2026-12-18` on cloud SpacemiT K3 (`ssh k3`, `spine-runtime.riscv64.0.6.3`, `/root/ppl.txt`, `--fast-ppl --cpu-threads 8`, `feat/spacemit-qwen4` rebased onto `main` @ `56f9408`).

### Cross-Model `spacemit_check.py` Acceptance Summary

| Model | Result | Offload / Splits | PPL vs CPU (`-fa on` / `-fa auto`) | Mean KLD (`<= 0.050`) | `llama-bench` (`pp128` / `tg`) | Peak Temp |
| --- | --- | --- | --- | --- | --- | ---: |
| `Qwen3-0.6B-Q4_0` (default `qsa`) | `19/19` PASS | `29/29`, `splits = 1` | `15.7114` vs `15.7208` (`-0.06%`) | `0.002855 ± 0.000125` | `1279.65` (`8.49x`) / `tg128 60.59` (`2.32x`) | `54.0 C` |
| `Qwen3-4B-Q4_0` (CI model) | `19/19` PASS | `37/37`, `splits = 1` | `10.1825` vs `10.2226` (`-0.39%`) | `0.001381 ± 0.000116` | `255.24` (`12.01x`) / `tg128 11.67` (`2.12x`) | `59.0 C` |
| `Qwen_Qwen3.6-35B-A3B-Q4_0` | `11/11` PASS | `42/42`, `splits = 1` | `6.0818` vs `6.0813` (`+0.01%`) | `0.006523 ± 0.000519` | `111.40` (`6.12x`) / `tg32 10.66` (`2.10x`) | `52.0 C` |
| `Qwen3.6-35B-A3B-UD-Q4_K_M` | `11/11` PASS | `41/41`, `splits = 1` | `5.8926` vs `5.8686` (`+0.41%`) | `0.011702 ± 0.000975` | `70.20` (`6.17x`) / `tg32 8.44` (`2.31x`) | `57.0 C` |

- **Regression caught & resolved:** Under the earlier `FLAGOS_SPACEMIT_QSA_KV_ROWS=supported` default, `Qwen3-0.6B-Q4_0` failed `llama-server's greedy reply is llama-completion's` (`18/19`, first diff at char 3) because `kv_unified=true` routed `llama-server` to `forward_tiled_kv_rows` (FP16 IME2) while `llama-completion` ran `forward_one_chunk` (F32 RVV). Switching the default to `qsa` restored `19/19 PASS` on `Qwen3-0.6B-Q4_0` without affecting Qwen4 QSA (`ggml_internal_top_k_rows`) or `test-backend-ops`.
- **`Qwen3-4B-Q4_0` vs `main` (`0ba8905`):** identical PPL (`10.1825`) and KLD (`0.001381`), `pp128` `255.24` vs `257.52` (`0.991x`), `tg128` `11.67` vs `11.65` (`1.002x`), `150/150` chars equal in `llama-server`.
- **`Qwen3.6-35B-A3B-UD-Q4_K_M` matched `native` vs `q41` (`llama-bench -ngl 99 -t 8 -p 128,512 -n 32 -r 3`):**
  - `pp128`: `69.08 ± 0.49` vs `69.42 ± 0.52` (`0.995x`) — PASS (`>= 0.95x`)
  - `pp512`: `75.14 ± 0.03` vs `73.32 ± 0.08` (`1.025x`) — PASS (`>= 0.95x`)
  - `tg32`: `8.45 ± 0.05` vs `8.54 ± 0.04` (`0.989x`) — PASS (`>= 0.95x`)
