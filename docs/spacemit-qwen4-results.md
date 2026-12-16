# SpacemiT K3 Qwen4-35B-A3B (`qwen4exp`) Phase 0+1 Results

This document records the directly measured host and physical SpacemiT K3 verification, acceptance, and operator-profiling results for Phase 0+1 on branch `feat/spacemit-qwen4` (prior to Phase 2 optimizations and merging to `main`).

---

## 1. Environment & Provenance

- **Date:** `2026-12-16`
- **Branch / Code Commit:** `feat/spacemit-qwen4` @ `5dfe7f2` (branched from `main` @ `6b139da`)
- **Pinned `llama.cpp`:** `b13186` (`d3178706c44cca43ac5f4c37b60715f9aa254938`), unmodified
- **Core / ABI Impact:** Zero changes to `ggml-flagos/core/`, `ggml-flagos/providers/spacemit/core/`, or `flagos-spacemit-plugin.h` (ABI v4 `PRIMARY_OP` only)
- **Hardware:** SpacemiT K3 (`FlagOS:SpacemiT:0`, 8 A100 AI cores, RVV 1024-bit, IME2, `32059 MiB` total RAM, `/mnt/nvme` SSD)
- **Perplexity Corpus:** WikiText-2 `wiki.test.raw` (`ggml-org/ci` `wikitext-2-raw-v1.zip`), 4 chunks, `-c 512` (`--fast-ppl`)
- **Models Evaluated:**
  - `Qwen4-35B-A3B-Q4_0.gguf` (`29.95 GiB`, `56.38 B` params)
  - `ggml-org-Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` (`30.63 GiB`, `55.52 B` params, `4.74 BPW`, 3 shards: `11M`, `27G`, `4.6G`)
- **32 GB K3 Memory Flags:** `--load-mode mmap --lazy-mode on -fit off` (and `-lm mmap -lzm on` for `llama-bench`) keep `per_layer_token_embd.weight` (`10986 MiB`) lazy-read on demand.

---

## 2. Host & K3 Unit/Operator Verification (`5dfe7f2`)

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

## 3. Physical K3 Model Acceptance (`5dfe7f2`)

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

Collected on K3 with `llama-bench -ngl 99 -lm mmap -lzm on -t 8 -p 128 -n 32 -r 2` (prior to the guard-only hardening edits in `5dfe7f2`; kernel math unchanged).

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
