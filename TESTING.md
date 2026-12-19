# 测试

`ggml-flagos` 分四层验证，从模拟设备上的每次推送快速检查，到真机上的完整深度验收。
本文档逐层记录测试用例清单。各层如何在本地手动运行，见 README 的
[Validation harnesses](README.md#validation-harnesses)（中文见 [验收脚本](README_cn.md#验收脚本)）一节。

| 层级 | 触发方式 | 硬件 | 典型耗时 |
| --- | --- | --- | --- |
| [Host CI](#1-host-ci每次-push) | 每次 push | 无——模拟设备 | ~25 分钟 |
| [SpacemiT K3 快速 CI](#2-spacemit-k3-快速-ci每次-push) | 每次 push（host CI 之后） | K3 自托管 runner | ~25 分钟 |
| [SpacemiT K3 深度验收](#3-spacemit-k3-深度验收) | 每次 push 到 main（自动）+ 手动 `workflow_dispatch` | K3 板子 | 0.6B 约 1 小时 / 4B 约 2 小时 |
| [Iluvatar BI-V150 验收](#4-iluvatar-bi-v150-验收手动) | 手动脚本 | BI-V150 或 mock 设备 | 取决于模型 |

---

## 1. Host CI（每次 push）

在 GitHub 托管的 `ubuntu-latest` 与 `macos-latest` 上运行，两个 provider 都配置为
host 测试设备（`FLAGOS_SPACEMIT_HOST_TEST_DEVICE`、`FLAGOS_ILUVATAR_HOST_TEST_DEVICE`）
——即 SpacemiT 串行 K3 模拟器与 Iluvatar mock CoreX 驱动，无需任何硬件。

| 检查 | 内容 |
| --- | --- |
| `flagos-check-core` | 注册表、多 provider 路由、plan 缓存、诊断 |
| `flagos-check-provider` | provider ABI 契约检查 |
| `flagos-check-registry` | 设备枚举与选择 |
| `flagos-check-target` | target 能力描述符 |
| `flagos-check-spacemit`（仅 Linux） | 与 CPU 逐位一致的 provider 检查 |
| `flagos-check-iluvatar` | Iluvatar provider 检查（两个系统） |
| `test-backend-ops -o ADD` | 每个 FlagOS 后端各跑一个冒烟 op（已知缺口：目前只有 `ADD`；模拟设备实际能算全部 op，扩展为全 op 矩阵的事项已跟踪） |
| stock `llama.cpp` 加载 | 通过 `GGML_BACKEND_PATH` 加载进未打补丁的原版二进制跑 `ADD` |

## 2. SpacemiT K3 快速 CI（每次 push）

`ci.yml` 里的 `SpacemiT K3 (hardware)` job，以 host-test 矩阵通过为前提：core 检查、
`list-devices`，然后 `spacemit_check.py --quick`——工具/ABI 检查、算子支持断言、算子
清单和 bench，不含模型运行。失败时日志保留在 runner 的 `~/ci-quick-logs-$GITHUB_RUN_ID`。

## 3. SpacemiT K3 深度验收

**SpacemiT K3 acceptance**（`.github/workflows/spacemit-acceptance.yml`）在每次
push 到 main 时自动触发（双模型全跑；连续 push 时旧的排队运行被取消，只测最新
commit，正在跑的手动运行不受影响）；也可手动 `workflow_dispatch`，输入 `model`
可选择单跑一档（`Qwen3-0.6B-Q4_0` / `Qwen3-4B-Q4_0`）或全部（`all`）。
对每个模型跑 `spacemit_check.py --model-only`（算子矩阵已由 `ci.yml` 的 `--quick` 在同一 commit 验证，避免在单块 K3 上重复 3 遍）；模型需预先放置在板子上
（`~/models/`）；日志保留在 `~/ci-acceptance-logs-$MODEL`。单次 `--quick` 为 **60 项**，单模型 `--model-only`（`--fast-ppl`，未启用 `--perf-baseline`）为 **19 项**（完整合一运行共 **79 项**）：

**工具 / ABI（10 项）：** `flagos-check-core`、`-provider`、`-registry`、`-target`、
`-spacemit`（含参考内核与 `FLAGOS_SPACEMIT_DISABLE=1`、插件加载器检查）、`list-devices`、
`test-backend-ops support`——设备声称的算子集合必须与 **40 个 op** 的契约精确一致：
`b13186` host 模拟器构建为 **6,479** 个 op case 被声称（另有 19,572 个未列入契约的 op case 正确地未被声称）。

**算子矩阵（48 + 1 项）：** `test-backend-ops` 的 40 个 op、3 组精度提示用例（`MUL_MAT_PREC_SRC1_BF16` / `MUL_MAT_PREC_SRC1_BF16_SRC0` / `MUL_MAT_PREC_SRC1_F32`）与 5 个图在 provider 上全量跑一遍；`GGML_FLAGOS_KERNEL_VARIANTS=0` 参考内核默认跑其中 47 组（默认跳过 2,381 用例的 `FLASH_ATTN_EXT` 标量参考扫描，避免单 op 触及 1,800 s 超时，其单元参考路径由 `flagos-check-spacemit` 参考模式与 Linux Host CI 覆盖；传 `--all-ref-ops` 可强制全跑，传 `--skip-ref-ops` 可跳过参考扫描）。以下为 `b13186` K3 真机逐 op `test` 实测通过数（`MUL_MAT` / `MUL_MAT_ID` 另含 `Q5_K` 及 3 组 `MUL_MAT_PREC_SRC1_*` 用例）：

| op | case 数 | op | case 数 | op | case 数 |
| --- | --- | --- | --- | --- | --- |
| FLASH_ATTN_EXT | 2381 | TOPK_MOE | 672 | MUL_MAT (host含Q5_K: 598) | 583+ |
| TOP_K | 534 | ROPE | 524 | MUL_MAT_ID (host含Q5_K: 455) | 452+ |
| RMS_NORM_MUL_ROPE | 357 | LIGHTNING_INDEXER | 288 | SET_ROWS / GET_ROWS | 219 / 99 |
| ARGSORT | 101 | GATED_DELTA_NET | 98 | CONT / CPY | 91 / 73 |
| SSM_CONV | 75 | RMS_NORM_MUL_ADD | 71 | RMS_NORM | 61 |
| ADD / MUL | 58 / 48 | ggml_internal_top_k_rows | 57 | ROPE_SET_ROWS | 51 |
| DIV | 47 | TOP_K_MASK / PAD | 38 / 37 | CONCAT / SOFT_MAX | 29 / 29 |
| ADD_RMS_NORM | 25 | L2_NORM | 21 | REPEAT / DSV4_HC_PRE | 18 / 18 |
| DSV4_HC_POST | 16 | SUM_ROWS | 15 | CONV_2D_DW / MUL_MAT_HADAMARD | 13 / 13 |
| SWIGLU | 12 | FILL | 10 | SIGMOID / SOFTPLUS | 8 / 8 |
| SILU / ABS / SGN | 7 / 7 / 7 | SQRT / CLAMP | 3 / 3 | SCALE / DUP | 2 / 2 |

**模型端到端（`--fast-ppl` 19 项 / 完整模式 20 项，速率优先验收规则）：** provider 与纯 CPU 各跑一遍 `llama-completion`（`-c 4096`）：全层 offload 且模型权重与
KV cache 摆放到 provider（IGPU offload）、`-fa auto` 时 flash attention 留在
provider 上、每个 token 占 1 个图分裂、贪心生成速度；Q8_0 KV cache 与 context shift
运行；多 slot `llama-server`（4 slot 统一 KV cache、prompt cache 复用、
`--cache-reuse` KV 平移、短追问一致性、贪心回复直接复用 provider 侧 `model-enabled` 的 `llama-completion` 输出作一致性校验）；
**速率优先的 PPL / KLD / 吞吐门禁**：
- **单侧 PPL 门禁**：相对 CPU 困惑度仅对升高设限——硬阈值 `≤ +5.0%`（`--ppl-tol`）、告警区 `+2.0% ~ +5.0%`（`--ppl-warn`，`[WARN]` 不阻塞 CI），低于 CPU 从不判失败；自洽性（`-fa auto` vs `-fa on` 及按名禁用 op）放宽至 `≤ 2.0%`；支持 `--cpu-ppl-cache DIR` 缓存 CPU 基线与 `kld-base.bin`，`--fast-ppl`（4 chunk、跳过 `-ub 1` KLD）供每次 push 快速验收；当 `kld-base.bin` 可用时，`ppl-enabled`（`-fa on`）在单次 `llama-perplexity --kl-divergence` 中同时产出 `-fa on` PPL、前 2 chunk 累计 PPL 与 512-token 批 KLD；
- **数值化 KLD 门禁**：`mean KLD ≤ 0.05`（`--kld-limit`）为硬失败线，`≤ 0.01` 为参考目标（超出时输出信息提示）；
- **吞吐速率门禁（Rate Summary）**：`llama-bench` 输出 `pp128` / `tg128`（及 `--depth` 下的 `tg32@d0/1024/4096`、`pp512@d4096`）汇总表并采集 SoC 温度（>75°C 告警）；配合 `--perf-baseline JSON` / `--save-perf-baseline JSON` 与 `--perf-floor 0.95`，任一指标低于基线 `0.95x` 即判失败。

**模型文件支持：** 除纯 `Q4_0`（如 `Qwen3-0.6B-Q4_0`、`Qwen3-4B-Q4_0`、`Qwen3.6-35B-A3B-Q4_0`、`Qwen4-35B-A3B-Q4_0`）、`Q5_0`、`Q6_K`（大词表 / LM-head 走无损 `q6_compact` 紧凑布局）、`Q8_0` 与无损 `BF16`（`bf16_32x8` IME2，静态缩放）外，现已支持 **`Q4_K`**（3-D MoE `MUL_MAT_ID` 默认走无损 4736B `q4_k_native_32x256`，可通过 `FLAGOS_SPACEMIT_Q4_K_LAYOUT=native|q41` 切换；2-D 稠密 `MUL_MAT` 沿用 608B `Q41Block<32, 32, 2>` 与 `FLAGOS_SPACEMIT_DENSE_Q4_K=f16|f16:<rows>|int8|off`）与 **`Q5_K`**（736B `nrow_block_q5_1<32>` 布局与 `i8i5` `m1`/`m4` 内核），因此 `Q4_K_M` / `UD-Q4_K_M` 与 32 GB 板卡上的 `Qwen4-35B-A3B`（配合 `--lazy-mmap` 及可选 `--cooldown-s` / `--cooldown-temp`）均可全量 offload。

### 3.1 本地 K3 同台性能与精度对比（`FlagOS:SpacemiT:0` vs. `SPACEMIT0`）

为直接对比本仓库插件内核（`FlagOS:SpacemiT:0`）与上游原型后端
（`spacemit-com/llama.cpp@mtmd-backend` 的 `SPACEMIT0`），
[`ggml-flagos/providers/spacemit/tools/`](ggml-flagos/providers/spacemit/tools)
提供纯本地 K3 CLI 工具（不接入 CI）：

- **`flagos-spacemit-op-bench`**（`spacemit_op_bench.cpp`，仅依赖公开 `ggml.h` /
  `ggml-backend.h` API）：冷 DRAM 权重环（默认 `--cold-mb 32`）逐算子微基准，覆盖
  `mm`、`mmid`、`fa`、`gdn`、`elem`、`repack` 六个子套件，并支持 `--verify` 与 CPU 校验
  NMSE。同一份源码会分别针对本仓库构建与 `mtmd-backend` 构建各编译一份二进制，确保输入、
  布局、冷环与计时完全一致。
- **`spacemit_head2head.py`**：本地总控脚本，支持从零克隆并编译 `mtmd-backend`
  （`--setup-mtmd`，默认 tag `v0.2.6`，运行时自动注入 `GGML_SPACEMIT_BACKEND=1` 与
  `GGML_SPACEMIT_WORKERS=8`），在进程隔离 + TCM 清理（`tcmrelease --apply` / `tcmtest info`）
  + 轮次交替（`FlagOS -> SPACEMIT0` 与 `SPACEMIT0 -> FlagOS`）下执行对比，输出
  `report.md`、`results.jsonl`、`metadata.json` 与 `raw/` 日志。

**首次在 K3 上运行（含从零编译 `mtmd-backend`，默认聚焦 `Qwen3-0.6B-Q4_0` 与 `Qwen3-4B-Q4_0`）：**

```bash
cmake --build build-spacemit -j --target flagos-spacemit-op-bench
python3 ggml-flagos/providers/spacemit/tools/spacemit_head2head.py \
  --flagos-build build-spacemit \
  --setup-mtmd ~/spacemit-llama-mtmd \
  --mtmd-ref v0.2.6 \
  --spert-dir ~/spine-runtime \
  --tcm-dir /path/to/tcm-tools \
  --models ~/models/Qwen3-0.6B-Q4_0.gguf ~/models/Qwen3-4B-Q4_0.gguf \
  --ppl-text ~/ppl.txt \
  --suites ops,e2e,ttft,accuracy \
  --rounds 5
```

后续复用已编译的 `mtmd-backend`（跳过克隆与编译，快速冒烟可加 `--quick`，完整算子矩阵加
`--op-suites mm,mmid,fa,gdn,elem,repack`，归因分析加 `ablations`）：

```bash
python3 ggml-flagos/providers/spacemit/tools/spacemit_head2head.py \
  --flagos-build build-spacemit \
  --mtmd-build ~/spacemit-llama-mtmd/build \
  --mtmd-src ~/spacemit-llama-mtmd \
  --models ~/models/Qwen3-0.6B-Q4_0.gguf ~/models/Qwen3-4B-Q4_0.gguf \
  --ppl-text ~/ppl.txt \
  --suites ops,e2e,ttft,accuracy,ablations \
  --rounds 5
```

**报告解读（`h2h-reports/head2head-<timestamp>/report.md`）：**

- **加速比约定：** 所有算子耗时与端到端吞吐均统一折算为“越大越利于 FlagOS”——`> 1.00x`
  表示 `FlagOS:SpacemiT:0` 更快（`>= 1.05x` 标为胜出），`< 0.95x` 标为回退（`REGR`，阈值
  可通过 `--warn-regression` 调整）。
- **算子冷 DRAM 榜单（`ops`）：** 重点隔离 `Q4_0` 576B vs. 608B 带宽、`M=2..31` INT8/FP16
  交叉点、`FLASH_ATTN_EXT` 配对 KV 切分与 `kvh`/`ime2`、`RMS_NORM+MUL` 融合差、以及加载期
  `repack` 并行度；一侧支持而另一侧不支持的算子（如量化 `GET_ROWS` / `Q8_0 SET_ROWS`）会单列
  在能力差异表。
- **精度对齐（`accuracy`）：** 两个后端共用同一份单线程 CPU `kld-base.bin` 基线，并排展示
  PPL 相对 CPU 偏差（Δ%）与 512-token / `-ub 1` KL 散度均值。
- **主机模拟自测（无 K3 硬件）：** 可在带 `FLAGOS_SPACEMIT_HOST_TEST_DEVICE=ON` 的 host 构建上
  加 `--baseline-cpu --suites ops --quick --rounds 2` 验证整条采集与报告链路。

### 3.2 SpacemiT K3 端到端 `llama-server` 服务评测

[`ggml-flagos/providers/spacemit/tools/spacemit_ttft.py`](ggml-flagos/providers/spacemit/tools/spacemit_ttft.py)
面向单流本地服务（`-t 8 -np 1 -c 8704 --cache-ram 0`）验证 `llama-server` 全层 offload、
冷/缓存前缀 TTFT（`grid`）与单流 decode 延迟/吞吐（`decode`，`tail = 4`、`n_predict = 128`、
`cache_prompt = True`、`ignore_eos = True`，输出 `TTFT`、`TPOT`、汇总 `ITL p50/p95/p99`、
`E2E`、`client/server t/s` 与 SoC 峰值温度），以及长对话（`chat`）、中断恢复（`cancel` /
`restart`）与长程生成（`tg512`）。支持 `--out-dir DIR` 指定独立日志目录以免覆盖既有记录：

```bash
python3 ggml-flagos/providers/spacemit/tools/spacemit_ttft.py \
  --build-dir build-spacemit \
  --out-dir build-spacemit/logs-serve-<model> \
  --model /path/to/model.gguf \
  --cases grid,decode \
  --repeats 3
```

**实测记录（SpacemiT K3，`FlagOS:SpacemiT:0`，插件 ABI v4，`Linux 6.18.3-generic riscv64`，GNU `15.2.0`，100% 全层 offload，`graph splits = 1`，`repeats = 3`）：**
- `Q4_0` 两行：`2026-12-18`，`llama.cpp` `b13186` / `d3178706c`（`ggml-flagos` `0ba8905`）；同版本 `spacemit_check.py --fast-ppl` 在 `Qwen3-4B-Q4_0` 上 `66/66` 全部通过（`-fa on/auto` PPL `10.1825` vs CPU `10.2226` = `-0.39%`，Mean KLD `0.001381 ± 0.000116`，`llama-bench` `pp128 = 257.52 t/s` vs CPU `21.00 t/s` = `12.26x`，`tg128 = 11.65 t/s` vs CPU `5.12 t/s` = `2.27x`，峰值 SoC `61.0 °C`）。
- `Qwen3.6-35B-A3B-UD-Q4_K_M`：`2026-12-16`–`17` `llama-server` 测于 `b13186`（`Q5_K` `nrow_block_q5_1<32>` + `i8i5` `m1`/`m4`）。`2026-12-18` 在引入无损 3-D `q4_k_native_32x256` 与 chunk-32 IME2 `GATED_DELTA_NET` 后，`spacemit_check.py --fast-ppl` 实测 `11/11` PASS：`pp128 = 70.20 t/s`（CPU `11.38 t/s`，`6.17x`）、`tg32 = 8.44 t/s`（CPU `3.66 t/s`，`2.31x`）、PPL `5.8926` vs CPU `5.8686`（`+0.41%`）、Mean KLD `0.011702 ± 0.000975`（较旧版 `q4_k_q41` 的 `0.024311` 降低 `2.08x`）；同批次 `Qwen3-0.6B-Q4_0` `19/19`、`Qwen3-4B-Q4_0` `19/19`、`Qwen3.6-35B-A3B-Q4_0` `11/11`（`pp128 111.40` / `tg32 10.66 t/s`，KLD `0.006523`）及 `Qwen4-35B-A3B` `Q4_0` / `Q4_K_M`（各 `11/11`）详见 [`docs/spacemit-qwen4-results.md`](docs/spacemit-qwen4-results.md)。
所有模型均通过 `grid` `239/239` 与 `decode` `9/9` 检查（`cache_n` / `prompt_n` 全部精确命中）。`pp` 速率按 `grid`（`d = 0`）服务端 `prompt_ms p50` 折算（`tail / prompt_s`）；`tg128` 与单步延迟取自 `decode`。

**吞吐与资源概览（`llama-server`，`c = 1`）：**

| 模型 | `llama.cpp` | Offload / Splits | 启动耗时 | KV Buffer | `pp128` | `pp512` | `pp2048` | `pp4095` | `tg128 (d0)` | `tg128 @ d1024` | `tg128 @ d4096` | 峰值 SoC |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B-Q4_0` | `b13186` | `37/37` / `1` | `5.0 s` | `1,224.0 MiB` | `253.1 t/s` | `268.1 t/s` | `176.7 t/s` | `119.4 t/s` | `11.52 t/s` | `9.89 t/s` | `7.82 t/s` | `60.0 °C` |
| `Qwen3.6-35B-A3B-Q4_0` | `b13186` | `42/42` / `1` | `93.2 s` | `170.0 MiB` | `87.1 t/s` | `120.2 t/s` | `121.6 t/s` | `117.9 t/s` | `10.59 t/s` | `10.42 t/s` | `10.09 t/s` | `58.0 °C` |
| `Qwen3.6-35B-A3B-UD-Q4_K_M` | `b13186` | `41/41` / `1` | `74.7 s` *(reserve)* | `170.0 MiB` | `59.2 t/s` | `73.1 t/s` | `74.1 t/s` | `72.8 t/s` | `8.45 t/s` | `8.37 t/s` | `8.15 t/s` | `57.0 °C` |

**单流 Decode 延迟明细（`decode`，`tail = 4`，`tg128`，`cache_prompt = True`，每深度 381 个汇总间隔）：**

| 模型 | 缓存深度 | `TTFT p50 / p95` | `TPOT p50` | `ITL p50 / p95 / p99` | `E2E p50` | `Decode t/s` | 峰值 SoC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B-Q4_0` | `0` | `114.2 / 115.6 ms` | `86.79 ms` | `86.0 / 90.0 / 92.3 ms` | `11.14 s` | `11.52 t/s` | `59.0 °C` |
| `Qwen3-4B-Q4_0` | `1024` | `153.0 / 157.1 ms` | `101.07 ms` | `100.9 / 105.6 / 106.3 ms` | `12.99 s` | `9.89 t/s` | `60.0 °C` |
| `Qwen3-4B-Q4_0` | `4096` | `267.7 / 268.0 ms` | `127.93 ms` | `127.7 / 132.6 / 133.8 ms` | `16.51 s` | `7.82 t/s` | `59.0 °C` |
| `Qwen3.6-35B-A3B-Q4_0` | `0` | `193.6 / 195.4 ms` | `94.39 ms` | `93.1 / 100.3 / 109.3 ms` | `12.18 s` | `10.59 t/s` | `58.0 °C` |
| `Qwen3.6-35B-A3B-Q4_0` | `1024` | `242.9 / 246.6 ms` | `95.97 ms` | `94.6 / 98.9 / 99.9 ms` | `12.43 s` | `10.42 t/s` | `58.0 °C` |
| `Qwen3.6-35B-A3B-Q4_0` | `4096` | `277.1 / 279.0 ms` | `99.15 ms` | `97.8 / 102.6 / 105.2 ms` | `12.85 s` | `10.09 t/s` | `58.0 °C` |
| `Qwen3.6-35B-A3B-UD-Q4_K_M` | `0` | `232.6 / 234.3 ms` | `118.29 ms` | `117.5 / 121.6 / 128.7 ms` | `15.26 s` | `8.45 t/s` | `54.0 °C` |
| `Qwen3.6-35B-A3B-UD-Q4_K_M` | `1024` | `277.3 / 283.1 ms` | `119.53 ms` | `118.3 / 123.2 / 124.3 ms` | `15.46 s` | `8.37 t/s` | `55.0 °C` |
| `Qwen3.6-35B-A3B-UD-Q4_K_M` | `4096` | `307.5 / 314.9 ms` | `122.66 ms` | `121.5 / 126.3 / 130.1 ms` | `15.89 s` | `8.15 t/s` | `57.0 °C` |

**冷启动与缓存前缀 TTFT（`grid`，客户端 `p50` ms）：**

| 模型 | `d0 t=128` | `d0 t=512` | `d0 t=4095` | `d1024 t=4` | `d1024 t=64` | `d4096 t=38` | `d4096 t=64` | `d4096 t=110` | `d8192 t=110` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B-Q4_0` | `507.1 ms` | `1,911.6 ms` | `34,312.2 ms` | `152.5 ms` | `472.3 ms` | `824.4 ms` | `1,002.2 ms` | `1,752.4 ms` | `3,005.5 ms` |
| `Qwen3.6-35B-A3B-Q4_0` | `1,471.7 ms` | `4,259.8 ms` | `34,733.2 ms` | `248.2 ms` | `1,080.9 ms` | `950.1 ms` | `1,202.4 ms` | `1,582.3 ms` | `1,816.0 ms` |
| `Qwen3.6-35B-A3B-UD-Q4_K_M` | `2,163.1 ms` | `7,007.7 ms` | `56,224.6 ms` | `286.6 ms` | `1,372.3 ms` | `1,130.7 ms` | `1,497.5 ms` | `2,201.9 ms` | `2,433.0 ms` |

## 4. Iluvatar BI-V150 验收（手动）

在板子上运行 `iluvatar_check.py`，或在任意 host 上对着 mock CoreX 驱动运行（基础 `flag_gems==5.4.0` + `flagtree==0.7.1a1+iluvatar3.6` 离线编译 `236` 个 AOT `.cubin` 算子；含 `FlagGems-vllm` 与 `providers/iluvatar/tools/kernels/` 的历史离线单配置包为 `342` 个；当前实测 `flag_gems==5.3.5` + `FlagGems-vllm` + `providers/iluvatar/tools/kernels/` 的 `multi-config top-k=3` 算子包为 **2,812** 个）：

- **FlagGems 覆盖算子（31 个 + 5 组 `PREC_SRC1` 精度提示用例）：** `ADD`、`MUL`、`DIV`、`CLAMP`、`RMS_NORM`、`NORM`、`L2_NORM`、`SWIGLU`、`SCALE`、`FILL`、`CPY`、`CONT`、`DUP`、`GET_ROWS`、`SET_ROWS`、`ROPE`（含 `MROPE` / `IMROPE`）、`SOFT_MAX`、`SUM_ROWS`、`ARGSORT`、`MUL_MAT`（`F32`/`F16`/`BF16` + W4A16 `Q4_0` / W8A16 `Q8_0`）、`MUL_MAT_ID`（稠密 + W4A16/W8A16 MoE）、`FLASH_ATTN_EXT`、`GATED_DELTA_NET`、`SSM_CONV`、`SILU`、`SIGMOID`、`SOFTPLUS`、`GELU`、`GELU_ERF`、`RELU`、`CONCAT`（原生或 `_copy_kernel` 回退），另加 `MUL_MAT_PREC_SRC1_{BF16,BF16_SRC0,F32}` 与 `MUL_MAT_ID_PREC_SRC1_{BF16,F32}`
- **串联 Transformer 图（4 个）：** `RMS_NORM_MUL_ADD`、`ADD_RMS_NORM`、`RMS_NORM_MUL_ROPE`、`ROPE_SET_ROWS`（BI-V150 真机 `b13186` `test-backend-ops` 共 **4,073/4,073** 通过，`b12828` 为 `3,751/3,751`；host mock `test-backend-ops` 覆盖全部算子与图）
- **链接卫生（`readelf -d` / `ldd`）：** core 不得链接任何厂商 SDK；plugin 仅直接链接 `libcuda`（零 `libcublas`、零 `libcudart`，包括传递依赖）
- **端到端模型验收（BI-V150 真机，`iluvatar_check.py`，`2,812` 多配置 FlagGems Triton AOT 算子包，零 cuBLAS，CoreX 4.5.0，`llama.cpp` `b13186`）：** 覆盖四类独立校验——**(a) 摆放与分裂**（`-fa on/auto/off` 全程 `splits=['2']`，禁用 `FLASH_ATTN_EXT` / `GATED_DELTA_NET` 干净回退）、**(b) 数值精度**（PPL 与 KLD 对比 CPU）、**(c) `llama-bench` 吞吐**（下表 `pp128` / `tg128` 为启用 `GGML_FLAGOS_AUTOTUNE_CACHE` 后的同条件实测），以及 **(d) 4-slot 串行 server 冒烟**（`llama-server -np 4 --cache-reuse 256`，连续 2 轮串行请求一致性校验；真正的多并发 `c = 1/2` 长上下文服务压测见下方 `§4.1`）。7 档模型合计 `96/96` 联跑通过：

| 模型 | 模型类型 | 验收结果 | 困惑度偏差 vs CPU（`-fa on` / `-fa auto`） | KL 散度均值（512-tok / `-ub 1`） | `llama-bench` (`pp128` / `tg128`) | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| `Qwen3-0.6B-F16.gguf` | 稠密 FP16 | 通过（40/40 联跑） | `+0.00%`（21.7322 vs 21.7321） / `-0.00%` | `0.000001` / `0.000000` | `10,911.20 t/s` / `199.07 t/s` | Graph 捕获增益 `1.21x`（`199.78` vs `165.21 t/s`），含 4-slot 串行 server 冒烟 |
| `Qwen3-4B-f16.gguf` | 稠密 FP16 | 通过（28/28 联跑） | `+0.00%`（14.6582 vs 14.6579） / `+0.00%` | `0.000002` / `0.000001` | `1,952.18 t/s` / `51.44 t/s` | `splits=['2']`，含 4-slot 串行 server 冒烟（与 `4B-Q4_0` 联跑） |
| `Qwen3-0.6B-Q4_0-pure.gguf` | 稠密 `Q4_0` | 通过（40/40 联跑） | `-0.13%`（24.5012 vs 24.5341） / `-0.13%` | `0.001519` / `0.001522` | `10,070.39 t/s` / `245.98 t/s` | Graph 捕获增益 `1.31x`（`245.61` vs `187.82 t/s`），含 4-slot 串行 server 冒烟 |
| `Qwen3-4B-Q4_0-pure.gguf` | 稠密 `Q4_0` | 通过（28/28 联跑） | `+0.04%`（15.3267 vs 15.3202） / `+0.03%` | `0.000984` / `0.000986` | `1,552.78 t/s` / `86.09 t/s` | `splits=['2']`，含 4-slot 串行 server 冒烟（与 `4B-f16` 联跑） |
| `Qwen3-0.6B-Q8_0.gguf` | 稠密 `Q8_0` | 通过（40/40 联跑） | `+0.08%`（21.6725 vs 21.6550） / `+0.08%` | `0.001469` / `0.001474` | `1,699.86 t/s` / `32.01 t/s` | Graph 捕获增益 `1.05x`（`32.17` vs `30.55 t/s`），含 8-chunk PPL/KLD |
| `OLMoE-1B-7B-Q4_0-pure.gguf` | MoE `Q4_0`（`E=64, top_k=8`） | 通过（28/28 联跑） | `+0.08%`（8.9711 vs 8.9638） / `+0.08%` | `0.006650` / `0.006717` | `797.09 t/s` / `169.80 t/s` | `splits=['2']`，与 `Qwen3.5-0.8B-Q8_0` 联跑（`--chunks 4`） |
| `Qwen3.5-0.8B-Q8_0.gguf` | 混合 GDN `Q8_0` | 通过（28/28 联跑） | `+0.18%`（16.2124 vs 16.1838） / `+0.18%` | `0.000844` / `0.000843` | `1,301.10 t/s` / `27.11 t/s` | `splits=['2']`，含 `DISABLE_OPS=GATED_DELTA_NET` 回退与 4-slot 串行 server 冒烟 |

> **关于 `Q4_0` 模型文件：** 带 imatrix 导出的 `Q4_0` GGUF 通常会把前几层 `ffn_down` 提升为 `Q4_1`、把 `output.weight` 提升为 `Q6_K`，导致这些张量回落至 CPU 并增加图分裂；使用 `llama-quantize --allow-requantize --pure <in.gguf> <out-pure.gguf> Q4_0` 生成纯 `Q4_0` 权重后可实现全量 GPU offload（`splits=[2]`）。

### 4.1 Iluvatar BI-V150 长上下文 `llama-server` 服务评测（`2,812` 多配置 AOT 算子包）

在 Iluvatar BI-V150（`ivcore11`，CoreX 4.5.0，`llama.cpp` `b13186` / `d317870`，`flag_gems==5.3.5`，`-ngl 999 -fa on -ub 1024 --cache-ram 0 --no-cache-prompt --override-kv qwen3.context_length=int:40960`，`cache_prompt=false`，`ignore_eos=true`，`temperature=0`，`stream=true`）上完成 24 组冷启动 `long-ctx-4b` 服务网格验证（`24/24 Cold OK = PASS`，`37/37` 层全卸载，`splits=[2]`；峰值显存 `Qwen3-4B-f16` `c1/c2 = 12,972 / 17,760 MiB`，`Qwen3-4B-Q4_0-pure` `c1/c2 = 7,474 / 12,262 MiB`；完整 24 行表与逐阶段演进见 [`docs/iluvatar-mentor-w4a16-exp-20261215.md`](docs/iluvatar-mentor-w4a16-exp-20261215.md)）：

| 模型 | 并发 `c` | Prompt | Gen | TTFT p50 (ms) | TPOT p50 (ms/tok) | ITL p99 (ms) | 单请求速率 (`t/s`) | 总输出吞吐 (`t/s`) | 相比 `342-kernel` 基线（TTFT / TPOT） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B-f16` | 1 | 1024 | 1024 | `180.8` | `20.77` | `21.20` | `48.14` | `47.77` | `12.18x` / `2.66x` |
| `Qwen3-4B-f16` | 1 | 4096 | 1024 | `885.1` | `22.48` | `23.11` | `44.46` | `42.73` | `11.14x` / `4.82x` |
| `Qwen3-4B-f16` | 1 | 16384 | 1024 | `4,307.2` | `30.34` | `30.72` | `32.96` | `28.97` | `13.23x` / `10.60x` |
| `Qwen3-4B-f16` | 1 | 32768 | 1024 | `12,176.2` | `39.63` | `40.71` | `25.24` | `19.42` | `13.36x` / `15.41x` |
| `Qwen3-4B-f16` | 2 | 1024 | 1024 | `701.3` | `24.87` | `25.45` | `40.20` | `78.30` | `6.18x` / `4.52x` |
| `Qwen3-4B-f16` | 2 | 32768 | 1024 | `12,479.5` | `60.78` | `68.55` | `13.77` | `23.41` | `13.03x` / `19.96x` |
| `Qwen3-4B-Q4_0-pure` | 1 | 1024 | 1024 | `323.0` | `12.78` | `13.42` | `78.23` | `76.34` | `8.17x` / `11.14x` |
| `Qwen3-4B-Q4_0-pure` | 1 | 4096 | 1024 | `845.6` | `14.49` | `15.21` | `68.79` | `64.66` | `13.71x` / `13.48x` |
| `Qwen3-4B-Q4_0-pure` | 1 | 16384 | 1024 | `4,643.6` | `22.32` | `22.68` | `44.80` | `37.25` | `13.84x` / `18.32x` |
| `Qwen3-4B-Q4_0-pure` | 1 | 32768 | 1024 | `13,947.2` | `31.58` | `32.29` | `31.67` | `22.13` | `12.76x` / `22.13x` |
| `Qwen3-4B-Q4_0-pure` | 2 | 1024 | 1024 | `512.7` | `19.42` | `19.95` | `51.49` | `100.43` | `10.16x` / `8.94x` |
| `Qwen3-4B-Q4_0-pure` | 2 | 32768 | 1024 | `13,316.8` | `55.29` | `63.33` | `14.64` | `24.44` | `13.27x` / `23.10x` |
