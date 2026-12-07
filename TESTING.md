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
对每个模型跑完整的 `spacemit_check.py` 套件；模型需预先放置在板子上
（`~/models/`）；日志保留在 `~/ci-acceptance-logs-$MODEL`。每个模型完整一轮为
**63 项检查**：

**工具 / ABI（6 项）：** `flagos-check-core`、`-provider`、`-registry`、`-target`、
`-spacemit`（设备级 matmul/gemv/rows/cache/attention/layer/stream 精度探针）、
`test-backend-ops support`——设备声称的算子集合必须与 28 个 op 的契约精确一致：
当前构建为 4727 个 op case 被声称（另有 20378 个未列入契约的 op case 正确地未被声称）。

**算子矩阵（34 + 1 项）：** `test-backend-ops` 的全部 op 与图，各跑两遍——provider
一遍，`GGML_FLAGOS_KERNEL_VARIANTS=0` 参考内核再一遍。真机 case 数（与 host 模拟器
完全一致，即声称的契约与设备无关）：

| op | case 数 | op | case 数 | op | case 数 |
| --- | --- | --- | --- | --- | --- |
| MUL_MAT | 146 | ROPE | 524 | ADD / MUL | 58 / 48 |
| MUL_MAT_ID | 286 | SOFT_MAX | 24 | RMS_NORM | 61 |
| FLASH_ATTN_EXT | 2260 | ARGSORT | 98 | SET_ROWS / GET_ROWS | 219 / 63 |
| TOPK_MOE | 504 | CONCAT | 22 | SWIGLU | 12 |
| RMS_NORM_MUL_ROPE | 336 | SSM_CONV | 75 | CPY / CONT | 73 / 17 |
| GATED_DELTA_NET | 81 | DIV | 47 | SILU / SIGMOID / SOFTPLUS | 4 / 5 / 5 |
| MUL_MAT_HADAMARD | 13 | L2_NORM | 21 | SCALE / CLAMP / DUP / FILL | 2 / 3 / 2 / 6 |
| SUM_ROWS | 11 | ADD_RMS_NORM | 25 | RMS_NORM_MUL_ADD | 71 |
| ROPE_SET_ROWS | 51 | | | | |

**模型端到端（约 22 项）：** provider 与纯 CPU 各跑一遍 `llama-completion`：权重与
KV cache 摆放到 provider（每一层 IGPU offload）、`-fa auto` 时 flash attention 留在
provider 上、每个 token 占 1 个图分裂、贪心生成速度；Q8_0 KV cache 与 context shift
运行；多 slot `llama-server`（4 slot 统一 KV cache、prompt cache 复用、
`--cache-reuse` KV 平移、短追问一致性、贪心回复与 `llama-completion` 一致）；相对
CPU 的困惑度偏差 ≤1%（`-fa on`、`-fa auto`、按名字禁用 op 三种）；两种 batch 配置下
对 CPU 的 KL 散度；`llama-bench` provider 与 CPU 吞吐对比。

**模型文件的选择很关键：** 验收模型为 `Qwen3-0.6B-Q4_0` 与 `Qwen3-4B-Q4_0`
（纯 `Q4_0` 量化）。混合 `_K` 量化（`Q4_K_M`、`Q5_K_M` 等）包含 `q4_K`/`q5_K` 权重，
而它们**在 K3 上没有 IME 布局**——这些 `MUL_MAT` 会回落到 CPU（repack 后），每层图
分裂约 8 倍，上面的摆放/分裂检查就会失败（尽管数值仍然正确）。纯 `q4_0` / `q5_0` /
`q6_K` / `q8_0` 模型文件均可全量 offload（`q4_1`、`q6_K`、`q5_0` 与 F32 router 会在
加载时重量化为 `Q8_0` IME 布局）。

## 4. Iluvatar BI-V150 验收（手动）

在板子上运行 `iluvatar_check.py`，或在任意 host 上对着 mock CoreX 驱动运行（`flag_gems==5.4.0` + `flagtree==0.7.1a1+iluvatar3.6` 离线编译并自动调优 236 个 FlagGems AOT `.cubin` 算子）：

- **FlagGems 覆盖算子（20 个，FlagGems `master` 另含 `CONCAT`）：** `ADD`、`MUL`、`RMS_NORM`、`NORM`、`SWIGLU`、`SCALE`、`FILL`、`CPY`、`CONT`、`DUP`、`GET_ROWS`、`SET_ROWS`、`ROPE`、`SOFT_MAX`、`MUL_MAT`（`linear_kernel` / `mv_kernel` / `bmm_kernel`）、`FLASH_ATTN_EXT`、`SILU`、`SIGMOID`、`GELU`、`RELU`
- **串联 Transformer 图（4 个）：** `RMS_NORM_MUL_ADD`、`ADD_RMS_NORM`、`RMS_NORM_MUL_ROPE`、`ROPE_SET_ROWS`（BI-V150 真机 `test-backend-ops` 共 **2,700/2,700** 通过）
- **链接卫生（`readelf -d` / `ldd`）：** core 不得链接任何厂商 SDK；plugin 仅直接链接 `libcuda`（零 `libcublas`、零 `libcudart`，包括传递依赖）
- **端到端模型验收（BI-V150 真机，`iluvatar_check.py`，100% FlagGems Triton AOT，零 cuBLAS）：** `-fa on/auto/off` 贪心输出与 CPU 逐字一致（`splits=[2]`）、`GGML_FLAGOS_DISABLE_OPS=FLASH_ATTN_EXT` 干净回退、4-slot `llama-server --cache-reuse` 多轮一致性均全部通过：

| 模型 | 检查数 | 困惑度偏差 vs CPU（`-fa on` / `-fa auto`） | KL 散度均值（512-tok / `-ub 1`） | `llama-bench` (`pp128` / `tg128`) | Graph 捕获增益（`tg128`） |
| --- | --- | --- | --- | --- | --- |
| `Qwen3-0.6B-F16.gguf` | 19/19 通过 | `-0.01%`（21.7293 vs 21.7321） / `-0.06%` | `0.000908` / `0.000000` | `2579.31 t/s` / `104.71 t/s` | `1.12x`（vs `93.78 t/s`） |
| `Qwen3-4B-f16.gguf` | 19/19 通过 | `-0.14%`（14.6373 vs 14.6579） / `-0.07%` | `0.000075` / `0.000001` | `473.11 t/s` / `32.64 t/s` | `1.05x`（vs `31.16 t/s`） |
