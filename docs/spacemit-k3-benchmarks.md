# SpacemiT K3 基准测试与复现

[测试指南](../TESTING_cn.md)提供独立验收步骤和判据。本文记录维护者的实测结果。本轮云端 K3 与历史 K3 的数据分开列出。

| 要核对的内容 | 对照条件 |
| --- | --- |
| [模型精度](#模型验收与四分块精度)与[八分块对照](#4b-q4_k_m-八分块精度对照) | 同一语料。验收脚本使用 CPU 最终 PPL，KL 工具另有重建参考值 |
| [同板 CPU](#同板-cpu-吞吐对比)与[起始深度](#4b-深度对比) | 同一构建对比 K3 和 CPU，按各负载分别计算 |
| [版本对比](#同板-flagos-版本对比)与[进程耗时](#35b-q4_0-进程耗时) | 同一台 K3 上的两个 FlagOS 版本，按 A、B、B、A 顺序运行 |
| [单槽位服务](#单槽位服务实测)与[功能检查](#补充功能检查) | 单版本 HTTP 绝对值，功能检查单独计数 |
| [复现命令和输入](#复现本次测量) | 模型、语料、构建、命令和采样参数 |

另见[历史单路服务](#k3-历史单路服务)、[算子和模型覆盖记录](#算子和模型覆盖记录)与[开发者可选的 H2H 工具说明](#开发者参考k3-后端对比方法)。

## FlagOS 2.3 云端 K3 实测

2026-12-22（UTC）在同一台云端 K3 上串行测试。环境为 Linux riscv64、SPERT 0.7.2、8 个 A100 AI 核、`FlagOS:SpacemiT:0` 和原版 `llama.cpp b13186`（`d3178706c`）。测试版本为 `5e89a45c74923e35d861e66191e9a033dcb52221`。以下是该版本的手动实测记录。[深度 CI](../TESTING_cn.md#9-ci-覆盖)沿用自己的模型清单和默认 TG128。

- 云端 K3 的 CTest 通过 **8/8**。独立的 `--quick` 通过 **59/59**，无需模型。优化内核遍历 48 组，参考内核遍历 47 组。参考模式跳过 `FLASH_ATTN_EXT` 全量扫描，保留单元用例。
- macOS arm64 使用两个模拟后端，Release 与 ASan + UBSan 构建的 CTest 各通过 **9/9**。主机测试覆盖集成与错误处理，无法衡量 BI-V150 真机性能。

### 模型验收与四分块精度

四个模型的选定检查合计 **60/60**，每个模型均全层卸载，启用后端时每个 token 只有一个图分片。两组 4B 通过缓存、上下文移动和四槽位服务一致性检查。四槽位检查验证请求结果，不能据此推断并发吞吐。两组 35B 在这轮模型验收中均跳过缓存和服务检查。后续[单槽位服务实测](#单槽位服务实测)、[深度对比](#4b-深度对比)和[补充功能检查](#补充功能检查)单独报告，不增加验收计数。

| 模型（文件名省略 `.gguf`） | 检查 | 卸载层数 | PPL（K3 / CPU） | PPL 变化 | 批量平均 KLD | 贪心解码的标准输出（K3 与 CPU） |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `Qwen3-4B-Q4_0` | 19/19 | 37/37 | 10.1825 / 10.2226 | −0.39% | 0.001381 ± 0.000116 | 前 143 个字符相同 |
| `Qwen3-4B-Q4_K_M` | 19/19 | 37/37 | 11.6492 / 11.3300 | +2.82% | 0.040083 ± 0.003732 | 前 47 个字符相同 |
| `Qwen3.6-35B-A3B-UD-Q4_K_M` | 11/11 | 41/41 | 5.8652 / 5.8686 | −0.06% | 0.010717 ± 0.000890 | 完全相同 |
| `Qwen_Qwen3.6-35B-A3B-Q4_0` | 11/11 | 42/42 | 6.0711 / 6.0813 | −0.17% | 0.007342 ± 0.000807 | 前 30 个字符相同 |

比较的是 `llama-completion` 的完整标准输出，包含回显的提示词 `The capital of France is`。表中字符数为两次标准输出的共同前缀长度。此项仅记录这条输入的结果，不参与精度验收。

`--fast-ppl` 使用同一语料的 4 个 512 token 分块，以 8 线程 CPU 为基准。强制开启和自动选择 Flash Attention 的 PPL 在表中精度下一致。KLD 使用强制开启时的 512 token 批次，与 CPU logits 比较。本轮快速验收跳过 `-ub 1 -b 512` 的单 token 微批量 KLD。

**两次告警均来自 4B Q4_K_M。** `-fa on` 和 `-fa auto` 下的 PPL 各上升 2.82%，超过 +2% 告警线，低于 +5% 上限。该模型的平均 KLD 为 0.040083，35B UD-Q4_K_M 为 0.010717，均高于 0.01 参考目标且低于 0.05 上限。本次对比未确定偏差原因。

### 4B Q4_K_M 八分块精度对照

单独对比 A（`afcde02`）与 B（`5e89a45`），沿用相同的 GGUF 和语料，共用一份 CPU 参考文件。`llama-perplexity` 使用 `-c 512 --chunks 8 -t 8 -fa on`，两版 K3 均用 `-b 512`。四次运行均卸载 37/37 层，只有一个图分片。此项单独统计，不计入上方 60 项验收。

| 版本 | 微批量 `-ub` | K3 PPL | 相对 CPU 最终 PPL 10.4350 | 相对 KL 重建值 10.242750 | 平均 KLD |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 512 | 10.612488 | +1.70% | +3.61% | 0.037581 |
| B | 512 | 10.603893 | +1.62% | +3.53% | 0.037625 |
| A | 1 | 10.631615 | +1.88% | +3.80% | 0.037354 |
| B | 1 | 10.631615 | +1.88% | +3.80% | 0.037354 |

两列百分比都按 `100 × (K3 PPL / 参考 PPL − 1)` 计算，分母不同。两条路径都对每个分块后半段的相同位置评分。

- **验收脚本**使用 CPU 进程输出的最终 PPL（10.4350），由原始数值计算。
- **KL 工具**读取 CPU 保存的、经过裁剪和量化的对数概率，重建 `PPL(base)`（10.242750）。该列用于解释 KL 报告，不参与验收脚本的告警判定。

两种口径的 PPL 增幅均低于 +5%，平均 KLD 均低于 0.05。微批量为 512 时，B 的平均 KLD 比 A 高 0.000044。微批量为 1 时，两版 PPL 和平均 KLD 在显示精度下一致。本次样本未见明显劣化，仍不能据此断言 logits 相同或统计等价。原四分块验收的两次告警仍保留。

### 同板 CPU 吞吐对比

两次 `llama-bench` 使用同一构建。K3 运行加载 FlagOS 后端，CPU 对照运行移除 `GGML_BACKEND_PATH`。两端均用 `-t 8 -p 128 -n 32 -ub 128 -fa 1 -r 3 -o csv`，实际批量为 2048。4B 使用 `-lm none`，35B 使用 `-lm mmap -lzm on`。PP128 和 TG32 分别从空上下文开始，前者处理 128 个提示 token，后者生成 32 个 token。按原始 `avg_ts` 计算 `100 × (K3 / CPU − 1)`，表中吞吐四舍五入至两位小数。

| 模型 | PP128 K3 / CPU（token/s） | PP128 增幅 | TG32 K3 / CPU（token/s） | TG32 增幅 |
| --- | ---: | ---: | ---: | ---: |
| `Qwen3-4B-Q4_0` | 259.09 / 21.00 | +1,133.83% | 11.80 / 5.37 | +119.62% |
| `Qwen3-4B-Q4_K_M` | 222.37 / 17.45 | +1,174.34% | 10.08 / 4.70 | +114.65% |
| `Qwen3.6-35B-A3B-UD-Q4_K_M` | 86.88 / 11.22 | +674.46% | 8.61 / 3.93 | +119.13% |
| `Qwen_Qwen3.6-35B-A3B-Q4_0` | 123.19 / 17.61 | +599.50% | 10.86 / 4.47 | +143.02% |

### 4B 深度对比

两种 Qwen3-4B 量化在独立的 `--depth` 测试中各通过 **6/6** 项，均卸载 37/37 层，KV 在 K3，每个 token 只有一个图分片。此次跳过缓存、服务和困惑度检查。下表只取深度文件，每项每端 **1 次**。前缀在计时前准备。两端均用 `-t 8 -fa 1 -lm none -r 1 -o csv`，批量 2048，微批量 512。用未舍入的 `avg_ts` 计算相对同板 CPU 的增幅。

| 负载 | 起始深度（token） | Q4_0 K3 / CPU（token/s） | 增幅 | Q4_K_M K3 / CPU（token/s） | 增幅 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TG32 | 0 | 11.91 / 5.57 | +113.78% | 10.16 / 4.70 | +115.89% |
| TG32 | 1024 | 10.23 / 4.58 | +123.48% | 8.96 / 4.14 | +116.63% |
| TG32 | 4096 | 8.09 / 1.50 | +438.45% | 7.27 / 1.42 | +411.46% |
| PP512 | 4096 | 96.18 / 12.12 | +693.87% | 91.15 / 10.73 | +749.61% |

起始深度从 0 增至 4096 时，Q4_0 在 K3 与 CPU 上的 TG32 速率分别保留原来的 67.93% 和 26.97%，Q4_K_M 分别保留 71.54% 和 30.20%。相对增幅扩大主要因为 CPU 降速更快。这里的 TG32 深度 0 与上表微批量 128、重复 3 次的主测量分开。PP512 深度 4096 也与下表深度 0 的版本对比分开。单次观测无法衡量波动。

### 同板 FlagOS 版本对比

A 为 `afcde028b96f6d7f677b71dd4b7d5674d871fcc6`，B 为 `5e89a45`。两端均用 FlagOS、按需映射加载、批量 512、初始深度 0。每种负载按 A1、B2、B3、A4 顺序启动四次进程，每个进程内各指标重复三次。表中先对同一版本的两个进程的吞吐率取平均，再按 `100 × (B / A − 1)` 计算变化。末列分别比较 B2 与 A1、B3 与 A4。

| 模型 | 指标 | A（token/s） | B（token/s） | 变化 | 两组配对变化 |
| --- | --- | ---: | ---: | ---: | ---: |
| `Qwen3-4B-Q4_0` | PP512 | 263.17 | 285.30 | +8.41% | +8.98% / +7.84% |
| `Qwen3-4B-Q4_0` | PP128 | 255.26 | 258.78 | +1.38% | +1.41% / +1.35% |
| `Qwen3-4B-Q4_0` | TG32 | 11.82 | 11.85 | +0.27% | +0.43% / +0.10% |
| `Qwen3-4B-Q4_K_M` | PP128 | 190.49 | 223.42 | +17.29% | +16.92% / +17.65% |
| `Qwen3-4B-Q4_K_M` | TG32 | 10.16 | 10.15 | −0.08% | −0.11% / −0.05% |
| `Qwen3.6-35B-A3B-UD-Q4_K_M` | PP128 | 68.92 | 86.89 | +26.07% | +25.83% / +26.31% |
| `Qwen3.6-35B-A3B-UD-Q4_K_M` | TG32 | 8.45 | 8.59 | +1.68% | +1.54% / +1.83% |
| `Qwen_Qwen3.6-35B-A3B-Q4_0` | PP128 | 109.57 | 121.87 | +11.23% | +11.58% / +10.88% |
| `Qwen_Qwen3.6-35B-A3B-Q4_0` | TG32 | 10.44 | 10.73 | +2.75% | +2.98% / +2.51% |

九项对比覆盖四种模型配置。4B 两种量化的 TG32 均基本持平，Q4_K_M 两组配对都有小幅下降。35B 的 TG32 变化仅代表本次观测。PP512 从空上下文开始，与 `--depth` 在 4096 个缓存 token 后的 PP512 不同。TG32 与 TG128 分开报告。

4B Q4_K_M 的 PP128 平均耗时从 671.96 ms 降至 572.91 ms（−99.05 ms），TG32 从 3,150.42 ms 增至 3,152.98 ms（+2.55 ms）。耗时直接取原始样本时长的平均值，差值在舍入前计算。

### 35B Q4_0 进程耗时

原 PP128 和 TG32 联合测试中，B2 进程总耗时为 **90.43 秒**，其余三次为 53.02–55.60 秒。该轮两种 35B 量化的进程峰值 RSS 为 29.58–30.06 GiB，含文件映射，不能据此估算可用上下文。

另按 A1、B2、B3、A4 顺序运行四次，每个进程仅测一个 PP128 样本，不生成 token（`-p 128 -n 0 -b 512 -ub 128 -r 1`）。此次未再出现 90.43 秒的总耗时。进程总耗时减去样本时长后，A 平均为 49.7 秒，B 平均为 57.9 秒。B2 比 A1 多 8.11 秒，B3 比 A4 多 8.27 秒。

两版均观测到内存压力、磁盘读取和主缺页。样本外时间包含加载、预热和清理等环节，无法逐项拆分或确定差异原因。这些测量无法推断服务就绪时间或请求延迟。[历史单路服务](#k3-历史单路服务)另列早期 `llama-server` 数据。

### 单槽位服务实测

下列 HTTP 数据是 `5e89a45` 的绝对值。没有对照版本，也未测试并发吞吐。每次只加载一个模型，`spacemit_ttft.py` 在本机回环接口启动 `llama-server -t 8 -np 1 -c 8704 --cache-ram 0`。深度指槽位内已缓存的 token 数，尾部指本次新增的提示 token 数。[完整命令](#复现深度与单槽位服务)与测试指南中的快速网格分开列出。

**放置与资源。** 每个模型均为一个图分片。就绪时间从独立放置进程启动计至健康检查成功。此前已读取模型计算哈希，文件缓存可能已热。就绪时间不计入请求延迟。峰温、系统最低可用内存和服务进程驻留内存高水位取自各模型运行期间的采样，驻留内存包含文件映射。

| 模型 | 工具检查 | 卸载层数 | 后端 KV（MiB） | 就绪（s） | 峰温（°C） | 最低可用（GiB） | 服务进程高水位（GiB） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4B Q4_0 | 5/5 | 37/37 | 1224 | 5.05 | 63 | 26.18 | 3.91 |
| 4B Q4_K_M | 5/5 | 37/37 | 1224 | 6.04 | 64 | 25.84 | 4.23 |
| 35B Q4_0 | 3/3 | 42/42 | 170 | 37.76 | 55 | 11.47 | 29.88 |
| 35B UD-Q4_K_M | 3/3 | 41/41 | 170 | 61.18 | 56 | 8.87 | 29.85 |

在这组服务基准中，只有放置进程（`-lv 4`）记录了实际加载模式，4B 为 `none`，35B 为 `mmap`。35B 各进程均请求按需映射并关闭自动适配。网格和解码进程的日志级别为 3，未独立确认实际模式。35B Q4_0 另有一个 NextN 预测块，日志提示未使用 `blk.40.*` 张量。两种 35B 量化均未启用推测解码。

#### 4B 提示处理与首条数据

每种量化共 250 个请求，含 78 组深度与尾部组合各测 3 次（234 次）、7 次缓存填充和 9 次解码。提示与缓存长度均符合预期。网格请求各生成 1 个 token。

**服务端新提示吞吐（token/s）** 取深度 0 的服务端 `prompt_ms` 中位数，按 `1000 × 新增 token 数 / 中位耗时（ms）` 折算。

| 4B 量化 | PP128 | PP512 | PP2048 | PP4095 |
| --- | ---: | ---: | ---: | ---: |
| Q4_0 | 255.44 | 281.64 | 212.61 | 154.26 |
| Q4_K_M | 218.39 | 242.78 | 190.21 | 141.67 |

**客户端首条数据延迟（TTFT）** 从发出请求到收到首条有效流式数据。下表选列完整网格中的 9 组，每格取 3 次的中位数。

| 缓存（token） | 新增（token） | Q4_0（ms） | Q4_K_M（ms） |
| ---: | ---: | ---: | ---: |
| 0 | 128 | 502.34 | 587.43 |
| 0 | 512 | 1819.43 | 2110.51 |
| 0 | 4095 | 26549.65 | 28909.04 |
| 1024 | 4 | 147.34 | 167.25 |
| 1024 | 64 | 433.82 | 473.89 |
| 4096 | 38 | 827.64 | 908.19 |
| 4096 | 64 | 830.74 | 873.76 |
| 4096 | 110 | 1304.34 | 1422.77 |
| 8192 | 110 | 2105.67 | 2225.24 |

缓存 4096 个 token、新增 110 个 token 时，Q4_0 和 Q4_K_M 的首条数据延迟中位数分别为 1304.34 和 1422.77 ms，均超过工具的 1 秒参考目标。该目标用于观察延迟，不参与工具的通过计数。

#### 4B 单路解码

每个深度均新增 4 个 token，启用 `cache_prompt` 和 `ignore_eos`，生成 128 个 token。客户端从发出请求计至首个 token（TTFT）和末个 token（E2E）。首末 token 间耗时除以 127 得到 TPOT，`1000 / TPOT（ms）` 为客户端解码速率。上述指标各取 3 次的 p50。相邻 token 间隔（ITL）合并每个深度的 3 × 127 = 381 个样本后计算分位数。

| 4B 量化 | 缓存（token） | TTFT（ms） | TPOT（ms） | E2E（s） | 客户端解码（token/s） | ITL p50（ms） | p95（ms） | p99（ms） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_0 | 0 | 111.68 | 85.62 | 10.990 | 11.68 | 84.45 | 92.13 | 92.98 |
| Q4_0 | 1024 | 148.42 | 99.90 | 12.836 | 10.01 | 99.76 | 107.87 | 108.89 |
| Q4_0 | 4096 | 259.44 | 126.39 | 16.313 | 7.91 | 126.02 | 134.82 | 136.07 |
| Q4_K_M | 0 | 130.15 | 99.69 | 12.791 | 10.03 | 98.25 | 107.55 | 109.17 |
| Q4_K_M | 1024 | 167.47 | 114.04 | 14.651 | 8.77 | 113.68 | 122.69 | 123.77 |
| Q4_K_M | 4096 | 281.51 | 140.51 | 18.126 | 7.12 | 140.02 | 148.86 | 151.76 |

#### 35B 短请求

Qwen3.6-35B-A3B 每种量化只测 2 次。深度 0，新增 4 个 token，生成 32 个 token，均返回 HTTP 200 且未截断。客户端指标按上节方法计算，每次有 31 个间隔，每种量化共 62 个。工具按最近秩取 p50，在两个样本中各取较小值，因此逐次列出。本次未对 35B 做提示长度扫描或长上下文解码，[历史单路服务](#k3-历史单路服务)保留早期全量服务结果。

| 35B 量化 | 请求序号 | TTFT（ms） | TPOT（ms） | E2E（s） | 客户端解码（token/s） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_0 | 1 | 186.09 | 91.69 | 3.029 | 10.91 |
| Q4_0 | 2 | 184.61 | 92.40 | 3.049 | 10.82 |
| UD-Q4_K_M | 1 | 224.30 | 113.70 | 3.749 | 8.79 |
| UD-Q4_K_M | 2 | 211.27 | 114.44 | 3.759 | 8.74 |

### 补充功能检查

以下五项均通过，独立于 CTest、快速套件、模型验收及深度检查。使用其他语料复查 4B Q4_K_M 仍为可选项，本次未运行。原有数值告警和 35B 进程耗时差异仍需关注。

1. **插件发现与恢复。** 三个独立进程先使用正确的全局插件路径，再叠加不存在的 SpacemiT 专用路径，最后清除两项覆盖。K3 依次可见、不可见、恢复可见。中间一次明确报告指定文件加载失败，说明专用路径优先。三次均加载 CPU 后端并以 0 退出，须核对设备列表和错误日志。
2. **断开连接后恢复。** 同一 Qwen3-4B Q4_0 单槽位服务先填充 256 个 token。两次请求均在收到 HTTP 200 响应头后、首条数据前断开。服务端两次都完成了在途的 512 个 token 预填充才释放槽位。两次后续请求均返回 HTTP 200，命中 256 个缓存 token 并新增 1 个，首条数据分别在 1586.0 和 1574.0 ms 到达。该结果只说明服务可恢复，不能推断即时中断或归因于特定后端。
3. **上下文超限后恢复。** 同一 4B Q4_0 服务的槽位上限为 2048 个 token，关闭上下文移动。短请求、2049 个 token 的超限请求、原短请求依次返回 HTTP 200、400、200。中间一次为 `exceed_context_size_error`。前后各生成 8 个 token，未截断，文本一致。
4. **中英文流式对话。** 同一服务的两次请求均返回 HTTP 200，UTF-8 有效，每次只有一个 `stop` 结束原因并收到 `[DONE]`。拼接内容依次为“收到。”和 `K3-27`。客户端在第二次请求中带回了历史消息。代号复述是单独观察，不能据此推断服务端持久记忆或多用户能力。
5. **合成专家路由。** 原生 `Q4_K` 的 `MUL_MAT_ID` 以 CPU 为参考，K = 2048、N = 512，共 256 个专家，每个 token 选 8 个，冷缓存设置 32 MiB。三例均支持，误差有限且非负。归一化均方误差（NMSE）均低于本次复核阈值 0.0005，最大绝对误差未另设阈值。各预热 1 次、测量 1 次，只检查功能，无法说明吞吐稳定性、性能增益或 35B 端到端精度。

| token 数 | 路由 | NMSE | 最大绝对误差 |
| ---: | --- | ---: | ---: |
| 1 | 均匀 | 2.707993e-05 | 0.31417084 |
| 32 | 偏斜 | 2.4297681e-05 | 0.34099579 |
| 128 | 均匀 | 2.4476634e-05 | 0.35812378 |

### 复现本次测量

按[测试指南的环境设置](../TESTING_cn.md#2-环境准备)准备 Linux K3，核对提交、子模块、构建选项、插件和 SPERT 加载路径。下列复现命令沿用构建时的 `sp`。本次实测使用 `sp=/usr/local`，自行解压 SDK 时请改用实际解压目录。在仓库根目录的专用 Bash 会话中，将 `build` 设为 B 的独立 Release 构建目录，`models` 设为模型目录，`corpus` 设为语料文件。下列计时示例沿用同一套清理命令，先清除继承的运行时设置，再指定各自的后端和加载参数。复测前归档同名日志。

<details>
<summary>实测输入文件的 SHA-256</summary>

```text
ecb0cf1058b4ce581f5ccb482f22d6f8a67363fa7a2525e993c4f51667239e2c  ppl.txt
92f4a83cdfe691b216a949f915e47f35f0ed85b833aa03490c719160ac5cdf7a  Qwen3-4B-Q4_0.gguf
7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5  Qwen3-4B-Q4_K_M.gguf
ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61  Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
52312daa5b2190c1f5723d33c3315c01c55af4206f6c6e6eb63f3d8dd52bb85e  Qwen_Qwen3.6-35B-A3B-Q4_0.gguf
```

</details>

```bash
(
  set -eu
  export LD_LIBRARY_PATH="$sp/lib:$build/bin"
  unset -v GGML_BACKEND_PATH "${!GGML_FLAGOS_@}" "${!FLAGOS_SPACEMIT_@}" "${!LLAMA_ARG_@}"
  check=ggml-flagos/providers/spacemit/tools/spacemit_check.py
  (cd "$build" && ctest -L flagos --no-tests=error --output-on-failure)
  python3 "$check" --build-dir "$build" --quick
  opts=(--build-dir "$build" --model-only --ppl-text "$corpus" --fast-ppl --cpu-threads 8 --bench-gen 32)
  for model in Qwen3-4B-Q4_0 Qwen3-4B-Q4_K_M; do
    python3 "$check" "${opts[@]}" --model "$models/$model.gguf"
  done
  for model in Qwen3.6-35B-A3B-UD-Q4_K_M Qwen_Qwen3.6-35B-A3B-Q4_0; do
    python3 "$check" "${opts[@]}" --model "$models/$model.gguf" --lazy-mmap --skip-cache --skip-server
  done
)
```

复现版本对比时，另设 `base` 为 A 的独立 Release 构建目录，按与 B 相同的配置构建。两端使用相同的 SPERT 和模型文件，关闭性能分析与诊断。每种负载先用 A 预热一次，不计入结果。PP128 和 TG32 在同一进程输出两行指标。检查各进程退出码、设备和 JSON 中的 `n_prompt`、`n_gen`、`n_depth` 与 `avg_ts`，保留原始文件。

```bash
(
  set -eu
  unset -v GGML_BACKEND_PATH "${!GGML_FLAGOS_@}" "${!FLAGOS_SPACEMIT_@}" "${!LLAMA_ARG_@}"
  results=$(mktemp -d)
  echo "$results"
  run_bench() {
    local dir=$1 label=$2 model=$3
    shift 3
    LD_LIBRARY_PATH="$sp/lib:$dir/bin" GGML_BACKEND_PATH="$dir/bin/libggml-flagos.so" \
      "$dir/bin/llama-bench" -m "$models/$model.gguf" -dev FlagOS:SpacemiT:0 \
      -ngl 99 -t 8 -fa 1 -lm mmap -lzm on -b 512 -o json "$@" \
      >"$results/$label.json" 2>"$results/$label.err"
  }
  compare_revisions() {
    local model=$1 name=$2
    shift 2
    run_bench "$base" "$name-warmup" "$model" -p 128 -n 0 -r 1
    run_bench "$base" "$name-A1" "$model" -r 3 "$@"
    run_bench "$build" "$name-B2" "$model" -r 3 "$@"
    run_bench "$build" "$name-B3" "$model" -r 3 "$@"
    run_bench "$base" "$name-A4" "$model" -r 3 "$@"
  }
  compare_revisions Qwen3-4B-Q4_0 4b-pp512 -p 512 -n 0 -ub 512
  compare_revisions Qwen3-4B-Q4_0 4b-q40 -p 128 -n 32 -ub 128
  compare_revisions Qwen3-4B-Q4_K_M 4b-q4km -p 128 -n 32 -ub 128
  compare_revisions Qwen3.6-35B-A3B-UD-Q4_K_M 35b-ud -p 128 -n 32 -ub 128
  compare_revisions Qwen_Qwen3.6-35B-A3B-Q4_0 35b-q40 -p 128 -n 32 -ub 128
)
```

复现八分块精度对照时，使用 B 的 CPU 进程生成一次参考文件，A 和 B 各测两种微批量。保存 CPU 的 `Final estimate` 和各次 KL 报告的 `Mean PPL(Q)`、`Mean PPL(base)`、平均 KLD 及放置日志。

```bash
(
  set -eu
  unset -v GGML_BACKEND_PATH "${!GGML_FLAGOS_@}" "${!FLAGOS_SPACEMIT_@}" "${!LLAMA_ARG_@}"
  results=$(mktemp -d)
  echo "$results"
  opts=(-m "$models/Qwen3-4B-Q4_K_M.gguf" -f "$corpus" -c 512 --chunks 8 -t 8 -fa on -lv 4)
  LD_LIBRARY_PATH="$sp/lib:$build/bin" "$build/bin/llama-perplexity" "${opts[@]}" \
    -ngl 0 --kl-divergence-base "$results/cpu.bin" >"$results/cpu.log" 2>&1
  for arm in A B; do
    dir=$base
    if [ "$arm" = B ]; then dir=$build; fi
    for ub in 512 1; do
      LD_LIBRARY_PATH="$sp/lib:$dir/bin" GGML_BACKEND_PATH="$dir/bin/libggml-flagos.so" \
        "$dir/bin/llama-perplexity" "${opts[@]}" -dev FlagOS:SpacemiT:0 -ngl 99 \
        -b 512 -ub "$ub" --kl-divergence-base "$results/cpu.bin" --kl-divergence \
        >"$results/$arm-ub$ub.log" 2>&1
    done
  done
)
```

#### 复现深度与单槽位服务

以下示例沿用上文的 `build` 和 `models` 绝对路径，使用测试指南中的干净环境。深度检查使用同一组二进制文件，给每个模型另建日志目录，避免覆盖原验收记录。

```bash
(
  set -eu
  export LD_LIBRARY_PATH="$sp/lib:$build/bin"
  unset -v GGML_BACKEND_PATH "${!GGML_FLAGOS_@}" "${!FLAGOS_SPACEMIT_@}" "${!LLAMA_ARG_@}"
  for model in Qwen3-4B-Q4_0 Qwen3-4B-Q4_K_M; do
    out=$(mktemp -d "$build/depth-XXXXXXXX")
    ln -s "$build/bin" "$out/bin"
    echo "$out"
    python3 ggml-flagos/providers/spacemit/tools/spacemit_check.py \
      --build-dir "$out" --model "$models/$model.gguf" --model-only \
      --skip-cache --skip-server --cpu-threads 8 --bench-gen 32 --depth
  done
)
```

检查 `logs-<模型名>` 中两端的 `bench-{provider,cpu}-depth.out`（`-p 0 -n 32 -d 0,1024,4096`）和 `bench-{provider,cpu}-depth-pp.out`（`-p 512 -n 0 -d 4096`）、对应的 `.err` 和 `summary.txt`。核对后端、负载、深度和速率，勿用同目录普通吞吐行代替深度行。

**单槽位实测命令。** [测试指南](../TESTING_cn.md#8-服务与恢复)中的 4B `--quick` 仅供快速检查。本次 4B 运行完整 `grid,decode`，不加 `--quick`。35B 只运行短请求。先核对脚本所在仓库的提示文件，避免文件缺失时回退到主仓库 README。逐个加载模型并监控可用内存。每次使用新目录，`--ime-build` 指向其中不存在的路径，跳过额外 IME 对照。

```bash
(
  set -eu
  echo 'c0b58d3d5b3c7cca46944c7e9c5f9324bf80ed22b0be13dfe4f5bc915cba8b83  llama.cpp/README.md' | sha256sum -c -
  export LD_LIBRARY_PATH="$sp/lib:$build/bin" NO_PROXY=127.0.0.1,localhost
  unset -v GGML_BACKEND_PATH "${!GGML_FLAGOS_@}" "${!FLAGOS_SPACEMIT_@}" "${!LLAMA_ARG_@}"
  ttft=ggml-flagos/providers/spacemit/tools/spacemit_ttft.py
  for model in Qwen3-4B-Q4_0 Qwen3-4B-Q4_K_M; do
    out=$(mktemp -d "$build/serve-XXXXXXXX")
    echo "$out"
    python3 "$ttft" --build-dir "$build" --model "$models/$model.gguf" \
      --out-dir "$out" --ime-build "$out/no-ime" --cases grid,decode --repeats 3 \
      --decode-depths 0,1024,4096 --decode-tail 4 --decode-tokens 128 --decode-repeats 3
  done
  for model in Qwen_Qwen3.6-35B-A3B-Q4_0 Qwen3.6-35B-A3B-UD-Q4_K_M; do
    out=$(mktemp -d "$build/serve-XXXXXXXX")
    echo "$out"
    LLAMA_ARG_LOAD_MODE=mmap LLAMA_ARG_LAZY_MODE=on LLAMA_ARG_FIT=off \
      python3 "$ttft" --build-dir "$build" --model "$models/$model.gguf" \
      --out-dir "$out" --ime-build "$out/no-ime" --cases decode --quick \
      --decode-depths 0 --decode-tail 4 --decode-tokens 32 --decode-repeats 2
  done
)
```

保留 `ttft.jsonl`、`summary.txt` 和各进程的 `server-*.log`。逐条核对 HTTP 状态、实际缓存与提示长度、生成数量及截断标记。分开记录放置进程的 `up_s` 和各请求计时。系统温度与可用内存、服务进程 `VmHWM` 需另行采样。

#### 复现补充功能检查

**插件路径和合成专家路由。** 两项均不加载 GGUF。确认 `before.out`、`after.out` 中有 K3，`bad.out` 中无 K3，`bad.err` 指出缺失文件，三份错误日志均显示 CPU 后端已加载。再检查三行算子输出的后端、`supported`、`nmse` 和 `max_abs_err`。

```bash
(
  set -eu
  bin="$build/bin"
  out=$(mktemp -d "$build/checks-XXXXXXXX")
  echo "$out"
  unset GGML_FLAGOS_PROVIDER_PATH GGML_FLAGOS_SPACEMIT_PROVIDER_PATH
  export LD_LIBRARY_PATH="$sp/lib:$bin" GGML_BACKEND_PATH="$bin/libggml-flagos.so"
  GGML_FLAGOS_PROVIDER_PATH="$bin/libflagos-provider-spacemit.so" \
    "$bin/llama-bench" --list-devices >"$out/before.out" 2>"$out/before.err"
  GGML_FLAGOS_PROVIDER_PATH="$bin/libflagos-provider-spacemit.so" \
    GGML_FLAGOS_SPACEMIT_PROVIDER_PATH="$out/absent.so" \
    "$bin/llama-bench" --list-devices >"$out/bad.out" 2>"$out/bad.err"
  "$bin/llama-bench" --list-devices >"$out/after.out" 2>"$out/after.err"
  cmake --build "$build" --target flagos-spacemit-op-bench
  FLAGOS_SPACEMIT_Q4_K_LAYOUT=native \
    "$bin/flagos-spacemit-op-bench" -b FlagOS:SpacemiT:0 --quick --suites mmid \
    --filter mmid_q4_K_ --warmup 1 --iters 1 --verify --jsonl "$out/mmid.jsonl"
)
```

**断开连接。** 先停掉其他模型服务。用相同的提示文件和 8704 token 单槽位配置运行。检查 `ttft.jsonl` 的 `cancelled`、`followup` 记录及 `server-cancel.log` 的预填充计时和槽位释放顺序。若首条数据已先到，则该次未覆盖预期断开场景。

```bash
(
  set -eu
  echo 'c0b58d3d5b3c7cca46944c7e9c5f9324bf80ed22b0be13dfe4f5bc915cba8b83  llama.cpp/README.md' | sha256sum -c -
  out=$(mktemp -d "$build/cancel-XXXXXXXX")
  echo "$out"
  export LD_LIBRARY_PATH="$sp/lib:$build/bin" NO_PROXY=127.0.0.1,localhost
  python3 ggml-flagos/providers/spacemit/tools/spacemit_ttft.py \
    --build-dir "$build" --model "$models/Qwen3-4B-Q4_0.gguf" \
    --out-dir "$out" --ime-build "$out/no-ime" --cases cancel --quick
)
```

**超限恢复和中英文流式对话。** 这两项共用一个 2048 token 的 4B Q4_0 服务。完整启动命令、请求内容和协议检查见[测试指南中的服务端与客户端](../TESTING_cn.md#超限恢复与中英文流式对话)。本次两轮流式对话均以 `stop` 结束。

## K3 历史单路服务

[`ggml-flagos/providers/spacemit/tools/spacemit_ttft.py`](../ggml-flagos/providers/spacemit/tools/spacemit_ttft.py)
面向单流本地服务（`-t 8 -np 1 -c 8704 --cache-ram 0`）验证 `llama-server` 全层 offload、
冷/缓存前缀 TTFT（`grid`）与单流 decode 延迟/吞吐（`decode`，`tail = 4`、`n_predict = 128`、
`cache_prompt = True`、`ignore_eos = True`，输出 `TTFT`、`TPOT`、汇总 `ITL p50/p95/p99`、
`E2E`、`client/server t/s` 与 SoC 峰值温度），以及第二轮复用（`second`）、并排对照（`alongside`）、长对话（`chat`）、中断恢复（`cancel` /
`restart`）与长程生成（`tg512`）。支持 `--out-dir DIR` 指定独立日志目录以免覆盖既有记录：

```bash
python3 ggml-flagos/providers/spacemit/tools/spacemit_ttft.py \
  --build-dir build-spacemit \
  --out-dir "$(mktemp -d build-spacemit/logs-serve-XXXXXXXX)" \
  --model /path/to/model.gguf \
  --cases grid,decode \
  --repeats 3 --decode-repeats 3
```

**历史服务实测记录（SpacemiT K3，`FlagOS:SpacemiT:0`，插件 ABI v4，`Linux 6.18.3-generic riscv64`，GNU `15.2.0`，100% 全层 offload，`graph splits = 1`，`repeats = 3`）：**
- `Q4_0` 两行：`2026-12-18`，`llama.cpp` `b13186` / `d3178706c`（`ggml-flagos` `0ba8905`）；同版本 `spacemit_check.py --fast-ppl` 在 `Qwen3-4B-Q4_0` 上 `66/66` 全部通过（Qwen4 合入前的 `28`-op 契约基线：`47` 项 quick + `19` 项 model-only；`-fa on/auto` PPL `10.1825` vs CPU `10.2226` = `-0.39%`，Mean KLD `0.001381 ± 0.000116`，`llama-bench` `pp128 = 257.52 t/s` vs CPU `21.00 t/s` = `12.26x`，`tg128 = 11.65 t/s` vs CPU `5.12 t/s` = `2.27x`，峰值 SoC `61.0 °C`）。
- `Qwen3.6-35B-A3B-UD-Q4_K_M`：`2026-12-16`–`17` `llama-server` 测于 `b13186`（`Q5_K` `nrow_block_q5_1<32>` + `i8i5` `m1`/`m4`）。`2026-12-18` 在引入无损 3-D `q4_k_native_32x256` 与 chunk-32 IME2 `GATED_DELTA_NET` 后，`spacemit_check.py --fast-ppl` 实测 `11/11` PASS：`pp128 = 70.20 t/s`（CPU `11.38 t/s`，`6.17x`）、`tg32 = 8.44 t/s`（CPU `3.66 t/s`，`2.31x`）、PPL `5.8926` vs CPU `5.8686`（`+0.41%`）、Mean KLD `0.011702 ± 0.000975`（较旧版 `q4_k_q41` 的 `0.024311` 降低 `2.08x`）；同批次 `Qwen3-0.6B-Q4_0` `19/19`、`Qwen3-4B-Q4_0` `19/19`、`Qwen3.6-35B-A3B-Q4_0` `11/11`（`pp128 111.40` / `tg32 10.66 t/s`，KLD `0.006523`）均为云端 K3 结果。`Qwen4-35B-A3B` `Q4_0` / `Q4_K_M`（各 `11/11`）来自另一台 32 GB 实体 K3（`83e735e`）。详见 [`docs/spacemit-qwen4-results.md`](spacemit-qwen4-results.md)。
上述三组服务测试均通过 `grid` `239/239` 与 `decode` `9/9` 检查（`cache_n` / `prompt_n` 全部精确命中）。`pp` 速率按 `grid`（`d = 0`）服务端 `prompt_ms p50` 折算（`tail / prompt_s`）；`tg128` 与单步延迟取自 `decode`。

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

## 开发者参考：K3 后端对比方法

[本地 H2H 工具](../ggml-flagos/providers/spacemit/tools/spacemit_head2head.py)供开发者在同一块 K3 上按需对比 `FlagOS:SpacemiT:0` 与 `spacemit-com/llama.cpp@mtmd-backend` 的 `SPACEMIT0`。这项对比独立于 CI 和发布验收。上文的 CPU 增幅以同板原版 `llama.cpp` 为基准。运行时请记录双方的版本、编译选项、线程数和输入文件，保持工作负载一致。

- **`flagos-spacemit-op-bench`**（`spacemit_op_bench.cpp`，仅依赖公开 `ggml.h` /
  `ggml-backend.h` API）：冷 DRAM 权重环（默认 `--cold-mb 32`）逐算子微基准，覆盖
  `mm`、`mmid`、`fa`、`gdn`、`elem`、`repack` 六个子套件。两端从同一份微基准源码分别编译。
  `mmid` 包含 `Q4_K` 专家及均匀、聚集和偏斜路由下的投影用例。
  直接运行时，`--verify` 尝试将前五个子套件的输出与 CPU 参考结果比较。`mm` 和 `mmid` 仅复测权重环的第 0 个槽位。
  `repack` 只测权重写入耗时，不做输出校验。
- **`spacemit_head2head.py`** 可克隆并编译 `mtmd-backend`
  （`--setup-mtmd`，默认标签 `v0.2.6`）。脚本为该后端设置 `GGML_SPACEMIT_BACKEND=1`，默认 `GGML_SPACEMIT_WORKERS=8`。两端在独立进程中交替运行，配置 TCM 工具后可清理并检查 TCM。输出包括
  `report.md`、`results.jsonl`、`metadata.json` 与 `raw/` 日志。
  `ops` 默认只计时。第二个示例增加 `--verify-ops`，脚本仅在 `ops` 首轮（`round=0`）向两端传入 `--verify`，后续轮次只计时。
  `--baseline-cpu` 选择 CPU 作为对比后端，不会开启逐算子校验。`accuracy` 独立检查模型的 PPL 和 KLD。

两个示例均使用构建 FlagOS 时的 SPERT 目录。请先按[环境准备](../TESTING_cn.md#2-环境准备)设置 `sp`。

**首次在 K3 上运行（含从零编译 `mtmd-backend`，示例指定 `Qwen3-4B-Q4_0`）**

```bash
cmake --build build-spacemit -j --target flagos-spacemit-op-bench
python3 ggml-flagos/providers/spacemit/tools/spacemit_head2head.py \
  --flagos-build build-spacemit \
  --setup-mtmd ~/spacemit-llama-mtmd \
  --mtmd-ref v0.2.6 \
  --spert-dir "$sp" \
  --tcm-dir /path/to/tcm-tools \
  --models ~/models/Qwen3-4B-Q4_0.gguf \
  --ppl-text ~/ppl.txt \
  --suites ops,e2e,ttft,accuracy \
  --rounds 5
```

**复用已有构建并校验第一轮算子输出。** 可加 `--quick` 做快速检查。默认 `--op-suites` 为 `mm,fa,elem,repack`，完整矩阵用 `--op-suites mm,mmid,fa,gdn,elem,repack`。如需测量 `test-backend-ops`，可在 `--suites` 中加入 `tbo-perf`。

```bash
python3 ggml-flagos/providers/spacemit/tools/spacemit_head2head.py \
  --flagos-build build-spacemit \
  --mtmd-build ~/spacemit-llama-mtmd/build \
  --mtmd-src ~/spacemit-llama-mtmd \
  --spert-dir "$sp" \
  --models ~/models/Qwen3-4B-Q4_0.gguf \
  --ppl-text ~/ppl.txt \
  --suites ops,e2e,ttft,accuracy --verify-ops \
  --rounds 5
```

**核对本地报告**（`h2h-reports/head2head-<timestamp>/report.md`）

- **逐算子校验。** 按后端、用例和轮次核对 `results.jsonl`。若 CPU 参考不可用，或 `nmse`、`max_abs_err` 任一缺失、为 `null` 或非有限值，
  请将对应计时标为“未经 CPU 校验”，切勿将空值当作零误差。两个误差值均有限时，仍需按算子要求判定是否通过。
  汇总耗时可能包含未经校验的记录。`supported=true` 只表示支持该用例，进程正常退出也不代表数值校验通过。
- **配对条件。** 核对形状、量化格式、后端、轮次和重复次数。仅一端支持的用例单列，缺失样本应注明原因。
- **精度对齐（`accuracy`）：** 两个后端共用同一份单线程 CPU `kld-base.bin` 基线，并排展示
  PPL 相对 CPU 偏差（Δ%）与 512-token / `-ub 1` KL 散度均值。
- **主机模拟自测（无 K3 硬件）：** 可在带 `FLAGOS_SPACEMIT_HOST_TEST_DEVICE=ON` 的 host 构建上
  加 `--baseline-cpu --suites ops --quick --rounds 2` 验证整条采集与报告链路。

## 算子和模型覆盖记录

### 主机模拟和执行器

在 GitHub 托管的 `ubuntu-latest` 与 `macos-latest` 上运行，两个 provider 都配置为
host 测试设备（`FLAGOS_SPACEMIT_HOST_TEST_DEVICE`、`FLAGOS_ILUVATAR_HOST_TEST_DEVICE`）
——即 SpacemiT host K3 模拟器（默认多线程并发模拟 8 个 tile，支持 barrier 同步；设 `FLAGOS_SPACEMIT_TEST_THREADS=0` 可在兼容测试中切换为串行执行）与 Iluvatar mock CoreX 驱动，无需任何硬件。

| 检查 | 内容 |
| --- | --- |
| `flagos-check-core` | 共享后端、设备内存访问、计划缓存、诊断及环境变量优先级 |
| `flagos-check-provider` | provider ABI 契约检查 |
| `flagos-check-registry` | 设备枚举与选择 |
| `flagos-check-target` | target 能力描述符 |
| `flagos-check-spacemit-exec-host` | Linux 和 macOS。验证多线程执行器在同步前后发生错误时协同退出、后续任务可复用执行器，以及串行模式下的配对等待检查 |
| `flagos-check-spacemit-exec-spert` | Linux 和 macOS。使用测试专用 `mock_spert/spert.hpp`，覆盖协同退出、TCM 地址变化和容量缩减、同步失败及超额核数授权的释放 |
| `flagos-check-spacemit --expect-device`（仅 Linux） | 模拟 K3 上的算子、调度、回退及数值检查。部分 `SSM_CONV` 和 `DIV` 用例要求逐位一致，macOS ARM NEON 可能相差 1 ULP |
| `flagos-check-iluvatar --expect-device` | Iluvatar provider 检查（两个系统） |
| `test-backend-ops test -o ADD` | 两个系统均对每个模拟设备运行 `ADD` 冒烟测试 |
| 原版 `llama.cpp` 动态加载 | 通过 `GGML_BACKEND_PATH` 加载后端，用 `llama-bench --list-devices` 检查设备枚举 |

两个执行器测试均由 `flagos-checks` 构建，CTest 超时各为 30 秒。启用两个模拟设备并找到 Python 3 时，在 `build-host` 目录下执行 `ctest -L flagos` 可运行 9 项检查，含 `flagos-check-spacemit-tool`（9 个 Python 单元测试）。Host CI 逐项运行可执行文件，未调用这组 Python 测试。

**K3 算子回归覆盖**（`flagos-check-spacemit`）

- 稠密 `Q8_0` 覆盖八行分块、尾部、单步预填充以及 TCM 不足时的串行和多线程回退。MoE 检查门控与上投影的激活复用条件，并将原生 `Q4_K` 的八行和两行结果与四行、单行分块逐位比较。
- 对 256 项降序 `ARGSORT`，检查索引是否构成完整排列并与 CPU 逐项相同。覆盖同分、正负零、无穷值、NaN、串行回退，以及两处同步点分别失败的情形。
- `FLASH_ATTN_EXT` 检查 `D=128`、32 个查询头和 8 个 KV 头在 63 / 64 行处的选择、工作区大小，以及其他头数、多流、解码和 `D=256` 路径。

### K3 验收计数

[自动测试范围](../TESTING_cn.md#9-ci-覆盖)与本次手动实测的模型选择和生成长度不同。以下计数用于解读 `b13186` 日志。以往排期估算为主机与 K3 快速 CI 各约 25 分钟，深度验收 0.6B 约 1 小时、4B 约 2 小时。这些时间仅供排期参考。

使用 `--model-only` 时，以下计数假定提供语料、开启缓存与服务检查，并使用默认的吞吐项目。单次 `--quick` 为 **59 项**（`9 项` 工具/ABI + `49 项` 算子矩阵 + `1 项` 单元测试 bench），单模型 `--model-only`（`--fast-ppl`，未启用 `--perf-baseline`）为 **19 项**（完整 PPL 模式为 **20 项**），完整合一运行共 **78 项**（`--fast-ppl`）/ **79 项**（完整 PPL）。

**工具 / ABI（9 项）：** `flagos-check-provider`、`-registry`、`-target`、
`-spacemit`（含参考内核与 `FLAGOS_SPACEMIT_DISABLE=1`、插件加载器检查）、`list-devices`、
`test-backend-ops support`（`flagos-check-core` 由 `ci.yml` 中独立的 `Core checks` 步骤运行）——设备声称的算子集合必须与 **40 个 op** 的契约精确一致：
`b13186` host 模拟器构建为 **6,479** 个 op case 被声称（另有 19,572 个未列入契约的 op case 正确地未被声称）。

**算子矩阵（48 + 1 项）：** `test-backend-ops` 的 **40 个 op + 5 个多算子图**（`GRAPHS`：`TOPK_MOE`、`RMS_NORM_MUL_ROPE`、`RMS_NORM_MUL_ADD`、`ROPE_SET_ROWS`、`ADD_RMS_NORM`）与 3 组精度提示用例（`MUL_MAT_PREC_SRC1_BF16` / `MUL_MAT_PREC_SRC1_BF16_SRC0` / `MUL_MAT_PREC_SRC1_F32`）在 provider 上全量跑一遍；`GGML_FLAGOS_KERNEL_VARIANTS=0` 参考内核默认跑其中 47 组（默认跳过 2,381 用例的 `FLASH_ATTN_EXT` 标量参考扫描，避免单 op 触及 1,800 s 超时，其单元参考路径由 `flagos-check-spacemit` 参考模式与 Linux Host CI 覆盖；传 `--all-ref-ops` 可强制全跑，传 `--skip-ref-ops` 可跳过参考扫描）。下表保留 `b13186` K3 真机逐 op / 多算子图 `test` 的历史实测通过数（表中以 `（图）` 标出 5 个多算子 `GRAPHS`；`MUL_MAT` / `MUL_MAT_ID` 另含 `Q5_K` 及 3 组 `MUL_MAT_PREC_SRC1_*` 用例）：

| op / 多算子图 | case 数 | op / 多算子图 | case 数 | op / 多算子图 | case 数 |
| --- | --- | --- | --- | --- | --- |
| FLASH_ATTN_EXT | 2381 | TOPK_MOE（图） | 672 | MUL_MAT (host含Q5_K: 598) | 583+ |
| TOP_K | 534 | ROPE | 524 | MUL_MAT_ID (host含Q5_K: 455) | 452+ |
| RMS_NORM_MUL_ROPE（图） | 357 | LIGHTNING_INDEXER | 288 | SET_ROWS / GET_ROWS | 219 / 99 |
| ARGSORT | 101 | GATED_DELTA_NET | 98 | CONT / CPY | 91 / 73 |
| SSM_CONV | 75 | RMS_NORM_MUL_ADD（图） | 71 | RMS_NORM | 61 |
| ADD / MUL | 58 / 48 | ggml_internal_top_k_rows | 57 | ROPE_SET_ROWS（图） | 51 |
| DIV | 47 | TOP_K_MASK / PAD | 38 / 37 | CONCAT / SOFT_MAX | 29 / 29 |
| ADD_RMS_NORM（图） | 25 | L2_NORM | 21 | REPEAT / DSV4_HC_PRE | 18 / 18 |
| DSV4_HC_POST | 16 | SUM_ROWS | 15 | CONV_2D_DW / MUL_MAT_HADAMARD | 13 / 13 |
| SWIGLU | 12 | FILL | 10 | SIGMOID / SOFTPLUS | 8 / 8 |
| SILU / ABS / SGN | 7 / 7 / 7 | SQRT / CLAMP | 3 / 3 | SCALE / DUP | 2 / 2 |

**单元测试 bench（1 项）：** `bench(bdir, logs)` 对 `flagos-check-spacemit --bench` 运行内核微基准并记录吞吐日志。

**模型端到端。** 后端和 CPU 分别运行 `llama-completion -c 4096`。检查全层卸载、模型和 KV 放置、`-fa auto` 下的注意力放置及每个 token 的图分片数，记录贪心生成速度。缓存检查覆盖 Q8_0 KV 与上下文移动。四槽位 `llama-server` 另测统一 KV 缓存、提示复用、`--cache-reuse` KV 平移和短追问一致性。服务端贪心回复与后端 `model-enabled` 的输出比较。

通过条件见测试指南中的[精度](../TESTING_cn.md#6-数值精度)与[性能](../TESTING_cn.md#7-性能)。使用 `--cpu-ppl-cache DIR` 时，脚本可复用 CPU 对照和 `kld-base.bin`。默认 `--ppl-tol 0.05 --ppl-warn 0.02 --kld-limit 0.05 --perf-floor 0.95`。SoC 温度超过 75°C 时告警。

**模型文件支持：** 除纯 `Q4_0`（如 `Qwen3-0.6B-Q4_0`、`Qwen3-4B-Q4_0`、`Qwen3.6-35B-A3B-Q4_0`、`Qwen4-35B-A3B-Q4_0`）、`Q5_0`、`Q6_K`（大词表 / LM-head 走无损 `q6_compact` 紧凑布局）、`Q8_0` 与无损 `BF16`（`bf16_32x8` IME2，静态缩放）外，现已支持 **`Q4_K`**（3-D MoE `MUL_MAT_ID` 默认在加载时将权重无损重排为 `q4_k_native_32x256`（每块 4736 B），可通过 `FLAGOS_SPACEMIT_Q4_K_LAYOUT=native|q41` 切换；2-D 稠密 `MUL_MAT` 沿用 608B `Q41Block<32, 32, 2>` 与 `FLAGOS_SPACEMIT_DENSE_Q4_K=f16|f16:<rows>|int8|off`）与 **`Q5_K`**（736B `nrow_block_q5_1<32>` 布局与 `i8i5` `m1`/`m4` 内核），因此 `Q4_K_M` / `UD-Q4_K_M` 与 32 GB 板卡上的 `Qwen4-35B-A3B`（配合 `--lazy-mmap` 及可选 `--cooldown-s` / `--cooldown-temp`）均可全量 offload。
