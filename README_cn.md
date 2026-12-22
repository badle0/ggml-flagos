<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0"></a>
  <a href="https://github.com/ggml-org/llama.cpp/releases/tag/b13186"><img src="https://img.shields.io/badge/llama.cpp-b13186-4B5563" alt="llama.cpp b13186"></a>
  <a href="#当前支持范围"><img src="https://img.shields.io/badge/providers-SpacemiT%20K3%20%7C%20Iluvatar%20BI--V150-0E7490" alt="Providers: SpacemiT K3 | Iluvatar BI-V150"></a>
  <a href="https://github.com/flagos-ai"><img src="https://img.shields.io/badge/ecosystem-FlagOS-1F2937" alt="FlagOS Ecosystem"></a>
</p>

<h1 align="center">ggml-flagos</h1>

<p align="center"><a href="README.md">English</a> · <b>简体中文</b></p>

<p align="center"><b>面向未修改原版 <a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a> 的树外（out-of-tree）<a href="https://github.com/flagos-ai">FlagOS</a> ggml 后端 —— 共享 L0 运行时核心，<code>dlopen</code> 隔离各厂商插件。</b></p>

`ggml-flagos` 基于未修改的上游 `llama.cpp`（固定在发布标签 `b13186`），构建单一动态加载的 ggml 后端（`libggml-flagos.so`）及按硬件厂商隔离的 provider 插件（`libflagos-provider-<vendor>.{so,dylib}`）。原版 `llama.cpp` 可执行程序（`llama-bench`、`llama-completion`、`llama-perplexity`、`llama-server`、`test-backend-ops`）只需通过 `GGML_BACKEND_PATH` 即可在运行时加载，无需对 `llama.cpp` 打任何补丁。

核心架构契约是**插件边界**：`libggml-flagos.so` 不链接任何厂商 SDK。所有硬件运行时、驱动与 AOT 算子包均严格隔离在纯 C11 `dlopen` 插件 ABI 之后，新增 FlagOS 硬件支持时无需改动 `llama.cpp`，也不会将共享核心耦合到厂商工具链。

> **FlagOS 2.3 的真机测试仅覆盖云端 SpacemiT K3。** 本版保留面向 BI-V150 的 Iluvatar CoreX 插件，仍在开发中（WIP）。
> 本轮仅用主机模拟驱动验证 CoreX 集成，未在 BI-V150 真机上测试。下文的 BI-V150 数据来自历史实测。

- [为什么选择 ggml-flagos](#为什么选择-ggml-flagos)
- [快速体验](#快速体验) · [SpacemiT K3](#spacemit-k3-riscv64) · [Iluvatar BI-V150](#iluvatar-bi-v150-ivcore11)
- [当前支持范围](#当前支持范围) · [运行时配置](#运行时配置)
- [测试指南](TESTING_cn.md) · [验收脚本](#验收脚本) · [安装](#安装)
- [仓库结构](#仓库结构) · [社区与许可证](#社区)

---

## 为什么选择 ggml-flagos

| | |
| --- | --- |
| **原版 `llama.cpp` 即插即用** | 基于未修改的 `llama.cpp`（`b13186`）树外构建，通过 `GGML_BACKEND_PATH` 加载进原版二进制，无需维护 fork 运行时或自定义模型加载器。 |
| **核心零厂商 SDK 依赖** | `libggml-flagos.so` 仅包含 FlagOS 注册表、共享 L0 后端/计划缓存/诊断/加载层及轻量级厂商适配层；厂商库（`libspert`、CoreX `libcuda`）只链接进同级 `dlopen` 插件。 |
| **原生指令与 FlagGems AOT 双路线** | **SpacemiT K3** 通过 `spine-runtime` 在 A100 AI 核上执行 RVV 1.0 + IME2 算子，插件 ABI v4 默认每个图分片调度一次。**Iluvatar BI-V150** 调度 [FlagGems](https://github.com/flagos-ai/FlagGems)（`_iluvatar`）、可选的 `FlagGems-vllm` 及本地 Triton 算子，经 [FlagTree](https://github.com/flagos-ai/FlagTree) `triton.compile(ASTSource)` 离线编译与自动调优生成 `.cubin` 算子包，并结合 CoreX Graph 捕获执行。 |
| **无硬件即可在主机侧完整测试** | 两个 provider 均内置主机测试设备 —— 多 tile K3 模拟器与插件下层 `PROT_NONE` mock CoreX 驱动（可即时捕获对设备内存的非法主机解引用），任意 Linux 或 macOS 均可运行核心、加载器与算子调度测试。 |
| **可复现的真机验收套件** | 各 provider 自带零外部依赖（Python 标准库）的验收脚本（`spacemit_check.py`、`spacemit_ttft.py`、`iluvatar_check.py`），覆盖算子检查、相对 CPU 的困惑度与 KLD 对比、多槽位 `llama-server` 响应检查及吞吐评测。 |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-cn-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-cn-light.svg">
    <img alt="ggml-flagos 系统架构：原版 llama.cpp、共享 L0 核心、纯 C11 dlopen 插件边界与隔离厂商插件" src="docs/assets/architecture-cn-light.svg" width="100%">
  </picture>
</p>

关于 L0 核心的工程不变量（设备内存零主机解引用、内存能力标志、张量视图寻址、同步语义与析构顺序），请参阅 [`ggml-flagos/core/README.md`](ggml-flagos/core/README.md)。

---

## 快速体验

无需加速卡硬件。可在任意 Linux 或 macOS 主机上以模拟测试设备模式编译两个 provider、运行单元测试，并通过原版 `llama.cpp` 工具验证加载：

```bash
git clone --recurse-submodules https://github.com/flagos-ai/ggml-flagos.git
cd ggml-flagos

cmake -S . -B build-host -DCMAKE_BUILD_TYPE=Release \
  -DGGML_FLAGOS_SPACEMIT=ON  -DFLAGOS_SPACEMIT_HOST_TEST_DEVICE=ON \
  -DGGML_FLAGOS_ILUVATAR=ON  -DFLAGOS_ILUVATAR_HOST_TEST_DEVICE=ON
cmake --build build-host -j --target \
  ggml-flagos flagos-checks test-backend-ops llama-bench
```

> 在 macOS 上，可追加 `-DGGML_METAL=OFF -DGGML_BLAS=OFF` 以单独隔离测试模拟的 FlagOS 设备。如需复用本地已有的 `b13186` 版本 `llama.cpp` 目录而非子模块，请传入 `-DFLAGOS_LLAMA_CPP_DIR=/path/to/llama.cpp`。

通过 CTest 运行核心、provider 及 SpacemiT 执行器测试（主机与模拟 SPERT）。

```bash
(cd build-host && ctest -L flagos --no-tests=error --output-on-failure)
```

通过 `GGML_BACKEND_PATH` 将 `libggml-flagos.so` 加载进原版 `llama.cpp`（后端会自动在同目录下查找 `libflagos-provider-*.{so,dylib}` 插件）：

```bash
GGML_BACKEND_PATH="$PWD/build-host/bin/libggml-flagos.so" \
  ./build-host/bin/llama-bench --list-devices

GGML_BACKEND_PATH="$PWD/build-host/bin/libggml-flagos.so" \
  ./build-host/bin/test-backend-ops test -b FlagOS:SpacemiT:0 -o ADD
```

---

## 真机编译与运行

### SpacemiT K3 (`riscv64`)

**环境要求：**
- 支持 SpacemiT IME2 指令集的 GCC >= 15（`-march=rv64gcv_zfh_zvfh_zba_zicbop_xsmtvdotii`）
- FlagOS 2.3 使用 [SpacemiT spine-runtime 0.7.2](https://github.com/spacemit-com/spine-runtime/releases/tag/0.7.2)（`libspert`），历史测试也使用过 `0.6.3`。
  以下示例假设已将 Linux riscv64 SDK 解压到 `$HOME`。如已在系统中安装，请将 `FLAGOS_SPACEMIT_SPERT_DIR` 改为安装目录（如 `/usr/local`）。详见 [SDK 下载与校验](TESTING_cn.md#2-环境准备)。
- 请勿在同一次构建中同时开启 `GGML_FLAGOS_SPACEMIT=ON` 与 `GGML_CPU_RISCV64_SPACEMIT=ON`（两者均会占用 K3 的 TCM 资源）

**编译：**

```bash
cmake -S . -B build-spacemit -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_FLAGOS_SPACEMIT=ON -DGGML_FLAGOS_ILUVATAR=OFF \
  -DFLAGOS_SPACEMIT_SPERT_DIR="$HOME/spine-runtime.riscv64.0.7.2"
cmake --build build-spacemit --target \
  ggml-flagos flagos-provider-spacemit \
  flagos-checks \
  test-backend-ops llama-bench llama-completion llama-perplexity llama-server
```

**运行：**

```bash
GGML_BACKEND_PATH="$PWD/build-spacemit/bin/libggml-flagos.so" \
  ./build-spacemit/bin/llama-bench --list-devices

GGML_BACKEND_PATH="$PWD/build-spacemit/bin/libggml-flagos.so" \
  ./build-spacemit/bin/test-backend-ops test -b FlagOS:SpacemiT:0

GGML_BACKEND_PATH="$PWD/build-spacemit/bin/libggml-flagos.so" \
  ./build-spacemit/bin/llama-completion -m /path/to/model.gguf -ngl 999 -p "Hello" -n 64
```

**K3 如何执行计算图**

SpacemiT 适配层逐个检查算子，为融合规划建立张量引用索引。ABI v4 插件默认每个图分片调度一次。执行器校验 tile 数量，同步后重新获取各工作线程的片上暂存区（TCM），内核失败时所有 tile 协同退出。

- **稠密预填充。** 对符合条件的 `Q8_0` 布局，插件根据 TCM 容量选择计算分块和权重面板的大小，在同一步内完成激活打包和八行 IME2 计算。其他形状沿用原有路径。
- **混合专家。** 相邻且兼容的门控与上投影可复用打包后的激活。K3 默认在加载时将三维 `Q4_K` 专家权重无损重排为 `q4_k_native_32x256`。原生内核可一次处理八行激活，剩余行可两两合算，无需重新量化权重。
- **路由与注意力。** 单行 256 个分数的降序 `ARGSORT` 可由八个 tile 并行执行。出现相等值或 NaN 时回退到标量排序。单流 `D=128` Flash Attention 预填充在查询头为 32、KV 头为 8、查询行数至少为 64 时可共享预打包的 K/V。单 token 解码和 `D=256` 沿用原有路径。

**FlagOS 2.3 云端 K3 实测 · 2026-12-22**

`5e89a45` 搭配 SPERT 0.7.2 和 `llama.cpp b13186`，快速套件通过 59/59 项检查。四个模型的选定检查另计，共通过 60/60 项。两种 4B 量化均检查了缓存和四槽位功能，未测并发性能。最初的模型验收对两种 35B 量化均跳过缓存和服务检查。下列单槽位服务实测另计。

**相对同板原版 CPU 的吞吐提升。** `llama-bench` 使用 8 个线程，开启 Flash Attention，初始上下文为空，每项重复 3 次，微批量为 128。PP128 处理 128 个提示 token，TG32 单独测量生成 32 个 token 的速度。两端在 4B 上都使用 `-lm none`，在 35B 上都使用按需映射加载。

| GGUF 模型 | PP128 相对 CPU | TG32 相对 CPU |
| --- | ---: | ---: |
| `Qwen3-4B-Q4_0` | +1,133.83% | +119.62% |
| `Qwen3-4B-Q4_K_M` | +1,174.34% | +114.65% |
| `Qwen3.6-35B-A3B-UD-Q4_K_M` | +674.46% | +119.13% |
| `Qwen_Qwen3.6-35B-A3B-Q4_0` | +599.50% | +143.02% |

**[4B 在不同起始深度下相对 CPU 的吞吐提升](docs/spacemit-k3-benchmarks.md#4b-深度对比)。** 单独运行 `spacemit_check.py --depth`，两种量化各通过 6/6 项检查。微批量为 512，每端每项仅测 1 次。深度 d 以 token 计。深度增加时两端生成均变慢，CPU 降幅更大。

| 4B 量化 | TG32 d0 | TG32 d1024 | TG32 d4096 | PP512 d4096 |
| --- | ---: | ---: | ---: | ---: |
| Q4_0 | +113.78% | +123.48% | +438.45% | +693.87% |
| Q4_K_M | +115.89% | +116.63% | +411.46% | +749.61% |

**4B `Q4_K_M` 精度。** 四分块验收中，强制开启和自动选择 Flash Attention 各触发一次 PPL 告警（相对 CPU 均为 +2.82%）。批量平均 KLD 为 0.040083。两项均在 +5% 和 0.05 的限值内。快速模式跳过单 token KLD。

另一次八分块对照测试覆盖 512 和 1 两种微批量。微批量为 512 时，`5e89a45` 的 PPL 相对 CPU 最终值（10.4350）为 +1.62%，相对 KL 工具重建的参考值（10.242750）为 +3.53%。验收脚本使用前者作为分母。

**相对 FlagOS `afcde02` 的吞吐变化。** 九项 `llama-bench` 对比覆盖四种模型配置，均使用按需映射加载，初始深度为零。4B `Q4_0` 的 PP512 提升 8.41%，`Q4_K_M` 的 PP128 提升 17.29%。两者的 TG32 基本持平（分别为 +0.27% 和 −0.08%）。35B `UD-Q4_K_M` 和 `Q4_0` 的 PP128 分别提升 26.07% 和 11.23%。

**进程耗时。** 在独立的 35B `Q4_0` 测试中，扣除 PP128 计时样本后的进程耗时在 `afcde02` 上平均为 49.7 秒，在 `5e89a45` 上为 57.9 秒，原因尚未确定。详见[实测数据与复现命令](docs/spacemit-k3-benchmarks.md#flagos-23-云端-k3-实测)。

**[单槽位 HTTP 服务](docs/spacemit-k3-benchmarks.md#单槽位服务实测) · `5e89a45` 绝对值。** 两种 4B 量化均完成全量提示网格。表中为 3 次测量的中位数。输入 512 个新 token 时，按服务端提示耗时折算吞吐，客户端记录首条数据延迟（TTFT）。解码时在各缓存深度上新增 4 个 token，生成 128 个 token。

| 4B 量化 | 服务端 PP512（token/s） | 客户端 TTFT（ms） | 客户端解码 d0 / d1024 / d4096（token/s） |
| --- | ---: | ---: | ---: |
| Q4_0 | 281.64 | 1819.43 | 11.68 / 10.01 / 7.91 |
| Q4_K_M | 242.78 | 2110.51 | 10.03 / 8.77 / 7.12 |

缓存 4096 个 token、新增 110 个 token 时，Q4_0 和 Q4_K_M 的首条数据延迟中位数分别为 1304.34 和 1422.77 ms，均超过工具的 1 秒参考目标。

每种 35B 量化仅测 [2 次短请求](docs/spacemit-k3-benchmarks.md#35b-短请求)（d0，新增 4 个 token，生成 32 个），未做提示长度扫描，也未测并发吞吐。另有[五项功能检查](docs/spacemit-k3-benchmarks.md#补充功能检查)，均不计入模型验收。

**K3 相对原版 `llama.cpp` CPU（`-t 8`）的历史吞吐提升**

以下 `b13186` 数据来自 `eef0d2c` 的 `spacemit_check.py --depth` 实测（`FlagOS:SpacemiT:0`，ABI v4，全层卸载，单个图分片）。吞吐提升按同板 CPU 的 `llama-bench` 结果计算。`d` 表示初始上下文的 token 数，末列为困惑度变化。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/spacemit-k3-perf-cn-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/spacemit-k3-perf-cn-light.svg">
    <img alt="SpacemiT K3 相对原版 llama.cpp CPU 模式（-t 8）的吞吐提升百分比" src="docs/assets/spacemit-k3-perf-cn-light.svg" width="100%">
  </picture>
</p>

| 模型 | `pp128 @ d0` | `pp512 @ d4096` | `tg128 @ d0` | `tg32 @ d1024` | `tg32 @ d4096` | PPL 相对 CPU 偏差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-0.6B-Q4_0` | **+715%** | **+294%** | **+113%** | **+89%** | **+378%** | `-0.06%` |
| `Qwen3-4B-Q4_0` | **+1,111%** | **+477%** | **+123%** | **+126%** | **+454%** | `-0.39%` |
| `Qwen3-4B-Q4_K_M` | **+996%** | **+494%** | **+105%** | **+120%** | **+405%** | `+2.94%` |

**K3 `llama-server` 历史服务实测（`c = 1`，`FlagOS:SpacemiT:0`）**

`b13186` 实测使用 `spacemit_ttft.py` 和 `-t 8 -np 1 -c 8704 --cache-ram 0`，全层卸载，单个图分片，重复三次（`grid` 239/239，`decode` 9/9）。两组 `Q4_0` 测于 2026-12-18（`0ba8905`）。`UD-Q4_K_M` 测于 2026-12-16 至 17 日，早于原生三维 `Q4_K` 和分块长度为 32 的 Gated DeltaNet。预填充速率按深度为零时服务端 `prompt_ms` 的中位数折算。解码使用 4 个尾部 token，生成 128 个 token，启用提示词缓存和 `ignore_eos`。详见[分深度实测数据](docs/spacemit-k3-benchmarks.md#k3-历史单路服务)。

| 模型 | `llama.cpp` | `pp128` | `pp512` | `pp2048` | `pp4095` | `tg128 (d0)` | `tg128 @ d1024` | `tg128 @ d4096` | KV Buffer | 峰值 SoC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B-Q4_0` | `b13186` | **253.1 t/s** | **268.1 t/s** | **176.7 t/s** | **119.4 t/s** | **11.52 t/s** | **9.89 t/s** | **7.82 t/s** | `1,224.0 MiB` | `60.0 °C` |
| `Qwen3.6-35B-A3B-Q4_0` | `b13186` | **87.1 t/s** | **120.2 t/s** | **121.6 t/s** | **117.9 t/s** | **10.59 t/s** | **10.42 t/s** | **10.09 t/s** | `170.0 MiB` | `58.0 °C` |
| `Qwen3.6-35B-A3B-UD-Q4_K_M` | `b13186` | **59.2 t/s** | **73.1 t/s** | **74.1 t/s** | **72.8 t/s** | **8.45 t/s** | **8.37 t/s** | **8.15 t/s** | `170.0 MiB` | `57.0 °C` |

| 模型 | `TPOT p50 (d0 / d1k / d4k)` | `ITL p50 / p95 / p99 @ d4k` | `E2E p50 (d0 / d1k / d4k)` | `TTFT p50 (d4k t=38 / d8k t=110)` |
| --- | ---: | ---: | ---: | ---: |
| `Qwen3-4B-Q4_0` | `86.79 / 101.07 / 127.93 ms` | `127.7 / 132.6 / 133.8 ms` | `11.14 / 12.99 / 16.51 s` | `824.4 / 3,005.5 ms` |
| `Qwen3.6-35B-A3B-Q4_0` | `94.39 / 95.97 / 99.15 ms` | `97.8 / 102.6 / 105.2 ms` | `12.18 / 12.43 / 12.85 s` | `950.1 / 1,816.0 ms` |
| `Qwen3.6-35B-A3B-UD-Q4_K_M` | `118.29 / 119.53 / 122.66 ms` | `121.5 / 126.3 / 130.1 ms` | `15.26 / 15.46 / 15.89 s` | `1,130.7 / 2,433.0 ms` |

**历史模型验收（`b13186`）**

[模型实测报告](docs/spacemit-qwen4-results.md) 区分了两套 K3 环境。下列吞吐增幅依次为 PP128 和 TG32 相对原版 CPU（`-t 8`）的结果。

- **云端 K3**（`34eec88` / `c18c26f`，SPERT 0.6.3）。Qwen3.6-35B-A3B 两种量化各通过 11/11 项检查。`Q4_0` 为 +512% / +110%，平均 KLD 为 0.0065。`UD-Q4_K_M` 为 +517% / +131%，平均 KLD 为 0.0117。
- **32 GB 实体 K3**（`83e735e`，`--lazy-mmap`）。Qwen4-35B-A3B（`qwen4exp`）两种量化各通过 11/11 项检查。`Q4_0` 为 +688% / +117%，PPL 变化 −0.57%，平均 KLD 为 0.0399。`Q4_K_M` 为 +747% / +105%，PPL 变化 −1.04%，平均 KLD 为 0.0239。

### Iluvatar BI-V150 (`ivcore11`)

**环境要求：**
- 天数智芯 Iluvatar CoreX SDK（默认路径 `/usr/local/corex`，已验证版本 `4.5.0`；可通过 `-DFLAGOS_ILUVATAR_COREX_DIR=/path/to/corex` 指定）——插件仅直接链接 `libcuda.so`（零 `libcublas`、零 `libcudart`）
- CoreX 主机上的 Python 环境安装 [FlagTree](https://github.com/flagos-ai/FlagTree)、[FlagGems](https://github.com/flagos-ai/FlagGems)（`_iluvatar` 后端；如需 `GATED_DELTA_NET` 与 MoE 路由可另配 `FlagGems-vllm`）与 PyTorch（对应 [FlagOS `iluvatar-corex4.5.0` 运行时](https://flagos-ai.github.io/release-info/runtime/iluvatar-corex4.5.0/)：`torch==2.10.0+corex.4.5.0`、`flag_gems==5.4.0`、`flagtree==0.7.1a1+iluvatar3.6` / `triton==3.6.0`，或上游 `FlagGems` `master`），用于通过 `triton.compile` 离线编译并自动调优 AOT `.cubin` 算子包

**1. 编译并自动调优 FlagGems (`_iluvatar`) AOT 算子包：**

```bash
# 在预装 FlagOS CoreX 4.5.0 固定版本运行时的容器中激活环境：
unset PYTHONPATH && source /opt/flagos-venv/bin/activate && export PYTHONPATH=/opt/flagtree

python ggml-flagos/providers/iluvatar/tools/compile_kernels.py \
  --flaggems-ext-src <path-to-FlagGems-vllm> \
  --autotune-mode multi-config --autotune-top-k 3 \
  --out-dir "$HOME/flagos-iluvatar-kernels" --verify
```

如需从本地 FlagGems 源码树编译而非已安装包，可追加 `--flaggems-src /path/to/FlagGems`；如不需要扩展仓库中的 `GATED_DELTA_NET` 与 MoE `moe_align_block_size` 算子，可省略 `--flaggems-ext-src`；如需生成更轻量的单配置离线包，可将 `--autotune-mode multi-config --autotune-top-k 3`（为每个形状桶产出 Top-K `.cubin` 供运行时 `GGML_FLAGOS_AUTOTUNE=on` 通过 `cuEvent` 择优）改为 `--autotune-mode offline`；可传入 `--no-runtime-dim-shim` 关闭实验性动态维度 AST 适配层；若需在已有算子包上增量重编指定算子族，可传入 `--filter-id <前缀1,前缀2> --update-bundle`。该命令会生成 `$HOME/flagos-iluvatar-kernels/iluvatar/ivcore11/manifest.json`（`schema_version: 2`）及带 SHA-256 校验的 `.cubin` 产物（当前实测基于 `flag_gems==5.3.5` + `FlagGems-vllm` + `providers/iluvatar/tools/kernels/` 编译的 `multi-config top-k=3` 算子包共 `2,812` 个算子；最新 FlagOS `iluvatar-corex4.5.0` 容器预装 `flag_gems==5.4.0`），并通过 `--verify` 在真机 GPU 上比对 PyTorch 参考结果。

**2. 编译启用 Iluvatar provider 的 `ggml-flagos`：**

```bash
cmake -S . -B build-iluvatar -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=OFF -DGGML_NATIVE=OFF \
  -DGGML_FLAGOS_SPACEMIT=OFF -DGGML_FLAGOS_ILUVATAR=ON
cmake --build build-iluvatar --target \
  ggml-flagos flagos-provider-iluvatar \
  flagos-check-provider flagos-check-target \
  flagos-check-registry flagos-check-core flagos-check-iluvatar \
  test-backend-ops llama-bench llama-completion llama-perplexity llama-server
```

**3. 运行：**

通过 `GGML_FLAGOS_KERNEL_DIR` 指定编译好的算子包根目录（或将算子包放置在 `<prefix>/share/ggml/flagos/iluvatar/ivcore11/` 下，安装后的插件会自动相对路径发现 `manifest.json`）：

```bash
export GGML_BACKEND_PATH="$PWD/build-iluvatar/bin/libggml-flagos.so"
export GGML_FLAGOS_KERNEL_DIR="$HOME/flagos-iluvatar-kernels"

./build-iluvatar/bin/llama-bench --list-devices
./build-iluvatar/bin/test-backend-ops test -b FlagOS:Iluvatar:0
./build-iluvatar/bin/llama-completion -m /path/to/model.gguf -ngl 999 -p "Hello" -n 64
```

此前在 BI-V150 真机上对七种模型配置做了三轮[模型验收](docs/iluvatar-mentor-w4a16-exp-20261215.md#6-historical-bi-v150-model-acceptance)，共通过 96/96 项检查。下文的冷启动服务测试单独统计。

**BI-V150 `llama-server` 历史服务实测（2026-12，`0ba8905`，`FlagOS:Iluvatar:0`，2,812 个 AOT 内核）**

主机模拟只验证集成。以下数据在 Iluvatar BI-V150 真机（`ivcore11`，CoreX 4.5.0，`llama.cpp` `b13186`，`flag_gems==5.3.5`，零 `libcublas`，`-ngl 999 -fa on -ub 1024 --cache-ram 0 --no-cache-prompt --override-kv qwen3.context_length=int:40960`，`g = 1024`，`24/24` 冷启动全部通过，`37/37` 层全卸载，`graph splits = [2]`）上实测。完整 24 行表见 [`docs/iluvatar-mentor-w4a16-exp-20261215.md`](docs/iluvatar-mentor-w4a16-exp-20261215.md)。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/iluvatar-biv150-perf-cn-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/iluvatar-biv150-perf-cn-light.svg">
    <img alt="Iluvatar BI-V150 端到端 llama-server Prefill 与 Decode 吞吐" src="docs/assets/iluvatar-biv150-perf-cn-light.svg" width="100%">
  </picture>
</p>

| 模型 | 并发 `c` | `TTFT p50 (p=1k / 4k / 32k)` | `TPOT p50 (p=1k / 4k / 32k)` | `单请求速率 (p=1k / 32k)` | `总输出吞吐 (p=1k / 32k)` | 峰值显存 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B-Q4_0-pure` | `1` | `323.0 / 845.6 / 13,947.2 ms` | `12.78 / 14.49 / 31.58 ms` | **78.23 / 31.67 t/s** | **76.34 / 22.13 t/s** | `7,474 MiB` |
| `Qwen3-4B-Q4_0-pure` | `2` | `512.7 / 1,614.2 / 13,316.8 ms` | `19.42 / 22.85 / 55.29 ms` | **51.49 / 14.64 t/s** | **100.43 / 24.44 t/s** | `12,262 MiB` |
| `Qwen3-4B-f16` | `1` | `180.8 / 885.1 / 12,176.2 ms` | `20.77 / 22.48 / 39.63 ms` | **48.14 / 25.24 t/s** | **47.77 / 19.42 t/s** | `12,972 MiB` |
| `Qwen3-4B-f16` | `2` | `701.3 / 1,046.5 / 12,479.5 ms` | `24.87 / 28.39 / 60.78 ms` | **40.20 / 13.77 t/s** | **78.30 / 23.41 t/s** | `17,760 MiB` |

---

## 当前支持范围

### 硬件 Provider

| Provider | 设备名 | 执行栈 | `MUL_MAT` 权重类型 | 历次测试覆盖的模型家族 |
| --- | --- | --- | --- | --- |
| **SpacemiT K3**（A100 AI 核） | `FlagOS:SpacemiT:0` | `spine-runtime`（`libspert`）+ RVV 1.0 / IME2（INT8/INT4/INT5 + FP16 稠密 `Q4_0`/`Q4_1`/`Q4_K` + 无损 `BF16` 与 3-D `q4_k_native_32x256` + 紧凑 `Q6_K` LM-head，ABI v4） | `Q4_0`、`Q4_1`、`Q4_K`、`Q5_0`、`Q5_K`、`Q8_0`、`Q6_K`、`BF16`、`F32`（含 MoE 3-D 专家 `MUL_MAT_ID`） | 稠密 `Q4_0` / `Q4_K_M`（Llama / Qwen3）、混合 GDN（Qwen3.5）、MoE（`Qwen3.6-35B-A3B`）、QSA + 混合 GDN + MoE（`Qwen4-35B-A3B` `Q4_0` / `Q4_K_M`；MTP replay 已在 `splits = 1` 下完成功能验证） |
| **Iluvatar BI-V150**（`ivcore11`，开发中） | `FlagOS:Iluvatar:0` | CoreX Driver API（仅 `libcuda.so`）+ FlagGems（`_iluvatar`）、`FlagGems-vllm` 与 `tools/kernels/` AOT `.cubin`（`triton.compile` + CoreX SME + Autotune）+ CoreX Graph 捕获 | `F32`、`F16`、`BF16`（启用 CoreX SME 的 `linear_kernel`、`mv_ws` 小 `M` GEMV、`mv_kernel`、`bmm_kernel`），以及基于加载期无损重排的 `Q4_0`（W4A16 decode 与两步反量化+GEMM prefill）与 `Q8_0`（W8A16）（含 MoE 3-D 专家 `MUL_MAT_ID`） | 稠密 FP16（`Qwen3-0.6B/4B-F16`）、稠密 `Q4_0`/`Q8_0`（`Qwen3-0.6B/4B-Q4_0`、`Qwen3-0.6B-Q8_0`）、MoE `Q4_0`（`OLMoE-1B-7B-Q4_0`）、混合 GDN（`Qwen3.5-0.8B-Q8_0`） |

> **SpacemiT K3 加载期权重转换说明：** `Q4_0`、`Q5_0`、`Q8_0` 与 `BF16`（`bf16_32x8`，附带静态缩放 panel trailer）均为无损重排；`Q4_1` 在满足 `K % 256 == 0` 的 3-D 专家（不满足时回退 `plain`）及 `K % 256 == 0` 的 2-D 权重（除非设置 `FLAGOS_SPACEMIT_DENSE_Q4_1=q8`）上走无损 `q4_1_min_32x256`，其余满足 `N % 32 == 0, K % 32 == 0` 的 2-D `Q4_1` 权重走有损 `Q8_0` 重新量化（`q4_1_q8_0_32x32`）；`Q4_K` 在 3-D `MUL_MAT_ID` 专家上默认走无损 `q4_k_native_32x256`（`4736 B` / `32x256` tile，`FLAGOS_SPACEMIT_Q4_K_LAYOUT=native`，可设 `=q41` 回退），2-D 稠密 `Q4_K` 走有损 `Q41Block<32, 32, 2>`；`Q5_K` 为有损整型零点转换（`nrow_block_q5_1<32>`）；`Q6_K` 在默认 `FLAGOS_SPACEMIT_Q6_COMPACT=auto` 下对 `output.weight` / `token_embd.weight` 或 `N >= 32768` 权重走无损 `q6_k_compact_32x256`（`=all` 时全部 2-D `Q6_K` 无损），其余走有损 `Q8_0` 重新量化；2-D `F32` MoE 路由权重（`*ffn_gate_inp*.weight`，不含 `shexp`，且 `N % 32 == 0, K % 32 == 0`）默认在加载期量化为 `Q8_0`（有损，可通过 `FLAGOS_SPACEMIT_ROUTER=f32` 保持原样 `F32`）。

### 算子覆盖

| 类别 | SpacemiT K3 (`FlagOS:SpacemiT:0`，40 个算子) | Iluvatar BI-V150 (`FlagOS:Iluvatar:0`，31 个算子，FlagGems `_iluvatar`) |
| --- | --- | --- |
| **逐元素与激活** | `ADD`、`MUL`、`SCALE`、`FILL`（`F32`/`F16`）、`CLAMP`、`DIV`、`ABS`、`SQRT`、`SGN`、`SWIGLU`、`SILU`、`SIGMOID`、`SOFTPLUS` | `ADD`、`MUL`、`SCALE`、`FILL`、`CLAMP`、`DIV`、`SWIGLU`、`SILU`、`SIGMOID`、`SOFTPLUS`、`GELU`、`GELU_ERF`、`RELU` |
| **归一化与 Softmax** | `RMS_NORM`（含 `RMS_NORM+MUL` 融合）、`L2_NORM`、`SOFT_MAX`、`SUM_ROWS`、`DSV4_HC_PRE`、`DSV4_HC_POST` | `RMS_NORM`、`NORM`（LayerNorm）、`L2_NORM`、`SOFT_MAX`、`SUM_ROWS` |
| **位置编码与注意力** | `ROPE`、`FLASH_ATTN_EXT`（`F16` K/V，head dim 最高 256，IME2 `vfwmadot` 分块 prefill、符合条件的 `D=128` 和 `D=256` 预填充共享预打包的 KV、`D=256` 流水线解码、QSA `kv_rows`）、`LIGHTNING_INDEXER`（head 折叠 IME2）、`TOP_K`、`TOP_K_MASK`、`ggml_internal_top_k_rows` | `ROPE`（`NORMAL`、`NEOX`、`MROPE`、`IMROPE`）、`FLASH_ATTN_EXT`（`F16` K/V `d=64, 128, 256`；`BF16` K/V `d=64, 128`；`F32` K/V `d=64, 128`（`g=1, 2, 4`）；`F16`/`BF16` `d=64, 128` 掩码调度 CoreX-SME prefill v2 + `F16`/`BF16` GQA 分组掩码 Split-KV decode） |
| **线性注意力 / 状态空间** | `SSM_CONV`、`CONV_2D_DW`、`GATED_DELTA_NET`（chunk-32 IME2 `c_qk` prefill、延迟更新 RVV、MTP/回滚 10 输入 replay） | `SSM_CONV`、`GATED_DELTA_NET`（FlagGems `_iluvatar` + `FlagGems-vllm`） |
| **矩阵乘与 MoE** | `MUL_MAT`、`MUL_MAT_ID`、`MUL_MAT_HADAMARD`、`ARGSORT` | `MUL_MAT`（`F32`/`F16`/`BF16` + W4A16 `Q4_0` / W8A16 `Q8_0`）、`MUL_MAT_ID`（稠密 + W4A16/W8A16 MoE）、`ARGSORT` |
| **张量与索引** | `GET_ROWS`（`F32`/`F16`/`BF16`/量化含 `IQ4_NL`）、`SET_ROWS`、`CPY`、`CONT`（`F32`/`F16`/`BF16`/`I32`/`I16`）、`DUP`、`CONCAT`（维 `0`/`1`）、`REPEAT`、`PAD` | `GET_ROWS`、`SET_ROWS`、`CPY`、`CONT`、`DUP`、`CONCAT`（原生或 `_copy_kernel` 回退） |

上表算子名称沿用 `test-backend-ops` 用例命名；未列入支持的算子会通过 `ggml_backend_sched` 自动回退至 `ggml-cpu` 执行。

---

## 运行时配置

### 核心开关（`libggml-flagos.so`）

| 环境变量 | 取值 | 作用 |
| --- | --- | --- |
| `GGML_BACKEND_PATH` | `/path/to/libggml-flagos.so` | 指示原版 `llama.cpp` 动态加载 FlagOS 后端。 |
| `GGML_FLAGOS_PROVIDER_PATH` | `/path/to/libflagos-provider-*.{so,dylib}` | 全局插件路径覆盖（不做回退；下方按 provider 的覆盖变量优先级更高）。 |
| `GGML_FLAGOS_DISABLE_OPS` | `OP1[,OP2,...]` | 按名称拒绝指定 ggml 算子（例如 `FLASH_ATTN_EXT`），由调度器回退至 CPU 执行。 |
| `GGML_FLAGOS_PLAN` | `uid-trust`（默认）\| `none` | 控制单槽编译图计划缓存（兼容已弃用的 `FLAGOS_SPACEMIT_PLAN`，使用时会输出一次告警）。 |
| `GGML_FLAGOS_STATS` | `<path>` \| `-` \| `1` | 进程退出时输出轻量级按图粒度 JSON 执行计数器（含 `graph_captures` 与 `graph_replays`；不会禁用 CoreX Graph 捕获）。 |
| `GGML_FLAGOS_OP_STATS` | `<path>` \| `-` \| `1` | 进程退出时输出按算子粒度 JSON 计时与执行统计（在 Iluvatar 上会启用逐算子 `cuEvent` 计时，从而禁用 CoreX Graph 捕获）。 |
| `GGML_FLAGOS_TRACE_LAUNCH` | `1` | 打印每一步的调度与下发状态日志。 |
| `GGML_FLAGOS_SYNC_LAUNCH` | `1` | 每步单独提交并同步等待（用于问题隔离与调试）。 |

### Provider 专属开关

| 环境变量 | Provider | 作用 |
| --- | --- | --- |
| `FLAGOS_SPACEMIT_DISABLE` | SpacemiT | 设为 `1` 可在探测阶段禁用 SpacemiT provider。 |
| `GGML_FLAGOS_SPACEMIT_PROVIDER_PATH` | SpacemiT | 直接覆盖 SpacemiT 插件 `.so`/`.dylib` 路径（优先级高于 `GGML_FLAGOS_PROVIDER_PATH`）。 |
| `GGML_FLAGOS_KERNEL_VARIANTS` | SpacemiT | 设为 `0` 可在 SpacemiT K3 上强制使用可移植标量参考内核（用于区分内核与分块问题）。 |
| `FLAGOS_SPACEMIT_MM` | SpacemiT | 稠密矩阵乘调度。默认 `fit,staged` 为符合条件的 `Q8_0` 预填充启用 TCM 规划。正常使用时无需设置此变量。用于对比调度策略的 `split` **仅限测试使用**。 |
| `FLAGOS_SPACEMIT_ARGSORT_STATS` | SpacemiT | 可选路由诊断。设为 `stderr`、`-` 或 `1` 时写入标准错误，设为文件路径时追加写入。各流共享计数器，销毁流时输出汇总。计时时请保持未设置。 |
| `FLAGOS_SPACEMIT_DENSE_Q4_0` | SpacemiT | 稠密 `Q4_0` 执行路径：`f16`（默认，≥16 行走 FP16 prefill）、`f16:<rows>`（`1..4096`）或 `int8`。 |
| `FLAGOS_SPACEMIT_DENSE_Q4_1` | SpacemiT | 稠密 `Q4_1`（`K % 256 == 0`）布局与路径：`f16`（默认，无损 `q4_1_min_32x256` 且 ≥16 行走 FP16）、`f16:<rows>`、`int8` 或 `q8`（旧版 `q4_1_q8_0_32x32`）。 |
| `FLAGOS_SPACEMIT_DENSE_Q4_K` | SpacemiT | 2-D `Q4_K` 执行路径（`Q41Block<32, 32, 2>`）：`f16`（默认，≥16 行走 FP16 prefill）、`f16:<rows>`、`int8` 或 `off`（设为 `off` 时也会将 3-D `Q4_K` 专家回退至 CPU）。 |
| `FLAGOS_SPACEMIT_Q4_K_LAYOUT` | SpacemiT | 3-D `Q4_K` MoE 专家布局：`native`（默认，无损 `q4_k_native_32x256`）或 `q41`（旧版有损 `Q41Block<32, 32, 2>`）。 |
| `FLAGOS_SPACEMIT_EXPERT_Q4_0` | SpacemiT | 3-D `Q4_0` MoE 专家布局与路径：`m8`（默认，有符号 `q4_0s_32x256`）或 `plain`（`q4_0_32x256`）。 |
| `FLAGOS_SPACEMIT_ROUTER` | SpacemiT | `F32` MoE 路由权重布局：`q8`（默认，加载期量化为 `Q8_0`）或 `f32`（保持原样 `F32`）。 |
| `FLAGOS_SPACEMIT_Q6_COMPACT` | SpacemiT | 无损紧凑 `Q6_K` LM-head 布局：`auto`（默认，`output.weight` / `token_embd.weight` 或 `N >= 32768`）、`all` 或 `off`。 |
| `FLAGOS_SPACEMIT_BF16` | SpacemiT | 2-D `BF16` 矩阵乘路径（`bf16_32x8`）：`ime2`（默认，`vfwmadot` IME2 prefill + RVV decode）、`rvv` 或 `ref`。 |
| `FLAGOS_SPACEMIT_GDN_CHUNK` | SpacemiT | `GATED_DELTA_NET` prefill chunk-32 IME2 模式：`c_qk`（默认，`2^11` 缩放 Q/K 残差）、`c_s`、`d_qks` 或 `off`（RVV 延迟更新）。 |
| `FLAGOS_SPACEMIT_INDEXER` | SpacemiT | `LIGHTNING_INDEXER` 执行路径：`ime2`（默认，head 折叠 IME2）、`rvv` 或 `ref`。 |
| `FLAGOS_SPACEMIT_HC` | SpacemiT | `DSV4_HC_PRE` / `DSV4_HC_POST` RVV 执行路径：`opt` / `128`（默认）、`opt256` / `256` 或 `legacy` / `64`。 |
| `FLAGOS_SPACEMIT_TOP_K` | SpacemiT | `TOP_K` / `TOP_K_MASK` 执行路径：`rvv` / `on`（默认）或 `ref` / `off`。 |
| `FLAGOS_SPACEMIT_QSA_KV_ROWS` | SpacemiT | `FLASH_ATTN_EXT` `kv_rows` 策略：`qsa`（默认，仅启用 QSA 自定义 `kv_rows` 以保持非 QSA `llama-server` 稠密路径一致）、`supported`、`all` 或 `off`。 |
| `FLAGOS_SPACEMIT_F16_ROUTE` | SpacemiT | 稠密 FP16 矩阵乘路径：`auto`（默认，`K < 2048` 走单步 FP32 直算）、`pairs`、`plain` 或 `direct`。 |
| `FLAGOS_SPACEMIT_RMS_NORM_MUL` | SpacemiT | `RMS_NORM+MUL` 融合开关：`on`（默认）或 `off`。 |
| `FLAGOS_ILUVATAR_DISABLE` | Iluvatar | 设为 `1` 可在探测阶段禁用 Iluvatar provider。 |
| `GGML_FLAGOS_ILUVATAR_PROVIDER_PATH` | Iluvatar | 直接覆盖 Iluvatar 插件 `.so`/`.dylib` 路径（优先级高于 `GGML_FLAGOS_PROVIDER_PATH`）。 |
| `GGML_FLAGOS_KERNEL_DIR` | Iluvatar | 包含 `manifest.json`（`schema_version: 2`）的目录（可直接指向或位于 `iluvatar/<arch>/` 下）。 |
| `GGML_FLAGOS_AUTOTUNE` | Iluvatar | 运行时 `cuEvent` 多配置自动调优开关：`auto`（默认）、`on` 或 `off`。 |
| `GGML_FLAGOS_AUTOTUNE_CACHE` | Iluvatar | 可选文件路径，用于在多次运行间持久化带版本的（`v2\|<arch>\|<bundle>\|<group>\|<shape>\|<stride>`）运行时调优胜出配置。 |
| `GGML_FLAGOS_GRAPH_CAPTURE` | Iluvatar | CoreX Graph 捕获模式：`auto`（默认，命中后触发捕获）、`on` 或 `off`。 |
| `FLAGOS_ILUVATAR_REPACK` | Iluvatar | 设为 `0`/`off`/`false` 可禁用加载期 `Q4_0`/`Q8_0` 权重无损重排（量化权重回退至 CPU）。 |
| `GGML_FLAGOS_ROPE_MAX_POS` | Iluvatar | 覆盖预计算 RoPE cos/sin 表长度：整数 `64..131072`（BI-V150 默认 `65536`；mock 或 `< 4 GiB` 设备默认 `16384`）。 |

---

## 验收脚本

在云端 K3 上独立测试时，按 [TESTING_cn.md](TESTING_cn.md) 选择用例、执行命令并核对判据。请将实际结果填入 [CSV 记录表](docs/spacemit-k3-test-results.csv)。如需对照维护者的测量数据，参阅 [K3 基准测试与复现](docs/spacemit-k3-benchmarks.md)。

两个 provider 的真机验收脚本使用 Python 标准库，覆盖单元测试、`test-backend-ops`、相对 CPU 的困惑度与 KLD 对比、多槽位 `llama-server` 响应检查及 `llama-bench` 吞吐。K3 脚本检查所加载插件的路径，Iluvatar 脚本另检查动态库依赖。导出符号需单独检查。自动测试范围见 [CI 覆盖](TESTING_cn.md#9-ci-覆盖)。

```bash
# K3 通用示例。脚本默认测 TG128，测试指南用 --bench-gen 32 测 TG32。
python3 ggml-flagos/providers/spacemit/tools/spacemit_check.py \
  --build-dir build-spacemit --model /path/to/model.gguf --ppl-text /path/to/ppl.txt

python3 ggml-flagos/providers/spacemit/tools/spacemit_ttft.py \
  --build-dir build-spacemit --model /path/to/model.gguf --cases grid,decode --repeats 3

# Iluvatar BI-V150 验收套件（支持 --model / --model-q4 / --model-q8 / --model-moe / --model-qwen35）
python3 ggml-flagos/providers/iluvatar/tools/iluvatar_check.py \
  --build-dir build-iluvatar --kernel-dir "$HOME/flagos-iluvatar-kernels" \
  --model /path/to/model.gguf --ppl-text /path/to/wikitext-2.raw
```

---

## 安装

仅安装 `libggml-flagos.so`、已启用的 `libflagos-provider-*.{so,dylib}` 插件（并列安装于同目录）及 FlagOS 公开头文件：

```bash
cmake --install build-spacemit/ggml-flagos --prefix /path/to/prefix
```

对于 Iluvatar，将编译好的 AOT 算子包放入 `/path/to/prefix/share/ggml/flagos/iluvatar/<arch>/` 后，已安装的插件无需设置 `GGML_FLAGOS_KERNEL_DIR` 即可自动定位 `manifest.json`。

如需将 `llama.cpp` 与 `ggml-flagos` 一同安装，请先编译全部目标（或配置 `-DLLAMA_TESTS_INSTALL=OFF`），再执行：

```bash
cmake --install build-spacemit --prefix /path/to/prefix
```

---

## 仓库结构

| 目录 | 说明 |
| --- | --- |
| [`CMakeLists.txt`](CMakeLists.txt) | 树外总控构建文件，集成 `llama.cpp/` 子模块与 `ggml-flagos/` |
| [`ggml-flagos/`](ggml-flagos/) | FlagOS 公开注册表、provider/target 描述符及共享单元测试 |
| [`ggml-flagos/core/`](ggml-flagos/core/) | 硬件无关 L0 运行时核心（后端虚表、计划缓存、诊断、`dlopen` 加载器）—— 详见 [`core/README.md`](ggml-flagos/core/README.md) |
| [`ggml-flagos/providers/spacemit/`](ggml-flagos/providers/spacemit/) | SpacemiT K3 轻量适配层、`spine-runtime` + RVV/IME2 插件（ABI v4）、单元测试及 K3 验收/TTFT/算子评测工具 |
| [`ggml-flagos/providers/iluvatar/`](ggml-flagos/providers/iluvatar/) | Iluvatar BI-V150 轻量适配层、CoreX Driver（仅 `libcuda`）插件、FlagGems AOT 算子编译器（`triton.compile` + Autotune）、`PROT_NONE` mock 驱动及验收脚本 |
| [`ggml-flagos/tests/`](ggml-flagos/tests/) | 硬件无关核心测试（`flagos-check-{provider,target,registry,core}`） |
| `llama.cpp/` | 未修改的上游 `llama.cpp` git 子模块（固定于标签 `b13186`） |

---

## 社区

- **问题反馈：** <https://github.com/flagos-ai/ggml-flagos/issues> —— Bug 报告、新硬件 provider 提案以及编译/测试问题。提交故障时请附带 CMake 配置命令、目标硬件以及完整的 `GGML_FLAGOS_TRACE_LAUNCH=1` 或测试日志。
- **参与贡献：** [`CONTRIBUTING.md`](CONTRIBUTING.md) —— 编译测试流程、ABI 与链接卫生不变量、升级 `llama.cpp` 检查清单以及新增 provider 指南。
- **FlagOS 生态：** [FlagOS GitHub](https://github.com/flagos-ai) · [FlagTree](https://github.com/flagos-ai/FlagTree) · [FlagMega](https://github.com/flagos-ai/FlagMega)

## 许可证

Apache License 2.0，详见 [`LICENSE`](LICENSE)。

`ggml-flagos/providers/spacemit/plugin/` 下移植自上游 `llama.cpp` / `spacemit-com/llama.cpp` 的 SpacemiT 与 ggml 算子代码遵循上游 [`llama.cpp`](https://github.com/ggml-org/llama.cpp) 的 MIT 许可证（详见 [`licenses/LICENSE-llama.cpp`](licenses/LICENSE-llama.cpp)）。
