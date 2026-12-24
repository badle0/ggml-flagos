# ggml-fl 测试指南

## 1. 测试范围

本指南使用固定版本 `llama.cpp v1.2.0`（`b13368`，内含 ggml 1.3.0）。下文的版本核验命令适用于该依赖版本。

FlagOS 2.3 首个候选版本（`906bf64`）的真机验收使用云端 SpacemiT K3，使用 SPERT 0.7.2 和原版 `llama.cpp b13186`。Iluvatar CoreX 仍在开发中（WIP），本轮仅做主机模拟。Qwen4 和 BI-V150 真机不在本轮范围内。

先复制一份[结果记录表](docs/spacemit-k3-test-results.csv)，按资源选测。所有 K3 用例先完成第 2 节。逐条检查退出码，非零即失败。保存实测版本、命令和日志。未选项保留 `NOT RUN`。

下表列出 FlagOS 2.3 在云端 K3 上实测的四种 GGUF 配置。可按现有模型选测。精度测试另需文本语料。

| 可用资源或测试目标 | 从哪里开始 | 可以验证什么 |
| --- | --- | --- |
| K3，无模型 | [环境准备](#2-环境准备) → [基本功能](#3-基本功能) → [算子正确性](#4-算子正确性) | 设备、插件、执行器和算子 |
| Qwen3-4B GGUF（稠密模型），`Q4_0` 或 `Q4_K_M` | [模型推理](#5-模型推理) → [精度](#6-数值精度) → [性能](#7-性能) | 生成、放置、CPU 对照和不同上下文深度下的吞吐 |
| Qwen3.6-35B-A3B GGUF（MoE），`Q4_0` 或 `UD-Q4_K_M` | [模型推理](#5-模型推理) → [精度](#6-数值精度) | 延迟内存映射下的生成、放置、CPU 对照和第 6 节的 PP128/TG32 吞吐 |
| 需要验证请求处理 | [服务与恢复](#8-服务与恢复) | 单路服务、断开连接、超限及流式对话 |
| Linux 或 macOS，无 K3 | [CI 覆盖](#9-ci-覆盖) | 模拟设备和主机集成 |

## 2. 环境准备

在 Linux riscv64 K3 上打开专用 Bash 会话。准备 Git、CMake 3.18 及以上、Ninja、Python 3.8 及以上和支持 SpacemiT IME2 的 GCC 15 及以上工具链。第 8 节的健康检查使用 curl。

**SPERT 0.7.2。** 如果 SDK 已安装在 `/usr/local`，保留下方的 `sp=/usr/local`。否则请[下载 Linux riscv64 SDK](https://github.com/spacemit-com/spine-runtime/releases/download/0.7.2/spine-runtime.riscv64.0.7.2.tar.gz)，用 `sha256sum` 校验压缩包后，在下载目录执行 `tar -xzf spine-runtime.riscv64.0.7.2.tar.gz -C "$HOME"`。再将构建命令中的路径改为 `sp="$HOME/spine-runtime.riscv64.0.7.2"`。确认 `$sp/include/spert.hpp` 和 `$sp/lib/libspert.so` 均存在。

压缩包 SHA-256 为 `00fc10b33a8cd984e2fe4efed8fb7c3b64292e70fabd3ffb4687eaece332af16`。

在新目录中核对发布方提供的 **ggml-fl 标签和完整提交 SHA**。按标签检出时，先替换下方两个占位符，运行后看到 `Version OK` 再继续。若只提供提交 SHA，可直接在对应的独立检出目录执行 `git submodule update --init --recursive`，核对两份 SHA，跳过标签检查。

```bash
tag='REPLACE_WITH_TAG'
expected='REPLACE_WITH_FULL_COMMIT_SHA'
git clone --branch "$tag" --recurse-submodules https://github.com/flagos-ai/ggml-fl.git ggml-fl-qa &&
cd ggml-fl-qa && git rev-parse HEAD && git submodule status --recursive &&
test "$(git rev-parse HEAD)" = "$expected" && test "$(git rev-parse "refs/tags/$tag^{commit}")" = "$expected" &&
test "$(git -C llama.cpp rev-parse HEAD)" = 7b923e60af99239b876f33c192b736623ab573cf && echo 'Version OK'
```

下列命令都在同一会话的仓库根目录执行。按需修改 `models` 和 `corpus`，使用全新的构建目录。`unset` 清除后端路径及三个前缀下的全部变量，防止继承的加载、调度和诊断选项影响结果。切换环境后重新设置。不要同时启用 `GGML_CPU_RISCV64_SPACEMIT`。配置和构建均成功后再串行运行各项。**复测前归档同名日志。**

```bash
set -o pipefail
build="$PWD/build-k3-qa" tools="$PWD/ggml-fl/providers/spacemit/tools"
bin="$build/bin"
models="$HOME/models" corpus="$HOME/ppl.txt"
dense="$models/Qwen3-4B-Q4_0.gguf"
moe="$models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
device=FlagOS:SpacemiT:0
sp=/usr/local
unset -v GGML_BACKEND_PATH "${!GGML_FLAGOS_@}" "${!FLAGOS_SPACEMIT_@}" "${!LLAMA_ARG_@}"
export LD_LIBRARY_PATH="$sp/lib:$bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GGML_BACKEND_PATH="$bin/libggml-fl.so"
check=(python3 "$tools/spacemit_check.py" --build-dir "$build" --model-only --cpu-threads 8 --bench-gen 32)
cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_FLAGOS_SPACEMIT=ON -DGGML_FLAGOS_ILUVATAR=OFF \
  -DGGML_FATAL_WARNINGS=ON -DLLAMA_BUILD_UI=OFF -DFLAGOS_SPACEMIT_SPERT_DIR="$sp" &&
cmake --build "$build" --parallel 8 --target ggml-fl flagos-provider-spacemit \
  flagos-checks test-backend-ops llama-bench llama-completion llama-perplexity llama-server
```

## 3. 基本功能

```bash
ldd "$bin/libggml-fl.so"
ldd "$bin/libflagos-provider-spacemit.so"
LD_DEBUG=files "$bin/llama-bench" --list-devices 2> "$build/loader.log"
FLAGOS_SPACEMIT_DISABLE=1 "$bin/flagos-check-spacemit" --expect-none
"$bin/llama-bench" --list-devices
```

**发现与恢复**。两次设备列表均应含 `FlagOS:SpacemiT:0`，中间的禁用检查应以 0 退出。核对 `loader.log` 中的插件路径。后端不得直接依赖 SPERT，插件应加载目标版本，不能有 `not found`。

**CPU 回退**。有 4B 模型时运行下方短请求。禁用 K3 后应成功生成新文本，日志显示由 CPU 执行。第 6 节另测单个算子的回退。

```bash
FLAGOS_SPACEMIT_DISABLE=1 "$bin/llama-completion" -m "$dense" -t 8 -no-cnv \
  -p "The capital of France is" -n 8 -lv 4 2>&1 | tee "$build/cpu.log"
```

## 4. 算子正确性

```bash
(cd "$build" && ctest -L flagos --no-tests=error --output-on-failure)
"$bin/test-backend-ops" test -b "$device" -o ADD
python3 "$tools/spacemit_check.py" --build-dir "$build" --quick
```

- **CTest** 应列出 FlagOS 用例并全部通过。执行器、同步和回退失败时保存首个失败用例的输出。
- **单项算子**。将 `ADD` 按需换成 `MUL_MAT_ID`、`ARGSORT`、`FLASH_ATTN_EXT`、`GATED_DELTA_NET`，重跑第二条命令。核对后端名、退出码 0 和通过数等于总数且大于 0。只显示支持或零用例不能记为通过。
- **快速套件**。要求 `QUICK` 全部通过且退出码为 0。覆盖 40 个算子、5 个多算子图和 3 组精度提示。默认优化内核跑 48 组，参考内核跑 47 组，跳过 `FLASH_ATTN_EXT` 的全量参考扫描，仍保留单元用例。需要补测时加 `--all-ref-ops`。

## 5. 模型推理

先定义 `gen` 数组，再按模型选一条生成命令。4B 可将 `dense` 换为 `$models/Qwen3-4B-Q4_K_M.gguf`，35B 可将 `moe` 换为 `$models/Qwen_Qwen3.6-35B-A3B-Q4_0.gguf`。35B 使用按需映射，先确认可用内存。

```bash
gen=(-dev "$device" -ngl 99 -t 8 -c 2048 -no-cnv --temp 0 -n 32 -lv 4)
"$bin/llama-completion" -m "$dense" "${gen[@]}" -p "Write one sentence about the moon."
"$bin/llama-completion" -m "$moe" "${gen[@]}" -lm mmap -lzm on -fit off -p "Explain gravity."
```

要求退出码为 0、提示词后有新文本且日志确认模型层在 K3 执行。保存输入和输出。若只回显提示、进程异常或意外回退到 CPU，记录失败并检查日志。

## 6. 数值精度

使用同一份 GGUF 和语料对比 K3 与 CPU。以下命令沿用第 2 节的 `check` 数组，每次选一条。测另一种量化时按第 5 节替换路径。

```bash
"${check[@]}" --model "$dense" --ppl-text "$corpus" --fast-ppl
"${check[@]}" --model "$moe" --ppl-text "$corpus" --fast-ppl --lazy-mmap --skip-cache --skip-server
```

要求 `ACCEPTANCE` 全部通过且退出码为 0。在 `model-enabled.err` 中核对默认放置，模型各层和 KV 均应在 K3，每个 token 只有一个图分片。禁用算子时会主动拆分计算图。4B 另测上下文移动、四槽位请求一致性和 Q8_0 KV 缓存，最后一项允许注意力在 CPU 上执行。35B 跳过缓存和服务，须登记跳过项。

| 检查 | 判据 |
| --- | --- |
| 困惑度（PPL） | `-fa on` 和 `-fa auto` 分别对比 CPU 最终 PPL。升幅超过 2% 且不超过 5% 时告警，超过 5% 失败。下降不判失败 |
| 自洽性与回退 | 自动与强制开启的 PPL 相对偏差绝对值 ≤ 2%。禁用 `FLASH_ATTN_EXT` 后确认图分片增加，前两个分块的 PPL 相对偏差绝对值 ≤ 2% |
| 平均 KL 散度（KLD） | ≤ 0.05 通过，0.01 为参考目标。记录超出目标的结果 |

`--fast-ppl` 请求四个 512 token 分块，跳过单 token KLD。完整模式请求八个分块。核对 `ppl-disabled.err`、`ppl-enabled.err` 和 `ppl-enabled-fa-auto.err` 中的实际分块数，完整模式还要核对 `kld-ub1.err`。语料过短时工具可能自动减少分块数，此时将该项标为 `BLOCKED`，补足语料后再测。单独禁用算子的对照按设计只测两个分块。

贪心比较包含 `llama-completion` 回显的输入，字符数是两份标准输出的共同前缀长度，只作记录。

## 7. 性能

第 6 节的综合验收已测空上下文 PP128 和 TG32。无语料时也可直接运行以下 4B 用例，将精度标为未测。两项测试请分开运行。深度测试复用构建产物，每次将日志写入新建的 `$depth/logs-<模型名>/` 目录，保留第 6 节的验收记录。

```bash
depth=$(mktemp -d "$build/depth-XXXXXXXX") &&
ln -s "$bin" "$depth/bin" &&
python3 "$tools/spacemit_check.py" --build-dir "$depth" --model-only --model "$dense" \
  --cpu-threads 8 --bench-gen 32 --skip-cache --skip-server --depth
```

有 4B Q4_0 模型时，可单独测空上下文 PP512。

```bash
"$bin/llama-bench" -m "$models/Qwen3-4B-Q4_0.gguf" -dev "$device" -ngl 99 -t 8 -fa 1 \
  -lm mmap -lzm on -p 512 -n 0 -b 512 -ub 512 -r 3 -o csv
```

- 核对 `Rate Summary` 和两端 `bench-*.out`。PP 为处理提示，TG 为生成，单位为 token/s。主测试重复 3 次，脚本默认 TG128，本指南用 `--bench-gen 32`。深度测试各测 1 次，须有 TG32（0、1024、4096）和 PP512（4096）。独立 PP512 的深度为 0。设备、形状须匹配，`avg_ts` 应完整、有限且为正。若无约定基线，只记录吞吐，不按固定速率判定。
- 若有同模型、同负载的正式基线，给脚本加 `--perf-baseline approved.json`。须含 `pp128` 和所选的 `tg<N>`，任何指标缺失、无效或低于基线的 95% 均失败。CPU 吞吐作参考。
- 正式验收不保存基线。另存时用独立文件 `--save-perf-baseline candidate.json`。后端主测试、所选深度测试和已指定的基线比较通过后即可能覆盖该文件，即使此前精度或放置检查失败。先复核整体验收，再决定是否采用。

## 8. 服务与恢复

先停止其他推理服务，再定义以下函数。它校验提示文件并为每次运行创建独立日志目录。按第 5 节选模型后逐条调用，4B 测快速网格，35B 仅测短请求。

```bash
run_k3_service() (
  set -eu
  echo 'c0b58d3d5b3c7cca46944c7e9c5f9324bf80ed22b0be13dfe4f5bc915cba8b83  llama.cpp/README.md' | sha256sum -c -
  out=$(mktemp -d "$build/logs-serve-XXXXXXXX")
  echo "$out"
  NO_PROXY=127.0.0.1,localhost python3 "$tools/spacemit_ttft.py" --build-dir "$build" \
    --out-dir "$out" --ime-build "$out/no-ime" --quick "$@"
)
run_k3_service --model "$dense" --cases grid,decode --decode-depths 0,1024,4096
run_k3_service --model "$models/Qwen3-4B-Q4_0.gguf" --cases cancel
LLAMA_ARG_LOAD_MODE=mmap LLAMA_ARG_LAZY_MODE=on LLAMA_ARG_FIT=off \
  run_k3_service --model "$moe" --cases decode --decode-depths 0 --decode-tokens 32 --decode-repeats 2
```

- **单路请求**。`TTFT` 检查须全部通过。确认全层卸载、KV 在 K3 且只有一个图分片。核对 `ttft.jsonl` 中的 HTTP 200、实际缓存与新增长度及解码 token 数。记录首条数据延迟和后续 token 间隔。35B 单独记录放置进程的加载模式。各服务进程运行时从 `/proc/<server-pid>/status` 采样 `VmHWM`，工具停止进程时不会保存峰值内存。快速网格只测短提示。`--decode-depths` 只改变解码深度，快速解码每个深度测 2 次，每次生成 32 个 token。
- **断开后恢复**。核对 `ttft.jsonl` 中的两轮记录。每条 `cancelled` 均须满足 `error=null`、`finished_before_close=false`，断开时间应接近设定的 500 ms。通过 HTTP 200 状态行或 `server-cancel.log` 中对应的任务确认服务端已接收长请求。若首条数据已先到，重测该轮。连接失败或缺少接收证据时不得判为通过。每条 `followup` 均须返回 HTTP 200 且 `as_asked=true`。在服务端日志中核对槽位释放顺序，恢复成功不表示立即停止计算。

### 超限恢复与中英文流式对话

确认端口 18080 空闲后启动 4B Q4_0。日志应显示全层卸载。在另一终端检查 `curl -i http://127.0.0.1:18080/health` 返回 200 后运行下方客户端，结束后按 Ctrl+C 停服。

```bash
LD_LIBRARY_PATH="$sp/lib:$bin" GGML_BACKEND_PATH="$build/bin/libggml-fl.so" \
  "$build/bin/llama-server" -m "$models/Qwen3-4B-Q4_0.gguf" -dev FlagOS:SpacemiT:0 \
  -ngl 99 -t 8 -np 1 -c 2048 --no-context-shift --cache-ram 0 -lv 4 \
  --host 127.0.0.1 --port 18080
```

短请求、2049 token 超限请求、原短请求应依次返回 HTTP 200、400、200。错误类型应为 `exceed_context_size_error`，前后各生成 8 个 token 且未截断。客户端在第二轮带回历史。每轮须有有效非空 UTF-8 文本（无 U+FFFD）、一个结束原因（`stop` 或 `length`）和末尾的 `[DONE]`。客户端非零退出即失败。文本是否一致、是否复述代号只作记录。

<details>
<summary>展开运行 Python 3 客户端（仅用标准库）</summary>

```bash
python3 - <<'PY'
import http.client, json

def require(ok, message):
    if not ok:
        raise SystemExit(message)

def post(path, body):
    conn = http.client.HTTPConnection("127.0.0.1", 18080, timeout=120)
    try:
        conn.request("POST", path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        reply = conn.getresponse()
        return reply.status, reply.getheader("Content-Type", ""), reply.read().decode("utf-8")
    finally:
        conn.close()

texts = []
for prompt in ("Hello", [42] * 2049, "Hello"):
    req = dict(prompt=prompt, n_predict=8, stream=False, temperature=0, ignore_eos=True, cache_prompt=False)
    status, _, raw = post("/completion", req)
    data = json.loads(raw)
    print(status)
    require(isinstance(data, dict), "Expected a JSON object")
    if isinstance(prompt, list):
        err = data.get("error")
        require(status == 400 and isinstance(err, dict) and err.get("type") == "exceed_context_size_error"
                and err.get("n_prompt_tokens") == 2049 and err.get("n_ctx") == 2048,
                "Expected HTTP 400 for 2049 tokens in a 2048-token slot")
    else:
        require(status == 200 and "error" not in data and data.get("tokens_predicted") == 8
                and data.get("truncated") is False, "Expected eight untruncated tokens")
        texts.append(data["content"])

messages = []
for prompt in ("请记住代号 K3-27。只回复“收到”。", "What was the code? Reply with the code only."):
    messages.append(dict(role="user", content=prompt))
    req = dict(messages=messages, stream=True, temperature=0, max_tokens=24,
               chat_template_kwargs={"enable_thinking": False})
    status, mime, raw = post("/v1/chat/completions", req)
    require(status == 200 and mime.startswith("text/event-stream"), "Expected an HTTP 200 event stream")
    events = [line[5:].strip() for line in raw.splitlines() if line.startswith("data:")]
    require(events and events[-1] == "[DONE]" and events.count("[DONE]") == 1, "Expected one final [DONE]")
    parts, reasons = [], []
    for payload in events[:-1]:
        event = json.loads(payload)
        require("error" not in event, "Error in event stream")
        for choice in event.get("choices", []):
            parts.append((choice.get("delta") or {}).get("content") or "")
            if choice.get("finish_reason") is not None:
                reasons.append(choice["finish_reason"])
    text = "".join(parts)
    require(text.strip() and "\ufffd" not in text, "Empty text or replacement character")
    require(reasons in (["stop"], ["length"]), "Expected one stop or length finish reason")
    print(reasons[0], text)
    messages.append(dict(role="assistant", content=text))

print("same text", texts[0] == texts[1])
print("recalled code", "K3-27" in text)
PY
```

</details>

## 9. CI 覆盖

| 任务 | 触发条件 | 覆盖范围 |
| --- | --- | --- |
| [Host CI](.github/workflows/ci.yml) | 推送到 `main`、PR 或手动 | Ubuntu 与 macOS 模拟双后端，检查核心、插件 ABI、注册表、目标、动态加载及两个设备的 ADD。K3 模拟设备全套检查仅在 Linux 运行 |
| K3 快速 CI | Host CI 通过后 | K3 真机执行核心检查、设备枚举和 `--quick`，无需模型 |
| [K3 深度验收](.github/workflows/spacemit-acceptance.yml) | 推送到 `main` 或手动 | Qwen3 0.6B / 4B Q4_0，默认 TG128。推送时两档均用 `--fast-ppl`，手动可选模型并跑完整模式。有正式基线时另测回归 |

两个主机平台均运行 `flagos-check-spacemit-exec-host`（同步错误与执行器复用）和 `flagos-check-spacemit-exec-spert`（模拟 SPERT、TCM 变化与启动失败）。主机构建启用两个模拟设备并找到 Python 3 时，`ctest -L flagos` 的 9 项检查包括 `flagos-check-spacemit-tool`，Host CI 未单独运行它。无 K3 时按[主机构建示例](README_cn.md#快速体验)运行 CTest 和 ADD，检查用例全部通过且能枚举两个模拟设备。

## 10. 记录与提交结果

在 [CSV 副本](docs/spacemit-k3-test-results.csv)中按模型和用例填一行。符合判据填 `PASS`，执行后不符填 `FAIL`，环境或输入缺失填 `BLOCKED` 并说明原因。复测、CPU 回退、断开和超限等自选项可另加行。自选用例先写明预期结果。

- 记录标签、两份 SHA、`uname -a`、构建参数、实际库路径、插件与输入文件的 `sha256sum`、命令、退出码、实测值和跳过项。
- 快速套件见 `$build/logs-unit/`，模型验收见 `$build/logs-<模型文件名去掉扩展名>/`，服务日志见函数打印的目录。保留 `summary.txt`、原始输出和错误日志。复测会覆盖同名记录。
- 失败时附最小复现命令、预期与实际结果、复现次数。共享前移除私有提示词、路径和凭证。

## 11. 延伸阅读

- [云端 K3 实测、历史对比及复现命令](docs/spacemit-k3-benchmarks.md)
- [实体 K3 的 Qwen4 研究](docs/spacemit-qwen4-results.md)
- [BI-V150 历史服务及模型验收结果](docs/iluvatar-biv150-benchmarks.md)
