# ggml-fl testing guide

## 1. Test scope

This guide targets the pinned `llama.cpp v1.2.0` (`b13368`, with ggml 1.3.0). The checkout check below verifies this pin.

The original FlagOS 2.3 RC (`906bf64`) was qualified on cloud SpacemiT K3 with SPERT 0.7.2 and stock `llama.cpp b13186`. The Iluvatar CoreX provider remains included as a work in progress (WIP). This round used a mock CoreX driver on the host. Qwen4 and BI-V150 hardware tests are outside its scope.

Copy the [results worksheet (Chinese)](docs/spacemit-k3-test-results.csv) and choose tests for the resources you have. Complete section 2 before any K3 test. Check each exit code. A nonzero exit means failure. Save the tested revisions, commands and logs. Leave unselected cases at `NOT RUN`.

The table lists all four GGUF variants tested on cloud K3 for FlagOS 2.3. Choose the variant you have. Accuracy checks also require a text corpus.

| Available resources or goal | Where to start | What to check |
| --- | --- | --- |
| K3 without a model | [Setup](#2-environment-setup) → [Basic checks](#3-basic-checks) → [Operator correctness](#4-operator-correctness) | Device discovery, plugin loading, executors and operators |
| Qwen3-4B GGUF (dense), `Q4_0` or `Q4_K_M` | [Inference](#5-model-inference) → [Accuracy](#6-numerical-accuracy) → [Performance](#7-performance) | Generation, placement, CPU comparisons and throughput at different context depths |
| Qwen3.6-35B-A3B GGUF (MoE), `Q4_0` or `UD-Q4_K_M` | [Inference](#5-model-inference) → [Accuracy](#6-numerical-accuracy) | Generation with lazy memory mapping, placement, CPU comparisons and PP128/TG32 throughput in section 6 |
| Request handling | [Serving and recovery](#8-serving-and-recovery) | Single-slot serving, disconnects, context overflow and streaming chat |
| Linux or macOS without K3 | [CI coverage](#9-ci-coverage) | Simulated devices and host integration |

## 2. Environment setup

Open a dedicated Bash session on a Linux riscv64 K3. Install Git, CMake 3.18 or later, Ninja, Python 3.8 or later and a GCC 15 or later toolchain with SpacemiT IME2 support. The health check in section 8 uses curl.

**SPERT 0.7.2.** If the SDK is already installed under `/usr/local`, keep `sp=/usr/local` below. Otherwise, [download the Linux riscv64 SDK](https://github.com/spacemit-com/spine-runtime/releases/download/0.7.2/spine-runtime.riscv64.0.7.2.tar.gz), verify the archive with `sha256sum`, then run `tar -xzf spine-runtime.riscv64.0.7.2.tar.gz -C "$HOME"` from the download directory. Set `sp="$HOME/spine-runtime.riscv64.0.7.2"` in the build block. Check that `$sp/include/spert.hpp` and `$sp/lib/libspert.so` exist.

Archive SHA-256 `00fc10b33a8cd984e2fe4efed8fb7c3b64292e70fabd3ffb4687eaece332af16`

In a fresh directory, verify the **ggml-fl tag and full commit SHA** supplied for testing. For a tagged checkout, replace both placeholders before running the block. Continue only if it prints `Version OK`. If you received only a commit SHA, use a separate checkout at that revision, run `git submodule update --init --recursive` and verify both repository and submodule SHAs. Skip the tag check in that case.

```bash
tag='REPLACE_WITH_TAG'
expected='REPLACE_WITH_FULL_COMMIT_SHA'
git clone --branch "$tag" --recurse-submodules https://github.com/flagos-ai/ggml-fl.git ggml-fl-qa &&
cd ggml-fl-qa && git rev-parse HEAD && git submodule status --recursive &&
test "$(git rev-parse HEAD)" = "$expected" && test "$(git rev-parse "refs/tags/$tag^{commit}")" = "$expected" &&
test "$(git -C llama.cpp rev-parse HEAD)" = 7b923e60af99239b876f33c192b736623ab573cf && echo 'Version OK'
```

Run the remaining commands from the repository root in the same shell. Adjust `models` and `corpus` and use a fresh build directory. The `unset` command clears the backend path and all variables under the three prefixes so inherited loading, scheduling and diagnostic settings cannot affect the tests. Repeat setup if you switch environments. Keep `GGML_CPU_RISCV64_SPACEMIT` disabled. Once configuration and compilation succeed, run one test at a time. **Archive existing logs before rerunning a case.**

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

## 3. Basic checks

```bash
ldd "$bin/libggml-fl.so"
ldd "$bin/libflagos-provider-spacemit.so"
LD_DEBUG=files "$bin/llama-bench" --list-devices 2> "$build/loader.log"
FLAGOS_SPACEMIT_DISABLE=1 "$bin/flagos-check-spacemit" --expect-none
"$bin/llama-bench" --list-devices
```

**Discovery and recovery.** Both device lists must include `FlagOS:SpacemiT:0`. The intervening check with the device disabled must exit with code 0. Check the plugin path in `loader.log`. The backend must have no direct SPERT dependency. The plugin must load the expected SPERT version. Any `not found` entry fails this check.

**CPU fallback.** With a 4B model available, run this short request. With K3 disabled, the command must generate new text and the log must show CPU execution. Section 6 also checks fallback for a single operator.

```bash
FLAGOS_SPACEMIT_DISABLE=1 "$bin/llama-completion" -m "$dense" -t 8 -no-cnv \
  -p "The capital of France is" -n 8 -lv 4 2>&1 | tee "$build/cpu.log"
```

## 4. Operator correctness

```bash
(cd "$build" && ctest -L flagos --no-tests=error --output-on-failure)
"$bin/test-backend-ops" test -b "$device" -o ADD
python3 "$tools/spacemit_check.py" --build-dir "$build" --quick
```

- **CTest** must list FlagOS tests and pass all of them. For executor, synchronization or fallback failures, save the output of the first failing test.
- **Individual operators.** Rerun the second command with `ADD` replaced by `MUL_MAT_ID`, `ARGSORT`, `FLASH_ATTN_EXT` or `GATED_DELTA_NET` as needed. Confirm the selected backend, exit code 0 and a positive case count with every case passing. A support listing or zero executed cases cannot count as a pass.
- **Quick suite.** Require all `QUICK` checks to pass and exit code 0. The suite covers 40 operators, 5 multi-operator graphs and 3 precision-hint groups. By default the optimized kernels run 48 groups and reference kernels run 47. The reference sweep skips the full `FLASH_ATTN_EXT` matrix but keeps unit cases. Add `--all-ref-ops` to run the full sweep.

## 5. Model inference

Define the `gen` array, then select one generation command. For the other 4B quantization, set `dense` to `$models/Qwen3-4B-Q4_K_M.gguf`. For the other 35B quantization, set `moe` to `$models/Qwen_Qwen3.6-35B-A3B-Q4_0.gguf`. The 35B command uses lazy memory mapping. Check available memory first.

```bash
gen=(-dev "$device" -ngl 99 -t 8 -c 2048 -no-cnv --temp 0 -n 32 -lv 4)
"$bin/llama-completion" -m "$dense" "${gen[@]}" -p "Write one sentence about the moon."
"$bin/llama-completion" -m "$moe" "${gen[@]}" -lm mmap -lzm on -fit off -p "Explain gravity."
```

Require exit code 0, new text after the prompt and logs confirming execution of the model layers on K3. Save the input and output. Mark the test as failed if the process only echoes the prompt, terminates abnormally or falls back to CPU unexpectedly. Inspect the logs.

## 6. Numerical accuracy

Compare K3 with the stock CPU backend using the same GGUF and corpus. Run one command at a time using the `check` array from section 2. To test the other quantization, change the path as described in section 5.

```bash
"${check[@]}" --model "$dense" --ppl-text "$corpus" --fast-ppl
"${check[@]}" --model "$moe" --ppl-text "$corpus" --fast-ppl --lazy-mmap --skip-cache --skip-server
```

Require all `ACCEPTANCE` checks to pass and exit code 0. For default placement, check `model-enabled.err` for all layers and the KV cache on K3 with one graph split per token. Disabling an operator deliberately splits the graph. The 4B run also checks context shifts, four-slot consistency and the Q8_0 KV cache, where attention can run on CPU. Record the skipped cache and server checks for 35B.

| Check | Acceptance criteria |
| --- | --- |
| Perplexity (PPL) | Compare `-fa on` and `-fa auto` separately with the final CPU PPL. An increase above 2% and up to 5% triggers a warning. An increase above 5% fails. A decrease does not fail the check |
| Self-consistency and fallback | The absolute relative PPL difference between automatic and forced attention must be ≤ 2%. After disabling `FLASH_ATTN_EXT`, verify that the graph split count increases and that the absolute relative PPL difference over the first two chunks is ≤ 2% |
| Mean KL divergence (KLD) | Values ≤ 0.05 pass. Record any value above the reference target of 0.01 |

`--fast-ppl` requests four 512-token chunks and skips single-token KLD. Full mode requests eight. Check the actual chunk count in `ppl-disabled.err`, `ppl-enabled.err` and `ppl-enabled-fa-auto.err`, plus `kld-ub1.err` in full mode. A short corpus can silently reduce the count. Mark that coverage `BLOCKED` until you have enough input. The separate disabled-operator comparison intentionally uses two chunks.

The greedy comparison includes the input echoed by `llama-completion`. Character counts describe the common prefix of the two complete stdout strings. Record this observation separately from the accuracy checks.

## 7. Performance

Section 6 already measures PP128 and TG32 from an empty context. Without a corpus, run the following 4B tests directly and mark accuracy as untested. Run the two tests separately. The depth test reuses the build binaries and writes to a fresh `$depth/logs-<model name>/` directory to preserve the section 6 logs.

```bash
depth=$(mktemp -d "$build/depth-XXXXXXXX") &&
ln -s "$bin" "$depth/bin" &&
python3 "$tools/spacemit_check.py" --build-dir "$depth" --model-only --model "$dense" \
  --cpu-threads 8 --bench-gen 32 --skip-cache --skip-server --depth
```

With the 4B Q4_0 model, measure PP512 from an empty context separately.

```bash
"$bin/llama-bench" -m "$models/Qwen3-4B-Q4_0.gguf" -dev "$device" -ngl 99 -t 8 -fa 1 \
  -lm mmap -lzm on -p 512 -n 0 -b 512 -ub 512 -r 3 -o csv
```

- Check the `Rate Summary` and the `bench-*.out` files for both backends. PP measures prompt processing and TG measures generation, in tokens/s. The main test runs 3 repetitions. The script defaults to TG128. This guide uses `--bench-gen 32`. The depth series uses one sample per backend for TG32 at 0, 1024 and 4096 prior tokens and PP512 at 4096. The standalone PP512 test starts at depth 0. Verify the device and workload shape. All expected `avg_ts` values must be present, finite and positive. Without an agreed baseline, record throughput without setting a fixed speed threshold.
- If an approved baseline exists for the same model and workload, add `--perf-baseline approved.json` to the script command. The baseline must contain `pp128` and the selected `tg<N>`. Missing or invalid metrics and rates below 95% of baseline fail the check. CPU rates are for reference.
- Leave baseline saving off during formal acceptance. To save a candidate separately, use `--save-perf-baseline candidate.json`. The script can overwrite this file once the main backend run, requested depth checks and any specified baseline comparisons pass, even if an earlier accuracy or placement check failed. Review the entire run before adopting a candidate.

## 8. Serving and recovery

Stop other inference servers and define the function below. It verifies the prompt file and creates a fresh log directory for each run. Choose the model as in section 5 and run one command at a time. Use the quick grid for 4B and only short requests for 35B.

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

- **Single-slot requests.** Require all `TTFT` checks to pass. Verify full offload, KV placement on K3 and one graph split. Check `ttft.jsonl` for HTTP 200, the expected cached and fresh prompt lengths and the expected decode token count. Record time to first data and inter-token latency. For 35B, record the placement process’s load mode separately. Sample `VmHWM` in `/proc/<server-pid>/status` while each server runs. The tool stops each process without saving its peak memory. The quick grid covers short prompts only. `--decode-depths` changes only the cached depths for decoding. Quick decode runs 2 requests per depth with 32 generated tokens each.
- **Disconnect recovery.** Check both rounds in `ttft.jsonl`. For each `cancelled` row, require `error=null`, `finished_before_close=false` and a close near the requested 500 ms. Confirm the server accepted the long request from its HTTP 200 status line or the matching task in `server-cancel.log`. If data arrived first, repeat that round. A connection failure or missing evidence cannot count as a pass. Each `followup` must return HTTP 200 with `as_asked=true`. Check slot release order in the server log. Recovery alone cannot establish immediate cancellation of computation.

### Context overflow recovery and bilingual streaming chat

Check that port 18080 is free, then start the 4B Q4_0 server. Confirm full offload in the logs. In a second terminal, check that `curl -i http://127.0.0.1:18080/health` returns 200 before running the client below. Stop the server with Ctrl+C when finished.

```bash
LD_LIBRARY_PATH="$sp/lib:$bin" GGML_BACKEND_PATH="$build/bin/libggml-fl.so" \
  "$build/bin/llama-server" -m "$models/Qwen3-4B-Q4_0.gguf" -dev FlagOS:SpacemiT:0 \
  -ngl 99 -t 8 -np 1 -c 2048 --no-context-shift --cache-ram 0 -lv 4 \
  --host 127.0.0.1 --port 18080
```

The short request, the 2049-token overflow request and the repeated short request must return HTTP 200, 400 and 200 in order. Expect `exceed_context_size_error` for the overflow and 8 untruncated tokens for each short request. The client sends the history with the second chat turn. Each stream must contain valid, nonempty UTF-8 text without U+FFFD, one finish reason (`stop` or `length`) and a final `[DONE]`. A nonzero client exit means failure. Record text equality and code recall as observations only.

<details>
<summary>Expand to run the Python 3 client (standard library only)</summary>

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

## 9. CI coverage

| Job | Trigger | Coverage |
| --- | --- | --- |
| [Host CI](.github/workflows/ci.yml) | Push to `main`, pull request or manual dispatch | Ubuntu and macOS simulate both providers. Checks cover the core, plugin ABI, registry, target, dynamic loading and ADD on both devices. Only Linux runs the full simulated K3 device check |
| K3 quick CI | After Host CI passes | Core checks, device enumeration and `--quick` on K3 hardware without a model |
| [K3 deep acceptance](.github/workflows/spacemit-acceptance.yml) | Push to `main` or manual dispatch | Qwen3 0.6B and 4B Q4_0, default TG128. Pushes run both with `--fast-ppl`. Manual dispatch allows model selection and runs the full accuracy checks. An approved baseline enables regression checks |

Both host platforms run `flagos-check-spacemit-exec-host` for synchronization errors and executor reuse and `flagos-check-spacemit-exec-spert` for mock SPERT, TCM changes and launch failures. With both simulated devices enabled and Python 3 detected, the 9 local `ctest -L flagos` checks include `flagos-check-spacemit-tool`. Host CI does not run that Python test. Without K3, follow the [host build example](README.md#see-it-work) to run CTest and ADD. Verify that all cases pass and both simulated devices appear.

## 10. Recording and reporting results

Use one row per model and case in your [CSV copy (Chinese)](docs/spacemit-k3-test-results.csv). Enter `PASS` when the criteria are met, `FAIL` when a completed test misses them, or `BLOCKED` with a reason when the environment or inputs are unavailable. Add rows for reruns and optional cases such as CPU fallback, disconnects and overflow. State the expected result before running a custom case.

- Record the tag, both commit SHAs, `uname -a`, build options, actual library paths, `sha256sum` hashes of the plugin and inputs, commands, exit codes, measurements and skipped checks.
- Find quick-suite logs in `$build/logs-unit/` and acceptance logs in `$build/logs-<model filename without extension>/`. The service function prints each log directory. Keep `summary.txt`, raw output and error logs. Reruns overwrite logs with the same name.
- For failures, include a minimal reproduction command, expected and actual outcomes and how often the failure occurred. Remove private prompts, paths and credentials before sharing.

## 11. Further reading

- [Cloud K3 measurements, historical comparisons and reproduction commands (Chinese)](docs/spacemit-k3-benchmarks.md)
- [Qwen4 on physical K3](docs/spacemit-qwen4-results.md)
- [Historical BI-V150 serving and model acceptance results](docs/iluvatar-biv150-benchmarks.md)
