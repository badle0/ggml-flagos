#!/usr/bin/env python3
# Acceptance run for the SpacemiT provider. Run on the K3; standard library only. It checks:
#   (--build) configure and build build-flagos/; FlagOS Common's checks; flagos-check-spacemit with the device present
#   (with --full: Qwen3-4B's shapes), with the reference kernels on the AI cores and with FLAGOS_SPACEMIT_DISABLE=1 (no
#   device); the plugin loaded through the loader; llama.cpp lists the device; the provider claims exactly ADD, MUL,
#   RMS_NORM, ROPE, SET_ROWS, GET_ROWS (F32, F16, BF16, quantized including IQ4_NL), SWIGLU, MUL_MAT (Q4_0, Q4_1,
#   Q8_0, Q5_0, Q5_K, Q6_K, Q4_K incl. lossless 3-D q4_k_native_32x256, BF16 blocked/plain, and plain F32),
#   FLASH_ATTN_EXT (F16 K and V, head sizes up to 256, QSA kv_rows), CPY (F32 into quantized/BF16 cache types and F32),
#   SCALE (F32, no bias), GATED_DELTA_NET (F32, state side up to 256, chunk-32 IME2 & 10-input replay), SILU, SIGMOID,
#   SOFTPLUS, L2_NORM, SSM_CONV, CONCAT along dimension 0/1, CONT (F32/F16/BF16/I32/I16, including strided/transposed),
#   MUL_MAT_HADAMARD, SOFT_MAX (no mask, sinks or ALiBi), ARGSORT, SUM_ROWS, CLAMP, DIV, MUL_MAT_ID, DUP, FILL
#   (F32 and F16), and the Qwen4 ops REPEAT, ABS, SQRT, SGN, CONV_2D_DW, DSV4_HC_PRE, DSV4_HC_POST,
#   LIGHTNING_INDEXER, TOP_K, TOP_K_MASK, PAD, and ggml_internal_top_k_rows, and test-backend-ops passes for each,
#   the MUL_MAT_PREC_SRC1_* suites, and the multi-op graphs built from them (TOPK_MOE: the router's chain), with the
#   RVV/IME2 kernels and (except FLASH_ATTN_EXT by default, whose reference path is exercised by flagos-check-spacemit
#   in reference mode and Linux Host CI; pass --all-ref-ops to include it) the reference kernels; the benchmark of the
#   check program;
#   a model run with the provider and with FLAGOS_SPACEMIT_DISABLE=1 (the IME kernels quantize activations differently
#   from the CPU, so the text is reported, not compared): every layer, the weights and the KV cache on the provider
#   (IGPU, D3), -fa auto keeping flash attention there (FAIL with llama.cpp's warning if it turns it off, or if the
#   graphs take as many splits as the model has layers, as when the CPU runs attention), and a token in 1 graph split;
#   a Q8_0 KV cache and a context shift with the provider as with the CPU;
#   llama-server (--skip-server leaves it out): every layer and the KV cache on the provider with 4 slots in one unified
#   KV cache, a greedy reply equal to llama-completion's (reusing the provider model run), a follow-up turn and two
#   interleaved conversations (reloaded from the server's prompt cache) each against the same prompt from scratch, KV
#   shifting (--cache-reuse), a follow-up ending in 2 to 8 tokens against the same prompt from scratch; every reply
#   saved in logs/server.json;
#   perplexity with -fa on (combined with 512-token-batch KLD against CPU logits in a single pass when CPU logits are
#   available) and with -fa auto, one-sided <= +5% vs CPU (warn > +2%; cached CPU baseline with --cpu-ppl-cache,
#   4 chunks under --fast-ppl); FLASH_ATTN_EXT disabled by name leaves the provider with 2-chunk PPL within 2% of the
#   enabled run's; mean KLD <= 0.05 against the CPU's logits (512-token batches, and -ub 1 -b 512 unless --fast-ppl);
#   llama-bench rate summary table (pp128, tg<N>, optional --depth tg32/pp512) with < 0.95x throughput regression gate
#   (--perf-baseline / --save-perf-baseline / --perf-floor) and thermal check.
#   --depth: after the other llama-bench runs, tg32 at depths 0, 1024 and 4096 and pp512 at depth 4096 for the same
#   modes; FAIL if the provider's runs miss one
# Usage: spacemit_check.py [--build] [--build-dir DIR] [--model GGUF] [--ppl-text FILE]
#                          [--skip-support] [--depth] [--skip-server] [--skip-cache] [--lazy-mmap]
#                          [--ppl-tol F] [--ppl-warn F] [--kld-limit F] [--fast-ppl] [--cpu-threads N]
#                          [--cpu-ppl-cache DIR] [--bench-gen N] [--perf-baseline JSON] [--save-perf-baseline JSON]
#                          [--perf-floor F] [--cooldown-s SEC] [--cooldown-temp C] [--quick | --model-only]
import argparse
import csv
import hashlib
import http.client
import io
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
DEVICE = "FlagOS:SpacemiT:0"
# the upstream release this tree is merged from: change it with the base
UI_VERSION = "b13186"
ANSI = re.compile(r"\x1b\[[0-9;]*m")
# the ops the provider claims (GLU cases are named by their GLU op), and the test-backend-ops graphs that chain them
OPS = ["ADD", "MUL", "RMS_NORM", "ROPE", "SET_ROWS", "GET_ROWS", "SWIGLU", "MUL_MAT", "FLASH_ATTN_EXT", "CPY", "SCALE",
       "GATED_DELTA_NET", "SILU", "SIGMOID", "SOFTPLUS", "L2_NORM", "SSM_CONV", "CONCAT", "CONT",
       "MUL_MAT_HADAMARD", "SOFT_MAX", "ARGSORT", "SUM_ROWS", "CLAMP", "DIV", "MUL_MAT_ID", "DUP", "FILL",
       "REPEAT", "ABS", "SQRT", "SGN", "CONV_2D_DW", "DSV4_HC_PRE", "DSV4_HC_POST", "LIGHTNING_INDEXER", "TOP_K",
       "TOP_K_MASK", "PAD", "ggml_internal_top_k_rows"]
GRAPHS = ["RMS_NORM_MUL_ADD", "ADD_RMS_NORM", "RMS_NORM_MUL_ROPE", "ROPE_SET_ROWS", "TOPK_MOE"]
# Named precision-hint MUL_MAT suites claimed in support() via CASE_OPS; test-backend-ops matches plain
# [A-Z0-9_]+ filter entries strictly by exact name, so -o MUL_MAT does not execute them.
PREC_CASES = ["MUL_MAT_PREC_SRC1_BF16", "MUL_MAT_PREC_SRC1_BF16_SRC0", "MUL_MAT_PREC_SRC1_F32"]
# test-backend-ops cases named apart from the op the support listing asks about: MUL_MAT with precision hints;
# CONV_1D_DW, whose output is a RESHAPE (an empty op, which every device takes) of a MUL_MAT; and IM2COL_3D, whose
# view cases with ne_input[3]=3, v=1, IC=3 yield an empty 0-element output tensor (claimed via ggml_is_empty)
CASE_OPS = {"MUL_MAT_PREC_SRC1_BF16": "MUL_MAT", "MUL_MAT_PREC_SRC1_BF16_SRC0": "MUL_MAT",
            "MUL_MAT_PREC_SRC1_F32": "MUL_MAT", "CONV_1D_DW": None, "IM2COL_3D": None}
results = []
warnings_count = 0
summary = None  # <logs>/summary.txt: every line printed by report and info (the terminal's scrollback is short)
cooldown_s = 0.0
cooldown_temp = 0.0
cooldown_armed = False


def say(line):
    print(line, flush=True)
    if summary is not None:
        summary.write(line + "\n")
        summary.flush()


def report(name, ok, detail):
    results.append(ok)
    say(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def warn(name, detail):
    global warnings_count
    warnings_count += 1
    say(f"[WARN] {name}: {detail}")


def info(name, detail):
    say(f"[INFO] {name}: {detail}")


def read_soc_temp_c():
    """Return max SoC thermal zone temperature in Celsius (Linux only), or None."""
    temps = []
    tz_root = Path("/sys/class/thermal")
    if tz_root.is_dir():
        for p in tz_root.glob("thermal_zone*/temp"):
            try:
                raw = float(p.read_text().strip())
                temps.append(raw / 1000.0 if raw > 200.0 else raw)
            except (OSError, ValueError):
                pass
    return max(temps) if temps else None


def maybe_cooldown(label=""):
    """Pause between heavy llama-* sub-runs when --cooldown-s or --cooldown-temp is set."""
    global cooldown_armed
    if cooldown_s <= 0.0 and cooldown_temp <= 0.0:
        return
    if not cooldown_armed:
        cooldown_armed = True
        return
    t0 = read_soc_temp_c()
    t0_s = f"{t0:.1f} C" if t0 is not None else "n/a"
    if cooldown_s > 0.0:
        info("cooldown", f"sleeping {cooldown_s:g} s before {label or 'next run'} (SoC {t0_s})")
        time.sleep(cooldown_s)
    if cooldown_temp > 0.0:
        waited = 0
        while waited < 120:
            tc = read_soc_temp_c()
            if tc is None or tc <= cooldown_temp:
                break
            info("cooldown", f"SoC {tc:.1f} C > {cooldown_temp:.1f} C, waiting 10 s ({waited}/120 s)")
            time.sleep(10)
            waited += 10
        tf = read_soc_temp_c()
        if tf is not None:
            info("cooldown", f"resuming {label or 'next run'} at SoC {tf:.1f} C")


def run(cmd, log, env_extra=None, env_drop=(), timeout=900):
    """Run cmd, write stdout and stderr to log files, return (returncode, stdout, stderr)."""
    if cmd and Path(cmd[0]).name.startswith("llama-"):
        maybe_cooldown(Path(log).name)
    env = {k: v for k, v in os.environ.items() if k not in env_drop}
    env.update(env_extra or {})
    try:
        p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, env=env, timeout=timeout,
                           errors="replace")
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc, out, err = -1, e.stdout or "", e.stderr or ""
        out = out if isinstance(out, str) else out.decode(errors="replace")
        err = (err if isinstance(err, str) else err.decode(errors="replace")) + f"\ntimeout after {timeout} s\n"
    except FileNotFoundError:
        rc, out, err = -1, "", f"not found: {cmd[0]}\n"
    Path(f"{log}.out").write_text(out)
    Path(f"{log}.err").write_text(err)
    return rc, out, err


def last_line(text):
    lines = text.strip().splitlines()
    return lines[-1] if lines else "no output"


def read_log(log):
    """The stdout lines run() wrote for this log, or none if the file is not there."""
    try:
        return Path(f"{log}.out").read_text().splitlines()
    except OSError:
        return []


def build(bdir, logs, spert_dir):
    gen = ["-G", "Ninja"] if shutil.which("ninja") else []
    cfg = ["cmake", "-S", str(REPO), "-B", str(bdir), *gen, "-DCMAKE_BUILD_TYPE=Release", "-DGGML_FLAGOS=ON",
           "-DGGML_FLAGOS_SPACEMIT=ON", "-DGGML_FLAGOS_ILUVATAR=OFF", "-DLLAMA_BUILD_UI=OFF"]
    if spert_dir:
        cfg.append(f"-DFLAGOS_SPACEMIT_SPERT_DIR={spert_dir}")
    # the server's page is the base's prebuilt one. HF_UI_VERSION names it at configure time; without it this fork's
    # commit count would name another release's. LLAMA_BUILD_UI=OFF (upstream's default) because a build directory
    # configured on the old base holds ON, which builds the page with npm where there is one
    rc, out, err = run(cfg, logs / "configure", env_extra={"HF_UI_VERSION": UI_VERSION}, timeout=600)
    enabled = next((ln for ln in out.splitlines() if "enabling SpacemiT K3 provider" in ln), "")
    report("configure", rc == 0 and bool(enabled), enabled.replace("-- ", "") if enabled else f"rc={rc}: {last_line(err)}")
    if rc != 0:
        return False
    targets = ["ggml-flagos", "flagos-check-provider", "flagos-check-target",
               "flagos-check-registry", "flagos-check-spacemit", "test-backend-ops", "llama-completion", "llama-bench",
               "llama-perplexity", "llama-server"]
    rc, out, err = run(["cmake", "--build", str(bdir), "--target", *targets], logs / "build", timeout=3600)
    errors = [ln for ln in (out + err).splitlines() if "error:" in ln or "FAILED" in ln]
    report("build", rc == 0 and not errors, f"rc={rc}, {len(errors)} error lines" + (f": {errors[0][:120]}" if errors else ""))
    return rc == 0


def tcm_tool(tcm_dir, name):
    """Shared helper for sibling tools (spacemit_ttft.py, spacemit_head2head.py)."""
    if not tcm_dir:
        return None
    path = Path(tcm_dir) / name
    return str(path) if path.is_file() and os.access(path, os.X_OK) else None


def check_spacemit(bdir, logs, name, log, args, env_extra=None, timeout=300):
    # a hang here means tiles did not stop together after a failure
    rc, out, err = run([str(bdir / "bin" / "flagos-check-spacemit"), "--expect-device", *args], logs / log,
                       env_extra=env_extra, timeout=timeout)
    detail = "; ".join(ln for ln in out.splitlines()
                       if ln.startswith(("device", "flagos ", "loader ", "ops ", "abi_v4 ", "matmul   Q4_0",
                                         "matmul   Q4_1", "matmul   Q8_0", "matmul   Q6_K", "q6comp ", "q4_k ",
                                         "gemv ", "rows ", "cache ", "attn ", "layer", "qwen4 ", "qwen4-2a ", "stream ")))
    fails = [ln for ln in err.splitlines() if ln.startswith("FAIL") or "timeout" in ln]
    report(name, rc == 0, detail if rc == 0 else "; ".join(fails[:3]) or last_line(err))
    for ln in out.splitlines():
        if ln.startswith("info "):
            info(name, ln[len("info "):].strip())


def check_tools(bdir, logs):
    for tool in ["provider", "target", "registry"]:
        rc, out, err = run([str(bdir / "bin" / f"flagos-check-{tool}")], logs / f"check-{tool}")
        report(f"flagos-check-{tool}", rc == 0, last_line(out) if rc == 0 else f"{last_line(err or out)} (rc={rc})")
    check_spacemit(bdir, logs, "flagos-check-spacemit (device present, Qwen3-4B shapes)", "check-spacemit", ["--full"],
                   timeout=900)
    # the same with the reference kernels on the AI cores: tells a kernel error from a tiling error
    check_spacemit(bdir, logs, "flagos-check-spacemit (reference kernels)", "check-spacemit-reference", [],
                   env_extra={"GGML_FLAGOS_KERNEL_VARIANTS": "0"}, timeout=900)
    # S1 step 1: the core reaches the device through a plugin table it loaded with dlopen; the check program's loader
    # line names the library it came from
    loader = next((ln for ln in read_log(logs / "check-spacemit") if ln.startswith("loader ")), "")
    path = loader[len("loader "):].split(": api ", 1)[0].strip()
    report("plugin loaded through the loader", bool(path) and Path(path).is_file(), loader or "no loader line")
    rc, out, _ = run([str(bdir / "bin" / "flagos-check-spacemit"), "--expect-none"], logs / "check-spacemit-disabled",
                     env_extra={"FLAGOS_SPACEMIT_DISABLE": "1"})
    report("flagos-check-spacemit (FLAGOS_SPACEMIT_DISABLE=1)", rc == 0, "device absent" if rc == 0 else f"rc={rc}")


def list_devices(bdir, logs):
    rc, out, err = run([str(bdir / "bin" / "llama-completion"), "--list-devices"], logs / "list-devices")
    line = next((ln.strip() for ln in (out + err).splitlines() if DEVICE in ln), "")
    report("llama.cpp device list", bool(line), line or f"{DEVICE} not listed (rc={rc})")


def support(bdir, logs):
    rc, out, _ = run([str(bdir / "bin" / "test-backend-ops"), "support", "-b", DEVICE], logs / "support", timeout=1800)
    lines = ANSI.sub("", out).splitlines()
    claimed = [ln.strip() for ln in lines if ln.rstrip().endswith(" SUPPORTED") and "NOT SUPPORTED" not in ln]
    n_no = sum("NOT SUPPORTED" in ln for ln in lines)
    ops = sorted({CASE_OPS.get(n, n) for n in (ln.split("(")[0] for ln in claimed)} - {None})
    report("test-backend-ops support", rc == 0 and set(ops) == set(OPS),
           f"{len(claimed)} op cases claimed ({', '.join(ops) or 'none'}), {n_no} not claimed (rc={rc})")


def op_test(bdir, logs, op, env_extra=None, tag=""):
    """test-backend-ops for one op name; returns (ok, summary)."""
    rc, out, _ = run([str(bdir / "bin" / "test-backend-ops"), "test", "-o", op, "-b", DEVICE],
                     logs / f"test-{op.lower()}{tag}", env_extra=env_extra, timeout=1800)
    clean = ANSI.sub("", out)
    passed = re.search(r"(\d+)/(\d+) tests passed", clean)
    verdict = re.search(rf"Backend {re.escape(DEVICE)}: (\w+)", clean)
    ok = rc == 0 and passed is not None and passed.group(1) == passed.group(2) and int(passed.group(2)) > 0
    return ok, f"{passed.group(0) if passed else 'no summary'}, {verdict.group(1) if verdict else '?'} (rc={rc})"


# FLASH_ATTN_EXT has 2,381 cases (including kv_rows) whose scalar reference sweep exceeds 15-30 min on K3; its
# reference path is still exercised by flagos-check-spacemit (reference kernels) and Linux Host CI (unit shapes).
# Pass --all-ref-ops to include FLASH_ATTN_EXT in the full reference test-backend-ops sweep.
REF_SKIP_OPS = {"FLASH_ATTN_EXT"}


def op_correctness(bdir, logs, skip_ref_ops=False, all_ref_ops=False):
    suites = OPS + PREC_CASES + GRAPHS
    for op in suites:
        report(f"test-backend-ops {op}", *op_test(bdir, logs, op))
    if skip_ref_ops:
        info("test-backend-ops, reference kernels", "skipped (--skip-ref-ops)")
        return
    ref_suites = suites if all_ref_ops else [op for op in suites if op not in REF_SKIP_OPS]
    skipped = [op for op in suites if op not in ref_suites]
    # the same with the reference kernels on the AI cores, in one line
    failed = [op for op in ref_suites
              if not op_test(bdir, logs, op, {"GGML_FLAGOS_KERNEL_VARIANTS": "0"}, "-reference")[0]]
    note = f" (skipped {', '.join(skipped)}; unit shapes covered by flagos-check-spacemit reference)" if skipped else ""
    report("test-backend-ops, reference kernels", not failed,
           f"{len(ref_suites) - len(failed)}/{len(ref_suites)} ops pass{note}" +
           (f"; failed: {', '.join(failed)}" if failed else ""))


def bench(bdir, logs):
    rc, out, err = run([str(bdir / "bin" / "flagos-check-spacemit"), "--expect-device", "--bench"], logs / "bench",
                       timeout=900)
    lines = [ln.split("bench", 1)[1].strip() for ln in out.splitlines() if ln.startswith("bench")]
    report("benchmark ran", rc == 0 and len(lines) >= 3, f"rc={rc}" + ("" if rc == 0 else f": {last_line(err)}"))
    for ln in lines:
        info("benchmark", ln)


def tokens_per_second(log):
    # the generation line, not "prompt eval time"
    m = re.search(r"(?<!prompt )eval time =.*?([0-9.]+) tokens per second", log)
    return float(m.group(1)) if m else None


FA_ENABLED = "Flash Attention enabled"
FA_DISABLED = "Flash Attention not supported, set to disabled"


def flash_attn_auto(log):
    """Outcome of -fa auto (src/llama-context.cpp resolve_fused_ops) in the last context the log creates: ("enabled"
    or "disabled", its log lines), or (None, "") if the log has no such check (flash attention set explicitly, or the
    run failed before it)."""
    lines = [ln.strip() for ln in ANSI.sub("", log).splitlines()]
    # the memory fit pass (common/fit.cpp) creates a context of its own first, logged from -lv 5: the last outcome counts
    last = max((i for i, ln in enumerate(lines) if ln.endswith((FA_ENABLED, FA_DISABLED))), default=None)
    if last is None:
        return None, ""
    if lines[last].endswith(FA_ENABLED):
        return "enabled", lines[last]
    # the warning before it names the devices of the layer and of the op
    why = next((ln for ln in reversed(lines[:last]) if "Flash Attention is assigned to device" in ln), "")
    return "disabled", "; ".join(ln for ln in (why, lines[last]) if ln)


# the scheduler's reserve line (src/llama-context.cpp, sched_reserve): "splits = S" when the prompt and the 1-token
# graphs agree in every count, else "splits = S_pp / S_tg"
RESERVE_SPLITS = re.compile(r"graph(?: \(pp bs=\d+, tg bs=\d+\))?: nodes = \d+(?: / \d+)?, splits = (\d+)(?: / (\d+))?")


def graph_splits(log):
    """Splits of each reserve in the log, in order: [n] if the prompt graph and the 1-token graph take as many, else
    [prompt graph's, 1-token graph's]."""
    return [[int(pp)] if tg in ("", pp) else [int(pp), int(tg)] for pp, tg in RESERVE_SPLITS.findall(log)]


def splits_per_token(log):
    """Graph splits of the 1-token graph in the last context the log creates, or None."""
    found = graph_splits(log)
    return found[-1][-1] if found else None


def attention_on_provider(log, rc):
    """(ok, detail): -fa auto kept flash attention in the last context the log creates, and its graphs (batch and 1
    token) take fewer splits than the model has layers. "enabled" alone holds as well when the provider declines the
    model's FLASH_ATTN_EXT and the CPU runs it (the node's device is then its layer's), which splits every layer in two
    (M2c.2: 74 per Qwen3-4B token)."""
    state, fa_lines = flash_attn_auto(log)
    found = graph_splits(log)
    splits = found[-1] if found else []
    m = re.search(r"print_info: n_layer\s+=\s+(\d+)", log)
    layers = int(m.group(1)) if m else None
    ok = state == "enabled" and bool(splits) and layers is not None and max(splits) < layers
    return ok, (f"{fa_lines or f'no flash-attention check in the log (rc={rc})'}; graph splits "
                f"{'/'.join(map(str, splits)) or '?'}, layers {layers or '?'}")


def model_run(bdir, logs, model, lazy_mmap=False):
    if not Path(model).is_file():
        report("model run", False, f"model not found: {model}")
        return None
    extra_args = ["--load-mode", "mmap", "--lazy-mode", "on", "-fit", "off"] if lazy_mmap else []
    cmd = [str(bdir / "bin" / "llama-completion"), "-m", model, *extra_args, "-p", SERVER_PROMPT_A, "-n", "32",
           "--temp", "0", "-no-cnv", "-t", "8", "-c", "4096", "-lv", "4"]
    rc_on, text_on, log_on = run(cmd, logs / "model-enabled", env_drop=("FLAGOS_SPACEMIT_DISABLE",))
    rc_off, text_off, log_off = run(cmd, logs / "model-disabled", env_drop=("GGML_BACKEND_PATH",))
    report("model runs", rc_on == 0 and rc_off == 0, f"rc enabled={rc_on}, disabled={rc_off}")
    # the IME kernels quantize activations differently from the CPU, so greedy text may drift; perplexity decides
    same = next((i for i, (a, b) in enumerate(zip(text_on, text_off)) if a != b), min(len(text_on), len(text_off)))
    info("model output", "identical to the CPU" if text_on == text_off else f"differs from the CPU after {same} characters")
    info("text", " ".join(text_on.split())[:90])

    placed = [f"{m.group(1)} {m.group(2)} MiB" for m in
              re.finditer(r"FlagOS:SpacemiT\S*\s+(model|KV|compute) buffer size\s*=\s*([0-9.]+)", log_on)
              if float(m.group(2)) > 0]
    splits = [["/".join(map(str, s)) for s in graph_splits(log)] for log in (log_on, log_off)]
    speed = [tokens_per_second(log) for log in (log_on, log_off)]
    # IGPU (D3): llama.cpp offloads every layer, weights, and KV cache in the provider's buffers
    off = re.findall(r"offloaded (\d+)/(\d+) layers", ANSI.sub("", log_on))
    has_model = any(p.startswith("model") for p in placed)
    kv = any(p.startswith("KV") for p in placed)
    report("every layer and the KV cache on the provider", bool(off) and off[-1][0] == off[-1][1] and has_model and kv,
           (f"offloaded {off[-1][0]}/{off[-1][1]} layers" if off else "no offload line") +
           f"; {', '.join(placed) or 'no provider buffers in use'}")
    # the run leaves -fa at its default, auto; llama.cpp keeps flash attention on the provider, whose device is the
    # layer's under IGPU
    report("-fa auto keeps flash attention on the provider", *attention_on_provider(log_on, rc_on))
    # the token embedding's lookup too runs on the provider (get_rows.quant)
    n_split = splits_per_token(log_on)
    report("a token takes 1 graph split", n_split == 1,
           f"per token with the provider {n_split}; enabled {splits[0]}, disabled {splits[1]}")
    info("generation speed", f"enabled {speed[0]} t/s, disabled {speed[1]} t/s")
    return rc_on, text_on, log_on


def generated_tokens(log):
    """Tokens llama-completion generated after the first: its "eval time = ... / N runs" (not "prompt eval time")."""
    found = re.findall(r"(?<!prompt )eval time =\s+[0-9.]+ ms /\s+(\d+) runs", log)
    return int(found[-1]) if found else None


def cache_runs(bdir, logs, model, lazy_mmap=False):
    """The two settings that aborted with the KV cache in the provider's buffer before the provider wrote it
    (structural-experiments.md E2-neg, F8), each with the provider and with FLAGOS_SPACEMIT_DISABLE=1: a Q8_0 KV cache
    (its SET_ROWS on the provider, the attention over it on the CPU) and a context shift (the K cache rotated in place,
    ROPE on F16). -c 256 with 400 tokens to generate makes llama-completion shift the context; it reports 399 evals."""
    if not Path(model).is_file():
        report("KV cache runs", False, f"model not found: {model}")
        return
    extra_args = ["--load-mode", "mmap", "--lazy-mode", "on", "-fit", "off"] if lazy_mmap else []
    cmd = [str(bdir / "bin" / "llama-completion"), "-m", model, *extra_args, "-p", "The capital of France is", "--temp", "0",
           "-no-cnv", "-t", "8", "-lv", "4"]
    for tag, label, args in (
            ("q8", "Q8_0 KV cache", ["-n", "32", "-c", "512", "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on"]),
            ("shift", "context shift", ["-n", "400", "--ignore-eos", "-c", "256", "--context-shift"])):
        rc_on, text_on, log_on = run([*cmd, *args], logs / f"cache-{tag}-enabled",
                                     env_drop=("FLAGOS_SPACEMIT_DISABLE",))
        rc_off, text_off, log_off = run([*cmd, *args], logs / f"cache-{tag}-disabled",
                                        env_drop=("GGML_BACKEND_PATH",))
        if tag == "q8":
            report(f"{label} runs", rc_on == 0 and rc_off == 0, f"rc enabled={rc_on}, disabled={rc_off}")
            info(f"{label} generation speed",
                 f"enabled {tokens_per_second(log_on)} t/s, disabled {tokens_per_second(log_off)} t/s")
        else:
            n_on, n_off = generated_tokens(log_on), generated_tokens(log_off)
            report(f"{label} runs", rc_on == 0 and n_on == 399,
                   f"rc enabled={rc_on}, disabled={rc_off}; evals after the first token: enabled {n_on}, "
                   f"disabled {n_off}")
        same = next((i for i, (a, b) in enumerate(zip(text_on, text_off)) if a != b), min(len(text_on), len(text_off)))
        info(f"{label} output",
             "identical to the CPU" if text_on == text_off else f"differs from the CPU after {same} characters")


# the server check (plan.md, "The server check, the baseline before S2" and "The server check, the fix after the first
# K3 run"): the prompts and the reply names
SERVER_PROMPT_A = "The capital of France is"
# the follow-ups ask for a name their first sentence gives, so the first token is confident (on an unsure token the
# reused and scratch turns differ most: the first K3 run's B, plan.md)
SERVER_B1 = ("Tom has a red bicycle and a cat. The cat is called Luna.\nQ: What colour is the bicycle?\nA: Red\n"
             "Q: What does Tom have?\nA:")
SERVER_B2 = "\nQ: What is the cat called?\nA:"
SERVER_X1 = ("The red car belongs to Oscar and the blue car belongs to Mia.\nQ: Who owns the red car?\nA: Oscar\n"
             "Q: What colour is Oscar's car?\nA:")
SERVER_X2 = "\nQ: Who owns the blue car?\nA:"
SERVER_Y1 = ("Anna has two cats and a dog. The dog is called Max.\nQ: How many cats does Anna have?\nA: Two\n"
             "Q: How many dogs does Anna have?\nA:")
SERVER_Y2 = "\nQ: What is the dog called?\nA:"
# the server gives D2 the slot holding D1 only if their common prefix is more than SERVER_SLOT_SIMILARITY of D2's
# tokens (hence the header line); every part ends with a newline, so the kept part tokenizes the same after either
SERVER_D = ["Minutes of the garden club meeting, Tuesday evening in the village hall. Present: Anna, Ben, Carla, David "
            "and Emma. Apologies: Frank.\n",
            "Item one: the budget for next year is due on Friday, and the report must be sent to the board "
            "before then.\n",
            "Item two: my favourite colour is green and my sister's favourite colour is blue; we both like the sea and "
            "long walks in the hills on Sundays.\n",
            "Question: What is my favourite colour? Answer:"]
SERVER_E = " ".join(["The quick brown fox jumps over the lazy dog."] * 50)
# F2 ends in 2 to 8 tokens, the calls the KV-head split takes by default (plan.md, "S2 spec", step 0): F1's one reply
# token, which the server does not decode, and the 3 tokens of SERVER_F2. The list makes the first token confident
SERVER_F1 = "Pets:\nCat: Luna\nDog: Rex\nBird: Kiwi\n\nPets:\nCat:"
SERVER_F2 = "\nDog:"
# checks 3, 4 and 6: the first token's KL divergence of the reused turn from scratch at most this (plan.md, the fix
# after the first K3 run: above every legitimate figure measured, 0.0369 at most, and the KLD runs' per-token 99.9%
# points, 0.033 to 0.075; below every lost context the guard does not catch, 0.51 at least)
SERVER_KLD_LIMIT = 0.1
# llama-server's --slot-prompt-similarity default (common/common.h:677; tools/server/server-context.cpp:1604-1678),
# which the runner does not set
SERVER_SLOT_SIMILARITY = 0.1
# the errors of a request or a /health poll (URLError and HTTPError are OSErrors, a bad reply a ValueError)
HTTP_ERRORS = (OSError, ValueError, KeyError, http.client.HTTPException)


def server_post(url, path, body, timeout=600):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def server_wait(srv, url, timeout=600):
    """(seconds, "") once GET /health answers {"status": "ok"}, or (None, why) if the server exits or the time runs out.
    It answers 503 while the model loads."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        if srv.poll() is not None:
            return None, f"llama-server exited with rc={srv.returncode} before it was ready"
        try:
            with urllib.request.urlopen(url + "/health", timeout=5) as r:
                if json.loads(r.read()).get("status") == "ok":
                    return time.time() - t0, ""
        except HTTP_ERRORS:
            pass
        time.sleep(1)
    return None, f"/health not ok after {timeout} s"


def server_requests(url, replies):
    """The check's requests in order, each reply's content, first-token top_logprobs and timings saved in replies under
    its name. No id_slot: the server chooses the slot, so the interleaved conversations are reloaded from its prompt
    cache. Returns ("", (common prefix of D's two prompts, D2's length), in tokens) or (error, None); after an error the
    later requests are not sent."""
    current = [""]

    def ask(name, prompt, n_predict, cache_prompt, n_probs=0):
        current[0] = name
        body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0, "cache_prompt": cache_prompt}
        if n_probs:
            body["n_probs"] = n_probs
        r = server_post(url, "/completion", body)
        probs = r.get("completion_probabilities") or []
        replies[name] = {"content": r["content"], "top_logprobs": probs[0].get("top_logprobs") if probs else None,
                         "timings": r.get("timings", {})}
        return r["content"]

    try:
        # A: a fresh server against llama-completion
        ask("A", SERVER_PROMPT_A, 32, False)
        # B: a follow-up turn reusing the slot's cache, then the same prompt from scratch
        p2 = SERVER_B1 + ask("B1", SERVER_B1, 12, True, 5) + SERVER_B2
        ask("B2", p2, 12, True, 5)
        ask("B2-scratch", p2, 12, False, 5)
        # C: two conversations interleaved; each new task saves the other slot to the prompt cache and clears it
        x2 = SERVER_X1 + ask("C-x1", SERVER_X1, 12, True, 5) + SERVER_X2
        y2 = SERVER_Y1 + ask("C-y1", SERVER_Y1, 12, True, 5) + SERVER_Y2
        ask("C-x2", x2, 12, True, 5)
        ask("C-y2", y2, 12, True, 5)
        ask("C-x2-scratch", x2, 12, False, 5)
        ask("C-y2-scratch", y2, 12, False, 5)
        # D: KV shifting, a cached A+B+C+Q then A+C+Q
        d1, d2 = "".join(SERVER_D), SERVER_D[0] + "".join(SERVER_D[2:])
        ask("D1", d1, 12, True, 5)
        ask("D2", d2, 12, True, 5)
        # E: about 500 prompt tokens, for the time to the first token and per token
        ask("E", SERVER_E, 32, False)
        # F: a follow-up ending in 2 to 8 tokens, then the same prompt from scratch; last, so that A to E do not change
        f2 = SERVER_F1 + ask("F1", SERVER_F1, 1, True, 5) + SERVER_F2
        ask("F2", f2, 12, True, 5)
        ask("F2-scratch", f2, 12, False, 5)
        # D's common prefix as the server counts its prompt (with BOS)
        current[0] = "tokenize"
        t1, t2 = (server_post(url, "/tokenize", {"content": p, "add_special": True})["tokens"] for p in (d1, d2))
        prefix = next((i for i, (a, b) in enumerate(zip(t1, t2)) if a != b), min(len(t1), len(t2)))
        return "", (prefix, len(t2))
    except HTTP_ERRORS as e:
        return f"request {current[0]} failed: {e}", None


def first_probs(reply):
    """{token id: (probability, token text)} of the first token's top_logprobs, or None."""
    probs = (reply or {}).get("top_logprobs") or []
    if not probs:
        return None
    return {t["id"]: (math.exp(t["logprob"]), t["token"]) for t in probs}


def first_kld(p, q):
    """(KL(p || q), shared): over the token ids both dicts hold (shared of them), plus one bucket per distribution for
    the rest of its mass. Merging tokens never raises a KL divergence, so this bounds the full one from below; a token
    that leaves one list moves its mass into the rest, where the bound does not see it (hence the guard in
    server_reuse)."""
    ids = p.keys() & q.keys()
    rest_p, rest_q = (max(1 - sum(d[i][0] for i in ids), 1e-9) for d in (p, q))
    kld = sum(p[i][0] * math.log(p[i][0] / q[i][0]) for i in ids) + rest_p * math.log(rest_p / rest_q)
    return kld, len(ids)


def server_reuse(replies, reused, scratch, why):
    """(ok, detail): the turn that reused the cache (cache_n > 0) against the same prompt from scratch (cache_n 0): each
    first token's top token among the other's top_logprobs, and first_kld(scratch, reused) at most SERVER_KLD_LIMIT."""
    a, b = replies.get(reused), replies.get(scratch)
    if a is None or b is None:
        return False, f"no reply {reused if a is None else scratch}: {why or 'not sent'}"
    ca, cb = a["timings"].get("cache_n"), b["timings"].get("cache_n")
    pa, pb = first_probs(a), first_probs(b)
    detail = (f"{reused} cache_n {ca}, prompt_n {a['timings'].get('prompt_n')}; {scratch} cache_n {cb}, prompt_n "
              f"{b['timings'].get('prompt_n')}")
    if pa is None or pb is None:
        return False, f"{detail}; no top_logprobs in {reused if pa is None else scratch}"
    ta, tb = (max(d, key=lambda i: d[i][0]) for d in (pa, pb))
    kld, shared = first_kld(pb, pa)
    guard = [f"; {name}'s top token {mine[top][1]!r} not in {other}'s top {len(theirs)}"
             for name, mine, top, other, theirs in ((reused, pa, ta, scratch, pb), (scratch, pb, tb, reused, pa))
             if top not in theirs]
    ok = (ca or 0) > 0 and cb == 0 and not guard and kld <= SERVER_KLD_LIMIT
    return ok, (f"{detail}; top-1 {pa[ta][1]!r} {pa[ta][0]:.4f} / {pb[tb][1]!r} {pb[tb][0]:.4f}; KLD {kld:.6f} over "
                f"{shared} shared tokens and the rest (limit {SERVER_KLD_LIMIT})" + "".join(guard))


def server_checks(bdir, logs, model, lazy_mmap=False, ref_run=None):
    """llama-server on the provider through the paths single-user clients use: its default 4 slots in one unified KV
    cache, a follow-up turn reusing the cache, conversations reloaded from its host-RAM prompt cache, KV shifting
    (--cache-reuse 16), a follow-up ending in 2 to 8 tokens; every reply saved in logs/server.json. Reuses ref_run
    from model_run() for llama-completion parity when supplied. A missing binary or model, or a server that does not
    come up, fails every check."""
    names = ["llama-server: every layer and the KV cache on the provider, 4 slots in one unified KV cache",
             "llama-server's greedy reply is llama-completion's",
             "llama-server: a follow-up turn reusing its cache matches the turn from scratch",
             "llama-server: interleaved conversations reload from the prompt cache and match from scratch",
             "llama-server: KV shifting (--cache-reuse) runs on the provider",
             "llama-server: a follow-up ending in 2 to 8 tokens matches the turn from scratch"]
    server = bdir / "bin" / "llama-server"
    problem = (f"not found: {server}" if not server.is_file() else
               f"model not found: {model}" if not Path(model).is_file() else "")
    if problem:
        for name in names:
            report(name, False, problem)
        return
    extra_args = ["--load-mode", "mmap", "--lazy-mode", "on", "-fit", "off"] if lazy_mmap else []
    # reuse model_run()'s provider output when available; otherwise run llama-completion before starting the server
    if ref_run is not None:
        rc_ref, ref_out, ref_err = ref_run
    else:
        rc_ref, ref_out, ref_err = run([str(bdir / "bin" / "llama-completion"), "-m", model, *extra_args, "-p",
                                        SERVER_PROMPT_A, "-n", "32", "--temp", "0", "-no-cnv", "-t", "8", "-c", "4096"],
                                       logs / "server-reference",
                                       env_drop=("FLAGOS_SPACEMIT_DISABLE",))
    # the environment of the model runs, as run() builds it
    env = {k: v for k, v in os.environ.items() if k != "FLAGOS_SPACEMIT_DISABLE"}
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    replies, up_s, failure, d_tokens = {}, None, "", None
    log_path = logs / "server.log"
    with open(log_path, "w") as log:
        srv = None
        try:
            maybe_cooldown("llama-server")
            srv = subprocess.Popen([str(server), "-m", model, *extra_args, "--host", "127.0.0.1", "--port", str(port), "-t", "8", "-c",
                                    "4096", "-lv", "4", "--cache-reuse", "16"], stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, env=env)
            up_s, failure = server_wait(srv, url)
            if up_s is not None:
                failure, d_tokens = server_requests(url, replies)
        except OSError as e:
            failure = f"llama-server did not start: {e}"
        finally:
            if srv is not None and srv.poll() is None:
                srv.terminate()
                try:
                    srv.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    srv.kill()
                    srv.wait()
    text = ANSI.sub("", log_path.read_text(errors="replace"))
    if up_s is None:
        why = f"{failure}; last log line: {last_line(text)[:100]}"
        for name in names:
            report(name, False, why)
        return
    (logs / "server.json").write_text(json.dumps(replies, indent=1) + "\n")

    # 1. placement and layout, from the last context the log creates
    off = re.findall(r"offloaded (\d+)/(\d+) layers", text)
    seq = re.findall(r"llama_context: n_seq_max\s*=\s*(\d+)", text)
    unified = re.findall(r"llama_context: kv_unified\s*=\s*(\w+)", text)
    splits = graph_splits(text)
    splits = splits[-1] if splits else []
    last_ctx = text[text.rfind("llama_context: n_seq_max"):] if seq else ""
    kv = [(m.group(1), float(m.group(2))) for m in re.finditer(r"(\S+) KV buffer size\s*=\s*([0-9.]+) MiB", last_ctx)]
    ok = (bool(off) and off[-1][0] == off[-1][1] and any(n.startswith("FlagOS:SpacemiT") and v > 0 for n, v in kv) and
          seq[-1:] == ["4"] and unified[-1:] == ["true"] and bool(splits) and all(n == 1 for n in splits))
    report(names[0], ok,
           f"up after {up_s:.1f} s; " + (f"offloaded {off[-1][0]}/{off[-1][1]} layers" if off else "no offload line") +
           f"; KV buffers {', '.join(f'{n} {v:.2f} MiB' for n, v in kv) or 'none'}; n_seq_max "
           f"{seq[-1] if seq else '?'}, kv_unified {unified[-1] if unified else '?'}, graph splits "
           f"{'/'.join(map(str, splits)) or '?'}")

    # 2. A against llama-completion, whose output repeats the prompt and ends with two newlines
    a = replies.get("A")
    if a is None:
        report(names[1], False, f"no reply A: {failure}")
    elif rc_ref != 0 or not ref_out.startswith(SERVER_PROMPT_A):
        report(names[1], False, f"llama-completion: rc={rc_ref}, output does not start with the prompt: "
                                f"{ref_out[:40]!r}; last log line: {last_line(ref_err)[:100]}")
    else:
        got, want = a["content"].rstrip("\n"), ref_out[len(SERVER_PROMPT_A):].rstrip("\n")
        i = next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
        report(names[1], got == want, f"{len(got)} characters equal" if got == want else
               f"first difference at character {i} (lengths {len(got)}, {len(want)}): server {got[i:i + 20]!r}, "
               f"llama-completion {want[i:i + 20]!r}")

    # 3. the follow-up turn
    report(names[2], *server_reuse(replies, "B2", "B2-scratch", failure))

    # 4. the interleaved conversations, reloaded from the prompt cache
    found = len(re.findall(r"found better prompt", text))
    (ok_x, det_x), (ok_y, det_y) = (server_reuse(replies, f"C-{c}2", f"C-{c}2-scratch", failure) for c in "xy")
    report(names[3], ok_x and ok_y and found > 0, f"{det_x}; {det_y}; {found} 'found better prompt' lines")

    # 5. the shift: D2 reused a chunk beyond the common prefix
    d2 = replies.get("D2")
    chunks = re.findall(r"reusing chunk with size [^\n]*", text)
    if "cache_reuse is not supported by this context" in text:
        # the server's own decision at start (llama_memory_can_shift is false, e.g. several positions per token)
        info(names[4], "not applicable: the server disables --cache-reuse for this model")
    elif d2 is None or d_tokens is None:
        report(names[4], False, f"no reply D2 or no common prefix: {failure}; {len(chunks)} 'reusing chunk' lines")
    else:
        prefix, n2 = d_tokens
        sim = prefix / n2 if n2 else 0.0
        cache_n, prompt_n = d2["timings"].get("cache_n") or 0, d2["timings"].get("prompt_n") or 0
        ok = bool(d2["content"]) and cache_n >= prefix + 16 and bool(chunks)
        slot = (f"above the server's {SERVER_SLOT_SIMILARITY}: D2 can take D1's slot" if sim > SERVER_SLOT_SIMILARITY
                else f"not above the server's {SERVER_SLOT_SIMILARITY}: D2 takes another slot")
        report(names[4], ok, f"D2: {len(d2['content'])} characters, cache_n {cache_n} of {cache_n + prompt_n} prompt "
                             f"tokens, common prefix {prefix} of {n2} tokens (similarity {sim:.3f}, {slot}); "
                             f"{len(chunks)} 'reusing chunk' lines" + (f", the last: {chunks[-1]}" if chunks else ""))

    # 6. the follow-up that ends in 2 to 8 tokens
    ok, detail = server_reuse(replies, "F2", "F2-scratch", failure)
    if "F2" in replies:
        tail = replies["F2"]["timings"].get("prompt_n")
        if tail is None or not 2 <= tail <= 8:
            ok, detail = False, f"{detail}; F2 prompt_n {tail} not between 2 and 8"
    report(names[5], ok, detail)

    info("llama-server load", f"{up_s:.1f} s to /health ok")
    if "E" in replies:
        t = replies["E"]["timings"]
        info("llama-server E", f"TTFT {t.get('prompt_ms', 0):.0f} ms for {t.get('prompt_n')} prompt tokens; "
                               f"{t.get('predicted_per_token_ms', 0):.1f} ms per output token "
                               f"({t.get('predicted_n')} tokens)")
    if "B2" in replies and "B2-scratch" in replies:
        r, s = replies["B2"]["timings"], replies["B2-scratch"]["timings"]
        info("llama-server B", f"follow-up prompt {r.get('prompt_ms', 0):.0f} ms for {r.get('prompt_n')} tokens with "
                               f"the cache, {s.get('prompt_ms', 0):.0f} ms for {s.get('prompt_n')} from scratch")
    if "F2" in replies and "F2-scratch" in replies:
        r, s = replies["F2"]["timings"], replies["F2-scratch"]["timings"]
        info("llama-server F", f"follow-up prompt {r.get('prompt_ms', 0):.0f} ms for {r.get('prompt_n')} tokens with "
                               f"the cache, {s.get('prompt_ms', 0):.0f} ms for {s.get('prompt_n')} from scratch")
    if a is not None:
        info("llama-server text", " ".join(a["content"].split())[:90])
    if failure:
        info("llama-server requests", failure)


def parse_ppl_output(text):
    """Parse final perplexity from either standard llama-perplexity or --kl-divergence output."""
    m = re.search(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", text)
    if m:
        return float(m.group(1))
    m = re.search(r"Mean PPL\(Q\)\s*:\s*([0-9.]+)\s+\S+\s+([0-9.]+)", text)
    return float(m.group(1)) if m else None


def parse_chunk2_ppl(text):
    """Parse cumulative 2-chunk PPL from either standard perplexity ([2]<val>) or --kl-divergence chunk table."""
    m = re.search(r"\[2\]([0-9.]+)", text)
    if m:
        return float(m.group(1))
    m = re.search(r"^\s*2\s+([0-9.]+)\s+\S+\s+[0-9.]+\s+[-+0-9.]+\s+\S+\s+[0-9.]+", text, re.MULTILINE)
    return float(m.group(1)) if m else None


def parse_mean_kld(text):
    """Parse (mean_kld, unc_str) from llama-perplexity --kl-divergence output, or (None, None)."""
    m = re.search(r"Mean\s+KLD:\s+([0-9.]+)\s+\S+\s+([0-9.]+)", text)
    return (float(m.group(1)), m.group(2)) if m else (None, None)


def perplexity_binary_fingerprint(bdir):
    """Hash llama-perplexity and its linked llama/ggml libraries (handles .so, .so.*, .dylib, and static builds)."""
    lib_stems = ("libllama-perplexity-impl", "libllama-common", "libllama", "libggml-base", "libggml-cpu")
    candidates = []
    exe = Path(bdir) / "bin" / "llama-perplexity"
    if exe.is_file():
        candidates.append(exe)
    for sub in ("bin", "lib"):
        d = Path(bdir) / sub
        if not d.is_dir():
            continue
        for stem in lib_stems:
            for pat in (f"{stem}.so", f"{stem}.so.*", f"{stem}.dylib"):
                for p in d.glob(pat):
                    if p.is_file():
                        candidates.append(p)
    seen = {}
    for p in candidates:
        try:
            rp = p.resolve()
        except OSError:
            continue
        if rp not in seen:
            seen[rp] = p.name
    if not seen:
        return "nobin"
    h = hashlib.sha256()
    for rp, name in sorted(seen.items(), key=lambda kv: (kv[1], str(kv[0]))):
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        with open(rp, "rb") as f:
            while True:
                buf = f.read(1 << 20)
                if not buf:
                    break
                h.update(buf)
        h.update(b"\0")
    return h.hexdigest()[:16]


def model_shards_fingerprint(model):
    """Hash size and mtime across the model file and any sibling GGUF shards (*-00001-of-NNNNN.gguf)."""
    mp = Path(model)
    m = re.match(r"^(.*)-(\d+)-of-(\d+)(\.gguf)$", mp.name)
    files = []
    if m:
        prefix, _, total, ext = m.groups()
        pat = re.compile(rf"^{re.escape(prefix)}-\d+-of-{re.escape(total)}{re.escape(ext)}$")
        if mp.parent.is_dir():
            files = sorted(p for p in mp.parent.iterdir() if p.is_file() and pat.match(p.name))
    if not files:
        files = [mp]
    h = hashlib.sha256()
    for p in files:
        st = p.stat()
        h.update(f"{p.name}:{st.st_size}:{st.st_mtime_ns}\n".encode("utf-8"))
    return h.hexdigest()[:16]


def build_cpu_ppl_cache_key(bdir, model, text, chunks, cpu_threads=1, lazy_mmap=False):
    """Build a cache key covering model shards, corpus, perplexity binary/libs, chunks, threads, and lazy_mmap."""
    model_fp = model_shards_fingerprint(model)
    bin_fp = perplexity_binary_fingerprint(bdir)
    corpus_hash = hashlib.sha256(Path(text).read_bytes()).hexdigest()[:16]
    return f"{Path(model).name}-{model_fp}-{bin_fp}-{corpus_hash}-c{chunks}-t{cpu_threads}-lm{1 if lazy_mmap else 0}"


def perplexity(bdir, logs, model, text, ppl_tol=0.05, ppl_warn=0.02, kld_limit=0.05, fast_ppl=False,
               cpu_cache_dir="", lazy_mmap=False, cpu_threads=1):
    if not Path(text).is_file():
        report("perplexity", False, f"text not found: {text}")
        return
    chunks = 4 if fast_ppl else 8
    extra_args = ["--load-mode", "mmap", "--lazy-mode", "on", "-fit", "off"] if lazy_mmap else []
    cmd = [str(bdir / "bin" / "llama-perplexity"), "-m", model, *extra_args, "-f", text, "-c", "512", "--chunks", str(chunks),
           "-lv", "4"]
    # Single-threaded CPU baseline (2026-10-29, PROJECT.md §6 item 28): cached on disk when --cpu-ppl-cache is set so
    # repeated K3 runs skip the ~30-minute CPU reference pass.
    cached_cpu = None
    cache_meta = None
    cache_bin = None
    if cpu_cache_dir:
        cache_key = build_cpu_ppl_cache_key(bdir, model, text, chunks, cpu_threads=cpu_threads, lazy_mmap=lazy_mmap)
        cache_root = Path(cpu_cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        cache_meta = cache_root / f"{cache_key}.json"
        cache_bin = cache_root / f"{cache_key}.kld-base.bin"
        if cache_meta.is_file() and cache_bin.is_file():
            try:
                cached_cpu = float(json.loads(cache_meta.read_text())["cpu_ppl"])
                info("CPU perplexity baseline", f"cache hit ({cache_meta.name}): CPU PPL = {cached_cpu:.4f}")
            except (OSError, ValueError, KeyError):
                cached_cpu = None

    kld_base = cache_bin if cache_bin is not None else (logs / "kld-base.bin")
    kld_tmp = kld_base.with_suffix(".bin.tmp") if cache_bin is not None else kld_base
    ppl, problems, fa_auto, enabled_log, kld_512 = {}, {"disabled": ""}, None, "", None

    # Run CPU baseline first on a cache miss so kld_base is ready for a combined enabled (-fa on + KLD) pass.
    if cached_cpu is not None:
        ppl["disabled"] = cached_cpu
    else:
        kld_tmp.unlink(missing_ok=True)
        rc, out, err = run([*cmd, "-t", str(cpu_threads), "-fa", "on", "--kl-divergence-base", str(kld_tmp)],
                           logs / "ppl-disabled", env_drop=("GGML_BACKEND_PATH",), timeout=3600)
        ppl["disabled"] = parse_ppl_output(out + err) if rc == 0 else None
        if ppl["disabled"] is None:
            problems["disabled"] = (
                f"disabled run gave no result: rc={rc}, last log line: {last_line(err or out)[:100]}")
        elif cache_meta is not None and cache_bin is not None and kld_tmp.is_file():
            kld_tmp.replace(cache_bin)
            cache_meta.write_text(json.dumps({"model": Path(model).name, "chunks": chunks,
                                              "cpu_ppl": ppl["disabled"]}, indent=2) + "\n")
            info("CPU perplexity baseline", f"cached to {cache_meta.name}: CPU PPL = {ppl['disabled']:.4f}")

    combined_kld = kld_base.is_file()
    enabled_flags = (["-t", "8", "-fa", "on", "--kl-divergence-base", str(kld_base), "--kl-divergence"]
                     if combined_kld else ["-t", "8", "-fa", "on"])
    runs = [("enabled", enabled_flags, {}, ("FLAGOS_SPACEMIT_DISABLE",)),
            ("enabled-fa-auto", ["-t", "8"], {}, ("FLAGOS_SPACEMIT_DISABLE",))]
    for name, fa, extra, drop in runs:
        rc, out, err = run([*cmd, *fa], logs / f"ppl-{name}", env_extra=extra, env_drop=drop,
                           timeout=3600)
        if name == "enabled":
            enabled_log = out + err
            if combined_kld:
                kld_512 = (rc, out, err)
        ppl[name] = parse_ppl_output(out + err) if rc == 0 else None
        problems[name] = ""
        if ppl[name] is None:
            problems[name] = f"{name} run gave no result: rc={rc}, last log line: {last_line(err or out)[:100]}"
        if name == "enabled-fa-auto":
            fa_auto = attention_on_provider(err, rc)

    cpu = ppl.get("disabled")
    fmt_ppl = lambda v: "None" if v is None else f"{v:.4f}"
    for name, label in (("enabled", " (-fa on)"), ("enabled-fa-auto", " (-fa auto)")):
        both = None not in (ppl.get(name), cpu)
        rel = (ppl[name] / cpu - 1.0) if both else None
        # One-sided rate-first gate: lower PPL than CPU never fails; > +ppl_tol fails, +ppl_warn..+ppl_tol warns.
        ok = both and rel <= ppl_tol
        detail = f"provider {fmt_ppl(ppl.get(name))}, CPU {fmt_ppl(cpu)}" + (f" ({100.0 * rel:+.2f}%)" if both else "")
        report(f"perplexity <= +{ppl_tol * 100.0:.1f}% vs CPU{label}", ok,
               "; ".join(s for s in (detail, problems.get(name, ""), problems.get("disabled", "")) if s))
        if ok and rel > ppl_warn:
            warn(f"perplexity drift{label}",
                 f"{detail} exceeds +{ppl_warn * 100.0:.1f}% warn threshold (hard limit +{ppl_tol * 100.0:.1f}%)")
    if None not in (ppl.get("enabled"), ppl.get("enabled-fa-auto")):
        rel_fa = ppl["enabled-fa-auto"] / ppl["enabled"] - 1.0
        report("perplexity self-consistency (-fa auto vs -fa on, <= 2.0%)", abs(rel_fa) <= 0.02,
               f"-fa auto {ppl['enabled-fa-auto']:.4f} vs -fa on {ppl['enabled']:.4f} ({100.0 * rel_fa:+.2f}%)")
    if fa_auto is not None:
        report("perplexity -fa auto: flash attention on the provider", *fa_auto)

    # GGML_FLAGOS_DISABLE_OPS=FLASH_ATTN_EXT: self-consistency check (<= 2.0% over 2 chunks vs enabled [2]).
    rc, out, err = run([str(bdir / "bin" / "llama-perplexity"), "-m", model, *extra_args, "-f", text, "-c", "512", "--chunks", "2",
                        "-t", "8", "-fa", "on", "-lv", "4"], logs / "ppl-disabled-ops",
                       env_extra={"GGML_FLAGOS_DISABLE_OPS": "FLASH_ATTN_EXT"},
                       env_drop=("FLAGOS_SPACEMIT_DISABLE",), timeout=3600)
    found = graph_splits(err)
    splits = found[-1] if found else []
    m = re.search(r"print_info: n_layer\s+=\s+(\d+)", err)
    layers = int(m.group(1)) if m else None
    value = parse_ppl_output(out + err) if rc == 0 else None
    ref = parse_chunk2_ppl(enabled_log)
    both = None not in (value, ref)
    # Hybrid recurrent+attention models only run FLASH_ATTN_EXT on full-attention layers, so disabling it splits the
    # graph across those attention layers (>= 3 splits) rather than every layer in n_layer.
    hybrid = "llama_memory_recurrent" in err
    split_ok = bool(splits) and layers is not None and (max(splits) >= 3 if hybrid else max(splits) >= layers)
    ok = split_ok and both and abs(value / ref - 1.0) <= 0.02
    missing = "; ".join(s for s in (
        "" if splits else "no graph splits line",
        "" if layers is not None else "no n_layer line",
        "" if value is not None else
        f"disabled-ops run gave no result: rc={rc}, last log line: {last_line(err or out)[:100]}",
        "" if ref is not None else "no 2-chunk running estimate in the enabled run's log") if s)
    detail = (f"graph splits {'/'.join(map(str, splits)) or '?'}, layers {layers or '?'}; PPL "
              f"{'?' if value is None else f'{value:.4f}'} against the enabled run's first two chunks "
              f"{'?' if ref is None else f'{ref:.4f}'}" + (f" ({100.0 * (value / ref - 1.0):+.2f}%)" if both else ""))
    report("ops disabled by name leave the provider (<= 2.0%)", ok, "; ".join(s for s in (detail, missing) if s))
    kl_divergence(bdir, logs, model, text, kld_base, chunks=chunks, kld_limit=kld_limit, fast_ppl=fast_ppl,
                  keep_base=cache_bin is not None, lazy_mmap=lazy_mmap, combined_run=kld_512)


def _report_kld_result(label, rc, out, err, kld_limit):
    mean_kld, unc = parse_mean_kld(out + err)
    if rc == 0 and mean_kld is not None:
        ok = mean_kld <= kld_limit
        note = "" if mean_kld <= 0.01 else " [above 0.01 info target]"
        report(f"KLD against the CPU ({label}, <= {kld_limit:.3f})", ok,
               f"mean {mean_kld:.6f} +/- {unc} (limit {kld_limit:.3f}){note}")
    else:
        report(f"KLD against the CPU ({label}, <= {kld_limit:.3f})", False,
               f"no result: rc={rc}, last log line: {last_line(err or out)[:100]}")


def kl_divergence(bdir, logs, model, text, base, chunks=8, kld_limit=0.05, fast_ppl=False, keep_base=False,
                  lazy_mmap=False, combined_run=None):
    """Mean KLD of the provider's logits against the CPU's (hard gate <= kld_limit, info target <= 0.01)."""
    if not base.is_file():
        report("KLD against the CPU", False, f"no CPU logits: {base} (the CPU perplexity run failed)")
        return
    if combined_run is not None:
        _report_kld_result("512-token batches", *combined_run, kld_limit)
    extra_args = ["--load-mode", "mmap", "--lazy-mode", "on", "-fit", "off"] if lazy_mmap else []
    cmd = [str(bdir / "bin" / "llama-perplexity"), "-m", model, *extra_args, "-f", text, "-c", "512", "--chunks", str(chunks),
           "-t", "8", "-fa", "on", "--kl-divergence-base", str(base), "--kl-divergence"]
    cases = [] if combined_run is not None else [("512-token batches", [], "")]
    if fast_ppl:
        info("KLD against the CPU (-ub 1 -b 512)", "skipped (--fast-ppl)")
    else:
        cases.append(("-ub 1 -b 512", ["-ub", "1", "-b", "512"], "-ub1"))
    for label, ub, tag in cases:
        rc, out, err = run([*cmd, *ub], logs / f"kld{tag}", env_drop=("FLAGOS_SPACEMIT_DISABLE",),
                           timeout=3600)
        _report_kld_result(label, rc, out, err, kld_limit)
    if not keep_base:
        base.unlink(missing_ok=True)


def parse_positive_float(raw):
    """Parse raw into a finite float > 0.0, rejecting bools, NaN, inf, <= 0, and non-numeric strings."""
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return val if math.isfinite(val) and val > 0.0 else None


def load_perf_baseline(path, model_name):
    """Load and validate a perf baseline JSON; returns (ok, metrics_dict, error_detail)."""
    try:
        raw_base = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        return False, {}, f"cannot read {path}: {e}"
    if not isinstance(raw_base, dict):
        return False, {}, f"malformed baseline in {path}: expected JSON object"
    base_model = raw_base.get("model")
    if base_model is not None and base_model != model_name:
        return False, {}, f"baseline model {base_model!r} does not match current model {model_name!r}"
    metrics = raw_base["metrics"] if "metrics" in raw_base else raw_base
    if not isinstance(metrics, dict) or not metrics:
        return False, {}, f"empty or malformed metrics in {path}"
    return True, metrics, ""


def evaluate_perf_gate(base_metrics, prov, metric_order, perf_floor, required_metrics=()):
    """Evaluate all baseline metrics and required primary metrics against provider speeds."""
    verdicts = []
    if not base_metrics:
        return verdicts
    required_set = set(required_metrics)
    ordered = list(metric_order) + [m for m in base_metrics if m not in metric_order]
    for m in required_metrics:
        if m not in ordered:
            ordered.append(m)
    for m in ordered:
        label = f"throughput rate gate ({m} >= {perf_floor:.2f}x baseline)"
        if m not in base_metrics:
            if m in required_set:
                verdicts.append((label, False, f"missing baseline metric '{m}' (required primary metric)"))
            continue
        base_val = parse_positive_float(base_metrics[m])
        if base_val is None:
            verdicts.append((label, False,
                             f"invalid baseline metric '{m}': {base_metrics[m]!r} (expected finite > 0)"))
            continue
        if m not in prov:
            verdicts.append((label, False,
                             f"missing provider metric '{m}' (baseline has {base_val:.2f} t/s; check --bench-gen)"))
            continue
        prov_val = parse_positive_float(prov[m])
        if prov_val is None:
            verdicts.append((label, False,
                             f"invalid provider metric '{m}': {prov[m]!r} (expected finite > 0)"))
            continue
        ratio = prov_val / base_val
        verdicts.append((label, ratio >= perf_floor,
                         f"provider {prov_val:.2f} vs baseline {base_val:.2f} t/s ({ratio:.3f}x)"))
    return verdicts


def llama_bench(bdir, logs, model, depth, perf_baseline="", save_perf_baseline="",
                perf_floor=0.95, lazy_mmap=False, bench_gen=128):
    # as M0.5 (build.md §7), 3 repetitions
    lm_args = ["-lm", "mmap", "-lzm", "on"] if lazy_mmap else ["-lm", "none"]
    tg_key = f"tg{bench_gen}"
    args = ["-m", model, "-t", "8", "-p", "128", "-n", str(bench_gen), "-ub", "128", "-fa", "1", *lm_args, "-r", "3",
            "-o", "csv"]
    depth_args = ["-m", model, "-t", "8", "-p", "0", "-n", "32", "-d", "0,1024,4096", "-fa", "1", *lm_args, "-r", "1",
                  "-o", "csv"]
    depths = [0, 1024, 4096]
    pp_depth_args = ["-m", model, "-t", "8", "-p", "512", "-n", "0", "-d", "4096", "-fa", "1", *lm_args, "-r", "1",
                     "-o", "csv"]
    modes = [("provider", bdir, {}, ("FLAGOS_SPACEMIT_DISABLE",)), ("cpu", bdir, {}, ("GGML_BACKEND_PATH",))]

    def bench_rows(name, bd, extra, drop, bench_args, tag, timeout):
        rc, out, _ = run([str(bd / "bin" / "llama-bench"), *bench_args], logs / f"bench-{name}{tag}",
                         env_extra=extra, env_drop=drop, timeout=timeout)
        return rc, list(csv.DictReader(io.StringIO(out)))

    temp_before = read_soc_temp_c()
    all_speeds = {name: {} for name, _, _, _ in modes}
    bench_ok = False
    depth_ok = not depth
    for name, bd, extra, drop in modes:
        rc, rows = bench_rows(name, bd, extra, drop, args, "", 1800)
        speeds = all_speeds[name]
        invalid = []
        for row in rows:
            if row.get("n_prompt") == "128" and row.get("n_gen") == "0":
                val = parse_positive_float(row.get("avg_ts"))
                if val is not None:
                    speeds["pp128"] = val
                else:
                    invalid.append(f"pp128={row.get('avg_ts')!r}")
            elif row.get("n_prompt") == "0" and row.get("n_gen") == str(bench_gen):
                val = parse_positive_float(row.get("avg_ts"))
                if val is not None:
                    speeds[tg_key] = val
                else:
                    invalid.append(f"{tg_key}={row.get('avg_ts')!r}")
        missing = [k for k in ("pp128", tg_key) if k not in speeds]
        ok = rc == 0 and not missing and not invalid
        parts = [", ".join(f"{k} {v:.2f} t/s" for k, v in speeds.items()) if speeds else ""]
        if not ok:
            bad = ([f"missing {', '.join(missing)}"] if missing else []) + ([f"invalid {', '.join(invalid)}"] if invalid else [])
            parts.append(f"{'; '.join(bad) or 'failed'} (rc={rc})")
        detail = "; ".join(p for p in parts if p) or f"no result (rc={rc})"
        if name == "provider":
            bench_ok = ok
            report("llama-bench provider", ok, detail)
        else:
            info(f"llama-bench {name}", detail)

    if depth:
        for name, bd, extra, drop in modes:
            rc, rows = bench_rows(name, bd, extra, drop, depth_args, "-depth", 3600)
            tg = {}
            invalid = []
            for row in rows:
                depth_str = row.get("n_depth") or ""
                if row.get("n_prompt") == "0" and row.get("n_gen") == "32" and depth_str.isdigit():
                    val = parse_positive_float(row.get("avg_ts"))
                    if val is not None:
                        tg[int(depth_str)] = val
                    else:
                        invalid.append(f"tg32_d{depth_str}={row.get('avg_ts')!r}")
            rc_pp, rows = bench_rows(name, bd, extra, drop, pp_depth_args, "-depth-pp", 3600)
            pp = None
            for row in rows:
                if row.get("n_prompt") == "512" and row.get("n_gen") == "0" and row.get("n_depth") == "4096":
                    val = parse_positive_float(row.get("avg_ts"))
                    if val is not None:
                        pp = val
                    else:
                        invalid.append(f"pp512_d4096={row.get('avg_ts')!r}")
            for d_val, ts in tg.items():
                all_speeds[name][f"tg32_d{d_val}"] = ts
            if pp is not None:
                all_speeds[name]["pp512_d4096"] = pp
            missing = [f"tg32 d{d}" for d in depths if d not in tg] + (["pp512 d4096"] if pp is None else [])
            complete = not missing and not invalid and rc == 0 and rc_pp == 0
            bad = ([f"missing {', '.join(missing)}"] if missing else []) + ([f"invalid {', '.join(invalid)}"] if invalid else [])
            detail = "; ".join(s for s in (
                ("tg32 " + ", ".join(f"d{d} {v:.2f}" for d, v in sorted(tg.items())) + " t/s") if tg else "",
                f"pp512 d4096 {pp:.2f} t/s" if pp is not None else "",
                "" if complete else f"{'; '.join(bad) or 'failed'} (rc={rc}, {rc_pp})") if s)
            if name == "provider":
                depth_ok = complete
                report(f"llama-bench depth {name}", complete, detail)
            else:
                info(f"llama-bench depth {name}", detail)

    temp_after = read_soc_temp_c()
    temps = [t for t in (temp_before, temp_after) if t is not None]
    if temps:
        max_temp = max(temps)
        if max_temp > 75.0:
            warn("SoC thermal", f"peak {max_temp:.1f} C (> 75 C; throughput may be throttled)")
        else:
            info("SoC thermal", f"peak {max_temp:.1f} C (<= 75 C)")

    # Load optional performance baseline for rate-first regression gate.
    base_metrics = {}
    baseline_ok = True
    gate_ok = True
    if perf_baseline:
        baseline_ok, base_metrics, err_msg = load_perf_baseline(perf_baseline, Path(model).name)
        if not baseline_ok:
            report("throughput baseline loaded", False, err_msg)

    # Prominent Rate Summary Table
    metric_order = ["pp128", tg_key] + (["tg32_d0", "tg32_d1024", "tg32_d4096", "pp512_d4096"] if depth else [])
    present = [m for m in metric_order if any(m in all_speeds[md] for md in all_speeds) or m in base_metrics]
    if present:
        say("\n=== Rate Summary (tokens/s) ===")
        say(f"{'Metric':<14} {'Provider':>10} {'CPU':>10} {'vs CPU':>8} {'Baseline':>10} {'vs Base':>8}")
        prov = all_speeds.get("provider", {})
        cpu_s = all_speeds.get("cpu", {})
        for m in present:
            pv = parse_positive_float(prov.get(m))
            cv = parse_positive_float(cpu_s.get(m))
            bv = parse_positive_float(base_metrics.get(m))
            vs_cpu = f"{pv / cv:.2f}x" if (pv and cv) else "-"
            vs_base = f"{pv / bv:.3f}x" if (pv and bv) else "-"
            fmt = lambda x: f"{x:.2f}" if x is not None else "-"
            say(f"{m:<14} {fmt(pv):>10} {fmt(cv):>10} {vs_cpu:>8} {fmt(bv):>10} {vs_base:>8}")
        say("")

    if base_metrics:
        prov = all_speeds.get("provider", {})
        verdicts = evaluate_perf_gate(base_metrics, prov, metric_order, perf_floor, required_metrics=("pp128", tg_key))
        gate_ok = all(passed for _, passed, _ in verdicts)
        for label, passed, detail in verdicts:
            report(label, passed, detail)

    if save_perf_baseline:
        prov = all_speeds.get("provider", {})
        if bench_ok and depth_ok and baseline_ok and gate_ok and "pp128" in prov and tg_key in prov:
            out_path = Path(save_perf_baseline)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = out_path.with_name(out_path.name + ".tmp")
            payload = {"model": Path(model).name, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "metrics": prov}
            tmp_path.write_text(json.dumps(payload, indent=2) + "\n")
            tmp_path.replace(out_path)
            info("perf baseline saved", f"{out_path} ({len(payload['metrics'])} metrics)")
        else:
            report("perf baseline saved", False,
                   f"refused to overwrite {save_perf_baseline}: benchmark or regression gate failed "
                   f"(bench_ok={bench_ok}, depth_ok={depth_ok}, baseline_ok={baseline_ok}, gate_ok={gate_ok})")


def main():
    ap = argparse.ArgumentParser(description="acceptance run for the FlagOS SpacemiT provider (run on the K3)")
    ap.add_argument("--build", action="store_true", help="configure and build before checking")
    ap.add_argument("--build-dir", default=str(REPO / "build-flagos"), help="FlagOS build directory (default: %(default)s)")
    ap.add_argument("--spert-dir", default="", help="spine-runtime release directory (default: ~/spine-runtime)")
    ap.add_argument("--model", default="",
                    help="optional GGUF model path for model, server, perplexity, and bench checks (skipped if omitted)")
    ap.add_argument("--ppl-text", default="",
                    help="optional perplexity corpus file (perplexity/KLD checks skipped if omitted)")
    ap.add_argument("--skip-support", action="store_true", help="skip the test-backend-ops support listing")
    ap.add_argument("--depth", action="store_true",
                    help="llama-bench: also tg32 at depths 0, 1024 and 4096 and pp512 at depth 4096 for each mode "
                         "(long)")
    ap.add_argument("--skip-server", action="store_true", help="skip the llama-server checks")
    ap.add_argument("--skip-cache", action="store_true",
                    help="skip the Q8_0 KV cache / context-shift runs (for hybrid recurrent models such as Qwen4)")
    ap.add_argument("--lazy-mmap", action="store_true",
                    help="pass --load-mode mmap --lazy-mode on -fit off (and -lm mmap -lzm on for llama-bench) "
                         "so large lazy-PLE models (e.g. Qwen4-35B-A3B) fit in 32 GB RAM")
    ap.add_argument("--cpu-threads", type=int, default=1, metavar="N",
                    help="CPU thread count for the perplexity/KLD CPU baseline (default: %(default)s)")
    ap.add_argument("--bench-gen", type=int, default=128, metavar="N",
                    help="generation token count for llama-bench (default: %(default)s)")
    ap.add_argument("--quick", action="store_true",
                    help="stop after the tool, support, operator and bench checks: no model, server or perplexity runs "
                         "(for CI without a model file)")
    ap.add_argument("--model-only", action="store_true",
                    help="skip the tool, support, operator and unit-bench checks and run only the --model checks "
                         "(useful after --quick has already passed)")
    ap.add_argument("--ppl-tol", type=float, default=0.05, metavar="F",
                    help="one-sided PPL increase hard-fail threshold vs CPU (default: %(default)s = +5%%)")
    ap.add_argument("--ppl-warn", type=float, default=0.02, metavar="F",
                    help="one-sided PPL increase warning threshold vs CPU (default: %(default)s = +2%%)")
    ap.add_argument("--kld-limit", type=float, default=0.05, metavar="F",
                    help="mean KLD hard-fail limit vs CPU (default: %(default)s; info target <= 0.01)")
    ap.add_argument("--fast-ppl", action="store_true",
                    help="use 4 perplexity chunks and skip -ub 1 -b 512 KLD (rate-first fast acceptance)")
    ap.add_argument("--cpu-ppl-cache", default="", metavar="DIR",
                    help="directory to cache CPU PPL and kld-base.bin across runs")
    ap.add_argument("--perf-baseline", default="", metavar="JSON",
                    help="saved throughput baseline JSON; fails if any provider metric drops below --perf-floor")
    ap.add_argument("--save-perf-baseline", default="", metavar="JSON",
                    help="write provider llama-bench throughput metrics to JSON for future regression gates")
    ap.add_argument("--perf-floor", type=float, default=0.95, metavar="F",
                    help="minimum allowed provider/baseline throughput ratio (default: %(default)s)")
    ap.add_argument("--cooldown-s", type=float, default=0.0, metavar="SEC",
                    help="optional pause in seconds between consecutive llama-* sub-runs (default: 0)")
    ap.add_argument("--cooldown-temp", type=float, default=0.0, metavar="C",
                    help="optional target SoC temperature in Celsius to wait for between llama-* sub-runs (capped at 120 s; default: 0 = disabled)")
    ap.add_argument("--skip-ref-ops", action="store_true",
                    help="skip the GGML_FLAGOS_KERNEL_VARIANTS=0 reference test-backend-ops sweep (flagos-check-spacemit reference still runs)")
    ap.add_argument("--all-ref-ops", action="store_true",
                    help="include FLASH_ATTN_EXT (2,381 cases) in the reference test-backend-ops sweep")
    args = ap.parse_args()
    global cooldown_s, cooldown_temp
    cooldown_s = max(0.0, args.cooldown_s)
    cooldown_temp = max(0.0, args.cooldown_temp)

    bdir = Path(args.build_dir).resolve()
    module = bdir / "bin" / "libggml-flagos.so"
    if not args.build and not module.is_file():
        sys.exit(f"not found: {module}; build --build-dir first or pass --build")
    # a log directory per model, so one model's run does not overwrite another's logs
    tag = Path(args.model).stem if args.model else "unit"
    logs = bdir / f"logs-{tag}"
    logs.mkdir(parents=True, exist_ok=True)
    global summary
    summary = open(logs / "summary.txt", "w")
    say(f"repo {REPO}\nbuild {bdir}\nlogs {logs}\nprovider module {module} through GGML_BACKEND_PATH\n")

    if args.build:
        if not build(bdir, logs, args.spert_dir):
            sys.exit(1)
        if not module.is_file():
            sys.exit(f"not found after build: {module}")
    # stock llama.cpp does not auto-load FlagOS; run() and server_checks inherit os.environ,
    # while CPU reference runs explicitly drop GGML_BACKEND_PATH
    os.environ["GGML_BACKEND_PATH"] = str(module)
    if args.quick and args.model_only:
        sys.exit("--quick cannot be combined with --model-only")
    if args.model_only and not args.model:
        sys.exit("--model-only requires --model")
    if not args.model_only:
        check_tools(bdir, logs)
        list_devices(bdir, logs)
        if not args.skip_support:
            support(bdir, logs)
        op_correctness(bdir, logs, skip_ref_ops=args.skip_ref_ops, all_ref_ops=args.all_ref_ops)
        bench(bdir, logs)
        if args.quick:
            n_fail = results.count(False)
            say(f"\nQUICK: {len(results) - n_fail}/{len(results)} checks passed" + ("" if n_fail == 0 else f", see {logs}"))
            summary.close()
            sys.exit(1 if n_fail else 0)
    if args.model:
        ref_run = model_run(bdir, logs, args.model, lazy_mmap=args.lazy_mmap)
        if not args.skip_cache:
            cache_runs(bdir, logs, args.model, lazy_mmap=args.lazy_mmap)
        if not args.skip_server:
            server_checks(bdir, logs, args.model, lazy_mmap=args.lazy_mmap, ref_run=ref_run)
        if args.ppl_text:
            perplexity(bdir, logs, args.model, args.ppl_text, ppl_tol=args.ppl_tol, ppl_warn=args.ppl_warn,
                       kld_limit=args.kld_limit, fast_ppl=args.fast_ppl, cpu_cache_dir=args.cpu_ppl_cache,
                       lazy_mmap=args.lazy_mmap, cpu_threads=args.cpu_threads)
        else:
            info("perplexity", "skipped: --ppl-text not specified")
        llama_bench(bdir, logs, args.model, args.depth,
                    perf_baseline=args.perf_baseline, save_perf_baseline=args.save_perf_baseline,
                    perf_floor=args.perf_floor, lazy_mmap=args.lazy_mmap, bench_gen=args.bench_gen)
    else:
        info("model checks", "skipped: --model not specified")

    n_fail = results.count(False)
    warn_str = f" ({warnings_count} warning(s))" if warnings_count else ""
    say(f"\nACCEPTANCE: {len(results) - n_fail}/{len(results)} checks passed{warn_str}" +
        ("" if n_fail == 0 else f", see {logs}"))
    summary.close()
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
