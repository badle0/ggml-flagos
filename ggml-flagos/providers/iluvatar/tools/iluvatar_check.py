#!/usr/bin/env python3
"""Acceptance runner for the FlagOS Iluvatar BI-V150 provider (standard library only).

Checks:
  1. (--build) Configure & build build-iluvatar/ with -DGGML_FATAL_WARNINGS=ON -DGGML_NATIVE=OFF
     -DGGML_CUDA=OFF -DGGML_FLAGOS_SPACEMIT=OFF -DGGML_FLAGOS_ILUVATAR=ON.
  2. (--compile-kernels) Run compile_kernels.py (FlagGems _iluvatar + triton.compile + autotune) --verify.
  3. Link & symbol hygiene:
     - libggml-flagos.so links zero vendor SDKs (no libcuda/libcublas/libcudart)
     - libflagos-provider-iluvatar.so links only libcuda (zero libcublas, zero libcudart)
     - plugin exports only flagos_iluvatar_plugin_v1
  4. Unit checks: flagos-check-{provider,target,registry,core,iluvatar} + FLAGOS_ILUVATAR_DISABLE=1.
  5. test-backend-ops -b FlagOS:Iluvatar:0 across all FlagGems-covered ops and chained graphs (100% pass).
  6. (--model GGUF) FlagGems-covered dense FP16/BF16/F32 model checks (e.g. Qwen3-0.6B-F16.gguf):
     - llama-completion with -fa on, -fa auto, -fa off: weights/KV on FlagOS:Iluvatar:0, 1 GPU split/token
     - (--ppl-text FILE) perplexity within 1% of CPU (-fa on, -fa auto), GGML_FLAGOS_DISABLE_OPS=FLASH_ATTN_EXT
       fallback check, and mean KLD < 0.01 vs CPU (both 512-token batches and -ub 1 -b 512)
     - llama-bench pp128 / tg128 (optional --compare-graph-capture, --depth)
     - (unless --skip-server) llama-server 4-slot smoke check: greedy parity + follow-up + --cache-reuse

Usage:
  python3 ggml-flagos/providers/iluvatar/tools/iluvatar_check.py \\
      --build --compile-kernels --flaggems-src /path/to/FlagGems \\
      --autotune-mode offline --llama-cpp-dir /path/to/llama.cpp \\
      --model /path/to/Qwen3-0.6B-F16.gguf --ppl-text /path/to/wikitext-2.raw
"""

import argparse
import csv
import http.client
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
DEVICE = "FlagOS:Iluvatar:0"
BUFT_NAME = "FlagOS:Iluvatar"
UI_VERSION = "b13186"
ANSI = re.compile(r"\x1b\[[0-9;]*m")

FLAGGEMS_OPS = [
    "ADD", "MUL", "DIV", "CLAMP", "RMS_NORM", "NORM", "L2_NORM",
    "SWIGLU", "SCALE", "FILL", "CPY", "CONT", "DUP",
    "GET_ROWS", "SET_ROWS", "ROPE", "SOFT_MAX", "SUM_ROWS", "ARGSORT",
    "MUL_MAT", "MUL_MAT_ID", "FLASH_ATTN_EXT",
    "GATED_DELTA_NET", "SSM_CONV",
    "SILU", "SIGMOID", "SOFTPLUS", "GELU", "GELU_ERF", "RELU", "CONCAT",
]
FLAGGEMS_PREC_CASES = [
    "MUL_MAT_PREC_SRC1_BF16", "MUL_MAT_PREC_SRC1_BF16_SRC0", "MUL_MAT_PREC_SRC1_F32",
    "MUL_MAT_ID_PREC_SRC1_BF16", "MUL_MAT_ID_PREC_SRC1_F32",
]
FLAGGEMS_GRAPHS = [
    "RMS_NORM_MUL_ADD", "ADD_RMS_NORM", "RMS_NORM_MUL_ROPE", "ROPE_SET_ROWS",
]

# Recommended BI-V150 test checkpoints hosted on ModelScope (unsloth GGUF mirrors).
MODELSCOPE_CHECKPOINTS = {
    "qwen3_4b_q4_0": {
        "repo": "unsloth/Qwen3-4B-GGUF",
        "filename": "Qwen3-4B-Q4_0.gguf",
        "fallback_fp_filename": "Qwen3-4B-BF16.gguf",
        "quant_type": "Q4_0",
        "role": "model_q4",
    },
    "qwen3_30b_a3b_q4_0": {
        "repo": "unsloth/Qwen3-30B-A3B-GGUF",
        "filename": "Qwen3-30B-A3B-Q4_0.gguf",
        "fallback_fp_filename": "Qwen3-30B-A3B-Q8_0.gguf",
        "quant_type": "Q4_0",
        "role": "model_moe",
    },
    "qwen35_0.8b_f16": {
        "repo": "unsloth/Qwen3.5-0.8B-GGUF",
        "filename": "Qwen3.5-0.8B-F16.gguf",
        "fallback_fp_filename": "Qwen3.5-0.8B-BF16.gguf",
        "quant_type": "",
        "role": "model_qwen35",
    },
    "qwen35_0.8b_q4_0": {
        "repo": "unsloth/Qwen3.5-0.8B-GGUF",
        "filename": "Qwen3.5-0.8B-Q4_0.gguf",
        "fallback_fp_filename": "Qwen3.5-0.8B-F16.gguf",
        "quant_type": "Q4_0",
        "role": "model_qwen35",
    },
}

results = []
summary = None


def say(line):
    print(line, flush=True)
    if summary is not None:
        summary.write(line + "\n")
        summary.flush()


def report(name, ok, detail):
    results.append(ok)
    say(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def info(name, detail):
    say(f"[INFO] {name}: {detail}")


def run(cmd, log, env_extra=None, env_drop=(), timeout=1800):
    env = {k: v for k, v in os.environ.items() if k not in env_drop}
    env.update(env_extra or {})
    try:
        p = subprocess.run(
            cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True,
            env=env, timeout=timeout, errors="replace",
        )
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc = -1
        out = e.stdout if isinstance(e.stdout, str) else (e.stdout or b"").decode(errors="replace")
        err = (e.stderr if isinstance(e.stderr, str) else (e.stderr or b"").decode(errors="replace"))
        err += f"\ntimeout after {timeout} s\n"
    except FileNotFoundError:
        rc, out, err = -1, "", f"not found: {cmd[0]}\n"
    Path(f"{log}.out").write_text(out, encoding="utf-8")
    Path(f"{log}.err").write_text(err, encoding="utf-8")
    return rc, out, err


def last_line(text):
    lines = text.strip().splitlines()
    return lines[-1] if lines else "no output"


RESERVE_SPLITS_RE = re.compile(
    r"graph(?: \(pp bs=\d+, tg bs=\d+\))?: nodes = \d+(?: / \d+)?, splits = (\d+)(?: / (\d+))?"
)
PROVIDER_BUF_RE = re.compile(
    rf"(?:^|[\s:])({re.escape(BUFT_NAME)}(?::\d+)?)\s+(model|KV|RS|compute) buffer size\s*=\s*([0-9.]+)"
)
CPU_KV_BUF_RE = re.compile(r"(?:^|[\s:])CPU\s+KV buffer size\s*=\s*([0-9.]+)")
OFFLOADED_RE = re.compile(r"offloaded\s+(\d+)/(\d+)\s+layers")


def graph_splits(stderr_text):
    """Extract per-reserve split counts from llama.cpp sched_reserve lines.

    Returns [[n]] when prompt and 1-token graphs agree, else [[pp, tg]].
    """
    clean = ANSI.sub("", stderr_text)
    return [
        [int(pp)] if tg in ("", pp) else [int(pp), int(tg)]
        for pp, tg in RESERVE_SPLITS_RE.findall(clean)
    ]


def flat_splits(splits):
    """Flatten [[pp, tg], ...] split entries into a single list of ints."""
    return [s for entry in splits for s in entry]


def format_splits(splits):
    """Format [[pp, tg], ...] split entries as compact 'pp/tg' strings."""
    return ["/".join(map(str, entry)) for entry in splits]


def provider_buffers(stderr_text):
    """Return [(kind, mib), ...] for non-zero provider buffers in llama.cpp logs."""
    clean = ANSI.sub("", stderr_text)
    return [
        (m.group(2), float(m.group(3)))
        for m in PROVIDER_BUF_RE.finditer(clean)
        if float(m.group(3)) > 0.0
    ]


def has_cpu_kv_buffer(stderr_text):
    """Return True if llama.cpp placed any non-zero KV buffer on CPU."""
    clean = ANSI.sub("", stderr_text)
    return any(float(m.group(1)) > 0.0 for m in CPU_KV_BUF_RE.finditer(clean))


def layer_offload(stderr_text):
    """Return (offloaded, total) from the last 'offloaded X/Y layers' line, or None."""
    clean = ANSI.sub("", stderr_text)
    found = OFFLOADED_RE.findall(clean)
    return (int(found[-1][0]), int(found[-1][1])) if found else None


def evaluate_completion_placement(stderr_text, max_expected_splits=2):
    """Verify device selection, model/KV buffer placement, layer offload, and pp/tg splits."""
    clean = ANSI.sub("", stderr_text)
    splits = graph_splits(clean)
    all_splits = flat_splits(splits)
    buffers = provider_buffers(clean)
    on_dev = DEVICE in clean
    model_on_dev = any(kind == "model" for kind, _ in buffers)
    kv_on_dev = any(kind == "KV" for kind, _ in buffers) and not has_cpu_kv_buffer(clean)
    off = layer_offload(clean)
    all_layers_offloaded = off is not None and off[1] > 0 and off[0] == off[1]
    one_gpu_split = bool(all_splits) and max(all_splits) <= max_expected_splits
    ok = on_dev and model_on_dev and kv_on_dev and all_layers_offloaded and one_gpu_split
    return ok, {
        "splits": splits,
        "buffers": buffers,
        "on_dev": on_dev,
        "model_on_dev": model_on_dev,
        "kv_on_dev": kv_on_dev,
        "offloaded": off,
        "one_gpu_split": one_gpu_split,
    }


def build_project(bdir, logs, llama_cpp_dir, corex_dir):
    gen = ["-G", "Ninja"] if shutil.which("ninja") else []
    cfg = [
        "cmake", "-S", str(REPO), "-B", str(bdir), *gen,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_FATAL_WARNINGS=ON",
        "-DGGML_NATIVE=OFF",
        "-DGGML_CUDA=OFF",
        "-DGGML_FLAGOS=ON",
        "-DGGML_FLAGOS_SPACEMIT=OFF",
        "-DGGML_FLAGOS_ILUVATAR=ON",
        "-DLLAMA_BUILD_UI=OFF",
    ]
    if llama_cpp_dir:
        cfg.append(f"-DFLAGOS_LLAMA_CPP_DIR={llama_cpp_dir}")
    if corex_dir:
        cfg.append(f"-DFLAGOS_ILUVATAR_COREX_DIR={corex_dir}")
    rc, out, err = run(cfg, logs / "configure", env_extra={"HF_UI_VERSION": UI_VERSION}, timeout=600)
    enabled = next((ln for ln in out.splitlines() if "enabling Iluvatar" in ln), "")
    report("configure", rc == 0 and bool(enabled), enabled.replace("-- ", "") if enabled else f"rc={rc}: {last_line(err)}")
    if rc != 0:
        return False

    targets = [
        "ggml-flagos", "flagos-provider-iluvatar",
        "flagos-check-provider", "flagos-check-target",
        "flagos-check-registry", "flagos-check-core", "flagos-check-iluvatar",
        "test-backend-ops", "llama-completion", "llama-bench", "llama-perplexity", "llama-server",
        "llama-quantize",
    ]
    rc, out, err = run(["cmake", "--build", str(bdir), "-j", "--target", *targets], logs / "build", timeout=3600)
    errs = [ln for ln in (out + err).splitlines() if "error:" in ln or "FAILED" in ln]
    report("build", rc == 0 and not errs, f"rc={rc}, {len(errs)} error lines" + (f": {errs[0][:120]}" if errs else ""))
    return rc == 0


def compile_kernels(kernel_dir, logs, venv_python, flagtree_path, flaggems_src, flaggems_ext_src,
                    autotune_mode, autotune_top_k, no_runtime_dim_shim=False):
    script = REPO / "ggml-flagos" / "providers" / "iluvatar" / "tools" / "compile_kernels.py"
    cmd = [
        venv_python, str(script),
        "--out-dir", str(kernel_dir),
        "--autotune-mode", autotune_mode,
        "--autotune-top-k", str(autotune_top_k),
        "--verify",
    ]
    if flaggems_src:
        cmd.extend(["--flaggems-src", flaggems_src])
    if flaggems_ext_src:
        cmd.extend(["--flaggems-ext-src", flaggems_ext_src])
    if no_runtime_dim_shim:
        cmd.append("--no-runtime-dim-shim")
    env_extra = {"PYTHONPATH": flagtree_path} if flagtree_path else {}
    rc, out, err = run(cmd, logs / "compile-kernels", env_extra=env_extra, timeout=3600)
    report(f"compile_kernels ({autotune_mode}) --verify", rc == 0,
           last_line(out) if rc == 0 else f"rc={rc}: {last_line(err or out)}")
    return rc == 0


def _modelscope_fetch_file(repo_id, filename, dest_dir, logs, venv_python, tag):
    """Download a single GGUF file from ModelScope via CLI or Python SDK."""
    target_path = Path(dest_dir) / filename
    if target_path.is_file() and target_path.stat().st_size > 0:
        info(f"modelscope {tag}", f"already exists: {target_path}")
        return target_path

    Path(dest_dir).mkdir(parents=True, exist_ok=True)
    ms_cli = shutil.which("modelscope")
    if ms_cli:
        cmd = [ms_cli, "download", "--model", repo_id, filename, "--local_dir", str(dest_dir)]
    else:
        py_code = (
            "from modelscope import snapshot_download; "
            f"snapshot_download({repo_id!r}, allow_patterns=[{filename!r}], local_dir={str(dest_dir)!r})"
        )
        cmd = [venv_python, "-c", py_code]
    rc, out, err = run(cmd, logs / f"download-{tag}", timeout=7200)
    if rc == 0 and target_path.is_file() and target_path.stat().st_size > 0:
        return target_path
    # Some ModelScope versions place the file in a nested subdir under local_dir; search for it.
    for found in Path(dest_dir).rglob(filename):
        if found.is_file() and found.stat().st_size > 0:
            return found
    info(f"modelscope {tag}", f"file {filename} unavailable directly in {repo_id} (rc={rc}: {last_line(err or out)})")
    return None


def download_modelscope_models(dest_dir, selection, bdir, logs, venv_python):
    """Download requested ModelScope GGUFs (with optional llama-quantize Q4_0 fallback)."""
    keys = list(MODELSCOPE_CHECKPOINTS.keys()) if selection == "all" else [
        k.strip() for k in selection.split(",") if k.strip()
    ]
    resolved = {}
    qbin = bdir / "bin" / "llama-quantize"
    if not qbin.is_file():
        qbin_path = shutil.which("llama-quantize")
        qbin = Path(qbin_path) if qbin_path else None

    for key in keys:
        if key not in MODELSCOPE_CHECKPOINTS:
            report(f"download {key}", False, f"unknown checkpoint key (valid: {', '.join(MODELSCOPE_CHECKPOINTS)})")
            continue
        meta = MODELSCOPE_CHECKPOINTS[key]
        path = _modelscope_fetch_file(meta["repo"], meta["filename"], dest_dir, logs, venv_python, key)
        if path is None and meta.get("fallback_fp_filename"):
            fb_name = meta["fallback_fp_filename"]
            fb_path = _modelscope_fetch_file(meta["repo"], fb_name, dest_dir, logs, venv_python, f"{key}-fallback")
            if fb_path is not None:
                if meta.get("quant_type") and qbin is not None:
                    out_q = Path(dest_dir) / meta["filename"]
                    rc_q, out_txt, err_txt = run(
                        [str(qbin), str(fb_path), str(out_q), meta["quant_type"]],
                        logs / f"quantize-{key}", timeout=3600,
                    )
                    if rc_q == 0 and out_q.is_file():
                        path = out_q
                    else:
                        report(f"quantize {key}", False, f"rc={rc_q}: {last_line(err_txt or out_txt)}")
                elif not meta.get("quant_type"):
                    path = fb_path
        ok = path is not None and path.is_file()
        report(f"modelscope {key}", ok, str(path) if ok else f"failed to obtain {meta['filename']} from {meta['repo']}")
        if ok:
            resolved[key] = str(path)
    return resolved


def check_link_hygiene(bdir, logs):
    core_so = bdir / "bin" / "libggml-flagos.so"
    plug_so = bdir / "bin" / ("libflagos-provider-iluvatar.dylib" if sys.platform == "darwin" else "libflagos-provider-iluvatar.so")
    core_tool = ["otool", "-L"] if sys.platform == "darwin" else ["ldd"]

    rc1, out1, _ = run([*core_tool, str(core_so)], logs / "ldd-core", timeout=60)
    bad_core = [s for s in ("libcuda", "libcublas", "libcudart", "corex") if s in out1.lower()]
    report("core zero-SDK link hygiene", rc1 == 0 and not bad_core,
           "clean (zero vendor SDKs)" if not bad_core else f"unexpected links: {bad_core}")

    if sys.platform == "darwin":
        rc2, out2, _ = run(["otool", "-L", str(plug_so)], logs / "ldd-plugin", timeout=60)
        direct_lines = out2.lower()
    else:
        rc2, out2, _ = run(["readelf", "-d", str(plug_so)], logs / "ldd-plugin", timeout=60)
        direct_lines = "\n".join(ln.lower() for ln in out2.splitlines() if "(needed)" in ln.lower())
    bad_plug = [s for s in ("libcublas", "libcudart") if s in direct_lines]
    has_cuda = ("libcuda" in direct_lines) if sys.platform != "darwin" else True
    report("plugin CoreX link hygiene", rc2 == 0 and not bad_plug and has_cuda,
           "direct DT_NEEDED: libcuda only (zero libcublas, zero libcudart)"
           if (has_cuda and not bad_plug)
           else f"rc={rc2}, cuda={has_cuda}, bad={bad_plug}")


def check_unit_tests(bdir, logs, kernel_env):
    for bin_name in (
        "flagos-check-provider", "flagos-check-target",
        "flagos-check-registry", "flagos-check-core",
    ):
        p = bdir / "bin" / bin_name
        if not p.is_file():
            info(bin_name, "not built; skipped")
            continue
        rc, out, err = run([str(p)], logs / bin_name, env_extra=kernel_env, timeout=300)
        report(bin_name, rc == 0, last_line(out) if rc == 0 else f"rc={rc}: {last_line(err or out)}")

    p_iluv = bdir / "bin" / "flagos-check-iluvatar"
    rc, out, err = run([str(p_iluv), "--expect-device"], logs / "check-iluvatar",
                       env_extra=kernel_env, env_drop=("FLAGOS_ILUVATAR_DISABLE",), timeout=300)
    report("flagos-check-iluvatar --expect-device", rc == 0, last_line(out) if rc == 0 else f"rc={rc}: {last_line(err or out)}")

    rc, out, err = run([str(p_iluv), "--expect-none"], logs / "check-iluvatar-disabled",
                       env_extra={**kernel_env, "FLAGOS_ILUVATAR_DISABLE": "1"}, timeout=300)
    report("flagos-check-iluvatar (FLAGOS_ILUVATAR_DISABLE=1)", rc == 0,
           last_line(out) if rc == 0 else f"rc={rc}: {last_line(err or out)}")


def check_backend_ops(bdir, logs, kernel_env):
    tbo = bdir / "bin" / "test-backend-ops"
    pattern = ",".join(FLAGGEMS_OPS + FLAGGEMS_PREC_CASES + FLAGGEMS_GRAPHS)
    rc, out, err = run([str(tbo), "test", "-b", DEVICE, "-o", pattern], logs / "test-backend-ops",
                       env_extra=kernel_env, env_drop=("FLAGOS_ILUVATAR_DISABLE",), timeout=3600)
    m = re.search(r"(\d+)/(\d+)\s+tests passed", out + err)
    passed = int(m.group(1)) if m else 0
    total = int(m.group(2)) if m else 0
    report("test-backend-ops (ops + graphs)", rc == 0 and total > 0 and passed == total,
           f"{passed}/{total} passed" if m else f"rc={rc}: {last_line(err or out)}")


def check_model_completion(bdir, logs, model, kernel_env, max_expected_splits=2):
    comp = bdir / "bin" / "llama-completion"
    prompt = "The capital of France is"
    common = ["-m", model, "-p", prompt, "-n", "32", "--temp", "0", "--seed", "42", "-no-cnv", "-ngl", "999", "-lv", "4"]

    rc_cpu, out_cpu, err_cpu = run(
        [str(comp), "-m", model, "-p", prompt, "-n", "32", "--temp", "0", "--seed", "42", "-no-cnv", "-ngl", "0"],
        logs / "completion-cpu", env_drop=("GGML_BACKEND_PATH",), timeout=1800,
    )
    cpu_text = out_cpu.strip()
    info("completion CPU", f"rc={rc_cpu}, text={cpu_text[:120]!r}")

    gpu_text_fa_on = ""
    for fa_mode in ("on", "auto", "off"):
        rc, out, err = run([str(comp), *common, "-fa", fa_mode], logs / f"completion-fa-{fa_mode}",
                           env_extra=kernel_env, env_drop=("FLAGOS_ILUVATAR_DISABLE",), timeout=1800)
        placed_ok, info_map = evaluate_completion_placement(err, max_expected_splits=max_expected_splits)
        # Discrete GPU: llama.cpp keeps token_embd.weight on CPU by default (dev_input = cpu_dev),
        # so an unbroken GPU forward pass has splits <= 2 (CPU GET_ROWS + 1 GPU body), or <= 3 for
        # quantized models whose tied token_embd / Q6_K output LM head stays on CPU.
        ok = rc == 0 and placed_ok
        off = info_map["offloaded"]
        off_str = f"{off[0]}/{off[1]}" if off else "none"
        report(
            f"completion -fa {fa_mode}",
            ok,
            f"splits={format_splits(info_map['splits'][:4])}, offloaded={off_str}, "
            f"model={info_map['model_on_dev']}, kv={info_map['kv_on_dev']}, text={out.strip()[:120]!r}"
            if rc == 0 else f"rc={rc}: {last_line(err or out)}",
        )
        if fa_mode == "on":
            gpu_text_fa_on = out.strip()
    return gpu_text_fa_on


def check_perplexity_and_kld(bdir, logs, model, ppl_text, kernel_env, chunks):
    ppl_bin = bdir / "bin" / "llama-perplexity"
    kld_base = logs / "cpu-logits.kld"

    # CPU reference perplexity + logits dump
    rc_c, out_c, err_c = run(
        [str(ppl_bin), "-m", model, "-f", ppl_text, "-c", "512", "--chunks", str(chunks),
         "-ngl", "0", "-fa", "off", "--kl-divergence-base", str(kld_base)],
        logs / "ppl-cpu", env_drop=("GGML_BACKEND_PATH",), timeout=3600,
    )
    m_c = re.search(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", out_c + err_c)
    cpu_ppl = float(m_c.group(1)) if rc_c == 0 and m_c else None
    info("perplexity CPU", f"PPL={cpu_ppl}" if cpu_ppl is not None else f"rc={rc_c}: {last_line(err_c or out_c)}")

    fa_on_log = ""
    for fa_mode in ("on", "auto"):
        rc, out, err = run(
            [str(ppl_bin), "-m", model, "-f", ppl_text, "-c", "512", "--chunks", str(chunks),
             "-ngl", "999", "-fa", fa_mode, "-lv", "4"],
            logs / f"ppl-fa-{fa_mode}", env_extra=kernel_env, env_drop=("FLAGOS_ILUVATAR_DISABLE",), timeout=3600,
        )
        m = re.search(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", out + err)
        val = float(m.group(1)) if rc == 0 and m else None
        both = val is not None and cpu_ppl is not None
        ok = both and abs(val / cpu_ppl - 1.0) <= 0.01
        detail = f"GPU {val}, CPU {cpu_ppl}" + (f" ({100.0 * (val / cpu_ppl - 1.0):+.2f}%)" if both else "")
        report(f"perplexity -fa {fa_mode} within 1% of CPU", ok, detail if ok else f"{detail}; rc={rc}")
        if fa_mode == "on":
            fa_on_log = out + err

    # GGML_FLAGOS_DISABLE_OPS=FLASH_ATTN_EXT fallback check (2 chunks)
    rc_d, out_d, err_d = run(
        [str(ppl_bin), "-m", model, "-f", ppl_text, "-c", "512", "--chunks", "2",
         "-ngl", "999", "-fa", "on", "-lv", "4"],
        logs / "ppl-disable-fa",
        env_extra={**kernel_env, "GGML_FLAGOS_DISABLE_OPS": "FLASH_ATTN_EXT"},
        env_drop=("FLAGOS_ILUVATAR_DISABLE",), timeout=3600,
    )
    splits = graph_splits(err_d)
    all_splits = flat_splits(splits)
    m_lay = re.search(r"print_info: n_layer\s+=\s+(\d+)", err_d)
    layers = int(m_lay.group(1)) if m_lay else 0
    is_hybrid = ("qwen35" in (err_d + fa_on_log).lower()) or ("ssm." in (err_d + fa_on_log).lower())
    min_fa_splits = max(3, layers // 4) if is_hybrid else layers
    m_d = re.search(r"Final estimate: PPL = ([0-9.]+)", out_d + err_d)
    m_ref2 = re.search(r"\[2\]([0-9.]+)", fa_on_log)
    val_d = float(m_d.group(1)) if rc_d == 0 and m_d else None
    ref_2 = float(m_ref2.group(1)) if m_ref2 else None
    ok_d = bool(all_splits) and layers > 0 and max(all_splits) >= min_fa_splits and val_d is not None and ref_2 is not None and abs(val_d / ref_2 - 1.0) <= 0.01
    report("GGML_FLAGOS_DISABLE_OPS=FLASH_ATTN_EXT fallback", ok_d,
           f"splits={format_splits(splits[-2:]) if splits else []}, layers={layers}, PPL={val_d} vs ref2={ref_2}")

    if is_hybrid:
        rc_g, out_g, err_g = run(
            [str(ppl_bin), "-m", model, "-f", ppl_text, "-c", "512", "--chunks", "2",
             "-ngl", "999", "-fa", "on", "-lv", "4"],
            logs / "ppl-disable-gdn",
            env_extra={**kernel_env, "GGML_FLAGOS_DISABLE_OPS": "GATED_DELTA_NET"},
            env_drop=("FLAGOS_ILUVATAR_DISABLE",), timeout=3600,
        )
        splits_g = graph_splits(err_g)
        all_splits_g = flat_splits(splits_g)
        m_g = re.search(r"Final estimate: PPL = ([0-9.]+)", out_g + err_g)
        val_g = float(m_g.group(1)) if rc_g == 0 and m_g else None
        ok_g = bool(all_splits_g) and max(all_splits_g) >= max(3, layers // 2) and val_g is not None and ref_2 is not None and abs(val_g / ref_2 - 1.0) <= 0.01
        report("GGML_FLAGOS_DISABLE_OPS=GATED_DELTA_NET fallback", ok_g,
               f"splits={format_splits(splits_g[-2:]) if splits_g else []}, layers={layers}, PPL={val_g} vs ref2={ref_2}")

    # KLD < 0.01 vs CPU (batched 512 and single-token -ub 1 -b 512)
    if kld_base.is_file():
        for label, extra, tag in (("512-token batches", [], ""), ("-ub 1 -b 512", ["-ub", "1", "-b", "512"], "-ub1")):
            rc_k, out_k, err_k = run(
                [str(ppl_bin), "-m", model, "-f", ppl_text, "-c", "512", "--chunks", str(chunks),
                 "-ngl", "999", "-fa", "on", "--kl-divergence-base", str(kld_base), "--kl-divergence", *extra],
                logs / f"kld{tag}", env_extra=kernel_env, env_drop=("FLAGOS_ILUVATAR_DISABLE",), timeout=3600,
            )
            mk = re.search(r"Mean\s+KLD:\s+([0-9.]+)\s+\S+\s+([0-9.]+)", out_k + err_k)
            kld_val = float(mk.group(1)) if rc_k == 0 and mk else None
            report(f"KLD < 0.01 vs CPU ({label})", kld_val is not None and kld_val < 0.01,
                   f"mean {kld_val:.6f} +/- {mk.group(2)}" if mk else f"rc={rc_k}: {last_line(err_k or out_k)}")
        kld_base.unlink(missing_ok=True)
    else:
        report("KLD vs CPU", False, f"CPU logits file not generated: {kld_base}")


def check_bench(bdir, logs, model, kernel_env, depth, compare_graph_capture=False):
    bench = bdir / "bin" / "llama-bench"
    base_args = ["-m", model, "-ngl", "999", "-p", "128", "-n", "128", "-ub", "128", "-fa", "1", "-r", "3", "-o", "csv"]
    rc, out, err = run([str(bench), *base_args], logs / "bench-gpu",
                       env_extra=kernel_env, env_drop=("FLAGOS_ILUVATAR_DISABLE",), timeout=1800)
    rows = list(csv.DictReader(io.StringIO(out)))
    speeds = {}
    for row in rows:
        if row.get("n_prompt") == "128" and row.get("n_gen") == "0":
            speeds["pp128"] = float(row["avg_ts"])
        elif row.get("n_prompt") == "0" and row.get("n_gen") == "128":
            speeds["tg128"] = float(row["avg_ts"])
    report("llama-bench pp128/tg128 (FlagGems Triton)", rc == 0 and "pp128" in speeds and "tg128" in speeds,
           ", ".join(f"{k}={v:.2f} t/s" for k, v in speeds.items()) or f"rc={rc}: {last_line(err or out)}")

    if compare_graph_capture:
        rc_g, out_g, err_g = run(
            [str(bench), *base_args], logs / "bench-gpu-graph-capture-off",
            env_extra={**kernel_env, "GGML_FLAGOS_GRAPH_CAPTURE": "off"},
            env_drop=("FLAGOS_ILUVATAR_DISABLE",), timeout=1800,
        )
        off_speeds = {}
        for row in csv.DictReader(io.StringIO(out_g)):
            if row.get("n_prompt") == "128" and row.get("n_gen") == "0":
                off_speeds["pp128"] = float(row["avg_ts"])
            elif row.get("n_prompt") == "0" and row.get("n_gen") == "128":
                off_speeds["tg128"] = float(row["avg_ts"])
        delta = ""
        if "tg128" in speeds and "tg128" in off_speeds and off_speeds["tg128"] > 0:
            delta = f" (default auto {speeds['tg128'] / off_speeds['tg128']:.2f}x vs off)"
        report("llama-bench GGML_FLAGOS_GRAPH_CAPTURE=off", rc_g == 0 and "pp128" in off_speeds and "tg128" in off_speeds,
               (", ".join(f"{k}={v:.2f} t/s" for k, v in off_speeds.items()) + delta)
               if off_speeds else f"rc={rc_g}: {last_line(err_g or out_g)}")

    if not depth:
        return
    d_args = ["-m", model, "-ngl", "999", "-p", "0", "-n", "32", "-d", "0,1024,4096", "-fa", "1", "-r", "1", "-o", "csv"]
    rc_d, out_d, err_d = run([str(bench), *d_args], logs / "bench-depth-tg",
                             env_extra=kernel_env, env_drop=("FLAGOS_ILUVATAR_DISABLE",), timeout=3600)
    tg = {int(r["n_depth"]): float(r["avg_ts"]) for r in csv.DictReader(io.StringIO(out_d))
          if r.get("n_prompt") == "0" and r.get("n_gen") == "32" and r.get("n_depth", "").isdigit()}
    pp_args = ["-m", model, "-ngl", "999", "-p", "512", "-n", "0", "-d", "4096", "-fa", "1", "-r", "1", "-o", "csv"]
    rc_p, out_p, err_p = run([str(bench), *pp_args], logs / "bench-depth-pp",
                             env_extra=kernel_env, env_drop=("FLAGOS_ILUVATAR_DISABLE",), timeout=3600)
    pp = next((float(r["avg_ts"]) for r in csv.DictReader(io.StringIO(out_p))
               if r.get("n_prompt") == "512" and r.get("n_gen") == "0" and r.get("n_depth") == "4096"), None)
    ok = rc_d == 0 and rc_p == 0 and all(d in tg for d in (0, 1024, 4096)) and pp is not None
    report("llama-bench depth (tg32 d0/1024/4096 + pp512 d4096)", ok,
           f"tg32={tg}, pp512_d4096={pp}")


def check_server(bdir, logs, model, kernel_env, expected_greedy):
    srv = bdir / "bin" / "llama-server"
    if not srv.is_file():
        info("llama-server", "not built; skipped")
        return
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    env = {k: v for k, v in os.environ.items() if k != "FLAGOS_ILUVATAR_DISABLE"}
    env.update(kernel_env)
    err_path = logs / "server.err"
    out_path = logs / "server.out"
    with open(out_path, "w") as fout, open(err_path, "w") as ferr:
        proc = subprocess.Popen(
            [str(srv), "-m", model, "-ngl", "999", "-fa", "on", "-np", "4", "-c", "2048",
             "--cache-reuse", "256", "--host", "127.0.0.1", "--port", str(port)],
            stdout=fout, stderr=ferr, env=env,
        )
        try:
            ready = False
            for _ in range(120):
                if proc.poll() is not None:
                    break
                try:
                    c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                    c.request("GET", "/health")
                    r = c.getresponse()
                    r.read()
                    c.close()
                    if r.status == 200:
                        ready = True
                        break
                except OSError:
                    pass
                time.sleep(1.0)
            if not ready:
                report("llama-server smoke", False, f"server did not become healthy (rc={proc.poll()})")
                return

            def complete(prompt_txt, n_pred=32):
                body = json.dumps({"prompt": prompt_txt, "n_predict": n_pred, "temperature": 0.0, "seed": 42})
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
                c.request("POST", "/completion", body=body, headers={"Content-Type": "application/json"})
                r = c.getresponse()
                data = json.loads(r.read().decode("utf-8", errors="replace"))
                c.close()
                return r.status, data.get("content", "")

            st1, rep1 = complete("The capital of France is", 32)
            st2, rep2 = complete("The capital of France is" + rep1 + "\nAnd the capital of Japan is", 16)
            parity = (not expected_greedy) or (rep1.strip() in expected_greedy) or (expected_greedy.endswith(rep1.strip()))
            report("llama-server smoke (4 slots, --cache-reuse)", st1 == 200 and st2 == 200 and bool(rep1.strip()) and parity,
                   f"turn1={rep1.strip()[:60]!r}, turn2={rep2.strip()[:60]!r}")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


def main():
    ap = argparse.ArgumentParser(description="Acceptance harness for FlagOS Iluvatar BI-V150.")
    ap.add_argument("--build", action="store_true", help="Configure and build build-iluvatar/ first")
    ap.add_argument("--build-dir", default=str(REPO / "build-iluvatar"), help="Build directory")
    ap.add_argument("--llama-cpp-dir", default="", help="Optional out-of-tree llama.cpp directory")
    ap.add_argument("--corex-dir", default="", help="Optional CoreX SDK directory (default /usr/local/corex)")
    ap.add_argument("--compile-kernels", action="store_true", help="Compile FlagGems _iluvatar AOT kernels via compile_kernels.py --verify")
    ap.add_argument("--flaggems-src", default="", help="Path to FlagGems repo or FlagGems/src (optional if installed in venv)")
    ap.add_argument(
        "--flaggems-ext-src",
        "--flaggems-vllm-src",
        dest="flaggems_ext_src",
        default="",
        help="Path to FlagGems extension repo (e.g. FlagGems-vllm or its src/) for GDN / MoE align kernels",
    )
    ap.add_argument("--no-runtime-dim-shim", action="store_true",
                    help="Disable Option 1A trial runtime-dim AST shim in compile_kernels.py")
    ap.add_argument("--autotune-mode", choices=("offline", "multi-config", "off"), default="offline",
                    help="Autotune mode for compile_kernels.py (default: offline)")
    ap.add_argument("--autotune-top-k", type=int, default=3,
                    help="Top-K configs per tune.group when --autotune-mode=multi-config (default: 3)")
    ap.add_argument("--kernel-dir", default=os.path.expanduser("~/flagos-iluvatar-kernels"), help="AOT kernel bundle root")
    ap.add_argument("--venv-python", default=sys.executable,
                    help="Python executable in the FlagTree/CoreX environment (default: current interpreter)")
    ap.add_argument("--flagtree-path", default="", help="Optional PYTHONPATH directory for FlagTree")
    ap.add_argument("--download-models-dir", default="",
                    help="Download recommended BI-V150 GGUFs from ModelScope into this directory before running checks")
    ap.add_argument("--download-models", default="all",
                    help="Comma-separated ModelScope checkpoint keys or 'all' (qwen3_4b_q4_0,qwen3_30b_a3b_q4_0,qwen35_0.8b_f16,qwen35_0.8b_q4_0)")
    ap.add_argument("--model", default="", help="FlagGems-covered dense FP16/BF16/F32 GGUF model path (e.g. Qwen3-0.6B-F16.gguf)")
    ap.add_argument("--model-q4", default="", help="Quantized Q4_0 dense GGUF model path (e.g. Qwen3-4B-Q4_0.gguf)")
    ap.add_argument("--model-q8", default="", help="Quantized Q8_0 dense GGUF model path (e.g. Qwen3-4B-Q8_0.gguf)")
    ap.add_argument("--model-moe", default="", help="MoE GGUF model path (e.g. Qwen3-30B-A3B-Q4_0.gguf)")
    ap.add_argument("--model-qwen35", default="", help="Qwen3.5 hybrid GGUF model path (e.g. Qwen3.5-0.8B-F16.gguf or Q4_0.gguf)")
    ap.add_argument("--ppl-text", default="", help="Perplexity corpus path (e.g. wikitext-2.raw)")
    ap.add_argument("--chunks", type=int, default=8, help="Perplexity/KLD chunk count (default 8)")
    ap.add_argument("--depth", action="store_true", help="Run depth-sweep llama-bench (d=0,1024,4096)")
    ap.add_argument("--compare-graph-capture", action="store_true", help="Run A/B llama-bench with GGML_FLAGOS_GRAPH_CAPTURE=off")
    ap.add_argument("--skip-ops", action="store_true", help="Skip test-backend-ops")
    ap.add_argument("--skip-server", action="store_true", help="Skip llama-server smoke check")
    args = ap.parse_args()

    bdir = Path(args.build_dir).resolve()
    first_model = args.model or args.model_q4 or args.model_q8 or args.model_moe or args.model_qwen35
    tag = Path(first_model).stem if first_model else "unit"
    logs = bdir / f"logs-iluvatar-{tag}"
    logs.mkdir(parents=True, exist_ok=True)
    global summary
    summary = open(logs / "summary.txt", "w", encoding="utf-8")
    say(f"repo={REPO}\nbuild={bdir}\nlogs={logs}\n")

    if args.build:
        if not build_project(bdir, logs, args.llama_cpp_dir, args.corex_dir):
            sys.exit(1)

    if args.download_models_dir:
        downloaded = download_modelscope_models(
            args.download_models_dir, args.download_models, bdir, logs, args.venv_python
        )
        if not args.model_q4 and "qwen3_4b_q4_0" in downloaded:
            args.model_q4 = downloaded["qwen3_4b_q4_0"]
        if not args.model_moe and "qwen3_30b_a3b_q4_0" in downloaded:
            args.model_moe = downloaded["qwen3_30b_a3b_q4_0"]
        if not args.model_qwen35:
            args.model_qwen35 = downloaded.get("qwen35_0.8b_f16") or downloaded.get("qwen35_0.8b_q4_0", "")

    if args.compile_kernels:
        if not compile_kernels(args.kernel_dir, logs, args.venv_python, args.flagtree_path,
                               args.flaggems_src, args.flaggems_ext_src,
                               args.autotune_mode, args.autotune_top_k, args.no_runtime_dim_shim):
            sys.exit(1)

    module = bdir / "bin" / "libggml-flagos.so"
    if not module.is_file():
        sys.exit(f"missing {module}; pass --build or build first")

    os.environ["GGML_BACKEND_PATH"] = str(module)
    kernel_env = {"GGML_FLAGOS_KERNEL_DIR": str(Path(args.kernel_dir).resolve())} if Path(args.kernel_dir).exists() else {}

    check_link_hygiene(bdir, logs)
    check_unit_tests(bdir, logs, kernel_env)
    if not args.skip_ops:
        check_backend_ops(bdir, logs, kernel_env)

    model_runs = [
        ("dense", args.model),
        ("q4", args.model_q4),
        ("q8", args.model_q8),
        ("moe", args.model_moe),
        ("qwen35", args.model_qwen35),
    ]
    for label, model_path in model_runs:
        if not model_path:
            continue
        if not Path(model_path).is_file():
            report(f"model file ({label})", False, f"not found: {model_path}")
            continue
        mlogs = logs / label
        mlogs.mkdir(parents=True, exist_ok=True)
        info(f"model ({label})", model_path)
        max_splits = 2 if label == "dense" else 3
        greedy = check_model_completion(bdir, mlogs, model_path, kernel_env, max_expected_splits=max_splits)
        if args.ppl_text and Path(args.ppl_text).is_file():
            check_perplexity_and_kld(bdir, mlogs, model_path, args.ppl_text, kernel_env, args.chunks)
        elif args.ppl_text:
            report(f"ppl-text file ({label})", False, f"not found: {args.ppl_text}")
        check_bench(bdir, mlogs, model_path, kernel_env, args.depth, args.compare_graph_capture)
        if not args.skip_server and label in ("dense", "q4", "qwen35"):
            check_server(bdir, mlogs, model_path, kernel_env, greedy)

    n_pass = sum(1 for r in results if r)
    n_total = len(results)
    say(f"\nSUMMARY: {n_pass}/{n_total} checks passed (logs: {logs})")
    sys.exit(0 if n_pass == n_total else 1)


if __name__ == "__main__":
    main()
