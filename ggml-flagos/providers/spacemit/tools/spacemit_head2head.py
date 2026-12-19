#!/usr/bin/env python3
"""Local K3 CLI head-to-head benchmark & accuracy parity harness:
FlagOS:SpacemiT:0 (this repo) vs. SPACEMIT0 (spacemit-com/llama.cpp@mtmd-backend).

Zero external dependencies (Python 3 standard library only). Reuses helpers from
spacemit_check.py and spacemit_ttft.py in the same directory.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import math
import os
import platform
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import spacemit_check as sc
import spacemit_ttft as st

REPO = Path(__file__).resolve().parents[4]
DEFAULT_MODELS = [
    Path.home() / "models" / "Qwen3-0.6B-Q4_0.gguf",
    Path.home() / "models" / "Qwen3-4B-Q4_0.gguf",
]
ALL_SUITES = ("ops", "tbo-perf", "e2e", "ttft", "accuracy", "ablations")
TBO_PERF_OPS = ("MUL_MAT", "FLASH_ATTN_EXT", "RMS_NORM", "ROPE", "SWIGLU", "ADD", "MUL")

LIVE_PROCS: list[subprocess.Popen[Any]] = []


def _cleanup_procs(*_args: Any) -> None:
    for proc in list(LIVE_PROCS):
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        except OSError:
            pass
    LIVE_PROCS.clear()


def _on_signal(signum: int, _frame: Any) -> None:
    _cleanup_procs()
    sys.exit(128 + signum)


signal.signal(signal.SIGINT, _on_signal)
signal.signal(signal.SIGTERM, _on_signal)


@dataclass
class TargetSpec:
    key: str            # "flagos" or "mtmd" (or "cpu" in --baseline-cpu host self-test)
    label: str          # Display label, e.g. "FlagOS:SpacemiT:0" or "SPACEMIT0"
    device: str         # ggml device name for -b <DEVICE>
    bin_dir: Path       # Directory containing llama-bench, llama-completion, etc.
    op_bench: Path | None = None
    env_extra: dict[str, str] = field(default_factory=dict)
    env_drop: tuple[str, ...] = ()
    bench_lm_flags: list[str] = field(default_factory=list)
    ppl_fa_flags: list[str] = field(default_factory=lambda: ["-fa", "on"])
    server_cache_ram_flags: list[str] = field(default_factory=list)
    device_flags: list[str] = field(default_factory=list)
    completion_bin: Path | None = None


def log_line(msg: str) -> None:
    ts = dt.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def run_cmd(
    cmd: list[str],
    log_stem: Path,
    env_extra: dict[str, str] | None = None,
    env_drop: tuple[str, ...] = (),
    timeout: int = 1800,
    cwd: Path | None = None,
) -> tuple[int, str, str]:
    env = {k: v for k, v in os.environ.items() if k not in env_drop}
    if env_extra:
        env.update(env_extra)
    log_stem.parent.mkdir(parents=True, exist_ok=True)
    try:
        p = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout,
            cwd=str(cwd) if cwd else None,
            errors="replace",
        )
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode(errors="replace")
        err = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode(errors="replace")
        rc, err = -1, err + f"\ntimeout after {timeout} s\n"
    except FileNotFoundError:
        rc, out, err = -1, "", f"not found: {cmd[0]}\n"
    Path(f"{log_stem}.out").write_text(out, encoding="utf-8")
    Path(f"{log_stem}.err").write_text(err, encoding="utf-8")
    return rc, out, err


def find_flagos_module(build_dir: Path) -> Path | None:
    for name in ("libggml-flagos.so", "libggml-flagos.dylib"):
        p = build_dir / "bin" / name
        if p.is_file():
            return p
    return None


def find_completion_bin(bin_dir: Path) -> Path | None:
    for name in ("llama-completion", "llama-cli"):
        p = bin_dir / name
        if p.is_file():
            return p
    return None


def probe_cli_flags(target: TargetSpec, raw_dir: Path) -> None:
    """Detect llama-bench (-lm vs -mmp), llama-perplexity (-fa on vs -fa), and llama-server (--cache-ram)."""
    bench_bin = target.bin_dir / "llama-bench"
    if bench_bin.is_file():
        _, out, err = run_cmd(
            [str(bench_bin), "--help"],
            raw_dir / f"help-bench-{target.key}",
            env_extra=target.env_extra,
            env_drop=target.env_drop,
            timeout=60,
        )
        txt = out + err
        if "-lm," in txt or "--load-mode" in txt or " -lm " in txt:
            target.bench_lm_flags = ["-lm", "none"]
        elif "-mmp," in txt or "--mmap" in txt or " -mmp " in txt:
            target.bench_lm_flags = ["-mmp", "0"]
        else:
            target.bench_lm_flags = []

    ppl_bin = target.bin_dir / "llama-perplexity"
    if ppl_bin.is_file():
        _, out, err = run_cmd(
            [str(ppl_bin), "--help"],
            raw_dir / f"help-ppl-{target.key}",
            env_extra=target.env_extra,
            env_drop=target.env_drop,
            timeout=60,
        )
        txt = out + err
        if re.search(r"--flash-attn\s+\[?on\|off", txt) or re.search(r"-fa\s+\[?on\|off", txt) or "{on,off,auto}" in txt:
            target.ppl_fa_flags = ["-fa", "on"]
        elif "-fa" in txt or "--flash-attn" in txt:
            target.ppl_fa_flags = ["-fa"]
        else:
            target.ppl_fa_flags = []

    srv_bin = target.bin_dir / "llama-server"
    if srv_bin.is_file():
        _, out, err = run_cmd(
            [str(srv_bin), "--help"],
            raw_dir / f"help-server-{target.key}",
            env_extra=target.env_extra,
            env_drop=target.env_drop,
            timeout=60,
        )
        txt = out + err
        if "--cache-ram" in txt:
            target.server_cache_ram_flags = ["--cache-ram", "0"]
        else:
            target.server_cache_ram_flags = []

    target.completion_bin = find_completion_bin(target.bin_dir)


def read_thermals() -> dict[str, float]:
    temps: dict[str, float] = {}
    thermal_root = Path("/sys/class/thermal")
    if not thermal_root.is_dir():
        return temps
    for zone in sorted(thermal_root.glob("thermal_zone*")):
        temp_file = zone / "temp"
        type_file = zone / "type"
        try:
            raw_t = temp_file.read_text().strip()
            val = float(raw_t)
            if val > 1000.0:
                val /= 1000.0
            label = type_file.read_text().strip() if type_file.is_file() else zone.name
            temps[f"{zone.name}:{label}"] = round(val, 1)
        except (OSError, ValueError):
            pass
    return temps


def read_cpu_governor() -> str | None:
    p = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    try:
        return p.read_text().strip()
    except OSError:
        return None


def git_info(repo_dir: Path | None) -> dict[str, Any]:
    if not repo_dir or not (repo_dir / ".git").exists():
        return {"path": str(repo_dir) if repo_dir else None, "sha": None}
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        branch = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(repo_dir), "status", "--porcelain"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        return {"path": str(repo_dir), "sha": sha, "branch": branch, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"path": str(repo_dir), "sha": None}


def resolve_spert_dir(user_spert: str | None, staging_parent: Path) -> Path | None:
    candidates: list[Path] = []
    if user_spert:
        candidates.append(Path(user_spert).expanduser().resolve())
    if os.environ.get("SPERT_DIR"):
        candidates.append(Path(os.environ["SPERT_DIR"]).expanduser().resolve())
    candidates.append(Path.home() / "spine-runtime")
    for cand in candidates:
        if (cand / "include").is_dir() and (cand / "lib").is_dir():
            return cand

    # Fallback: stage symlinks from system-installed /usr/local headers & libspert.so
    sys_inc = Path("/usr/local/include")
    sys_libs = [Path("/usr/local/lib/libspert.so"), Path("/usr/lib/libspert.so"), Path("/usr/lib/riscv64-linux-gnu/libspert.so")]
    found_lib = next((p for p in sys_libs if p.is_file()), None)
    found_hdrs = list(sys_inc.glob("spert*.h*")) if sys_inc.is_dir() else []
    if found_lib and found_hdrs:
        staged = staging_parent / ".spert-staging"
        (staged / "include").mkdir(parents=True, exist_ok=True)
        (staged / "lib").mkdir(parents=True, exist_ok=True)
        for hdr in found_hdrs:
            dst = staged / "include" / hdr.name
            if not dst.exists():
                dst.symlink_to(hdr)
        dst_lib = staged / "lib" / found_lib.name
        if not dst_lib.exists():
            dst_lib.symlink_to(found_lib)
        return staged
    return None


def infer_mtmd_src_from_build(mtmd_build: Path) -> Path | None:
    cache = mtmd_build / "CMakeCache.txt"
    if cache.is_file():
        for line in cache.read_text(errors="replace").splitlines():
            if line.startswith("CMAKE_HOME_DIRECTORY:INTERNAL="):
                p = Path(line.split("=", 1)[1].strip())
                if (p / "ggml" / "include").is_dir():
                    return p
    if (mtmd_build.parent / "ggml" / "include").is_dir():
        return mtmd_build.parent
    return None


def tcm_release(tcm_dir: str, raw_dir: Path, tag: str) -> None:
    tool = sc.tcm_tool(tcm_dir, "tcmrelease")
    if tool:
        run_cmd([tool, "--apply"], raw_dir / f"tcmrelease-{tag}", timeout=120)


def tcm_info(tcm_dir: str, raw_dir: Path, tag: str) -> dict[str, Any]:
    tool = sc.tcm_tool(tcm_dir, "tcmtest")
    if not tool:
        return {"checked": False, "marked": None, "detail": "tcmtest unavailable"}
    rc, out, _ = run_cmd([tool, "info"], raw_dir / f"tcmtest-{tag}", timeout=120)
    marked = sum("is_acquired=1" in ln for ln in out.splitlines())
    return {"checked": True, "rc": rc, "marked": marked, "ok": rc == 0 and marked == 0}


# ---------------------------------------------------------------------------
# From-scratch mtmd-backend setup & portable op-bench compilation
# ---------------------------------------------------------------------------

def setup_mtmd_backend(
    mtmd_src: Path,
    mtmd_build: Path,
    mtmd_ref: str,
    mtmd_repo: str,
    spert_dir: Path | None,
    repack_parallel: bool,
    threads: int,
    need_tbo: bool,
    raw_dir: Path,
) -> None:
    if spert_dir is None:
        sys.exit(
            "Error: --setup-mtmd requires spine-runtime (SPERT_DIR). "
            "Pass --spert-dir <dir> (with include/ and lib/) or install to ~/spine-runtime."
        )

    mtmd_src = mtmd_src.expanduser().resolve()
    mtmd_build = mtmd_build.expanduser().resolve()

    if not (mtmd_src / "CMakeLists.txt").is_file():
        log_line(f"Cloning {mtmd_repo} ({mtmd_ref}) into {mtmd_src} ...")
        mtmd_src.parent.mkdir(parents=True, exist_ok=True)
        is_sha = bool(re.fullmatch(r"[0-9a-fA-F]{7,40}", mtmd_ref))
        cloned = False
        for attempt in range(1, 5):
            if mtmd_src.exists():
                shutil.rmtree(mtmd_src)
            if is_sha:
                mtmd_src.mkdir(parents=True, exist_ok=True)
                rc1, _, err1 = run_cmd(["git", "init", str(mtmd_src)], raw_dir / f"mtmd-git-init-{attempt}", timeout=60)
                rc2, _, err2 = run_cmd(
                    ["git", "-C", str(mtmd_src), "remote", "add", "origin", mtmd_repo],
                    raw_dir / f"mtmd-git-remote-{attempt}",
                    timeout=60,
                )
                rc3, _, err3 = run_cmd(
                    ["git", "-C", str(mtmd_src), "-c", "http.version=HTTP/1.1", "fetch", "--depth", "1", "origin", mtmd_ref],
                    raw_dir / f"mtmd-git-fetch-{attempt}",
                    timeout=600,
                )
                rc4, _, err4 = run_cmd(
                    ["git", "-C", str(mtmd_src), "checkout", "FETCH_HEAD"],
                    raw_dir / f"mtmd-git-checkout-{attempt}",
                    timeout=120,
                )
                rc = rc1 or rc2 or rc3 or rc4
                err = err1 + err2 + err3 + err4
            else:
                rc, _, err = run_cmd(
                    [
                        "git",
                        "-c",
                        "http.version=HTTP/1.1",
                        "clone",
                        "--depth",
                        "1",
                        "--branch",
                        mtmd_ref,
                        mtmd_repo,
                        str(mtmd_src),
                    ],
                    raw_dir / f"mtmd-clone-{attempt}",
                    timeout=600,
                )
            if rc == 0 and (mtmd_src / "CMakeLists.txt").is_file():
                cloned = True
                break
            log_line(f"  clone attempt {attempt}/4 failed (rc={rc}): {sc.last_line(err)}; retrying in {attempt * 5}s")
            time.sleep(attempt * 5)
        if not cloned:
            sys.exit(f"Error: failed to clone {mtmd_repo}@{mtmd_ref} after 4 attempts. See {raw_dir}.")
    else:
        log_line(f"Using existing mtmd-backend source at {mtmd_src}")

    gen = ["-G", "Ninja"] if shutil.which("ninja") else []
    cfg_cmd = [
        "cmake",
        "-S",
        str(mtmd_src),
        "-B",
        str(mtmd_build),
        *gen,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_SPACEMIT=ON",
        f"-DSPERT_DIR={spert_dir}",
        "-DGGML_NATIVE=OFF",
        "-DGGML_BACKEND_DL=OFF",
        "-DLLAMA_BUILD_UI=OFF",
        "-DLLAMA_BUILD_TESTS=ON",
    ]
    if repack_parallel:
        cfg_cmd.append("-DGGML_SPACEMIT_REPACK_PARALLEL=ON")

    log_line(f"Configuring mtmd-backend in {mtmd_build} (SPERT_DIR={spert_dir}) ...")
    rc, _, err = run_cmd(cfg_cmd, raw_dir / "mtmd-cmake-configure", timeout=600)
    if rc != 0:
        sys.exit(f"Error: mtmd-backend CMake configure failed (rc={rc}): {sc.last_line(err)}")

    targets = ["ggml", "llama-bench", "llama-completion", "llama-perplexity", "llama-server"]
    if need_tbo:
        targets.append("test-backend-ops")
    log_line(f"Building mtmd-backend targets ({', '.join(targets)}) with -j {threads} ...")
    rc, _, err = run_cmd(
        ["cmake", "--build", str(mtmd_build), "-j", str(threads), "--target", *targets],
        raw_dir / "mtmd-cmake-build",
        timeout=3600,
    )
    if rc != 0:
        sys.exit(f"Error: mtmd-backend build failed (rc={rc}): {sc.last_line(err)}")

    # Sanity-check SPACEMIT0 device enumeration with GGML_SPACEMIT_BACKEND=1.
    bench = mtmd_build / "bin" / "llama-bench"
    env_mtmd = {"GGML_SPACEMIT_BACKEND": "1", "GGML_SPACEMIT_WORKERS": str(threads)}
    if (spert_dir / "lib").is_dir():
        prev_ld = os.environ.get("LD_LIBRARY_PATH", "")
        env_mtmd["LD_LIBRARY_PATH"] = f"{spert_dir / 'lib'}:{prev_ld}" if prev_ld else str(spert_dir / "lib")
    rc, out, err = run_cmd(
        [str(bench), "--list-devices"],
        raw_dir / "mtmd-list-devices",
        env_extra=env_mtmd,
        env_drop=("GGML_BACKEND_PATH",),
        timeout=120,
    )
    if rc != 0 or "SPACEMIT0" not in (out + err):
        sys.exit(
            f"Error: mtmd-backend built, but SPACEMIT0 not listed by {bench} --list-devices "
            f"(rc={rc}): {sc.last_line(out + err)}"
        )
    log_line("Verified mtmd-backend device enumeration: SPACEMIT0 present.")


def build_mtmd_op_bench(
    mtmd_src: Path,
    mtmd_build: Path,
    spert_dir: Path | None,
    out_bin: Path,
    raw_dir: Path,
) -> Path:
    src_cpp = TOOLS_DIR / "spacemit_op_bench.cpp"
    inc_dir = mtmd_src / "ggml" / "include"
    lib_dir = mtmd_build / "bin"
    if not inc_dir.is_dir():
        sys.exit(f"Error: mtmd-backend ggml headers not found at {inc_dir}; pass --mtmd-src.")
    if not lib_dir.is_dir():
        sys.exit(f"Error: mtmd-backend bin/ not found at {lib_dir}.")

    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if not cxx:
        sys.exit("Error: C++ compiler (g++ / c++) not found to build mtmd-spacemit-op-bench.")

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    rpaths = [str(lib_dir)]
    if spert_dir and (spert_dir / "lib").is_dir():
        rpaths.append(str(spert_dir / "lib"))
    rpath_str = ":".join(rpaths)

    cmd = [
        cxx,
        "-O3",
        "-std=c++17",
        "-Wno-deprecated-declarations",
        f"-I{inc_dir}",
        str(src_cpp),
        f"-L{lib_dir}",
        f"-Wl,-rpath,{rpath_str}",
    ]
    if platform.system() == "Linux":
        cmd.append(f"-Wl,-rpath-link,{rpath_str}")
    cmd.extend(["-lggml", "-lggml-base", "-lpthread", "-o", str(out_bin)])

    log_line(f"Compiling portable op micro-benchmark against mtmd-backend -> {out_bin}")
    rc, _, err = run_cmd(cmd, raw_dir / "build-mtmd-op-bench", timeout=300)
    if rc != 0:
        sys.exit(f"Error: failed to compile mtmd-spacemit-op-bench (rc={rc}): {sc.last_line(err)}")
    return out_bin


# ---------------------------------------------------------------------------
# Preflight offload / graph-split probe
# ---------------------------------------------------------------------------

def run_preflight(
    targets: list[TargetSpec],
    models: list[Path],
    threads: int,
    tcm_dir: str,
    raw_dir: Path,
) -> dict[str, Any]:
    preflight: dict[str, Any] = {"devices": {}, "offload": {}}
    for idx, t in enumerate(targets):
        if idx > 0:
            tcm_release(tcm_dir, raw_dir, f"preflight-{t.key}")
        # Check --list-devices using op_bench or llama-bench or llama-completion
        probe_bin = t.op_bench if (t.op_bench and t.op_bench.is_file()) else (t.bin_dir / "llama-bench")
        if probe_bin.is_file():
            rc, out, err = run_cmd(
                [str(probe_bin), "--list-devices"],
                raw_dir / f"preflight-devices-{t.key}",
                env_extra=t.env_extra,
                env_drop=t.env_drop,
                timeout=120,
            )
            txt = sc.ANSI.sub("", out + err)
            present = t.device in txt
            preflight["devices"][t.key] = {
                "device": t.device,
                "rc": rc,
                "present": present,
                "lines": [ln.strip() for ln in txt.splitlines() if ln.strip()][:20],
            }
            log_line(f"Preflight device [{t.label}]: {'OK' if present else 'MISSING'} ({t.device})")
            if not present:
                sys.exit(f"Error: expected device {t.device!r} not reported by {probe_bin} --list-devices")

        for model in models:
            if not t.completion_bin or not t.completion_bin.is_file():
                continue
            mkey = f"{model.stem}:{t.key}"
            cmd = [
                str(t.completion_bin),
                "-m",
                str(model),
                "-p",
                "Hi",
                "-n",
                "1",
                "--temp",
                "0",
                "-no-cnv",
                "-t",
                str(threads),
                *t.device_flags,
                *t.ppl_fa_flags,
                "-lv",
                "4",
            ]
            t0 = time.perf_counter()
            rc, out, err = run_cmd(
                cmd,
                raw_dir / f"preflight-offload-{model.stem}-{t.key}",
                env_extra=t.env_extra,
                env_drop=t.env_drop,
                timeout=900,
            )
            wall_s = time.perf_counter() - t0
            txt = sc.ANSI.sub("", out + err)
            off = re.findall(r"offloaded (\d+)/(\d+) layers", txt)
            splits = sc.graph_splits(txt)
            last_splits = splits[-1] if splits else []
            bufs = [
                f"{m.group(1)} {m.group(2)} {m.group(3)} MiB"
                for m in re.finditer(r"(\S+)\s+(model|KV|compute)\s+buffer size\s*=\s*([0-9.]+)", txt)
                if float(m.group(3)) > 0
            ]
            target_bufs = [b for b in bufs if (t.key == "flagos" and "FlagOS:SpacemiT" in b) or (t.key == "mtmd" and "SPACEMIT" in b)]
            ok = rc == 0 and (t.key == "cpu" or bool(target_bufs))
            preflight["offload"][mkey] = {
                "model": model.name,
                "target": t.label,
                "rc": rc,
                "ok": ok,
                "wall_s": round(wall_s, 3),
                "offloaded": f"{off[-1][0]}/{off[-1][1]}" if off else None,
                "splits": last_splits,
                "buffers": target_bufs or bufs[:6],
            }
            log_line(
                f"Preflight offload [{model.stem} | {t.label}]: rc={rc}, "
                f"splits={last_splits or '?'}, offloaded={off[-1][0] + '/' + off[-1][1] if off else 'accel/auto'}, "
                f"wall={wall_s:.2f}s"
            )
            if t.key != "cpu" and last_splits and max(last_splits) > 10:
                log_line(
                    f"  WARN: {t.label} has high graph splits ({last_splits}); check KV/layer offload in "
                    f"{raw_dir / f'preflight-offload-{model.stem}-{t.key}.err'}"
                )
    return preflight


# ---------------------------------------------------------------------------
# Suite 1: ops — Rotated Cold-DRAM Per-Op Micro-Benchmarks
# ---------------------------------------------------------------------------

def run_suite_ops(
    targets: list[TargetSpec],
    op_suites: str,
    cold_mb: int,
    warmup: int,
    iters: int,
    chain: int,
    verify_ops: bool,
    quick: bool,
    rounds: int,
    cooldown_s: int,
    threads: int,
    tcm_dir: str,
    raw_dir: Path,
    results_fh: Any,
) -> list[dict[str, Any]]:
    log_line(f"=== Suite: ops (suites={op_suites}, cold_mb={cold_mb}, iters={iters}, rounds={rounds}) ===")
    all_rows: list[dict[str, Any]] = []
    for rd in range(rounds):
        order = targets if rd % 2 == 0 else list(reversed(targets))
        log_line(f"ops round {rd + 1}/{rounds}: order={[t.label for t in order]}")
        for idx, t in enumerate(order):
            if not t.op_bench or not t.op_bench.is_file():
                log_line(f"  skipping {t.label}: op_bench binary missing")
                continue
            if rd > 0 or idx > 0:
                tcm_release(tcm_dir, raw_dir, f"ops-r{rd}-{t.key}")
            jsonl_file = raw_dir / f"ops-r{rd}-{t.key}.jsonl"
            cmd = [
                str(t.op_bench),
                "-b",
                t.device,
                "-t",
                str(threads),
                "--suites",
                op_suites,
                "--cold-mb",
                str(cold_mb),
                "--warmup",
                str(warmup),
                "--iters",
                str(iters),
                "--chain",
                str(chain),
                "--jsonl",
                str(jsonl_file),
            ]
            if quick:
                cmd.append("--quick")
            if verify_ops and rd == 0:
                cmd.append("--verify")

            rc, _, err = run_cmd(
                cmd,
                raw_dir / f"ops-r{rd}-{t.key}",
                env_extra=t.env_extra,
                env_drop=t.env_drop,
                timeout=3600,
            )
            if rc != 0:
                log_line(f"  WARN: {t.label} op_bench exited rc={rc}: {sc.last_line(err)}")
            if jsonl_file.is_file():
                for line in jsonl_file.read_text(encoding="utf-8", errors="replace").splitlines():
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    rec["record_type"] = "op"
                    rec["target_key"] = t.key
                    rec["target_label"] = t.label
                    rec["round"] = rd
                    all_rows.append(rec)
                    results_fh.write(json.dumps(rec) + "\n")
                results_fh.flush()
            if cooldown_s > 0 and idx + 1 < len(order):
                time.sleep(cooldown_s)
        if cooldown_s > 0 and rd + 1 < rounds:
            time.sleep(cooldown_s)
    return all_rows


# ---------------------------------------------------------------------------
# Optional Suite: tbo-perf — test-backend-ops perf
# ---------------------------------------------------------------------------

TBO_PERF_RE = re.compile(r"^\s*([A-Z0-9_]+\([^)]*\)):\s+(\d+)\s+runs\s+-\s+([0-9.]+)\s+us/run\b")


def run_suite_tbo_perf(
    targets: list[TargetSpec],
    rounds: int,
    cooldown_s: int,
    tcm_dir: str,
    raw_dir: Path,
    results_fh: Any,
) -> list[dict[str, Any]]:
    log_line(f"=== Suite: tbo-perf (ops={','.join(TBO_PERF_OPS)}, rounds={rounds}) ===")
    rows: list[dict[str, Any]] = []
    for rd in range(rounds):
        order = targets if rd % 2 == 0 else list(reversed(targets))
        for idx, t in enumerate(order):
            tbo = t.bin_dir / "test-backend-ops"
            if not tbo.is_file():
                log_line(f"  skipping tbo-perf for {t.label}: {tbo} not found")
                continue
            if rd > 0 or idx > 0:
                tcm_release(tcm_dir, raw_dir, f"tbo-r{rd}-{t.key}")
            for op in TBO_PERF_OPS:
                rc, out, _ = run_cmd(
                    [str(tbo), "perf", "-o", op, "-b", t.device],
                    raw_dir / f"tbo-perf-r{rd}-{t.key}-{op.lower()}",
                    env_extra=t.env_extra,
                    env_drop=t.env_drop,
                    timeout=1800,
                )
                for line in sc.ANSI.sub("", out).splitlines():
                    m = TBO_PERF_RE.match(line)
                    if m:
                        rec = {
                            "record_type": "tbo_perf",
                            "target_key": t.key,
                            "target_label": t.label,
                            "round": rd,
                            "op": op,
                            "case": m.group(1),
                            "runs": int(m.group(2)),
                            "us_per_run": float(m.group(3)),
                            "rc": rc,
                        }
                        rows.append(rec)
                        results_fh.write(json.dumps(rec) + "\n")
                results_fh.flush()
            if cooldown_s > 0 and idx + 1 < len(order):
                time.sleep(cooldown_s)
    return rows


# ---------------------------------------------------------------------------
# Suite 2: e2e — Rotated llama-bench + Model Load/Repack Time
# ---------------------------------------------------------------------------

def parse_llama_bench_csv(text: str) -> list[dict[str, Any]]:
    parsed: list[dict[str, Any]] = []
    lines = [ln for ln in text.splitlines() if "," in ln]
    if not lines:
        return parsed
    # Drop any leading non-CSV diagnostic lines
    header_idx = next((i for i, ln in enumerate(lines) if "n_prompt" in ln and "avg_ts" in ln), None)
    if header_idx is None:
        return parsed
    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
    for row in reader:
        try:
            parsed.append({
                "n_prompt": int(row.get("n_prompt", 0)),
                "n_gen": int(row.get("n_gen", 0)),
                "n_depth": int(row.get("n_depth", 0)),
                "n_ubatch": int(row.get("n_ubatch", 0)),
                "avg_ts": float(row["avg_ts"]),
                "stddev_ts": float(row.get("stddev_ts", 0.0)),
            })
        except (KeyError, TypeError, ValueError):
            pass
    return parsed


def run_suite_e2e(
    targets: list[TargetSpec],
    models: list[Path],
    rounds: int,
    quick: bool,
    cooldown_s: int,
    threads: int,
    tcm_dir: str,
    raw_dir: Path,
    results_fh: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    log_line(f"=== Suite: e2e (models={[m.name for m in models]}, rounds={rounds}, quick={quick}) ===")
    rows: list[dict[str, Any]] = []
    thermals: list[dict[str, Any]] = []

    for model in models:
        for rd in range(rounds):
            order = targets if rd % 2 == 0 else list(reversed(targets))
            log_line(f"e2e [{model.stem}] round {rd + 1}/{rounds}: order={[t.label for t in order]}")
            for idx, t in enumerate(order):
                if rd > 0 or idx > 0:
                    tcm_release(tcm_dir, raw_dir, f"e2e-{model.stem}-r{rd}-{t.key}")
                bench_bin = t.bin_dir / "llama-bench"
                if not bench_bin.is_file():
                    log_line(f"  WARN: {bench_bin} not found")
                    continue

                base_flags = [
                    str(bench_bin),
                    "-m",
                    str(model),
                    "-t",
                    str(threads),
                    *t.device_flags,
                    "-fa",
                    "1",
                    *t.bench_lm_flags,
                    "-r",
                    "1",
                    "-o",
                    "csv",
                ]

                # 1. pp128 + tg128 (-ub 128)
                rc, out, _ = run_cmd(
                    [*base_flags, "-p", "128", "-n", "128", "-ub", "128"],
                    raw_dir / f"e2e-{model.stem}-r{rd}-{t.key}-pp128-tg128",
                    env_extra=t.env_extra,
                    env_drop=t.env_drop,
                    timeout=1800,
                )
                for r in parse_llama_bench_csv(out):
                    metric = "pp128" if r["n_prompt"] == 128 and r["n_gen"] == 0 else (
                        "tg128" if r["n_prompt"] == 0 and r["n_gen"] == 128 else None
                    )
                    if metric:
                        rec = {
                            "record_type": "e2e",
                            "model": model.name,
                            "target_key": t.key,
                            "target_label": t.label,
                            "round": rd,
                            "metric": metric,
                            "value": r["avg_ts"],
                            "unit": "t/s",
                            "rc": rc,
                        }
                        rows.append(rec)
                        results_fh.write(json.dumps(rec) + "\n")

                # 2. pp512 (-ub 512)
                rc, out, _ = run_cmd(
                    [*base_flags, "-p", "512", "-n", "0", "-ub", "512"],
                    raw_dir / f"e2e-{model.stem}-r{rd}-{t.key}-pp512",
                    env_extra=t.env_extra,
                    env_drop=t.env_drop,
                    timeout=1800,
                )
                for r in parse_llama_bench_csv(out):
                    if r["n_prompt"] == 512 and r["n_gen"] == 0:
                        rec = {
                            "record_type": "e2e",
                            "model": model.name,
                            "target_key": t.key,
                            "target_label": t.label,
                            "round": rd,
                            "metric": "pp512",
                            "value": r["avg_ts"],
                            "unit": "t/s",
                            "rc": rc,
                        }
                        rows.append(rec)
                        results_fh.write(json.dumps(rec) + "\n")

                # 3. Context-depth series (full mode only): tg32@d{0,1024,4096} + pp512@d4096
                if not quick:
                    rc_d, out_d, _ = run_cmd(
                        [*base_flags, "-p", "0", "-n", "32", "-d", "0,1024,4096"],
                        raw_dir / f"e2e-{model.stem}-r{rd}-{t.key}-depth-tg32",
                        env_extra=t.env_extra,
                        env_drop=t.env_drop,
                        timeout=3600,
                    )
                    for r in parse_llama_bench_csv(out_d):
                        if r["n_prompt"] == 0 and r["n_gen"] == 32:
                            rec = {
                                "record_type": "e2e",
                                "model": model.name,
                                "target_key": t.key,
                                "target_label": t.label,
                                "round": rd,
                                "metric": f"tg32@d{r['n_depth']}",
                                "value": r["avg_ts"],
                                "unit": "t/s",
                                "rc": rc_d,
                            }
                            rows.append(rec)
                            results_fh.write(json.dumps(rec) + "\n")

                    rc_p, out_p, _ = run_cmd(
                        [*base_flags, "-p", "512", "-n", "0", "-d", "4096"],
                        raw_dir / f"e2e-{model.stem}-r{rd}-{t.key}-depth-pp512",
                        env_extra=t.env_extra,
                        env_drop=t.env_drop,
                        timeout=3600,
                    )
                    for r in parse_llama_bench_csv(out_p):
                        if r["n_prompt"] == 512 and r["n_gen"] == 0 and r["n_depth"] == 4096:
                            rec = {
                                "record_type": "e2e",
                                "model": model.name,
                                "target_key": t.key,
                                "target_label": t.label,
                                "round": rd,
                                "metric": "pp512@d4096",
                                "value": r["avg_ts"],
                                "unit": "t/s",
                                "rc": rc_p,
                            }
                            rows.append(rec)
                            results_fh.write(json.dumps(rec) + "\n")

                # 4. Model load/repack wall time (first 2 rounds or all rounds)
                if t.completion_bin and t.completion_bin.is_file() and rd < 3:
                    t0 = time.perf_counter()
                    rc_l, out_l, err_l = run_cmd(
                        [
                            str(t.completion_bin),
                            "-m",
                            str(model),
                            "-p",
                            "Hi",
                            "-n",
                            "1",
                            "--temp",
                            "0",
                            "-no-cnv",
                            "-t",
                            str(threads),
                            *t.device_flags,
                            *t.ppl_fa_flags,
                        ],
                        raw_dir / f"e2e-{model.stem}-r{rd}-{t.key}-load",
                        env_extra=t.env_extra,
                        env_drop=t.env_drop,
                        timeout=900,
                    )
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    m_load = re.search(r"load time\s*=\s*([0-9.]+)\s*ms", out_l + err_l)
                    load_ms = float(m_load.group(1)) if m_load else wall_ms
                    if rc_l == 0:
                        rec = {
                            "record_type": "e2e",
                            "model": model.name,
                            "target_key": t.key,
                            "target_label": t.label,
                            "round": rd,
                            "metric": "load_ms",
                            "value": load_ms,
                            "unit": "ms",
                            "wall_ms": round(wall_ms, 2),
                            "rc": rc_l,
                        }
                        rows.append(rec)
                        results_fh.write(json.dumps(rec) + "\n")

                results_fh.flush()
                thermals.append({
                    "phase": f"e2e:{model.stem}:r{rd}:{t.key}",
                    "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "temps_c": read_thermals(),
                })
                if cooldown_s > 0 and idx + 1 < len(order):
                    time.sleep(cooldown_s)
            if cooldown_s > 0 and rd + 1 < rounds:
                time.sleep(cooldown_s)
    return rows, thermals


# ---------------------------------------------------------------------------
# Suite 3: ttft — Rotated llama-server TTFT / ITL Spot Grid
# ---------------------------------------------------------------------------

def start_target_server(
    target: TargetSpec,
    model: Path,
    threads: int,
    n_ctx: int,
    log_path: Path,
) -> tuple[subprocess.Popen[Any] | None, str, float | None, str]:
    srv_bin = target.bin_dir / "llama-server"
    if not srv_bin.is_file():
        return None, "", None, f"not found: {srv_bin}"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env = {k: v for k, v in os.environ.items() if k not in target.env_drop}
    env.update(target.env_extra)
    flags = [
        str(srv_bin),
        "-m",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-t",
        str(threads),
        "-np",
        "1",
        "-c",
        str(n_ctx),
        *target.device_flags,
        *target.ppl_fa_flags,
        *target.server_cache_ram_flags,
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as fh:
        proc = subprocess.Popen(flags, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, env=env)
    LIVE_PROCS.append(proc)
    secs, why = sc.server_wait(proc, url, timeout=600)
    return proc, url, secs, why


def stop_target_server(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if proc in LIVE_PROCS:
        LIVE_PROCS.remove(proc)


def run_suite_ttft(
    targets: list[TargetSpec],
    models: list[Path],
    quick: bool,
    cooldown_s: int,
    threads: int,
    tcm_dir: str,
    raw_dir: Path,
    results_fh: Any,
) -> list[dict[str, Any]]:
    log_line(f"=== Suite: ttft (models={[m.name for m in models]}, quick={quick}) ===")
    rows: list[dict[str, Any]] = []
    n_ctx = 8704
    cold_tails = [4, 128] if quick else [1, 4, 32, 128, 512]
    cached_depths = [1024] if quick else [1024, 4096]
    cached_tails = [1, 64] if quick else [1, 4, 64]
    repeats = 1 if quick else 3
    readme = REPO / "llama.cpp" / "README.md"
    if not readme.is_file():
        readme = REPO / "README.md"
    corpus_text = readme.read_text(encoding="utf-8", errors="replace") if readme.is_file() else (
        "The quick brown fox jumps over the lazy dog. " * 400
    )

    for model in models:
        for idx, t in enumerate(targets):
            if idx > 0:
                tcm_release(tcm_dir, raw_dir, f"ttft-{model.stem}-{t.key}")
            log_path = raw_dir / f"ttft-{model.stem}-{t.key}.log"
            proc, url, up_s, why = start_target_server(t, model, threads, n_ctx, log_path)
            if proc is None or up_s is None:
                log_line(f"  WARN: llama-server failed for {model.stem} [{t.label}]: {why}")
                stop_target_server(proc)
                continue
            try:
                log_line(f"ttft [{model.stem} | {t.label}]: server up in {up_s:.1f}s")
                _, data, tok_err = st.post(url, "/tokenize", {"content": corpus_text, "add_special": False}, 300)
                tokens = data.get("tokens") if isinstance(data, dict) else None
                if tok_err or not tokens:
                    log_line(f"  WARN: /tokenize failed: {tok_err}")
                    continue
                base: list[int] = []
                while len(base) < 12000:
                    base.extend(tokens)
                tails = st.Tails(base)

                # Cold prompt grid (depth=0)
                for tail in cold_tails:
                    for rep in range(repeats):
                        prompt = tails(0, tail)
                        body = st.completion(prompt, 1, cache_prompt=False)
                        _, first_ms, _, timings, err = st.stream(url, "/completion", body, 600)
                        rec = {
                            "record_type": "ttft",
                            "model": model.name,
                            "target_key": t.key,
                            "target_label": t.label,
                            "kind": "cold",
                            "depth": 0,
                            "tail": tail,
                            "repeat": rep,
                            "ttft_ms": first_ms,
                            "prompt_ms": timings.get("prompt_ms"),
                            "cache_n": timings.get("cache_n"),
                            "prompt_n": timings.get("prompt_n"),
                            "error": err,
                        }
                        rows.append(rec)
                        results_fh.write(json.dumps(rec) + "\n")

                # Cached prefix depths + ITL at each depth
                cur_depth = 0
                for depth in cached_depths:
                    # Fill KV cache to `depth`
                    _, fill_data, fill_err = st.post(
                        url,
                        "/completion",
                        {"prompt": base[:depth], "n_predict": 0, "cache_prompt": True, "temperature": 0},
                        1800,
                    )
                    if fill_err:
                        log_line(f"  WARN: fill depth={depth} failed: {fill_err}")
                        break
                    cur_depth = depth
                    for tail in cached_tails:
                        for rep in range(repeats):
                            prompt = base[:depth] + tails(depth, tail)
                            body = st.completion(prompt, 1, cache_prompt=True)
                            _, first_ms, _, timings, err = st.stream(url, "/completion", body, 600)
                            rec = {
                                "record_type": "ttft",
                                "model": model.name,
                                "target_key": t.key,
                                "target_label": t.label,
                                "kind": "cached",
                                "depth": depth,
                                "tail": tail,
                                "repeat": rep,
                                "ttft_ms": first_ms,
                                "prompt_ms": timings.get("prompt_ms"),
                                "cache_n": timings.get("cache_n"),
                                "prompt_n": timings.get("prompt_n"),
                                "error": err,
                            }
                            rows.append(rec)
                            results_fh.write(json.dumps(rec) + "\n")

                    # tg128 ITL at cached depth (32 tokens in --quick)
                    n_gen = 32 if quick else 128
                    prompt = base[:depth] + tails(depth, 4)
                    body = st.completion(prompt, n_gen, cache_prompt=True, ignore_eos=True)
                    _, first_ms, events, timings, err = st.stream(url, "/completion", body, 1200)
                    itls = [events[i][0] - events[i - 1][0] for i in range(1, len(events))]
                    rec = {
                        "record_type": "ttft",
                        "model": model.name,
                        "target_key": t.key,
                        "target_label": t.label,
                        "kind": "itl",
                        "depth": depth,
                        "tail": 4,
                        "n_gen": n_gen,
                        "ttft_ms": first_ms,
                        "itl_p50_ms": statistics.median(itls) if itls else None,
                        "itl_p95_ms": st.pct(itls, 0.95) if itls else None,
                        "predicted_per_token_ms": timings.get("predicted_per_token_ms"),
                        "error": err,
                    }
                    rows.append(rec)
                    results_fh.write(json.dumps(rec) + "\n")
                results_fh.flush()
            finally:
                stop_target_server(proc)
            if cooldown_s > 0:
                time.sleep(cooldown_s)
    return rows


# ---------------------------------------------------------------------------
# Suite 4: accuracy — Shared-CPU-Base Perplexity & KLD Parity
# ---------------------------------------------------------------------------

def run_suite_accuracy(
    targets: list[TargetSpec],
    models: list[Path],
    ppl_text: Path | None,
    cpu_ppl_bin: Path,
    quick: bool,
    threads: int,
    tcm_dir: str,
    raw_dir: Path,
    results_fh: Any,
) -> list[dict[str, Any]]:
    log_line(f"=== Suite: accuracy (models={[m.name for m in models]}, ppl_text={ppl_text}) ===")
    rows: list[dict[str, Any]] = []
    if not ppl_text or not ppl_text.is_file():
        log_line("  SKIPPED: --ppl-text not provided or file not found.")
        return rows
    if not cpu_ppl_bin.is_file():
        log_line(f"  SKIPPED: CPU llama-perplexity not found at {cpu_ppl_bin}")
        return rows

    chunks = 2 if quick else 8
    for model in models:
        kld_base = raw_dir / f"kld-base-{model.stem}.bin"
        kld_base.unlink(missing_ok=True)

        # 1. Single-threaded CPU ground-truth baseline (shared by both targets!)
        log_line(f"accuracy [{model.stem}]: generating shared single-threaded CPU baseline ({chunks} chunks) ...")
        cpu_cmd = [
            str(cpu_ppl_bin),
            "-m",
            str(model),
            "-f",
            str(ppl_text),
            "-c",
            "512",
            "--chunks",
            str(chunks),
            "-t",
            "1",
            "-fa",
            "on",
            "--kl-divergence-base",
            str(kld_base),
        ]
        rc_cpu, out_cpu, err_cpu = run_cmd(
            cpu_cmd,
            raw_dir / f"acc-{model.stem}-cpu-base",
            env_extra={"FLAGOS_SPACEMIT_DISABLE": "1"},
            env_drop=("GGML_BACKEND_PATH", "GGML_SPACEMIT_BACKEND"),
            timeout=7200,
        )
        m_cpu = re.search(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", out_cpu + err_cpu)
        cpu_ppl = float(m_cpu.group(1)) if rc_cpu == 0 and m_cpu else None
        rec_cpu = {
            "record_type": "accuracy",
            "model": model.name,
            "target_key": "cpu",
            "target_label": "CPU (1T ref)",
            "metric": "ppl",
            "chunks": chunks,
            "value": cpu_ppl,
            "stderr": float(m_cpu.group(2)) if rc_cpu == 0 and m_cpu else None,
            "rc": rc_cpu,
        }
        rows.append(rec_cpu)
        results_fh.write(json.dumps(rec_cpu) + "\n")
        results_fh.flush()
        log_line(f"  CPU baseline PPL = {cpu_ppl} (rc={rc_cpu})")

        # 2. Score both targets against the exact same kld-base.bin
        for idx, t in enumerate(targets):
            if idx > 0:
                tcm_release(tcm_dir, raw_dir, f"acc-{model.stem}-{t.key}")
            ppl_bin = t.bin_dir / "llama-perplexity"
            if not ppl_bin.is_file():
                continue

            # PPL (-fa on)
            rc, out, err = run_cmd(
                [
                    str(ppl_bin),
                    "-m",
                    str(model),
                    "-f",
                    str(ppl_text),
                    "-c",
                    "512",
                    "--chunks",
                    str(chunks),
                    "-t",
                    str(threads),
                    *t.device_flags,
                    *t.ppl_fa_flags,
                ],
                raw_dir / f"acc-{model.stem}-{t.key}-ppl",
                env_extra=t.env_extra,
                env_drop=t.env_drop,
                timeout=3600,
            )
            m_ppl = re.search(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", out + err)
            ppl_val = float(m_ppl.group(1)) if rc == 0 and m_ppl else None
            delta_pct = (100.0 * (ppl_val / cpu_ppl - 1.0)) if (ppl_val is not None and cpu_ppl) else None
            rec_p = {
                "record_type": "accuracy",
                "model": model.name,
                "target_key": t.key,
                "target_label": t.label,
                "metric": "ppl",
                "chunks": chunks,
                "value": ppl_val,
                "stderr": float(m_ppl.group(2)) if rc == 0 and m_ppl else None,
                "delta_pct_vs_cpu": delta_pct,
                "rc": rc,
            }
            rows.append(rec_p)
            results_fh.write(json.dumps(rec_p) + "\n")
            log_line(f"  [{t.label}] PPL = {ppl_val} (delta vs CPU: {f'{delta_pct:+.3f}%' if delta_pct is not None else '?'})")

            # KLD (512-token batch + -ub 1 -b 512 decode)
            if kld_base.is_file():
                kld_modes = [("kld_512", [])]
                if not quick:
                    kld_modes.append(("kld_ub1", ["-ub", "1", "-b", "512"]))
                for mname, extra_args in kld_modes:
                    rc_k, out_k, err_k = run_cmd(
                        [
                            str(ppl_bin),
                            "-m",
                            str(model),
                            "-f",
                            str(ppl_text),
                            "-c",
                            "512",
                            "--chunks",
                            str(chunks),
                            "-t",
                            str(threads),
                            *t.device_flags,
                            *t.ppl_fa_flags,
                            "--kl-divergence-base",
                            str(kld_base),
                            "--kl-divergence",
                            *extra_args,
                        ],
                        raw_dir / f"acc-{model.stem}-{t.key}-{mname}",
                        env_extra=t.env_extra,
                        env_drop=t.env_drop,
                        timeout=3600,
                    )
                    txt_k = out_k + err_k
                    m_mean = re.search(r"Mean\s+KLD:\s+([0-9.eE+-]+)\s+\S+\s+([0-9.eE+-]+)", txt_k)
                    m_max = re.search(r"Maximum\s+KLD:\s+([0-9.eE+-]+)", txt_k)
                    rec_k = {
                        "record_type": "accuracy",
                        "model": model.name,
                        "target_key": t.key,
                        "target_label": t.label,
                        "metric": mname,
                        "chunks": chunks,
                        "mean_kld": float(m_mean.group(1)) if rc_k == 0 and m_mean else None,
                        "mean_kld_err": float(m_mean.group(2)) if rc_k == 0 and m_mean else None,
                        "max_kld": float(m_max.group(1)) if rc_k == 0 and m_max else None,
                        "rc": rc_k,
                    }
                    rows.append(rec_k)
                    results_fh.write(json.dumps(rec_k) + "\n")
                    log_line(f"  [{t.label}] {mname}: mean={rec_k['mean_kld']}, max={rec_k['max_kld']}")
            results_fh.flush()
        # Delete bulky kld-base.bin (~600 MB) once both targets are scored.
        kld_base.unlink(missing_ok=True)
    return rows


# ---------------------------------------------------------------------------
# Suite 5: ablations (opt-in) — GGML_FLAGOS_OP_STATS + FlagOS switch ablations
# ---------------------------------------------------------------------------

def parse_op_stats_top(path: Path, top_k: int = 10) -> dict[str, Any]:
    if not path.is_file():
        return {}
    by_kind: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("first") == 1:
            continue
        key = (rec.get("device"), rec.get("launch"), rec.get("rows"), rec.get("n_kv"), rec.get("structure"))
        by_kind.setdefault(key, []).append(rec)

    if not by_kind:
        return {}

    # Select dominant steady-state graph kind (max graphs * wall_us of "(all)")
    best_key = None
    best_score = -1.0
    for key, recs in by_kind.items():
        all_rec = next((r for r in recs if r.get("label") == "(all)"), None)
        if all_rec:
            score = float(all_rec.get("graphs", 1)) * float(all_rec.get("wall_us", 0.0))
            if score > best_score:
                best_score = score
                best_key = key
    if best_key is None:
        return {}

    recs = by_kind[best_key]
    all_rec = next((r for r in recs if r.get("label") == "(all)"), {})
    steps = [r for r in recs if r.get("label") != "(all)"]
    steps.sort(key=lambda r: float(r.get("wall_us", 0.0)), reverse=True)
    total_wall = float(all_rec.get("wall_us", 0.0)) or 1.0
    return {
        "device": all_rec.get("device"),
        "rows": all_rec.get("rows"),
        "n_kv": all_rec.get("n_kv"),
        "graphs": all_rec.get("graphs"),
        "all_wall_us": all_rec.get("wall_us"),
        "all_kernel_us": all_rec.get("kernel_us"),
        "all_busy_us": all_rec.get("busy_us"),
        "all_launch_us": all_rec.get("launch_us"),
        "top": [
            {
                "label": s.get("label"),
                "n": s.get("n"),
                "wall_us": s.get("wall_us"),
                "kernel_us": s.get("kernel_us"),
                "busy_us": s.get("busy_us"),
                "pct_wall": round(100.0 * float(s.get("wall_us", 0.0)) / total_wall, 1),
            }
            for s in steps[:top_k]
        ],
    }


def run_suite_ablations(
    flagos: TargetSpec,
    models: list[Path],
    quick: bool,
    threads: int,
    raw_dir: Path,
    results_fh: Any,
) -> dict[str, Any]:
    log_line(f"=== Suite: ablations (FlagOS OP_STATS + switch ablations on {[m.name for m in models]}) ===")
    out_summary: dict[str, Any] = {"op_stats": {}, "switches": []}
    bench_bin = flagos.bin_dir / "llama-bench"
    if not bench_bin.is_file():
        log_line(f"  SKIPPED: {bench_bin} not found")
        return out_summary

    base_flags = [str(bench_bin), "-t", str(threads), "-fa", "1", *flagos.bench_lm_flags, "-r", "1", "-o", "csv"]
    profiles = [("pp128", ["-p", "128", "-n", "0", "-ub", "128"]), ("tg128", ["-p", "0", "-n", "128"])]
    if not quick:
        profiles.extend([
            ("pp512", ["-p", "512", "-n", "0", "-ub", "512"]),
            ("tg32@d4096", ["-p", "0", "-n", "32", "-d", "4096"]),
        ])

    for model in models:
        out_summary["op_stats"][model.name] = {}
        for pname, pflags in profiles:
            stats_path = raw_dir / f"op-stats-{model.stem}-{pname.replace('@', '_')}.jsonl"
            stats_path.unlink(missing_ok=True)
            env = {**flagos.env_extra, "GGML_FLAGOS_OP_STATS": str(stats_path)}
            rc, _, _ = run_cmd(
                [*base_flags, "-m", str(model), *pflags],
                raw_dir / f"ablation-opstats-{model.stem}-{pname.replace('@', '_')}",
                env_extra=env,
                env_drop=flagos.env_drop,
                timeout=1800,
            )
            parsed = parse_op_stats_top(stats_path)
            if parsed:
                parsed["rc"] = rc
                out_summary["op_stats"][model.name][pname] = parsed
                rec = {
                    "record_type": "op_stats",
                    "model": model.name,
                    "profile": pname,
                    **parsed,
                }
                results_fh.write(json.dumps(rec) + "\n")

        # Targeted switch ablations on pp128 + tg128 (diagnostic attribution)
        switches = [
            ("default", {}),
            ("FLAGOS_SPACEMIT_DENSE_Q4_0=int8", {"FLAGOS_SPACEMIT_DENSE_Q4_0": "int8"}),
            ("FLAGOS_SPACEMIT_MM=split", {"FLAGOS_SPACEMIT_MM": "split"}),
            ("FLAGOS_SPACEMIT_ATTN_KVH=off", {"FLAGOS_SPACEMIT_ATTN_KVH": "off"}),
            ("GGML_FLAGOS_SYNC_LAUNCH=1", {"GGML_FLAGOS_SYNC_LAUNCH": "1"}),
        ]
        if quick:
            switches = switches[:3]
        for sname, senv in switches:
            tag = re.sub(r"[^a-zA-Z0-9]+", "_", sname).strip("_")
            rc, out, _ = run_cmd(
                [*base_flags, "-m", str(model), "-p", "128", "-n", "128", "-ub", "128"],
                raw_dir / f"ablation-sw-{model.stem}-{tag}",
                env_extra={**flagos.env_extra, **senv},
                env_drop=flagos.env_drop,
                timeout=1800,
            )
            speeds: dict[str, float] = {}
            for r in parse_llama_bench_csv(out):
                if r["n_prompt"] == 128 and r["n_gen"] == 0:
                    speeds["pp128"] = r["avg_ts"]
                elif r["n_prompt"] == 0 and r["n_gen"] == 128:
                    speeds["tg128"] = r["avg_ts"]
            rec = {
                "record_type": "ablation_switch",
                "model": model.name,
                "switch": sname,
                "pp128": speeds.get("pp128"),
                "tg128": speeds.get("tg128"),
                "rc": rc,
            }
            out_summary["switches"].append(rec)
            results_fh.write(json.dumps(rec) + "\n")
        results_fh.flush()
    return out_summary


# ---------------------------------------------------------------------------
# Aggregation & Markdown Report Generator
# ---------------------------------------------------------------------------

def geomean(vals: list[float]) -> float | None:
    pos = [v for v in vals if v is not None and v > 0 and math.isfinite(v)]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def fmt_num(v: float | None, digits: int = 2, suffix: str = "") -> str:
    if v is None or not math.isfinite(v):
        return "-"
    return f"{v:.{digits}f}{suffix}"


def fmt_ratio(ratio: float | None, warn_threshold: float) -> str:
    if ratio is None or not math.isfinite(ratio):
        return "-"
    if ratio >= 1.05:
        return f"**{ratio:.2f}x** (FlagOS)"
    if ratio < warn_threshold:
        return f"**{ratio:.2f}x** (REGR)"
    return f"{ratio:.2f}x"


def aggregate_ops(op_rows: list[dict[str, Any]], base_key: str) -> list[dict[str, Any]]:
    by_case: dict[str, dict[str, list[dict[str, Any]]]] = {}
    meta: dict[str, dict[str, Any]] = {}
    for r in op_rows:
        cname = r["case"]
        tkey = r["target_key"]
        by_case.setdefault(cname, {}).setdefault(tkey, []).append(r)
        meta.setdefault(cname, {"suite": r.get("suite"), "op": r.get("op"), "type": r.get("type"), "shape": r.get("shape")})

    summary: list[dict[str, Any]] = []
    for cname in by_case:
        m = meta[cname]
        f_recs = by_case[cname].get("flagos", [])
        b_recs = by_case[cname].get(base_key, [])
        f_supp = any(r.get("supported") for r in f_recs)
        b_supp = any(r.get("supported") for r in b_recs)
        f_us = statistics.median([r["median_us"] for r in f_recs if r.get("supported") and r.get("median_us") is not None]) if f_supp else None
        b_us = statistics.median([r["median_us"] for r in b_recs if r.get("supported") and r.get("median_us") is not None]) if b_supp else None
        f_gf = statistics.median([r["gflops"] for r in f_recs if r.get("supported") and r.get("gflops") is not None]) if f_supp else None
        b_gf = statistics.median([r["gflops"] for r in b_recs if r.get("supported") and r.get("gflops") is not None]) if b_supp else None
        f_gb = statistics.median([r["gbps"] for r in f_recs if r.get("supported") and r.get("gbps") is not None]) if f_supp else None
        b_gb = statistics.median([r["gbps"] for r in b_recs if r.get("supported") and r.get("gbps") is not None]) if b_supp else None
        f_nmse = next((r.get("nmse") for r in f_recs if r.get("nmse") is not None), None)
        b_nmse = next((r.get("nmse") for r in b_recs if r.get("nmse") is not None), None)
        ratio = (b_us / f_us) if (f_us and b_us and f_us > 0) else None
        summary.append({
            "case": cname,
            "suite": m["suite"],
            "op": m["op"],
            "type": m["type"],
            "shape": m["shape"],
            "flagos_supported": f_supp,
            "base_supported": b_supp,
            "flagos_us": f_us,
            "base_us": b_us,
            "flagos_gflops": f_gf,
            "base_gflops": b_gf,
            "flagos_gbps": f_gb,
            "base_gbps": b_gb,
            "flagos_nmse": f_nmse,
            "base_nmse": b_nmse,
            "speedup": ratio,
        })
    return summary


def write_report_md(
    out_path: Path,
    targets: list[TargetSpec],
    models: list[Path],
    metadata: dict[str, Any],
    preflight: dict[str, Any],
    op_rows: list[dict[str, Any]],
    tbo_rows: list[dict[str, Any]],
    e2e_rows: list[dict[str, Any]],
    ttft_rows: list[dict[str, Any]],
    acc_rows: list[dict[str, Any]],
    ablations: dict[str, Any],
    warn_regression: float,
) -> None:
    flagos_t = targets[0]
    base_t = targets[1]
    base_key = base_t.key
    lines: list[str] = []

    lines.append(f"# Head-to-Head Report: `{flagos_t.label}` vs. `{base_t.label}`")
    lines.append("")
    lines.append(f"- **Generated:** {metadata['timestamp_utc']}")
    lines.append(f"- **Host:** `{metadata['host']['hostname']}` (`{metadata['host']['machine']}`, `{metadata['host']['system']}`)")
    lines.append(f"- **Targets:** `{flagos_t.label}` (FlagOS) vs. `{base_t.label}` (baseline)")
    lines.append(f"- **Speedup convention:** `> 1.00x` = **`{flagos_t.label}` faster**, `< 1.00x` = **`{base_t.label}` faster** (regression flag `< {warn_regression:.2f}x`).")
    lines.append("")

    # 1. Executive Summary
    op_summary = aggregate_ops(op_rows, base_key)
    comparable_ops = [r for r in op_summary if r["speedup"] is not None]
    wins = [r for r in comparable_ops if r["speedup"] >= 1.05]
    regrs = [r for r in comparable_ops if r["speedup"] < warn_regression]
    ties = len(comparable_ops) - len(wins) - len(regrs)
    gm_ops = geomean([r["speedup"] for r in comparable_ops])

    lines.append("## 1. Executive Summary")
    lines.append("")
    if comparable_ops:
        lines.append(
            f"- **Cold-DRAM Op Micro-Bench (`ops`):** {len(comparable_ops)} comparable cases — "
            f"**{len(wins)} FlagOS wins** (>=1.05x), **{ties} parity**, **{len(regrs)} regressions** (<{warn_regression:.2f}x), "
            f"overall geometric mean **{fmt_num(gm_ops, 2, 'x')}**."
        )
        by_suite: dict[str, list[float]] = {}
        for r in comparable_ops:
            by_suite.setdefault(r["suite"], []).append(r["speedup"])
        suite_bits = [f"`{s}`: **{fmt_num(geomean(vs), 2, 'x')}** ({len(vs)} cases)" for s, vs in sorted(by_suite.items())]
        lines.append(f"  - Per-suite geomean: {', '.join(suite_bits)}")
    else:
        lines.append("- **Cold-DRAM Op Micro-Bench (`ops`):** not run or no comparable cases.")

    # Quick E2E headline
    if e2e_rows:
        lines.append("")
        lines.append("| Model | Metric | `" + flagos_t.label + "` | `" + base_t.label + "` | Speedup |")
        lines.append("| --- | --- | ---: | ---: | ---: |")
        for model in models:
            for metric, lower_better in (
                ("pp128", False),
                ("pp512", False),
                ("tg128", False),
                ("tg32@d0", False),
                ("tg32@d1024", False),
                ("tg32@d4096", False),
                ("pp512@d4096", False),
                ("load_ms", True),
            ):
                f_vals = [r["value"] for r in e2e_rows if r["model"] == model.name and r["target_key"] == "flagos" and r["metric"] == metric]
                b_vals = [r["value"] for r in e2e_rows if r["model"] == model.name and r["target_key"] == base_key and r["metric"] == metric]
                if not f_vals and not b_vals:
                    continue
                fv = statistics.median(f_vals) if f_vals else None
                bv = statistics.median(b_vals) if b_vals else None
                unit = " ms" if lower_better else " t/s"
                ratio = None
                if fv and bv and fv > 0 and bv > 0:
                    ratio = (bv / fv) if lower_better else (fv / bv)
                lines.append(
                    f"| `{model.name}` | `{metric}` | {fmt_num(fv, 2, unit)} | {fmt_num(bv, 2, unit)} | {fmt_ratio(ratio, warn_regression)} |"
                )
    lines.append("")

    # 2. Accuracy Parity
    if acc_rows:
        lines.append("## 2. Accuracy Parity (Shared Single-Threaded CPU Baseline)")
        lines.append("")
        lines.append(
            f"| Model | CPU PPL (1T) | `{flagos_t.label}` PPL (Δ%) | `{base_t.label}` PPL (Δ%) | "
            f"`{flagos_t.label}` KLD 512 / ub1 | `{base_t.label}` KLD 512 / ub1 |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for model in models:
            def _acc(tk: str, met: str) -> dict[str, Any] | None:
                return next((r for r in acc_rows if r["model"] == model.name and r["target_key"] == tk and r["metric"] == met), None)

            c_ppl = _acc("cpu", "ppl")
            f_ppl = _acc("flagos", "ppl")
            b_ppl = _acc(base_key, "ppl")
            f_k512, f_kub1 = _acc("flagos", "kld_512"), _acc("flagos", "kld_ub1")
            b_k512, b_kub1 = _acc(base_key, "kld_512"), _acc(base_key, "kld_ub1")

            def _ppl_str(r: dict[str, Any] | None) -> str:
                if not r or r.get("value") is None:
                    return "-"
                d = r.get("delta_pct_vs_cpu")
                return f"{r['value']:.4f} ({d:+.2f}%)" if d is not None else f"{r['value']:.4f}"

            def _kld_str(r512: dict[str, Any] | None, rub1: dict[str, Any] | None) -> str:
                a = f"{r512['mean_kld']:.6f}" if r512 and r512.get("mean_kld") is not None else "-"
                b = f"{rub1['mean_kld']:.6f}" if rub1 and rub1.get("mean_kld") is not None else "-"
                return f"{a} / {b}"

            lines.append(
                f"| `{model.name}` | {fmt_num(c_ppl.get('value') if c_ppl else None, 4)} | "
                f"{_ppl_str(f_ppl)} | {_ppl_str(b_ppl)} | {_kld_str(f_k512, f_kub1)} | {_kld_str(b_k512, b_kub1)} |"
            )
        lines.append("")

    # 3. Cold-DRAM Op Scoreboard
    if op_summary:
        lines.append("## 3. Cold-DRAM Per-Op Micro-Benchmark Scoreboard (`ops`)")
        lines.append("")

        # Top Wins & Top Regressions callouts
        if comparable_ops:
            top_wins = sorted(comparable_ops, key=lambda r: r["speedup"], reverse=True)[:10]
            top_regr = sorted(comparable_ops, key=lambda r: r["speedup"])[:10]

            lines.append("### Top FlagOS Wins")
            lines.append("")
            lines.append(f"| Case | Op | `{flagos_t.label}` (us) | `{base_t.label}` (us) | Speedup |")
            lines.append("| --- | --- | ---: | ---: | ---: |")
            for r in top_wins:
                if r["speedup"] < 1.0:
                    continue
                lines.append(
                    f"| `{r['case']}` | `{r['op']}` | {fmt_num(r['flagos_us'], 1)} | {fmt_num(r['base_us'], 1)} | {fmt_ratio(r['speedup'], warn_regression)} |"
                )
            lines.append("")

            lines.append("### Largest Regressions / Gaps vs. Baseline")
            lines.append("")
            lines.append(f"| Case | Op | `{flagos_t.label}` (us) | `{base_t.label}` (us) | Speedup |")
            lines.append("| --- | --- | ---: | ---: | ---: |")
            for r in top_regr:
                lines.append(
                    f"| `{r['case']}` | `{r['op']}` | {fmt_num(r['flagos_us'], 1)} | {fmt_num(r['base_us'], 1)} | {fmt_ratio(r['speedup'], warn_regression)} |"
                )
            lines.append("")

        # Capability differences (one supported, other unsupported)
        cap_diffs = [r for r in op_summary if r["flagos_supported"] != r["base_supported"]]
        if cap_diffs:
            lines.append("### Op Support / Capability Differences")
            lines.append("")
            lines.append(f"| Case | Op | Type | `{flagos_t.label}` | `{base_t.label}` |")
            lines.append("| --- | --- | --- | --- | --- |")
            for r in cap_diffs:
                f_st = f"SUPPORTED ({fmt_num(r['flagos_us'], 1, ' us')})" if r["flagos_supported"] else "UNSUPPORTED"
                b_st = f"SUPPORTED ({fmt_num(r['base_us'], 1, ' us')})" if r["base_supported"] else "UNSUPPORTED"
                lines.append(f"| `{r['case']}` | `{r['op']}` | `{r['type']}` | {f_st} | {b_st} |")
            lines.append("")

        # Full per-suite tables
        has_nmse = any(r["flagos_nmse"] is not None or r["base_nmse"] is not None for r in op_summary)
        suites_present = []
        for r in op_summary:
            if r["suite"] not in suites_present:
                suites_present.append(r["suite"])
        for suite in suites_present:
            s_rows = [r for r in op_summary if r["suite"] == suite]
            lines.append(f"### Suite `{suite}`")
            lines.append("")
            if has_nmse:
                lines.append(
                    f"| Case | `{flagos_t.label}` us | `{base_t.label}` us | Speedup | "
                    f"`{flagos_t.label}` GB/s | `{base_t.label}` GB/s | NMSE (F / B) |"
                )
                lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
            else:
                lines.append(
                    f"| Case | `{flagos_t.label}` us | `{base_t.label}` us | Speedup | "
                    f"`{flagos_t.label}` GF/s | `{base_t.label}` GF/s | `{flagos_t.label}` GB/s | `{base_t.label}` GB/s |"
                )
                lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for r in s_rows:
                if has_nmse:
                    nf = f"{r['flagos_nmse']:.1e}" if r["flagos_nmse"] is not None else "-"
                    nb = f"{r['base_nmse']:.1e}" if r["base_nmse"] is not None else "-"
                    lines.append(
                        f"| `{r['case']}` | {fmt_num(r['flagos_us'], 1)} | {fmt_num(r['base_us'], 1)} | "
                        f"{fmt_ratio(r['speedup'], warn_regression)} | {fmt_num(r['flagos_gbps'], 2)} | "
                        f"{fmt_num(r['base_gbps'], 2)} | {nf} / {nb} |"
                    )
                else:
                    lines.append(
                        f"| `{r['case']}` | {fmt_num(r['flagos_us'], 1)} | {fmt_num(r['base_us'], 1)} | "
                        f"{fmt_ratio(r['speedup'], warn_regression)} | {fmt_num(r['flagos_gflops'], 2)} | "
                        f"{fmt_num(r['base_gflops'], 2)} | {fmt_num(r['flagos_gbps'], 2)} | {fmt_num(r['base_gbps'], 2)} |"
                    )
            lines.append("")

    # 4. Optional tbo-perf
    if tbo_rows:
        lines.append("## 4. `test-backend-ops perf` Sanity Check (Cache-Hot)")
        lines.append("")
        by_op: dict[str, list[float]] = {}
        by_case_tbo: dict[str, dict[str, list[float]]] = {}
        case_op: dict[str, str] = {}
        for r in tbo_rows:
            by_case_tbo.setdefault(r["case"], {}).setdefault(r["target_key"], []).append(r["us_per_run"])
            case_op[r["case"]] = r["op"]
        for cname, tmap in by_case_tbo.items():
            if "flagos" in tmap and base_key in tmap:
                fu = statistics.median(tmap["flagos"])
                bu = statistics.median(tmap[base_key])
                if fu > 0 and bu > 0:
                    by_op.setdefault(case_op[cname], []).append(bu / fu)
        lines.append("| Op | Shared Cases | Geomean Speedup |")
        lines.append("| --- | ---: | ---: |")
        for op, ratios in sorted(by_op.items()):
            lines.append(f"| `{op}` | {len(ratios)} | {fmt_ratio(geomean(ratios), warn_regression)} |")
        lines.append("")

    # 5. TTFT / ITL Grid
    if ttft_rows:
        lines.append("## 5. `llama-server` TTFT & ITL Grid (`ttft`)")
        lines.append("")
        lines.append(f"| Model | Kind | Depth | Tail | `{flagos_t.label}` (ms) | `{base_t.label}` (ms) | Speedup |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
        keys_seen: list[tuple[str, str, int, int]] = []
        for r in ttft_rows:
            k = (r["model"], r["kind"], int(r["depth"]), int(r["tail"]))
            if k not in keys_seen:
                keys_seen.append(k)
        for mname, kind, depth, tail in keys_seen:
            field_name = "itl_p50_ms" if kind == "itl" else "ttft_ms"
            fv_list = [r[field_name] for r in ttft_rows if (r["model"], r["kind"], r["depth"], r["tail"]) == (mname, kind, depth, tail) and r["target_key"] == "flagos" and r.get(field_name) is not None]
            bv_list = [r[field_name] for r in ttft_rows if (r["model"], r["kind"], r["depth"], r["tail"]) == (mname, kind, depth, tail) and r["target_key"] == base_key and r.get(field_name) is not None]
            fv = statistics.median(fv_list) if fv_list else None
            bv = statistics.median(bv_list) if bv_list else None
            ratio = (bv / fv) if (fv and bv and fv > 0) else None
            lines.append(
                f"| `{mname}` | `{kind}` | {depth} | {tail} | {fmt_num(fv, 1)} | {fmt_num(bv, 1)} | {fmt_ratio(ratio, warn_regression)} |"
            )
        lines.append("")

    # 6. FlagOS OP_STATS & Switch Ablations
    if ablations.get("op_stats") or ablations.get("switches"):
        lines.append("## 6. FlagOS Op-Level Attribution (`GGML_FLAGOS_OP_STATS`) & Switch Ablations")
        lines.append("")
        for mname, profs in ablations.get("op_stats", {}).items():
            for pname, st_info in profs.items():
                lines.append(
                    f"### `{mname}` — `{pname}` (wall `{fmt_num(st_info.get('all_wall_us'), 1)} us`, "
                    f"kernel `{fmt_num(st_info.get('all_kernel_us'), 1)} us`, "
                    f"launch `{fmt_num(st_info.get('all_launch_us'), 1)} us`, graphs={st_info.get('graphs')})"
                )
                lines.append("")
                lines.append("| Step Label | Count | Wall (us) | Kernel (us) | Busy (us) | % Wall |")
                lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
                for s in st_info.get("top", []):
                    lines.append(
                        f"| `{s['label']}` | {s['n']} | {fmt_num(s['wall_us'], 1)} | "
                        f"{fmt_num(s['kernel_us'], 1)} | {fmt_num(s['busy_us'], 1)} | {fmt_num(s['pct_wall'], 1, '%')} |"
                    )
                lines.append("")
        if ablations.get("switches"):
            lines.append("### FlagOS Switch Ablations (`pp128` / `tg128`)")
            lines.append("")
            lines.append("| Model | Switch | `pp128` (t/s) | `tg128` (t/s) |")
            lines.append("| --- | --- | ---: | ---: |")
            for sw in ablations["switches"]:
                lines.append(f"| `{sw['model']}` | `{sw['switch']}` | {fmt_num(sw.get('pp128'), 2)} | {fmt_num(sw.get('tg128'), 2)} |")
            lines.append("")

    # 7. Provenance & Offload Appendix
    lines.append("## 7. Provenance, Offload Verification & Hygiene Appendix")
    lines.append("")
    if preflight.get("offload"):
        lines.append("| Model | Target | Offloaded | Graph Splits | Buffers | 1-tok Wall (s) |")
        lines.append("| --- | --- | --- | --- | --- | ---: |")
        for info in preflight["offload"].values():
            buf_str = ", ".join(info.get("buffers") or []) or "-"
            sp_str = "/".join(map(str, info.get("splits") or [])) or "-"
            lines.append(
                f"| `{info['model']}` | `{info['target']}` | {info.get('offloaded') or 'accel/auto'} | "
                f"`{sp_str}` | {buf_str} | {fmt_num(info.get('wall_s'), 2)} |"
            )
        lines.append("")

    lines.append(f"- **FlagOS repo SHA:** `{metadata['git']['flagos'].get('sha')}` (dirty={metadata['git']['flagos'].get('dirty')})")
    lines.append(f"- **llama.cpp submodule SHA:** `{metadata['git']['llama_cpp'].get('sha')}`")
    if metadata["git"].get("mtmd"):
        lines.append(f"- **mtmd-backend SHA:** `{metadata['git']['mtmd'].get('sha')}` (ref=`{metadata['args'].get('mtmd_ref')}`)")
    lines.append(f"- **CPU governor:** `{metadata['host'].get('cpu_governor')}`")
    lines.append(f"- **TCM final check:** `{metadata.get('tcm_final')}`")
    lines.append(f"- **Initial thermals (C):** `{metadata['host'].get('thermals_start_c')}`")
    lines.append(f"- **Final thermals (C):** `{metadata.get('thermals_end_c')}`")
    lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Local K3 head-to-head benchmark: FlagOS:SpacemiT:0 vs. SPACEMIT0 (mtmd-backend)."
    )
    ap.add_argument(
        "--flagos-build",
        default=str(REPO / "build-spacemit"),
        help="FlagOS build directory containing bin/libggml-flagos.{so,dylib} and bin/flagos-spacemit-op-bench",
    )
    ap.add_argument(
        "--stock-build",
        default="",
        help="Optional stock GGML_BACKEND_DL=ON llama.cpp build whose llama-* binaries load FlagOS via GGML_BACKEND_PATH",
    )
    ap.add_argument("--mtmd-build", default="", help="Existing mtmd-backend build directory (with bin/llama-bench)")
    ap.add_argument("--mtmd-src", default="", help="Existing mtmd-backend source tree (inferred from --mtmd-build if omitted)")
    ap.add_argument(
        "--setup-mtmd",
        default="",
        metavar="DIR",
        help="Clone (if missing), configure (-DGGML_SPACEMIT=ON), and build spacemit-com/llama.cpp from scratch in DIR",
    )
    ap.add_argument("--mtmd-ref", default="v0.2.6", help="Git tag/branch/SHA for --setup-mtmd (default: %(default)s)")
    ap.add_argument(
        "--mtmd-repo",
        default="https://github.com/spacemit-com/llama.cpp.git",
        help="Upstream repository URL for --setup-mtmd",
    )
    ap.add_argument(
        "--mtmd-repack-parallel",
        action="store_true",
        help="Configure --setup-mtmd with -DGGML_SPACEMIT_REPACK_PARALLEL=ON (default OFF to match upstream)",
    )
    ap.add_argument("--spert-dir", default="", help="spine-runtime directory (SPERT_DIR, default ~/spine-runtime)")
    ap.add_argument("--tcm-dir", default="", help="Optional directory containing tcmrelease and tcmtest")
    ap.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="GGUF models for e2e/ttft/accuracy/ablations (default: auto-discover Qwen3-0.6B-Q4_0 and Qwen3-4B-Q4_0 in ~/models)",
    )
    ap.add_argument("--ppl-text", default="", help="Corpus text file for accuracy suite (PPL + KLD)")
    ap.add_argument(
        "--suites",
        default="ops,e2e,ttft,accuracy",
        help=f"Comma-separated suites from {{{','.join(ALL_SUITES)}}} (default: %(default)s)",
    )
    ap.add_argument(
        "--op-suites",
        default="mm,fa,elem,repack",
        help="Comma-separated op micro-bench sub-suites (default: %(default)s; full: mm,mmid,fa,gdn,elem,repack)",
    )
    ap.add_argument("--cold-mb", type=int, default=32, help="Cold-DRAM weight ring MiB for ops suite (default: %(default)s)")
    ap.add_argument("--op-iters", type=int, default=0, help="Op micro-bench iterations (default: 25, or 5 with --quick)")
    ap.add_argument("--op-warmup", type=int, default=0, help="Op micro-bench warmup iters (default: 5, or 2 with --quick)")
    ap.add_argument("--op-chain", type=int, default=1, help="Op chaining count for elem/gdn in ops suite (default: 1)")
    ap.add_argument("--verify-ops", action="store_true", help="Enable CPU NMSE verification on ops round 0")
    ap.add_argument("--rounds", type=int, default=0, help="Interleaved rounds for e2e (default: 5, or 2 with --quick)")
    ap.add_argument("--op-rounds", type=int, default=0, help="Interleaved rounds for ops (default: min(rounds, 3), or 1 with --quick)")
    ap.add_argument("--cooldown-s", type=int, default=-1, help="Cooldown sleep seconds between runs (default: 5, or 0 with --quick)")
    ap.add_argument("--threads", type=int, default=8, help="Thread / A100 worker count (default: %(default)s)")
    ap.add_argument("--quick", action="store_true", help="Fast smoke preset across selected suites")
    ap.add_argument("--out-dir", default=str(REPO / "h2h-reports"), help="Output parent directory (default: %(default)s)")
    ap.add_argument("--no-timestamp-dir", action="store_true", help="Write directly into --out-dir without head2head-<ts> subdir")
    ap.add_argument("--warn-regression", type=float, default=0.95, help="Flag speedups below this ratio (default: %(default)s)")
    ap.add_argument(
        "--baseline-cpu",
        action="store_true",
        help="Host self-test mode: compare FlagOS:SpacemiT:0 against CPU without requiring --mtmd-build",
    )
    ap.add_argument("--setup-only", action="store_true", help="Run --setup-mtmd and build mtmd-spacemit-op-bench, then exit")
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    unknown = [s for s in suites if s not in ALL_SUITES]
    if unknown:
        sys.exit(f"Error: unknown suite(s): {', '.join(unknown)}. Valid: {', '.join(ALL_SUITES)}")

    rounds = args.rounds if args.rounds > 0 else (2 if args.quick else 5)
    op_rounds = args.op_rounds if args.op_rounds > 0 else (1 if args.quick else min(rounds, 3))
    op_iters = args.op_iters if args.op_iters > 0 else (5 if args.quick else 25)
    op_warmup = args.op_warmup if args.op_warmup > 0 else (2 if args.quick else 5)
    cooldown_s = args.cooldown_s if args.cooldown_s >= 0 else (0 if args.quick else 5)

    ts_tag = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_base = Path(args.out_dir).expanduser().resolve()
    run_dir = out_base if args.no_timestamp_dir else (out_base / f"head2head-{ts_tag}")
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    spert_dir = resolve_spert_dir(args.spert_dir or None, run_dir)

    # Resolve mtmd-backend paths & optional from-scratch setup
    mtmd_src: Path | None = Path(args.mtmd_src).expanduser().resolve() if args.mtmd_src else None
    mtmd_build: Path | None = Path(args.mtmd_build).expanduser().resolve() if args.mtmd_build else None

    if args.setup_mtmd:
        mtmd_src = Path(args.setup_mtmd).expanduser().resolve()
        if mtmd_build is None:
            mtmd_build = mtmd_src / "build"
        setup_mtmd_backend(
            mtmd_src=mtmd_src,
            mtmd_build=mtmd_build,
            mtmd_ref=args.mtmd_ref,
            mtmd_repo=args.mtmd_repo,
            spert_dir=spert_dir,
            repack_parallel=args.mtmd_repack_parallel,
            threads=args.threads,
            need_tbo=("tbo-perf" in suites),
            raw_dir=raw_dir,
        )
    elif mtmd_build is not None and mtmd_src is None:
        mtmd_src = infer_mtmd_src_from_build(mtmd_build)

    if args.setup_only:
        if mtmd_src and mtmd_build:
            build_mtmd_op_bench(mtmd_src, mtmd_build, spert_dir, run_dir / "bins" / "mtmd-spacemit-op-bench", raw_dir)
        log_line(f"Setup complete. mtmd-backend build ready at {mtmd_build}")
        return

    if not args.baseline_cpu and mtmd_build is None:
        sys.exit(
            "Error: provide --mtmd-build <dir> (existing build), --setup-mtmd <dir> (build from scratch), "
            "or --baseline-cpu (host self-test mode)."
        )

    # Resolve FlagOS target
    flagos_build = Path(args.flagos_build).expanduser().resolve()
    flagos_tool_dir = Path(args.stock_build).expanduser().resolve() if args.stock_build else flagos_build
    flagos_mod = find_flagos_module(flagos_build)
    if flagos_mod is None:
        sys.exit(f"Error: libggml-flagos.{{so,dylib}} not found in {flagos_build / 'bin'}")
    flagos_op_bench = flagos_build / "bin" / "flagos-spacemit-op-bench"
    if "ops" in suites and not flagos_op_bench.is_file():
        sys.exit(
            f"Error: {flagos_op_bench} not found. Build it with:\n"
            f"  cmake --build {flagos_build} --target flagos-spacemit-op-bench"
        )

    flagos_target = TargetSpec(
        key="flagos",
        label="FlagOS:SpacemiT:0",
        device="FlagOS:SpacemiT:0",
        bin_dir=flagos_tool_dir / "bin",
        op_bench=flagos_op_bench if flagos_op_bench.is_file() else None,
        env_extra={"GGML_BACKEND_PATH": str(flagos_mod)},
        env_drop=("FLAGOS_SPACEMIT_DISABLE", "GGML_SPACEMIT_BACKEND"),
    )

    if args.baseline_cpu:
        base_target = TargetSpec(
            key="cpu",
            label="CPU",
            device="CPU",
            bin_dir=flagos_tool_dir / "bin",
            op_bench=flagos_op_bench if flagos_op_bench.is_file() else None,
            env_extra={"FLAGOS_SPACEMIT_DISABLE": "1"},
            env_drop=("GGML_BACKEND_PATH", "GGML_SPACEMIT_BACKEND"),
        )
    else:
        assert mtmd_build is not None
        mtmd_env: dict[str, str] = {
            "GGML_SPACEMIT_BACKEND": "1",
            "GGML_SPACEMIT_WORKERS": str(args.threads),
        }
        if spert_dir and (spert_dir / "lib").is_dir():
            prev_ld = os.environ.get("LD_LIBRARY_PATH", "")
            mtmd_env["LD_LIBRARY_PATH"] = f"{spert_dir / 'lib'}:{prev_ld}" if prev_ld else str(spert_dir / "lib")

        mtmd_op_bench: Path | None = None
        if "ops" in suites:
            if mtmd_src is None:
                sys.exit("Error: --mtmd-src is required to compile mtmd-spacemit-op-bench (could not infer from CMakeCache.txt).")
            mtmd_op_bench = build_mtmd_op_bench(
                mtmd_src,
                mtmd_build,
                spert_dir,
                run_dir / "bins" / "mtmd-spacemit-op-bench",
                raw_dir,
            )

        base_target = TargetSpec(
            key="mtmd",
            label="SPACEMIT0",
            device="SPACEMIT0",
            bin_dir=mtmd_build / "bin",
            op_bench=mtmd_op_bench,
            env_extra=mtmd_env,
            env_drop=("GGML_BACKEND_PATH", "FLAGOS_SPACEMIT_DISABLE"),
            # SPACEMIT0 is registered as GGML_BACKEND_DEVICE_TYPE_ACCEL, so llama.cpp keeps
            # the KV cache on CPU (280+ graph splits) unless -dev SPACEMIT0 -ngl 999 is passed.
            device_flags=["-dev", "SPACEMIT0", "-ngl", "999"],
        )

    targets = [flagos_target, base_target]
    for t in targets:
        probe_cli_flags(t, raw_dir)

    # Resolve models
    need_models = any(s in suites for s in ("e2e", "ttft", "accuracy", "ablations"))
    models: list[Path] = []
    if args.models is not None:
        for m in args.models:
            mp = Path(m).expanduser().resolve()
            if not mp.is_file():
                sys.exit(f"Error: model file not found: {mp}")
            models.append(mp)
    elif need_models:
        models = [p for p in DEFAULT_MODELS if p.is_file()]
        if not models:
            log_line(
                "WARN: no default models found in ~/models (Qwen3-0.6B-Q4_0.gguf / Qwen3-4B-Q4_0.gguf); "
                "model suites (e2e/ttft/accuracy/ablations) will be skipped."
            )

    # Collect provenance metadata
    cxx_ver = ""
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if cxx:
        try:
            cxx_ver = subprocess.check_output([cxx, "--version"], text=True, stderr=subprocess.STDOUT).splitlines()[0]
        except (OSError, subprocess.SubprocessError):
            pass

    metadata: dict[str, Any] = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "args": vars(args),
        "effective": {
            "suites": suites,
            "rounds": rounds,
            "op_rounds": op_rounds,
            "op_iters": op_iters,
            "op_warmup": op_warmup,
            "cooldown_s": cooldown_s,
            "models": [str(m) for m in models],
            "spert_dir": str(spert_dir) if spert_dir else None,
        },
        "host": {
            "hostname": socket.gethostname(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "cpu_governor": read_cpu_governor(),
            "cxx": cxx_ver,
            "thermals_start_c": read_thermals(),
        },
        "git": {
            "flagos": git_info(REPO),
            "llama_cpp": git_info(REPO / "llama.cpp"),
            "mtmd": git_info(mtmd_src) if mtmd_src else None,
        },
        "targets": {
            t.key: {
                "label": t.label,
                "device": t.device,
                "bin_dir": str(t.bin_dir),
                "op_bench": str(t.op_bench) if t.op_bench else None,
                "bench_lm_flags": t.bench_lm_flags,
                "ppl_fa_flags": t.ppl_fa_flags,
                "server_cache_ram_flags": t.server_cache_ram_flags,
                "device_flags": t.device_flags,
            }
            for t in targets
        },
    }

    log_line(f"Output directory: {run_dir}")
    tcm_release(args.tcm_dir, raw_dir, "start")
    metadata["tcm_start"] = tcm_info(args.tcm_dir, raw_dir, "start")

    preflight = run_preflight(targets, models if need_models else [], args.threads, args.tcm_dir, raw_dir)
    metadata["preflight"] = preflight

    op_rows: list[dict[str, Any]] = []
    tbo_rows: list[dict[str, Any]] = []
    e2e_rows: list[dict[str, Any]] = []
    e2e_thermals: list[dict[str, Any]] = []
    ttft_rows: list[dict[str, Any]] = []
    acc_rows: list[dict[str, Any]] = []
    ablations: dict[str, Any] = {}

    results_path = run_dir / "results.jsonl"
    try:
        with open(results_path, "w", encoding="utf-8") as results_fh:
            if "ops" in suites:
                op_rows = run_suite_ops(
                    targets=targets,
                    op_suites=args.op_suites,
                    cold_mb=args.cold_mb,
                    warmup=op_warmup,
                    iters=op_iters,
                    chain=args.op_chain,
                    verify_ops=args.verify_ops,
                    quick=args.quick,
                    rounds=op_rounds,
                    cooldown_s=cooldown_s,
                    threads=args.threads,
                    tcm_dir=args.tcm_dir,
                    raw_dir=raw_dir,
                    results_fh=results_fh,
                )
            if "tbo-perf" in suites:
                tbo_rows = run_suite_tbo_perf(
                    targets=targets,
                    rounds=min(op_rounds, 2),
                    cooldown_s=cooldown_s,
                    tcm_dir=args.tcm_dir,
                    raw_dir=raw_dir,
                    results_fh=results_fh,
                )
            if "e2e" in suites and models:
                e2e_rows, e2e_thermals = run_suite_e2e(
                    targets=targets,
                    models=models,
                    rounds=rounds,
                    quick=args.quick,
                    cooldown_s=cooldown_s,
                    threads=args.threads,
                    tcm_dir=args.tcm_dir,
                    raw_dir=raw_dir,
                    results_fh=results_fh,
                )
            if "ttft" in suites and models:
                ttft_rows = run_suite_ttft(
                    targets=targets,
                    models=models,
                    quick=args.quick,
                    cooldown_s=cooldown_s,
                    threads=args.threads,
                    tcm_dir=args.tcm_dir,
                    raw_dir=raw_dir,
                    results_fh=results_fh,
                )
            if "accuracy" in suites and models:
                ppl_text = Path(args.ppl_text).expanduser().resolve() if args.ppl_text else None
                acc_rows = run_suite_accuracy(
                    targets=targets,
                    models=models,
                    ppl_text=ppl_text,
                    cpu_ppl_bin=flagos_target.bin_dir / "llama-perplexity",
                    quick=args.quick,
                    threads=args.threads,
                    tcm_dir=args.tcm_dir,
                    raw_dir=raw_dir,
                    results_fh=results_fh,
                )
            if "ablations" in suites and models:
                ablations = run_suite_ablations(
                    flagos=flagos_target,
                    models=models,
                    quick=args.quick,
                    threads=args.threads,
                    raw_dir=raw_dir,
                    results_fh=results_fh,
                )
    finally:
        _cleanup_procs()

    metadata["thermals_e2e"] = e2e_thermals
    metadata["thermals_end_c"] = read_thermals()
    metadata["tcm_final"] = tcm_info(args.tcm_dir, raw_dir, "end")

    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    report_path = run_dir / "report.md"
    write_report_md(
        out_path=report_path,
        targets=targets,
        models=models,
        metadata=metadata,
        preflight=preflight,
        op_rows=op_rows,
        tbo_rows=tbo_rows,
        e2e_rows=e2e_rows,
        ttft_rows=ttft_rows,
        acc_rows=acc_rows,
        ablations=ablations,
        warn_regression=args.warn_regression,
    )
    log_line(f"Done! Report written to: {report_path}")
    log_line(f"Raw JSONL: {results_path}")


if __name__ == "__main__":
    main()
