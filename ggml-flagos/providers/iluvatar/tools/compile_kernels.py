#!/usr/bin/env python3
"""Offline FlagGems (_iluvatar) AOT kernel compiler & autotuner for FlagOS Iluvatar BI-V150.

Compiles 100% unmodified upstream FlagGems kernels (activating
``flag_gems.runtime.backend._iluvatar`` and its ``tune_configs.yaml``) via
``triton.compile(ASTSource(...), target=..., options=...)`` — with zero custom
kernels and zero ``fn.warmup`` calls — verifies each kernel's exact CoreX LLVM IR
ABI signature, computes SHA-256 digests, and writes a zero-Python runtime bundle:

    <out-dir>/iluvatar/<arch>/manifest.json   (schema_version: 2)
    <out-dir>/iluvatar/<arch>/<kernel_id>.cubin

Autotune modes (``--autotune-mode``):
  - ``offline`` (default on BI-V150): benchmarks FlagGems ``_iluvatar`` configs
    across canonical LLM shape buckets (e.g. Qwen3-0.6B-F16) with
    ``triton.testing.do_bench`` and emits the winning ``.cubin`` per bucket.
  - ``multi-config``: emits the top-K (``--autotune-top-k``, default 3) fastest
    ``.cubin`` candidates per shape bucket under a shared ``tune.group`` so the
    C++ runtime ``cuEvent`` autotuner (``GGML_FLAGOS_AUTOTUNE=on``) can tie-break
    on exact model shapes before CoreX graph capture.
  - ``off``: compiles the default ``_iluvatar`` config per bucket without running
    GPU benchmarks (usable for GPU-less cross-compilation).

Usage on BI-V150 host (inside the FlagTree / CoreX + FlagGems Python venv):
    python3 ggml-flagos/providers/iluvatar/tools/compile_kernels.py \\
        --flaggems-src /path/to/FlagGems/src \\
        --autotune-mode offline \\
        --out-dir build-iluvatar/bin/share/ggml/flagos \\
        --verify
"""

import argparse
import hashlib
import importlib
import importlib.metadata as md
import importlib.util
import inspect
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


SCHEMA_VERSION = 2
TARGET_BACKEND = "corex"

# Standard Triton signature dtype mapping from manifest dtype strings.
GGML_TO_TRITON_PTR = {
    "f32": "*fp32",
    "f16": "*fp16",
    "bf16": "*bf16",
    "i32": "*i32",
    "i64": "*i64",
}

GGML_TO_TORCH_DTYPE_NAME = {
    "f32": "float32",
    "f16": "float16",
    "bf16": "bfloat16",
    "i32": "int32",
    "i64": "int64",
}

# Canonical shape buckets tuned for FlagGems-covered dense LLMs (e.g. Qwen3-0.6B-F16).
LINEAR_BUCKETS = [
    {
        "name": "m_small",
        "shape_bucket": {"min_m": 2, "max_m": 64},
        "bench_shapes": [(16, 1024, 1024), (16, 3072, 1024), (16, 1024, 3072)],
    },
    {
        "name": "m_med",
        "shape_bucket": {"min_m": 65, "max_m": 512},
        "bench_shapes": [(128, 1024, 1024), (128, 3072, 1024), (128, 1024, 3072)],
    },
    {
        "name": "m_large",
        "shape_bucket": {"min_m": 513, "max_m": 2147483647},
        "bench_shapes": [(1024, 1024, 1024), (1024, 3072, 1024)],
    },
]

MV_BUCKETS = [
    {
        "name": "n_hidden",
        "shape_bucket": {"min_n": 1, "max_n": 8192},
        "bench_shapes": [(1024, 1024), (2048, 1024), (3072, 1024), (1024, 3072)],
    },
    {
        "name": "n_vocab",
        "shape_bucket": {"min_n": 8193, "max_n": 2147483647},
        "bench_shapes": [(151936, 1024)],
    },
]

BMM_BUCKETS = [
    {
        "name": "all",
        "shape_bucket": {},
        "bench_shapes": [(16, 128, 128, 128), (16, 1, 512, 128)],
    },
]

ELEMENTWISE_BUCKETS = [
    {
        "name": "small",
        "shape_bucket": {"min_ne": 1, "max_ne": 65536},
        "bench_ne": 16384,
    },
    {
        "name": "large",
        "shape_bucket": {"min_ne": 65537, "max_ne": 2147483647},
        "bench_ne": 1048576,
    },
]

ATTN_KV_BUCKETS = [
    {
        "name": "kv_short",
        "shape_bucket": {"min_k": 1, "max_k": 512},
        "bench_q": 128,
        "bench_kv": 256,
    },
    {
        "name": "kv_long",
        "shape_bucket": {"min_k": 513, "max_k": 2147483647},
        "bench_q": 128,
        "bench_kv": 2048,
    },
]


@dataclass
class TuneCandidate:
    config_id: str
    constexprs: Dict[str, Any]
    num_warps: int
    num_stages: int
    tile_m: int = 1
    tile_n: int = 1
    tile_k: int = 1
    block_elems: int = 256


@dataclass
class KernelSpec:
    base_id: str
    op: str
    kernel_source: str
    loader: Callable[[], Any]
    signature_builder: Callable[[TuneCandidate], Dict[str, str]]
    constexpr_builder: Callable[[TuneCandidate], Dict[str, Any]]
    role_map: Dict[str, Tuple[str, Tuple[str, ...]]]
    grid_mode: str
    contract: Dict[str, Any]
    tune_group: str
    candidates: List[TuneCandidate]
    bench_fn: Optional[Callable[[Any, TuneCandidate], Optional[float]]] = None
    optional_dropped_params: Sequence[str] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# FlagGems loading, JIT unwrapping, and Triton ASTSource / compile helpers
# ---------------------------------------------------------------------------


def detect_flaggems_commit(flaggems_src: Optional[str]) -> str:
    candidates = []
    if flaggems_src:
        p = os.path.abspath(flaggems_src)
        candidates.extend([p, os.path.dirname(p)])
    try:
        import flag_gems

        pkg_dir = os.path.dirname(os.path.abspath(flag_gems.__file__))
        candidates.extend([pkg_dir, os.path.dirname(pkg_dir), os.path.dirname(os.path.dirname(pkg_dir))])
    except Exception:
        pass

    for repo_dir in candidates:
        if not os.path.isdir(repo_dir):
            continue
        r = subprocess.run(
            ["git", "-C", repo_dir, "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
        m = re.search(r"FlagGems-([0-9a-fA-F]{7,40})", repo_dir)
        if m:
            return m.group(1).lower()

    try:
        return f"pkg-{md.version('flag_gems')}"
    except Exception:
        return "unknown"


def load_flaggems_iluvatar(flaggems_src: Optional[str]):
    """Import FlagGems and verify its _iluvatar backend & pointwise_dynamic patch are active."""
    if flaggems_src:
        src_path = os.path.abspath(flaggems_src)
        if os.path.isdir(os.path.join(src_path, "src", "flag_gems")):
            src_path = os.path.join(src_path, "src")
        if src_path not in sys.path:
            sys.path.insert(0, src_path)

    import flag_gems
    import flag_gems.utils.pointwise_dynamic as pw_mod
    from flag_gems.runtime.backend._iluvatar.utils import pointwise_dynamic as iluv_pw_mod

    # Ensure _iluvatar's 1D-tile ModuleGenerator & CodeGenConfig are active even when
    # cross-compiling without an active CoreX GPU.
    pw_mod.ModuleGenerator = iluv_pw_mod.ModuleGenerator
    try:
        from flag_gems.utils import codegen_config_utils

        iluv_cfg = codegen_config_utils.CODEGEN_COFIGS.get(
            codegen_config_utils.vendors.ILUVATAR
        )
        if iluv_cfg is not None:
            codegen_config_utils.get_code_gen_config = lambda: iluv_cfg
    except Exception:
        pass

    # Import _iluvatar ops package so backend-specific registrations settle cleanly.
    importlib.import_module("flag_gems.runtime.backend._iluvatar.ops")
    return flag_gems


def unwrap_jit(obj):
    """Unwrap @libentry / @libtuner / @triton.autotune / @triton.heuristics to raw JITFunction."""
    import triton

    seen = set()
    cur = obj
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, triton.runtime.JITFunction):
            return cur
        if hasattr(cur, "jit_function") and isinstance(cur.jit_function, triton.runtime.JITFunction):
            return cur.jit_function
        if hasattr(cur, "fn"):
            cur = cur.fn
        elif hasattr(cur, "__wrapped__"):
            cur = cur.__wrapped__
        else:
            break
    raise TypeError(f"Could not unwrap triton.runtime.JITFunction from {type(obj)}: {obj!r}")


def instantiate_pointwise_jit(pw_fn, ndim: int):
    """Instantiate a FlagGems @pointwise_dynamic op under _iluvatar's 1D-tile generator."""
    from flag_gems.utils import codegen_config_utils

    iluv_cfg = codegen_config_utils.CODEGEN_COFIGS.get(codegen_config_utils.vendors.ILUVATAR)
    if iluv_cfg is not None and hasattr(pw_fn, "config"):
        pw_fn.config = iluv_cfg

    overload = pw_fn.instantiate(ndim)
    key = f"{ndim}_{pw_fn.config.prefer_block_pointer}_{pw_fn.config.balance_grid}"
    if hasattr(pw_fn, "_materialization_cache") and key in pw_fn._materialization_cache:
        return pw_fn._materialization_cache[key].jit_function
    # Fallback for FlagGems 5.4.0 (stores wrapper in pw_fn.overloads with _scalar_fn globals injected):
    kernel_name, _, file_path = pw_fn._compute_kernel_names(ndim)
    if overload is not None and hasattr(overload, "__globals__") and kernel_name in overload.__globals__:
        return unwrap_jit(overload.__globals__[kernel_name])
    spec = importlib.util.spec_from_file_location(f"_pw_aot_{kernel_name}", file_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if hasattr(pw_fn, "_scalar_fn"):
        mod.__dict__.update(pw_fn._scalar_fn.__globals__)
        mod.__dict__[pw_fn._scalar_fn.__name__] = pw_fn._scalar_fn
    return unwrap_jit(getattr(mod, kernel_name))


_INDEX_2D_JIT_CACHE = None
_INDEX_PUT_2D_JIT_CACHE = None


def resolve_module_attr(module_names: Sequence[str], attr_name: str) -> Optional[Tuple[str, Any]]:
    """Return (module_name, attr) from the first importable FlagGems module providing attr_name."""
    for mod_name in module_names:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if hasattr(mod, attr_name):
            return mod_name, getattr(mod, attr_name)
    return None


def has_module_attr(module_name: str, attr_name: str) -> bool:
    return resolve_module_attr((module_name,), attr_name) is not None


def instantiate_index_2d_jit():
    """Generate unmodified FlagGems ops/index.py 2D-row gather JITFunction (inp_rank=2, indices_len=1, index_rank=1)."""
    global _INDEX_2D_JIT_CACHE
    if _INDEX_2D_JIT_CACHE is not None:
        return _INDEX_2D_JIT_CACHE

    from flag_gems.ops.index import generate_imports, generate_index_kernel
    from flag_gems.utils.code_cache import code_cache_dir
    from flag_gems.utils.code_utils import IndentedBuffer, write_atomic

    code = IndentedBuffer()
    code = generate_imports(code)
    generate_index_kernel(2, 1, 1, "_flagos_aot_index_2d_kernel", code)
    file_path = code_cache_dir() / "aot_index_r2_i1_ir1.py"
    write_atomic(file_path, code.getvalue())
    spec = importlib.util.spec_from_file_location("_aot_index_2d_mod", file_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _INDEX_2D_JIT_CACHE = unwrap_jit(getattr(mod, "_flagos_aot_index_2d_kernel"))
    return _INDEX_2D_JIT_CACHE


def instantiate_index_put_2d_jit():
    """Generate unmodified FlagGems ops/index_put.py 2D-row scatter JITFunction (inp_rank=2, indices_len=1, index_rank=1)."""
    global _INDEX_PUT_2D_JIT_CACHE
    if _INDEX_PUT_2D_JIT_CACHE is not None:
        return _INDEX_PUT_2D_JIT_CACHE

    from flag_gems.ops.index_put import generate_imports, generate_index_put_kernel
    from flag_gems.utils.code_cache import code_cache_dir
    from flag_gems.utils.code_utils import IndentedBuffer, write_atomic

    code = IndentedBuffer()
    code = generate_imports(code)
    generate_index_put_kernel(2, 1, 1, "_flagos_aot_index_put_2d_kernel", code)
    file_path = code_cache_dir() / "aot_index_put_r2_i1_ir1.py"
    write_atomic(file_path, code.getvalue())
    spec = importlib.util.spec_from_file_location("_aot_index_put_2d_mod", file_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _INDEX_PUT_2D_JIT_CACHE = unwrap_jit(getattr(mod, "_flagos_aot_index_put_2d_kernel"))
    return _INDEX_PUT_2D_JIT_CACHE


def make_ast_source(jit_fn, signature: Dict[str, str], constexprs: Dict[str, Any]):
    """Build triton.compiler.ASTSource compatibly across Triton 3.0..3.8 (constants vs constexprs)."""
    from triton.compiler import ASTSource

    init_params = inspect.signature(ASTSource.__init__).parameters
    kwargs: Dict[str, Any] = {"fn": jit_fn, "signature": signature}
    if "constexprs" in init_params:
        kwargs["constexprs"] = constexprs
    elif "constants" in init_params:
        # Older Triton 3.0-3.2 keyed constants by positional arg index or name.
        arg_names = list(getattr(jit_fn, "arg_names", ()))
        if arg_names and all(k in arg_names for k in constexprs):
            kwargs["constants"] = {arg_names.index(k): v for k, v in constexprs.items()}
        else:
            kwargs["constants"] = constexprs
    else:
        raise RuntimeError(f"Unsupported ASTSource.__init__ signature: {list(init_params)}")
    return ASTSource(**kwargs)


def compile_via_triton(jit_fn, signature: Dict[str, str], constexprs: Dict[str, Any],
                       target, num_warps: int, num_stages: int):
    """Compile a FlagGems JITFunction strictly via triton.compile(ASTSource(...))."""
    import triton

    src = make_ast_source(jit_fn, signature, constexprs)
    compile_params = inspect.signature(triton.compile).parameters
    options = {"num_warps": int(num_warps), "num_stages": int(num_stages)}
    if "options" in compile_params:
        return triton.compile(src, target=target, options=options)
    return triton.compile(src, target=target, num_warps=int(num_warps), num_stages=int(num_stages))


def parse_llir_kernel_signature(llir_text: str, symbol_hint: str) -> Optional[Dict[str, Any]]:
    """Parse LLVM IR `define ... @<sym>(...)` parameter types for ABI verification."""
    if not llir_text:
        return None
    m = re.search(
        r"define\s+(?:[a-zA-Z0-9_]+\s+)*void\s+@(?:\"" + re.escape(symbol_hint) + r"\"|"
        + re.escape(symbol_hint) + r")\s*\(",
        llir_text,
    )
    found_sym = symbol_hint
    if not m:
        m = re.search(r"define\s+(?:[a-zA-Z0-9_]+\s+)*void\s+@(\"?[A-Za-z0-9_.$]+\"?)\s*\(", llir_text)
        if not m:
            return None
        found_sym = m.group(1).strip('"')
    start = m.end()
    depth = 1
    pos = start
    while pos < len(llir_text) and depth > 0:
        ch = llir_text[pos]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    raw_params = llir_text[start : pos - 1]

    parts: List[str] = []
    cur: List[str] = []
    pdepth = 0
    for ch in raw_params:
        if ch in "([{":
            pdepth += 1
            cur.append(ch)
        elif ch in ")]}":
            pdepth -= 1
            cur.append(ch)
        elif ch == "," and pdepth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur))

    params = []
    for raw in parts:
        s = " ".join(raw.strip().split())
        if not s:
            continue
        if re.search(r"\bptr\b|\*", s):
            kind, width = "ptr", 8
        elif re.search(r"\bi64\b", s):
            kind, width = "i64", 8
        elif re.search(r"\bi32\b", s):
            kind, width = "i32", 4
        elif re.search(r"\bi16\b", s):
            kind, width = "i16", 2
        elif re.search(r"\bi8\b", s):
            kind, width = "i8", 1
        elif re.search(r"\bfloat\b", s):
            kind, width = "f32", 4
        elif re.search(r"\bdouble\b", s):
            kind, width = "f64", 8
        else:
            kind, width = "unknown", 0
        params.append({"raw": s, "kind": kind, "bytes": width})
    return {"symbol": found_sym, "params": params}


def infer_arch_name(target_arch) -> Tuple[str, int, int]:
    arch_str = str(target_arch)
    if arch_str.startswith("ivcore"):
        suffix = arch_str[len("ivcore") :]
        if suffix == "10":
            return "ivcore10", 7, 0
        if suffix == "11":
            return "ivcore11", 7, 1
        if suffix == "20":
            return "ivcore20", 8, 0
        if suffix == "30":
            return "ivcore30", 9, 0
        return arch_str, 7, 1
    arch_int = int(arch_str) if arch_str.isdigit() else -1
    if arch_int == 70:
        return "ivcore10", 7, 0
    if arch_int == 71:
        return "ivcore11", 7, 1
    if arch_int == 80:
        return "ivcore20", 8, 0
    if arch_int == 90:
        return "ivcore30", 9, 0
    return f"ivcore{target_arch}", arch_int // 10 if arch_int > 0 else 0, arch_int % 10 if arch_int > 0 else 0


# ---------------------------------------------------------------------------
# FlagGems _iluvatar tune_configs.yaml loaders
# ---------------------------------------------------------------------------


def get_flaggems_tuned_configs(op_name: str, fallback: List[TuneCandidate],
                               converter: Callable[[Any], Optional[TuneCandidate]]) -> List[TuneCandidate]:
    """Pull tuning configs directly from FlagGems _iluvatar/tune_configs.yaml."""
    try:
        from flag_gems import runtime

        raw_cfgs = runtime.get_tuned_config(op_name)
    except Exception:
        raw_cfgs = None
    if not raw_cfgs:
        return list(fallback)

    out: List[TuneCandidate] = []
    seen = set()
    for cfg in raw_cfgs:
        cand = converter(cfg)
        if cand is not None and cand.config_id not in seen:
            seen.add(cand.config_id)
            out.append(cand)
    return out if out else list(fallback)


def linear_candidates() -> List[TuneCandidate]:
    fallback = [
        TuneCandidate("bm64_bn64_bk32_w4_s2", {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, 4, 2, 64, 64, 32, 64),
        TuneCandidate("bm128_bn64_bk32_w4_s2", {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32}, 4, 2, 128, 64, 32, 128),
        TuneCandidate("bm64_bn128_bk32_w4_s2", {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32}, 4, 2, 64, 128, 32, 64),
        TuneCandidate("bm128_bn128_bk32_w8_s2", {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, 8, 2, 128, 128, 32, 128),
        TuneCandidate("bm32_bn64_bk32_w4_s2", {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32}, 4, 2, 32, 64, 32, 32),
    ]

    def conv(cfg):
        kw = dict(getattr(cfg, "kwargs", {}))
        if int(kw.get("SPLIT_K", 1)) != 1:
            return None
        bm = int(kw.get("BLOCK_M", kw.get("BLOCK_SIZE_M", 64)))
        bn = int(kw.get("BLOCK_N", kw.get("BLOCK_SIZE_N", 64)))
        bk = int(kw.get("BLOCK_K", kw.get("BLOCK_SIZE_K", 32)))
        w = int(getattr(cfg, "num_warps", 4))
        s = int(getattr(cfg, "num_stages", 2))
        return TuneCandidate(
            f"bm{bm}_bn{bn}_bk{bk}_w{w}_s{s}",
            {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk},
            w, s, tile_m=bm, tile_n=bn, tile_k=bk, block_elems=bm,
        )

    return get_flaggems_tuned_configs("linear", fallback, conv)


def mv_candidates() -> List[TuneCandidate]:
    fallback = [
        TuneCandidate("bn1_bm64_w4_s3", {"BLOCK_N": 1, "BLOCK_M": 64}, 4, 3, 1, 1, 64, 64),
        TuneCandidate("bn2_bm64_w4_s3", {"BLOCK_N": 2, "BLOCK_M": 64}, 4, 3, 1, 2, 64, 64),
        TuneCandidate("bn4_bm64_w4_s3", {"BLOCK_N": 4, "BLOCK_M": 64}, 4, 3, 1, 4, 64, 64),
        TuneCandidate("bn4_bm128_w8_s3", {"BLOCK_N": 4, "BLOCK_M": 128}, 8, 3, 1, 4, 128, 128),
        TuneCandidate("bn8_bm64_w8_s3", {"BLOCK_N": 8, "BLOCK_M": 64}, 8, 3, 1, 8, 64, 64),
    ]

    def conv(cfg):
        kw = dict(getattr(cfg, "kwargs", {}))
        bn = int(kw.get("BLOCK_N", 4))
        bm = int(kw.get("BLOCK_M", 64))
        w = int(getattr(cfg, "num_warps", 4))
        s = int(getattr(cfg, "num_stages", 3))
        return TuneCandidate(
            f"bn{bn}_bm{bm}_w{w}_s{s}",
            {"BLOCK_N": bn, "BLOCK_M": bm},
            w, s, tile_m=1, tile_n=bn, tile_k=bm, block_elems=bm,
        )

    return get_flaggems_tuned_configs("mv", fallback, conv)


def bmm_candidates() -> List[TuneCandidate]:
    fallback = [
        TuneCandidate("tm32_tn32_tk32_w4_s2", {"TILE_M": 32, "TILE_N": 32, "TILE_K": 32, "GROUP_M": 4}, 4, 2, 32, 32, 32, 32),
        TuneCandidate("tm64_tn64_tk32_w4_s2", {"TILE_M": 64, "TILE_N": 64, "TILE_K": 32, "GROUP_M": 8}, 4, 2, 64, 64, 32, 64),
        TuneCandidate("tm64_tn32_tk32_w4_s2", {"TILE_M": 64, "TILE_N": 32, "TILE_K": 32, "GROUP_M": 4}, 4, 2, 64, 32, 32, 64),
        TuneCandidate("tm32_tn64_tk32_w4_s2", {"TILE_M": 32, "TILE_N": 64, "TILE_K": 32, "GROUP_M": 4}, 4, 2, 32, 64, 32, 32),
    ]

    def conv(cfg):
        kw = dict(getattr(cfg, "kwargs", {}))
        tm = int(kw.get("TILE_M", 64))
        tn = int(kw.get("TILE_N", 64))
        tk = int(kw.get("TILE_K", 32))
        gm = int(kw.get("GROUP_M", 4))
        w = int(getattr(cfg, "num_warps", 4))
        s = int(getattr(cfg, "num_stages", 2))
        return TuneCandidate(
            f"tm{tm}_tn{tn}_tk{tk}_gm{gm}_w{w}_s{s}",
            {"TILE_M": tm, "TILE_N": tn, "TILE_K": tk, "GROUP_M": gm},
            w, s, tile_m=tm, tile_n=tn, tile_k=tk, block_elems=tm,
        )

    return get_flaggems_tuned_configs("bmm", fallback, conv)


def attn_prefill_candidates() -> List[TuneCandidate]:
    fallback = [
        TuneCandidate("bm32_bn64_w2_s1", {"BLOCK_M": 32, "BLOCK_N": 64}, 2, 1, 32, 64, 1, 32),
        TuneCandidate("bm64_bn64_w4_s1", {"BLOCK_M": 64, "BLOCK_N": 64}, 4, 1, 64, 64, 1, 64),
        TuneCandidate("bm128_bn64_w4_s1", {"BLOCK_M": 128, "BLOCK_N": 64}, 4, 1, 128, 64, 1, 128),
        TuneCandidate("bm128_bn128_w8_s1", {"BLOCK_M": 128, "BLOCK_N": 128}, 8, 1, 128, 128, 1, 128),
    ]
    try:
        from flag_gems.runtime.backend._iluvatar.ops.attention import _ATTN_PREFILL_CONFIGS

        out = []
        for cfg in _ATTN_PREFILL_CONFIGS:
            bm = int(cfg.kwargs["BLOCK_M"])
            bn = int(cfg.kwargs["BLOCK_N"])
            w = int(cfg.num_warps)
            s = int(cfg.num_stages)
            out.append(TuneCandidate(f"bm{bm}_bn{bn}_w{w}_s{s}", {"BLOCK_M": bm, "BLOCK_N": bn}, w, s, bm, bn, 1, bm))
        return out or fallback
    except Exception:
        return fallback


def attn_decode_candidates() -> List[TuneCandidate]:
    fallback = [
        TuneCandidate("bkv64_w4_s2", {"BLOCK_KV": 64}, 4, 2, 1, 64, 1, 64),
        TuneCandidate("bkv128_w4_s2", {"BLOCK_KV": 128}, 4, 2, 1, 128, 1, 128),
        TuneCandidate("bkv256_w8_s2", {"BLOCK_KV": 256}, 8, 2, 1, 256, 1, 256),
    ]
    try:
        from flag_gems.runtime.backend._iluvatar.ops.attention import _DECODE_CONFIGS

        out = []
        for cfg in _DECODE_CONFIGS:
            bkv = int(cfg.kwargs["BLOCK_KV"])
            w = int(cfg.num_warps)
            s = int(cfg.num_stages)
            out.append(TuneCandidate(f"bkv{bkv}_w{w}_s{s}", {"BLOCK_KV": bkv}, w, s, 1, bkv, 1, bkv))
        return out or fallback
    except Exception:
        return fallback


def pointwise_candidates() -> List[TuneCandidate]:
    return [
        TuneCandidate("t256_w4", {"tile_size": 256, "one_tile_per_cta": False}, 4, 1, 1, 1, 1, 256),
        TuneCandidate("t512_w4", {"tile_size": 512, "one_tile_per_cta": False}, 4, 1, 1, 1, 1, 512),
        TuneCandidate("t1024_w4", {"tile_size": 1024, "one_tile_per_cta": False}, 4, 1, 1, 1, 1, 1024),
        TuneCandidate("t1024_w8", {"tile_size": 1024, "one_tile_per_cta": False}, 8, 1, 1, 1, 1, 1024),
    ]


def mul_contig_candidates() -> List[TuneCandidate]:
    return [
        TuneCandidate("bs256_w4_s1", {"BLOCK_SIZE": 256}, 4, 1, 1, 1, 1, 256),
        TuneCandidate("bs512_w4_s1", {"BLOCK_SIZE": 512}, 4, 1, 1, 1, 1, 512),
        TuneCandidate("bs1024_w4_s3", {"BLOCK_SIZE": 1024}, 4, 3, 1, 1, 1, 1024),
        TuneCandidate("bs1024_w8_s1", {"BLOCK_SIZE": 1024}, 8, 1, 1, 1, 1, 1024),
        TuneCandidate("bs2048_w4_s1", {"BLOCK_SIZE": 2048}, 4, 1, 1, 1, 1, 2048),
    ]


def layernorm_candidates(tile_n: int) -> List[TuneCandidate]:
    fallback = [
        TuneCandidate(f"tn{tile_n}_w4_s1", {"TILE_N": tile_n}, 4, 1, 1, tile_n, 1, tile_n),
        TuneCandidate(f"tn{tile_n}_w8_s1", {"TILE_N": tile_n}, 8, 1, 1, tile_n, 1, tile_n),
    ]

    def conv(cfg):
        w = int(getattr(cfg, "num_warps", 4))
        s = int(getattr(cfg, "num_stages", 1))
        return TuneCandidate(f"tn{tile_n}_w{w}_s{s}", {"TILE_N": tile_n}, w, s, 1, tile_n, 1, tile_n)

    return get_flaggems_tuned_configs("layer_norm_persistent", fallback, conv)


def index_2d_candidates() -> List[TuneCandidate]:
    fallback = [
        TuneCandidate("b0_4_b1_256_w4", {"BLOCK_SIZE0": 4, "BLOCK_SIZE1": 256}, 4, 1, 4, 256, 1, 256),
        TuneCandidate("b0_4_b1_1024_w4", {"BLOCK_SIZE0": 4, "BLOCK_SIZE1": 1024}, 4, 1, 4, 1024, 1, 1024),
        TuneCandidate("b0_8_b1_128_w4", {"BLOCK_SIZE0": 8, "BLOCK_SIZE1": 128}, 4, 1, 8, 128, 1, 128),
        TuneCandidate("b0_16_b1_64_w4", {"BLOCK_SIZE0": 16, "BLOCK_SIZE1": 64}, 4, 1, 16, 64, 1, 64),
    ]

    def conv(cfg):
        kw = dict(getattr(cfg, "kwargs", {}))
        b0 = int(kw.get("BLOCK_SIZE0", 4))
        b1 = int(kw.get("BLOCK_SIZE1", 256))
        if b0 * b1 > 8192 or b1 < 64:
            return None
        w = int(getattr(cfg, "num_warps", 4))
        s = int(getattr(cfg, "num_stages", 1))
        return TuneCandidate(f"b0_{b0}_b1_{b1}_w{w}_s{s}", {"BLOCK_SIZE0": b0, "BLOCK_SIZE1": b1}, w, s, b0, b1, 1, b1)

    return get_flaggems_tuned_configs("index_adjacent", fallback, conv)[:6]


# ---------------------------------------------------------------------------
# GPU benchmark helpers for offline autotuning
# ---------------------------------------------------------------------------


def do_bench_ns(fn: Callable[[], None]) -> int:
    import triton.testing

    ms = float(triton.testing.do_bench(fn, warmup=5, rep=20))
    return max(1, int(round(ms * 1_000_000.0)))


def bench_compiled_kernel(compiled, jit_fn, sig: Dict[str, str], constexprs: Dict[str, Any],
                          cand: TuneCandidate, grid: Tuple[int, int, int],
                          ordered_args: List[Any], named_args: Optional[Dict[str, Any]] = None) -> float:
    """Benchmark a triton.compile() kernel with automatic Triton 3.x launcher compatibility."""
    try:
        compiled[grid](*ordered_args)
        return float(do_bench_ns(lambda: compiled[grid](*ordered_args)))
    except TypeError:
        if named_args is None:
            arg_names = [a for a in getattr(jit_fn, "arg_names", list(sig.keys())) if a in sig]
            named_args = dict(zip(arg_names, ordered_args))
        full_kw = {**named_args, **constexprs}
        return float(do_bench_ns(
            lambda: jit_fn[grid](**full_kw, num_warps=cand.num_warps, num_stages=cand.num_stages)
        ))


def build_pointwise_sig_and_roles(
    *,
    in_dtypes: List[str],
    val_specs: List[Tuple[str, str]],
    out_dtype: str,
    ndim: int,
    input_sequence: List[Tuple[str, int]],
    in_roles: List[str],
    val_roles: List[str],
    out_role: str = "dst",
) -> Tuple[Dict[str, str], Dict[str, Tuple[str, Tuple[str, ...]]]]:
    """Build exact ASTSource signature & role map matching _iluvatar/utils/pointwise_dynamic.py."""
    sig: Dict[str, str] = {}
    roles: Dict[str, Tuple[str, Tuple[str, ...]]] = {}

    for kind, idx in input_sequence:
        if kind == "tensor":
            pname = f"in{idx}_ptr"
            sig[pname] = GGML_TO_TRITON_PTR[in_dtypes[idx]]
            roles[pname] = (in_roles[idx], ("ptr",))
        else:
            pname = f"val{idx}"
            vtype, _ = val_specs[idx]
            sig[pname] = vtype
            k = "f32" if vtype == "fp32" else ("i32" if vtype == "i32" else "i64")
            roles[pname] = (val_roles[idx], (k,))

    sig["out0_ptr"] = GGML_TO_TRITON_PTR[out_dtype]
    roles["out0_ptr"] = (out_role, ("ptr",))

    # C-order strides: j=0 is outermost (ggml s3), j=ndim-1 is innermost (ggml s0)
    ggml_axis_for = [0] if ndim == 1 else [3, 2, 1, 0]
    for i in range(len(in_dtypes)):
        for j in range(ndim):
            pname = f"in{i}_stride{j}"
            sig[pname] = "i64"
            if in_roles[i] == "zero_ptr":
                roles[pname] = ("const_i64_0", ("i64", "i32"))
            else:
                roles[pname] = (f"{in_roles[i]}_s{ggml_axis_for[j]}", ("i64", "i32"))

    for j in range(ndim):
        pname = f"out0_stride{j}"
        sig[pname] = "i64"
        roles[pname] = (f"{out_role}_s{ggml_axis_for[j]}", ("i64", "i32"))

    if ndim == 1:
        sig["s0"] = "i64"
        roles["s0"] = ("nelements", ("i64", "i32"))
    else:
        for j, gg_ax in enumerate(ggml_axis_for):
            sig[f"s{j}"] = "i64"
            roles[f"s{j}"] = (f"ne{gg_ax}", ("i64", "i32"))

    sig["num_tasks"] = "i64"
    roles["num_tasks"] = ("nelements", ("i64", "i32"))
    sig["tiles_per_cta"] = "i32"
    roles["tiles_per_cta"] = ("tiles_per_cta", ("i32", "i64"))
    return sig, roles


# ---------------------------------------------------------------------------
# Full FlagGems (_iluvatar) Kernel Catalog
# ---------------------------------------------------------------------------


def build_all_kernel_specs(fg_loaded: bool = True) -> List[KernelSpec]:
    specs: List[KernelSpec] = []

    def torch_dt(dt_s: str):
        import torch

        return getattr(torch, GGML_TO_TORCH_DTYPE_NAME[dt_s])

    # ---- Helper for pointwise_dynamic GPU benchmark ----
    def make_pw_bench(in_dtypes: List[str], val_specs: List[Tuple[str, Any]], out_dtype: str,
                      ndim: int, input_sequence: List[Tuple[str, int]], bench_ne: int,
                      is_zero_in0: bool = False):
        def _bench(compiled, cand: TuneCandidate) -> Optional[float]:
            import torch

            tile_size = cand.block_elems
            num_tiles = (bench_ne + tile_size - 1) // tile_size
            gx = min(num_tiles, 65536)
            tiles_per_cta = (num_tiles + gx - 1) // gx
            if ndim == 1:
                shape = (bench_ne,)
                strides = (1,)
            else:
                # Representative 4D shape: (1, 8, bench_ne // 1024, 128)
                d2 = max(1, bench_ne // 1024)
                shape = (1, 8, d2, 128)
                bench_tasks = 8 * d2 * 128
                num_tiles = (bench_tasks + tile_size - 1) // tile_size
                gx = min(num_tiles, 65536)
                tiles_per_cta = (num_tiles + gx - 1) // gx
                strides = (8 * d2 * 128, d2 * 128, 128, 1)
                bench_ne_eff = bench_tasks
            if ndim == 1:
                bench_ne_eff = bench_ne

            in_tensors = []
            for idx, dt_s in enumerate(in_dtypes):
                if is_zero_in0 and idx == 0:
                    in_tensors.append(torch.zeros((1,), dtype=torch_dt(dt_s), device="cuda"))
                else:
                    in_tensors.append(torch.randn(shape, dtype=torch_dt(dt_s), device="cuda"))
            out_t = torch.empty(shape, dtype=torch_dt(out_dtype), device="cuda")

            call_args: List[Any] = []
            for kind, idx in input_sequence:
                if kind == "tensor":
                    call_args.append(in_tensors[idx])
                else:
                    call_args.append(val_specs[idx][1])
            call_args.append(out_t)
            for idx in range(len(in_dtypes)):
                if is_zero_in0 and idx == 0:
                    call_args.extend([0] * ndim)
                else:
                    call_args.extend(strides)
            call_args.extend(strides)
            call_args.extend(shape)
            call_args.append(bench_ne_eff)
            call_args.append(tiles_per_cta)
            return float(do_bench_ns(lambda: compiled[(gx, 1, 1)](*call_args)))

        return _bench

    pw_cands = pointwise_candidates()

    # 1. ADD: flag_gems.ops.add::add_func (rank1 contiguous + rank4 strided/broadcast)
    for dt in ("f32", "f16", "bf16"):
        for ndim, variant, contig, same_shape in ((1, "rank1", True, True), (4, "rank4", False, False)):
            sig, roles = build_pointwise_sig_and_roles(
                in_dtypes=[dt, dt],
                val_specs=[("fp32", 1.0)],
                out_dtype=dt,
                ndim=ndim,
                input_sequence=[("tensor", 0), ("tensor", 1), ("scalar", 0)],
                in_roles=["src0", "src1"],
                val_roles=["const_f32_1"],
            )
            buckets = ELEMENTWISE_BUCKETS if (dt == "f32" and ndim == 1) else [{"name": "all", "shape_bucket": {}, "bench_ne": 262144}]
            for b in buckets:
                specs.append(KernelSpec(
                    base_id=f"add_{dt}_{variant}_{b['name']}",
                    op="ADD",
                    kernel_source="flag_gems.ops.add::add_func",
                    loader=(lambda n=ndim: instantiate_pointwise_jit(importlib.import_module("flag_gems.ops.add").add_func, n)),
                    signature_builder=(lambda _c, s=sig: dict(s)),
                    constexpr_builder=(lambda c: dict(c.constexprs)),
                    role_map=roles,
                    grid_mode="tiles_1d",
                    contract={
                        "dtype_dst": dt, "dtype_src": [dt, dt],
                        "contiguous": contig, "same_shape": same_shape,
                        "max_ne": 2147483647, "variant": variant,
                        "shape_bucket": b["shape_bucket"],
                    },
                    tune_group=f"add_{dt}_{variant}_{b['name']}",
                    candidates=pw_cands,
                    bench_fn=make_pw_bench([dt, dt], [("fp32", 1.0)], dt, ndim,
                                           [("tensor", 0), ("tensor", 1), ("scalar", 0)], b["bench_ne"]),
                ))

    # 2. MUL: contiguous ops/mul.py::mul_kernel + 4D strided/broadcast ops/addcmul.py::_addcmul_kernel
    mul_cands = mul_contig_candidates()
    for dt in ("f32", "f16", "bf16"):
        dt_const = GGML_TO_TORCH_DTYPE_NAME[dt]
        buckets = ELEMENTWISE_BUCKETS if dt == "f32" else [{"name": "all", "shape_bucket": {}, "bench_ne": 262144}]
        for b in buckets:
            def _make_mul_bench(dt_s=dt, ne=b["bench_ne"]):
                def _bench(compiled, cand):
                    import torch
                    a = torch.randn(ne, dtype=torch_dt(dt_s), device="cuda")
                    x = torch.randn(ne, dtype=torch_dt(dt_s), device="cuda")
                    o = torch.empty(ne, dtype=torch_dt(dt_s), device="cuda")
                    gx = (ne + cand.block_elems - 1) // cand.block_elems
                    return float(do_bench_ns(lambda: compiled[(gx, 1, 1)](a, x, o, ne)))
                return _bench

            specs.append(KernelSpec(
                base_id=f"mul_{dt}_contig_{b['name']}",
                op="MUL",
                kernel_source="flag_gems.ops.mul::mul_kernel",
                loader=lambda: unwrap_jit(importlib.import_module("flag_gems.ops.mul").mul_kernel),
                signature_builder=(lambda _c, d=dt: {
                    "x_ptr": GGML_TO_TRITON_PTR[d],
                    "y_ptr": GGML_TO_TRITON_PTR[d],
                    "output_ptr": GGML_TO_TRITON_PTR[d],
                    "n_elements": "i64",
                }),
                constexpr_builder=(lambda c, dc=dt_const: {**c.constexprs, "dtype": dc, "IS_BOOL": False}),
                role_map={
                    "x_ptr": ("src0", ("ptr",)),
                    "y_ptr": ("src1", ("ptr",)),
                    "output_ptr": ("dst", ("ptr",)),
                    "n_elements": ("nelements", ("i64", "i32")),
                },
                grid_mode="flat_1d",
                contract={
                    "dtype_dst": dt, "dtype_src": [dt, dt],
                    "contiguous": True, "same_shape": True,
                    "max_ne": 2147483647, "variant": "contig",
                    "shape_bucket": b["shape_bucket"],
                },
                tune_group=f"mul_{dt}_contig_{b['name']}",
                candidates=mul_cands,
                bench_fn=_make_mul_bench(),
            ))

        # 4D strided/broadcast MUL via flag_gems.ops.addcmul::_addcmul_kernel(zero_ptr, src0, src1, 1.0)
        sig_acm, roles_acm = build_pointwise_sig_and_roles(
            in_dtypes=[dt, dt, dt],
            val_specs=[("fp32", 1.0)],
            out_dtype=dt,
            ndim=4,
            input_sequence=[("tensor", 0), ("tensor", 1), ("tensor", 2), ("scalar", 0)],
            in_roles=["zero_ptr", "src0", "src1"],
            val_roles=["const_f32_1"],
        )
        specs.append(KernelSpec(
            base_id=f"mul_{dt}_rank4",
            op="MUL",
            kernel_source="flag_gems.ops.addcmul::_addcmul_kernel",
            loader=lambda: instantiate_pointwise_jit(importlib.import_module("flag_gems.ops.addcmul")._addcmul_kernel, 4),
            signature_builder=(lambda _c, s=sig_acm: dict(s)),
            constexpr_builder=(lambda c: dict(c.constexprs)),
            role_map=roles_acm,
            grid_mode="tiles_1d",
            contract={
                "dtype_dst": dt, "dtype_src": [dt, dt],
                "contiguous": False, "same_shape": False,
                "max_ne": 2147483647, "variant": "rank4",
            },
            tune_group=f"mul_{dt}_rank4",
            candidates=pw_cands,
            bench_fn=make_pw_bench([dt, dt, dt], [("fp32", 1.0)], dt, 4,
                                   [("tensor", 0), ("tensor", 1), ("tensor", 2), ("scalar", 0)],
                                   262144, is_zero_in0=True),
        ))

    # 3. SCALE: contiguous zero-bias ops/mul.py::mul_scalar_kernel + general ops/add.py::add_func_scalar_tensor
    for dt in ("f32", "f16", "bf16"):
        dt_const = GGML_TO_TORCH_DTYPE_NAME[dt]

        def _make_muls_bench(dt_s=dt):
            def _bench(compiled, cand):
                import torch
                ne = 262144
                x = torch.randn(ne, dtype=torch_dt(dt_s), device="cuda")
                o = torch.empty(ne, dtype=torch_dt(dt_s), device="cuda")
                gx = (ne + cand.block_elems - 1) // cand.block_elems
                return float(do_bench_ns(lambda: compiled[(gx, 1, 1)](x, o, 0.5, ne)))
            return _bench

        specs.append(KernelSpec(
            base_id=f"scale_{dt}_contig",
            op="SCALE",
            kernel_source="flag_gems.ops.mul::mul_scalar_kernel",
            loader=lambda: unwrap_jit(importlib.import_module("flag_gems.ops.mul").mul_scalar_kernel),
            signature_builder=(lambda _c, d=dt: {
                "x_ptr": GGML_TO_TRITON_PTR[d],
                "output_ptr": GGML_TO_TRITON_PTR[d],
                "scalar": "fp32",
                "n_elements": "i64",
            }),
            constexpr_builder=(lambda c, dc=dt_const: {**c.constexprs, "dtype": dc, "IS_BOOL": False}),
            role_map={
                "x_ptr": ("src0", ("ptr",)),
                "output_ptr": ("dst", ("ptr",)),
                "scalar": ("op_param_f32_0", ("f32",)),
                "n_elements": ("nelements", ("i64", "i32")),
            },
            grid_mode="flat_1d",
            contract={
                "dtype_dst": dt, "dtype_src": [dt],
                "contiguous": True, "same_shape": True,
                "require_zero_bias": True, "max_ne": 2147483647, "variant": "contig",
            },
            tune_group=f"scale_{dt}_contig",
            candidates=mul_cands,
            bench_fn=_make_muls_bench(),
        ))

        sig_sc, roles_sc = build_pointwise_sig_and_roles(
            in_dtypes=[dt],
            val_specs=[("fp32", 0.1), ("fp32", 0.5)],
            out_dtype=dt,
            ndim=4,
            input_sequence=[("scalar", 0), ("tensor", 0), ("scalar", 1)],
            in_roles=["src0"],
            val_roles=["op_param_f32_1", "op_param_f32_0"],  # bias + src0 * scale
        )
        specs.append(KernelSpec(
            base_id=f"scale_{dt}_rank4",
            op="SCALE",
            kernel_source="flag_gems.ops.add::add_func_scalar_tensor",
            loader=lambda: instantiate_pointwise_jit(importlib.import_module("flag_gems.ops.add").add_func_scalar_tensor, 4),
            signature_builder=(lambda _c, s=sig_sc: dict(s)),
            constexpr_builder=(lambda c: dict(c.constexprs)),
            role_map=roles_sc,
            grid_mode="tiles_1d",
            contract={
                "dtype_dst": dt, "dtype_src": [dt],
                "contiguous": False, "same_shape": True,
                "require_zero_bias": False, "max_ne": 2147483647, "variant": "rank4",
            },
            tune_group=f"scale_{dt}_rank4",
            candidates=pw_cands,
            bench_fn=make_pw_bench([dt], [("fp32", 0.1), ("fp32", 0.5)], dt, 4,
                                   [("scalar", 0), ("tensor", 0), ("scalar", 1)], 262144),
        ))

    # 4. FILL: flag_gems.ops.fill::fill_scalar_func (rank4)
    for dt in ("f32", "f16"):
        sig_fill, roles_fill = build_pointwise_sig_and_roles(
            in_dtypes=[dt],
            val_specs=[("fp32", 0.0)],
            out_dtype=dt,
            ndim=4,
            input_sequence=[("tensor", 0), ("scalar", 0)],
            in_roles=["src0"],
            val_roles=["op_param_f32_0"],
        )
        specs.append(KernelSpec(
            base_id=f"fill_{dt}_rank4",
            op="FILL",
            kernel_source="flag_gems.ops.fill::fill_scalar_func",
            loader=lambda: instantiate_pointwise_jit(importlib.import_module("flag_gems.ops.fill").fill_scalar_func, 4),
            signature_builder=(lambda _c, s=sig_fill: dict(s)),
            constexpr_builder=(lambda c: dict(c.constexprs)),
            role_map=roles_fill,
            grid_mode="tiles_1d",
            contract={
                "dtype_dst": dt, "dtype_src": [dt],
                "contiguous": False, "same_shape": True, "max_ne": 2147483647, "variant": "rank4",
            },
            tune_group=f"fill_{dt}_rank4",
            candidates=pw_cands,
            bench_fn=make_pw_bench([dt], [("fp32", 0.0)], dt, 4, [("tensor", 0), ("scalar", 0)], 262144),
        ))

    # 5. CPY / CONT / DUP: _flat_copy_kernel (when present in FlagGems) + _copy_kernel (rank4 all pairs)
    flat_copy_cands = [
        TuneCandidate("bs1024_w4", {"BLOCK_SIZE": 1024, "NEED_MASK": True}, 4, 1, 1, 1, 1, 1024),
        TuneCandidate("bs2048_w4", {"BLOCK_SIZE": 2048, "NEED_MASK": True}, 4, 1, 1, 1, 1, 2048),
        TuneCandidate("bs4096_w4", {"BLOCK_SIZE": 4096, "NEED_MASK": True}, 4, 1, 1, 1, 1, 4096),
        TuneCandidate("bs4096_w8", {"BLOCK_SIZE": 4096, "NEED_MASK": True}, 8, 1, 1, 1, 1, 4096),
    ]
    if (not fg_loaded) or has_module_attr("flag_gems.ops.copy", "_flat_copy_kernel"):
        for dt in ("f32", "f16", "bf16"):
            def _make_fc_bench(dt_s=dt):
                def _bench(compiled, cand):
                    import torch
                    ne = 524288
                    a = torch.randn(ne, dtype=torch_dt(dt_s), device="cuda")
                    o = torch.empty(ne, dtype=torch_dt(dt_s), device="cuda")
                    gx = (ne + cand.block_elems - 1) // cand.block_elems
                    return float(do_bench_ns(lambda: compiled[(gx, 1, 1)](a, o, ne)))
                return _bench

            specs.append(KernelSpec(
                base_id=f"cpy_{dt}_to_{dt}_flat",
                op="CPY",
                kernel_source="flag_gems.ops.copy::_flat_copy_kernel",
                loader=lambda: unwrap_jit(importlib.import_module("flag_gems.ops.copy")._flat_copy_kernel),
                signature_builder=(lambda _c, d=dt: {
                    "src_ptr": GGML_TO_TRITON_PTR[d],
                    "dst_ptr": GGML_TO_TRITON_PTR[d],
                    "n_elements": "i64",
                }),
                constexpr_builder=(lambda c: dict(c.constexprs)),
                role_map={
                    "src_ptr": ("src0", ("ptr",)),
                    "dst_ptr": ("dst", ("ptr",)),
                    "n_elements": ("nelements", ("i64", "i32")),
                },
                grid_mode="flat_1d",
                contract={
                    "dtype_dst": dt, "dtype_src": [dt],
                    "contiguous": True, "same_shape": False, "max_ne": 2147483647, "variant": "flat",
                },
                tune_group=f"cpy_{dt}_flat",
                candidates=flat_copy_cands,
                bench_fn=_make_fc_bench(),
            ))

    for src_dt in ("f32", "f16", "bf16"):
        for dst_dt in ("f32", "f16", "bf16"):
            sig_cp, roles_cp = build_pointwise_sig_and_roles(
                in_dtypes=[src_dt], val_specs=[], out_dtype=dst_dt, ndim=4,
                input_sequence=[("tensor", 0)], in_roles=["src0"], val_roles=[],
            )
            specs.append(KernelSpec(
                base_id=f"cpy_{src_dt}_to_{dst_dt}_rank4",
                op="CPY",
                kernel_source="flag_gems.ops.copy::_copy_kernel",
                loader=lambda: instantiate_pointwise_jit(importlib.import_module("flag_gems.ops.copy")._copy_kernel, 4),
                signature_builder=(lambda _c, s=sig_cp: dict(s)),
                constexpr_builder=(lambda c: dict(c.constexprs)),
                role_map=roles_cp,
                grid_mode="tiles_1d",
                contract={
                    "dtype_dst": dst_dt, "dtype_src": [src_dt],
                    "contiguous": False, "same_shape": False, "max_ne": 2147483647, "variant": "rank4",
                },
                tune_group=f"cpy_{src_dt}_to_{dst_dt}_rank4",
                candidates=pw_cands,
                bench_fn=make_pw_bench([src_dt], [], dst_dt, 4, [("tensor", 0)], 262144),
            ))

    # 6. UNARY: silu, sigmoid, softplus, gelu (tanh), gelu_erf (none), relu
    unary_entries = [
        ("SILU", "flag_gems.ops.silu", "silu_forward", [], []),
        ("SIGMOID", "flag_gems.ops.sigmoid", "sigmoid_forward", [], []),
        ("SOFTPLUS", "flag_gems.ops.softplus", "softplus_forward", [("fp32", 1.0), ("fp32", 20.0)], ["const_f32_1", "const_f32_20"]),
        ("GELU", "flag_gems.ops.gelu", "gelu_tanh", [], []),
        ("GELU_ERF", "flag_gems.ops.gelu", "gelu_none", [], []),
        ("RELU", "flag_gems.ops.relu", "relu_forward", [], []),
    ]
    for uop_name, mod_name, attr_name, vspecs, vroles in unary_entries:
        in_seq = [("tensor", 0)] + [("scalar", i) for i in range(len(vspecs))]
        sig_u, roles_u = build_pointwise_sig_and_roles(
            in_dtypes=["f32"], val_specs=vspecs, out_dtype="f32", ndim=4,
            input_sequence=in_seq, in_roles=["src0"], val_roles=vroles,
        )
        specs.append(KernelSpec(
            base_id=f"unary_{uop_name.lower()}_f32_rank4",
            op="UNARY",
            kernel_source=f"{mod_name}::{attr_name}",
            loader=(lambda mn=mod_name, an=attr_name: instantiate_pointwise_jit(getattr(importlib.import_module(mn), an), 4)),
            signature_builder=(lambda _c, s=sig_u: dict(s)),
            constexpr_builder=(lambda c: dict(c.constexprs)),
            role_map=roles_u,
            grid_mode="tiles_1d",
            contract={
                "dtype_dst": "f32", "dtype_src": ["f32"],
                "contiguous": False, "same_shape": True, "max_ne": 2147483647,
                "unary_op": uop_name, "variant": "rank4",
            },
            tune_group=f"unary_{uop_name.lower()}_f32_rank4",
            candidates=pw_cands,
            bench_fn=make_pw_bench(["f32"], vspecs, "f32", 4, in_seq, 262144),
        ))

    # 7. RMS_NORM: flag_gems.ops._fused_rms_norm::_fused_rms_norm_kernel_no_weight
    rms_buckets = [
        (128, 1, 128), (256, 129, 256), (512, 257, 512), (1024, 513, 1024),
        (2048, 1025, 2048), (4096, 2049, 4096), (8192, 4097, 8192),
    ]
    for bs, min_k, max_k in rms_buckets:
        cands = [
            TuneCandidate(f"bs{bs}_w2", {"BLOCK_SIZE": bs}, 2, 1, 1, bs, 1, bs),
            TuneCandidate(f"bs{bs}_w4", {"BLOCK_SIZE": bs}, 4, 1, 1, bs, 1, bs),
            TuneCandidate(f"bs{bs}_w8", {"BLOCK_SIZE": bs}, 8, 1, 1, bs, 1, bs),
        ]

        def _make_rms_bench(n_cols=bs):
            def _bench(compiled, cand):
                import torch
                rows = 512
                x = torch.randn((rows, n_cols), dtype=torch.float32, device="cuda")
                y = torch.empty_like(x)
                inv = torch.empty((rows,), dtype=torch.float32, device="cuda")
                return float(do_bench_ns(lambda: compiled[(rows, 1, 1)](y, inv, x, n_cols, 1, n_cols, 1, n_cols, 1e-6)))
            return _bench

        specs.append(KernelSpec(
            base_id=f"rms_norm_f32_bs{bs}",
            op="RMS_NORM",
            kernel_source="flag_gems.ops._fused_rms_norm::_fused_rms_norm_kernel_no_weight",
            loader=lambda: unwrap_jit(importlib.import_module("flag_gems.ops._fused_rms_norm")._fused_rms_norm_kernel_no_weight),
            signature_builder=lambda _c: {
                "out_ptr": "*fp32", "INV_RMS": "*fp32", "in_ptr": "*fp32",
                "y_stride_r": "i64", "y_stride_c": "i64",
                "x_stride_r": "i64", "x_stride_c": "i64",
                "N": "i64", "eps": "fp32",
            },
            constexpr_builder=lambda c: dict(c.constexprs),
            role_map={
                "out_ptr": ("dst", ("ptr",)),
                "INV_RMS": ("inv_rms_ptr", ("ptr",)),
                "in_ptr": ("src0", ("ptr",)),
                "y_stride_r": ("dst_s1", ("i64", "i32")),
                "y_stride_c": ("dst_s0", ("i64", "i32")),
                "x_stride_r": ("src0_s1", ("i64", "i32")),
                "x_stride_c": ("src0_s0", ("i64", "i32")),
                "N": ("ne0", ("i64", "i32")),
                "eps": ("op_param_f32_0", ("f32",)),
            },
            grid_mode="rows_1d",
            contract={
                "dtype_dst": "f32", "dtype_src": ["f32"],
                "contiguous": False, "same_shape": True, "max_ne": 2147483647,
                "shape_bucket": {"min_k": min_k, "max_k": max_k},
            },
            tune_group=f"rms_norm_f32_bs{bs}",
            candidates=cands,
            bench_fn=_make_rms_bench(),
        ))

    # 8. NORM (LayerNorm): flag_gems.ops.layernorm::layer_norm_persistent_kernel (weight=None, bias=None)
    for bs, min_k, max_k in rms_buckets:
        cands = layernorm_candidates(bs)

        def _make_ln_bench(n_cols=bs):
            def _bench(compiled, cand):
                import torch
                rows = 512
                x = torch.randn((rows, n_cols), dtype=torch.float32, device="cuda")
                y = torch.empty_like(x)
                mean = torch.empty((rows,), dtype=torch.float32, device="cuda")
                rstd = torch.empty((rows,), dtype=torch.float32, device="cuda")
                return float(do_bench_ns(lambda: compiled[(rows, 1, 1)](x, y, mean, rstd, rows, n_cols, 1e-5)))
            return _bench

        specs.append(KernelSpec(
            base_id=f"norm_f32_bs{bs}",
            op="NORM",
            kernel_source="flag_gems.ops.layernorm::layer_norm_persistent_kernel",
            loader=lambda: unwrap_jit(importlib.import_module("flag_gems.ops.layernorm").layer_norm_persistent_kernel),
            signature_builder=lambda _c: {
                "in_ptr": "*fp32", "out_ptr": "*fp32",
                "out_mean_ptr": "*fp32", "out_rstd_ptr": "*fp32",
                "M": "i64", "N": "i64", "eps": "fp32",
            },
            constexpr_builder=lambda c: {**c.constexprs, "weight_ptr": None, "bias_ptr": None},
            role_map={
                "in_ptr": ("src0", ("ptr",)),
                "out_ptr": ("dst", ("ptr",)),
                "out_mean_ptr": ("ln_mean_ptr", ("ptr",)),
                "out_rstd_ptr": ("ln_rstd_ptr", ("ptr",)),
                "M": ("nrows", ("i64", "i32")),
                "N": ("ne0", ("i64", "i32")),
                "eps": ("op_param_f32_0", ("f32",)),
            },
            grid_mode="rows_1d",
            contract={
                "dtype_dst": "f32", "dtype_src": ["f32"],
                "contiguous": True, "same_shape": True, "max_ne": 2147483647,
                "shape_bucket": {"min_k": min_k, "max_k": max_k},
            },
            tune_group=f"norm_f32_bs{bs}",
            candidates=cands,
            bench_fn=_make_ln_bench(),
        ))

    # 9. GLU (SWIGLU): split via silu_and_mul_kernel (fused in 5.4.0, fallback to deprecated on master) + single via fused/swiglu.py
    sam_mod = "flag_gems.fused.silu_and_mul"
    if fg_loaded:
        resolved_sam = resolve_module_attr(
            ("flag_gems.fused.silu_and_mul", "flag_gems.deprecated.silu_and_mul"),
            "silu_and_mul_kernel",
        )
        if resolved_sam is not None:
            sam_mod = resolved_sam[0]
    sig_sam, roles_sam = build_pointwise_sig_and_roles(
        in_dtypes=["f32", "f32"], val_specs=[], out_dtype="f32", ndim=4,
        input_sequence=[("tensor", 0), ("tensor", 1)], in_roles=["src0", "src1"], val_roles=[],
    )
    specs.append(KernelSpec(
        base_id="swiglu_f32_split_rank4",
        op="GLU",
        kernel_source=f"{sam_mod}::silu_and_mul_kernel",
        loader=(lambda m=sam_mod: instantiate_pointwise_jit(importlib.import_module(m).silu_and_mul_kernel, 4)),
        signature_builder=(lambda _c, s=sig_sam: dict(s)),
        constexpr_builder=(lambda c: dict(c.constexprs)),
        role_map=roles_sam,
        grid_mode="tiles_1d",
        contract={
            "dtype_dst": "f32", "dtype_src": ["f32", "f32"],
            "contiguous": False, "same_shape": True, "max_ne": 2147483647,
            "glu_op": "SWIGLU", "variant": "split",
        },
        tune_group="swiglu_f32_split_rank4",
        candidates=pw_cands,
        bench_fn=make_pw_bench(["f32", "f32"], [], "f32", 4, [("tensor", 0), ("tensor", 1)], 262144),
    ))

    swiglu_cands = [
        TuneCandidate("bm16_bh128_w4", {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_H": 128}, 4, 1, 16, 128, 1, 128),
        TuneCandidate("bm32_bh128_w4", {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_H": 128}, 4, 1, 32, 128, 1, 128),
        TuneCandidate("bm16_bh256_w4", {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_H": 256}, 4, 1, 16, 256, 1, 256),
        TuneCandidate("bm32_bh256_w8", {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_H": 256}, 8, 1, 32, 256, 1, 256),
    ]

    def _swiglu_bench(compiled, cand):
        import torch
        M, H = 128, 3072
        x = torch.randn((M, 2 * H), dtype=torch.float32, device="cuda")
        y = torch.empty((M, H), dtype=torch.float32, device="cuda")
        gx = (M + cand.tile_m - 1) // cand.tile_m
        gy = (H + cand.tile_n - 1) // cand.tile_n
        return float(do_bench_ns(lambda: compiled[(gx, gy, 1)](x, y, M, H, 2 * H, 1, H, 1)))

    specs.append(KernelSpec(
        base_id="swiglu_f32_single",
        op="GLU",
        kernel_source="flag_gems.fused.swiglu::swiglu_kernel",
        loader=lambda: unwrap_jit(importlib.import_module("flag_gems.fused.swiglu").swiglu_kernel),
        signature_builder=lambda _c: {
            "input_ptr": "*fp32", "output_ptr": "*fp32",
            "M": "i64", "H": "i64",
            "stride_in_m": "i64", "stride_in_h": "i64",
            "stride_out_m": "i64", "stride_out_h": "i64",
        },
        constexpr_builder=lambda c: dict(c.constexprs),
        role_map={
            "input_ptr": ("src0", ("ptr",)),
            "output_ptr": ("dst", ("ptr",)),
            "M": ("nrows", ("i64", "i32")),
            "H": ("ne0", ("i64", "i32")),
            "stride_in_m": ("src0_s1", ("i64", "i32")),
            "stride_in_h": ("src0_s0", ("i64", "i32")),
            "stride_out_m": ("dst_s1", ("i64", "i32")),
            "stride_out_h": ("dst_s0", ("i64", "i32")),
        },
        grid_mode="swiglu_2d",
        contract={
            "dtype_dst": "f32", "dtype_src": ["f32"],
            "contiguous": False, "same_shape": False, "max_ne": 2147483647,
            "glu_op": "SWIGLU", "variant": "single",
        },
        tune_group="swiglu_f32_single",
        candidates=swiglu_cands,
        bench_fn=_swiglu_bench,
    ))

    # 10. SOFT_MAX: flag_gems.ops.softmax::softmax_kernel_inner (one-tile for <=4096 + multi-tile loop for arbitrary N)
    softmax_specs = [
        ("sm_t128", 128, True, 1, 128),
        ("sm_t512", 512, True, 129, 512),
        ("sm_t2048", 2048, True, 513, 2048),
        ("sm_t4096", 4096, True, 2049, 4096),
        ("sm_loop", 1024, False, 4097, 2147483647),
    ]
    for tag, tile_n, one_tile, min_k, max_k in softmax_specs:
        cands = [
            TuneCandidate(f"tn{tile_n}_w4", {"TILE_N": tile_n, "ONE_TILE_PER_CTA": one_tile}, 4, 1, 1, tile_n, 1, tile_n),
            TuneCandidate(f"tn{tile_n}_w8", {"TILE_N": tile_n, "ONE_TILE_PER_CTA": one_tile}, 8, 1, 1, tile_n, 1, tile_n),
        ]

        def _make_sm_bench(n_cols=(tile_n if one_tile else 8192)):
            def _bench(compiled, cand):
                import torch
                rows = 256
                x = torch.randn((rows, n_cols), dtype=torch.float32, device="cuda")
                y = torch.empty_like(x)
                return float(do_bench_ns(lambda: compiled[(rows, 1, 1)](y, x, rows, n_cols)))
            return _bench

        specs.append(KernelSpec(
            base_id=f"soft_max_f32_{tag}",
            op="SOFT_MAX",
            kernel_source="flag_gems.ops.softmax::softmax_kernel_inner",
            loader=lambda: unwrap_jit(importlib.import_module("flag_gems.ops.softmax").softmax_kernel_inner),
            signature_builder=lambda _c: {
                "output_ptr": "*fp32", "input_ptr": "*fp32", "M": "i64", "N": "i64",
            },
            constexpr_builder=lambda c: dict(c.constexprs),
            role_map={
                "output_ptr": ("dst", ("ptr",)),
                "input_ptr": ("src0", ("ptr",)),
                "M": ("nrows", ("i64", "i32")),
                "N": ("ne0", ("i64", "i32")),
            },
            grid_mode="rows_1d",
            contract={
                "dtype_dst": "f32", "dtype_src": ["f32"],
                "contiguous": True, "same_shape": True, "max_ne": 2147483647,
                "variant": "one_tile" if one_tile else "loop",
                "shape_bucket": {"min_k": min_k, "max_k": max_k},
            },
            tune_group=f"soft_max_f32_{tag}",
            candidates=cands,
            bench_fn=_make_sm_bench(),
        ))

    # 11. MUL_MAT (2D prefill): flag_gems.runtime.backend._iluvatar.ops.linear::linear_kernel
    lin_cands = linear_candidates()
    linear_dtype_modes = [
        # (in_w_dt, out_dt, even_k)
        ("f32", "f32", True),
        ("f32", "f32", False),
        ("f16", "f32", True),   # Zero output cast on Qwen3-0.6B-F16 (K=1024/2048/3072)
        ("f16", "f16", False),  # General fallback when K % BLOCK_K != 0
        ("bf16", "f32", True),
        ("bf16", "bf16", False),
    ]
    for in_dt, out_dt, even_k in linear_dtype_modes:
        buckets = LINEAR_BUCKETS if (even_k and in_dt in ("f32", "f16")) else [
            {"name": "all", "shape_bucket": {"min_m": 2}, "bench_shapes": [(64, 1024, 1024 if even_k else 777)]}
        ]
        for b in buckets:
            def _make_lin_bench(idt=in_dt, odt=out_dt, shapes=b["bench_shapes"]):
                def _bench(compiled, cand):
                    import torch
                    total_ns = 0
                    for M, N, K in shapes:
                        x = torch.randn((M, K), dtype=torch_dt(idt), device="cuda")
                        w = torch.randn((N, K), dtype=torch_dt(idt), device="cuda")
                        y = torch.empty((M, N), dtype=torch_dt(odt), device="cuda")
                        gx = ((M + cand.tile_m - 1) // cand.tile_m) * ((N + cand.tile_n - 1) // cand.tile_n)
                        total_ns += do_bench_ns(
                            lambda: compiled[(gx, 1, 1)](x, w, w, y, M, N, K, K, 1, K, 1, N, 1, 0)
                        )
                    return float(total_ns // max(1, len(shapes)))
                return _bench

            ev_tag = "evenk" if even_k else "genk"
            specs.append(KernelSpec(
                base_id=f"linear_{in_dt}_out_{out_dt}_{ev_tag}_{b['name']}",
                op="MUL_MAT",
                kernel_source="flag_gems.runtime.backend._iluvatar.ops.linear::linear_kernel",
                loader=lambda: unwrap_jit(importlib.import_module("flag_gems.runtime.backend._iluvatar.ops.linear").linear_kernel),
                signature_builder=(lambda _c, idt=in_dt, odt=out_dt: {
                    "input_ptr": GGML_TO_TRITON_PTR[idt],
                    "weight_ptr": GGML_TO_TRITON_PTR[idt],
                    "bias_ptr": GGML_TO_TRITON_PTR[idt],
                    "output_ptr": GGML_TO_TRITON_PTR[odt],
                    "M": "i32", "N": "i32", "K": "i32",
                    "stride_im": "i64", "stride_ik": "i64",
                    "stride_wn": "i64", "stride_wk": "i64",
                    "stride_om": "i64", "stride_on": "i64",
                    "stride_bn": "i64",
                }),
                constexpr_builder=(lambda c, ek=even_k: {
                    **c.constexprs, "BIAS": False, "GROUP_M": 8, "SPLIT_K": 1, "EVEN_K": ek,
                }),
                role_map={
                    "input_ptr": ("src1", ("ptr",)),
                    "weight_ptr": ("src0", ("ptr",)),
                    "bias_ptr": ("src0", ("ptr",)),
                    "output_ptr": ("dst", ("ptr",)),
                    "M": ("mm_m", ("i32", "i64")),
                    "N": ("mm_n", ("i32", "i64")),
                    "K": ("mm_k", ("i32", "i64")),
                    "stride_im": ("src1_s1", ("i64", "i32")),
                    "stride_ik": ("src1_s0", ("i64", "i32")),
                    "stride_wn": ("src0_s1", ("i64", "i32")),
                    "stride_wk": ("src0_s0", ("i64", "i32")),
                    "stride_om": ("dst_s1", ("i64", "i32")),
                    "stride_on": ("dst_s0", ("i64", "i32")),
                    "stride_bn": ("const_i64_0", ("i64", "i32")),
                },
                grid_mode="linear_2d",
                contract={
                    "dtype_dst": out_dt, "dtype_src": [in_dt, in_dt],
                    "contiguous": False, "same_shape": False, "max_ne": 2147483647,
                    "even_k": 1 if even_k else 0, "variant": "linear",
                    "shape_bucket": b["shape_bucket"],
                },
                tune_group=f"linear_{in_dt}_out_{out_dt}_{ev_tag}_{b['name']}",
                candidates=lin_cands,
                bench_fn=_make_lin_bench(),
                optional_dropped_params=("bias_ptr", "stride_bn"),
            ))

    # 12. MUL_MAT (1D decode GEMV, N_x == 1): flag_gems.ops.mv::mv_kernel
    mv_cands = mv_candidates()
    for w_dt in ("f32", "f16", "bf16"):
        for b in MV_BUCKETS:
            def _make_mv_bench(dt_s=w_dt, shapes=b["bench_shapes"]):
                def _bench(compiled, cand):
                    import torch
                    total_ns = 0
                    for N, K in shapes:
                        w = torch.randn((N, K), dtype=torch_dt(dt_s), device="cuda")
                        x = torch.randn((K,), dtype=torch.float32, device="cuda")
                        y = torch.empty((N,), dtype=torch.float32, device="cuda")
                        gx = (N + cand.tile_n - 1) // cand.tile_n
                        total_ns += do_bench_ns(lambda: compiled[(gx, 1, 1)](w, x, y, N, K, K, 1, 1, 1))
                    return float(total_ns // max(1, len(shapes)))
                return _bench

            specs.append(KernelSpec(
                base_id=f"mv_{w_dt}_f32_{b['name']}",
                op="MUL_MAT",
                kernel_source="flag_gems.ops.mv::mv_kernel",
                loader=lambda: unwrap_jit(importlib.import_module("flag_gems.ops.mv").mv_kernel),
                signature_builder=(lambda _c, dt_s=w_dt: {
                    "A": GGML_TO_TRITON_PTR[dt_s],
                    "B": "*fp32",
                    "C": "*fp32",
                    "N": "i64", "M": "i64",
                    "stride_an": "i64", "stride_am": "i64",
                    "stride_bm": "i64", "stride_cn": "i64",
                }),
                constexpr_builder=lambda c: dict(c.constexprs),
                role_map={
                    "A": ("src0", ("ptr",)),
                    "B": ("src1", ("ptr",)),
                    "C": ("dst", ("ptr",)),
                    "N": ("mm_n", ("i64", "i32")),
                    "M": ("mm_k", ("i64", "i32")),
                    "stride_an": ("src0_s1", ("i64", "i32")),
                    "stride_am": ("src0_s0", ("i64", "i32")),
                    "stride_bm": ("src1_s0", ("i64", "i32")),
                    "stride_cn": ("dst_s0", ("i64", "i32")),
                },
                grid_mode="mv_1d",
                contract={
                    "dtype_dst": "f32", "dtype_src": [w_dt, "f32"],
                    "contiguous": False, "same_shape": False, "max_ne": 2147483647,
                    "variant": "mv",
                    "shape_bucket": b["shape_bucket"],
                },
                tune_group=f"mv_{w_dt}_f32_{b['name']}",
                candidates=mv_cands,
                bench_fn=_make_mv_bench(),
            ))

    # 13. MUL_MAT (batched 3D): flag_gems.ops.bmm::bmm_kernel
    bmm_cands = bmm_candidates()
    for in_dt in ("f32", "f16", "bf16"):
        for b in BMM_BUCKETS:
            def _make_bmm_bench(dt_s=in_dt, shapes=b["bench_shapes"]):
                def _bench(compiled, cand):
                    import torch
                    total_ns = 0
                    for B, M, N, K in shapes:
                        a = torch.randn((B, M, K), dtype=torch_dt(dt_s), device="cuda")
                        w = torch.randn((B, N, K), dtype=torch_dt(dt_s), device="cuda")
                        o = torch.empty((B, M, N), dtype=torch.float32, device="cuda")
                        gx = (M + cand.tile_m - 1) // cand.tile_m
                        gy = (N + cand.tile_n - 1) // cand.tile_n
                        total_ns += do_bench_ns(
                            lambda: compiled[(gx, gy, B)](a, w, o, M, N, K, M * K, K, 1, N * K, 1, K, M * N, N, 1)
                        )
                    return float(total_ns // max(1, len(shapes)))
                return _bench

            specs.append(KernelSpec(
                base_id=f"bmm_{in_dt}_out_f32_{b['name']}",
                op="MUL_MAT",
                kernel_source="flag_gems.ops.bmm::bmm_kernel",
                loader=lambda: unwrap_jit(importlib.import_module("flag_gems.ops.bmm").bmm_kernel),
                signature_builder=(lambda _c, dt_s=in_dt: {
                    "A": GGML_TO_TRITON_PTR[dt_s],
                    "B": GGML_TO_TRITON_PTR[dt_s],
                    "O": "*fp32",
                    "M": "i32", "N": "i32", "K": "i32",
                    "stride_ab": "i64", "stride_am": "i64", "stride_ak": "i64",
                    "stride_bb": "i64", "stride_bk": "i64", "stride_bn": "i64",
                    "stride_ob": "i64", "stride_om": "i64", "stride_on": "i64",
                }),
                constexpr_builder=lambda c: {
                    **c.constexprs,
                    "DIVISIBLE_M": False, "DIVISIBLE_N": False, "DIVISIBLE_K": False, "IS_FP64": False,
                },
                role_map={
                    "A": ("src1", ("ptr",)),
                    "B": ("src0", ("ptr",)),
                    "O": ("dst", ("ptr",)),
                    "M": ("mm_m", ("i32", "i64")),
                    "N": ("mm_n", ("i32", "i64")),
                    "K": ("mm_k", ("i32", "i64")),
                    "stride_ab": ("src1_s2", ("i64", "i32")),
                    "stride_am": ("src1_s1", ("i64", "i32")),
                    "stride_ak": ("src1_s0", ("i64", "i32")),
                    "stride_bb": ("src0_s2", ("i64", "i32")),
                    "stride_bk": ("src0_s0", ("i64", "i32")),
                    "stride_bn": ("src0_s1", ("i64", "i32")),
                    "stride_ob": ("dst_s2", ("i64", "i32")),
                    "stride_om": ("dst_s1", ("i64", "i32")),
                    "stride_on": ("dst_s0", ("i64", "i32")),
                },
                grid_mode="bmm_3d",
                contract={
                    "dtype_dst": "f32", "dtype_src": [in_dt, in_dt],
                    "contiguous": False, "same_shape": False, "max_ne": 2147483647,
                    "variant": "bmm",
                    "shape_bucket": b["shape_bucket"],
                },
                tune_group=f"bmm_{in_dt}_out_f32_{b['name']}",
                candidates=bmm_cands,
                bench_fn=_make_bmm_bench(),
            ))

    # 14. FLASH_ATTN_EXT:
    #   - FlagGems master: _iluvatar/ops/attention.py::_attn_fwd_prefill (+ _attn_decode_splitk / _reduce)
    #   - FlagGems 5.4.0 (CoreX 4.5.0 pinned): flag_gems.ops.attention::_attn_fwd (grid_mode=attn_fwd_2d, variant=prefill_log2e)
    has_iluv_attn = (not fg_loaded) or has_module_attr(
        "flag_gems.runtime.backend._iluvatar.ops.attention", "_attn_fwd_prefill"
    )
    prefill_cands_all = attn_prefill_candidates()
    for kv_dt in ("f16", "bf16", "f32"):
        for head_dim in (64, 128, 256):
            prefill_cands = [c for c in prefill_cands_all if c.tile_n <= head_dim] or prefill_cands_all[:1]
            for group_head in (1, 2, 4, 8):
                for has_mask in (False, True):
                    # Mask dtype matches f16 (ggml standard) or f32 when masked.
                    mask_dts = ("f16", "f32") if has_mask else (kv_dt,)
                    for m_dt in mask_dts:
                        if kv_dt == "bf16" and (head_dim == 256 or m_dt == "f32"):
                            continue
                        if kv_dt == "f32" and (head_dim == 256 or group_head == 8):
                            continue
                        buckets = ATTN_KV_BUCKETS if (kv_dt == "f16" and head_dim == 128 and group_head == 2) else [
                            {"name": "all", "shape_bucket": {}, "bench_q": 64, "bench_kv": 256}
                        ]
                        for b in buckets:
                            def _make_ap_bench(kdt=kv_dt, mdt=m_dt, hd=head_dim, gh=group_head, hm=has_mask,
                                               bq=b["bench_q"], bkv=b["bench_kv"], use_iluv=has_iluv_attn):
                                def _bench(compiled, cand):
                                    import torch
                                    hq = 16 if gh <= 16 else gh
                                    hkv = hq // gh
                                    q = torch.randn((1, hq, bq, hd), dtype=torch_dt(kdt), device="cuda")
                                    k = torch.randn((1, hkv, bkv, hd), dtype=torch_dt(kdt), device="cuda")
                                    v = torch.randn((1, hkv, bkv, hd), dtype=torch_dt(kdt), device="cuda")
                                    mask_t = torch.zeros((1, 1, bq, bkv), dtype=torch_dt(mdt), device="cuda")
                                    m_buf = torch.empty((1, hq, bq), dtype=torch.float32, device="cuda")
                                    out = torch.empty((1, bq, hq, hd), dtype=torch.float32, device="cuda")
                                    tiles_q = (bq + cand.tile_m - 1) // cand.tile_m
                                    grid = (hq, tiles_q, 1) if use_iluv else (tiles_q, hq, 1)
                                    sm = 1.0 / math.sqrt(hd)
                                    return float(do_bench_ns(lambda: compiled[grid](
                                        q, k, v, mask_t, sm, m_buf, out,
                                        hq * bq * hd, bq * hd, hd, 1,
                                        hkv * bkv * hd, bkv * hd, hd, 1,
                                        hkv * bkv * hd, bkv * hd, hd, 1,
                                        0, 0, bkv, 1,
                                        bq * hq * hd, hd, hq * hd, 1,
                                        1, hq, hkv, bq, bkv,
                                    )))
                                return _bench

                            m_tag = f"m{m_dt}" if has_mask else "nomask"
                            dtype_src = [kv_dt, kv_dt, kv_dt, m_dt] if has_mask else [kv_dt, kv_dt, kv_dt]
                            if has_iluv_attn:
                                attn_src = "flag_gems.runtime.backend._iluvatar.ops.attention::_attn_fwd_prefill"
                                attn_loader = lambda: unwrap_jit(importlib.import_module("flag_gems.runtime.backend._iluvatar.ops.attention")._attn_fwd_prefill)
                                attn_ce = (lambda c, hd=head_dim, gh=group_head, hm=has_mask: {
                                    **c.constexprs,
                                    "GROUP_HEAD": gh, "HEAD_DIM": hd, "HEAD_DIM_ACTUAL": hd,
                                    "STAGE": 1, "HAS_ATTN_MASK": hm, "ALLOW_TF32": False,
                                })
                                attn_grid = "attn_prefill_2d"
                                attn_variant = "prefill"
                            else:
                                attn_src = "flag_gems.ops.attention::_attn_fwd"
                                attn_loader = lambda: unwrap_jit(importlib.import_module("flag_gems.ops.attention")._attn_fwd)
                                attn_ce = (lambda c, hd=head_dim, gh=group_head, hm=has_mask: {
                                    **c.constexprs,
                                    "GROUP_HEAD": gh, "HEAD_DIM": hd, "HEAD_DIM_ACTUAL": hd,
                                    "STAGE": 1, "HAS_ATTN_MASK": hm, "PRE_LOAD_V": 0,
                                })
                                attn_grid = "attn_fwd_2d"
                                attn_variant = "prefill_log2e"

                            specs.append(KernelSpec(
                                base_id=f"attn_prefill_{kv_dt}_d{head_dim}_g{group_head}_{m_tag}_{b['name']}",
                                op="FLASH_ATTN_EXT",
                                kernel_source=attn_src,
                                loader=attn_loader,
                                signature_builder=(lambda _c, kdt=kv_dt, mdt=m_dt: {
                                    "Q": GGML_TO_TRITON_PTR[kdt],
                                    "K": GGML_TO_TRITON_PTR[kdt],
                                    "V": GGML_TO_TRITON_PTR[kdt],
                                    "attn_mask": GGML_TO_TRITON_PTR[mdt],
                                    "sm_scale": "fp32",
                                    "M": "*fp32",
                                    "Out": "*fp32",
                                    "stride_q_batch": "i64", "stride_q_head": "i64", "stride_q_seqlen": "i64", "stride_q_headsize": "i64",
                                    "stride_k_batch": "i64", "stride_k_head": "i64", "stride_k_seqlen": "i64", "stride_k_headsize": "i64",
                                    "stride_v_batch": "i64", "stride_v_head": "i64", "stride_v_seqlen": "i64", "stride_v_headsize": "i64",
                                    "stride_attn_mask_batch": "i64", "stride_attn_mask_head": "i64",
                                    "stride_attn_mask_q_seqlen": "i64", "stride_attn_mask_kv_seqlen": "i64",
                                    "stride_o_batch": "i64", "stride_o_head": "i64", "stride_o_seqlen": "i64", "stride_o_headsize": "i64",
                                    "Z": "i32", "q_head_num": "i32", "kv_head_num": "i32",
                                    "Q_CTX": "i32", "KV_CTX": "i32",
                                }),
                                constexpr_builder=attn_ce,
                                role_map={
                                    "Q": ("src0", ("ptr",)), "K": ("src1", ("ptr",)), "V": ("src2", ("ptr",)),
                                    "attn_mask": ("src3", ("ptr",)), "sm_scale": ("attn_sm_scale", ("f32",)),
                                    "M": ("attn_m_ptr", ("ptr",)), "Out": ("dst", ("ptr",)),
                                    "stride_q_batch": ("src0_s3", ("i64", "i32")), "stride_q_head": ("src0_s2", ("i64", "i32")),
                                    "stride_q_seqlen": ("src0_s1", ("i64", "i32")), "stride_q_headsize": ("src0_s0", ("i64", "i32")),
                                    "stride_k_batch": ("src1_s3", ("i64", "i32")), "stride_k_head": ("src1_s2", ("i64", "i32")),
                                    "stride_k_seqlen": ("src1_s1", ("i64", "i32")), "stride_k_headsize": ("src1_s0", ("i64", "i32")),
                                    "stride_v_batch": ("src2_s3", ("i64", "i32")), "stride_v_head": ("src2_s2", ("i64", "i32")),
                                    "stride_v_seqlen": ("src2_s1", ("i64", "i32")), "stride_v_headsize": ("src2_s0", ("i64", "i32")),
                                    "stride_attn_mask_batch": ("src3_s3", ("i64", "i32")), "stride_attn_mask_head": ("src3_s2", ("i64", "i32")),
                                    "stride_attn_mask_q_seqlen": ("src3_s1", ("i64", "i32")), "stride_attn_mask_kv_seqlen": ("src3_s0", ("i64", "i32")),
                                    "stride_o_batch": ("dst_s3", ("i64", "i32")), "stride_o_head": ("dst_s1", ("i64", "i32")),
                                    "stride_o_seqlen": ("dst_s2", ("i64", "i32")), "stride_o_headsize": ("dst_s0", ("i64", "i32")),
                                    "Z": ("attn_z", ("i32", "i64")), "q_head_num": ("attn_q_heads", ("i32", "i64")),
                                    "kv_head_num": ("attn_kv_heads", ("i32", "i64")),
                                    "Q_CTX": ("attn_q_ctx", ("i32", "i64")), "KV_CTX": ("attn_kv_ctx", ("i32", "i64")),
                                },
                                grid_mode=attn_grid,
                                contract={
                                    "dtype_dst": "f32", "dtype_src": dtype_src,
                                    "contiguous": False, "same_shape": False, "max_ne": 2147483647,
                                    "head_dim": head_dim, "group_head": group_head,
                                    "has_mask": 1 if has_mask else 0, "variant": attn_variant,
                                    "shape_bucket": b["shape_bucket"],
                                },
                                tune_group=f"attn_prefill_{kv_dt}_d{head_dim}_g{group_head}_{m_tag}_{b['name']}",
                                candidates=prefill_cands,
                                bench_fn=_make_ap_bench(),
                                optional_dropped_params=(
                                    "attn_mask", "stride_attn_mask_batch", "stride_attn_mask_head",
                                    "stride_attn_mask_q_seqlen", "stride_attn_mask_kv_seqlen",
                                    "stride_v_batch", "stride_v_head", "Z", "kv_head_num",
                                ),
                            ))

    # 15. FLASH_ATTN_EXT (unmasked decode Q_CTX==1): _attn_decode_splitk + _attn_decode_reduce (when present in _iluvatar)
    if (not fg_loaded) or has_module_attr("flag_gems.runtime.backend._iluvatar.ops.attention", "_attn_decode_splitk"):
        dec_cands = attn_decode_candidates()
        for kv_dt in ("f16", "bf16"):
            for head_dim in (64, 128, 256):
                for split_k in (1, 4, 8):
                    for group_head in (1, 2, 4, 8):
                        if kv_dt == "bf16" and head_dim == 256:
                            continue
                        def _make_dec_bench(kdt=kv_dt, hd=head_dim, gh=group_head, sk=split_k):
                            def _bench(compiled, cand):
                                import torch
                                hq = 16 if gh <= 16 else gh
                                hkv = hq // gh
                                kv = 1024
                                q = torch.randn((1, hq, 1, hd), dtype=torch.float32, device="cuda")
                                k = torch.randn((1, hkv, kv, hd), dtype=torch_dt(kdt), device="cuda")
                                v = torch.randn((1, hkv, kv, hd), dtype=torch_dt(kdt), device="cuda")
                                op = torch.empty((1, hq, sk, hd), dtype=torch.float32, device="cuda")
                                lp = torch.empty((1, hq, sk), dtype=torch.float32, device="cuda")
                                mp = torch.empty((1, hq, sk), dtype=torch.float32, device="cuda")
                                sm = 1.0 / math.sqrt(hd)
                                return float(do_bench_ns(lambda: compiled[(sk, hq, 1)](
                                    q, k, v, sm, op, lp, mp,
                                    hq * hd, hd, 1,
                                    hkv * kv * hd, kv * hd, hd, 1,
                                    hkv * kv * hd, kv * hd, hd, 1,
                                    hq * sk * hd, sk * hd, hd, 1,
                                    1, hq, hkv, kv,
                                )))
                            return _bench

                        specs.append(KernelSpec(
                            base_id=f"attn_decode_splitk_{kv_dt}_d{head_dim}_g{group_head}_sk{split_k}",
                            op="FLASH_ATTN_EXT",
                            kernel_source="flag_gems.runtime.backend._iluvatar.ops.attention::_attn_decode_splitk",
                            loader=lambda: unwrap_jit(importlib.import_module("flag_gems.runtime.backend._iluvatar.ops.attention")._attn_decode_splitk),
                            signature_builder=(lambda _c, kdt=kv_dt: {
                                "Q": "*fp32", "K": GGML_TO_TRITON_PTR[kdt], "V": GGML_TO_TRITON_PTR[kdt],
                                "sm_scale": "fp32",
                                "Out_partial": "*fp32", "L_partial": "*fp32", "M_partial": "*fp32",
                                "stride_q_batch": "i64", "stride_q_head": "i64", "stride_q_headsize": "i64",
                                "stride_k_batch": "i64", "stride_k_head": "i64", "stride_k_seqlen": "i64", "stride_k_headsize": "i64",
                                "stride_v_batch": "i64", "stride_v_head": "i64", "stride_v_seqlen": "i64", "stride_v_headsize": "i64",
                                "stride_op_batch": "i64", "stride_op_head": "i64", "stride_op_split": "i64", "stride_op_headsize": "i64",
                                "Z": "i32", "q_head_num": "i32", "kv_head_num": "i32", "KV_CTX": "i32",
                            }),
                            constexpr_builder=(lambda c, hd=head_dim, gh=group_head, sk=split_k: {
                                **c.constexprs, "GROUP_HEAD": gh, "SPLIT_K": sk,
                                "HEAD_DIM": hd, "HEAD_DIM_ACTUAL": hd, "ALLOW_TF32": False,
                            }),
                            role_map={
                                "Q": ("src0", ("ptr",)), "K": ("src1", ("ptr",)), "V": ("src2", ("ptr",)),
                                "sm_scale": ("attn_sm_scale", ("f32",)),
                                "Out_partial": ("attn_partial_out_ptr", ("ptr",)),
                                "L_partial": ("attn_partial_l_ptr", ("ptr",)),
                                "M_partial": ("attn_partial_m_ptr", ("ptr",)),
                                "stride_q_batch": ("src0_s3", ("i64", "i32")), "stride_q_head": ("src0_s2", ("i64", "i32")),
                                "stride_q_headsize": ("src0_s0", ("i64", "i32")),
                                "stride_k_batch": ("src1_s3", ("i64", "i32")), "stride_k_head": ("src1_s2", ("i64", "i32")),
                                "stride_k_seqlen": ("src1_s1", ("i64", "i32")), "stride_k_headsize": ("src1_s0", ("i64", "i32")),
                                "stride_v_batch": ("src2_s3", ("i64", "i32")), "stride_v_head": ("src2_s2", ("i64", "i32")),
                                "stride_v_seqlen": ("src2_s1", ("i64", "i32")), "stride_v_headsize": ("src2_s0", ("i64", "i32")),
                                "stride_op_batch": ("attn_op_sb", ("i64", "i32")), "stride_op_head": ("attn_op_sh", ("i64", "i32")),
                                "stride_op_split": ("attn_op_ss", ("i64", "i32")), "stride_op_headsize": ("attn_op_sd", ("i64", "i32")),
                                "Z": ("attn_z", ("i32", "i64")), "q_head_num": ("attn_q_heads", ("i32", "i64")),
                                "kv_head_num": ("attn_kv_heads", ("i32", "i64")), "KV_CTX": ("attn_kv_ctx", ("i32", "i64")),
                            },
                            grid_mode="attn_decode_2d",
                            contract={
                                "dtype_dst": "f32", "dtype_src": ["f32", kv_dt, kv_dt],
                                "contiguous": False, "same_shape": False, "max_ne": 2147483647,
                                "head_dim": head_dim, "group_head": group_head, "split_k": split_k,
                                "has_mask": 0, "variant": "decode_splitk",
                            },
                            tune_group=f"attn_decode_splitk_{kv_dt}_d{head_dim}_g{group_head}_sk{split_k}",
                            candidates=dec_cands,
                            bench_fn=_make_dec_bench(),
                            optional_dropped_params=("Z", "kv_head_num"),
                        ))

                    # Matching reduce kernel (dtype-independent: FP32 partials -> FP32 Out)
                    if kv_dt == "f16":
                        specs.append(KernelSpec(
                            base_id=f"attn_decode_reduce_d{head_dim}_sk{split_k}",
                            op="FLASH_ATTN_EXT",
                            kernel_source="flag_gems.runtime.backend._iluvatar.ops.attention::_attn_decode_reduce",
                            loader=lambda: unwrap_jit(importlib.import_module("flag_gems.runtime.backend._iluvatar.ops.attention")._attn_decode_reduce),
                            signature_builder=lambda _c: {
                                "Out_partial": "*fp32", "L_partial": "*fp32", "M_partial": "*fp32",
                                "Out": "*fp32", "M_out": "*fp32",
                                "stride_op_batch": "i64", "stride_op_head": "i64",
                                "stride_op_split": "i64", "stride_op_headsize": "i64",
                                "stride_o_batch": "i64", "stride_o_head": "i64",
                                "stride_o_seqlen": "i64", "stride_o_headsize": "i64",
                                "q_head_num": "i32",
                            },
                            constexpr_builder=(lambda _c, hd=head_dim, sk=split_k: {
                                "SPLIT_K": sk, "HEAD_DIM": hd, "HEAD_DIM_ACTUAL": hd,
                            }),
                            role_map={
                                "Out_partial": ("attn_partial_out_ptr", ("ptr",)),
                                "L_partial": ("attn_partial_l_ptr", ("ptr",)),
                                "M_partial": ("attn_partial_m_ptr", ("ptr",)),
                                "Out": ("dst", ("ptr",)),
                                "M_out": ("attn_m_ptr", ("ptr",)),
                                "stride_op_batch": ("attn_op_sb", ("i64", "i32")),
                                "stride_op_head": ("attn_op_sh", ("i64", "i32")),
                                "stride_op_split": ("attn_op_ss", ("i64", "i32")),
                                "stride_op_headsize": ("attn_op_sd", ("i64", "i32")),
                                "stride_o_batch": ("dst_s3", ("i64", "i32")),
                                "stride_o_head": ("dst_s1", ("i64", "i32")),
                                "stride_o_seqlen": ("dst_s2", ("i64", "i32")),
                                "stride_o_headsize": ("dst_s0", ("i64", "i32")),
                                "q_head_num": ("attn_q_heads", ("i32", "i64")),
                            },
                            grid_mode="attn_reduce_1d",
                            contract={
                                "dtype_dst": "f32", "dtype_src": ["f32"],
                                "contiguous": False, "same_shape": False, "max_ne": 2147483647,
                                "head_dim": head_dim, "split_k": split_k, "variant": "decode_reduce",
                            },
                            tune_group=f"attn_decode_reduce_d{head_dim}_sk{split_k}",
                            candidates=[TuneCandidate("w4_s1", {}, 4, 1, 1, head_dim, 1, head_dim)],
                            optional_dropped_params=("M_out", "stride_o_seqlen"),
                        ))

    # 16. GET_ROWS: flag_gems.ops.index::generate_index_kernel(2, 1, 1)
    idx_cands = index_2d_candidates()
    for dt in ("f32", "f16", "bf16"):
        for idx_dt in ("i32", "i64"):
            def _make_idx_bench(d=dt, idt=idx_dt):
                def _bench(compiled, cand):
                    import torch
                    V, N, M = 151936, 1024, 128
                    inp = torch.randn((V, N), dtype=torch_dt(d), device="cuda")
                    idx = torch.randint(0, V, (M,), dtype=torch_dt(idt), device="cuda")
                    out = torch.empty((M, N), dtype=torch_dt(d), device="cuda")
                    gx = (M + cand.tile_m - 1) // cand.tile_m
                    gy = (N + cand.tile_n - 1) // cand.tile_n
                    return float(do_bench_ns(lambda: compiled[(gx, gy, 1)](inp, idx, out, V, N, M, N, 1, 1, N, 1, M, N)))
                return _bench

            specs.append(KernelSpec(
                base_id=f"get_rows_{dt}_{idx_dt}",
                op="GET_ROWS",
                kernel_source="flag_gems.ops.index::generate_index_kernel(2,1,1)",
                loader=instantiate_index_2d_jit,
                signature_builder=(lambda _c, d=dt, idt=idx_dt: {
                    "input_ptr": GGML_TO_TRITON_PTR[d],
                    "indices0_ptr": GGML_TO_TRITON_PTR[idt],
                    "out_ptr": GGML_TO_TRITON_PTR[d],
                    "input_shape0": "i64", "input_shape1": "i64", "indices0_shape0": "i64",
                    "input_stride0": "i64", "input_stride1": "i64",
                    "indices0_stride0": "i64",
                    "out_stride0": "i64", "out_stride1": "i64",
                    "M": "i64", "N": "i64",
                }),
                constexpr_builder=lambda c: dict(c.constexprs),
                role_map={
                    "input_ptr": ("src0", ("ptr",)),
                    "indices0_ptr": ("src1", ("ptr",)),
                    "out_ptr": ("dst", ("ptr",)),
                    "input_shape0": ("src0_ne1", ("i64", "i32")),
                    "input_shape1": ("src0_ne0", ("i64", "i32")),
                    "indices0_shape0": ("src1_ne0", ("i64", "i32")),
                    "input_stride0": ("src0_s1", ("i64", "i32")),
                    "input_stride1": ("src0_s0", ("i64", "i32")),
                    "indices0_stride0": ("src1_s0", ("i64", "i32")),
                    "out_stride0": ("dst_s1", ("i64", "i32")),
                    "out_stride1": ("dst_s0", ("i64", "i32")),
                    "M": ("idx_len", ("i64", "i32")),
                    "N": ("idx_inner", ("i64", "i32")),
                },
                grid_mode="index_2d",
                contract={
                    "dtype_dst": dt, "dtype_src": [dt, idx_dt],
                    "contiguous": False, "same_shape": False, "max_ne": 2147483647,
                },
                tune_group=f"get_rows_{dt}_{idx_dt}",
                candidates=idx_cands,
                bench_fn=_make_idx_bench(),
            ))

    # 17. SET_ROWS:
    #   - FlagGems master: _iluvatar/ops/index_copy_::_index_copy_row_kernel
    #   - FlagGems 5.4.0 (CoreX 4.5.0 pinned): flag_gems.ops.index_put::generate_index_put_kernel(2, 1, 1)
    has_iluv_ic = (not fg_loaded) or has_module_attr(
        "flag_gems.runtime.backend._iluvatar.ops.index_copy_", "_index_copy_row_kernel"
    )
    if has_iluv_ic:
        set_rows_cands = [
            TuneCandidate("bt128_r2_w4", {"BLOCK_T": 128, "R": 2}, 4, 1, 2, 128, 1, 128),
            TuneCandidate("bt256_r1_w4", {"BLOCK_T": 256, "R": 1}, 4, 1, 1, 256, 1, 256),
            TuneCandidate("bt1024_r1_w8", {"BLOCK_T": 1024, "R": 1}, 8, 1, 1, 1024, 1, 1024),
        ]
        for dt in ("f32", "f16", "bf16"):
            for idx_dt in ("i64", "i32"):
                def _make_ic_bench(d=dt, idt=idx_dt):
                    def _bench(compiled, cand):
                        import torch
                        outer, dim_size, L, inner = 8, 4096, 16, 128
                        inp = torch.empty((outer, dim_size, inner), dtype=torch_dt(d), device="cuda")
                        src = torch.randn((outer, L, inner), dtype=torch_dt(d), device="cuda")
                        idx = torch.arange(L, dtype=torch_dt(idt), device="cuda")
                        gx = (inner + cand.tile_n - 1) // cand.tile_n
                        gy = (L + cand.tile_m - 1) // cand.tile_m
                        return float(do_bench_ns(lambda: compiled[(gx, gy, outer)](inp, src, idx, dim_size, L, inner)))
                    return _bench

                specs.append(KernelSpec(
                    base_id=f"set_rows_{dt}_{idx_dt}",
                    op="SET_ROWS",
                    kernel_source="flag_gems.runtime.backend._iluvatar.ops.index_copy_::_index_copy_row_kernel",
                    loader=lambda: unwrap_jit(importlib.import_module("flag_gems.runtime.backend._iluvatar.ops.index_copy_")._index_copy_row_kernel),
                    signature_builder=(lambda _c, d=dt, idt=idx_dt: {
                        "inp_ptr": GGML_TO_TRITON_PTR[d],
                        "src_ptr": GGML_TO_TRITON_PTR[d],
                        "index_ptr": GGML_TO_TRITON_PTR[idt],
                        "dim_size": "i64", "L": "i64", "inner": "i64",
                    }),
                    constexpr_builder=lambda c: dict(c.constexprs),
                    role_map={
                        "inp_ptr": ("dst", ("ptr",)),
                        "src_ptr": ("src0", ("ptr",)),
                        "index_ptr": ("src1", ("ptr",)),
                        "dim_size": ("idx_dim_size", ("i64", "i32")),
                        "L": ("idx_len", ("i64", "i32")),
                        "inner": ("idx_inner", ("i64", "i32")),
                    },
                    grid_mode="index_copy_3d",
                    contract={
                        "dtype_dst": dt, "dtype_src": [dt, idx_dt],
                        "contiguous": True, "same_shape": False, "max_ne": 2147483647, "variant": "index_copy",
                    },
                    tune_group=f"set_rows_{dt}_{idx_dt}",
                    candidates=set_rows_cands,
                    bench_fn=_make_ic_bench(),
                ))
    else:
        ip_cands = [
            TuneCandidate("b0_2_b1_256_w4", {"BLOCK_SIZE0": 2, "BLOCK_SIZE1": 256}, 4, 1, 2, 256, 1, 256),
            TuneCandidate("b0_4_b1_256_w4", {"BLOCK_SIZE0": 4, "BLOCK_SIZE1": 256}, 4, 1, 4, 256, 1, 256),
            TuneCandidate("b0_4_b1_1024_w4", {"BLOCK_SIZE0": 4, "BLOCK_SIZE1": 1024}, 4, 1, 4, 1024, 1, 1024),
        ]
        for dt in ("f32", "f16", "bf16"):
            for idx_dt in ("i64", "i32"):
                def _make_ip_bench(d=dt, idt=idx_dt):
                    def _bench(compiled, cand):
                        import torch
                        dim_size, L, inner = 4096, 64, 1024
                        inp = torch.empty((dim_size, inner), dtype=torch_dt(d), device="cuda")
                        vals = torch.randn((L, inner), dtype=torch_dt(d), device="cuda")
                        idx = torch.arange(L, dtype=torch_dt(idt), device="cuda")
                        gx = (L + cand.tile_m - 1) // cand.tile_m
                        gy = (inner + cand.tile_n - 1) // cand.tile_n
                        return float(do_bench_ns(lambda: compiled[(gx, gy, 1)](
                            inp, idx, vals, dim_size, inner, L, inner, 1, 1, inner, 1, L, inner
                        )))
                    return _bench

                specs.append(KernelSpec(
                    base_id=f"set_rows_{dt}_{idx_dt}",
                    op="SET_ROWS",
                    kernel_source="flag_gems.ops.index_put::generate_index_put_kernel(2,1,1)",
                    loader=instantiate_index_put_2d_jit,
                    signature_builder=(lambda _c, d=dt, idt=idx_dt: {
                        "input_ptr": GGML_TO_TRITON_PTR[d],
                        "indices0_ptr": GGML_TO_TRITON_PTR[idt],
                        "values_ptr": GGML_TO_TRITON_PTR[d],
                        "input_shape0": "i64", "input_shape1": "i64", "indices0_shape0": "i64",
                        "input_stride0": "i64", "input_stride1": "i64",
                        "indices0_stride0": "i64",
                        "values_stride0": "i64", "values_stride1": "i64",
                        "M": "i64", "N": "i64",
                    }),
                    constexpr_builder=lambda c: {**c.constexprs, "IS_ACCUMULATE": False},
                    role_map={
                        "input_ptr": ("dst", ("ptr",)),
                        "indices0_ptr": ("src1", ("ptr",)),
                        "values_ptr": ("src0", ("ptr",)),
                        "input_shape0": ("idx_dim_size", ("i64", "i32")),
                        "input_shape1": ("idx_inner", ("i64", "i32")),
                        "indices0_shape0": ("idx_len", ("i64", "i32")),
                        "input_stride0": ("dst_s1", ("i64", "i32")),
                        "input_stride1": ("dst_s0", ("i64", "i32")),
                        "indices0_stride0": ("src1_s0", ("i64", "i32")),
                        "values_stride0": ("src0_s1", ("i64", "i32")),
                        "values_stride1": ("src0_s0", ("i64", "i32")),
                        "M": ("idx_len", ("i64", "i32")),
                        "N": ("idx_inner", ("i64", "i32")),
                    },
                    grid_mode="index_2d",
                    contract={
                        "dtype_dst": dt, "dtype_src": [dt, idx_dt],
                        "contiguous": True, "same_shape": False, "max_ne": 2147483647, "variant": "index_put",
                    },
                    tune_group=f"set_rows_{dt}_{idx_dt}",
                    candidates=ip_cands,
                    bench_fn=_make_ip_bench(),
                ))

    # 18. CONCAT: _iluvatar/ops/concatenate.py::_cat_copy_kernel & _cat_general_kernel (when present in _iluvatar)
    if (not fg_loaded) or has_module_attr("flag_gems.runtime.backend._iluvatar.ops.concatenate", "_cat_copy_kernel"):
        for dt in ("f32", "f16", "bf16"):
            cat_copy_cands = [
                TuneCandidate("b512_w4", {"VEC": 1, "BLOCK": 512}, 4, 1, 1, 1, 1, 512),
                TuneCandidate("b1024_w4", {"VEC": 1, "BLOCK": 1024}, 4, 1, 1, 1, 1, 1024),
            ]
            specs.append(KernelSpec(
                base_id=f"concat_{dt}_copy",
                op="CONCAT",
                kernel_source="flag_gems.runtime.backend._iluvatar.ops.concatenate::_cat_copy_kernel",
                loader=lambda: unwrap_jit(importlib.import_module("flag_gems.runtime.backend._iluvatar.ops.concatenate")._cat_copy_kernel),
                signature_builder=(lambda _c, d=dt: {
                    "in_ptr": GGML_TO_TRITON_PTR[d], "out_ptr": GGML_TO_TRITON_PTR[d],
                    "L": "i64", "out_base": "i64", "out_row_stride": "i64",
                }),
                constexpr_builder=lambda c: dict(c.constexprs),
                role_map={
                    "in_ptr": ("src0", ("ptr",)),
                    "out_ptr": ("dst", ("ptr",)),
                    "L": ("cat_L", ("i64", "i32")),
                    "out_base": ("cat_out_base", ("i64", "i32")),
                    "out_row_stride": ("cat_out_row_stride", ("i64", "i32")),
                },
                grid_mode="cat_copy_1d",
                contract={
                    "dtype_dst": dt, "dtype_src": [dt, dt],
                    "contiguous": True, "same_shape": False, "max_ne": 2147483647, "variant": "copy",
                },
                tune_group=f"concat_{dt}_copy",
                candidates=cat_copy_cands,
            ))

            cat_gen_cands = [
                TuneCandidate("br4_bq128_w4", {"BLOCK_R": 4, "BLOCK_Q": 128, "MAXD": 8}, 4, 1, 4, 128, 1, 128),
                TuneCandidate("br8_bq128_w4", {"BLOCK_R": 8, "BLOCK_Q": 128, "MAXD": 8}, 4, 1, 8, 128, 1, 128),
            ]
            gen_roles: Dict[str, Tuple[str, Tuple[str, ...]]] = {
                "in_ptr": ("src0", ("ptr",)),
                "out_ptr": ("dst", ("ptr",)),
                "out_base": ("cat_out_base", ("i64", "i32")),
                "out_row_stride": ("cat_out_row_stride", ("i64", "i32")),
                "L": ("cat_L", ("i64", "i32")),
                "outer": ("cat_outer", ("i64", "i32")),
            }
            gen_sig: Dict[str, str] = {
                "in_ptr": GGML_TO_TRITON_PTR[dt], "out_ptr": GGML_TO_TRITON_PTR[dt],
                "out_base": "i64", "out_row_stride": "i64", "L": "i64", "outer": "i64",
            }
            for i in range(8):
                gen_sig[f"s{i}"] = "i64"
                gen_roles[f"s{i}"] = (f"cat_s{i}", ("i64", "i32"))
            for i in range(8):
                gen_sig[f"k{i}"] = "i64"
                gen_roles[f"k{i}"] = (f"cat_k{i}", ("i64", "i32"))

            specs.append(KernelSpec(
                base_id=f"concat_{dt}_general",
                op="CONCAT",
                kernel_source="flag_gems.runtime.backend._iluvatar.ops.concatenate::_cat_general_kernel",
                loader=lambda: unwrap_jit(importlib.import_module("flag_gems.runtime.backend._iluvatar.ops.concatenate")._cat_general_kernel),
                signature_builder=(lambda _c, s=gen_sig: dict(s)),
                constexpr_builder=lambda c: dict(c.constexprs),
                role_map=gen_roles,
                grid_mode="cat_general_1d",
                contract={
                    "dtype_dst": dt, "dtype_src": [dt, dt],
                    "contiguous": False, "same_shape": False, "max_ne": 2147483647, "variant": "general",
                },
                tune_group=f"concat_{dt}_general",
                candidates=cat_gen_cands,
            ))

    # 19. ROPE (NORMAL & NEOX): apply_rotary_pos_emb_kernel (fused in 5.4.0, fallback to deprecated on master)
    rope_mod = "flag_gems.fused.rotary_embedding"
    if fg_loaded:
        resolved_rope = resolve_module_attr(
            ("flag_gems.fused.rotary_embedding", "flag_gems.deprecated.rotary_embedding"),
            "apply_rotary_pos_emb_kernel",
        )
        if resolved_rope is not None:
            rope_mod = resolved_rope[0]
    for dt in ("f32", "f16"):
        for head_dim in (32, 64, 128, 256):
            for n_heads in (1, 2, 4, 8, 16, 32):
                for interleaved in (False, True):
                    if head_dim == 32 and (dt != "f32" or n_heads not in (1, 2, 4, 8)):
                        continue
                    if dt == "f16" and head_dim == 256 and n_heads not in (1, 8, 16):
                        continue
                    rope_cands = [
                        TuneCandidate("w2", {}, 2, 1, 1, head_dim, 1, head_dim),
                        TuneCandidate("w4", {}, 4, 1, 1, head_dim, 1, head_dim),
                        TuneCandidate("w8", {}, 8, 1, 1, head_dim, 1, head_dim),
                    ]

                    def _make_rope_bench(d=dt, hd=head_dim, nh=n_heads):
                        def _bench(compiled, cand):
                            import torch
                            seq = 128
                            q = torch.randn((seq, nh, hd), dtype=torch_dt(d), device="cuda")
                            oq = torch.empty_like(q)
                            cos = torch.randn((4096, hd // 2), dtype=torch.float32, device="cuda")
                            sin = torch.randn((4096, hd // 2), dtype=torch.float32, device="cuda")
                            pos = torch.arange(seq, dtype=torch.int32, device="cuda")
                            return float(do_bench_ns(lambda: compiled[(seq, 1, 1)](
                                oq, oq, q, q, cos, sin, pos,
                                nh * hd, hd, 1, 0, 0, 0,
                                nh * hd, hd, 1, 0, 0, 0,
                                1, hd // 2, hd // 2, seq,
                            )))
                        return _bench

                    mode_tag = "normal" if interleaved else "neox"
                    specs.append(KernelSpec(
                        base_id=f"rope_{dt}_{mode_tag}_d{head_dim}_h{n_heads}",
                        op="ROPE",
                        kernel_source=f"{rope_mod}::apply_rotary_pos_emb_kernel",
                        loader=(lambda m=rope_mod: unwrap_jit(importlib.import_module(m).apply_rotary_pos_emb_kernel)),
                        signature_builder=(lambda _c, d=dt: {
                            "oq_ptr": GGML_TO_TRITON_PTR[d], "ok_ptr": GGML_TO_TRITON_PTR[d],
                            "q_ptr": GGML_TO_TRITON_PTR[d], "k_ptr": GGML_TO_TRITON_PTR[d],
                            "cos_ptr": "*fp32", "sin_ptr": "*fp32", "pos_ptr": "*i32",
                            "q_stride_s": "i64", "q_stride_h": "i64", "q_stride_d": "i64",
                            "k_stride_s": "i64", "k_stride_h": "i64", "k_stride_d": "i64",
                            "oq_stride_s": "i64", "oq_stride_h": "i64", "oq_stride_d": "i64",
                            "ok_stride_s": "i64", "ok_stride_h": "i64", "ok_stride_d": "i64",
                            "p_stride_s": "i64", "cos_stride_s": "i64", "sin_stride_s": "i64",
                            "seq_len": "i32",
                        }),
                        constexpr_builder=(lambda _c, hd=head_dim, nh=n_heads, inter=interleaved: {
                            "NUM_Q_HEADS": nh, "NUM_K_HEADS": 0,
                            "HEAD_DIM": hd, "PADDED_HEAD_DIM": hd,
                            "ROTARY_INTERLEAVED": inter,
                            "MAX_POSITION_EMBEDDINGS": 131072,
                        }),
                        role_map={
                            "oq_ptr": ("dst", ("ptr",)), "ok_ptr": ("dst", ("ptr",)),
                            "q_ptr": ("src0", ("ptr",)), "k_ptr": ("src0", ("ptr",)),
                            "cos_ptr": ("rope_cos_ptr", ("ptr",)), "sin_ptr": ("rope_sin_ptr", ("ptr",)),
                            "pos_ptr": ("src1", ("ptr",)),
                            "q_stride_s": ("src0_s2", ("i64", "i32")), "q_stride_h": ("src0_s1", ("i64", "i32")),
                            "q_stride_d": ("src0_s0", ("i64", "i32")),
                            "k_stride_s": ("const_i64_0", ("i64", "i32")), "k_stride_h": ("const_i64_0", ("i64", "i32")),
                            "k_stride_d": ("const_i64_0", ("i64", "i32")),
                            "oq_stride_s": ("dst_s2", ("i64", "i32")), "oq_stride_h": ("dst_s1", ("i64", "i32")),
                            "oq_stride_d": ("dst_s0", ("i64", "i32")),
                            "ok_stride_s": ("const_i64_0", ("i64", "i32")), "ok_stride_h": ("const_i64_0", ("i64", "i32")),
                            "ok_stride_d": ("const_i64_0", ("i64", "i32")),
                            "p_stride_s": ("rope_pos_stride_s", ("i64", "i32")),
                            "cos_stride_s": ("rope_cos_stride_s", ("i64", "i32")),
                            "sin_stride_s": ("rope_sin_stride_s", ("i64", "i32")),
                            "seq_len": ("rope_seq_len", ("i32", "i64")),
                        },
                        grid_mode="rope_1d",
                        contract={
                            "dtype_dst": dt, "dtype_src": [dt, "i32"],
                            "contiguous": False, "same_shape": True, "max_ne": 2147483647,
                            "head_dim": head_dim, "n_heads": n_heads,
                            "rotary_interleaved": 1 if interleaved else 0,
                        },
                        tune_group=f"rope_{dt}_{mode_tag}_d{head_dim}_h{n_heads}",
                        candidates=rope_cands,
                        bench_fn=_make_rope_bench() if (n_heads in (8, 16) and head_dim == 128 and dt == "f32") else None,
                        optional_dropped_params=(
                            "ok_ptr", "k_ptr", "k_stride_s", "k_stride_h", "k_stride_d",
                            "ok_stride_s", "ok_stride_h", "ok_stride_d", "seq_len",
                        ),
                    ))

    return specs


# ---------------------------------------------------------------------------
# Compilation, Autotuning & Manifest Emission
# ---------------------------------------------------------------------------


def build_manifest_entry(
    *,
    bundle_dir: str,
    target,
    spec: KernelSpec,
    jit_fn,
    cand: TuneCandidate,
    compiled,
    kernel_id: str,
    bench_ns: int,
    is_default: bool,
) -> Dict[str, Any]:
    cubin_bytes = compiled.asm.get("cubin")
    if not isinstance(cubin_bytes, (bytes, bytearray)) or len(cubin_bytes) == 0:
        raise RuntimeError(
            f"{kernel_id}: expected non-empty 'cubin' in compiled.asm, got keys={list(compiled.asm.keys())}"
        )

    meta = compiled.metadata
    entry_symbol = getattr(meta, "name", None) or getattr(compiled, "name", jit_fn.__name__)
    llir_text = compiled.asm.get("llir", "")
    if isinstance(llir_text, bytes):
        llir_text = llir_text.decode("utf-8", errors="replace")
    llir_sig = parse_llir_kernel_signature(llir_text, entry_symbol)
    if llir_sig is None:
        raise RuntimeError(f"{kernel_id}: failed to parse LLIR signature for {entry_symbol}")
    entry_symbol = llir_sig["symbol"]
    params = llir_sig["params"]

    # Determine expected ordered non-constexpr parameter names from jit_fn.arg_names.
    sig_dict = spec.signature_builder(cand)
    arg_names = list(getattr(jit_fn, "arg_names", list(sig_dict.keys())))
    ordered_names = [a for a in arg_names if a in sig_dict]

    # Map LLIR parameters to roles. If Triton DCE'd optional unused parameters
    # (e.g. ok_ptr when NUM_K_HEADS=0), detect that cleanly by matching length.
    active_names = list(ordered_names)
    # Count trailing hidden scratch pointers added by Triton (0, 1, or 2 trailing ptrs).
    n_expected_full = len(active_names)
    if len(params) < n_expected_full:
        # Try dropping optional dead-code-eliminated params in declaration order.
        reduced = [a for a in active_names if a not in spec.optional_dropped_params]
        if len(params) >= len(reduced) and len(params) - len(reduced) <= 2:
            active_names = reduced
        else:
            raise RuntimeError(
                f"{kernel_id}: LLIR param count {len(params)} < expected {n_expected_full} "
                f"(reduced={len(reduced)}), params={params}"
            )

    args_spec: List[Dict[str, Any]] = []
    for idx, pname in enumerate(active_names):
        role, allowed_kinds = spec.role_map[pname]
        p = params[idx]
        if p["kind"] not in allowed_kinds:
            raise RuntimeError(
                f"{kernel_id}: arg[{idx}] '{pname}' ({role}) expected {allowed_kinds}, "
                f"got {p} (all params={params})"
            )
        args_spec.append({"role": role, "kind": p["kind"], "bytes": p["bytes"]})

    trailing = params[len(active_names) :]
    if len(trailing) >= 1:
        if trailing[0]["kind"] != "ptr":
            raise RuntimeError(f"{kernel_id}: unexpected trailing arg[0]: {trailing[0]}")
        args_spec.append({"role": "global_scratch", "kind": "ptr", "bytes": 8})
    if len(trailing) >= 2:
        if trailing[1]["kind"] != "ptr":
            raise RuntimeError(f"{kernel_id}: unexpected trailing arg[1]: {trailing[1]}")
        args_spec.append({"role": "profile_scratch", "kind": "ptr", "bytes": 8})
    if len(trailing) > 2:
        raise RuntimeError(f"{kernel_id}: unsupported extra trailing args: {trailing}")

    artifact_name = f"{kernel_id}.cubin"
    artifact_path = os.path.join(bundle_dir, artifact_name)
    with open(artifact_path, "wb") as f:
        f.write(cubin_bytes)
    digest = hashlib.sha256(cubin_bytes).hexdigest()

    num_warps = int(getattr(meta, "num_warps", None) or cand.num_warps)
    num_ctas = int(getattr(meta, "num_ctas", None) or 1)
    warp_size = int(getattr(target, "warp_size", None) or 64)
    shared_mem = int(getattr(meta, "shared", None) or 0)
    glob_scratch = int(getattr(meta, "global_scratch_size", None) or 0)
    glob_align = int(getattr(meta, "global_scratch_align", None) or 1)
    prof_scratch = int(getattr(meta, "profile_scratch_size", None) or 0)
    prof_align = int(getattr(meta, "profile_scratch_align", None) or 1)

    return {
        "id": kernel_id,
        "op": spec.op,
        "artifact": artifact_name,
        "format": "cubin",
        "sha256": digest,
        "symbol": entry_symbol,
        "kernel_source": spec.kernel_source,
        "contract": spec.contract,
        "tune": {
            "group": spec.tune_group,
            "config_id": cand.config_id,
            "num_stages": cand.num_stages,
            "bench_ns": int(bench_ns),
            "is_default": bool(is_default),
        },
        "launch": {
            "grid_mode": spec.grid_mode,
            "block_x": num_warps * warp_size,
            "block_y": 1,
            "block_z": 1,
            "num_warps": num_warps,
            "num_ctas": num_ctas,
            "block_elems": cand.block_elems,
            "tile_m": cand.tile_m,
            "tile_n": cand.tile_n,
            "tile_k": cand.tile_k,
            "shared_mem_bytes": shared_mem,
            "global_scratch_bytes": glob_scratch,
            "global_scratch_align": glob_align,
            "profile_scratch_bytes": prof_scratch,
            "profile_scratch_align": prof_align,
        },
        "args": args_spec,
    }


class _BenchProxy:
    """Wraps a triton.compile() CompiledKernel so compiled[grid](*args) works across Triton 3.x."""

    def __init__(self, compiled, jit_fn, sig: Dict[str, str], constexprs: Dict[str, Any], cand: TuneCandidate):
        self._compiled = compiled
        self._jit_fn = jit_fn
        self._sig = sig
        self._constexprs = constexprs
        self._cand = cand
        self._use_jit_fallback = False

    def __getitem__(self, grid):
        def _invoke(*ordered_args):
            if not self._use_jit_fallback:
                try:
                    return self._compiled[grid](*ordered_args)
                except TypeError:
                    self._use_jit_fallback = True
            arg_names = [a for a in getattr(self._jit_fn, "arg_names", list(self._sig.keys())) if a in self._sig]
            named = dict(zip(arg_names, ordered_args))
            return self._jit_fn[grid](
                **named, **self._constexprs,
                num_warps=self._cand.num_warps, num_stages=self._cand.num_stages,
            )

        return _invoke


def compile_and_autotune_spec(
    *,
    bundle_dir: str,
    target,
    spec: KernelSpec,
    autotune_mode: str,
    top_k: int,
    has_gpu: bool,
) -> List[Dict[str, Any]]:
    jit_fn = spec.loader()
    should_bench = (autotune_mode in ("offline", "multi-config")) and has_gpu and (spec.bench_fn is not None) and len(spec.candidates) > 1
    emit_k = 1 if autotune_mode == "offline" else (max(1, top_k) if autotune_mode == "multi-config" else 1)

    compiled_results: List[Tuple[int, TuneCandidate, Any]] = []
    candidates_to_compile = spec.candidates if should_bench else spec.candidates[:emit_k]

    for cand in candidates_to_compile:
        sig = spec.signature_builder(cand)
        constexprs = spec.constexpr_builder(cand)
        try:
            compiled = compile_via_triton(
                jit_fn, sig, constexprs, target,
                num_warps=cand.num_warps, num_stages=cand.num_stages,
            )
        except Exception as e:
            if len(candidates_to_compile) > 1:
                print(f"  [warn] {spec.base_id}/{cand.config_id}: compile skipped ({e})", flush=True)
                continue
            raise

        bench_ns = -1
        if should_bench:
            try:
                proxy = _BenchProxy(compiled, jit_fn, sig, constexprs, cand)
                ns_val = spec.bench_fn(proxy, cand)
                bench_ns = int(ns_val) if ns_val is not None else -1
            except Exception as e:
                print(f"  [warn] {spec.base_id}/{cand.config_id}: bench skipped ({e})", flush=True)
                bench_ns = (1 << 60)

        compiled_results.append((bench_ns, cand, compiled))

    if not compiled_results:
        raise RuntimeError(f"{spec.base_id}: all {len(candidates_to_compile)} config candidates failed to compile")

    if should_bench:
        compiled_results.sort(key=lambda item: item[0] if item[0] >= 0 else (1 << 60))

    selected = compiled_results[:emit_k]
    entries: List[Dict[str, Any]] = []
    for rank, (bench_ns, cand, compiled) in enumerate(selected):
        kid = spec.base_id if len(selected) == 1 else f"{spec.base_id}__{cand.config_id}"
        entries.append(build_manifest_entry(
            bundle_dir=bundle_dir,
            target=target,
            spec=spec,
            jit_fn=jit_fn,
            cand=cand,
            compiled=compiled,
            kernel_id=kid,
            bench_ns=-1 if bench_ns >= (1 << 59) else bench_ns,
            is_default=(rank == 0),
        ))
    return entries


# ---------------------------------------------------------------------------
# GPU Parity Self-Test (--verify)
# ---------------------------------------------------------------------------


def verify_flaggems_gpu_parity():
    """Verify FlagGems _iluvatar kernels directly on BI-V150 GPU against PyTorch eager references."""
    import torch
    import flag_gems

    print("Running FlagGems _iluvatar GPU parity checks (--verify)...", flush=True)
    with flag_gems.use_gems():
        # 1. ADD / MUL / SCALE / UNARY
        a = torch.randn((4, 16, 128), dtype=torch.float32, device="cuda")
        b = torch.randn((4, 1, 128), dtype=torch.float32, device="cuda")
        torch.testing.assert_close(flag_gems.add(a, b), a + b, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(flag_gems.mul(a, b), a * b, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(flag_gems.silu(a), torch.nn.functional.silu(a), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(flag_gems.sigmoid(a), torch.sigmoid(a), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(flag_gems.gelu(a, approximate="tanh"),
                                   torch.nn.functional.gelu(a, approximate="tanh"), rtol=1e-3, atol=1e-3)

        # 2. LINEAR (F16 x F16 -> F16/F32, Qwen3-0.6B shape)
        x = torch.randn((64, 1024), dtype=torch.float16, device="cuda")
        w = torch.randn((3072, 1024), dtype=torch.float16, device="cuda")
        from flag_gems.runtime.backend._iluvatar.ops.linear import linear as fg_linear
        y = fg_linear(x, w, None)
        ref = torch.nn.functional.linear(x.float(), w.float()).half()
        torch.testing.assert_close(y, ref, rtol=1e-2, atol=2e-2)

        # 3. MV (F16 weight x F32 vector)
        x1 = torch.randn((1024,), dtype=torch.float32, device="cuda")
        y_mv = flag_gems.mv(w.float(), x1)
        torch.testing.assert_close(y_mv, w.float() @ x1, rtol=1e-3, atol=1e-3)

        # 4. RMS_NORM & NORM
        xn = torch.randn((32, 1024), dtype=torch.float32, device="cuda")
        from flag_gems.ops._fused_rms_norm import _fused_rms_norm_forward
        y_rms, _ = _fused_rms_norm_forward(xn, (1024,), weight=None, eps=1e-6)
        ref_rms = xn * torch.rsqrt((xn * xn).mean(dim=-1, keepdim=True) + 1e-6)
        torch.testing.assert_close(y_rms, ref_rms, rtol=1e-4, atol=1e-4)

        # 5. SOFT_MAX
        xs = torch.randn((32, 256), dtype=torch.float32, device="cuda")
        torch.testing.assert_close(flag_gems.softmax(xs, dim=-1), torch.softmax(xs, dim=-1), rtol=1e-4, atol=1e-4)

        # 6. ROPE (Qwen3-0.6B NEOX, head_dim=128, Q=16, K=8)
        resolved_rope = resolve_module_attr(
            ("flag_gems.fused.rotary_embedding", "flag_gems.deprecated.rotary_embedding"),
            "apply_rotary_pos_emb",
        )
        assert resolved_rope is not None, "apply_rotary_pos_emb not found in FlagGems"
        apply_rotary_pos_emb = resolved_rope[1]
        seq, hq, hk, hd = 32, 16, 8, 128
        q = torch.randn((seq, hq, hd), dtype=torch.float32, device="cuda")
        k = torch.randn((seq, hk, hd), dtype=torch.float32, device="cuda")
        inv_freq = 1.0 / (1e6 ** (torch.arange(0, hd, 2, device="cuda", dtype=torch.float32) / hd))
        t = torch.arange(seq, device="cuda", dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        pos = torch.arange(seq, dtype=torch.int32, device="cuda")
        oq, ok = apply_rotary_pos_emb(q, k, cos, sin, pos, rotary_interleaved=False)
        q1, q2 = q[..., : hd // 2], q[..., hd // 2 :]
        c = cos[:, None, :]
        s = sin[:, None, :]
        ref_q = torch.cat([q1 * c - q2 * s, q2 * c + q1 * s], dim=-1)
        torch.testing.assert_close(oq, ref_q, rtol=1e-4, atol=1e-4)

        # 7. FLASH_ATTN_EXT (Qwen3-0.6B GQA: Hq=16, Hkv=8, D=128)
        resolved_sdpa = resolve_module_attr(
            ("flag_gems.runtime.backend._iluvatar.ops.attention", "flag_gems.ops.attention"),
            "scaled_dot_product_attention",
        )
        assert resolved_sdpa is not None, "scaled_dot_product_attention not found in FlagGems"
        fg_sdpa = resolved_sdpa[1]
        qa = torch.randn((1, 16, 64, 128), dtype=torch.float16, device="cuda")
        ka = torch.randn((1, 8, 128, 128), dtype=torch.float16, device="cuda")
        va = torch.randn((1, 8, 128, 128), dtype=torch.float16, device="cuda")
        oa = fg_sdpa(qa, ka, va, enable_gqa=True)
        kr = ka.float().repeat_interleave(2, dim=1)
        vr = va.float().repeat_interleave(2, dim=1)
        sc = torch.matmul(qa.float(), kr.transpose(-2, -1)) / math.sqrt(128.0)
        ref_a = torch.matmul(torch.softmax(sc, dim=-1), vr).half()
        torch.testing.assert_close(oa, ref_a, rtol=1e-2, atol=2e-2)

    print("FlagGems _iluvatar --verify PASSED (ADD, MUL, UNARY, LINEAR, MV, RMS_NORM, SOFT_MAX, ROPE, FLASH_ATTN_EXT).", flush=True)


def main():
    ap = argparse.ArgumentParser(
        description="Compile unmodified FlagGems (_iluvatar) kernels via triton.compile + autotune for BI-V150."
    )
    ap.add_argument("--out-dir", help="Root output directory (writes <out-dir>/iluvatar/<arch>/)")
    ap.add_argument("--flat", action="store_true", help="Write directly into --out-dir without iluvatar/<arch>/ nesting")
    ap.add_argument("--flaggems-src", default=None, help="Path to FlagGems repo or FlagGems/src (optional if installed)")
    ap.add_argument(
        "--autotune-mode",
        choices=("offline", "multi-config", "off"),
        default="offline",
        help="offline: tune on BI-V150 & emit winning cubin; multi-config: emit top-K cubins for C++ cuEvent autotuner; off: default config",
    )
    ap.add_argument(
        "--autotune-top-k",
        type=int,
        default=3,
        help="Number of top configs to emit per tune.group when --autotune-mode=multi-config (default: 3)",
    )
    ap.add_argument("--arch", default=None, help="Override target arch (e.g. 71 or ivcore11) for GPU-less cross-compile")
    ap.add_argument("--only", default=None, help="Comma-separated op filter (e.g. ADD,MUL_MAT,FLASH_ATTN_EXT)")
    ap.add_argument("--dry-run-specs", action="store_true", help="Print the FlagGems kernel catalog and exit without compiling")
    ap.add_argument("--verify", action="store_true", help="Run live FlagGems _iluvatar GPU parity checks after compile")
    args = ap.parse_args()

    if args.dry_run_specs:
        specs = build_all_kernel_specs(fg_loaded=False)
        if args.only:
            want = {s.strip().upper() for s in args.only.split(",") if s.strip()}
            specs = [s for s in specs if s.op in want]
        ops = sorted({s.op for s in specs})
        print(f"FlagGems _iluvatar AOT catalog: {len(specs)} kernel specs across {len(ops)} ops: {', '.join(ops)}")
        for s in specs:
            print(f"  - {s.base_id:48s} op={s.op:14s} grid={s.grid_mode:15s} cands={len(s.candidates):2d} src={s.kernel_source}")
        return

    if not args.out_dir:
        ap.error("--out-dir is required unless --dry-run-specs is passed")

    import torch
    import triton

    load_flaggems_iluvatar(args.flaggems_src)
    fg_commit = detect_flaggems_commit(args.flaggems_src)
    has_gpu = bool(torch.cuda.is_available())

    if has_gpu and args.arch is None:
        target = triton.runtime.driver.active.get_current_target()
    else:
        from triton.backends.compiler import GPUTarget

        arch_val = args.arch if args.arch is not None else 71
        if str(arch_val).isdigit():
            arch_val = int(arch_val)
        backend_hint = "corex"
        try:
            tr_ver = tuple(int(x) for x in triton.__version__.split(".")[:2])
            if tr_ver < (3, 6):
                backend_hint = "cuda"
        except Exception:
            pass
        target = GPUTarget(backend=backend_hint, arch=arch_val, warp_size=64)

    arch_name, cc_major, cc_minor = infer_arch_name(getattr(target, "arch", 71))
    warp_size = int(getattr(target, "warp_size", None) or 64)

    bundle_dir = (
        os.path.abspath(args.out_dir)
        if args.flat
        else os.path.join(os.path.abspath(args.out_dir), "iluvatar", arch_name)
    )
    os.makedirs(bundle_dir, exist_ok=True)

    try:
        flagtree_ver = md.version("flagtree")
    except md.PackageNotFoundError:
        flagtree_ver = "unknown"

    specs = build_all_kernel_specs(fg_loaded=True)
    if args.only:
        want = {s.strip().upper() for s in args.only.split(",") if s.strip()}
        specs = [s for s in specs if s.op in want]
        if not specs:
            raise RuntimeError(f"--only matched zero specs: {args.only}")

    eff_autotune = args.autotune_mode if has_gpu else "off"
    print(
        f"Compiling {len(specs)} FlagGems (_iluvatar, commit={fg_commit}) kernel specs via triton.compile "
        f"[autotune={eff_autotune}, top_k={args.autotune_top_k}, target={target!r}] -> {bundle_dir}",
        flush=True,
    )

    t_start = time.monotonic()
    kernels: List[Dict[str, Any]] = []
    for idx, spec in enumerate(specs, 1):
        t0 = time.monotonic()
        entries = compile_and_autotune_spec(
            bundle_dir=bundle_dir,
            target=target,
            spec=spec,
            autotune_mode=eff_autotune,
            top_k=args.autotune_top_k,
            has_gpu=has_gpu,
        )
        kernels.extend(entries)
        dt = time.monotonic() - t0
        best = entries[0]
        ns = best["tune"]["bench_ns"]
        ns_str = f"{ns / 1000.0:.1f} us" if ns >= 0 else "n/a"
        print(
            f"  [{idx:3d}/{len(specs)}] {spec.base_id:45s} -> {len(entries)} cubin(s), "
            f"best={best['tune']['config_id']} ({ns_str}), {dt:.2f}s",
            flush=True,
        )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "target": {
            "backend": TARGET_BACKEND,
            "arch": arch_name,
            "cc_major": cc_major,
            "cc_minor": cc_minor,
            "warp_size": warp_size,
        },
        "compiler": {
            "name": "flagtree-triton",
            "version": flagtree_ver,
            "triton_version": getattr(triton, "__version__", "unknown"),
            "api": "triton.compile",
        },
        "flaggems": {
            "backend": "_iluvatar",
            "commit": fg_commit,
            "autotune_mode": eff_autotune,
        },
        "kernels": kernels,
    }

    manifest_path = os.path.join(bundle_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    print(
        f"Wrote {len(kernels)} FlagGems _iluvatar AOT kernel(s) to {manifest_path} "
        f"in {time.monotonic() - t_start:.1f}s.",
        flush=True,
    )

    if args.verify:
        if not has_gpu:
            raise RuntimeError("--verify requires a live BI-V150 GPU")
        verify_flaggems_gpu_parity()


if __name__ == "__main__":
    main()
