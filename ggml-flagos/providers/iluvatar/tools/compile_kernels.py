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
import ast
import copy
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
import textwrap
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple


SCHEMA_VERSION = 2
TARGET_BACKEND = "corex"

# Standard Triton signature dtype mapping from manifest dtype strings.
GGML_TO_TRITON_PTR = {
    "f32": "*fp32",
    "f16": "*fp16",
    "bf16": "*bf16",
    "i32": "*i32",
    "i64": "*i64",
    "u8": "*u8",
}

GGML_TO_TORCH_DTYPE_NAME = {
    "f32": "float32",
    "f16": "float16",
    "bf16": "bfloat16",
    "i32": "int32",
    "i64": "int64",
    "u8": "uint8",
}

# Canonical shape buckets tuned for FlagGems-covered dense LLMs (e.g. Qwen3-4B).
LINEAR_BUCKETS = [
    {
        "name": "m_small",
        "shape_bucket": {"min_m": 2, "max_m": 64},
        "bench_shapes": [(4, 2560, 4096), (4, 9728, 2560), (16, 4096, 2560)],
    },
    {
        "name": "m_med",
        "shape_bucket": {"min_m": 65, "max_m": 512},
        "bench_shapes": [(128, 4096, 2560), (128, 9728, 2560), (128, 2560, 9728)],
    },
    {
        "name": "m_large",
        "shape_bucket": {"min_m": 513, "max_m": 2147483647},
        "bench_shapes": [(1024, 4096, 2560), (1024, 9728, 2560), (1024, 2560, 9728)],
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
    attrs: Optional[Dict[Any, Any]] = None
    compile_options: Optional[Dict[str, Any]] = None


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
    try:
        import flag_gems.utils.pointwise_dynamic as pw_mod
        from flag_gems.runtime.backend._iluvatar.utils import pointwise_dynamic as iluv_pw_mod

        # Ensure _iluvatar's 1D-tile ModuleGenerator & CodeGenConfig are active even when
        # cross-compiling without an active CoreX GPU.
        pw_mod.ModuleGenerator = iluv_pw_mod.ModuleGenerator
    except ModuleNotFoundError:
        pass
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


def load_flaggems_ext(ext_src: Optional[str]) -> bool:
    """Optionally add FlagGems-vllm extension package (--flaggems-ext-src) to sys.path."""
    if ext_src:
        src_path = os.path.abspath(ext_src)
        if os.path.isdir(os.path.join(src_path, "src", "flaggems_vllm")):
            src_path = os.path.join(src_path, "src")
        if src_path not in sys.path:
            sys.path.insert(0, src_path)
    return importlib.util.find_spec("flaggems_vllm") is not None


def detect_ext_commit(ext_src: Optional[str]) -> str:
    candidates = []
    if ext_src:
        p = os.path.abspath(ext_src)
        candidates.extend([p, os.path.dirname(p)])
    try:
        spec = importlib.util.find_spec("flaggems_vllm")
        if spec and spec.origin:
            pkg_dir = os.path.dirname(os.path.abspath(spec.origin))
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

    try:
        return f"pkg-{md.version('flaggems_vllm')}"
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Option 1A (TRIAL): Runtime-Dim AST Adapter for Upstream Triton Kernels
# ---------------------------------------------------------------------------
# TRIAL NOTE:
#   Several upstream FlagGems / FlagGems-vllm kernels annotate non-tile scalar
#   shape or stride arguments as ``tl.constexpr`` (e.g. N, K, num_experts,
#   T, H, HV, K, V, tuple strides QS..SS, conv shapes/strides, M-RoPE shapes).
#   FlagOS Iluvatar compiles kernels strictly AOT into fixed .cubin bundles
#   (zero runtime Python/Triton JIT). As a trial (Option 1A), this helper
#   transforms the upstream Triton kernel's Python AST at AOT compile time:
#     1. Strips ``: tl.constexpr`` from ONLY non-tile runtime scalar parameters.
#     2. Expands tuple-stride constexpr parameters (e.g. QS[0..3] -> qs0..qs3).
#     3. Rewrites ``tl.full(shape, runtime_scalar, dtype=...)`` into
#        ``tl.zeros(shape, dtype=...) + runtime_scalar`` when the fill scalar
#        is promoted from constexpr to runtime i32 (e.g. singleton MoE align).
#     4. Recursively adapts helper @triton.jit functions (e.g. _axis_for_pair).
#   All tile sizes and feature flags stay tl.constexpr. Manifest records
#   ``flaggems.runtime_dim_shim = "ast_strip_non_tile_constexpr_v1_trial"``.
#   Pass ``--no-runtime-dim-shim`` to disable. If BI-V150 CoreX Triton exposes
#   any issue with this trial, switch to Option 1B (explicit adapted wrappers).

RUNTIME_DIM_SHIM_TAG = "ast_strip_non_tile_constexpr_v1_trial"
_ADAPTED_JIT_CACHE: Dict[str, Any] = {}
_SOFTPLUS_STABLE_JIT_CACHE: Dict[int, Any] = {}


def adapt_jit_source_runtime_dims(
    src: str,
    *,
    strip_constexpr_params: Sequence[str] = (),
    expand_tuple_params: Optional[Dict[str, Sequence[str]]] = None,
    rewrite_tl_full_for_runtime: bool = True,
    guard_negative_moe_ids: bool = False,
) -> str:
    """Pure-Python AST transformation for Option 1A (trial) runtime-dim adaptation."""
    strip_set = set(strip_constexpr_params)
    expand_map = dict(expand_tuple_params or {})

    # Strip decorator lines above `def ` if present (e.g. @triton.jit / @libentry).
    lines = textwrap.dedent(src).splitlines()
    def_idx = 0
    for idx, line in enumerate(lines):
        if re.match(r"^\s*def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(", line):
            def_idx = idx
            break
    clean_src = "\n".join(lines[def_idx:]) + "\n"
    tree = ast.parse(clean_src)

    fn_def = next((n for n in tree.body if isinstance(n, ast.FunctionDef)), None)
    if fn_def is None:
        raise ValueError("adapt_jit_source_runtime_dims: no top-level FunctionDef found")

    new_args: List[ast.arg] = []
    seen_strip = set()
    seen_expand = set()
    for arg in fn_def.args.args:
        if arg.arg in expand_map:
            seen_expand.add(arg.arg)
            for scalar_name in expand_map[arg.arg]:
                new_args.append(ast.arg(arg=scalar_name, annotation=None))
        elif arg.arg in strip_set:
            seen_strip.add(arg.arg)
            arg.annotation = None
            new_args.append(arg)
        else:
            new_args.append(arg)

    missing_strip = strip_set - seen_strip
    missing_expand = set(expand_map.keys()) - seen_expand
    if missing_strip or missing_expand:
        raise ValueError(
            f"adapt_jit_source_runtime_dims({fn_def.name}): missing params "
            f"strip={sorted(missing_strip)} expand={sorted(missing_expand)}"
        )
    fn_def.args.args = new_args

    class _BodyTransformer(ast.NodeTransformer):
        def visit_Subscript(self, node: ast.Subscript):
            self.generic_visit(node)
            if (
                isinstance(node.value, ast.Name)
                and node.value.id in expand_map
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, int)
            ):
                names = expand_map[node.value.id]
                idx = node.slice.value
                if 0 <= idx < len(names):
                    return ast.copy_location(ast.Name(id=names[idx], ctx=ast.Load()), node)
            return node

        def visit_Call(self, node: ast.Call):
            self.generic_visit(node)
            if (
                rewrite_tl_full_for_runtime
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "full"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "tl"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Name)
                and node.args[1].id in strip_set
            ):
                shape_arg = node.args[0]
                val_arg = node.args[1]
                dtype_kw = [kw for kw in node.keywords if kw.arg == "dtype"]
                if not dtype_kw and len(node.args) >= 3:
                    dtype_kw = [ast.keyword(arg="dtype", value=node.args[2])]
                zeros_call = ast.Call(
                    func=ast.Attribute(value=ast.Name(id="tl", ctx=ast.Load()), attr="zeros", ctx=ast.Load()),
                    args=[shape_arg],
                    keywords=dtype_kw,
                )
                return ast.copy_location(
                    ast.BinOp(left=zeros_call, op=ast.Add(), right=val_arg),
                    node,
                )
            return node

    tree = _BodyTransformer().visit(tree)

    if guard_negative_moe_ids:
        # Guard GGML MUL_MAT_ID skipped expert slots (expert_id < 0, e.g. -1):
        # upstream FlagGems moe_align_block_size assumes 0 <= expert_id < num_experts.
        if fn_def.name == "_moe_align_block_size_singleton_kernel":
            patched = False
            new_body: List[ast.stmt] = []
            for stmt in fn_def.body:
                unparsed = ast.unparse(stmt)
                if "tl.store(expert_ids_ptr + route_idx, tl.load(topk_ids_ptr + route_idx))" in unparsed:
                    new_body.extend(ast.parse(
                        "_eid = tl.load(topk_ids_ptr + route_idx)\n"
                        "tl.store(expert_ids_ptr + route_idx, tl.where(_eid < 0, -1, _eid))\n"
                    ).body)
                    patched = True
                else:
                    new_body.append(stmt)
            if not patched:
                raise ValueError(f"guard_negative_moe_ids: unexpected AST in {fn_def.name}")
            fn_def.body = new_body
        elif fn_def.name == "moe_align_block_size_stage1":
            patched_load = False
            patched_atomic = False
            new_body = []
            for stmt in fn_def.body:
                unparsed = ast.unparse(stmt)
                if unparsed.startswith("expert_id = tl.load(topk_ids_ptr +"):
                    new_body.extend(ast.parse(
                        "expert_id = tl.load(topk_ids_ptr + offsets, mask=mask, other=-1)\n"
                        "_valid_eid = mask & (expert_id >= 0) & (expert_id < num_experts)\n"
                        "expert_id = tl.where(_valid_eid, expert_id, 0)\n"
                    ).body)
                    patched_load = True
                elif "tl.atomic_add(tokens_cnts_ptr + off_c + expert_id" in unparsed:
                    new_body.extend(ast.parse(
                        "tl.atomic_add(tokens_cnts_ptr + off_c + expert_id, 1, mask=_valid_eid)\n"
                    ).body)
                    patched_atomic = True
                else:
                    new_body.append(stmt)
            if not (patched_load and patched_atomic):
                raise ValueError(f"guard_negative_moe_ids: unexpected AST in {fn_def.name}")
            fn_def.body = new_body
        elif fn_def.name == "moe_align_block_size_stage4":
            patched = 0
            new_body = []
            for stmt in fn_def.body:
                unparsed = ast.unparse(stmt)
                if unparsed.startswith("expert_id = tl.load(topk_ids_ptr +"):
                    new_body.extend(ast.parse(
                        "expert_id = tl.load(topk_ids_ptr + offset, mask=mask, other=-1)\n"
                        "_valid_eid = mask & (expert_id >= 0) & (expert_id < num_experts)\n"
                        "expert_id = tl.where(_valid_eid, expert_id, 0)\n"
                    ).body)
                    patched += 1
                elif unparsed.startswith("token_idx_in_expert = tl.atomic_add("):
                    new_body.extend(ast.parse(
                        "token_idx_in_expert = tl.atomic_add(tokens_cnts_ptr + off_t + expert_id, 1, mask=_valid_eid)\n"
                    ).body)
                    patched += 1
                elif unparsed.startswith("rank_post_pad = token_idx_in_expert + tl.load(cumsum_ptr + expert_id"):
                    new_body.extend(ast.parse(
                        "rank_post_pad = token_idx_in_expert + tl.load(cumsum_ptr + expert_id, mask=_valid_eid, other=0)\n"
                    ).body)
                    patched += 1
                elif unparsed.startswith("tl.store(sorted_token_ids_ptr + rank_post_pad"):
                    new_body.extend(ast.parse(
                        "tl.store(sorted_token_ids_ptr + rank_post_pad, offset, mask=_valid_eid)\n"
                    ).body)
                    patched += 1
                else:
                    new_body.append(stmt)
            if patched != 4:
                raise ValueError(f"guard_negative_moe_ids: unexpected AST in {fn_def.name} (patched={patched})")
            fn_def.body = new_body
        else:
            raise ValueError(f"guard_negative_moe_ids: unsupported kernel {fn_def.name}")

    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


def _aot_cache_dir() -> str:
    try:
        from flag_gems.utils.code_cache import code_cache_dir

        d = str(code_cache_dir())
        os.makedirs(d, exist_ok=True)
        return d
    except Exception:
        d = os.path.join(tempfile.gettempdir(), "flagos_iluvatar_aot_cache")
        os.makedirs(d, exist_ok=True)
        return d


def adapt_jit_runtime_dims(
    raw_obj: Any,
    *,
    strip_constexpr_params: Sequence[str] = (),
    expand_tuple_params: Optional[Dict[str, Sequence[str]]] = None,
    helper_adapters: Optional[Dict[str, Callable[[Any], Any]]] = None,
    guard_negative_moe_ids: bool = False,
):
    """Option 1A (trial): materialize an adapted @triton.jit function backed by a cache .py file."""
    import triton

    jit_fn = unwrap_jit(raw_obj)
    py_fn = getattr(jit_fn, "fn", jit_fn)
    cache_key = json.dumps(
        {
            "mod": getattr(py_fn, "__module__", ""),
            "name": getattr(py_fn, "__name__", ""),
            "strip": list(strip_constexpr_params),
            "expand": {k: list(v) for k, v in (expand_tuple_params or {}).items()},
            "helpers": sorted((helper_adapters or {}).keys()),
            "guard_neg_moe": bool(guard_negative_moe_ids),
        },
        sort_keys=True,
    )
    if cache_key in _ADAPTED_JIT_CACHE:
        return _ADAPTED_JIT_CACHE[cache_key]

    src = getattr(jit_fn, "src", None)
    if not src:
        src = inspect.getsource(py_fn)

    adapted_src = adapt_jit_source_runtime_dims(
        src,
        strip_constexpr_params=strip_constexpr_params,
        expand_tuple_params=expand_tuple_params,
        guard_negative_moe_ids=guard_negative_moe_ids,
    )
    digest = hashlib.sha256((cache_key + "\n" + adapted_src).encode("utf-8")).hexdigest()[:16]
    fn_name = getattr(py_fn, "__name__", "adapted_kernel")
    file_path = os.path.join(_aot_cache_dir(), f"aot_rdim_trial_{fn_name}_{digest}.py")

    full_src = (
        f"# Auto-generated by compile_kernels.py ({RUNTIME_DIM_SHIM_TAG})\n"
        "import triton\n"
        "import triton.language as tl\n\n"
        "@triton.jit\n"
        + adapted_src
    )
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(full_src)

    spec = importlib.util.spec_from_file_location(f"_aot_rdim_{fn_name}_{digest}", file_path)
    mod = importlib.util.module_from_spec(spec)
    # Seed module globals from upstream module so Triton helper functions/constants resolve.
    orig_globals = getattr(py_fn, "__globals__", {})
    for k, v in orig_globals.items():
        if not k.startswith("__"):
            mod.__dict__.setdefault(k, v)
    if helper_adapters:
        for hname, hadapt in helper_adapters.items():
            if hname in orig_globals:
                mod.__dict__[hname] = hadapt(orig_globals[hname])
    spec.loader.exec_module(mod)
    adapted_jit = unwrap_jit(getattr(mod, fn_name))
    _ADAPTED_JIT_CACHE[cache_key] = adapted_jit
    return adapted_jit


def instantiate_softplus_stable_jit(ndim: int):
    """Trial log1p-stable softplus instantiated via FlagGems _iluvatar pointwise_dynamic."""
    if ndim in _SOFTPLUS_STABLE_JIT_CACHE:
        return _SOFTPLUS_STABLE_JIT_CACHE[ndim]

    file_path = os.path.join(_aot_cache_dir(), f"aot_softplus_stable_trial_r{ndim}.py")
    src = (
        f"# Auto-generated by compile_kernels.py ({RUNTIME_DIM_SHIM_TAG})\n"
        "import triton\n"
        "import triton.language as tl\n"
        "from flag_gems.utils import pointwise_dynamic\n\n"
        '@pointwise_dynamic(is_tensor=[True, False, False], promotion_methods=[(0, "DEFAULT")])\n'
        "@triton.jit\n"
        "def softplus_forward(x, beta, threshold):\n"
        "    x_fp = x.to(tl.float32)\n"
        "    z = x_fp * beta\n"
        "    soft_z = tl.where(z > threshold, z, tl.where(z < -16.0, tl.exp(z), tl.log(1.0 + tl.exp(z))))\n"
        "    out = (soft_z / beta).to(x.dtype)\n"
        "    return out\n"
    )
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location(f"_aot_softplus_stable_r{ndim}", file_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    jit_fn = instantiate_pointwise_jit(mod.softplus_forward, ndim)
    _SOFTPLUS_STABLE_JIT_CACHE[ndim] = jit_fn
    return jit_fn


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


_MENTOR_W4A16_WORDS_MOD_CACHE = None
_MENTOR_W4A16_WORDS_JIT_CACHE = None
_MENTOR_W4A16_DENSE_FP16_JIT_CACHE = None
_Q4_0_DEQUANT_F16_JIT_CACHE = None
_F16_MV_SMALL_M_JIT_CACHE = None


def _mentor_w4a16_words_path() -> str:
    return os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experimental", "mentor_w4a16_words.py")
    )


def _load_mentor_w4a16_words_mod():
    global _MENTOR_W4A16_WORDS_MOD_CACHE
    if _MENTOR_W4A16_WORDS_MOD_CACHE is not None:
        return _MENTOR_W4A16_WORDS_MOD_CACHE

    kernel_path = _mentor_w4a16_words_path()
    if not os.path.isfile(kernel_path):
        raise FileNotFoundError(f"mentor_w4a16_words.py not found at {kernel_path}")
    spec = importlib.util.spec_from_file_location("_flagos_mentor_w4a16_words", kernel_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create module spec for {kernel_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _MENTOR_W4A16_WORDS_MOD_CACHE = mod
    return mod


def load_mentor_w4a16_words_jit():
    """Load experimental/mentor_w4a16_words.py::w4a16_words_kernel relative to compile_kernels.py."""
    global _MENTOR_W4A16_WORDS_JIT_CACHE
    if _MENTOR_W4A16_WORDS_JIT_CACHE is not None:
        return _MENTOR_W4A16_WORDS_JIT_CACHE
    _MENTOR_W4A16_WORDS_JIT_CACHE = unwrap_jit(_load_mentor_w4a16_words_mod().w4a16_words_kernel)
    return _MENTOR_W4A16_WORDS_JIT_CACHE


def load_mentor_w4a16_dense_fp16_jit():
    """Load experimental/mentor_w4a16_words.py::w4a16_dense_fp16_valu_kernel relative to compile_kernels.py."""
    global _MENTOR_W4A16_DENSE_FP16_JIT_CACHE
    if _MENTOR_W4A16_DENSE_FP16_JIT_CACHE is not None:
        return _MENTOR_W4A16_DENSE_FP16_JIT_CACHE
    _MENTOR_W4A16_DENSE_FP16_JIT_CACHE = unwrap_jit(_load_mentor_w4a16_words_mod().w4a16_dense_fp16_valu_kernel)
    return _MENTOR_W4A16_DENSE_FP16_JIT_CACHE


def _q4_0_dequant_f16_path() -> str:
    return os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experimental", "q4_0_dequant_f16.py")
    )


def load_q4_0_dequant_f16_jit():
    """Load experimental/q4_0_dequant_f16.py::dequant_q4_0_to_f16_kernel relative to compile_kernels.py."""
    global _Q4_0_DEQUANT_F16_JIT_CACHE
    if _Q4_0_DEQUANT_F16_JIT_CACHE is not None:
        return _Q4_0_DEQUANT_F16_JIT_CACHE

    kernel_path = _q4_0_dequant_f16_path()
    if not os.path.isfile(kernel_path):
        raise FileNotFoundError(f"q4_0_dequant_f16.py not found at {kernel_path}")
    spec = importlib.util.spec_from_file_location("_flagos_q4_0_dequant_f16", kernel_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create module spec for {kernel_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _Q4_0_DEQUANT_F16_JIT_CACHE = unwrap_jit(mod.dequant_q4_0_to_f16_kernel)
    return _Q4_0_DEQUANT_F16_JIT_CACHE


def _f16_mv_small_m_path() -> str:
    return os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experimental", "f16_mv_small_m.py")
    )


def load_f16_mv_small_m_jit():
    """Load experimental/f16_mv_small_m.py::mv_ws_valu_kernel relative to compile_kernels.py."""
    global _F16_MV_SMALL_M_JIT_CACHE
    if _F16_MV_SMALL_M_JIT_CACHE is not None:
        return _F16_MV_SMALL_M_JIT_CACHE

    kernel_path = _f16_mv_small_m_path()
    if not os.path.isfile(kernel_path):
        raise FileNotFoundError(f"f16_mv_small_m.py not found at {kernel_path}")
    spec = importlib.util.spec_from_file_location("_flagos_f16_mv_small_m", kernel_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create module spec for {kernel_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _F16_MV_SMALL_M_JIT_CACHE = unwrap_jit(mod.mv_ws_valu_kernel)
    return _F16_MV_SMALL_M_JIT_CACHE


_MASKED_ATTN_DECODE_MOD_CACHE = None


def _masked_attn_decode_splitk_path() -> str:
    return os.path.normpath(
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            "experimental",
            "masked_attn_decode_splitk.py",
        )
    )


def _load_masked_attn_decode_mod():
    global _MASKED_ATTN_DECODE_MOD_CACHE
    if _MASKED_ATTN_DECODE_MOD_CACHE is not None:
        return _MASKED_ATTN_DECODE_MOD_CACHE

    kernel_path = _masked_attn_decode_splitk_path()
    if not os.path.isfile(kernel_path):
        raise FileNotFoundError(f"masked_attn_decode_splitk.py not found at {kernel_path}")
    spec = importlib.util.spec_from_file_location("_flagos_masked_attn_decode_splitk", kernel_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create module spec for {kernel_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _MASKED_ATTN_DECODE_MOD_CACHE = mod
    return mod


def load_masked_attn_decode_splitk_jit():
    """Load experimental/masked_attn_decode_splitk.py::masked_attn_decode_splitk_kernel."""
    return unwrap_jit(_load_masked_attn_decode_mod().masked_attn_decode_splitk_kernel)


def load_masked_attn_decode_gqa_splitk_jit():
    """Load experimental/masked_attn_decode_splitk.py::masked_attn_decode_gqa_splitk_kernel."""
    return unwrap_jit(_load_masked_attn_decode_mod().masked_attn_decode_gqa_splitk_kernel)


def load_masked_attn_decode_reduce_jit():
    """Load experimental/masked_attn_decode_splitk.py::masked_attn_decode_reduce_kernel."""
    return unwrap_jit(_load_masked_attn_decode_mod().masked_attn_decode_reduce_kernel)


def load_masked_attn_prefill_jit():
    """Load experimental/masked_attn_decode_splitk.py::masked_attn_prefill_kernel."""
    return unwrap_jit(_load_masked_attn_decode_mod().masked_attn_prefill_kernel)


def load_mask_tile_classify_v2_jit():
    """Load experimental/masked_attn_decode_splitk.py::mask_tile_classify_v2_kernel."""
    return unwrap_jit(_load_masked_attn_decode_mod().mask_tile_classify_v2_kernel)


def load_mask_build_schedule_v2_jit():
    """Load experimental/masked_attn_decode_splitk.py::mask_build_schedule_v2_kernel."""
    return unwrap_jit(_load_masked_attn_decode_mod().mask_build_schedule_v2_kernel)


def load_masked_attn_prefill_v2_jit():
    """Load experimental/masked_attn_decode_splitk.py::masked_attn_prefill_v2_kernel."""
    return unwrap_jit(_load_masked_attn_decode_mod().masked_attn_prefill_v2_kernel)


_CONTIG_ELEMWISE_MOD_CACHE = None


def _contig_elemwise_path() -> str:
    return os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experimental", "contig_elemwise.py")
    )


def _load_contig_elemwise_mod():
    global _CONTIG_ELEMWISE_MOD_CACHE
    if _CONTIG_ELEMWISE_MOD_CACHE is not None:
        return _CONTIG_ELEMWISE_MOD_CACHE

    kernel_path = _contig_elemwise_path()
    if not os.path.isfile(kernel_path):
        raise FileNotFoundError(f"contig_elemwise.py not found at {kernel_path}")
    spec = importlib.util.spec_from_file_location("_flagos_contig_elemwise", kernel_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create module spec for {kernel_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _CONTIG_ELEMWISE_MOD_CACHE = mod
    return mod


def load_cpy_flat_1d_jit():
    """Load experimental/contig_elemwise.py::cpy_flat_1d_kernel."""
    return unwrap_jit(_load_contig_elemwise_mod().cpy_flat_1d_kernel)


def load_mul_rowbcast_1d_jit():
    """Load experimental/contig_elemwise.py::mul_rowbcast_1d_kernel."""
    return unwrap_jit(_load_contig_elemwise_mod().mul_rowbcast_1d_kernel)


def load_add_rowbcast_1d_jit():
    """Load experimental/contig_elemwise.py::add_rowbcast_1d_kernel."""
    return unwrap_jit(_load_contig_elemwise_mod().add_rowbcast_1d_kernel)


def load_swiglu_split_flat_1d_jit():
    """Load experimental/contig_elemwise.py::swiglu_split_flat_1d_kernel."""
    return unwrap_jit(_load_contig_elemwise_mod().swiglu_split_flat_1d_kernel)


def make_ast_source(
    jit_fn,
    signature: Dict[str, str],
    constexprs: Dict[str, Any],
    attrs: Optional[Dict[Any, Any]] = None,
):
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
    if attrs is not None and "attrs" in init_params:
        kwargs["attrs"] = attrs
    return ASTSource(**kwargs)


def compile_via_triton(
    jit_fn,
    signature: Dict[str, str],
    constexprs: Dict[str, Any],
    target,
    num_warps: int,
    num_stages: int,
    attrs: Optional[Dict[Any, Any]] = None,
    extra_options: Optional[Dict[str, Any]] = None,
):
    """Compile a FlagGems JITFunction strictly via triton.compile(ASTSource(...))."""
    import triton

    src = make_ast_source(jit_fn, signature, constexprs, attrs=attrs)
    compile_params = inspect.signature(triton.compile).parameters
    base_options: Dict[str, Any] = {"num_warps": int(num_warps), "num_stages": int(num_stages)}
    options = dict(base_options)
    if extra_options:
        options.update(extra_options)
    if "options" in compile_params:
        try:
            return triton.compile(src, target=target, options=options)
        except TypeError:
            if extra_options:
                # Gracefully retry without backend-specific option keys (e.g. use_sme on non-CoreX Triton).
                return triton.compile(src, target=target, options=base_options)
            raise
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
    extra_winners = [
        TuneCandidate("bm32_bn64_bk64_w4_s2", {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64}, 4, 2, 32, 64, 64, 32),
        TuneCandidate("bm64_bn64_bk64_w4_s2", {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}, 4, 2, 64, 64, 64, 64),
        TuneCandidate("bm128_bn128_bk64_w8_s2", {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}, 8, 2, 128, 128, 64, 128),
        TuneCandidate("bm256_bn256_bk32_w16_s2", {"BLOCK_M": 256, "BLOCK_N": 256, "BLOCK_K": 32}, 16, 2, 256, 256, 32, 256),
        TuneCandidate("bm256_bn256_bk64_w16_s2", {"BLOCK_M": 256, "BLOCK_N": 256, "BLOCK_K": 64}, 16, 2, 256, 256, 64, 256),
    ]
    fallback = [
        TuneCandidate("bm64_bn64_bk32_w4_s2", {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, 4, 2, 64, 64, 32, 64),
        TuneCandidate("bm128_bn64_bk32_w4_s2", {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32}, 4, 2, 128, 64, 32, 128),
        TuneCandidate("bm64_bn128_bk32_w4_s2", {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32}, 4, 2, 64, 128, 32, 64),
        TuneCandidate("bm128_bn128_bk32_w8_s2", {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, 8, 2, 128, 128, 32, 128),
        TuneCandidate("bm32_bn64_bk32_w4_s2", {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32}, 4, 2, 32, 64, 32, 32),
    ] + extra_winners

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

    cands = get_flaggems_tuned_configs("linear", fallback, conv)
    seen = {c.config_id for c in cands}
    for extra in extra_winners:
        if extra.config_id not in seen:
            seen.add(extra.config_id)
            cands.append(extra)
    return cands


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


def build_all_kernel_specs(
    fg_loaded: bool = True,
    ext_loaded: bool = False,
    use_runtime_dim_shim: bool = True,
) -> List[KernelSpec]:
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
                elif dt_s in ("i32", "i64", "u8"):
                    in_tensors.append(torch.zeros(shape, dtype=torch_dt(dt_s), device="cuda"))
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

        if os.path.isfile(_contig_elemwise_path()):
            specs.append(KernelSpec(
                base_id=f"add_{dt}_rowbcast",
                op="ADD",
                kernel_source="experimental.contig_elemwise::add_rowbcast_1d_kernel",
                loader=load_add_rowbcast_1d_jit,
                signature_builder=(lambda _c, d=dt: {
                    "a_ptr": GGML_TO_TRITON_PTR[d],
                    "b_ptr": GGML_TO_TRITON_PTR[d],
                    "out_ptr": GGML_TO_TRITON_PTR[d],
                    "ne0": "i32",
                    "n_elements": "i32",
                }),
                constexpr_builder=lambda c: dict(c.constexprs),
                role_map={
                    "a_ptr": ("src0", ("ptr",)),
                    "b_ptr": ("src1", ("ptr",)),
                    "out_ptr": ("dst", ("ptr",)),
                    "ne0": ("ne0", ("i32", "i64")),
                    "n_elements": ("nelements", ("i32", "i64")),
                },
                grid_mode="flat_1d",
                contract={
                    "dtype_dst": dt, "dtype_src": [dt, dt],
                    "contiguous": True, "same_shape": False,
                    "max_ne": 2147483647, "variant": "rowbcast",
                },
                tune_group=f"add_{dt}_rowbcast",
                candidates=[
                    TuneCandidate("bs1024_w8", {"BLOCK_SIZE": 1024}, 8, 1, 1, 1, 1, 1024),
                ],
                attrs={(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]], (2,): [["tt.divisibility", 16]]},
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

        if os.path.isfile(_contig_elemwise_path()):
            specs.append(KernelSpec(
                base_id=f"mul_{dt}_rowbcast",
                op="MUL",
                kernel_source="experimental.contig_elemwise::mul_rowbcast_1d_kernel",
                loader=load_mul_rowbcast_1d_jit,
                signature_builder=(lambda _c, d=dt: {
                    "a_ptr": GGML_TO_TRITON_PTR[d],
                    "b_ptr": GGML_TO_TRITON_PTR[d],
                    "out_ptr": GGML_TO_TRITON_PTR[d],
                    "ne0": "i32",
                    "n_elements": "i32",
                }),
                constexpr_builder=lambda c: dict(c.constexprs),
                role_map={
                    "a_ptr": ("src0", ("ptr",)),
                    "b_ptr": ("src1", ("ptr",)),
                    "out_ptr": ("dst", ("ptr",)),
                    "ne0": ("ne0", ("i32", "i64")),
                    "n_elements": ("nelements", ("i32", "i64")),
                },
                grid_mode="flat_1d",
                contract={
                    "dtype_dst": dt, "dtype_src": [dt, dt],
                    "contiguous": True, "same_shape": False,
                    "max_ne": 2147483647, "variant": "rowbcast",
                },
                tune_group=f"mul_{dt}_rowbcast",
                candidates=[
                    TuneCandidate("bs1024_w8", {"BLOCK_SIZE": 1024}, 8, 1, 1, 1, 1, 1024),
                ],
                attrs={(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]], (2,): [["tt.divisibility", 16]]},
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

    # 4. FILL: flag_gems.ops.fill::fill_scalar_func (rank4, f32/f16/i32)
    for dt in ("f32", "f16", "i32"):
        fill_vspec = [("i32", 0)] if dt == "i32" else [("fp32", 0.0)]
        fill_vrole = ["op_param_i32_0"] if dt == "i32" else ["op_param_f32_0"]
        sig_fill, roles_fill = build_pointwise_sig_and_roles(
            in_dtypes=[dt],
            val_specs=fill_vspec,
            out_dtype=dt,
            ndim=4,
            input_sequence=[("tensor", 0), ("scalar", 0)],
            in_roles=["src0"],
            val_roles=fill_vrole,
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
            bench_fn=make_pw_bench([dt], fill_vspec, dt, 4, [("tensor", 0), ("scalar", 0)], 262144),
        ))

    # 5. CPY / CONT / DUP: flat_1d copy+cast (contig_elemwise.py) + _copy_kernel (rank4 all float pairs + i32)
    copy_pairs = [(s, d) for s in ("f32", "f16", "bf16") for d in ("f32", "f16", "bf16")] + [("i32", "i32")]
    if os.path.isfile(_contig_elemwise_path()):
        flat_1d_cands = [
            TuneCandidate("bs1024_w8", {"BLOCK_SIZE": 1024}, 8, 1, 1, 1, 1, 1024),
        ]
        for src_dt, dst_dt in copy_pairs:
            specs.append(KernelSpec(
                base_id=f"cpy_{src_dt}_to_{dst_dt}_flat",
                op="CPY",
                kernel_source="experimental.contig_elemwise::cpy_flat_1d_kernel",
                loader=load_cpy_flat_1d_jit,
                signature_builder=(lambda _c, sdt=src_dt, ddt=dst_dt: {
                    "src_ptr": GGML_TO_TRITON_PTR[sdt],
                    "dst_ptr": GGML_TO_TRITON_PTR[ddt],
                    "n_elements": "i32",
                }),
                constexpr_builder=lambda c: dict(c.constexprs),
                role_map={
                    "src_ptr": ("src0", ("ptr",)),
                    "dst_ptr": ("dst", ("ptr",)),
                    "n_elements": ("nelements", ("i32", "i64")),
                },
                grid_mode="flat_1d",
                contract={
                    "dtype_dst": dst_dt, "dtype_src": [src_dt],
                    "contiguous": True, "same_shape": False, "max_ne": 2147483647, "variant": "flat",
                },
                tune_group=f"cpy_{src_dt}_to_{dst_dt}_flat",
                candidates=flat_1d_cands,
                attrs={(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]},
            ))

    for src_dt, dst_dt in copy_pairs:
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

    # 6. UNARY: silu, sigmoid, softplus (log1p-stable trial), gelu (tanh), gelu_erf (none), relu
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
        if uop_name == "SOFTPLUS" and use_runtime_dim_shim:
            u_loader = lambda: instantiate_softplus_stable_jit(4)
            u_source = f"{mod_name}::{attr_name} (trial: log1p-stable)"
        else:
            u_loader = (lambda mn=mod_name, an=attr_name: instantiate_pointwise_jit(getattr(importlib.import_module(mn), an), 4))
            u_source = f"{mod_name}::{attr_name}"
        specs.append(KernelSpec(
            base_id=f"unary_{uop_name.lower()}_f32_rank4",
            op="UNARY",
            kernel_source=u_source,
            loader=u_loader,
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

    if os.path.isfile(_contig_elemwise_path()):
        specs.append(KernelSpec(
            base_id="swiglu_f32_split_flat",
            op="GLU",
            kernel_source="experimental.contig_elemwise::swiglu_split_flat_1d_kernel",
            loader=load_swiglu_split_flat_1d_jit,
            signature_builder=lambda _c: {
                "gate_ptr": "*fp32",
                "up_ptr": "*fp32",
                "out_ptr": "*fp32",
                "n_elements": "i32",
            },
            constexpr_builder=lambda c: dict(c.constexprs),
            role_map={
                "gate_ptr": ("src0", ("ptr",)),
                "up_ptr": ("src1", ("ptr",)),
                "out_ptr": ("dst", ("ptr",)),
                "n_elements": ("nelements", ("i32", "i64")),
            },
            grid_mode="flat_1d",
            contract={
                "dtype_dst": "f32", "dtype_src": ["f32", "f32"],
                "contiguous": True, "same_shape": True, "max_ne": 2147483647,
                "glu_op": "SWIGLU", "variant": "split_flat",
            },
            tune_group="swiglu_f32_split_flat",
            candidates=[
                TuneCandidate("bs1024_w8", {"BLOCK_SIZE": 1024}, 8, 1, 1, 1, 1, 1024),
            ],
            attrs={(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]], (2,): [["tt.divisibility", 16]]},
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
            def _make_lin_bench(idt=in_dt, odt=out_dt, ek=even_k, shapes=b["bench_shapes"]):
                def _bench(compiled, cand):
                    import torch
                    total_ns = 0
                    for M, N, K in shapes:
                        x = torch.randn((M, K), dtype=torch_dt(idt), device="cuda")
                        w = torch.randn((N, K), dtype=torch_dt(idt), device="cuda")
                        y = torch.empty((M, N), dtype=torch_dt(odt), device="cuda")
                        gx = ((M + cand.tile_m - 1) // cand.tile_m) * ((N + cand.tile_n - 1) // cand.tile_n)
                        if ek:
                            total_ns += do_bench_ns(
                                lambda: compiled[(gx, 1, 1)](x, w, w, y, M, N, K, K, K, N, 0)
                            )
                        else:
                            total_ns += do_bench_ns(
                                lambda: compiled[(gx, 1, 1)](x, w, w, y, M, N, K, K, 1, K, 1, N, 1, 0)
                            )
                    return float(total_ns // max(1, len(shapes)))
                return _bench

            ev_tag = "evenk" if even_k else "genk"
            if even_k:
                lin_sig_builder = (lambda _c, idt=in_dt, odt=out_dt: {
                    "input_ptr": GGML_TO_TRITON_PTR[idt],
                    "weight_ptr": GGML_TO_TRITON_PTR[idt],
                    "bias_ptr": GGML_TO_TRITON_PTR[idt],
                    "output_ptr": GGML_TO_TRITON_PTR[odt],
                    "M": "i32", "N": "i32", "K": "i32",
                    "stride_im": "i32",
                    "stride_wn": "i32",
                    "stride_om": "i32",
                    "stride_bn": "i32",
                })
                lin_ce_builder = (lambda c: {
                    **c.constexprs,
                    "BIAS": False, "GROUP_M": 8, "SPLIT_K": 1, "EVEN_K": True,
                    "stride_ik": 1, "stride_wk": 1, "stride_on": 1,
                })
                lin_role_map = {
                    "input_ptr": ("src1", ("ptr",)),
                    "weight_ptr": ("src0", ("ptr",)),
                    "bias_ptr": ("src0", ("ptr",)),
                    "output_ptr": ("dst", ("ptr",)),
                    "M": ("mm_m", ("i32", "i64")),
                    "N": ("mm_n", ("i32", "i64")),
                    "K": ("mm_k", ("i32", "i64")),
                    "stride_im": ("src1_s1", ("i32", "i64")),
                    "stride_wn": ("src0_s1", ("i32", "i64")),
                    "stride_om": ("dst_s1", ("i32", "i64")),
                    "stride_bn": ("const_i64_0", ("i32", "i64")),
                }
                # CoreX SME pass requires unit inner strides, i32 outer strides,
                # divisibility=4 on ptrs/K/stride_im/stride_wn (valid for any M,N when K%32==0),
                # and use_sme=3 (input_ptr + weight_ptr).
                lin_attrs = {(i,): [["tt.divisibility", 4]] for i in (0, 1, 2, 3, 6, 7, 9)}
                lin_compile_opts = {"use_sme": 3} if in_dt in ("f16", "bf16", "f32") else None
            else:
                lin_sig_builder = (lambda _c, idt=in_dt, odt=out_dt: {
                    "input_ptr": GGML_TO_TRITON_PTR[idt],
                    "weight_ptr": GGML_TO_TRITON_PTR[idt],
                    "bias_ptr": GGML_TO_TRITON_PTR[idt],
                    "output_ptr": GGML_TO_TRITON_PTR[odt],
                    "M": "i32", "N": "i32", "K": "i32",
                    "stride_im": "i64", "stride_ik": "i64",
                    "stride_wn": "i64", "stride_wk": "i64",
                    "stride_om": "i64", "stride_on": "i64",
                    "stride_bn": "i64",
                })
                lin_ce_builder = (lambda c: {
                    **c.constexprs, "BIAS": False, "GROUP_M": 8, "SPLIT_K": 1, "EVEN_K": False,
                })
                lin_role_map = {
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
                }
                lin_attrs = None
                lin_compile_opts = None

            specs.append(KernelSpec(
                base_id=f"linear_{in_dt}_out_{out_dt}_{ev_tag}_{b['name']}",
                op="MUL_MAT",
                kernel_source="flag_gems.runtime.backend._iluvatar.ops.linear::linear_kernel",
                loader=lambda: unwrap_jit(importlib.import_module("flag_gems.runtime.backend._iluvatar.ops.linear").linear_kernel),
                signature_builder=lin_sig_builder,
                constexpr_builder=lin_ce_builder,
                role_map=lin_role_map,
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
                attrs=lin_attrs,
                compile_options=lin_compile_opts,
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

    # 12b. MUL_MAT (Q4_0 dense small-batch FP16-VALU decode, M=1..4):
    #      experimental/mentor_w4a16_words.py::w4a16_dense_fp16_valu_kernel
    if os.path.isfile(_mentor_w4a16_words_path()):
        dense_m_buckets = [
            ("m1", 1, {"min_m": 1, "max_m": 1}),
            ("m2", 2, {"min_m": 2, "max_m": 2}),
            ("m4", 4, {"min_m": 3, "max_m": 4}),
        ]
        dense_k_buckets = [
            (
                "k1024",
                True,
                1024,
                [
                    (8, 128, 32, 4, True),
                    (8, 128, 32, 2, True),
                    (16, 128, 32, 4, True),
                ],
                [(2560, 4096), (4096, 4096)],
            ),
            (
                "gen",
                False,
                32,
                [
                    (8, 128, 32, 4, True),
                    (8, 128, 32, 2, True),
                    (16, 64, 16, 4, True),
                ],
                [(4096, 2560), (9728, 2560), (2560, 9728)],
            ),
        ]
        for mtag, batch_m, sbucket in dense_m_buckets:
            for ktag, k_div, tile_k, cfg_rows, bench_shapes in dense_k_buckets:
                dense_cands = [
                    TuneCandidate(
                        f"bn{bn}_w{words}_nw{nw}_ef{1 if ef else 0}",
                        {"BN": bn, "WORDS": words, "GROUPS": groups, "USE_EVICT_FIRST": ef},
                        nw,
                        1,
                        tile_m=batch_m,
                        tile_n=bn,
                        tile_k=tile_k,
                        block_elems=bn,
                    )
                    for bn, words, groups, nw, ef in cfg_rows
                ]

                def _make_dense_w4_bench(bm=batch_m, shapes=bench_shapes):
                    def _bench(compiled, cand):
                        import torch
                        total_ns = 0
                        for N, K in shapes:
                            k_words = K // 8
                            k_grp = K // 32
                            x = torch.randn((bm, K), dtype=torch.float32, device="cuda")
                            w = torch.randint(0, 0x7FFFFFFF, (N, k_words), dtype=torch.int32, device="cuda")
                            s = torch.ones((N, k_grp), dtype=torch.float16, device="cuda")
                            y = torch.empty((bm, N), dtype=torch.float32, device="cuda")
                            gx = (N + cand.tile_n - 1) // cand.tile_n
                            total_ns += do_bench_ns(lambda: compiled[(gx, 1, 1)](
                                x, w, s, y, bm, N, K, K, k_words, k_grp, N,
                            ))
                        return float(total_ns // max(1, len(shapes)))
                    return _bench

                specs.append(KernelSpec(
                    base_id=f"w4a16_dense_fp16_q4_0_{mtag}_{ktag}",
                    op="MUL_MAT",
                    kernel_source="experimental.mentor_w4a16_words::w4a16_dense_fp16_valu_kernel",
                    loader=load_mentor_w4a16_dense_fp16_jit,
                    signature_builder=lambda _c: {
                        "X": "*fp32",
                        "W": "*i32",
                        "S": "*fp16",
                        "Y": "*fp32",
                        "M": "i32",
                        "N": "i32",
                        "K": "i32",
                        "stride_am": "i64",
                        "stride_wn": "i64",
                        "stride_sn": "i64",
                        "stride_cm": "i64",
                    },
                    constexpr_builder=(lambda c, bm=batch_m, kdiv=k_div: {
                        **c.constexprs,
                        "BATCH_M": bm,
                        "K_DIVISIBLE": kdiv,
                    }),
                    role_map={
                        "X": ("src1", ("ptr",)),
                        "W": ("src0", ("ptr",)),
                        "S": ("moe_b_scale_ptr", ("ptr",)),
                        "Y": ("dst", ("ptr",)),
                        "M": ("mm_m", ("i32", "i64")),
                        "N": ("mm_n", ("i32", "i64")),
                        "K": ("mm_k", ("i32", "i64")),
                        "stride_am": ("src1_s1", ("i64", "i32")),
                        "stride_wn": ("src0_s1", ("i64", "i32")),
                        "stride_sn": ("moe_b_scale_sn", ("i64", "i32")),
                        "stride_cm": ("dst_s1", ("i64", "i32")),
                    },
                    grid_mode="mv_1d",
                    contract={
                        "dtype_dst": "f32",
                        "dtype_src": ["q4_0", "f32"],
                        "contiguous": False,
                        "same_shape": False,
                        "max_ne": 2147483647,
                        "variant": "wna16_dense_fp16",
                        "quant_bits": 4,
                        "group_size": 32,
                        "even_k": 1 if k_div else 0,
                        "shape_bucket": sbucket,
                    },
                    tune_group=f"w4a16_dense_fp16_q4_0_{mtag}_{ktag}",
                    candidates=dense_cands,
                    bench_fn=_make_dense_w4_bench(),
                    optional_dropped_params=("M", "stride_am", "stride_cm"),
                ))

    # 12c. MUL_MAT (Q4_0 -> FP16 workspace dequant for 2-step prefill):
    #      experimental/q4_0_dequant_f16.py::dequant_q4_0_to_f16_kernel
    if os.path.isfile(_q4_0_dequant_f16_path()):
        deq_buckets = [
            (
                "evenk",
                True,
                [
                    (32, 128, 8, 2, True),
                    (16, 128, 4, 2, True),
                    (16, 128, 4, 1, True),
                ],
                [(1024, 2560), (4096, 2560), (2560, 4096), (9728, 2560), (2560, 9728)],
            ),
            (
                "genk",
                False,
                [
                    (32, 128, 8, 2, True),
                    (16, 128, 4, 2, True),
                    (16, 64, 4, 2, True),
                ],
                [(4096, 2560), (2560, 640)],
            ),
        ]
        for ktag, even_k, cfg_rows, bench_shapes in deq_buckets:
            deq_cands = [
                TuneCandidate(
                    f"bn{bn}_bk{bk}_w{nw}_s{ns}_ev{1 if ef else 0}",
                    {
                        "BN": bn,
                        "BK": bk,
                        "BK_HALF": bk // 2,
                        "NUM_GROUPS": bk // 32,
                        "USE_EVICT_FIRST": ef,
                    },
                    nw,
                    ns,
                    tile_m=1,
                    tile_n=bn,
                    tile_k=bk,
                    block_elems=bn,
                )
                for bn, bk, nw, ns, ef in cfg_rows
            ]

            def _make_deq_bench(shapes=bench_shapes):
                def _bench(compiled, cand):
                    import torch
                    total_ns = 0
                    for N, K in shapes:
                        w_u8 = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device="cuda")
                        s = torch.ones((N, K // 32), dtype=torch.float16, device="cuda")
                        out_f16 = torch.empty((N, K), dtype=torch.float16, device="cuda")
                        gx = (N + cand.tile_n - 1) // cand.tile_n
                        gy = (K + cand.tile_k - 1) // cand.tile_k
                        total_ns += do_bench_ns(lambda: compiled[(gx, gy, 1)](
                            w_u8, s, out_f16, N, K, K // 2, K // 32, K,
                        ))
                    return float(total_ns // max(1, len(shapes)))
                return _bench

            specs.append(KernelSpec(
                base_id=f"dequant_q4_0_f16_{ktag}",
                op="MUL_MAT",
                kernel_source="experimental.q4_0_dequant_f16::dequant_q4_0_to_f16_kernel",
                loader=load_q4_0_dequant_f16_jit,
                signature_builder=lambda _c: {
                    "W_u8": "*u8",
                    "S": "*fp16",
                    "Out_f16": "*fp16",
                    "N": "i32",
                    "K": "i32",
                    "stride_wn": "i64",
                    "stride_sn": "i64",
                    "stride_on": "i64",
                },
                constexpr_builder=(lambda c, ek=even_k: {
                    **c.constexprs,
                    "EVEN_K": ek,
                }),
                role_map={
                    "W_u8": ("src0", ("ptr",)),
                    "S": ("moe_b_scale_ptr", ("ptr",)),
                    "Out_f16": ("dst", ("ptr",)),
                    "N": ("mm_n", ("i32", "i64")),
                    "K": ("mm_k", ("i32", "i64")),
                    "stride_wn": ("src0_s1", ("i64", "i32")),
                    "stride_sn": ("moe_b_scale_sn", ("i64", "i32")),
                    "stride_on": ("dst_s1", ("i64", "i32")),
                },
                grid_mode="dequant_q4_2d",
                contract={
                    "dtype_dst": "f16",
                    "dtype_src": ["q4_0"],
                    "contiguous": False,
                    "same_shape": False,
                    "max_ne": 2147483647,
                    "variant": "dequant_q4_0_f16",
                    "quant_bits": 4,
                    "group_size": 32,
                    "even_k": 1 if even_k else 0,
                },
                tune_group=f"dequant_q4_0_f16_{ktag}",
                candidates=deq_cands,
                bench_fn=_make_deq_bench(),
                optional_dropped_params=("K",),
            ))

    # 12d. MUL_MAT (F16/BF16 small-batch weight-sharing decode GEMV, M=1..2):
    #      experimental/f16_mv_small_m.py::mv_ws_valu_kernel
    if os.path.isfile(_f16_mv_small_m_path()):
        mv_ws_table = [
            (
                1,
                "evenk",
                True,
                [(2, 512, 4, 2), (1, 256, 2, 2), (16, 64, 4, 2)],
                [(1024, 2560), (4096, 2560), (2560, 4096), (9728, 2560), (2560, 9728)],
                ("M", "stride_xm", "stride_ym"),
            ),
            (
                1,
                "genk",
                False,
                [(2, 256, 4, 2), (1, 256, 2, 2), (16, 64, 4, 2)],
                [(4096, 2560), (2560, 640)],
                ("M", "stride_xm", "stride_ym"),
            ),
            (
                2,
                "evenk",
                True,
                [(16, 256, 8, 2), (8, 256, 8, 2), (8, 256, 8, 3)],
                [(1024, 2560), (4096, 2560), (2560, 4096), (9728, 2560), (2560, 9728)],
                ("M",),
            ),
            (
                2,
                "genk",
                False,
                [(16, 256, 8, 2), (8, 256, 8, 2), (8, 128, 4, 2)],
                [(4096, 2560), (2560, 640)],
                ("M",),
            ),
        ]
        for w_dt in ("f16", "bf16"):
            for batch_m, ktag, even_k, cfg_rows, bench_shapes, opt_drop in mv_ws_table:
                mv_ws_cands = [
                    TuneCandidate(
                        f"bn{bn}_bk{bk}_w{nw}_s{ns}",
                        {"BN": bn, "BK": bk, "USE_EVICT_FIRST": True},
                        nw,
                        ns,
                        tile_m=batch_m,
                        tile_n=bn,
                        tile_k=bk,
                        block_elems=bk,
                    )
                    for bn, bk, nw, ns in cfg_rows
                ]

                def _make_mv_ws_bench(dt_s=w_dt, bm=batch_m, shapes=bench_shapes):
                    def _bench(compiled, cand):
                        import torch
                        total_ns = 0
                        for N, K in shapes:
                            w = torch.randn((N, K), dtype=torch_dt(dt_s), device="cuda")
                            x = torch.randn((bm, K), dtype=torch.float32, device="cuda")
                            y = torch.empty((bm, N), dtype=torch.float32, device="cuda")
                            gx = (N + cand.tile_n - 1) // cand.tile_n
                            total_ns += do_bench_ns(lambda: compiled[(gx, 1, 1)](
                                w, x, y, bm, N, K, K, K, N,
                            ))
                        return float(total_ns // max(1, len(shapes)))
                    return _bench

                specs.append(KernelSpec(
                    base_id=f"mv_ws_{w_dt}_f32_m{batch_m}_{ktag}",
                    op="MUL_MAT",
                    kernel_source="experimental.f16_mv_small_m::mv_ws_valu_kernel",
                    loader=load_f16_mv_small_m_jit,
                    signature_builder=(lambda _c, dt_s=w_dt: {
                        "W": GGML_TO_TRITON_PTR[dt_s],
                        "X": "*fp32",
                        "Y": "*fp32",
                        "M": "i32",
                        "N": "i32",
                        "K": "i32",
                        "stride_wn": "i64",
                        "stride_xm": "i64",
                        "stride_ym": "i64",
                    }),
                    constexpr_builder=(lambda c, bm=batch_m, ek=even_k: {
                        **c.constexprs,
                        "BATCH_M": bm,
                        "EVEN_K": ek,
                    }),
                    role_map={
                        "W": ("src0", ("ptr",)),
                        "X": ("src1", ("ptr",)),
                        "Y": ("dst", ("ptr",)),
                        "M": ("mm_m", ("i32", "i64")),
                        "N": ("mm_n", ("i32", "i64")),
                        "K": ("mm_k", ("i32", "i64")),
                        "stride_wn": ("src0_s1", ("i64", "i32")),
                        "stride_xm": ("src1_s1", ("i64", "i32")),
                        "stride_ym": ("dst_s1", ("i64", "i32")),
                    },
                    grid_mode="mv_1d",
                    contract={
                        "dtype_dst": "f32",
                        "dtype_src": [w_dt, "f32"],
                        "contiguous": False,
                        "same_shape": False,
                        "max_ne": 2147483647,
                        "variant": "mv_ws",
                        "even_k": 1 if even_k else 0,
                        "shape_bucket": {"min_m": batch_m, "max_m": batch_m},
                    },
                    tune_group=f"mv_ws_{w_dt}_f32_m{batch_m}_{ktag}",
                    candidates=mv_ws_cands,
                    bench_fn=_make_mv_ws_bench(),
                    optional_dropped_params=opt_drop,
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

    # 15b. FLASH_ATTN_EXT (Masked Split-KV decode Q_CTX=1..8):
    #      experimental/masked_attn_decode_splitk.py::{masked_attn_decode_splitk_kernel, masked_attn_decode_reduce_kernel}
    if os.path.isfile(_masked_attn_decode_splitk_path()):
        mdec_cands_le128 = [
            TuneCandidate("bkv64_w4_s1", {"BLOCK_KV": 64}, 4, 1, 1, 64, 1, 64),
            TuneCandidate("bkv32_w4_s1", {"BLOCK_KV": 32}, 4, 1, 1, 32, 1, 32),
            TuneCandidate("bkv128_w4_s1", {"BLOCK_KV": 128}, 4, 1, 1, 128, 1, 128),
            TuneCandidate("bkv64_w2_s1", {"BLOCK_KV": 64}, 2, 1, 1, 64, 1, 64),
            TuneCandidate("bkv32_w2_s1", {"BLOCK_KV": 32}, 2, 1, 1, 32, 1, 32),
            TuneCandidate("bkv128_w2_s1", {"BLOCK_KV": 128}, 2, 1, 1, 128, 1, 128),
        ]
        mdec_cands_256 = [
            TuneCandidate("bkv32_w4_s1", {"BLOCK_KV": 32}, 4, 1, 1, 32, 1, 32),
            TuneCandidate("bkv16_w4_s1", {"BLOCK_KV": 16}, 4, 1, 1, 16, 1, 16),
            TuneCandidate("bkv32_w2_s1", {"BLOCK_KV": 32}, 2, 1, 1, 32, 1, 32),
        ]
        for kv_dt in ("f16", "bf16", "f32"):
            split_ks = (1, 4, 8, 16, 32) if kv_dt == "f16" else (1, 8, 16)
            for head_dim in (64, 128, 256):
                if kv_dt in ("bf16", "f32") and head_dim == 256:
                    continue
                mdec_cands = mdec_cands_256 if head_dim == 256 else mdec_cands_le128
                for group_head in (1, 2, 4, 8):
                    if kv_dt == "f32" and group_head == 8:
                        continue
                    for split_k in split_ks:
                        for has_mask in (False, True):
                            mask_dts = ("f16", "f32") if has_mask else (kv_dt,)
                            for m_dt in mask_dts:
                                if kv_dt == "bf16" and has_mask and m_dt == "f32":
                                    continue
                                m_tag = f"m{m_dt}" if has_mask else "nomask"
                                dtype_src = ["f32", kv_dt, kv_dt, m_dt] if has_mask else ["f32", kv_dt, kv_dt]
                                do_bench_this = (
                                    kv_dt == "f16"
                                    and head_dim == 128
                                    and group_head in (2, 4)
                                    and m_dt == "f16"
                                )

                                def _make_mdec_bench(kdt=kv_dt, mdt=m_dt, hd=head_dim, gh=group_head,
                                                     sk=split_k, hm=has_mask):
                                    def _bench(compiled, cand):
                                        import torch
                                        hq = 32 if gh == 4 else (16 if gh <= 16 else gh)
                                        hkv = hq // gh
                                        q_ctx = 1
                                        kv = 16384 if sk >= 16 else 4096
                                        q = torch.randn((1, hq, q_ctx, hd), dtype=torch.float32, device="cuda")
                                        k = torch.randn((1, hkv, kv, hd), dtype=torch_dt(kdt), device="cuda")
                                        v = torch.randn((1, hkv, kv, hd), dtype=torch_dt(kdt), device="cuda")
                                        if hm:
                                            mask_t = torch.zeros((1, 1, q_ctx, kv), dtype=torch_dt(mdt), device="cuda")
                                        else:
                                            mask_t = torch.empty((1,), dtype=torch_dt(mdt), device="cuda")
                                        op = torch.empty((q_ctx * hq, sk, hd), dtype=torch.float32, device="cuda")
                                        lp = torch.empty((q_ctx * hq, sk), dtype=torch.float32, device="cuda")
                                        mp = torch.empty((q_ctx * hq, sk), dtype=torch.float32, device="cuda")
                                        sm = 1.0 / math.sqrt(hd)
                                        return float(do_bench_ns(lambda: compiled[(sk, q_ctx * hq, 1)](
                                            q, k, v, mask_t, sm, op, lp, mp,
                                            hq * q_ctx * hd, q_ctx * hd, hd,
                                            hkv * kv * hd, kv * hd, hd,
                                            hkv * kv * hd, kv * hd, hd,
                                            0, 0, kv if hm else 0, 1 if hm else 0,
                                            1, hq, q_ctx, kv,
                                        )))
                                    return _bench

                                specs.append(KernelSpec(
                                    base_id=f"attn_masked_decode_splitk_{kv_dt}_{m_tag}_d{head_dim}_g{group_head}_sk{split_k}",
                                    op="FLASH_ATTN_EXT",
                                    kernel_source="experimental.masked_attn_decode_splitk::masked_attn_decode_splitk_kernel",
                                    loader=load_masked_attn_decode_splitk_jit,
                                    signature_builder=(lambda _c, kdt=kv_dt, mdt=m_dt: {
                                        "Q": "*fp32",
                                        "K": GGML_TO_TRITON_PTR[kdt],
                                        "V": GGML_TO_TRITON_PTR[kdt],
                                        "Mask": GGML_TO_TRITON_PTR[mdt],
                                        "sm_scale": "fp32",
                                        "Out_partial": "*fp32",
                                        "L_partial": "*fp32",
                                        "M_partial": "*fp32",
                                        "stride_q_b": "i64",
                                        "stride_q_h": "i64",
                                        "stride_q_s": "i64",
                                        "stride_k_b": "i64",
                                        "stride_k_h": "i64",
                                        "stride_k_s": "i64",
                                        "stride_v_b": "i64",
                                        "stride_v_h": "i64",
                                        "stride_v_s": "i64",
                                        "stride_m_b": "i64",
                                        "stride_m_h": "i64",
                                        "stride_m_q": "i64",
                                        "stride_m_kv": "i64",
                                        "Z": "i32",
                                        "q_head_num": "i32",
                                        "Q_CTX": "i32",
                                        "KV_CTX": "i32",
                                    }),
                                    constexpr_builder=(lambda c, gh=group_head, sk=split_k, hd=head_dim, hm=has_mask: {
                                        **c.constexprs,
                                        "GROUP_HEAD": gh,
                                        "SPLIT_K": sk,
                                        "HEAD_DIM": hd,
                                        "HAS_ATTN_MASK": hm,
                                    }),
                                    role_map={
                                        "Q": ("src0", ("ptr",)),
                                        "K": ("src1", ("ptr",)),
                                        "V": ("src2", ("ptr",)),
                                        "Mask": ("src3" if has_mask else "src0", ("ptr",)),
                                        "sm_scale": ("attn_sm_scale", ("f32",)),
                                        "Out_partial": ("attn_partial_out_ptr", ("ptr",)),
                                        "L_partial": ("attn_partial_l_ptr", ("ptr",)),
                                        "M_partial": ("attn_partial_m_ptr", ("ptr",)),
                                        "stride_q_b": ("src0_s3", ("i64", "i32")),
                                        "stride_q_h": ("src0_s2", ("i64", "i32")),
                                        "stride_q_s": ("src0_s1", ("i64", "i32")),
                                        "stride_k_b": ("src1_s3", ("i64", "i32")),
                                        "stride_k_h": ("src1_s2", ("i64", "i32")),
                                        "stride_k_s": ("src1_s1", ("i64", "i32")),
                                        "stride_v_b": ("src2_s3", ("i64", "i32")),
                                        "stride_v_h": ("src2_s2", ("i64", "i32")),
                                        "stride_v_s": ("src2_s1", ("i64", "i32")),
                                        "stride_m_b": ("src3_s3", ("i64", "i32")),
                                        "stride_m_h": ("src3_s2", ("i64", "i32")),
                                        "stride_m_q": ("src3_s1", ("i64", "i32")),
                                        "stride_m_kv": ("src3_s0", ("i64", "i32")),
                                        "Z": ("attn_z", ("i32", "i64")),
                                        "q_head_num": ("attn_q_heads", ("i32", "i64")),
                                        "Q_CTX": ("attn_q_ctx", ("i32", "i64")),
                                        "KV_CTX": ("attn_kv_ctx", ("i32", "i64")),
                                    },
                                    grid_mode="attn_masked_decode_2d",
                                    contract={
                                        "dtype_dst": "f32",
                                        "dtype_src": dtype_src,
                                        "contiguous": False,
                                        "same_shape": False,
                                        "max_ne": 2147483647,
                                        "head_dim": head_dim,
                                        "group_head": group_head,
                                        "split_k": split_k,
                                        "has_mask": 1 if has_mask else 0,
                                        "variant": "masked_decode_splitk",
                                    },
                                    tune_group=f"attn_masked_decode_splitk_{kv_dt}_{m_tag}_d{head_dim}_g{group_head}_sk{split_k}",
                                    candidates=mdec_cands,
                                    bench_fn=_make_mdec_bench() if do_bench_this else None,
                                    optional_dropped_params=() if has_mask else (
                                        "Mask", "stride_m_b", "stride_m_h", "stride_m_q", "stride_m_kv",
                                    ),
                                ))

        # 15c. FLASH_ATTN_EXT GQA-grouped masked Split-KV decode (Q_CTX=1..8, GROUP_HEAD in {2,4,8}, F16/BF16 KV):
        #      experimental/masked_attn_decode_splitk.py::masked_attn_decode_gqa_splitk_kernel
        gqa_cands_le128 = [
            TuneCandidate("bkv32_w2_s1", {"BLOCK_KV": 32}, 2, 1, 1, 32, 1, 32),
            TuneCandidate("bkv32_w4_s1", {"BLOCK_KV": 32}, 4, 1, 1, 32, 1, 32),
            TuneCandidate("bkv64_w2_s1", {"BLOCK_KV": 64}, 2, 1, 1, 64, 1, 64),
            TuneCandidate("bkv64_w4_s1", {"BLOCK_KV": 64}, 4, 1, 1, 64, 1, 64),
        ]
        gqa_cands_256 = [
            TuneCandidate("bkv32_w2_s1", {"BLOCK_KV": 32}, 2, 1, 1, 32, 1, 32),
            TuneCandidate("bkv32_w4_s1", {"BLOCK_KV": 32}, 4, 1, 1, 32, 1, 32),
            TuneCandidate("bkv16_w4_s1", {"BLOCK_KV": 16}, 4, 1, 1, 16, 1, 16),
        ]
        for kv_dt in ("f16", "bf16"):
            for head_dim in (64, 128, 256):
                if kv_dt == "bf16" and head_dim == 256:
                    continue
                gqa_cands = gqa_cands_256 if head_dim == 256 else gqa_cands_le128
                split_ks = (1, 4, 8, 16, 32, 64, 128) if (kv_dt == "f16" and head_dim <= 128) else (1, 8, 16, 32, 64)
                for group_head in (2, 4, 8):
                    for split_k in split_ks:
                        for has_mask in (False, True):
                            mask_dts = ("f16", "f32") if (has_mask and kv_dt == "f16") else (("f16",) if has_mask else (kv_dt,))
                            for m_dt in mask_dts:
                                m_tag = f"m{m_dt}" if has_mask else "nomask"
                                dtype_src = ["f32", kv_dt, kv_dt, m_dt] if has_mask else ["f32", kv_dt, kv_dt]
                                do_bench_this = (
                                    kv_dt == "f16"
                                    and head_dim == 128
                                    and group_head in (2, 4)
                                    and m_dt == "f16"
                                )

                                def _make_gqa_mdec_bench(kdt=kv_dt, mdt=m_dt, hd=head_dim, gh=group_head,
                                                         sk=split_k, hm=has_mask):
                                    def _bench(compiled, cand):
                                        import torch
                                        hq = 32 if gh == 4 else (16 if gh <= 16 else gh)
                                        hkv = hq // gh
                                        q_ctx = 1
                                        kv = 16384 if sk >= 32 else 4096
                                        q = torch.randn((1, hq, q_ctx, hd), dtype=torch.float32, device="cuda")
                                        k = torch.randn((1, hkv, kv, hd), dtype=torch_dt(kdt), device="cuda")
                                        v = torch.randn((1, hkv, kv, hd), dtype=torch_dt(kdt), device="cuda")
                                        if hm:
                                            mask_t = torch.zeros((1, 1, q_ctx, kv), dtype=torch_dt(mdt), device="cuda")
                                        else:
                                            mask_t = torch.empty((1,), dtype=torch_dt(mdt), device="cuda")
                                        op = torch.empty((q_ctx * hq, sk, hd), dtype=torch.float32, device="cuda")
                                        lp = torch.empty((q_ctx * hq, sk), dtype=torch.float32, device="cuda")
                                        mp = torch.empty((q_ctx * hq, sk), dtype=torch.float32, device="cuda")
                                        sm = 1.0 / math.sqrt(hd)
                                        return float(do_bench_ns(lambda: compiled[(sk, q_ctx * hkv, 1)](
                                            q, k, v, mask_t, sm, op, lp, mp,
                                            hq * q_ctx * hd, q_ctx * hd, hd,
                                            hkv * kv * hd, kv * hd, hd,
                                            hkv * kv * hd, kv * hd, hd,
                                            0, kv if hm else 0, 1 if hm else 0,
                                            1, hkv, q_ctx, kv,
                                        )))
                                    return _bench

                                specs.append(KernelSpec(
                                    base_id=f"attn_masked_decode_gqa_splitk_{kv_dt}_{m_tag}_d{head_dim}_g{group_head}_sk{split_k}",
                                    op="FLASH_ATTN_EXT",
                                    kernel_source="experimental.masked_attn_decode_splitk::masked_attn_decode_gqa_splitk_kernel",
                                    loader=load_masked_attn_decode_gqa_splitk_jit,
                                    signature_builder=(lambda _c, kdt=kv_dt, mdt=m_dt: {
                                        "Q": "*fp32",
                                        "K": GGML_TO_TRITON_PTR[kdt],
                                        "V": GGML_TO_TRITON_PTR[kdt],
                                        "Mask": GGML_TO_TRITON_PTR[mdt],
                                        "sm_scale": "fp32",
                                        "Out_partial": "*fp32",
                                        "L_partial": "*fp32",
                                        "M_partial": "*fp32",
                                        "stride_q_b": "i64",
                                        "stride_q_h": "i64",
                                        "stride_q_s": "i64",
                                        "stride_k_b": "i64",
                                        "stride_k_h": "i64",
                                        "stride_k_s": "i64",
                                        "stride_v_b": "i64",
                                        "stride_v_h": "i64",
                                        "stride_v_s": "i64",
                                        "stride_m_b": "i64",
                                        "stride_m_q": "i64",
                                        "stride_m_kv": "i64",
                                        "Z": "i32",
                                        "kv_head_num": "i32",
                                        "Q_CTX": "i32",
                                        "KV_CTX": "i32",
                                    }),
                                    constexpr_builder=(lambda c, gh=group_head, sk=split_k, hd=head_dim, hm=has_mask: {
                                        "GROUP_HEAD": gh,
                                        "SPLIT_K": sk,
                                        "HEAD_DIM": hd,
                                        "BLOCK_KV": c.constexprs["BLOCK_KV"],
                                        "HAS_ATTN_MASK": hm,
                                    }),
                                    role_map={
                                        "Q": ("src0", ("ptr",)),
                                        "K": ("src1", ("ptr",)),
                                        "V": ("src2", ("ptr",)),
                                        "Mask": ("src3", ("ptr",)),
                                        "sm_scale": ("attn_sm_scale", ("f32",)),
                                        "Out_partial": ("attn_partial_out_ptr", ("ptr",)),
                                        "L_partial": ("attn_partial_l_ptr", ("ptr",)),
                                        "M_partial": ("attn_partial_m_ptr", ("ptr",)),
                                        "stride_q_b": ("src0_s3", ("i64", "i32")),
                                        "stride_q_h": ("src0_s2", ("i64", "i32")),
                                        "stride_q_s": ("src0_s1", ("i64", "i32")),
                                        "stride_k_b": ("src1_s3", ("i64", "i32")),
                                        "stride_k_h": ("src1_s2", ("i64", "i32")),
                                        "stride_k_s": ("src1_s1", ("i64", "i32")),
                                        "stride_v_b": ("src2_s3", ("i64", "i32")),
                                        "stride_v_h": ("src2_s2", ("i64", "i32")),
                                        "stride_v_s": ("src2_s1", ("i64", "i32")),
                                        "stride_m_b": ("src3_s3", ("i64", "i32")),
                                        "stride_m_q": ("src3_s1", ("i64", "i32")),
                                        "stride_m_kv": ("src3_s0", ("i64", "i32")),
                                        "Z": ("attn_z", ("i32", "i64")),
                                        "kv_head_num": ("attn_kv_heads", ("i32", "i64")),
                                        "Q_CTX": ("attn_q_ctx", ("i32", "i64")),
                                        "KV_CTX": ("attn_kv_ctx", ("i32", "i64")),
                                    },
                                    grid_mode="attn_masked_decode_gqa_2d",
                                    contract={
                                        "dtype_dst": "f32",
                                        "dtype_src": dtype_src,
                                        "contiguous": False,
                                        "same_shape": False,
                                        "max_ne": 2147483647,
                                        "head_dim": head_dim,
                                        "group_head": group_head,
                                        "split_k": split_k,
                                        "has_mask": 1 if has_mask else 0,
                                        "variant": "masked_decode_gqa_splitk",
                                    },
                                    tune_group=f"attn_masked_decode_gqa_splitk_{kv_dt}_{m_tag}_d{head_dim}_g{group_head}_sk{split_k}",
                                    candidates=gqa_cands,
                                    bench_fn=_make_gqa_mdec_bench() if do_bench_this else None,
                                    optional_dropped_params=() if has_mask else (
                                        "Mask", "stride_m_b", "stride_m_q", "stride_m_kv",
                                    ),
                                ))

        for head_dim in (64, 128, 256):
            for split_k in (1, 4, 8, 16, 32, 64, 128):
                specs.append(KernelSpec(
                    base_id=f"attn_masked_decode_reduce_d{head_dim}_sk{split_k}",
                    op="FLASH_ATTN_EXT",
                    kernel_source="experimental.masked_attn_decode_splitk::masked_attn_decode_reduce_kernel",
                    loader=load_masked_attn_decode_reduce_jit,
                    signature_builder=lambda _c: {
                        "Out_partial": "*fp32",
                        "L_partial": "*fp32",
                        "M_partial": "*fp32",
                        "Out": "*fp32",
                        "stride_o_b": "i64",
                        "stride_o_h": "i64",
                        "stride_o_s": "i64",
                        "Z": "i32",
                        "q_head_num": "i32",
                        "Q_CTX": "i32",
                    },
                    constexpr_builder=(lambda _c, sk=split_k, hd=head_dim: {
                        "SPLIT_K": sk,
                        "HEAD_DIM": hd,
                    }),
                    role_map={
                        "Out_partial": ("attn_partial_out_ptr", ("ptr",)),
                        "L_partial": ("attn_partial_l_ptr", ("ptr",)),
                        "M_partial": ("attn_partial_m_ptr", ("ptr",)),
                        "Out": ("dst", ("ptr",)),
                        "stride_o_b": ("dst_s3", ("i64", "i32")),
                        "stride_o_h": ("dst_s1", ("i64", "i32")),
                        "stride_o_s": ("dst_s2", ("i64", "i32")),
                        "Z": ("attn_z", ("i32", "i64")),
                        "q_head_num": ("attn_q_heads", ("i32", "i64")),
                        "Q_CTX": ("attn_q_ctx", ("i32", "i64")),
                    },
                    grid_mode="attn_masked_reduce_1d",
                    contract={
                        "dtype_dst": "f32",
                        "dtype_src": ["f32"],
                        "contiguous": False,
                        "same_shape": False,
                        "max_ne": 2147483647,
                        "head_dim": head_dim,
                        "split_k": split_k,
                        "variant": "masked_decode_reduce",
                    },
                    tune_group=f"attn_masked_decode_reduce_d{head_dim}_sk{split_k}",
                    candidates=[TuneCandidate("w4_s1", {}, 4, 1, 1, head_dim, 1, head_dim)],
                    optional_dropped_params=("Q_CTX",),
                ))

        # 15d. FLASH_ATTN_EXT NaN-safe, tile-skipping prefill FlashAttention:
        #      experimental/masked_attn_decode_splitk.py::masked_attn_prefill_kernel
        mprefill_cands_le128 = [
            TuneCandidate("bm64_bn64_w4_s1", {"BLOCK_M": 64, "BLOCK_N": 64}, 4, 1, 64, 64, 1, 64),
            TuneCandidate("bm128_bn64_w4_s1", {"BLOCK_M": 128, "BLOCK_N": 64}, 4, 1, 128, 64, 1, 128),
            TuneCandidate("bm128_bn64_w8_s1", {"BLOCK_M": 128, "BLOCK_N": 64}, 8, 1, 128, 64, 1, 128),
            TuneCandidate("bm64_bn128_w4_s1", {"BLOCK_M": 64, "BLOCK_N": 128}, 4, 1, 64, 128, 1, 64),
            TuneCandidate("bm128_bn128_w8_s1", {"BLOCK_M": 128, "BLOCK_N": 128}, 8, 1, 128, 128, 1, 128),
            TuneCandidate("bm32_bn64_w2_s1", {"BLOCK_M": 32, "BLOCK_N": 64}, 2, 1, 32, 64, 1, 32),
        ]
        mprefill_cands_256 = [
            TuneCandidate("bm64_bn32_w4_s1", {"BLOCK_M": 64, "BLOCK_N": 32}, 4, 1, 64, 32, 1, 64),
            TuneCandidate("bm32_bn32_w4_s1", {"BLOCK_M": 32, "BLOCK_N": 32}, 4, 1, 32, 32, 1, 32),
            TuneCandidate("bm64_bn64_w4_s1", {"BLOCK_M": 64, "BLOCK_N": 64}, 4, 1, 64, 64, 1, 64),
        ]
        for kv_dt in ("f16", "bf16", "f32"):
            for head_dim in (64, 128, 256):
                if kv_dt in ("bf16", "f32") and head_dim == 256:
                    continue
                mprefill_cands = mprefill_cands_256 if head_dim == 256 else mprefill_cands_le128
                for group_head in (1, 2, 4, 8):
                    if kv_dt == "f32" and group_head == 8:
                        continue
                    for has_mask in (False, True):
                        mask_dts = ("f16", "f32") if (has_mask and kv_dt != "bf16") else (("f16",) if has_mask else (kv_dt,))
                        for m_dt in mask_dts:
                            m_tag = f"m{m_dt}" if has_mask else "nomask"
                            dtype_src = ["f32", kv_dt, kv_dt, m_dt] if has_mask else ["f32", kv_dt, kv_dt]
                            do_bench_this = (
                                kv_dt == "f16"
                                and head_dim == 128
                                and group_head in (2, 4, 8)
                                and m_dt == "f16"
                            )

                            def _make_mprefill_bench(kdt=kv_dt, mdt=m_dt, hd=head_dim, gh=group_head, hm=has_mask):
                                def _bench(compiled, cand):
                                    import torch
                                    hq = 32 if gh in (4, 8) else 16
                                    hkv = hq // gh
                                    q_ctx = 512
                                    kv = 4096
                                    bm = cand.tile_m
                                    q = torch.randn((1, hq, q_ctx, hd), dtype=torch.float32, device="cuda")
                                    k = torch.randn((1, hkv, kv, hd), dtype=torch_dt(kdt), device="cuda")
                                    v = torch.randn((1, hkv, kv, hd), dtype=torch_dt(kdt), device="cuda")
                                    out = torch.empty((1, q_ctx, hq, hd), dtype=torch.float32, device="cuda")
                                    if hm:
                                        # Causal mask over trailing q_ctx positions (50% masked tail)
                                        mask_t = torch.full((1, 1, q_ctx, kv), float("-inf"), dtype=torch_dt(mdt), device="cuda")
                                        for qi in range(q_ctx):
                                            mask_t[0, 0, qi, : kv - q_ctx + qi + 1] = 0.0
                                    else:
                                        mask_t = torch.empty((1,), dtype=torch_dt(mdt), device="cuda")
                                    sm = 1.0 / math.sqrt(hd)
                                    gx = (q_ctx + bm - 1) // bm
                                    return float(do_bench_ns(lambda: compiled[(gx, hq, 1)](
                                        q, k, v, mask_t, sm, out,
                                        hq * q_ctx * hd, q_ctx * hd, hd,
                                        hkv * kv * hd, kv * hd, hd,
                                        hkv * kv * hd, kv * hd, hd,
                                        0, 0, kv if hm else 0, 1 if hm else 0,
                                        q_ctx * hq * hd, hd, hq * hd,
                                        1, hq, q_ctx, kv,
                                    )))
                                return _bench

                            specs.append(KernelSpec(
                                base_id=f"attn_masked_prefill_{kv_dt}_{m_tag}_d{head_dim}_g{group_head}",
                                op="FLASH_ATTN_EXT",
                                kernel_source="experimental.masked_attn_decode_splitk::masked_attn_prefill_kernel",
                                loader=load_masked_attn_prefill_jit,
                                signature_builder=(lambda _c, kdt=kv_dt, mdt=m_dt: {
                                    "Q": "*fp32",
                                    "K": GGML_TO_TRITON_PTR[kdt],
                                    "V": GGML_TO_TRITON_PTR[kdt],
                                    "Mask": GGML_TO_TRITON_PTR[mdt],
                                    "sm_scale": "fp32",
                                    "Out": "*fp32",
                                    "stride_q_b": "i64",
                                    "stride_q_h": "i64",
                                    "stride_q_s": "i64",
                                    "stride_k_b": "i64",
                                    "stride_k_h": "i64",
                                    "stride_k_s": "i64",
                                    "stride_v_b": "i64",
                                    "stride_v_h": "i64",
                                    "stride_v_s": "i64",
                                    "stride_m_b": "i64",
                                    "stride_m_h": "i64",
                                    "stride_m_q": "i64",
                                    "stride_m_kv": "i64",
                                    "stride_o_b": "i64",
                                    "stride_o_h": "i64",
                                    "stride_o_s": "i64",
                                    "Z": "i32",
                                    "q_head_num": "i32",
                                    "Q_CTX": "i32",
                                    "KV_CTX": "i32",
                                }),
                                constexpr_builder=(lambda c, gh=group_head, hd=head_dim, hm=has_mask: {
                                    "GROUP_HEAD": gh,
                                    "HEAD_DIM": hd,
                                    "BLOCK_M": c.constexprs["BLOCK_M"],
                                    "BLOCK_N": c.constexprs["BLOCK_N"],
                                    "HAS_ATTN_MASK": hm,
                                }),
                                role_map={
                                    "Q": ("src0", ("ptr",)),
                                    "K": ("src1", ("ptr",)),
                                    "V": ("src2", ("ptr",)),
                                    "Mask": ("src3", ("ptr",)),
                                    "sm_scale": ("attn_sm_scale", ("f32",)),
                                    "Out": ("dst", ("ptr",)),
                                    "stride_q_b": ("src0_s3", ("i64", "i32")),
                                    "stride_q_h": ("src0_s2", ("i64", "i32")),
                                    "stride_q_s": ("src0_s1", ("i64", "i32")),
                                    "stride_k_b": ("src1_s3", ("i64", "i32")),
                                    "stride_k_h": ("src1_s2", ("i64", "i32")),
                                    "stride_k_s": ("src1_s1", ("i64", "i32")),
                                    "stride_v_b": ("src2_s3", ("i64", "i32")),
                                    "stride_v_h": ("src2_s2", ("i64", "i32")),
                                    "stride_v_s": ("src2_s1", ("i64", "i32")),
                                    "stride_m_b": ("src3_s3", ("i64", "i32")),
                                    "stride_m_h": ("src3_s2", ("i64", "i32")),
                                    "stride_m_q": ("src3_s1", ("i64", "i32")),
                                    "stride_m_kv": ("src3_s0", ("i64", "i32")),
                                    "stride_o_b": ("dst_s3", ("i64", "i32")),
                                    "stride_o_h": ("dst_s1", ("i64", "i32")),
                                    "stride_o_s": ("dst_s2", ("i64", "i32")),
                                    "Z": ("attn_z", ("i32", "i64")),
                                    "q_head_num": ("attn_q_heads", ("i32", "i64")),
                                    "Q_CTX": ("attn_q_ctx", ("i32", "i64")),
                                    "KV_CTX": ("attn_kv_ctx", ("i32", "i64")),
                                },
                                grid_mode="attn_fwd_2d",
                                contract={
                                    "dtype_dst": "f32",
                                    "dtype_src": dtype_src,
                                    "contiguous": False,
                                    "same_shape": False,
                                    "max_ne": 2147483647,
                                    "head_dim": head_dim,
                                    "group_head": group_head,
                                    "has_mask": 1 if has_mask else 0,
                                    "variant": "masked_prefill",
                                },
                                tune_group=f"attn_masked_prefill_{kv_dt}_{m_tag}_d{head_dim}_g{group_head}",
                                candidates=mprefill_cands,
                                bench_fn=_make_mprefill_bench() if do_bench_this else None,
                                optional_dropped_params=() if has_mask else (
                                    "Mask", "stride_m_b", "stride_m_h", "stride_m_q", "stride_m_kv",
                                ),
                            ))

        # 15e. FLASH_ATTN_EXT scheduled dirKT + CoreX SME Prefill FlashAttention v2:
        #      experimental/masked_attn_decode_splitk.py::{mask_tile_classify_v2_kernel,
        #      mask_build_schedule_v2_kernel, masked_attn_prefill_v2_kernel}
        for m_dt in ("f16", "f32"):
            specs.append(KernelSpec(
                base_id=f"attn_mask_classify_v2_m{m_dt}",
                op="FLASH_ATTN_EXT",
                kernel_source="experimental.masked_attn_decode_splitk::mask_tile_classify_v2_kernel",
                loader=load_mask_tile_classify_v2_jit,
                signature_builder=(lambda _c, mdt=m_dt: {
                    "Mask": GGML_TO_TRITON_PTR[mdt],
                    "TileType": "*u8",
                    "stride_m_q": "i32",
                    "Q_CTX": "i32",
                    "KV_CTX": "i32",
                    "N_KV_BLOCKS": "i32",
                }),
                constexpr_builder=lambda c: dict(c.constexprs),
                role_map={
                    "Mask": ("src3", ("ptr",)),
                    "TileType": ("attn_tile_type", ("ptr",)),
                    "stride_m_q": ("src3_s1", ("i32", "i64")),
                    "Q_CTX": ("attn_q_ctx", ("i32", "i64")),
                    "KV_CTX": ("attn_kv_ctx", ("i32", "i64")),
                    "N_KV_BLOCKS": ("attn_n_kv_blocks", ("i32", "i64")),
                },
                grid_mode="attn_mask_classify_2d",
                contract={
                    "dtype_dst": "f32",
                    "dtype_src": [m_dt],
                    "contiguous": False,
                    "same_shape": False,
                    "max_ne": 2147483647,
                    "has_mask": 1,
                    "variant": "mask_classify_v2",
                },
                tune_group=f"attn_mask_classify_v2_m{m_dt}",
                candidates=[
                    TuneCandidate("bm128_bn128_w4_s1", {"BLOCK_M": 128, "BLOCK_N": 128}, 4, 1, 128, 128, 1, 128),
                ],
            ))

        specs.append(KernelSpec(
            base_id="attn_mask_schedule_v2",
            op="FLASH_ATTN_EXT",
            kernel_source="experimental.masked_attn_decode_splitk::mask_build_schedule_v2_kernel",
            loader=load_mask_build_schedule_v2_jit,
            signature_builder=lambda _c: {
                "TileType": "*u8",
                "ZeroRange": "*i32",
                "PartialIdx": "*i32",
                "N_KV_BLOCKS": "i32",
            },
            constexpr_builder=lambda _c: {},
            role_map={
                "TileType": ("attn_tile_type", ("ptr",)),
                "ZeroRange": ("attn_zero_range", ("ptr",)),
                "PartialIdx": ("attn_partial_idx", ("ptr",)),
                "N_KV_BLOCKS": ("attn_n_kv_blocks", ("i32", "i64")),
            },
            grid_mode="attn_mask_schedule_1d",
            contract={
                "dtype_dst": "f32",
                "dtype_src": [],
                "contiguous": False,
                "same_shape": False,
                "max_ne": 2147483647,
                "variant": "mask_schedule_v2",
            },
            tune_group="attn_mask_schedule_v2",
            candidates=[
                TuneCandidate("bm128_bn128_w1_s1", {}, 1, 1, 128, 128, 1, 128),
            ],
        ))

        prefill_v2_attrs = {(i,): [["tt.divisibility", 16]] for i in (0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16)}
        prefill_v2_cands = [
            TuneCandidate("bm128_bn128_w8_s1", {"BLOCK_M": 128, "BLOCK_N": 128}, 8, 1, 128, 128, 1, 128),
        ]
        for kv_dt in ("f16", "bf16"):
            for m_dt in ("f16", "f32"):
                for head_dim in (64, 128):
                    for group_head in (1, 2, 4, 8):
                        specs.append(KernelSpec(
                            base_id=f"attn_masked_prefill_v2_{kv_dt}_m{m_dt}_d{head_dim}_g{group_head}",
                            op="FLASH_ATTN_EXT",
                            kernel_source="experimental.masked_attn_decode_splitk::masked_attn_prefill_v2_kernel",
                            loader=load_masked_attn_prefill_v2_jit,
                            signature_builder=(lambda _c, kdt=kv_dt, mdt=m_dt: {
                                "Q": "*fp32",
                                "K": GGML_TO_TRITON_PTR[kdt],
                                "V": GGML_TO_TRITON_PTR[kdt],
                                "Mask": GGML_TO_TRITON_PTR[mdt],
                                "sm_scale": "fp32",
                                "ZeroRange": "*i32",
                                "PartialIdx": "*i32",
                                "Out": "*fp32",
                                "stride_q_h": "i32",
                                "stride_q_s": "i32",
                                "stride_k_h": "i32",
                                "stride_k_s": "i32",
                                "stride_v_h": "i32",
                                "stride_v_s": "i32",
                                "stride_m_q": "i32",
                                "stride_o_h": "i32",
                                "stride_o_s": "i32",
                                "Q_CTX": "i32",
                                "KV_CTX": "i32",
                                "N_KV_BLOCKS": "i32",
                            }),
                            constexpr_builder=(lambda c, gh=group_head, hd=head_dim: {
                                "GROUP_HEAD": gh,
                                "HEAD_DIM": hd,
                                "BLOCK_M": c.constexprs["BLOCK_M"],
                                "BLOCK_N": c.constexprs["BLOCK_N"],
                            }),
                            role_map={
                                "Q": ("src0", ("ptr",)),
                                "K": ("src1", ("ptr",)),
                                "V": ("src2", ("ptr",)),
                                "Mask": ("src3", ("ptr",)),
                                "sm_scale": ("attn_sm_scale", ("f32",)),
                                "ZeroRange": ("attn_zero_range", ("ptr",)),
                                "PartialIdx": ("attn_partial_idx", ("ptr",)),
                                "Out": ("dst", ("ptr",)),
                                "stride_q_h": ("src0_s2", ("i32", "i64")),
                                "stride_q_s": ("src0_s1", ("i32", "i64")),
                                "stride_k_h": ("src1_s2", ("i32", "i64")),
                                "stride_k_s": ("src1_s1", ("i32", "i64")),
                                "stride_v_h": ("src2_s2", ("i32", "i64")),
                                "stride_v_s": ("src2_s1", ("i32", "i64")),
                                "stride_m_q": ("src3_s1", ("i32", "i64")),
                                "stride_o_h": ("dst_s1", ("i32", "i64")),
                                "stride_o_s": ("dst_s2", ("i32", "i64")),
                                "Q_CTX": ("attn_q_ctx", ("i32", "i64")),
                                "KV_CTX": ("attn_kv_ctx", ("i32", "i64")),
                                "N_KV_BLOCKS": ("attn_n_kv_blocks", ("i32", "i64")),
                            },
                            grid_mode="attn_prefill_2d",
                            contract={
                                "dtype_dst": "f32",
                                "dtype_src": ["f32", kv_dt, kv_dt, m_dt],
                                "contiguous": False,
                                "same_shape": False,
                                "max_ne": 2147483647,
                                "head_dim": head_dim,
                                "group_head": group_head,
                                "has_mask": 1,
                                "variant": "masked_prefill_v2",
                            },
                            tune_group=f"attn_masked_prefill_v2_{kv_dt}_m{m_dt}_d{head_dim}_g{group_head}",
                            candidates=prefill_v2_cands,
                            attrs=prefill_v2_attrs,
                            compile_options={"use_sme": 7},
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

    # 20. DIV: flag_gems.runtime.backend._iluvatar.ops.div::true_div_func (rank4 broadcast)
    div_mod = "flag_gems.runtime.backend._iluvatar.ops.div"
    if fg_loaded:
        resolved_div = resolve_module_attr(
            ("flag_gems.runtime.backend._iluvatar.ops.div", "flag_gems.ops.div"),
            "true_div_func",
        )
        if resolved_div is not None:
            div_mod = resolved_div[0]
    sig_div, roles_div = build_pointwise_sig_and_roles(
        in_dtypes=["f32", "f32"], val_specs=[], out_dtype="f32", ndim=4,
        input_sequence=[("tensor", 0), ("tensor", 1)], in_roles=["src0", "src1"], val_roles=[],
    )
    specs.append(KernelSpec(
        base_id="div_f32_rank4",
        op="DIV",
        kernel_source=f"{div_mod}::true_div_func",
        loader=(lambda m=div_mod: instantiate_pointwise_jit(importlib.import_module(m).true_div_func, 4)),
        signature_builder=(lambda _c, s=sig_div: dict(s)),
        constexpr_builder=(lambda c: dict(c.constexprs)),
        role_map=roles_div,
        grid_mode="tiles_1d",
        contract={
            "dtype_dst": "f32", "dtype_src": ["f32", "f32"],
            "contiguous": False, "same_shape": False, "max_ne": 2147483647, "variant": "rank4",
        },
        tune_group="div_f32_rank4",
        candidates=pw_cands,
        bench_fn=make_pw_bench(["f32", "f32"], [], "f32", 4, [("tensor", 0), ("tensor", 1)], 262144),
    ))

    # 21. CLAMP: flag_gems.ops.clamp::clamp_func (rank4)
    sig_cl, roles_cl = build_pointwise_sig_and_roles(
        in_dtypes=["f32"], val_specs=[("fp32", -1.0), ("fp32", 1.0)], out_dtype="f32", ndim=4,
        input_sequence=[("tensor", 0), ("scalar", 0), ("scalar", 1)],
        in_roles=["src0"], val_roles=["op_param_f32_0", "op_param_f32_1"],
    )
    specs.append(KernelSpec(
        base_id="clamp_f32_rank4",
        op="CLAMP",
        kernel_source="flag_gems.ops.clamp::clamp_func",
        loader=lambda: instantiate_pointwise_jit(importlib.import_module("flag_gems.ops.clamp").clamp_func, 4),
        signature_builder=(lambda _c, s=sig_cl: dict(s)),
        constexpr_builder=(lambda c: dict(c.constexprs)),
        role_map=roles_cl,
        grid_mode="tiles_1d",
        contract={
            "dtype_dst": "f32", "dtype_src": ["f32"],
            "contiguous": False, "same_shape": True, "max_ne": 2147483647, "variant": "rank4",
        },
        tune_group="clamp_f32_rank4",
        candidates=pw_cands,
        bench_fn=make_pw_bench(["f32"], [("fp32", -1.0), ("fp32", 1.0)], "f32", 4,
                               [("tensor", 0), ("scalar", 0), ("scalar", 1)], 262144),
    ))

    # 22. SUM_ROWS: flag_gems.ops.sum::sum_dim_kernel_inner (one_tile <=64 + multi_tile arbitrary N)
    sum_rows_specs = [
        ("one_tile", 64, True, {"min_k": 1, "max_k": 64}),
        ("multi_tile", 1024, False, {}),
    ]
    for variant_tag, tile_n, one_tile, sbucket in sum_rows_specs:
        cands = [
            TuneCandidate(f"tn{tile_n}_w4", {"TILE_N": tile_n, "ONE_TILE_PER_CTA": one_tile}, 4, 1, 1, tile_n, 1, tile_n),
            TuneCandidate(f"tn{tile_n}_w8", {"TILE_N": tile_n, "ONE_TILE_PER_CTA": one_tile}, 8, 1, 1, tile_n, 1, tile_n),
        ]

        def _make_sr_bench(n_cols=(8 if one_tile else 2048)):
            def _bench(compiled, cand):
                import torch
                rows = 512
                x = torch.randn((rows, n_cols), dtype=torch.float32, device="cuda")
                y = torch.empty((rows,), dtype=torch.float32, device="cuda")
                return float(do_bench_ns(lambda: compiled[(rows, 1, 1)](y, x, rows, n_cols)))
            return _bench

        specs.append(KernelSpec(
            base_id=f"sum_rows_f32_{variant_tag}",
            op="SUM_ROWS",
            kernel_source="flag_gems.ops.sum::sum_dim_kernel_inner",
            loader=lambda: unwrap_jit(importlib.import_module("flag_gems.ops.sum").sum_dim_kernel_inner),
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
                "contiguous": True, "same_shape": False, "max_ne": 2147483647,
                "variant": variant_tag, "shape_bucket": sbucket,
            },
            tune_group=f"sum_rows_f32_{variant_tag}",
            candidates=cands,
            bench_fn=_make_sr_bench(),
        ))

    # 23. ARGSORT: flag_gems.ops.sort::sort_kernel (Option 1A trial: strip N: tl.constexpr)
    if use_runtime_dim_shim and ((not fg_loaded) or has_module_attr("flag_gems.ops.sort", "sort_kernel")):
        for bs in (16, 64, 128, 256):
            for desc in (0, 1):
                dtag = "desc" if desc else "asc"
                specs.append(KernelSpec(
                    base_id=f"argsort_f32_{dtag}_bs{bs}",
                    op="ARGSORT",
                    kernel_source="flag_gems.ops.sort::sort_kernel (trial: runtime N)",
                    loader=lambda: adapt_jit_runtime_dims(
                        importlib.import_module("flag_gems.ops.sort").sort_kernel,
                        strip_constexpr_params=("N",),
                    ),
                    signature_builder=lambda _c: {
                        "in_ptr": "*fp32", "out_ptr": "*fp32", "out_index_ptr": "*i32", "N": "i64",
                    },
                    constexpr_builder=(lambda _c, b=bs, d=bool(desc): {
                        "BLOCK_SIZE": b, "DESCENDING": d, "IS_FLOAT": True,
                    }),
                    role_map={
                        "in_ptr": ("src0", ("ptr",)),
                        "out_ptr": ("ws_ptr", ("ptr",)),
                        "out_index_ptr": ("dst", ("ptr",)),
                        "N": ("ne0", ("i64", "i32")),
                    },
                    grid_mode="rows_1d",
                    contract={
                        "dtype_dst": "i32", "dtype_src": ["f32"],
                        "contiguous": True, "same_shape": True, "max_ne": 2147483647,
                        "descending": desc,
                    },
                    tune_group=f"argsort_f32_{dtag}_bs{bs}",
                    candidates=[TuneCandidate(f"bs{bs}_w4", {}, 4, 1, 1, bs, 1, bs)],
                ))

    # 24. MUL_MAT_ID (MoE token-expert alignment: singleton decode + 4-stage prefill)
    align_mod = "flaggems_vllm.ops.moe_align_block_size"
    has_align = not fg_loaded
    if fg_loaded:
        resolved_align = resolve_module_attr(
            ("flaggems_vllm.ops.moe_align_block_size", "flag_gems.fused.moe_align_block_size"),
            "moe_align_block_size_stage1",
        )
        if resolved_align is not None:
            align_mod = resolved_align[0]
            has_align = True

    if use_runtime_dim_shim and has_align:
        # 24a. Singleton decode fast path (_moe_align_block_size_singleton_kernel)
        if (not fg_loaded) or has_module_attr(align_mod, "_moe_align_block_size_singleton_kernel"):
            for bm in (16, 32, 64):
                specs.append(KernelSpec(
                    base_id=f"moe_align_singleton_bm{bm}",
                    op="MUL_MAT_ID",
                    kernel_source=f"{align_mod}::_moe_align_block_size_singleton_kernel (trial: runtime num_routes)",
                    loader=(lambda m=align_mod: adapt_jit_runtime_dims(
                        importlib.import_module(m)._moe_align_block_size_singleton_kernel,
                        strip_constexpr_params=("num_routes",),
                        guard_negative_moe_ids=True,
                    )),
                    signature_builder=lambda _c: {
                        "topk_ids_ptr": "*i32",
                        "sorted_token_ids_ptr": "*i32",
                        "expert_ids_ptr": "*i32",
                        "num_tokens_post_pad_ptr": "*i32",
                        "num_routes": "i32",
                    },
                    constexpr_builder=(lambda _c, b=bm: {"BLOCK_SIZE_M": b}),
                    role_map={
                        "topk_ids_ptr": ("src2", ("ptr",)),
                        "sorted_token_ids_ptr": ("moe_sorted_ids_ptr", ("ptr",)),
                        "expert_ids_ptr": ("moe_expert_ids_ptr", ("ptr",)),
                        "num_tokens_post_pad_ptr": ("moe_num_padded_ptr", ("ptr",)),
                        "num_routes": ("moe_num_valid_tokens", ("i32", "i64")),
                    },
                    grid_mode="moe_align_routes_1d",
                    contract={
                        "dtype_dst": "i32", "dtype_src": ["i32"],
                        "contiguous": True, "same_shape": False, "max_ne": 2147483647,
                        "variant": "align_singleton",
                    },
                    tune_group=f"moe_align_singleton_bm{bm}",
                    candidates=[TuneCandidate(f"bm{bm}_w2", {}, 2, 1, bm, 1, 1, bm)],
                ))

        # 24b. 4-stage prefill alignment (stage1..4)
        stage1_buckets = [
            (32, 64, 32),
            (128, 256, 64),
            (512, 1024, 256),
            (2048, 4096, 1024),
        ]
        for tpt, bss, bse in stage1_buckets:
            specs.append(KernelSpec(
                base_id=f"moe_align_stage1_tpt{tpt}",
                op="MUL_MAT_ID",
                kernel_source=f"{align_mod}::moe_align_block_size_stage1 (trial: runtime dims)",
                loader=(lambda m=align_mod: adapt_jit_runtime_dims(
                    importlib.import_module(m).moe_align_block_size_stage1,
                    strip_constexpr_params=("num_experts", "numel_sorted_token_ids", "numel_expert_ids"),
                    guard_negative_moe_ids=True,
                )),
                signature_builder=lambda _c: {
                    "topk_ids_ptr": "*i32",
                    "tokens_cnts_ptr": "*i32",
                    "num_experts": "i32",
                    "numel": "i32",
                    "sorted_token_ids_ptr": "*i32",
                    "expert_ids_ptr": "*i32",
                    "numel_sorted_token_ids": "i32",
                    "numel_expert_ids": "i32",
                },
                constexpr_builder=(lambda _c, t=tpt, s=bss, e=bse: {
                    "tokens_per_thread": t, "block_size_sorted": s, "block_size_expert": e,
                }),
                role_map={
                    "topk_ids_ptr": ("src2", ("ptr",)),
                    "tokens_cnts_ptr": ("moe_tokens_cnts_ptr", ("ptr",)),
                    "num_experts": ("moe_num_experts", ("i32", "i64")),
                    "numel": ("moe_num_valid_tokens", ("i32", "i64")),
                    "sorted_token_ids_ptr": ("moe_sorted_ids_ptr", ("ptr",)),
                    "expert_ids_ptr": ("moe_expert_ids_ptr", ("ptr",)),
                    "numel_sorted_token_ids": ("moe_numel_sorted", ("i32", "i64")),
                    "numel_expert_ids": ("moe_numel_experts", ("i32", "i64")),
                },
                grid_mode="moe_align_experts_1d",
                contract={
                    "dtype_dst": "i32", "dtype_src": ["i32"],
                    "contiguous": True, "same_shape": False, "max_ne": 2147483647,
                    "variant": "align_stage1",
                },
                tune_group=f"moe_align_stage1_tpt{tpt}",
                candidates=[TuneCandidate(f"tpt{tpt}_w4", {}, 4, 1, bss, bse, 1, tpt)],
            ))

        specs.append(KernelSpec(
            base_id="moe_align_stage2",
            op="MUL_MAT_ID",
            kernel_source=f"{align_mod}::moe_align_block_size_stage2 (trial: runtime num_experts)",
            loader=(lambda m=align_mod: adapt_jit_runtime_dims(
                importlib.import_module(m).moe_align_block_size_stage2,
                strip_constexpr_params=("num_experts",),
            )),
            signature_builder=lambda _c: {
                "tokens_cnts_ptr": "*i32",
                "num_experts": "i32",
            },
            constexpr_builder=lambda _c: {},
            role_map={
                "tokens_cnts_ptr": ("moe_tokens_cnts_ptr", ("ptr",)),
                "num_experts": ("moe_num_experts", ("i32", "i64")),
            },
            grid_mode="moe_align_experts_1d",
            contract={
                "dtype_dst": "i32", "dtype_src": ["i32"],
                "contiguous": True, "same_shape": False, "max_ne": 2147483647,
                "variant": "align_stage2",
            },
            tune_group="moe_align_stage2",
            candidates=[TuneCandidate("w2", {}, 2, 1, 1, 1, 1, 1)],
        ))

        for np2 in (16, 64, 128, 256):
            for bm in (16, 32, 64):
                specs.append(KernelSpec(
                    base_id=f"moe_align_stage3_np{np2}_bm{bm}",
                    op="MUL_MAT_ID",
                    kernel_source=f"{align_mod}::moe_align_block_size_stage3 (trial: runtime num_experts)",
                    loader=(lambda m=align_mod: adapt_jit_runtime_dims(
                        importlib.import_module(m).moe_align_block_size_stage3,
                        strip_constexpr_params=("num_experts",),
                    )),
                    signature_builder=lambda _c: {
                        "total_tokens_post_pad_ptr": "*i32",
                        "tokens_cnts_ptr": "*i32",
                        "cumsum_ptr": "*i32",
                        "num_experts": "i32",
                    },
                    constexpr_builder=(lambda _c, n=np2, b=bm: {
                        "num_experts_next_power_of_2": n, "block_size": b,
                    }),
                    role_map={
                        "total_tokens_post_pad_ptr": ("moe_num_padded_ptr", ("ptr",)),
                        "tokens_cnts_ptr": ("moe_tokens_cnts_ptr", ("ptr",)),
                        "cumsum_ptr": ("moe_cumsum_ptr", ("ptr",)),
                        "num_experts": ("moe_num_experts", ("i32", "i64")),
                    },
                    grid_mode="single_cta_1d",
                    contract={
                        "dtype_dst": "i32", "dtype_src": ["i32"],
                        "contiguous": True, "same_shape": False, "max_ne": 2147483647,
                        "variant": "align_stage3",
                    },
                    tune_group=f"moe_align_stage3_np{np2}_bm{bm}",
                    candidates=[TuneCandidate(f"np{np2}_bm{bm}_w4", {}, 4, 1, bm, 1, 1, np2)],
                ))

        for tpt in (32, 128, 512, 2048):
            for bm in (16, 32, 64):
                specs.append(KernelSpec(
                    base_id=f"moe_align_stage4_tpt{tpt}_bm{bm}",
                    op="MUL_MAT_ID",
                    kernel_source=f"{align_mod}::moe_align_block_size_stage4 (trial: runtime num_experts)",
                    loader=(lambda m=align_mod: adapt_jit_runtime_dims(
                        importlib.import_module(m).moe_align_block_size_stage4,
                        strip_constexpr_params=("num_experts",),
                        guard_negative_moe_ids=True,
                    )),
                    signature_builder=lambda _c: {
                        "topk_ids_ptr": "*i32",
                        "sorted_token_ids_ptr": "*i32",
                        "expert_ids_ptr": "*i32",
                        "tokens_cnts_ptr": "*i32",
                        "cumsum_ptr": "*i32",
                        "num_experts": "i32",
                        "numel": "i32",
                    },
                    constexpr_builder=(lambda _c, b=bm, t=tpt: {
                        "block_size": b, "tokens_per_thread": t,
                    }),
                    role_map={
                        "topk_ids_ptr": ("src2", ("ptr",)),
                        "sorted_token_ids_ptr": ("moe_sorted_ids_ptr", ("ptr",)),
                        "expert_ids_ptr": ("moe_expert_ids_ptr", ("ptr",)),
                        "tokens_cnts_ptr": ("moe_tokens_cnts_ptr", ("ptr",)),
                        "cumsum_ptr": ("moe_cumsum_ptr", ("ptr",)),
                        "num_experts": ("moe_num_experts", ("i32", "i64")),
                        "numel": ("moe_num_valid_tokens", ("i32", "i64")),
                    },
                    grid_mode="moe_align_experts_1d",
                    contract={
                        "dtype_dst": "i32", "dtype_src": ["i32"],
                        "contiguous": True, "same_shape": False, "max_ne": 2147483647,
                        "variant": "align_stage4",
                    },
                    tune_group=f"moe_align_stage4_tpt{tpt}_bm{bm}",
                    candidates=[TuneCandidate(f"tpt{tpt}_bm{bm}_w4", {}, 4, 1, bm, 1, 1, tpt)],
                ))

    # 25. MUL_MAT_ID (W4A16 Q4_0 & W8A16 Q8_0 — also serves dense quantized MUL_MAT at top_k=1)
    if use_runtime_dim_shim and ((not fg_loaded) or has_module_attr("flag_gems.fused.fused_moe", "fused_moe_kernel_gptq_awq")):
        for qdt, qbits in (("q4_0", 4), ("q8_0", 8)):
            for tk in (1, 2, 4, 6, 8, 10):
                bm_buckets = (
                    [
                        ("m_dec", 16, {"min_m": 1, "max_m": 16}, 1),
                        ("m_mid", 32, {"min_m": 17, "max_m": 128}, 64),
                        ("m_big", 64, {"min_m": 129, "max_m": 2147483647}, 256),
                    ]
                    if tk in (1, 8)
                    else [("m_all", 16, {"min_m": 1, "max_m": 2147483647}, 16)]
                )
                for bname, bm, sbucket, bench_m in bm_buckets:
                    wna_cands = [
                        TuneCandidate(f"bm{bm}_bn64_bk32_w4_s2", {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32}, 4, 2, bm, 64, 32, bm),
                        TuneCandidate(f"bm{bm}_bn32_bk32_w4_s2", {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 32}, 4, 2, bm, 32, 32, bm),
                        TuneCandidate(f"bm{bm}_bn128_bk32_w4_s2", {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32}, 4, 2, bm, 128, 32, bm),
                        TuneCandidate(f"bm{bm}_bn64_bk32_w8_s2", {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32}, 8, 2, bm, 64, 32, bm),
                    ]

                    def _make_wna_ce(c, qb=qbits, topk=tk):
                        import triton.language as tl

                        return {
                            **c.constexprs,
                            "b_zp_ptr": None,
                            "topk_weights_ptr": None,
                            "stride_bze": 0,
                            "stride_bzk": 0,
                            "stride_bzn": 0,
                            "block_k_diviable": True,
                            "group_size": 32,
                            "GROUP_SIZE_M": 8,
                            "SPLIT_K": 1,
                            "MUL_ROUTED_WEIGHT": False,
                            "top_k": topk,
                            "compute_type": tl.float16,
                            "has_zp": False,
                            "use_int4_w4a16": (qb == 4),
                            "use_int8_w8a16": (qb == 8),
                        }

                    def _make_wna_bench(qb=qbits, topk=tk, bm_v=bm, m_tok=bench_m):
                        def _bench(compiled, cand):
                            import torch
                            N, K = 2048, 2048
                            k_pack = K // 2 if qb == 4 else K
                            k_grp = K // 32
                            num_routes = m_tok * topk
                            em = ((num_routes + bm_v - 1) // bm_v) * bm_v
                            a = torch.randn((m_tok, K), dtype=torch.float16, device="cuda")
                            if qb == 4:
                                # Q4_0 uses K-contiguous [E, N, K/2] and [E, N, K/32] layout.
                                b = torch.randint(0, 255, (1, N, k_pack), dtype=torch.uint8, device="cuda")
                                bs = torch.ones((1, N, k_grp), dtype=torch.float16, device="cuda")
                                stride_be, stride_bk, stride_bn = N * k_pack, 1, k_pack
                                stride_bse, stride_bsk, stride_bsn = N * k_grp, 1, k_grp
                            else:
                                # Q8_0 keeps N-contiguous [E, K, N] and [E, K/32, N] layout.
                                b = torch.randint(0, 255, (1, k_pack, N), dtype=torch.uint8, device="cuda")
                                bs = torch.ones((1, k_grp, N), dtype=torch.float16, device="cuda")
                                stride_be, stride_bk, stride_bn = k_pack * N, N, 1
                                stride_bse, stride_bsk, stride_bsn = k_grp * N, N, 1
                            c = torch.empty((num_routes, N), dtype=torch.float16, device="cuda")
                            sids = torch.arange(em, dtype=torch.int32, device="cuda")
                            eids = torch.zeros((em // bm_v,), dtype=torch.int32, device="cuda")
                            npad = torch.tensor([em], dtype=torch.int32, device="cuda")
                            gx = ((em + cand.tile_m - 1) // cand.tile_m) * ((N + cand.tile_n - 1) // cand.tile_n)
                            return float(do_bench_ns(lambda: compiled[(gx, 1, 1)](
                                a, b, c, bs, sids, eids, npad,
                                N, K, em, num_routes,
                                K, 1,
                                stride_be, stride_bk, stride_bn,
                                N, 1,
                                stride_bse, stride_bsk, stride_bsn,
                            )))
                        return _bench

                    specs.append(KernelSpec(
                        base_id=f"moe_wna16_{qdt}_tk{tk}_{bname}",
                        op="MUL_MAT_ID",
                        kernel_source="flag_gems.fused.fused_moe::fused_moe_kernel_gptq_awq (trial: runtime N,K)",
                        loader=lambda: adapt_jit_runtime_dims(
                            importlib.import_module("flag_gems.fused.fused_moe").fused_moe_kernel_gptq_awq,
                            strip_constexpr_params=("N", "K"),
                        ),
                        signature_builder=lambda _c: {
                            "a_ptr": "*fp16",
                            "b_ptr": "*u8",
                            "c_ptr": "*fp16",
                            "b_scale_ptr": "*fp16",
                            "sorted_token_ids_ptr": "*i32",
                            "expert_ids_ptr": "*i32",
                            "num_tokens_post_padded_ptr": "*i32",
                            "N": "i32", "K": "i32", "EM": "i32", "num_valid_tokens": "i32",
                            "stride_am": "i64", "stride_ak": "i64",
                            "stride_be": "i64", "stride_bk": "i64", "stride_bn": "i64",
                            "stride_cm": "i64", "stride_cn": "i64",
                            "stride_bse": "i64", "stride_bsk": "i64", "stride_bsn": "i64",
                        },
                        constexpr_builder=(lambda c, qb=qbits, topk=tk: _make_wna_ce(c, qb, topk)),
                        role_map={
                            "a_ptr": ("src1", ("ptr",)),
                            "b_ptr": ("src0", ("ptr",)),
                            "c_ptr": ("dst", ("ptr",)),
                            "b_scale_ptr": ("moe_b_scale_ptr", ("ptr",)),
                            "sorted_token_ids_ptr": ("moe_sorted_ids_ptr", ("ptr",)),
                            "expert_ids_ptr": ("moe_expert_ids_ptr", ("ptr",)),
                            "num_tokens_post_padded_ptr": ("moe_num_padded_ptr", ("ptr",)),
                            "N": ("mm_n", ("i32", "i64")),
                            "K": ("mm_k", ("i32", "i64")),
                            "EM": ("moe_em", ("i32", "i64")),
                            "num_valid_tokens": ("moe_num_valid_tokens", ("i32", "i64")),
                            "stride_am": ("src1_s1", ("i64", "i32")),
                            "stride_ak": ("src1_s0", ("i64", "i32")),
                            "stride_be": ("src0_s2", ("i64", "i32")),
                            "stride_bk": ("src0_s0", ("i64", "i32")),
                            "stride_bn": ("src0_s1", ("i64", "i32")),
                            "stride_cm": ("dst_s1", ("i64", "i32")),
                            "stride_cn": ("dst_s0", ("i64", "i32")),
                            "stride_bse": ("moe_b_scale_se", ("i64", "i32")),
                            "stride_bsk": ("moe_b_scale_sk", ("i64", "i32")),
                            "stride_bsn": ("moe_b_scale_sn", ("i64", "i32")),
                        },
                        grid_mode="moe_gemm_1d",
                        contract={
                            "dtype_dst": "f16", "dtype_src": [qdt, "f16"],
                            "contiguous": False, "same_shape": False, "max_ne": 2147483647,
                            "variant": "wna16", "top_k": tk, "quant_bits": qbits, "group_size": 32,
                            "shape_bucket": sbucket,
                        },
                        tune_group=f"moe_wna16_{qdt}_tk{tk}_{bname}",
                        candidates=wna_cands,
                        bench_fn=_make_wna_bench() if tk in (1, 8) else None,
                    ))

    # 25b. MUL_MAT_ID (Experimental mentor W4A16 _words kernel for Q4_0 small-batch decode)
    if os.path.isfile(_mentor_w4a16_words_path()):
        words_buckets = [
            ("k512", True, 64, 512, [(8, 4), (4, 4), (16, 4), (8, 2), (8, 8), (16, 8)]),
            ("gen", False, 32, 32, [(8, 4), (4, 4), (4, 2), (8, 2)]),
        ]
        for tk in (1, 2, 4, 6, 8, 10):
            for btag, k_div, words, tile_k, cfg_pairs in words_buckets:
                words_cands = [
                    TuneCandidate(
                        f"bn{bn}_w{words}_nw{nw}",
                        {"BN": bn, "WORDS": words},
                        nw, 1, 1, bn, tile_k, bn,
                    )
                    for bn, nw in cfg_pairs
                ]

                def _make_words_bench(topk=tk):
                    def _bench(compiled, cand):
                        import torch
                        shapes = [(2560, 2560), (9728, 2560), (2560, 9728)]
                        total_ns = 0
                        for N, K in shapes:
                            k_words = K // 8
                            k_grp = K // 32
                            x = torch.randn((1, K), dtype=torch.float32, device="cuda")
                            w = torch.randint(0, 0x7FFFFFFF, (1, N, k_words), dtype=torch.int32, device="cuda")
                            s = torch.ones((1, N, k_grp), dtype=torch.float16, device="cuda")
                            ids = torch.zeros((topk,), dtype=torch.int32, device="cuda")
                            y = torch.empty((topk, N), dtype=torch.float32, device="cuda")
                            gx = (N + cand.tile_n - 1) // cand.tile_n
                            total_ns += do_bench_ns(lambda: compiled[(gx, topk, 1)](
                                x, w, s, ids, y,
                                N, K,
                                K, N * k_words, k_words, N * k_grp, k_grp, N,
                            ))
                        return float(total_ns // max(1, len(shapes)))
                    return _bench

                specs.append(KernelSpec(
                    base_id=f"moe_wna16_words_q4_0_tk{tk}_{btag}",
                    op="MUL_MAT_ID",
                    kernel_source="experimental.mentor_w4a16_words::w4a16_words_kernel",
                    loader=load_mentor_w4a16_words_jit,
                    signature_builder=lambda _c: {
                        "X": "*fp32",
                        "W": "*i32",
                        "S": "*fp16",
                        "I": "*i32",
                        "Y": "*fp32",
                        "N": "i32",
                        "K": "i32",
                        "stride_am": "i64",
                        "stride_we": "i64",
                        "stride_wn": "i64",
                        "stride_se": "i64",
                        "stride_sn": "i64",
                        "stride_cm": "i64",
                    },
                    constexpr_builder=(lambda c, topk=tk, kdiv=k_div: {
                        **c.constexprs,
                        "INPUT_ROUTES": topk,
                        "K_DIVISIBLE": kdiv,
                    }),
                    role_map={
                        "X": ("src1", ("ptr",)),
                        "W": ("src0", ("ptr",)),
                        "S": ("moe_b_scale_ptr", ("ptr",)),
                        "I": ("moe_expert_ids_ptr", ("ptr",)),
                        "Y": ("dst", ("ptr",)),
                        "N": ("mm_n", ("i32", "i64")),
                        "K": ("mm_k", ("i32", "i64")),
                        "stride_am": ("src1_s1", ("i64", "i32")),
                        "stride_we": ("src0_s2", ("i64", "i32")),
                        "stride_wn": ("src0_s1", ("i64", "i32")),
                        "stride_se": ("moe_b_scale_se", ("i64", "i32")),
                        "stride_sn": ("moe_b_scale_sn", ("i64", "i32")),
                        "stride_cm": ("dst_s1", ("i64", "i32")),
                    },
                    grid_mode="moe_words_2d",
                    contract={
                        "dtype_dst": "f32",
                        "dtype_src": ["q4_0", "f32"],
                        "contiguous": False,
                        "same_shape": False,
                        "max_ne": 2147483647,
                        "variant": "wna16_words",
                        "top_k": tk,
                        "quant_bits": 4,
                        "group_size": 32,
                        "even_k": 1 if k_div else 0,
                        "shape_bucket": {"min_m": 1, "max_m": 2147483647},
                    },
                    tune_group=f"moe_wna16_words_q4_0_tk{tk}_{btag}",
                    candidates=words_cands,
                    bench_fn=_make_words_bench() if tk in (1, 8) else None,
                ))

    # 26. MUL_MAT_ID (Dense FP16/BF16/F32 MoE via unmodified flag_gems.fused.fused_moe::fused_moe_kernel)
    if (not fg_loaded) or has_module_attr("flag_gems.fused.fused_moe", "fused_moe_kernel"):
        for dt in ("f16", "bf16", "f32"):
            for tk in (1, 2, 4, 8):
                bm_buckets = (
                    [
                        ("m_dec", 16, {"min_m": 1, "max_m": 32}),
                        ("m_pre", 32, {"min_m": 33, "max_m": 2147483647}),
                    ]
                    if (dt == "f16" and tk in (1, 8))
                    else [("m_all", 16, {"min_m": 1, "max_m": 2147483647})]
                )
                for bname, bm, sbucket in bm_buckets:
                    dense_moe_cands = [
                        TuneCandidate(f"bm{bm}_bn64_bk32_w4_s2", {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32}, 4, 2, bm, 64, 32, bm),
                        TuneCandidate(f"bm{bm}_bn32_bk32_w4_s2", {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 32}, 4, 2, bm, 32, 32, bm),
                    ]

                    def _make_dmoe_ce(c, topk=tk):
                        import triton.language as tl

                        return {
                            **c.constexprs,
                            "b_bias_ptr": None,
                            "a_scale_ptr": None,
                            "b_scale_ptr": None,
                            "topk_weights_ptr": None,
                            "stride_asm": 0, "stride_ask": 0,
                            "stride_bse": 0, "stride_bsk": 0, "stride_bsn": 0,
                            "stride_bbe": 0, "stride_bbn": 0,
                            "group_n": 0, "group_k": 0,
                            "naive_block_assignment": False,
                            "GROUP_SIZE_M": 8,
                            "SPLIT_K": 1,
                            "MUL_ROUTED_WEIGHT": False,
                            "top_k": topk,
                            "compute_type": tl.float32,
                            "use_fp8_w8a8": False,
                            "use_int8_w8a8": False,
                            "use_int8_w8a16": False,
                            "per_channel_quant": False,
                            "HAS_BIAS": False,
                            "SWAP_AB": False,
                            "K_DIVISIBLE_BY_BLOCK_K": False,
                            "N_DIVISIBLE_BY_BLOCK_N": False,
                            "PAIR_GATE_UP_DOT": False,
                            "DIRECT_SUM": False,
                            "OUT_TOP_K": 1,
                            "FUSE_SILU": False,
                        }

                    specs.append(KernelSpec(
                        base_id=f"moe_dense_{dt}_tk{tk}_{bname}",
                        op="MUL_MAT_ID",
                        kernel_source="flag_gems.fused.fused_moe::fused_moe_kernel",
                        loader=lambda: unwrap_jit(importlib.import_module("flag_gems.fused.fused_moe").fused_moe_kernel),
                        signature_builder=(lambda _c, d=dt: {
                            "a_ptr": GGML_TO_TRITON_PTR[d],
                            "b_ptr": GGML_TO_TRITON_PTR[d],
                            "c_ptr": "*fp32",
                            "sorted_token_ids_ptr": "*i32",
                            "expert_ids_ptr": "*i32",
                            "num_tokens_post_padded_ptr": "*i32",
                            "N": "i32", "K": "i32", "EM": "i32", "num_valid_tokens": "i32",
                            "stride_am": "i64", "stride_ak": "i64",
                            "stride_be": "i64", "stride_bk": "i64", "stride_bn": "i64",
                            "stride_cm": "i64", "stride_cn": "i64",
                        }),
                        constexpr_builder=(lambda c, topk=tk: _make_dmoe_ce(c, topk)),
                        role_map={
                            "a_ptr": ("src1", ("ptr",)),
                            "b_ptr": ("src0", ("ptr",)),
                            "c_ptr": ("dst", ("ptr",)),
                            "sorted_token_ids_ptr": ("moe_sorted_ids_ptr", ("ptr",)),
                            "expert_ids_ptr": ("moe_expert_ids_ptr", ("ptr",)),
                            "num_tokens_post_padded_ptr": ("moe_num_padded_ptr", ("ptr",)),
                            "N": ("mm_n", ("i32", "i64")),
                            "K": ("mm_k", ("i32", "i64")),
                            "EM": ("moe_em", ("i32", "i64")),
                            "num_valid_tokens": ("moe_num_valid_tokens", ("i32", "i64")),
                            "stride_am": ("src1_s1", ("i64", "i32")),
                            "stride_ak": ("src1_s0", ("i64", "i32")),
                            "stride_be": ("src0_s2", ("i64", "i32")),
                            "stride_bk": ("src0_s0", ("i64", "i32")),
                            "stride_bn": ("src0_s1", ("i64", "i32")),
                            "stride_cm": ("dst_s1", ("i64", "i32")),
                            "stride_cn": ("dst_s0", ("i64", "i32")),
                        },
                        grid_mode="moe_gemm_1d",
                        contract={
                            "dtype_dst": "f32", "dtype_src": [dt, dt],
                            "contiguous": False, "same_shape": False, "max_ne": 2147483647,
                            "variant": "dense", "top_k": tk, "shape_bucket": sbucket,
                        },
                        tune_group=f"moe_dense_{dt}_tk{tk}_{bname}",
                        candidates=dense_moe_cands,
                    ))

    # 27. GATED_DELTA_NET: flaggems_vllm.ops.FLA.fused_recurrent_gated_delta_rule::_recurrent_gdn_kernel
    has_gdn = (not fg_loaded) or (
        ext_loaded and has_module_attr("flaggems_vllm.ops.FLA.fused_recurrent_gated_delta_rule", "_recurrent_gdn_kernel")
    )
    if use_runtime_dim_shim and has_gdn:
        gdn_expand = {
            "QS": ("qs0", "qs1", "qs2", "qs3"),
            "KS": ("ks0", "ks1", "ks2", "ks3"),
            "VS": ("vs0", "vs1", "vs2", "vs3"),
            "GS": ("gs0", "gs1", "gs2"),
            "BS": ("bs0", "bs1", "bs2", "bs3"),
            "SS": ("ss0", "ss1", "ss2", "ss3"),
        }
        gdn_sig = {
            "Q": "*fp32", "Kp": "*fp32", "Vp": "*fp32", "G": "*fp32",
            "Beta": "*fp32", "State": "*fp32", "Out": "*fp32", "Final": "*fp32",
            "scale": "fp32",
            "T": "i32", "H": "i32", "HV": "i32", "K": "i32", "V": "i32",
            "qs0": "i64", "qs1": "i64", "qs2": "i64", "qs3": "i64",
            "ks0": "i64", "ks1": "i64", "ks2": "i64", "ks3": "i64",
            "vs0": "i64", "vs1": "i64", "vs2": "i64", "vs3": "i64",
            "gs0": "i64", "gs1": "i64", "gs2": "i64",
            "bs0": "i64", "bs1": "i64", "bs2": "i64",
            "ss0": "i64", "ss1": "i64", "ss2": "i64", "ss3": "i64",
        }
        gdn_roles = {
            "Q": ("src0", ("ptr",)),
            "Kp": ("src1", ("ptr",)),
            "Vp": ("src2", ("ptr",)),
            "G": ("src3", ("ptr",)),
            "Beta": ("gdn_beta_ptr", ("ptr",)),
            "State": ("gdn_state_ptr", ("ptr",)),
            "Out": ("dst", ("ptr",)),
            "Final": ("gdn_final_state_ptr", ("ptr",)),
            "scale": ("gdn_scale", ("f32",)),
            "T": ("gdn_t", ("i32", "i64")),
            "H": ("gdn_h", ("i32", "i64")),
            "HV": ("gdn_hv", ("i32", "i64")),
            "K": ("gdn_k", ("i32", "i64")),
            "V": ("gdn_v", ("i32", "i64")),
            "qs0": ("src0_s3", ("i64", "i32")), "qs1": ("src0_s2", ("i64", "i32")),
            "qs2": ("src0_s1", ("i64", "i32")), "qs3": ("src0_s0", ("i64", "i32")),
            "ks0": ("src1_s3", ("i64", "i32")), "ks1": ("src1_s2", ("i64", "i32")),
            "ks2": ("src1_s1", ("i64", "i32")), "ks3": ("src1_s0", ("i64", "i32")),
            "vs0": ("src2_s3", ("i64", "i32")), "vs1": ("src2_s2", ("i64", "i32")),
            "vs2": ("src2_s1", ("i64", "i32")), "vs3": ("src2_s0", ("i64", "i32")),
            "gs0": ("src3_s3", ("i64", "i32")), "gs1": ("src3_s2", ("i64", "i32")),
            "gs2": ("src3_s1", ("i64", "i32")),
            "bs0": ("gdn_bs3", ("i64", "i32")), "bs1": ("gdn_bs2", ("i64", "i32")),
            "bs2": ("gdn_bs1", ("i64", "i32")),
            "ss0": ("gdn_ss3", ("i64", "i32")), "ss1": ("gdn_ss2", ("i64", "i32")),
            "ss2": ("gdn_ss1", ("i64", "i32")), "ss3": ("gdn_ss0", ("i64", "i32")),
        }
        for bk in (64, 128, 256):
            gdn_cands = [
                TuneCandidate(f"bk{bk}_bv16_w1", {"BK": bk, "BV": 16}, 1, 1, 1, 16, bk, bk),
                TuneCandidate(f"bk{bk}_bv16_w2", {"BK": bk, "BV": 16}, 2, 1, 1, 16, bk, bk),
                TuneCandidate(f"bk{bk}_bv32_w2", {"BK": bk, "BV": 32}, 2, 1, 1, 32, bk, bk),
            ]
            specs.append(KernelSpec(
                base_id=f"gdn_recurrent_f32_bk{bk}",
                op="GATED_DELTA_NET",
                kernel_source="flaggems_vllm.ops.FLA.fused_recurrent_gated_delta_rule::_recurrent_gdn_kernel (trial: runtime dims/strides)",
                loader=(lambda exp=gdn_expand: adapt_jit_runtime_dims(
                    importlib.import_module("flaggems_vllm.ops.FLA.fused_recurrent_gated_delta_rule")._recurrent_gdn_kernel,
                    strip_constexpr_params=("T", "H", "HV", "K", "V"),
                    expand_tuple_params=exp,
                )),
                signature_builder=(lambda _c, s=gdn_sig: dict(s)),
                constexpr_builder=lambda c: {
                    **c.constexprs,
                    "Cu": None, "Indices": None, "Accepted": None,
                    "POOL": 0, "bs3": 0, "IX": (0, 0), "WIDTH": 1,
                    "VARLEN": False, "INDEXED": False, "TABLE": False, "SPEC": False,
                    "INITIAL": True, "INPLACE": True, "VECTOR_BETA": False,
                    "NORMALIZE": False, "HAS_G": True, "HAS_BETA": True,
                },
                role_map=gdn_roles,
                grid_mode="gdn_recurrent_1d",
                contract={
                    "dtype_dst": "f32", "dtype_src": ["f32"],
                    "contiguous": False, "same_shape": False, "max_ne": 2147483647,
                    "head_dim": bk, "variant": "recurrent",
                },
                tune_group=f"gdn_recurrent_f32_bk{bk}",
                candidates=gdn_cands,
            ))

    # 28. SSM_CONV (Option 3A): _iluvatar/ops/conv_depthwise2d.py::conv_depthwise2d_forward_kernel
    if use_runtime_dim_shim and ((not fg_loaded) or has_module_attr("flag_gems.runtime.backend._iluvatar.ops.conv_depthwise2d", "conv_depthwise2d_forward_kernel")):
        conv_strip = (
            "in_n", "input_width", "out_c", "out_width",
            "input_n_stride", "input_c_stride", "input_width_stride",
            "weight_n_stride", "weight_width_stride",
            "output_n_stride", "output_c_stride", "output_width_stride",
        )
        conv_sig = {
            "input_pointer": "*fp32", "weight_pointer": "*fp32", "output_pointer": "*fp32",
            "in_n": "i32", "input_width": "i32", "out_c": "i32", "out_width": "i32",
            "input_n_stride": "i64", "input_c_stride": "i64", "input_width_stride": "i64",
            "weight_n_stride": "i64", "weight_width_stride": "i64",
            "output_n_stride": "i64", "output_c_stride": "i64", "output_width_stride": "i64",
        }
        conv_roles = {
            "input_pointer": ("src0", ("ptr",)),
            "weight_pointer": ("src1", ("ptr",)),
            "output_pointer": ("dst", ("ptr",)),
            "in_n": ("conv_n", ("i32", "i64")),
            "input_width": ("conv_in_w", ("i32", "i64")),
            "out_c": ("conv_c", ("i32", "i64")),
            "out_width": ("conv_out_w", ("i32", "i64")),
            "input_n_stride": ("src0_s2", ("i64", "i32")),
            "input_c_stride": ("src0_s1", ("i64", "i32")),
            "input_width_stride": ("src0_s0", ("i64", "i32")),
            "weight_n_stride": ("src1_s1", ("i64", "i32")),
            "weight_width_stride": ("src1_s0", ("i64", "i32")),
            "output_n_stride": ("dst_s2", ("i64", "i32")),
            "output_c_stride": ("dst_s0", ("i64", "i32")),
            "output_width_stride": ("dst_s1", ("i64", "i32")),
        }
        for cw in (2, 3, 4):
            conv_buckets = [
                ("dec", {"min_m": 1, "max_m": 1}, [
                    TuneCandidate("bm1_oc64_w4", {"BLOCK_M": 1, "BLOCK_OC": 64}, 4, 1, 1, 64, cw, 64),
                    TuneCandidate("bm1_oc128_w4", {"BLOCK_M": 1, "BLOCK_OC": 128}, 4, 1, 1, 128, cw, 128),
                ]),
                ("pre", {"min_m": 2, "max_m": 2147483647}, [
                    TuneCandidate("bm16_oc64_w4", {"BLOCK_M": 16, "BLOCK_OC": 64}, 4, 1, 16, 64, cw, 64),
                    TuneCandidate("bm32_oc64_w4", {"BLOCK_M": 32, "BLOCK_OC": 64}, 4, 1, 32, 64, cw, 64),
                    TuneCandidate("bm16_oc128_w8", {"BLOCK_M": 16, "BLOCK_OC": 128}, 8, 1, 16, 128, cw, 128),
                ]),
            ]
            for btag, sbucket, cands in conv_buckets:
                specs.append(KernelSpec(
                    base_id=f"ssm_conv_f32_w{cw}_{btag}",
                    op="SSM_CONV",
                    kernel_source="flag_gems.runtime.backend._iluvatar.ops.conv_depthwise2d::conv_depthwise2d_forward_kernel (trial: runtime dims/strides)",
                    loader=(lambda st=conv_strip: adapt_jit_runtime_dims(
                        importlib.import_module("flag_gems.runtime.backend._iluvatar.ops.conv_depthwise2d").conv_depthwise2d_forward_kernel,
                        strip_constexpr_params=st,
                    )),
                    signature_builder=(lambda _c, s=conv_sig: dict(s)),
                    constexpr_builder=(lambda c, w=cw: {
                        **c.constexprs,
                        "bias_pointer": None,
                        "input_height": 1, "out_height": 1,
                        "input_height_stride": 0, "weight_height_stride": 0, "output_height_stride": 0,
                        "channel_multiplier": 1, "weight_height": 1, "weight_width": w,
                        "stride_height": 1, "stride_width": 1,
                        "padding_height": 0, "padding_width": 0,
                        "dilation_height": 1, "dilation_width": 1,
                        "HAS_BIAS": False,
                    }),
                    role_map=conv_roles,
                    grid_mode="ssm_conv_2d",
                    contract={
                        "dtype_dst": "f32", "dtype_src": ["f32", "f32"],
                        "contiguous": False, "same_shape": False, "max_ne": 2147483647,
                        "conv_width": cw, "variant": "depthwise2d", "shape_bucket": sbucket,
                    },
                    tune_group=f"ssm_conv_f32_w{cw}_{btag}",
                    candidates=cands,
                ))

    # 29. ROPE (M-RoPE & IMRoPE): flag_gems.fused.mrope::_mrope_key_tail_kernel (Option 1A trial)
    if use_runtime_dim_shim and ((not fg_loaded) or has_module_attr("flag_gems.fused.mrope", "_mrope_key_tail_kernel")):
        for dt in ("f32", "f16"):
            for hd in (32, 64, 128, 256):
                for inter in (0, 1):
                    itag = "imrope" if inter else "mrope"
                    specs.append(KernelSpec(
                        base_id=f"rope_{itag}_{dt}_d{hd}",
                        op="ROPE",
                        kernel_source="flag_gems.fused.mrope::_mrope_key_tail_kernel (trial: runtime dims/sections)",
                        loader=lambda: adapt_jit_runtime_dims(
                            importlib.import_module("flag_gems.fused.mrope")._mrope_key_tail_kernel,
                            strip_constexpr_params=("n_tokens", "k_heads", "head_size", "st", "sh", "sw"),
                            helper_adapters={
                                "_axis_for_pair": lambda fn: adapt_jit_runtime_dims(
                                    fn, strip_constexpr_params=("st", "sh", "sw"),
                                ),
                            },
                        ),
                        signature_builder=(lambda _c, d=dt: {
                            "k": GGML_TO_TRITON_PTR[d],
                            "cache": "*fp32",
                            "pos": "*i32",
                            "n_tokens": "i32",
                            "k_heads": "i32",
                            "head_size": "i32",
                            "st": "i32",
                            "sh": "i32",
                            "sw": "i32",
                        }),
                        constexpr_builder=(lambda _c, rdim=hd, iv=bool(inter): {
                            "axis_map": None,
                            "rotary_dim": rdim,
                            "interleaved": iv,
                            "glm": False,
                            "neox": True,
                            "q_heads_done": 0,
                            "BLOCK": rdim // 2,
                        }),
                        role_map={
                            "k": ("dst", ("ptr",)),
                            "cache": ("rope_cos_ptr", ("ptr",)),
                            "pos": ("src1", ("ptr",)),
                            "n_tokens": ("rope_seq_len", ("i32", "i64")),
                            "k_heads": ("mrope_n_heads", ("i32", "i64")),
                            "head_size": ("mrope_head_size", ("i32", "i64")),
                            "st": ("mrope_st", ("i32", "i64")),
                            "sh": ("mrope_sh", ("i32", "i64")),
                            "sw": ("mrope_sw", ("i32", "i64")),
                        },
                        grid_mode="mrope_2d",
                        contract={
                            "dtype_dst": dt, "dtype_src": [dt, "i32"],
                            "contiguous": True, "same_shape": True, "max_ne": 2147483647,
                            "head_dim": hd, "mrope_interleaved": inter, "variant": "mrope",
                        },
                        tune_group=f"rope_{itag}_{dt}_d{hd}",
                        candidates=[
                            TuneCandidate("w2", {}, 2, 1, 1, hd, 1, hd // 2),
                            TuneCandidate("w4", {}, 4, 1, 1, hd, 1, hd // 2),
                        ],
                    ))

    # 30. L2_NORM (norm stage): flag_gems.ops.vector_norm::l2_norm_kernel (composed with CLAMP + DIV)
    if (not fg_loaded) or has_module_attr("flag_gems.ops.vector_norm", "l2_norm_kernel"):
        l2_cands = [
            TuneCandidate("bm4_bn128_w4", {"BLOCK_M": 4, "BLOCK_N": 128}, 4, 1, 4, 128, 1, 128),
            TuneCandidate("bm4_bn256_w4", {"BLOCK_M": 4, "BLOCK_N": 256}, 4, 1, 4, 256, 1, 256),
            TuneCandidate("bm8_bn128_w4", {"BLOCK_M": 8, "BLOCK_N": 128}, 4, 1, 8, 128, 1, 128),
        ]
        specs.append(KernelSpec(
            base_id="l2_norm_f32_norm",
            op="L2_NORM",
            kernel_source="flag_gems.ops.vector_norm::l2_norm_kernel",
            loader=lambda: unwrap_jit(importlib.import_module("flag_gems.ops.vector_norm").l2_norm_kernel),
            signature_builder=lambda _c: {
                "X": "*fp32", "Out": "*fp32", "M": "i64", "N": "i64",
            },
            constexpr_builder=lambda c: dict(c.constexprs),
            role_map={
                "X": ("src0", ("ptr",)),
                "Out": ("ws_ptr", ("ptr",)),
                "M": ("nrows", ("i64", "i32")),
                "N": ("ne0", ("i64", "i32")),
            },
            grid_mode="l2_norm_1d",
            contract={
                "dtype_dst": "f32", "dtype_src": ["f32"],
                "contiguous": True, "same_shape": False, "max_ne": 2147483647,
                "variant": "norm",
            },
            tune_group="l2_norm_f32_norm",
            candidates=l2_cands,
        ))

    return specs


# ---------------------------------------------------------------------------
# Compilation, Autotuning & Manifest Emission
# ---------------------------------------------------------------------------


def _triton_sig_type_to_llir_kind(sig_type: str) -> Optional[str]:
    if sig_type.startswith("*"):
        return "ptr"
    if sig_type in ("i32", "u32"):
        return "i32"
    if sig_type in ("i64", "u64"):
        return "i64"
    if sig_type == "fp32":
        return "f32"
    if sig_type == "fp64":
        return "f64"
    return None


def _llir_params_match_names(
    cand_names: Sequence[str],
    params: Sequence[Dict[str, Any]],
    role_map: Dict[str, Tuple[str, Tuple[str, ...]]],
    sig_dict: Optional[Dict[str, str]] = None,
) -> bool:
    trailing_n = len(params) - len(cand_names)
    if trailing_n < 0 or trailing_n > 2:
        return False
    for idx, pname in enumerate(cand_names):
        _, allowed_kinds = role_map[pname]
        p_kind = params[idx]["kind"]
        if p_kind not in allowed_kinds:
            return False
        if sig_dict is not None and pname in sig_dict:
            exact_kind = _triton_sig_type_to_llir_kind(sig_dict[pname])
            if exact_kind is not None and p_kind != exact_kind:
                return False
    for tp in params[len(cand_names) :]:
        if tp["kind"] != "ptr":
            return False
    return True


def _resolve_active_llir_names(
    ordered_names: Sequence[str],
    optional_dropped_params: Sequence[str],
    params: Sequence[Dict[str, Any]],
    role_map: Dict[str, Tuple[str, Tuple[str, ...]]],
    sig_dict: Optional[Dict[str, str]] = None,
) -> Optional[List[str]]:
    full = list(ordered_names)
    opt_drop = [a for a in optional_dropped_params if a in ordered_names]
    full_reduced = [a for a in ordered_names if a not in opt_drop] if opt_drop else None

    # Pass 1: enforce exact Triton signature kinds (prevents a dropped i32 param like K or M
    # from falsely matching a shifted i64 stride when trailing scratch pointers are present).
    # Pass 2: fall back to role_map allowed_kinds only if no exact match exists.
    sig_passes = (sig_dict, None) if sig_dict is not None else (None,)
    for use_sig in sig_passes:
        if _llir_params_match_names(full, params, role_map, use_sig):
            return full
        if full_reduced is not None and _llir_params_match_names(full_reduced, params, role_map, use_sig):
            return full_reduced
        if opt_drop and len(opt_drop) <= 6:
            matches: List[List[str]] = []
            for mask in range(1, (1 << len(opt_drop)) - 1):
                drop_set = {opt_drop[i] for i in range(len(opt_drop)) if (mask & (1 << i))}
                cand_names = [a for a in ordered_names if a not in drop_set]
                if _llir_params_match_names(cand_names, params, role_map, use_sig):
                    matches.append(cand_names)
            if len(matches) == 1:
                return matches[0]
            if matches:
                break
    return None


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
    # (e.g. ok_ptr when NUM_K_HEADS=0, or stride_xm/stride_ym when BATCH_M=1),
    # detect that cleanly by verifying parameter kinds and trailing scratch ptrs.
    active_names = list(ordered_names)
    resolved_names = _resolve_active_llir_names(
        ordered_names, spec.optional_dropped_params, params, spec.role_map, sig_dict
    )
    if resolved_names is not None:
        active_names = resolved_names
    elif len(params) < len(ordered_names):
        reduced_len = len([a for a in ordered_names if a not in spec.optional_dropped_params])
        raise RuntimeError(
            f"{kernel_id}: LLIR param count {len(params)} < expected {len(ordered_names)} "
            f"(reduced={reduced_len}), params={params}"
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
                attrs=spec.attrs, extra_options=spec.compile_options,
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
        valid_results = [item for item in compiled_results if item[0] < (1 << 59)]
        selected = (valid_results if valid_results else compiled_results)[:emit_k]
    else:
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
        sdpa_mod, fg_sdpa = resolved_sdpa
        qa = torch.randn((1, 16, 64, 128), dtype=torch.float16, device="cuda")
        ka = torch.randn((1, 8, 128, 128), dtype=torch.float16, device="cuda")
        va = torch.randn((1, 8, 128, 128), dtype=torch.float16, device="cuda")
        # CoreX BI-V150 LLVM mis-folds exp2(-inf - m_ij) -> 1.0 in generic flag_gems.ops.attention::_attn_fwd
        # when HAS_ATTN_MASK=False (leaving l_i = 1.0 + sum(p)); pass an all-zero mask to match our C++ dispatch.
        if sdpa_mod == "flag_gems.ops.attention":
            zero_mask = torch.zeros((1, 1, 64, 128), dtype=torch.float16, device="cuda").expand(1, 16, 64, 128)
            oa = fg_sdpa(qa, ka, va, attn_mask=zero_mask, enable_gqa=True)
        else:
            oa = fg_sdpa(qa, ka, va, enable_gqa=True)
        kr = ka.float().repeat_interleave(2, dim=1)
        vr = va.float().repeat_interleave(2, dim=1)
        sc = torch.matmul(qa.float(), kr.transpose(-2, -1)) / math.sqrt(128.0)
        ref_a = torch.matmul(torch.softmax(sc, dim=-1), vr).half()
        torch.testing.assert_close(oa, ref_a, rtol=1e-2, atol=2e-2)

    print("FlagGems _iluvatar --verify PASSED (ADD, MUL, UNARY, LINEAR, MV, RMS_NORM, SOFT_MAX, ROPE, FLASH_ATTN_EXT).", flush=True)


# ---------------------------------------------------------------------------
# Spec Filtering & Incremental Bundle Update Helpers
# ---------------------------------------------------------------------------


def filter_kernel_specs(
    specs: Sequence[KernelSpec],
    *,
    only: Optional[str] = None,
    filter_id: Optional[str] = None,
) -> List[KernelSpec]:
    """Filter kernel specs by optional --only op list and --filter-id base_id prefixes."""
    filtered = list(specs)
    if only is not None:
        want = {s.strip().upper() for s in only.split(",") if s.strip()}
        if not want:
            raise RuntimeError(f"--only specified no valid ops: {only!r}")
        filtered = [s for s in filtered if s.op in want]
        if not filtered:
            raise RuntimeError(f"--only matched zero specs: {only}")
    if filter_id is not None:
        prefixes = tuple(p.strip() for p in filter_id.split(",") if p.strip())
        if not prefixes:
            raise RuntimeError(f"--filter-id specified no valid prefixes: {filter_id!r}")
        filtered = [s for s in filtered if s.base_id.startswith(prefixes)]
        if not filtered:
            suffix = f" (after --only {only})" if only is not None else ""
            raise RuntimeError(f"--filter-id matched zero specs: {filter_id}{suffix}")
    return filtered


def _manifest_entry_tune_group(entry: Dict[str, Any]) -> str:
    tune = entry.get("tune")
    if isinstance(tune, dict):
        group = tune.get("group")
        if isinstance(group, str) and group:
            return group
    entry_id = entry.get("id")
    return entry_id if isinstance(entry_id, str) else ""


def compute_replaced_tune_groups(
    specs: Sequence[KernelSpec],
    new_kernels: Sequence[Dict[str, Any]] = (),
) -> Set[str]:
    """Compute tune groups replaced by compiled specs and newly emitted manifest entries."""
    groups: Set[str] = set()
    for spec in specs:
        grp = spec.tune_group or spec.base_id
        if grp:
            groups.add(grp)
    for entry in new_kernels:
        if isinstance(entry, dict):
            grp = _manifest_entry_tune_group(entry)
            if grp:
                groups.add(grp)
    return groups


def _validate_manifest_dict(data: Any, manifest_path: str, expected_arch: str) -> Dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError(f"--update-bundle expected JSON object in {manifest_path}")

    schema_ver = data.get("schema_version")
    if type(schema_ver) is not int or schema_ver != SCHEMA_VERSION:
        raise ValueError(
            f"--update-bundle schema_version mismatch in {manifest_path}: "
            f"existing={schema_ver!r}, expected={SCHEMA_VERSION!r}"
        )

    target = data.get("target")
    if not isinstance(target, dict):
        raise ValueError(f"--update-bundle missing 'target' object in {manifest_path}")
    existing_arch = target.get("arch")
    if existing_arch != expected_arch:
        raise ValueError(
            f"--update-bundle target.arch mismatch in {manifest_path}: "
            f"existing={existing_arch!r}, expected={expected_arch!r}"
        )

    kernels = data.get("kernels")
    if not isinstance(kernels, list):
        raise ValueError(f"--update-bundle invalid 'kernels' list in {manifest_path}")
    return data


def load_and_validate_existing_manifest(manifest_path: str, expected_arch: str) -> Dict[str, Any]:
    """Load and validate an existing bundle manifest.json before incremental update."""
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"--update-bundle requires an existing manifest: {manifest_path}")
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--update-bundle failed to parse existing manifest {manifest_path}: {exc}") from exc
    return _validate_manifest_dict(data, manifest_path, expected_arch)


def _resolve_bundle_cubin_path(bundle_dir: str, artifact: Any) -> Optional[str]:
    """Return safe normalized path for a .cubin artifact strictly inside bundle_dir, else None."""
    if not isinstance(artifact, str) or not artifact or not artifact.endswith(".cubin"):
        return None
    if os.path.isabs(artifact):
        return None
    bundle_real = os.path.realpath(bundle_dir)
    raw_path = os.path.normpath(os.path.join(bundle_real, artifact))
    try:
        if os.path.commonpath([bundle_real, raw_path]) != bundle_real or raw_path == bundle_real:
            return None
        cand_real = os.path.realpath(raw_path)
        if os.path.commonpath([bundle_real, cand_real]) != bundle_real or cand_real == bundle_real:
            return None
    except ValueError:
        return None
    return raw_path


def merge_manifest_for_update(
    existing_manifest: Dict[str, Any],
    new_kernels: Sequence[Dict[str, Any]],
    replaced_groups: Set[str],
    *,
    new_flaggems_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Merge newly compiled kernels into an existing manifest, replacing only replaced_groups.

    Returns (merged_manifest, kept_kernels, replaced_kernels).
    """
    kept_kernels: List[Dict[str, Any]] = []
    replaced_kernels: List[Dict[str, Any]] = []
    for entry in existing_manifest.get("kernels", []):
        if isinstance(entry, dict) and _manifest_entry_tune_group(entry) in replaced_groups:
            replaced_kernels.append(entry)
        else:
            kept_kernels.append(entry)

    merged: Dict[str, Any] = {}
    for key, val in existing_manifest.items():
        if key == "kernels":
            continue
        merged[key] = copy.deepcopy(val)

    if new_flaggems_meta:
        if isinstance(merged.get("flaggems"), dict):
            for fk, fv in new_flaggems_meta.items():
                if fk not in merged["flaggems"] and fv:
                    merged["flaggems"][fk] = fv
        elif "flaggems" not in merged:
            merged["flaggems"] = copy.deepcopy(new_flaggems_meta)

    merged["kernels"] = kept_kernels + list(new_kernels)
    return merged, kept_kernels, replaced_kernels


def prune_orphaned_cubins(
    bundle_dir: str,
    replaced_kernels: Sequence[Dict[str, Any]],
    active_kernels: Sequence[Dict[str, Any]],
) -> List[str]:
    """Delete .cubin files inside bundle_dir owned by replaced_kernels and not referenced by active_kernels."""
    referenced_paths: Set[str] = set()
    for entry in active_kernels:
        if isinstance(entry, dict):
            resolved = _resolve_bundle_cubin_path(bundle_dir, entry.get("artifact"))
            if resolved is not None:
                referenced_paths.add(resolved)

    candidate_paths: Dict[str, str] = {}
    for entry in replaced_kernels:
        if isinstance(entry, dict):
            artifact = entry.get("artifact")
            resolved = _resolve_bundle_cubin_path(bundle_dir, artifact)
            if resolved is not None and resolved not in referenced_paths and resolved not in candidate_paths:
                candidate_paths[resolved] = str(artifact)

    deleted: List[str] = []
    for abs_path, art_name in candidate_paths.items():
        if os.path.isfile(abs_path):
            os.unlink(abs_path)
            deleted.append(art_name)
    return deleted


def write_manifest_atomic(manifest_path: str, manifest: Dict[str, Any]) -> None:
    """Write manifest.json atomically via a temp file in bundle_dir + os.replace."""
    bundle_dir = os.path.dirname(os.path.abspath(manifest_path))
    os.makedirs(bundle_dir, exist_ok=True)
    mode = (os.stat(manifest_path).st_mode & 0o777) if os.path.exists(manifest_path) else 0o644
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=bundle_dir,
            prefix=".manifest.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = f.name
            json.dump(manifest, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, manifest_path)
        tmp_path = None
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def update_bundle_on_disk(
    *,
    bundle_dir: str,
    expected_arch: str,
    new_kernels: Sequence[Dict[str, Any]],
    replaced_groups: Set[str],
    existing_manifest: Optional[Dict[str, Any]] = None,
    new_flaggems_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """Validate, merge, atomically write manifest.json, and prune orphaned .cubin files.

    Returns (merged_manifest, kept_kernels, replaced_kernels, deleted_cubins).
    """
    manifest_path = os.path.join(bundle_dir, "manifest.json")
    if existing_manifest is None:
        manifest_data = load_and_validate_existing_manifest(manifest_path, expected_arch)
    else:
        manifest_data = _validate_manifest_dict(existing_manifest, manifest_path, expected_arch)

    merged_manifest, kept_kernels, replaced_kernels = merge_manifest_for_update(
        manifest_data,
        new_kernels,
        replaced_groups,
        new_flaggems_meta=new_flaggems_meta,
    )
    write_manifest_atomic(manifest_path, merged_manifest)
    deleted_cubins = prune_orphaned_cubins(bundle_dir, replaced_kernels, merged_manifest["kernels"])
    return merged_manifest, kept_kernels, replaced_kernels, deleted_cubins


def main():
    ap = argparse.ArgumentParser(
        description="Compile unmodified FlagGems (_iluvatar) kernels via triton.compile + autotune for BI-V150."
    )
    ap.add_argument("--out-dir", help="Root output directory (writes <out-dir>/iluvatar/<arch>/)")
    ap.add_argument("--flat", action="store_true", help="Write directly into --out-dir without iluvatar/<arch>/ nesting")
    ap.add_argument("--flaggems-src", default=None, help="Path to FlagGems repo or FlagGems/src (optional if installed)")
    ap.add_argument(
        "--flaggems-ext-src",
        "--flaggems-vllm-src",
        dest="flaggems_ext_src",
        default=None,
        help="Path to FlagGems extension repo (e.g. FlagGems-vllm or its src/) for GDN / MoE align kernels",
    )
    ap.add_argument(
        "--no-runtime-dim-shim",
        action="store_true",
        help="Disable Option 1A trial runtime-dim AST adaptation (skip kernels requiring dynamic non-tile dims)",
    )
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
    ap.add_argument("--only", default=None, help="Comma-separated op filter (e.g. ADD,MUL_MAT,MUL_MAT_ID,GATED_DELTA_NET)")
    ap.add_argument(
        "--filter-id",
        default=None,
        help="Comma-separated base_id prefix filter applied after --only (e.g. moe_wna16_words,mv_f16)",
    )
    ap.add_argument(
        "--update-bundle",
        action="store_true",
        help="Incrementally update existing <bundle_dir>/manifest.json, replacing compiled tune groups and pruning orphaned cubins",
    )
    ap.add_argument("--dry-run-specs", action="store_true", help="Print the FlagGems kernel catalog and exit without compiling")
    ap.add_argument("--verify", action="store_true", help="Run live FlagGems _iluvatar GPU parity checks after compile")
    args = ap.parse_args()

    use_rdim = not args.no_runtime_dim_shim
    if args.dry_run_specs:
        specs = build_all_kernel_specs(fg_loaded=False, ext_loaded=True, use_runtime_dim_shim=use_rdim)
        specs = filter_kernel_specs(specs, only=args.only, filter_id=args.filter_id)
        ops = sorted({s.op for s in specs})
        print(
            f"FlagGems _iluvatar AOT catalog: {len(specs)} kernel specs across {len(ops)} ops "
            f"[runtime_dim_shim={'on (trial)' if use_rdim else 'off'}]: {', '.join(ops)}"
        )
        for s in specs:
            print(f"  - {s.base_id:48s} op={s.op:15s} grid={s.grid_mode:20s} cands={len(s.candidates):2d} src={s.kernel_source}")
        return

    if not args.out_dir:
        ap.error("--out-dir is required unless --dry-run-specs is passed")

    import torch
    import triton

    load_flaggems_iluvatar(args.flaggems_src)
    ext_loaded = load_flaggems_ext(args.flaggems_ext_src)
    fg_commit = detect_flaggems_commit(args.flaggems_src)
    ext_commit = detect_ext_commit(args.flaggems_ext_src) if ext_loaded else ""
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
    manifest_path = os.path.join(bundle_dir, "manifest.json")
    existing_manifest: Optional[Dict[str, Any]] = None
    if args.update_bundle:
        existing_manifest = load_and_validate_existing_manifest(manifest_path, arch_name)

    try:
        flagtree_ver = md.version("flagtree")
    except md.PackageNotFoundError:
        flagtree_ver = "unknown"

    specs = build_all_kernel_specs(fg_loaded=True, ext_loaded=ext_loaded, use_runtime_dim_shim=use_rdim)
    specs = filter_kernel_specs(specs, only=args.only, filter_id=args.filter_id)

    if not args.update_bundle:
        os.makedirs(bundle_dir, exist_ok=True)

    eff_autotune = args.autotune_mode if has_gpu else "off"
    print(
        f"Compiling {len(specs)} FlagGems (_iluvatar, commit={fg_commit}, ext={ext_commit or 'none'}, "
        f"rdim_shim={RUNTIME_DIM_SHIM_TAG if use_rdim else 'off'}) kernel specs via triton.compile "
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

    flaggems_meta: Dict[str, Any] = {
        "backend": "_iluvatar",
        "commit": fg_commit,
        "autotune_mode": eff_autotune,
    }
    if ext_commit:
        flaggems_meta["ext_commit"] = ext_commit
    if use_rdim:
        flaggems_meta["runtime_dim_shim"] = RUNTIME_DIM_SHIM_TAG

    if args.update_bundle:
        replaced_groups = compute_replaced_tune_groups(specs, kernels)
        merged_manifest, kept_kernels, replaced_kernels, deleted_cubins = update_bundle_on_disk(
            bundle_dir=bundle_dir,
            expected_arch=arch_name,
            new_kernels=kernels,
            replaced_groups=replaced_groups,
            existing_manifest=existing_manifest,
            new_flaggems_meta=flaggems_meta,
        )
        print(
            f"Updated {manifest_path}: kept {len(kept_kernels)}, replaced {len(replaced_kernels)}, "
            f"added {len(kernels)}, total {len(merged_manifest['kernels'])} kernel(s), "
            f"deleted {len(deleted_cubins)} orphaned cubin(s) in {time.monotonic() - t_start:.1f}s.",
            flush=True,
        )
    else:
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
            "flaggems": flaggems_meta,
            "kernels": kernels,
        }
        write_manifest_atomic(manifest_path, manifest)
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
