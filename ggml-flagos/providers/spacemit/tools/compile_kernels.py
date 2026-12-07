#!/usr/bin/env python3
"""Offline FlagGems AOT kernel compiler for FlagOS SpacemiT K3 (A100, arch 0xA064).

Compiles unmodified FlagGems (_spacemit) Triton kernels with spine-triton
(triton==3.6.0+spacemit.b1), verifies each kernel's exact LLVM IR C ABI
signature and ELF64 RISC-V header, computes SHA-256 digests, and writes a
zero-Python runtime bundle:

    <out-dir>/spacemit/a100/manifest.json
    <out-dir>/spacemit/a100/<kernel_id>.so

Run on the K3 host inside your spine-triton Python environment:
    python3 compile_kernels.py \
        --flaggems-src /root/FlagGems-24c288c6/src \
        --out-dir /root/flagos-spacemit-kernels \
        --verify
"""

import argparse
import hashlib
import importlib
import importlib.metadata as md
import json
import os
import re
import struct
import subprocess
import sys
import time


EM_RISCV = 243
ELFCLASS64 = 2
ELFDATA2LSB = 1

SCHEMA_VERSION = 1
TARGET_BACKEND = "spacemit"
TARGET_ARCH = "a100"
TARGET_ARCH_ID = "0xA064"
TARGET_VECTOR_BITS = 1024
TARGET_N_AI_CORES = 8


def build_kernel_specs():
    """Return the verified Phase 1 In-Launch Grid{8} FlagGems kernel specs."""
    return [
        {
            "id": "add_f32",
            "op": "ADD",
            "module": "flag_gems.runtime.backend._spacemit.ops.add",
            "attr": "add_kernel_tt",
            "symbol": "add_kernel_tt",
            "sig": {
                "A_ptr": "*fp32",
                "B_ptr": "*fp32",
                "Out_ptr": "*fp32",
                "alpha": "fp32",
                "n_elements": "i32",
            },
            "constexprs": {"BLOCK_SIZE": 512, "NUM_CTAS": 8},
            "launch_mode": "in_launch",
            "num_ctas": 8,
            "contract": {
                "dtype_dst": "f32",
                "dtype_src": ["f32", "f32"],
                "contiguous": True,
                "same_shape": True,
                "max_ne": 2147483647,
            },
            "args": [
                {"role": "src0", "kind": "memref0d"},
                {"role": "src1", "kind": "memref0d"},
                {"role": "dst", "kind": "memref0d"},
                {"role": "const_f32_one", "kind": "f32"},
                {"role": "nelements", "kind": "i32"},
            ],
            "expected_llir_types": [
                "i64",
                "i64", "ptr",
                "i64", "ptr",
                "i64", "ptr",
                "float",
                "i32",
                "i32", "i32", "i32",
            ],
        },
        {
            "id": "mul_f32",
            "op": "MUL",
            "module": "flag_gems.runtime.backend._spacemit.ops.mul",
            "attr": "mul_kernel_tt",
            "symbol": "mul_kernel_tt",
            "sig": {
                "A_ptr": "*fp32",
                "B_ptr": "*fp32",
                "Out_ptr": "*fp32",
                "n_elements": "i32",
            },
            "constexprs": {"BLOCK_SIZE": 512, "NUM_CTAS": 8},
            "launch_mode": "in_launch",
            "num_ctas": 8,
            "contract": {
                "dtype_dst": "f32",
                "dtype_src": ["f32", "f32"],
                "contiguous": True,
                "same_shape": True,
                "max_ne": 2147483647,
            },
            "args": [
                {"role": "src0", "kind": "memref0d"},
                {"role": "src1", "kind": "memref0d"},
                {"role": "dst", "kind": "memref0d"},
                {"role": "nelements", "kind": "i32"},
            ],
            "expected_llir_types": [
                "i64",
                "i64", "ptr",
                "i64", "ptr",
                "i64", "ptr",
                "i32",
                "i32", "i32", "i32",
            ],
        },
        {
            "id": "scale_f32",
            "op": "SCALE",
            "module": "flag_gems.runtime.backend._spacemit.ops.mul",
            "attr": "mul_kernel_ts",
            "symbol": "mul_kernel_ts",
            "sig": {
                "A_ptr": "*fp32",
                "Out_ptr": "*fp32",
                "scalar_val": "fp32",
                "n_elements": "i32",
            },
            "constexprs": {"BLOCK_SIZE": 512, "NUM_CTAS": 8},
            "launch_mode": "in_launch",
            "num_ctas": 8,
            "contract": {
                "dtype_dst": "f32",
                "dtype_src": ["f32"],
                "contiguous": True,
                "same_shape": True,
                "require_zero_bias": True,
                "max_ne": 2147483647,
            },
            "args": [
                {"role": "src0", "kind": "memref0d"},
                {"role": "dst", "kind": "memref0d"},
                {"role": "op_param_f32_0", "kind": "f32"},
                {"role": "nelements", "kind": "i32"},
            ],
            "expected_llir_types": [
                "i64",
                "i64", "ptr",
                "i64", "ptr",
                "float",
                "i32",
                "i32", "i32", "i32",
            ],
        },
        {
            "id": "clamp_f32",
            "op": "CLAMP",
            "module": "flag_gems.runtime.backend._spacemit.ops.clamp",
            "attr": "clamp_kernel",
            "symbol": "clamp_kernel",
            "sig": {
                "A_ptr": "*fp32",
                "Out_ptr": "*fp32",
                "mini": "fp32",
                "maxi": "fp32",
                "n_elements": "i32",
            },
            "constexprs": {"BLOCK_SIZE": 512, "NUM_CTAS": 8},
            "launch_mode": "in_launch",
            "num_ctas": 8,
            "contract": {
                "dtype_dst": "f32",
                "dtype_src": ["f32"],
                "contiguous": True,
                "same_shape": True,
                "max_ne": 2147483647,
            },
            "args": [
                {"role": "src0", "kind": "memref0d"},
                {"role": "dst", "kind": "memref0d"},
                {"role": "op_param_f32_0", "kind": "f32"},
                {"role": "op_param_f32_1", "kind": "f32"},
                {"role": "nelements", "kind": "i32"},
            ],
            "expected_llir_types": [
                "i64",
                "i64", "ptr",
                "i64", "ptr",
                "float",
                "float",
                "i32",
                "i32", "i32", "i32",
            ],
        },
        {
            "id": "silu_f32",
            "op": "UNARY",
            "module": "flag_gems.runtime.backend._spacemit.ops.silu",
            "attr": "silu_forward_kernel",
            "symbol": "silu_forward_kernel",
            "sig": {
                "X_ptr": "*fp32",
                "Out_ptr": "*fp32",
                "n_elements": "i32",
            },
            "constexprs": {"BLOCK_SIZE": 512, "NUM_CTAS": 8},
            "launch_mode": "in_launch",
            "num_ctas": 8,
            "contract": {
                "dtype_dst": "f32",
                "dtype_src": ["f32"],
                "unary_op": "silu",
                "contiguous": True,
                "same_shape": True,
                "max_nrows": 1,
                "max_ne": 2147483647,
            },
            "args": [
                {"role": "src0", "kind": "memref0d"},
                {"role": "dst", "kind": "memref0d"},
                {"role": "nelements", "kind": "i32"},
            ],
            "expected_llir_types": [
                "i64",
                "i64", "ptr",
                "i64", "ptr",
                "i32",
                "i32", "i32", "i32",
            ],
        },
        {
            "id": "sigmoid_f32",
            "op": "UNARY",
            "module": "flag_gems.runtime.backend._spacemit.ops.sigmoid",
            "attr": "sigmoid_forward_kernel",
            "symbol": "sigmoid_forward_kernel",
            "sig": {
                "X_ptr": "*fp32",
                "Out_ptr": "*fp32",
                "n_elements": "i32",
            },
            "constexprs": {"BLOCK_SIZE": 512, "NUM_CTAS": 8},
            "launch_mode": "in_launch",
            "num_ctas": 8,
            "contract": {
                "dtype_dst": "f32",
                "dtype_src": ["f32"],
                "unary_op": "sigmoid",
                "contiguous": True,
                "same_shape": True,
                "max_nrows": 1,
                "max_ne": 2147483647,
            },
            "args": [
                {"role": "src0", "kind": "memref0d"},
                {"role": "dst", "kind": "memref0d"},
                {"role": "nelements", "kind": "i32"},
            ],
            "expected_llir_types": [
                "i64",
                "i64", "ptr",
                "i64", "ptr",
                "i32",
                "i32", "i32", "i32",
            ],
        },
    ]


def unwrap_jit(obj):
    import triton

    seen = set()
    cur = obj
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, triton.runtime.JITFunction):
            return cur
        if hasattr(cur, "fn"):
            cur = cur.fn
        elif hasattr(cur, "__wrapped__"):
            cur = cur.__wrapped__
        else:
            break
    raise TypeError(f"Could not unwrap JITFunction from {type(obj)}: {obj!r}")


def install_libdevice_import_shim():
    """Provide @triton.jit fallbacks only for unguarded top-level libdevice symbols
    missing in spine-triton b1 (hypot, atanh) so unmodified FlagGems imports cleanly.
    """
    import triton
    import triton.language as tl

    try:
        import triton.language.extra.cpu.libdevice as cpu_ld
    except Exception:
        return []

    shimmed = []
    if not hasattr(cpu_ld, "hypot"):
        @triton.jit
        def _shim_hypot(x, y):
            return tl.sqrt(x * x + y * y)

        cpu_ld.hypot = _shim_hypot
        shimmed.append("hypot")

    if not hasattr(cpu_ld, "atanh"):
        @triton.jit
        def _shim_atanh(x):
            return 0.5 * tl.log((1.0 + x) / (1.0 - x))

        cpu_ld.atanh = _shim_atanh
        shimmed.append("atanh")
    return shimmed


def verify_elf64_riscv(so_bytes, path_label):
    if len(so_bytes) < 64:
        raise RuntimeError(f"{path_label}: artifact too small ({len(so_bytes)} bytes)")
    if so_bytes[:4] != b"\x7fELF":
        raise RuntimeError(f"{path_label}: not an ELF binary")
    ei_class = so_bytes[4]
    ei_data = so_bytes[5]
    e_type, e_machine = struct.unpack_from("<HH", so_bytes, 16)
    if ei_class != ELFCLASS64 or ei_data != ELFDATA2LSB:
        raise RuntimeError(
            f"{path_label}: expected ELF64 LSB, got class={ei_class} data={ei_data}"
        )
    if e_type != 3:  # ET_DYN
        raise RuntimeError(f"{path_label}: expected ET_DYN shared object, got e_type={e_type}")
    if e_machine != EM_RISCV:
        raise RuntimeError(f"{path_label}: expected EM_RISCV ({EM_RISCV}), got e_machine={e_machine}")


def verify_elf_deps_and_symbol(so_path, symbol):
    if not os.path.isfile(so_path):
        raise RuntimeError(f"missing artifact: {so_path}")
    r_d = subprocess.run(["readelf", "-d", so_path], capture_output=True, text=True, check=False)
    if r_d.returncode == 0:
        for ln in r_d.stdout.splitlines():
            if "(NEEDED)" in ln:
                if "libpython" in ln or "libSpineTritonRuntime" in ln:
                    raise RuntimeError(
                        f"{so_path}: forbidden runtime dependency in DT_NEEDED: {ln.strip()}"
                    )
    r_nm = subprocess.run(["nm", "-D", "--defined-only", so_path], capture_output=True, text=True, check=False)
    if r_nm.returncode == 0:
        found = any(
            len(parts) >= 3 and parts[1] in ("T", "W") and parts[2] == symbol
            for parts in (ln.split() for ln in r_nm.stdout.splitlines())
        )
        if not found:
            raise RuntimeError(f"{so_path}: exported symbol '{symbol}' not found in dynamic symbol table")


def parse_llir_param_types(llir, symbol):
    pat = re.compile(r"define\s+void\s+@" + re.escape(symbol) + r"\s*\(([^)]*)\)")
    m = pat.search(llir)
    if not m:
        raise RuntimeError(f"LLIR signature for '@{symbol}' not found")
    raw_params = [p.strip() for p in m.group(1).split(",") if p.strip()]
    types = []
    for p in raw_params:
        # Tokens before the %arg name; take the base LLVM type (first token).
        toks = p.split()
        if not toks:
            continue
        types.append(toks[0])
    return types


def detect_flaggems_commit(flaggems_src):
    if flaggems_src:
        repo_dir = os.path.dirname(os.path.abspath(flaggems_src))
        r = subprocess.run(
            ["git", "-C", repo_dir, "rev-parse", "--short=8", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
        m = re.search(r"FlagGems-([0-9a-fA-F]{7,40})", os.path.abspath(flaggems_src))
        if m:
            return m.group(1).lower()
    return "24c288c6"


def verify_bundle(bundle_dir):
    manifest_path = os.path.join(bundle_dir, "manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(f"unsupported schema_version: {manifest.get('schema_version')}")
    target = manifest.get("target", {})
    if target.get("backend") != TARGET_BACKEND or target.get("arch") != TARGET_ARCH:
        raise RuntimeError(f"unexpected target in manifest: {target}")

    kernels = manifest.get("kernels", [])
    if not kernels:
        raise RuntimeError("manifest contains zero kernels")

    for k in kernels:
        art_path = os.path.join(bundle_dir, k["artifact"])
        with open(art_path, "rb") as f:
            data = f.read()
        digest = hashlib.sha256(data).hexdigest()
        if digest != k["sha256"]:
            raise RuntimeError(
                f"{k['id']}: SHA-256 mismatch (expected {k['sha256']}, got {digest})"
            )
        verify_elf64_riscv(data, art_path)
        verify_elf_deps_and_symbol(art_path, k["symbol"])
    print(f"Verified bundle OK: {manifest_path} ({len(kernels)} kernels)")


def compile_bundle(args):
    import triton
    from triton.backends.spine_triton.driver import CPUDriver
    from triton.compiler import ASTSource

    if args.flaggems_src:
        sys.path.insert(0, os.path.abspath(args.flaggems_src))

    triton.runtime.driver.set_active(CPUDriver())
    target = triton.runtime.driver.active.get_current_target()
    if getattr(target, "arch_id", None) != TARGET_ARCH_ID:
        raise RuntimeError(
            f"expected spine-triton target arch_id={TARGET_ARCH_ID}, got {target!r}"
        )

    shimmed = install_libdevice_import_shim()
    import flag_gems  # noqa: F401

    try:
        triton_ver = md.version("triton")
    except Exception:
        triton_ver = getattr(triton, "__version__", "unknown")

    fg_commit = args.flaggems_commit or detect_flaggems_commit(args.flaggems_src)
    bundle_dir = os.path.join(os.path.abspath(args.out_dir), TARGET_BACKEND, TARGET_ARCH)
    os.makedirs(bundle_dir, exist_ok=True)

    specs = build_kernel_specs()
    if args.only:
        want = {s.strip() for s in args.only.split(",") if s.strip()}
        specs = [s for s in specs if s["id"] in want]
        if not specs:
            raise RuntimeError(f"--only matched no kernels: {args.only}")

    print(
        f"Compiling {len(specs)} FlagGems ({fg_commit}) kernels with spine-triton {triton_ver} "
        f"for {target!r} (shimmed={shimmed}) -> {bundle_dir}"
    )

    manifest_kernels = []
    for i, spec in enumerate(specs, 1):
        t0 = time.monotonic()
        mod = importlib.import_module(spec["module"])
        jit_fn = unwrap_jit(getattr(mod, spec["attr"]))
        src = ASTSource(fn=jit_fn, signature=spec["sig"], constexprs=spec["constexprs"])
        compiled = triton.compile(src, target=target)

        so_bytes = compiled.asm["so"]
        if isinstance(so_bytes, str):
            so_bytes = so_bytes.encode("latin1")
        verify_elf64_riscv(so_bytes, spec["id"])

        llir = compiled.asm.get("llir") or compiled.asm.get("llvm") or ""
        if isinstance(llir, bytes):
            llir = llir.decode("utf-8", errors="replace")
        got_types = parse_llir_param_types(llir, spec["symbol"])
        if got_types != spec["expected_llir_types"]:
            raise RuntimeError(
                f"{spec['id']} ({spec['symbol']}): LLIR ABI mismatch: "
                f"expected {spec['expected_llir_types']}, got {got_types}"
            )

        artifact = f"{spec['id']}.so"
        art_path = os.path.join(bundle_dir, artifact)
        with open(art_path, "wb") as f:
            f.write(so_bytes)
        verify_elf_deps_and_symbol(art_path, spec["symbol"])

        sha256 = hashlib.sha256(so_bytes).hexdigest()
        dt = time.monotonic() - t0
        print(
            f"  [{i}/{len(specs)}] {spec['id']} -> {artifact} "
            f"({len(so_bytes)} B, {dt:.2f}s, sym={spec['symbol']}, abi={len(got_types)} args)"
        )

        manifest_kernels.append(
            {
                "id": spec["id"],
                "op": spec["op"],
                "artifact": artifact,
                "format": "elf64-riscv",
                "sha256": sha256,
                "symbol": spec["symbol"],
                "launch_mode": spec["launch_mode"],
                "num_ctas": spec["num_ctas"],
                "contract": spec["contract"],
                "args": spec["args"],
            }
        )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "target": {
            "backend": TARGET_BACKEND,
            "arch": TARGET_ARCH,
            "arch_id": TARGET_ARCH_ID,
            "vector_bits": TARGET_VECTOR_BITS,
            "n_ai_cores": TARGET_N_AI_CORES,
        },
        "compiler": {
            "name": "spine-triton",
            "version": triton_ver,
            "flaggems_commit": fg_commit,
        },
        "kernels": manifest_kernels,
    }

    manifest_path = os.path.join(bundle_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    print(f"Wrote {manifest_path}")
    if args.verify:
        verify_bundle(bundle_dir)


def main():
    ap = argparse.ArgumentParser(
        description="Offline FlagGems AOT kernel bundle compiler for SpacemiT K3 (A100)."
    )
    ap.add_argument(
        "--out-dir",
        required=True,
        help="Bundle root directory (writes <out-dir>/spacemit/a100/manifest.json and .so files)",
    )
    ap.add_argument(
        "--flaggems-src",
        default="",
        help="Path to FlagGems src/ directory (optional if flag_gems is already on PYTHONPATH)",
    )
    ap.add_argument(
        "--flaggems-commit",
        default="",
        help="Override FlagGems commit hash recorded in manifest.json",
    )
    ap.add_argument(
        "--only",
        default="",
        help="Optional comma-separated kernel IDs to compile",
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        help="Verify manifest, SHA-256 digests, ELF64 EM_RISCV headers, symbols, and DT_NEEDED",
    )
    ap.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify an existing bundle under <out-dir>/spacemit/a100 without compiling",
    )
    args = ap.parse_args()

    if args.verify_only:
        verify_bundle(os.path.join(os.path.abspath(args.out_dir), TARGET_BACKEND, TARGET_ARCH))
        return
    compile_bundle(args)


if __name__ == "__main__":
    main()
