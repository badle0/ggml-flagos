#!/usr/bin/env python3
"""Offline FlagTree AOT kernel compiler for FlagOS Iluvatar BI-V150 (ivcore11).

Compiles the Stage 1b kernel set with FlagTree, verifies each kernel's LLVM IR
parameter signature directly from compiler output, computes SHA-256 digests, and
writes the deck-layout bundle:

    <out-dir>/iluvatar/<arch>/manifest.json
    <out-dir>/iluvatar/<arch>/<kernel_id>.cubin

Run on the BI-V150 board inside the FlagOS CoreX 4.5.0 runtime environment:
    source /opt/flagos-venv/bin/activate
    PYTHONPATH=/opt/flagtree python compile_kernels.py --out-dir "$HOME/flagos-iluvatar-kernels"
"""

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import re
import sys

import torch
import triton
import triton.language as tl


@triton.jit
def flagos_add_f32_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def parse_llir_kernel_signature(llir_text: str, symbol: str):
    """Extract LLVM IR kernel signature directly from compiler output (handles nested parens like addrspace(1))."""
    if not llir_text:
        return None
    m = re.search(r"define\b[^\n]*@" + re.escape(symbol) + r"\s*\(", llir_text, re.MULTILINE)
    if m:
        found_sym = symbol
        start = m.end()
    else:
        m2 = re.search(
            r"define\b[^\n]*@([^\s(]*" + re.escape(symbol) + r"[^\s(]*)\s*\(",
            llir_text,
            re.MULTILINE,
        )
        if not m2:
            return None
        found_sym = m2.group(1)
        start = m2.end()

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

    parts = []
    cur = []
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


def infer_arch_name(target_arch):
    arch_int = int(target_arch) if isinstance(target_arch, int) or str(target_arch).isdigit() else -1
    if arch_int == 70:
        return "ivcore10", 7, 0
    if arch_int == 71:
        return "ivcore11", 7, 1
    if arch_int == 80:
        return "ivcore20", 8, 0
    if arch_int == 90:
        return "ivcore30", 9, 0
    return f"ivcore{target_arch}", arch_int // 10 if arch_int > 0 else 0, arch_int % 10 if arch_int > 0 else 0


def compile_add_f32(bundle_dir: str, target):
    kernel_id = "add_f32_contig_bs256"
    block_size = 256
    sample_n = 1024
    grid_x = (sample_n + block_size - 1) // block_size

    x = torch.empty(sample_n, dtype=torch.float32, device="cuda")
    y = torch.empty(sample_n, dtype=torch.float32, device="cuda")
    out = torch.empty(sample_n, dtype=torch.float32, device="cuda")

    compiled = flagos_add_f32_kernel.warmup(
        x, y, out, sample_n, BLOCK_SIZE=block_size, grid=(grid_x,)
    )

    cubin_bytes = compiled.asm.get("cubin")
    if not isinstance(cubin_bytes, (bytes, bytearray)) or len(cubin_bytes) == 0:
        raise RuntimeError(f"Expected non-empty 'cubin' stage in compiled.asm, got keys={list(compiled.asm.keys())}")

    meta = compiled.metadata
    entry_symbol = getattr(meta, "name", None) or getattr(compiled, "name", "flagos_add_f32_kernel")
    llir_text = compiled.asm.get("llir", "") if isinstance(compiled.asm.get("llir"), str) else ""
    llir_sig = parse_llir_kernel_signature(llir_text, entry_symbol)
    if llir_sig is None or len(llir_sig["params"]) < 4:
        raise RuntimeError(f"Failed to parse LLIR signature for {entry_symbol}: {llir_sig}")
    entry_symbol = llir_sig["symbol"]

    params = llir_sig["params"]
    if [p["kind"] for p in params[:3]] != ["ptr", "ptr", "ptr"]:
        raise RuntimeError(f"Unexpected pointer args in LLIR signature: {params}")
    if params[3]["kind"] not in ("i32", "i64"):
        raise RuntimeError(f"Unexpected nelements arg in LLIR signature: {params[3]}")

    args_spec = [
        {"role": "src0", "kind": "ptr", "bytes": 8},
        {"role": "src1", "kind": "ptr", "bytes": 8},
        {"role": "dst", "kind": "ptr", "bytes": 8},
        {"role": "nelements", "kind": params[3]["kind"], "bytes": params[3]["bytes"]},
    ]
    trailing = params[4:]
    if len(trailing) >= 1:
        if trailing[0]["kind"] != "ptr":
            raise RuntimeError(f"Unexpected trailing arg[4]: {trailing[0]}")
        args_spec.append({"role": "global_scratch", "kind": "ptr", "bytes": 8})
    if len(trailing) >= 2:
        if trailing[1]["kind"] != "ptr":
            raise RuntimeError(f"Unexpected trailing arg[5]: {trailing[1]}")
        args_spec.append({"role": "profile_scratch", "kind": "ptr", "bytes": 8})
    if len(trailing) > 2:
        raise RuntimeError(f"Unsupported extra trailing args beyond global/profile scratch: {trailing}")

    artifact_name = f"{kernel_id}.cubin"
    artifact_path = os.path.join(bundle_dir, artifact_name)
    with open(artifact_path, "wb") as f:
        f.write(cubin_bytes)
    digest = hashlib.sha256(cubin_bytes).hexdigest()

    num_warps = int(getattr(meta, "num_warps", None) or 4)
    num_ctas = int(getattr(meta, "num_ctas", None) or 1)
    warp_size = int(getattr(target, "warp_size", None) or 64)
    shared_mem = int(getattr(meta, "shared", None) or 0)
    glob_scratch = int(getattr(meta, "global_scratch_size", None) or 0)
    glob_align = int(getattr(meta, "global_scratch_align", None) or 1)
    prof_scratch = int(getattr(meta, "profile_scratch_size", None) or 0)
    prof_align = int(getattr(meta, "profile_scratch_align", None) or 1)

    return {
        "id": kernel_id,
        "op": "ADD",
        "artifact": artifact_name,
        "format": "cubin",
        "sha256": digest,
        "symbol": entry_symbol,
        "contract": {
            "dtype_dst": "f32",
            "dtype_src": ["f32", "f32"],
            "contiguous": True,
            "same_shape": True,
            "max_ne": 2147483647,
        },
        "launch": {
            "block_x": num_warps * warp_size,
            "block_y": 1,
            "block_z": 1,
            "num_warps": num_warps,
            "num_ctas": num_ctas,
            "block_elems": block_size,
            "shared_mem_bytes": shared_mem,
            "global_scratch_bytes": glob_scratch,
            "global_scratch_align": glob_align,
            "profile_scratch_bytes": prof_scratch,
            "profile_scratch_align": prof_align,
        },
        "args": args_spec,
    }


def main():
    ap = argparse.ArgumentParser(description="Compile FlagTree AOT kernels for FlagOS Iluvatar BI-V150.")
    ap.add_argument("--out-dir", required=True, help="Root output directory (writes <out-dir>/iluvatar/<arch>/)")
    ap.add_argument("--flat", action="store_true", help="Write directly into --out-dir without iluvatar/<arch>/ nesting")
    args = ap.parse_args()

    driver = triton.runtime.driver.active
    target = driver.get_current_target()
    backend = getattr(target, "backend", "corex")
    arch_name, cc_major, cc_minor = infer_arch_name(getattr(target, "arch", 71))
    warp_size = int(getattr(target, "warp_size", None) or 64)

    bundle_dir = os.path.abspath(args.out_dir) if args.flat else os.path.join(os.path.abspath(args.out_dir), "iluvatar", arch_name)
    os.makedirs(bundle_dir, exist_ok=True)

    try:
        flagtree_ver = md.version("flagtree")
    except md.PackageNotFoundError:
        flagtree_ver = "unknown"

    kernels = [compile_add_f32(bundle_dir, target)]

    manifest = {
        "schema_version": 1,
        "target": {
            "backend": backend,
            "arch": arch_name,
            "cc_major": cc_major,
            "cc_minor": cc_minor,
            "warp_size": warp_size,
        },
        "compiler": {
            "name": "flagtree",
            "version": flagtree_ver,
            "triton_version": getattr(triton, "__version__", "unknown"),
            "corex_version": os.environ.get("COREX_VERSION", "4.5.0"),
        },
        "kernels": kernels,
    }

    manifest_path = os.path.join(bundle_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    print(f"Wrote {len(kernels)} kernel(s) and manifest to {manifest_path}")
    for k in kernels:
        print(f"  - {k['id']} ({k['op']} -> {k['artifact']}, symbol={k['symbol']}, args={len(k['args'])}, sha256={k['sha256'][:12]}...)")


if __name__ == "__main__":
    main()
