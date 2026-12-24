# Copyright (c) 2026 BAAI / FlagOS Contributors. All rights reserved.
#
# Contiguous 1D / row-broadcast elementwise fast-path kernels for ggml-flagos
# Iluvatar BI-V150 (ivcore11, CoreX 4.5.0, Triton 3.6.0).
#
# Design highlights:
#   1. Uses flat_1d grid ((cdiv(n_elements, 1024), 1, 1)) with 1024-element blocks
#      and 8 warps to saturate HBM bandwidth without 4D stride/index arithmetic.
#   2. cpy_flat_1d_kernel handles both same-dtype contiguous copies and cross-dtype
#      contiguous casts across (f32, f16, bf16) + i32->i32.
#   3. mul_rowbcast_1d_kernel handles contiguous [ne0, ne1, ne2, ne3] * [ne0, 1, 1, 1]
#      row broadcasts (e.g. RMSNorm/RoPE weights) in one flat pass via offs % ne0.
#   4. swiglu_split_flat_1d_kernel handles contiguous split-gate SwiGLU (f32).

import triton
import triton.language as tl


@triton.jit
def cpy_flat_1d_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Contiguous 1D copy and dtype cast kernel (grid_mode = 'flat_1d')."""
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n_elements
    dst_dtype = dst_ptr.dtype.element_ty
    tl.store(dst_ptr + offs, tl.load(src_ptr + offs, mask=m).to(dst_dtype), mask=m)


@triton.jit
def mul_rowbcast_1d_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    ne0,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Contiguous 1D row-broadcast multiply kernel: out[i] = a[i] * b[i % ne0]."""
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n_elements
    a = tl.load(a_ptr + offs, mask=m)
    b = tl.load(b_ptr + (offs % ne0), mask=m)
    tl.store(out_ptr + offs, a * b, mask=m)


@triton.jit
def add_rowbcast_1d_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    ne0,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Contiguous 1D row-broadcast add kernel: out[i] = a[i] + b[i % ne0]."""
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n_elements
    a = tl.load(a_ptr + offs, mask=m)
    b = tl.load(b_ptr + (offs % ne0), mask=m)
    tl.store(out_ptr + offs, a + b, mask=m)


@triton.jit
def swiglu_split_flat_1d_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Contiguous 1D split-tensor SwiGLU kernel: out = (gate * sigmoid(gate)) * up."""
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n_elements
    g = tl.load(gate_ptr + offs, mask=m)
    u = tl.load(up_ptr + offs, mask=m)
    tl.store(out_ptr + offs, (g * tl.sigmoid(g)) * u, mask=m)
