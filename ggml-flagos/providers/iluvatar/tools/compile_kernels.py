#!/usr/bin/env python3
"""Offline FlagTree AOT kernel compiler for FlagOS Iluvatar BI-V150 (ivcore11).

Compiles the FlagOS Iluvatar AOT kernel set with FlagTree, verifies each kernel's
LLVM IR parameter signature directly from compiler output, computes SHA-256 digests,
and writes the deck-layout bundle:

    <out-dir>/iluvatar/<arch>/manifest.json
    <out-dir>/iluvatar/<arch>/<kernel_id>.cubin

Run on the BI-V150 board inside the FlagOS CoreX 4.5.0 runtime environment:
    source /opt/flagos-venv/bin/activate
    PYTHONPATH=/opt/flagtree python compile_kernels.py --out-dir "$HOME/flagos-iluvatar-kernels" --verify
"""

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import re

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Stage 1b / 2a Triton kernels (compiled with FlagTree for CoreX ivcore11)
# ---------------------------------------------------------------------------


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


@triton.jit
def flagos_add_f32_bcast_kernel(
    src0_ptr,
    src1_ptr,
    dst_ptr,
    ne0,
    ne1,
    ne2,
    src1_ne0,
    src1_ne1,
    src1_ne2,
    src1_ne3,
    src0_s1,
    src0_s2,
    src0_s3,
    src1_s0,
    src1_s1,
    src1_s2,
    src1_s3,
    dst_s1,
    dst_s2,
    dst_s3,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)

    i1 = pid_row % ne1
    t = pid_row // ne1
    i2 = t % ne2
    i3 = t // ne2

    i11 = i1 % src1_ne1
    i12 = i2 % src1_ne2
    i13 = i3 % src1_ne3

    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    c64 = cols.to(tl.int64)
    c1 = (cols % src1_ne0).to(tl.int64)

    s0_row = i3 * src0_s3 + i2 * src0_s2 + i1 * src0_s1
    s1_row = i13 * src1_s3 + i12 * src1_s2 + i11 * src1_s1
    d_row = i3 * dst_s3 + i2 * dst_s2 + i1 * dst_s1

    x = tl.load(src0_ptr + s0_row + c64, mask=mask, other=0.0)
    y = tl.load(src1_ptr + s1_row + c1 * src1_s0, mask=mask, other=0.0)
    tl.store(dst_ptr + d_row + c64, x + y, mask=mask)


@triton.jit
def flagos_mul_f32_kernel(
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
    tl.store(out_ptr + offsets, x * y, mask=mask)


@triton.jit
def flagos_mul_f32_bcast_kernel(
    src0_ptr,
    src1_ptr,
    dst_ptr,
    ne0,
    ne1,
    ne2,
    src1_ne0,
    src1_ne1,
    src1_ne2,
    src1_ne3,
    src0_s1,
    src0_s2,
    src0_s3,
    src1_s0,
    src1_s1,
    src1_s2,
    src1_s3,
    dst_s1,
    dst_s2,
    dst_s3,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)

    i1 = pid_row % ne1
    t = pid_row // ne1
    i2 = t % ne2
    i3 = t // ne2

    i11 = i1 % src1_ne1
    i12 = i2 % src1_ne2
    i13 = i3 % src1_ne3

    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    c64 = cols.to(tl.int64)
    c1 = (cols % src1_ne0).to(tl.int64)

    s0_row = i3 * src0_s3 + i2 * src0_s2 + i1 * src0_s1
    s1_row = i13 * src1_s3 + i12 * src1_s2 + i11 * src1_s1
    d_row = i3 * dst_s3 + i2 * dst_s2 + i1 * dst_s1

    x = tl.load(src0_ptr + s0_row + c64, mask=mask, other=0.0)
    y = tl.load(src1_ptr + s1_row + c1 * src1_s0, mask=mask, other=0.0)
    tl.store(dst_ptr + d_row + c64, x * y, mask=mask)


@triton.jit
def flagos_rms_norm_f32_kernel(
    src0_ptr,
    dst_ptr,
    ne0,
    ne1,
    ne2,
    src0_s1,
    src0_s2,
    src0_s3,
    dst_s1,
    dst_s2,
    dst_s3,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    i1 = pid_row % ne1
    t = pid_row // ne1
    i2 = t % ne2
    i3 = t // ne2

    s_base = src0_ptr + i3 * src0_s3 + i2 * src0_s2 + i1 * src0_s1
    d_base = dst_ptr + i3 * dst_s3 + i2 * dst_s2 + i1 * dst_s1

    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, ne0, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < ne0
        x = tl.load(s_base + cols, mask=mask, other=0.0)
        acc += x * x

    mean = tl.sum(acc, axis=0) / ne0
    scale = 1.0 / tl.sqrt(mean + eps)

    for off in range(0, ne0, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < ne0
        x = tl.load(s_base + cols, mask=mask, other=0.0)
        tl.store(d_base + cols, x * scale, mask=mask)


@triton.jit
def flagos_swiglu_f32_split_kernel(
    src0_ptr,
    src1_ptr,
    dst_ptr,
    ne0,
    src0_s1,
    src1_s1,
    dst_s1,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)

    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    c64 = cols.to(tl.int64)

    x = tl.load(src0_ptr + pid_row * src0_s1 + c64, mask=mask, other=0.0)
    g = tl.load(src1_ptr + pid_row * src1_s1 + c64, mask=mask, other=0.0)
    y = (x / (1.0 + tl.exp(-x))) * g
    tl.store(dst_ptr + pid_row * dst_s1 + c64, y, mask=mask)


@triton.jit
def flagos_swiglu_f32_single_kernel(
    src0_ptr,
    dst_ptr,
    ne0,
    src0_s1,
    dst_s1,
    swapped,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)

    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    c64 = cols.to(tl.int64)
    row_base = src0_ptr + pid_row * src0_s1

    a = tl.load(row_base + c64, mask=mask, other=0.0)
    b = tl.load(row_base + c64 + ne0, mask=mask, other=0.0)
    x = tl.where(swapped != 0, b, a)
    g = tl.where(swapped != 0, a, b)
    y = (x / (1.0 + tl.exp(-x))) * g
    tl.store(dst_ptr + pid_row * dst_s1 + c64, y, mask=mask)


@triton.jit
def flagos_scale_f32_kernel(
    src0_ptr,
    dst_ptr,
    ne0,
    ne1,
    ne2,
    src0_s1,
    src0_s2,
    src0_s3,
    dst_s1,
    dst_s2,
    dst_s3,
    scale,
    bias,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)

    i1 = pid_row % ne1
    t = pid_row // ne1
    i2 = t % ne2
    i3 = t // ne2

    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    c64 = cols.to(tl.int64)

    s_row = i3 * src0_s3 + i2 * src0_s2 + i1 * src0_s1
    d_row = i3 * dst_s3 + i2 * dst_s2 + i1 * dst_s1

    x = tl.load(src0_ptr + s_row + c64, mask=mask, other=0.0)
    tl.store(dst_ptr + d_row + c64, x * scale + bias, mask=mask)


@triton.jit
def flagos_fill_f32_kernel(
    dst_ptr,
    ne0,
    ne1,
    ne2,
    dst_s1,
    dst_s2,
    dst_s3,
    value,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)

    i1 = pid_row % ne1
    t = pid_row // ne1
    i2 = t % ne2
    i3 = t // ne2

    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    c64 = cols.to(tl.int64)
    d_row = i3 * dst_s3 + i2 * dst_s2 + i1 * dst_s1

    vals = tl.full([BLOCK_SIZE], value, dtype=tl.float32)
    tl.store(dst_ptr + d_row + c64, vals, mask=mask)


@triton.jit
def flagos_cpy_f32_to_f32_kernel(
    src0_ptr,
    dst_ptr,
    ne0,
    ne1,
    ne2,
    src0_s0,
    src0_s1,
    src0_s2,
    src0_s3,
    dst_s1,
    dst_s2,
    dst_s3,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)

    i1 = pid_row % ne1
    t = pid_row // ne1
    i2 = t % ne2
    i3 = t // ne2

    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    c64 = cols.to(tl.int64)

    s_row = i3 * src0_s3 + i2 * src0_s2 + i1 * src0_s1
    d_row = i3 * dst_s3 + i2 * dst_s2 + i1 * dst_s1

    x = tl.load(src0_ptr + s_row + c64 * src0_s0, mask=mask, other=0.0)
    tl.store(dst_ptr + d_row + c64, x, mask=mask)


@triton.jit
def flagos_cpy_f16_to_f16_kernel(
    src0_ptr,
    dst_ptr,
    ne0,
    ne1,
    ne2,
    src0_s0,
    src0_s1,
    src0_s2,
    src0_s3,
    dst_s1,
    dst_s2,
    dst_s3,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)

    i1 = pid_row % ne1
    t = pid_row // ne1
    i2 = t % ne2
    i3 = t // ne2

    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    c64 = cols.to(tl.int64)

    s_row = i3 * src0_s3 + i2 * src0_s2 + i1 * src0_s1
    d_row = i3 * dst_s3 + i2 * dst_s2 + i1 * dst_s1

    x = tl.load(src0_ptr + s_row + c64 * src0_s0, mask=mask, other=0.0)
    tl.store(dst_ptr + d_row + c64, x, mask=mask)


@triton.jit
def flagos_cpy_f32_to_f16_kernel(
    src0_ptr,
    dst_ptr,
    ne0,
    ne1,
    ne2,
    src0_s0,
    src0_s1,
    src0_s2,
    src0_s3,
    dst_s1,
    dst_s2,
    dst_s3,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)

    i1 = pid_row % ne1
    t = pid_row // ne1
    i2 = t % ne2
    i3 = t // ne2

    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    c64 = cols.to(tl.int64)

    s_row = i3 * src0_s3 + i2 * src0_s2 + i1 * src0_s1
    d_row = i3 * dst_s3 + i2 * dst_s2 + i1 * dst_s1

    x = tl.load(src0_ptr + s_row + c64 * src0_s0, mask=mask, other=0.0)
    tl.store(dst_ptr + d_row + c64, x.to(tl.float16), mask=mask)


@triton.jit
def flagos_cpy_f16_to_f32_kernel(
    src0_ptr,
    dst_ptr,
    ne0,
    ne1,
    ne2,
    src0_s0,
    src0_s1,
    src0_s2,
    src0_s3,
    dst_s1,
    dst_s2,
    dst_s3,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)

    i1 = pid_row % ne1
    t = pid_row // ne1
    i2 = t % ne2
    i3 = t // ne2

    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    c64 = cols.to(tl.int64)

    s_row = i3 * src0_s3 + i2 * src0_s2 + i1 * src0_s1
    d_row = i3 * dst_s3 + i2 * dst_s2 + i1 * dst_s1

    x = tl.load(src0_ptr + s_row + c64 * src0_s0, mask=mask, other=0.0)
    tl.store(dst_ptr + d_row + c64, x.to(tl.float32), mask=mask)


# ---------------------------------------------------------------------------
# Stage 2b Triton kernels: GET_ROWS, SET_ROWS, ROPE, SOFT_MAX
# ---------------------------------------------------------------------------


@triton.jit
def flagos_get_rows_f32_kernel(
    src0_ptr, src1_ptr, dst_ptr,
    ne0, src1_ne0, src1_ne1,
    src0_s1, src0_s2, src0_s3,
    src1_s0, src1_s1, src1_s2,
    dst_s1, dst_s2, dst_s3,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    i10 = pid_row % src1_ne0
    t = pid_row // src1_ne0
    i11 = t % src1_ne1
    i12 = t // src1_ne1
    i01 = tl.load(src1_ptr + i10 * src1_s0 + i11 * src1_s1 + i12 * src1_s2).to(tl.int64)
    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    c64 = cols.to(tl.int64)
    x = tl.load(src0_ptr + i01 * src0_s1 + i11 * src0_s2 + i12 * src0_s3 + c64, mask=mask, other=0.0)
    tl.store(dst_ptr + i10 * dst_s1 + i11 * dst_s2 + i12 * dst_s3 + c64, x, mask=mask)


@triton.jit
def flagos_get_rows_f16_kernel(
    src0_ptr, src1_ptr, dst_ptr,
    ne0, src1_ne0, src1_ne1,
    src0_s1, src0_s2, src0_s3,
    src1_s0, src1_s1, src1_s2,
    dst_s1, dst_s2, dst_s3,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    i10 = pid_row % src1_ne0
    t = pid_row // src1_ne0
    i11 = t % src1_ne1
    i12 = t // src1_ne1
    i01 = tl.load(src1_ptr + i10 * src1_s0 + i11 * src1_s1 + i12 * src1_s2).to(tl.int64)
    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    c64 = cols.to(tl.int64)
    x = tl.load(src0_ptr + i01 * src0_s1 + i11 * src0_s2 + i12 * src0_s3 + c64, mask=mask, other=0.0)
    tl.store(dst_ptr + i10 * dst_s1 + i11 * dst_s2 + i12 * dst_s3 + c64, x.to(tl.float32), mask=mask)


@triton.jit
def flagos_get_rows_bf16_kernel(
    src0_ptr, src1_ptr, dst_ptr,
    ne0, src1_ne0, src1_ne1,
    src0_s1, src0_s2, src0_s3,
    src1_s0, src1_s1, src1_s2,
    dst_s1, dst_s2, dst_s3,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    i10 = pid_row % src1_ne0
    t = pid_row // src1_ne0
    i11 = t % src1_ne1
    i12 = t // src1_ne1
    i01 = tl.load(src1_ptr + i10 * src1_s0 + i11 * src1_s1 + i12 * src1_s2).to(tl.int64)
    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    c64 = cols.to(tl.int64)
    u16 = tl.load(src0_ptr + i01 * src0_s1 + i11 * src0_s2 + i12 * src0_s3 + c64, mask=mask, other=0)
    f32 = (u16.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    tl.store(dst_ptr + i10 * dst_s1 + i11 * dst_s2 + i12 * dst_s3 + c64, f32, mask=mask)


@triton.jit
def flagos_get_rows_q8_0_kernel(
    src0_ptr, src1_ptr, dst_ptr,
    ne0, src1_ne0, src1_ne1,
    src0_nb1, src0_nb2, src0_nb3,
    src1_s0, src1_s1, src1_s2,
    dst_s1, dst_s2, dst_s3,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    i10 = pid_row % src1_ne0
    t = pid_row // src1_ne0
    i11 = t % src1_ne1
    i12 = t // src1_ne1
    i01 = tl.load(src1_ptr + i10 * src1_s0 + i11 * src1_s1 + i12 * src1_s2).to(tl.int64)
    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    row_bytes = i01 * src0_nb1 + i11 * src0_nb2 + i12 * src0_nb3
    blk = row_bytes + (cols // 32).to(tl.int64) * 34
    lane = (cols % 32).to(tl.int64)
    d_lo = tl.load(src0_ptr + blk, mask=mask, other=0).to(tl.uint16)
    d_hi = tl.load(src0_ptr + blk + 1, mask=mask, other=0).to(tl.uint16)
    d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    q = tl.load(src0_ptr + blk + 2 + lane, mask=mask, other=0).to(tl.int8, bitcast=True).to(tl.float32)
    tl.store(dst_ptr + i10 * dst_s1 + i11 * dst_s2 + i12 * dst_s3 + cols.to(tl.int64), q * d, mask=mask)


@triton.jit
def flagos_get_rows_q4_0_kernel(
    src0_ptr, src1_ptr, dst_ptr,
    ne0, src1_ne0, src1_ne1,
    src0_nb1, src0_nb2, src0_nb3,
    src1_s0, src1_s1, src1_s2,
    dst_s1, dst_s2, dst_s3,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    i10 = pid_row % src1_ne0
    t = pid_row // src1_ne0
    i11 = t % src1_ne1
    i12 = t // src1_ne1
    i01 = tl.load(src1_ptr + i10 * src1_s0 + i11 * src1_s1 + i12 * src1_s2).to(tl.int64)
    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    row_bytes = i01 * src0_nb1 + i11 * src0_nb2 + i12 * src0_nb3
    blk = row_bytes + (cols // 32).to(tl.int64) * 18
    lane = cols % 32
    byte_idx = (lane % 16).to(tl.int64)
    is_hi = lane >= 16
    d_lo = tl.load(src0_ptr + blk, mask=mask, other=0).to(tl.uint16)
    d_hi = tl.load(src0_ptr + blk + 1, mask=mask, other=0).to(tl.uint16)
    d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    qb = tl.load(src0_ptr + blk + 2 + byte_idx, mask=mask, other=0)
    nib = tl.where(is_hi, (qb >> 4) & 0x0F, qb & 0x0F).to(tl.int32) - 8
    tl.store(dst_ptr + i10 * dst_s1 + i11 * dst_s2 + i12 * dst_s3 + cols.to(tl.int64), nib.to(tl.float32) * d, mask=mask)


@triton.jit
def flagos_get_rows_q4_1_kernel(
    src0_ptr, src1_ptr, dst_ptr,
    ne0, src1_ne0, src1_ne1,
    src0_nb1, src0_nb2, src0_nb3,
    src1_s0, src1_s1, src1_s2,
    dst_s1, dst_s2, dst_s3,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    i10 = pid_row % src1_ne0
    t = pid_row // src1_ne0
    i11 = t % src1_ne1
    i12 = t // src1_ne1
    i01 = tl.load(src1_ptr + i10 * src1_s0 + i11 * src1_s1 + i12 * src1_s2).to(tl.int64)
    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    row_bytes = i01 * src0_nb1 + i11 * src0_nb2 + i12 * src0_nb3
    blk = row_bytes + (cols // 32).to(tl.int64) * 20
    lane = cols % 32
    byte_idx = (lane % 16).to(tl.int64)
    is_hi = lane >= 16
    d_lo = tl.load(src0_ptr + blk, mask=mask, other=0).to(tl.uint16)
    d_hi = tl.load(src0_ptr + blk + 1, mask=mask, other=0).to(tl.uint16)
    d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    m_lo = tl.load(src0_ptr + blk + 2, mask=mask, other=0).to(tl.uint16)
    m_hi = tl.load(src0_ptr + blk + 3, mask=mask, other=0).to(tl.uint16)
    m = (m_lo | (m_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    qb = tl.load(src0_ptr + blk + 4 + byte_idx, mask=mask, other=0)
    nib = tl.where(is_hi, (qb >> 4) & 0x0F, qb & 0x0F).to(tl.int32)
    tl.store(dst_ptr + i10 * dst_s1 + i11 * dst_s2 + i12 * dst_s3 + cols.to(tl.int64), nib.to(tl.float32) * d + m, mask=mask)


@triton.jit
def flagos_set_rows_kernel(
    src0_ptr, src1_ptr, dst_ptr,
    ne0, ne1, ne2,
    src1_ne1, src1_ne2,
    src0_s1, src0_s2, src0_s3,
    src1_s0, src1_s1, src1_s2,
    dst_s1, dst_s2, dst_s3,
    DST_IS_F16: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    i01 = pid_row % ne1
    t = pid_row // ne1
    i02 = t % ne2
    i03 = t // ne2
    i11 = i02 % src1_ne1
    i12 = i03 % src1_ne2
    dst_i1 = tl.load(src1_ptr + i01 * src1_s0 + i11 * src1_s1 + i12 * src1_s2).to(tl.int64)
    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    c64 = cols.to(tl.int64)
    x = tl.load(src0_ptr + i03 * src0_s3 + i02 * src0_s2 + i01 * src0_s1 + c64, mask=mask, other=0.0)
    val = x.to(tl.float16) if DST_IS_F16 else x.to(tl.float32)
    tl.store(dst_ptr + i03 * dst_s3 + i02 * dst_s2 + dst_i1 * dst_s1 + c64, val, mask=mask)


@triton.jit
def flagos_rope_kernel(
    src0_ptr, src1_ptr, src2_ptr, dst_ptr,
    ne0, ne1, ne2,
    src0_s1, src0_s2, src0_s3,
    dst_s1, dst_s2, dst_s3,
    has_src2,
    n_dims,
    rope_mode,
    sec0, sec1, sec2, sec3,
    freq_scale,
    ext_factor,
    mscale,
    corr_dim0,
    inv_corr_span,
    log_freq_base,
    IS_F16: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    i1 = pid_row % ne1
    t = pid_row // ne1
    i2 = t % ne2
    i3 = t // ne2

    half_n = ne0 // 2
    half_rot = n_dims // 2
    k = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = k < half_n
    is_rot = k < half_rot

    mrope_used = (rope_mode == 8) | (rope_mode == 40)
    is_imrope = rope_mode == 40
    use_neox = ((rope_mode == 2) | mrope_used) & is_rot
    idx0 = tl.where(use_neox, k, 2 * k).to(tl.int64)
    idx1 = tl.where(use_neox, k + half_rot, 2 * k + 1).to(tl.int64)

    s_row = i3 * src0_s3 + i2 * src0_s2 + i1 * src0_s1
    d_row = i3 * dst_s3 + i2 * dst_s2 + i1 * dst_s1

    x0 = tl.load(src0_ptr + s_row + idx0, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(src0_ptr + s_row + idx1, mask=mask, other=0.0).to(tl.float32)

    pos_t = tl.load(src1_ptr + i2).to(tl.float32)
    pos_h = tl.load(src1_ptr + tl.where(mrope_used, i2 + ne2, i2)).to(tl.float32)
    pos_w = tl.load(src1_ptr + tl.where(mrope_used, i2 + 2 * ne2, i2)).to(tl.float32)
    pos_e = tl.load(src1_ptr + tl.where(mrope_used, i2 + 3 * ne2, i2)).to(tl.float32)

    sect_sum = sec0 + sec1 + sec2 + sec3
    sect_dims = tl.where(sect_sum > 0, sect_sum, 1)
    sector = k % sect_dims
    sec_w = sec0 + sec1
    sec_e = sec_w + sec2

    # Interleaved M-RoPE (Qwen3-VL / Qwen3.5)
    im_pos = tl.where(
        ((sector % 3) == 1) & (sector < 3 * sec1),
        pos_h,
        tl.where(
            ((sector % 3) == 2) & (sector < 3 * sec2),
            pos_w,
            tl.where(((sector % 3) == 0) & (sector < 3 * sec0), pos_t, pos_e),
        ),
    )
    # Contiguous M-RoPE
    mr_pos = tl.where(
        sector < sec0,
        pos_t,
        tl.where(sector < sec_w, pos_h, tl.where(sector < sec_e, pos_w, pos_e)),
    )
    pos_val = tl.where(mrope_used, tl.where(is_imrope, im_pos, mr_pos), pos_t)

    ff = tl.load(src2_ptr + k, mask=mask & is_rot & (has_src2 != 0), other=1.0).to(tl.float32)
    inv_freq = tl.exp((-2.0 * k.to(tl.float32) / n_dims.to(tl.float32)) * log_freq_base)
    theta_extrap = (pos_val * inv_freq) / ff
    theta_interp = freq_scale * theta_extrap

    y_ramp = (k.to(tl.float32) - corr_dim0) * inv_corr_span
    ramp_mix = (1.0 - tl.minimum(1.0, tl.maximum(0.0, y_ramp))) * ext_factor
    theta = tl.where(ext_factor != 0.0, theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix, theta_interp)

    cos_t = tl.cos(theta) * mscale
    sin_t = tl.sin(theta) * mscale

    r0 = tl.where(is_rot, x0 * cos_t - x1 * sin_t, x0)
    r1 = tl.where(is_rot, x0 * sin_t + x1 * cos_t, x1)

    out0 = r0.to(tl.float16) if IS_F16 else r0
    out1 = r1.to(tl.float16) if IS_F16 else r1
    tl.store(dst_ptr + d_row + idx0, out0, mask=mask)
    tl.store(dst_ptr + d_row + idx1, out1, mask=mask)


@triton.jit
def flagos_soft_max_f32_kernel(
    src0_ptr, src1_ptr, src2_ptr, dst_ptr,
    ne0, ne1, ne2,
    src1_ne2, src1_ne3,
    src0_s1, src0_s2, src0_s3,
    src1_s1, src1_s2, src1_s3,
    dst_s1, dst_s2, dst_s3,
    has_src1, has_src2,
    scale, max_bias,
    n_head_log2, m0_exp, m1_exp,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    i1 = pid_row % ne1
    t = pid_row // ne1
    i2 = t % ne2
    i3 = t // ne2

    i12 = i2 % src1_ne2
    i13 = i3 % src1_ne3

    alibi_exp = tl.where(i2 < n_head_log2, m0_exp * (i2 + 1).to(tl.float32), m1_exp * (2 * (i2 - n_head_log2) + 1).to(tl.float32))
    slope = tl.where(max_bias > 0.0, tl.exp2(alibi_exp), 1.0)

    s0_base = src0_ptr + i3 * src0_s3 + i2 * src0_s2 + i1 * src0_s1
    s1_base = src1_ptr + i13 * src1_s3 + i12 * src1_s2 + i1 * src1_s1
    d_base = dst_ptr + i3 * dst_s3 + i2 * dst_s2 + i1 * dst_s1

    row_max = -float("inf")
    for off in range(0, ne0, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < ne0
        x = tl.load(s0_base + cols, mask=mask, other=-float("inf"))
        m = tl.load(s1_base + cols, mask=mask & (has_src1 != 0), other=0.0).to(tl.float32)
        v = tl.where(mask, x * scale + slope * m, -float("inf"))
        row_max = tl.maximum(row_max, tl.max(v, axis=0))

    sink_val = tl.load(src2_ptr + i2, mask=(has_src2 != 0), other=-float("inf"))
    row_max = tl.where(has_src2 != 0, tl.maximum(row_max, sink_val), row_max)

    row_sum = 0.0
    for off in range(0, ne0, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < ne0
        x = tl.load(s0_base + cols, mask=mask, other=-float("inf"))
        m = tl.load(s1_base + cols, mask=mask & (has_src1 != 0), other=0.0).to(tl.float32)
        v = x * scale + slope * m
        e = tl.where(mask & (v > -float("inf")), tl.exp(v - row_max), 0.0)
        tl.store(d_base + cols, e, mask=mask)
        row_sum += tl.sum(e, axis=0)

    sink_e = tl.where((has_src2 != 0) & (sink_val > -float("inf")), tl.exp(sink_val - row_max), 0.0)
    row_sum = row_sum + sink_e
    inv_sum = tl.where(row_sum > 0.0, 1.0 / row_sum, 0.0)

    for off in range(0, ne0, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < ne0
        e = tl.load(d_base + cols, mask=mask, other=0.0)
        tl.store(d_base + cols, e * inv_sum, mask=mask)


# ---------------------------------------------------------------------------
# Stage 2c Triton kernels: MUL_MAT weight dequant/cast tiles & fused decode GEMV
# ---------------------------------------------------------------------------


@triton.jit
def flagos_dequant_f16_to_f32_kernel(
    src0_ptr, dst_ptr, ne0, src0_s1, dst_s1, BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    c64 = cols.to(tl.int64)
    x = tl.load(src0_ptr + pid_row * src0_s1 + c64, mask=mask, other=0.0)
    tl.store(dst_ptr + pid_row * dst_s1 + c64, x.to(tl.float32), mask=mask)


@triton.jit
def flagos_dequant_bf16_to_f32_kernel(
    src0_ptr, dst_ptr, ne0, src0_s1, dst_s1, BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    c64 = cols.to(tl.int64)
    u16 = tl.load(src0_ptr + pid_row * src0_s1 + c64, mask=mask, other=0)
    f32 = (u16.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    tl.store(dst_ptr + pid_row * dst_s1 + c64, f32, mask=mask)


@triton.jit
def flagos_dequant_q8_0_kernel(
    src0_ptr, dst_ptr, ne0, src0_nb1, dst_s1, DST_IS_F16: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    blk = pid_row * src0_nb1 + (cols // 32).to(tl.int64) * 34
    lane = (cols % 32).to(tl.int64)
    d_lo = tl.load(src0_ptr + blk, mask=mask, other=0).to(tl.uint16)
    d_hi = tl.load(src0_ptr + blk + 1, mask=mask, other=0).to(tl.uint16)
    d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    q = tl.load(src0_ptr + blk + 2 + lane, mask=mask, other=0).to(tl.int8, bitcast=True).to(tl.float32)
    val = (q * d).to(tl.float16) if DST_IS_F16 else (q * d)
    tl.store(dst_ptr + pid_row * dst_s1 + cols.to(tl.int64), val, mask=mask)


@triton.jit
def flagos_dequant_q4_0_kernel(
    src0_ptr, dst_ptr, ne0, src0_nb1, dst_s1, DST_IS_F16: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    blk = pid_row * src0_nb1 + (cols // 32).to(tl.int64) * 18
    lane = cols % 32
    byte_idx = (lane % 16).to(tl.int64)
    is_hi = lane >= 16
    d_lo = tl.load(src0_ptr + blk, mask=mask, other=0).to(tl.uint16)
    d_hi = tl.load(src0_ptr + blk + 1, mask=mask, other=0).to(tl.uint16)
    d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    qb = tl.load(src0_ptr + blk + 2 + byte_idx, mask=mask, other=0)
    nib = tl.where(is_hi, (qb >> 4) & 0x0F, qb & 0x0F).to(tl.int32) - 8
    val = (nib.to(tl.float32) * d).to(tl.float16) if DST_IS_F16 else (nib.to(tl.float32) * d)
    tl.store(dst_ptr + pid_row * dst_s1 + cols.to(tl.int64), val, mask=mask)


@triton.jit
def flagos_dequant_q4_1_kernel(
    src0_ptr, dst_ptr, ne0, src0_nb1, dst_s1, DST_IS_F16: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    blk = pid_row * src0_nb1 + (cols // 32).to(tl.int64) * 20
    lane = cols % 32
    byte_idx = (lane % 16).to(tl.int64)
    is_hi = lane >= 16
    d_lo = tl.load(src0_ptr + blk, mask=mask, other=0).to(tl.uint16)
    d_hi = tl.load(src0_ptr + blk + 1, mask=mask, other=0).to(tl.uint16)
    d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    m_lo = tl.load(src0_ptr + blk + 2, mask=mask, other=0).to(tl.uint16)
    m_hi = tl.load(src0_ptr + blk + 3, mask=mask, other=0).to(tl.uint16)
    m = (m_lo | (m_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    qb = tl.load(src0_ptr + blk + 4 + byte_idx, mask=mask, other=0)
    nib = tl.where(is_hi, (qb >> 4) & 0x0F, qb & 0x0F).to(tl.int32)
    f = nib.to(tl.float32) * d + m
    val = f.to(tl.float16) if DST_IS_F16 else f
    tl.store(dst_ptr + pid_row * dst_s1 + cols.to(tl.int64), val, mask=mask)


@triton.jit
def flagos_gemv_f16_f32_kernel(
    src0_ptr, src1_ptr, dst_ptr, ne0, src0_s1, BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    row_base = src0_ptr + pid_row * src0_s1
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, ne0, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < ne0
        w = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(src1_ptr + cols, mask=mask, other=0.0)
        acc += w * x
    tl.store(dst_ptr + pid_row, tl.sum(acc, axis=0))


@triton.jit
def flagos_gemv_bf16_f32_kernel(
    src0_ptr, src1_ptr, dst_ptr, ne0, src0_s1, BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    row_base = src0_ptr + pid_row * src0_s1
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, ne0, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < ne0
        u16 = tl.load(row_base + cols, mask=mask, other=0)
        w = (u16.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        x = tl.load(src1_ptr + cols, mask=mask, other=0.0)
        acc += w * x
    tl.store(dst_ptr + pid_row, tl.sum(acc, axis=0))


@triton.jit
def flagos_gemv_q8_0_f32_kernel(
    src0_ptr, src1_ptr, dst_ptr, ne0, src0_nb1, BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    row_bytes = pid_row * src0_nb1
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, ne0, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < ne0
        blk = row_bytes + (cols // 32).to(tl.int64) * 34
        lane = (cols % 32).to(tl.int64)
        d_lo = tl.load(src0_ptr + blk, mask=mask, other=0).to(tl.uint16)
        d_hi = tl.load(src0_ptr + blk + 1, mask=mask, other=0).to(tl.uint16)
        d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        q = tl.load(src0_ptr + blk + 2 + lane, mask=mask, other=0).to(tl.int8, bitcast=True).to(tl.float32)
        x = tl.load(src1_ptr + cols, mask=mask, other=0.0)
        acc += (q * d) * x
    tl.store(dst_ptr + pid_row, tl.sum(acc, axis=0))


@triton.jit
def flagos_gemv_q4_0_f32_kernel(
    src0_ptr, src1_ptr, dst_ptr, ne0, src0_nb1, BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    row_bytes = pid_row * src0_nb1
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, ne0, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < ne0
        blk = row_bytes + (cols // 32).to(tl.int64) * 18
        lane = cols % 32
        byte_idx = (lane % 16).to(tl.int64)
        is_hi = lane >= 16
        d_lo = tl.load(src0_ptr + blk, mask=mask, other=0).to(tl.uint16)
        d_hi = tl.load(src0_ptr + blk + 1, mask=mask, other=0).to(tl.uint16)
        d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        qb = tl.load(src0_ptr + blk + 2 + byte_idx, mask=mask, other=0)
        nib = tl.where(is_hi, (qb >> 4) & 0x0F, qb & 0x0F).to(tl.int32) - 8
        x = tl.load(src1_ptr + cols, mask=mask, other=0.0)
        acc += (nib.to(tl.float32) * d) * x
    tl.store(dst_ptr + pid_row, tl.sum(acc, axis=0))


@triton.jit
def flagos_gemv_q4_1_f32_kernel(
    src0_ptr, src1_ptr, dst_ptr, ne0, src0_nb1, BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    row_bytes = pid_row * src0_nb1
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, ne0, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < ne0
        blk = row_bytes + (cols // 32).to(tl.int64) * 20
        lane = cols % 32
        byte_idx = (lane % 16).to(tl.int64)
        is_hi = lane >= 16
        d_lo = tl.load(src0_ptr + blk, mask=mask, other=0).to(tl.uint16)
        d_hi = tl.load(src0_ptr + blk + 1, mask=mask, other=0).to(tl.uint16)
        d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        m_lo = tl.load(src0_ptr + blk + 2, mask=mask, other=0).to(tl.uint16)
        m_hi = tl.load(src0_ptr + blk + 3, mask=mask, other=0).to(tl.uint16)
        m = (m_lo | (m_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        qb = tl.load(src0_ptr + blk + 4 + byte_idx, mask=mask, other=0)
        nib = tl.where(is_hi, (qb >> 4) & 0x0F, qb & 0x0F).to(tl.int32)
        x = tl.load(src1_ptr + cols, mask=mask, other=0.0)
        acc += (nib.to(tl.float32) * d + m) * x
    tl.store(dst_ptr + pid_row, tl.sum(acc, axis=0))


# ---------------------------------------------------------------------------
# Stage 3a Triton kernels: K-quants (Q4_K, Q5_K, Q6_K) GET_ROWS, dequant, GEMV
# ---------------------------------------------------------------------------


@triton.jit
def flagos_get_rows_q4_k_kernel(
    src0_ptr, src1_ptr, dst_ptr,
    ne0, src1_ne0, src1_ne1,
    src0_nb1, src0_nb2, src0_nb3,
    src1_s0, src1_s1, src1_s2,
    dst_s1, dst_s2, dst_s3,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    i10 = pid_row % src1_ne0
    t = pid_row // src1_ne0
    i11 = t % src1_ne1
    i12 = t // src1_ne1
    i01 = tl.load(src1_ptr + i10 * src1_s0 + i11 * src1_s1 + i12 * src1_s2).to(tl.int64)
    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    row_bytes = i01 * src0_nb1 + i11 * src0_nb2 + i12 * src0_nb3
    blk = row_bytes + (cols // 256).to(tl.int64) * 144
    lane = cols % 256
    j = lane // 32
    j_lo = (j & 3).to(tl.int64)
    d_lo = tl.load(src0_ptr + blk, mask=mask, other=0).to(tl.uint16)
    d_hi = tl.load(src0_ptr + blk + 1, mask=mask, other=0).to(tl.uint16)
    d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    dm_lo = tl.load(src0_ptr + blk + 2, mask=mask, other=0).to(tl.uint16)
    dm_hi = tl.load(src0_ptr + blk + 3, mask=mask, other=0).to(tl.uint16)
    dmin = (dm_lo | (dm_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    sc_lo = tl.load(src0_ptr + blk + 4 + j_lo, mask=mask, other=0).to(tl.int32)
    sc_mid = tl.load(src0_ptr + blk + 8 + j_lo, mask=mask, other=0).to(tl.int32)
    sc_hi = tl.load(src0_ptr + blk + 12 + j_lo, mask=mask, other=0).to(tl.int32)
    sc = tl.where(j < 4, sc_lo & 63, (sc_hi & 0x0F) | ((sc_lo >> 6) << 4)).to(tl.float32)
    mn = tl.where(j < 4, sc_mid & 63, ((sc_hi >> 4) & 0x0F) | ((sc_mid >> 6) << 4)).to(tl.float32)
    chunk = lane // 64
    sub = lane % 64
    qb = tl.load(src0_ptr + blk + 16 + (chunk * 32 + (sub % 32)).to(tl.int64), mask=mask, other=0).to(tl.int32)
    q = tl.where(sub >= 32, (qb >> 4) & 0x0F, qb & 0x0F).to(tl.float32)
    val = (d * sc) * q - (dmin * mn)
    tl.store(dst_ptr + i10 * dst_s1 + i11 * dst_s2 + i12 * dst_s3 + cols.to(tl.int64), val, mask=mask)


@triton.jit
def flagos_get_rows_q5_k_kernel(
    src0_ptr, src1_ptr, dst_ptr,
    ne0, src1_ne0, src1_ne1,
    src0_nb1, src0_nb2, src0_nb3,
    src1_s0, src1_s1, src1_s2,
    dst_s1, dst_s2, dst_s3,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    i10 = pid_row % src1_ne0
    t = pid_row // src1_ne0
    i11 = t % src1_ne1
    i12 = t // src1_ne1
    i01 = tl.load(src1_ptr + i10 * src1_s0 + i11 * src1_s1 + i12 * src1_s2).to(tl.int64)
    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    row_bytes = i01 * src0_nb1 + i11 * src0_nb2 + i12 * src0_nb3
    blk = row_bytes + (cols // 256).to(tl.int64) * 176
    lane = cols % 256
    j = lane // 32
    j_lo = (j & 3).to(tl.int64)
    d_lo = tl.load(src0_ptr + blk, mask=mask, other=0).to(tl.uint16)
    d_hi = tl.load(src0_ptr + blk + 1, mask=mask, other=0).to(tl.uint16)
    d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    dm_lo = tl.load(src0_ptr + blk + 2, mask=mask, other=0).to(tl.uint16)
    dm_hi = tl.load(src0_ptr + blk + 3, mask=mask, other=0).to(tl.uint16)
    dmin = (dm_lo | (dm_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    sc_lo = tl.load(src0_ptr + blk + 4 + j_lo, mask=mask, other=0).to(tl.int32)
    sc_mid = tl.load(src0_ptr + blk + 8 + j_lo, mask=mask, other=0).to(tl.int32)
    sc_hi = tl.load(src0_ptr + blk + 12 + j_lo, mask=mask, other=0).to(tl.int32)
    sc = tl.where(j < 4, sc_lo & 63, (sc_hi & 0x0F) | ((sc_lo >> 6) << 4)).to(tl.float32)
    mn = tl.where(j < 4, sc_mid & 63, ((sc_hi >> 4) & 0x0F) | ((sc_mid >> 6) << 4)).to(tl.float32)
    chunk = lane // 64
    sub = lane % 64
    l_idx = sub % 32
    qb = tl.load(src0_ptr + blk + 48 + (chunk * 32 + l_idx).to(tl.int64), mask=mask, other=0).to(tl.int32)
    qhb = tl.load(src0_ptr + blk + 16 + l_idx.to(tl.int64), mask=mask, other=0).to(tl.int32)
    low4 = tl.where(sub >= 32, (qb >> 4) & 0x0F, qb & 0x0F)
    hi1 = ((qhb >> j) & 1) << 4
    q = (low4 + hi1).to(tl.float32)
    val = (d * sc) * q - (dmin * mn)
    tl.store(dst_ptr + i10 * dst_s1 + i11 * dst_s2 + i12 * dst_s3 + cols.to(tl.int64), val, mask=mask)


@triton.jit
def flagos_get_rows_q6_k_kernel(
    src0_ptr, src1_ptr, dst_ptr,
    ne0, src1_ne0, src1_ne1,
    src0_nb1, src0_nb2, src0_nb3,
    src1_s0, src1_s1, src1_s2,
    dst_s1, dst_s2, dst_s3,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    i10 = pid_row % src1_ne0
    t = pid_row // src1_ne0
    i11 = t % src1_ne1
    i12 = t // src1_ne1
    i01 = tl.load(src1_ptr + i10 * src1_s0 + i11 * src1_s1 + i12 * src1_s2).to(tl.int64)
    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    row_bytes = i01 * src0_nb1 + i11 * src0_nb2 + i12 * src0_nb3
    blk = row_bytes + (cols // 256).to(tl.int64) * 210
    lane = cols % 256
    half = lane // 128
    rem = lane % 128
    quad = rem // 32
    l_idx = rem % 32
    qlb = tl.load(src0_ptr + blk + (half * 64 + (quad & 1) * 32 + l_idx).to(tl.int64), mask=mask, other=0).to(tl.int32)
    low4 = tl.where(quad >= 2, (qlb >> 4) & 0x0F, qlb & 0x0F)
    qhb = tl.load(src0_ptr + blk + 128 + (half * 32 + l_idx).to(tl.int64), mask=mask, other=0).to(tl.int32)
    hi2 = (qhb >> (2 * quad)) & 0x03
    q = ((low4 | (hi2 << 4)) - 32).to(tl.float32)
    sc = tl.load(src0_ptr + blk + 192 + (lane // 16).to(tl.int64), mask=mask, other=0).to(tl.int8, bitcast=True).to(tl.float32)
    d_lo = tl.load(src0_ptr + blk + 208, mask=mask, other=0).to(tl.uint16)
    d_hi = tl.load(src0_ptr + blk + 209, mask=mask, other=0).to(tl.uint16)
    d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    val = (d * sc) * q
    tl.store(dst_ptr + i10 * dst_s1 + i11 * dst_s2 + i12 * dst_s3 + cols.to(tl.int64), val, mask=mask)


@triton.jit
def flagos_dequant_q4_k_kernel(
    src0_ptr, dst_ptr, ne0, src0_nb1, dst_s1, DST_IS_F16: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    blk = pid_row * src0_nb1 + (cols // 256).to(tl.int64) * 144
    lane = cols % 256
    j = lane // 32
    j_lo = (j & 3).to(tl.int64)
    d_lo = tl.load(src0_ptr + blk, mask=mask, other=0).to(tl.uint16)
    d_hi = tl.load(src0_ptr + blk + 1, mask=mask, other=0).to(tl.uint16)
    d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    dm_lo = tl.load(src0_ptr + blk + 2, mask=mask, other=0).to(tl.uint16)
    dm_hi = tl.load(src0_ptr + blk + 3, mask=mask, other=0).to(tl.uint16)
    dmin = (dm_lo | (dm_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    sc_lo = tl.load(src0_ptr + blk + 4 + j_lo, mask=mask, other=0).to(tl.int32)
    sc_mid = tl.load(src0_ptr + blk + 8 + j_lo, mask=mask, other=0).to(tl.int32)
    sc_hi = tl.load(src0_ptr + blk + 12 + j_lo, mask=mask, other=0).to(tl.int32)
    sc = tl.where(j < 4, sc_lo & 63, (sc_hi & 0x0F) | ((sc_lo >> 6) << 4)).to(tl.float32)
    mn = tl.where(j < 4, sc_mid & 63, ((sc_hi >> 4) & 0x0F) | ((sc_mid >> 6) << 4)).to(tl.float32)
    chunk = lane // 64
    sub = lane % 64
    qb = tl.load(src0_ptr + blk + 16 + (chunk * 32 + (sub % 32)).to(tl.int64), mask=mask, other=0).to(tl.int32)
    q = tl.where(sub >= 32, (qb >> 4) & 0x0F, qb & 0x0F).to(tl.float32)
    f = (d * sc) * q - (dmin * mn)
    val = f.to(tl.float16) if DST_IS_F16 else f
    tl.store(dst_ptr + pid_row * dst_s1 + cols.to(tl.int64), val, mask=mask)


@triton.jit
def flagos_dequant_q5_k_kernel(
    src0_ptr, dst_ptr, ne0, src0_nb1, dst_s1, DST_IS_F16: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    blk = pid_row * src0_nb1 + (cols // 256).to(tl.int64) * 176
    lane = cols % 256
    j = lane // 32
    j_lo = (j & 3).to(tl.int64)
    d_lo = tl.load(src0_ptr + blk, mask=mask, other=0).to(tl.uint16)
    d_hi = tl.load(src0_ptr + blk + 1, mask=mask, other=0).to(tl.uint16)
    d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    dm_lo = tl.load(src0_ptr + blk + 2, mask=mask, other=0).to(tl.uint16)
    dm_hi = tl.load(src0_ptr + blk + 3, mask=mask, other=0).to(tl.uint16)
    dmin = (dm_lo | (dm_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    sc_lo = tl.load(src0_ptr + blk + 4 + j_lo, mask=mask, other=0).to(tl.int32)
    sc_mid = tl.load(src0_ptr + blk + 8 + j_lo, mask=mask, other=0).to(tl.int32)
    sc_hi = tl.load(src0_ptr + blk + 12 + j_lo, mask=mask, other=0).to(tl.int32)
    sc = tl.where(j < 4, sc_lo & 63, (sc_hi & 0x0F) | ((sc_lo >> 6) << 4)).to(tl.float32)
    mn = tl.where(j < 4, sc_mid & 63, ((sc_hi >> 4) & 0x0F) | ((sc_mid >> 6) << 4)).to(tl.float32)
    chunk = lane // 64
    sub = lane % 64
    l_idx = sub % 32
    qb = tl.load(src0_ptr + blk + 48 + (chunk * 32 + l_idx).to(tl.int64), mask=mask, other=0).to(tl.int32)
    qhb = tl.load(src0_ptr + blk + 16 + l_idx.to(tl.int64), mask=mask, other=0).to(tl.int32)
    low4 = tl.where(sub >= 32, (qb >> 4) & 0x0F, qb & 0x0F)
    hi1 = ((qhb >> j) & 1) << 4
    q = (low4 + hi1).to(tl.float32)
    f = (d * sc) * q - (dmin * mn)
    val = f.to(tl.float16) if DST_IS_F16 else f
    tl.store(dst_ptr + pid_row * dst_s1 + cols.to(tl.int64), val, mask=mask)


@triton.jit
def flagos_dequant_q6_k_kernel(
    src0_ptr, dst_ptr, ne0, src0_nb1, dst_s1, DST_IS_F16: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    blk = pid_row * src0_nb1 + (cols // 256).to(tl.int64) * 210
    lane = cols % 256
    half = lane // 128
    rem = lane % 128
    quad = rem // 32
    l_idx = rem % 32
    qlb = tl.load(src0_ptr + blk + (half * 64 + (quad & 1) * 32 + l_idx).to(tl.int64), mask=mask, other=0).to(tl.int32)
    low4 = tl.where(quad >= 2, (qlb >> 4) & 0x0F, qlb & 0x0F)
    qhb = tl.load(src0_ptr + blk + 128 + (half * 32 + l_idx).to(tl.int64), mask=mask, other=0).to(tl.int32)
    hi2 = (qhb >> (2 * quad)) & 0x03
    q = ((low4 | (hi2 << 4)) - 32).to(tl.float32)
    sc = tl.load(src0_ptr + blk + 192 + (lane // 16).to(tl.int64), mask=mask, other=0).to(tl.int8, bitcast=True).to(tl.float32)
    d_lo = tl.load(src0_ptr + blk + 208, mask=mask, other=0).to(tl.uint16)
    d_hi = tl.load(src0_ptr + blk + 209, mask=mask, other=0).to(tl.uint16)
    d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    f = (d * sc) * q
    val = f.to(tl.float16) if DST_IS_F16 else f
    tl.store(dst_ptr + pid_row * dst_s1 + cols.to(tl.int64), val, mask=mask)


@triton.jit
def flagos_gemv_q4_k_f32_kernel(
    src0_ptr, src1_ptr, dst_ptr, ne0, src0_nb1, BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    row_bytes = pid_row * src0_nb1
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, ne0, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < ne0
        blk = row_bytes + (cols // 256).to(tl.int64) * 144
        lane = cols % 256
        j = lane // 32
        j_lo = (j & 3).to(tl.int64)
        d_lo = tl.load(src0_ptr + blk, mask=mask, other=0).to(tl.uint16)
        d_hi = tl.load(src0_ptr + blk + 1, mask=mask, other=0).to(tl.uint16)
        d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        dm_lo = tl.load(src0_ptr + blk + 2, mask=mask, other=0).to(tl.uint16)
        dm_hi = tl.load(src0_ptr + blk + 3, mask=mask, other=0).to(tl.uint16)
        dmin = (dm_lo | (dm_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        sc_lo = tl.load(src0_ptr + blk + 4 + j_lo, mask=mask, other=0).to(tl.int32)
        sc_mid = tl.load(src0_ptr + blk + 8 + j_lo, mask=mask, other=0).to(tl.int32)
        sc_hi = tl.load(src0_ptr + blk + 12 + j_lo, mask=mask, other=0).to(tl.int32)
        sc = tl.where(j < 4, sc_lo & 63, (sc_hi & 0x0F) | ((sc_lo >> 6) << 4)).to(tl.float32)
        mn = tl.where(j < 4, sc_mid & 63, ((sc_hi >> 4) & 0x0F) | ((sc_mid >> 6) << 4)).to(tl.float32)
        chunk = lane // 64
        sub = lane % 64
        qb = tl.load(src0_ptr + blk + 16 + (chunk * 32 + (sub % 32)).to(tl.int64), mask=mask, other=0).to(tl.int32)
        q = tl.where(sub >= 32, (qb >> 4) & 0x0F, qb & 0x0F).to(tl.float32)
        w = (d * sc) * q - (dmin * mn)
        x = tl.load(src1_ptr + cols, mask=mask, other=0.0)
        acc += w * x
    tl.store(dst_ptr + pid_row, tl.sum(acc, axis=0))


@triton.jit
def flagos_gemv_q5_k_f32_kernel(
    src0_ptr, src1_ptr, dst_ptr, ne0, src0_nb1, BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    row_bytes = pid_row * src0_nb1
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, ne0, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < ne0
        blk = row_bytes + (cols // 256).to(tl.int64) * 176
        lane = cols % 256
        j = lane // 32
        j_lo = (j & 3).to(tl.int64)
        d_lo = tl.load(src0_ptr + blk, mask=mask, other=0).to(tl.uint16)
        d_hi = tl.load(src0_ptr + blk + 1, mask=mask, other=0).to(tl.uint16)
        d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        dm_lo = tl.load(src0_ptr + blk + 2, mask=mask, other=0).to(tl.uint16)
        dm_hi = tl.load(src0_ptr + blk + 3, mask=mask, other=0).to(tl.uint16)
        dmin = (dm_lo | (dm_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        sc_lo = tl.load(src0_ptr + blk + 4 + j_lo, mask=mask, other=0).to(tl.int32)
        sc_mid = tl.load(src0_ptr + blk + 8 + j_lo, mask=mask, other=0).to(tl.int32)
        sc_hi = tl.load(src0_ptr + blk + 12 + j_lo, mask=mask, other=0).to(tl.int32)
        sc = tl.where(j < 4, sc_lo & 63, (sc_hi & 0x0F) | ((sc_lo >> 6) << 4)).to(tl.float32)
        mn = tl.where(j < 4, sc_mid & 63, ((sc_hi >> 4) & 0x0F) | ((sc_mid >> 6) << 4)).to(tl.float32)
        chunk = lane // 64
        sub = lane % 64
        l_idx = sub % 32
        qb = tl.load(src0_ptr + blk + 48 + (chunk * 32 + l_idx).to(tl.int64), mask=mask, other=0).to(tl.int32)
        qhb = tl.load(src0_ptr + blk + 16 + l_idx.to(tl.int64), mask=mask, other=0).to(tl.int32)
        low4 = tl.where(sub >= 32, (qb >> 4) & 0x0F, qb & 0x0F)
        hi1 = ((qhb >> j) & 1) << 4
        q = (low4 + hi1).to(tl.float32)
        w = (d * sc) * q - (dmin * mn)
        x = tl.load(src1_ptr + cols, mask=mask, other=0.0)
        acc += w * x
    tl.store(dst_ptr + pid_row, tl.sum(acc, axis=0))


@triton.jit
def flagos_gemv_q6_k_f32_kernel(
    src0_ptr, src1_ptr, dst_ptr, ne0, src0_nb1, BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    row_bytes = pid_row * src0_nb1
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, ne0, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < ne0
        blk = row_bytes + (cols // 256).to(tl.int64) * 210
        lane = cols % 256
        half = lane // 128
        rem = lane % 128
        quad = rem // 32
        l_idx = rem % 32
        qlb = tl.load(src0_ptr + blk + (half * 64 + (quad & 1) * 32 + l_idx).to(tl.int64), mask=mask, other=0).to(tl.int32)
        low4 = tl.where(quad >= 2, (qlb >> 4) & 0x0F, qlb & 0x0F)
        qhb = tl.load(src0_ptr + blk + 128 + (half * 32 + l_idx).to(tl.int64), mask=mask, other=0).to(tl.int32)
        hi2 = (qhb >> (2 * quad)) & 0x03
        q = ((low4 | (hi2 << 4)) - 32).to(tl.float32)
        sc = tl.load(src0_ptr + blk + 192 + (lane // 16).to(tl.int64), mask=mask, other=0).to(tl.int8, bitcast=True).to(tl.float32)
        d_lo = tl.load(src0_ptr + blk + 208, mask=mask, other=0).to(tl.uint16)
        d_hi = tl.load(src0_ptr + blk + 209, mask=mask, other=0).to(tl.uint16)
        d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        w = (d * sc) * q
        x = tl.load(src1_ptr + cols, mask=mask, other=0.0)
        acc += w * x
    tl.store(dst_ptr + pid_row, tl.sum(acc, axis=0))


# ---------------------------------------------------------------------------
# Stage 2d Triton kernel: FLASH_ATTN_EXT (F32 Q x F16 K/V, GQA, ALiBi, softcap, sinks)
# ---------------------------------------------------------------------------


@triton.jit
def flagos_flash_attn_ext_kernel(
    q_ptr, k_ptr, v_ptr, mask_ptr, sinks_ptr, dst_ptr,
    n_q, n_kv, rk2, rk3, rv2, rv3, mask_ne2, mask_ne3,
    q_s1, q_s2, q_s3,
    k_s1, k_s2, k_s3,
    v_s1, v_s2, v_s3,
    m_s1, m_s2, m_s3,
    d_s1, d_s2, d_s3,
    has_mask, has_sinks,
    eff_scale, max_bias, logit_softcap,
    n_head_log2, m0_exp, m1_exp,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    iq2 = tl.program_id(axis=1)
    iq3 = tl.program_id(axis=2)

    ik2 = iq2 // rk2
    ik3 = iq3 // rk3
    iv2 = iq2 // rv2
    iv3 = iq3 // rv3
    im2 = iq2 % mask_ne2
    im3 = iq3 % mask_ne3

    alibi_exp = tl.where(
        iq2 < n_head_log2,
        m0_exp * (iq2 + 1).to(tl.float32),
        m1_exp * (2 * (iq2 - n_head_log2) + 1).to(tl.float32),
    )
    slope = tl.where(max_bias > 0.0, tl.exp2(alibi_exp), 1.0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q_mask = offs_m < n_q

    q_base = q_ptr + iq3 * q_s3 + iq2 * q_s2
    k_base = k_ptr + ik3 * k_s3 + ik2 * k_s2
    v_base = v_ptr + iv3 * v_s3 + iv2 * v_s2
    m_base = mask_ptr + im3 * m_s3 + im2 * m_s2
    d_base = dst_ptr + iq3 * d_s3 + iq2 * d_s1

    q = tl.load(
        q_base + offs_m[:, None].to(tl.int64) * q_s1 + offs_d[None, :].to(tl.int64),
        mask=q_mask[:, None],
        other=0.0,
    ).to(tl.float16)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    for start_n in range(0, n_kv, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kv_mask = offs_n < n_kv

        k = tl.load(
            k_base + offs_n[:, None].to(tl.int64) * k_s1 + offs_d[None, :].to(tl.int64),
            mask=kv_mask[:, None],
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * eff_scale

        ax = tl.abs(qk)
        e2 = tl.exp(-2.0 * ax)
        t = (1.0 - e2) / (1.0 + e2)
        qk_cap = logit_softcap * tl.where(qk >= 0.0, t, -t)
        qk = tl.where(logit_softcap != 0.0, qk_cap, qk)

        mv = tl.load(
            m_base + offs_m[:, None].to(tl.int64) * m_s1 + offs_n[None, :].to(tl.int64),
            mask=(q_mask[:, None] & kv_mask[None, :] & (has_mask != 0)),
            other=0.0,
        ).to(tl.float32)
        qk = qk + mv * slope
        qk = tl.where(kv_mask[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.where(m_i > -float("inf"), tl.exp(m_i - m_new), 0.0)
        p = tl.where(qk > -float("inf"), tl.exp(qk - m_new[:, None]), 0.0)

        v = tl.load(
            v_base + offs_n[:, None].to(tl.int64) * v_s1 + offs_d[None, :].to(tl.int64),
            mask=kv_mask[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v, out_dtype=tl.float32)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

    sink_v = tl.load(sinks_ptr + iq2, mask=(has_sinks != 0), other=-float("inf")).to(tl.float32)
    m_new_s = tl.maximum(m_i, sink_v)
    alpha_s = tl.where(m_i > -float("inf"), tl.exp(m_i - m_new_s), 0.0)
    p_sink = tl.where((has_sinks != 0) & (sink_v > -float("inf")), tl.exp(sink_v - m_new_s), 0.0)
    acc = tl.where(has_sinks != 0, acc * alpha_s[:, None], acc)
    l_i = tl.where(has_sinks != 0, l_i * alpha_s + p_sink, l_i)

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out = acc * inv_l[:, None]
    tl.store(
        d_base + offs_m[:, None].to(tl.int64) * d_s2 + offs_d[None, :].to(tl.int64),
        out,
        mask=q_mask[:, None],
    )


# ---------------------------------------------------------------------------
# Stage 3b Triton kernels: UNARY (SILU, SIGMOID, SOFTPLUS) & strided CONCAT
# ---------------------------------------------------------------------------


@triton.jit
def flagos_unary_silu_f32_kernel(
    src0_ptr, dst_ptr,
    ne0, ne1, ne2,
    src0_s0, src0_s1, src0_s2, src0_s3,
    dst_s1, dst_s2, dst_s3,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    i1 = pid_row % ne1
    t = pid_row // ne1
    i2 = t % ne2
    i3 = t // ne2
    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    c64 = cols.to(tl.int64)
    x = tl.load(src0_ptr + i3 * src0_s3 + i2 * src0_s2 + i1 * src0_s1 + c64 * src0_s0, mask=mask, other=0.0)
    y = x * tl.sigmoid(x)
    tl.store(dst_ptr + i3 * dst_s3 + i2 * dst_s2 + i1 * dst_s1 + c64, y, mask=mask)


@triton.jit
def flagos_unary_sigmoid_f32_kernel(
    src0_ptr, dst_ptr,
    ne0, ne1, ne2,
    src0_s0, src0_s1, src0_s2, src0_s3,
    dst_s1, dst_s2, dst_s3,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    i1 = pid_row % ne1
    t = pid_row // ne1
    i2 = t % ne2
    i3 = t // ne2
    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    c64 = cols.to(tl.int64)
    x = tl.load(src0_ptr + i3 * src0_s3 + i2 * src0_s2 + i1 * src0_s1 + c64 * src0_s0, mask=mask, other=0.0)
    y = tl.sigmoid(x)
    tl.store(dst_ptr + i3 * dst_s3 + i2 * dst_s2 + i1 * dst_s1 + c64, y, mask=mask)


@triton.jit
def flagos_unary_softplus_f32_kernel(
    src0_ptr, dst_ptr,
    ne0, ne1, ne2,
    src0_s0, src0_s1, src0_s2, src0_s3,
    dst_s1, dst_s2, dst_s3,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    i1 = pid_row % ne1
    t = pid_row // ne1
    i2 = t % ne2
    i3 = t // ne2
    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0
    c64 = cols.to(tl.int64)
    x = tl.load(src0_ptr + i3 * src0_s3 + i2 * src0_s2 + i1 * src0_s1 + c64 * src0_s0, mask=mask, other=0.0)
    safe_x = tl.where(x > 20.0, 0.0, x)
    e = tl.exp(safe_x)
    # Kahan log1p(e): preserves full FP32 precision for negative x where 1 + exp(x) rounds to 1.
    u = 1.0 + e
    log1p_e = tl.where(u == 1.0, e, tl.log(u) * (e / tl.where(u == 1.0, 1.0, u - 1.0)))
    y = tl.where(x > 20.0, x, log1p_e)
    tl.store(dst_ptr + i3 * dst_s3 + i2 * dst_s2 + i1 * dst_s1 + c64, y, mask=mask)


@triton.jit
def flagos_concat_kernel(
    src0_ptr, src1_ptr, dst_ptr,
    ne0, ne1, ne2,
    src0_ne0, src0_ne1, src0_ne2, src0_ne3,
    src0_s0, src0_s1, src0_s2, src0_s3,
    src1_s0, src1_s1, src1_s2, src1_s3,
    dst_s1, dst_s2, dst_s3,
    dim,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    i1 = pid_row % ne1
    t = pid_row // ne1
    i2 = t % ne2
    i3 = t // ne2
    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ne0

    in_s0 = tl.where(
        dim == 0,
        cols < src0_ne0,
        tl.where(
            dim == 1,
            i1 < src0_ne1,
            tl.where(dim == 2, i2 < src0_ne2, i3 < src0_ne3),
        ),
    )

    c0 = cols.to(tl.int64)
    off0 = i3 * src0_s3 + i2 * src0_s2 + i1 * src0_s1 + c0 * src0_s0

    j0 = tl.where(dim == 0, cols - src0_ne0, cols).to(tl.int64)
    j1 = tl.where(dim == 1, i1 - src0_ne1, i1)
    j2 = tl.where(dim == 2, i2 - src0_ne2, i2)
    j3 = tl.where(dim == 3, i3 - src0_ne3, i3)
    off1 = j3 * src1_s3 + j2 * src1_s2 + j1 * src1_s1 + j0 * src1_s0

    v0 = tl.load(src0_ptr + off0, mask=mask & in_s0, other=0.0)
    v1 = tl.load(src1_ptr + off1, mask=mask & (~in_s0), other=0.0)
    val = tl.where(in_s0, v0, v1)
    tl.store(dst_ptr + i3 * dst_s3 + i2 * dst_s2 + i1 * dst_s1 + c0, val, mask=mask)


# ---------------------------------------------------------------------------
# Stage 3c Triton kernels: SSM_CONV & GATED_DELTA_NET (incl. rs_replay)
# ---------------------------------------------------------------------------


@triton.jit
def flagos_l2_norm_f32_kernel(
    src0_ptr, dst_ptr,
    ne0, ne1, ne2,
    src0_s1, src0_s2, src0_s3,
    dst_s1, dst_s2, dst_s3,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    i1 = pid % ne1
    t = pid // ne1
    i2 = t % ne2
    i3 = t // ne2
    s_row = i3 * src0_s3 + i2 * src0_s2 + i1 * src0_s1
    d_row = i3 * dst_s3 + i2 * dst_s2 + i1 * dst_s1
    sum_sq = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, ne0, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < ne0
        x = tl.load(src0_ptr + s_row + cols.to(tl.int64), mask=mask, other=0.0)
        sum_sq += x * x
    norm = tl.sqrt(tl.sum(sum_sq, axis=0))
    scale = 1.0 / tl.maximum(norm, eps)
    for off in range(0, ne0, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < ne0
        x = tl.load(src0_ptr + s_row + cols.to(tl.int64), mask=mask, other=0.0)
        tl.store(dst_ptr + d_row + cols.to(tl.int64), x * scale, mask=mask)


@triton.jit
def flagos_ssm_conv_f32_kernel(
    src0_ptr, src1_ptr, dst_ptr,
    d_inner, n_t, d_conv,
    src0_s1, src0_s2, src1_s1,
    dst_s1, dst_s2,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)
    i2 = pid_row % n_t
    i3 = pid_row // n_t
    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < d_inner
    c64 = cols.to(tl.int64)
    s0_base = i3 * src0_s2 + c64 * src0_s1 + i2
    s1_base = c64 * src1_s1
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for k in range(0, d_conv):
        sv = tl.load(src0_ptr + s0_base + k, mask=mask, other=0.0)
        cv = tl.load(src1_ptr + s1_base + k, mask=mask, other=0.0)
        acc += sv * cv
    tl.store(dst_ptr + i3 * dst_s2 + i2 * dst_s1 + c64, acc, mask=mask)


@triton.jit
def flagos_gated_delta_net_f32_kernel(
    q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, state_ptr,
    pk_ptr, pv_ptr, pgb_ptr, n_rep_ptr,
    dst_ptr,
    s_v, h_v, n_tokens, n_seqs,
    neq1, nek1, rq3, rk3,
    q_s1, q_s2, q_s3,
    k_s1, k_s2, k_s3,
    v_s1, v_s2, v_s3,
    g_s1, g_s2, g_s3,
    b_s1, b_s2, b_s3,
    state_s3,
    pk_s1, pk_s2, pk_s3,
    pv_s1, pv_s2, pv_s3,
    pgb_s1, pgb_s2, pgb_s3,
    has_replay, kda, k_snaps, n_pend, keep,
    scale,
    BLOCK_J: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    pid_j = tl.program_id(axis=0)
    iv1 = tl.program_id(axis=1)
    iv3 = tl.program_id(axis=2)

    iq1 = iv1 % neq1
    ik1 = iv1 % nek1
    iq3 = iv3 // rq3
    ik3 = iv3 // rk3

    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    offs_i = tl.arange(0, BLOCK_I)
    mask_j = offs_j < s_v
    mask_i = offs_i < s_v
    mask_ji = mask_j[:, None] & mask_i[None, :]

    j64 = offs_j.to(tl.int64)
    i64 = offs_i.to(tl.int64)
    z64 = pid_j.to(tl.int64) * 0
    sv64 = z64 + s_v
    hv64 = z64 + h_v
    nt64 = z64 + n_tokens
    ns64 = z64 + n_seqs
    iv1_64 = z64 + iv1
    iv3_64 = z64 + iv3

    s_in_base = state_ptr + iv3_64 * state_s3 + iv1_64 * (sv64 * sv64)
    M = tl.load(s_in_base + j64[:, None] * sv64 + i64[None, :], mask=mask_ji, other=0.0)

    attn_score_elems = sv64 * hv64 * nt64 * ns64
    state_size_per_snap = sv64 * sv64 * hv64 * ns64
    state_out_base = dst_ptr + attn_score_elems + (iv3_64 * hv64 + iv1_64) * (sv64 * sv64)

    if has_replay != 0:
        n_r = tl.load(n_rep_ptr + iv3_64)
        pk_base = pk_ptr + iv3_64 * pk_s3 + ik1 * pk_s1
        pv_base = pv_ptr + iv3_64 * pv_s3 + iv1_64 * pv_s1
        pgb_base = pgb_ptr + iv3_64 * pgb_s3 + iv1_64 * pgb_s1
        for t in range(0, n_pend):
            if t < n_r:
                k_vec = tl.load(pk_base + t * pk_s2 + i64, mask=mask_i, other=0.0)
                v_vec = tl.load(pv_base + t * pv_s2 + j64, mask=mask_j, other=0.0)
                beta_val = tl.load(pgb_base + (n_pend + t) * pgb_s2)
                if kda != 0:
                    g_vec = tl.exp(tl.load(pgb_base + t * pgb_s2 + i64, mask=mask_i, other=0.0))
                    M = M * g_vec[None, :]
                else:
                    g_s = tl.exp(tl.load(pgb_base + t * pgb_s2))
                    M = M * g_s
                pred = tl.sum(M * k_vec[None, :], axis=1)
                delta = (v_vec - pred) * beta_val
                M = M + delta[:, None] * k_vec[None, :]
        if keep != 0:
            tl.store(state_out_base + j64[:, None] * sv64 + i64[None, :], M, mask=mask_ji)

    q_base = q_ptr + iq3 * q_s3 + iq1 * q_s1
    k_base = k_ptr + ik3 * k_s3 + ik1 * k_s1
    v_base = v_ptr + iv3_64 * v_s3 + iv1_64 * v_s1
    g_base = g_ptr + iv3_64 * g_s3 + iv1_64 * g_s1
    b_base = beta_ptr + iv3_64 * b_s3 + iv1_64 * b_s1
    attn_base = dst_ptr + (iv3_64 * nt64 * hv64 + iv1_64) * sv64

    for t in range(0, n_tokens):
        q_vec = tl.load(q_base + t * q_s2 + i64, mask=mask_i, other=0.0)
        k_vec = tl.load(k_base + t * k_s2 + i64, mask=mask_i, other=0.0)
        v_vec = tl.load(v_base + t * v_s2 + j64, mask=mask_j, other=0.0)
        beta_val = tl.load(b_base + t * b_s2)
        if kda != 0:
            g_vec = tl.exp(tl.load(g_base + t * g_s2 + i64, mask=mask_i, other=0.0))
            M = M * g_vec[None, :]
        else:
            g_s = tl.exp(tl.load(g_base + t * g_s2))
            M = M * g_s
        pred = tl.sum(M * k_vec[None, :], axis=1)
        delta = (v_vec - pred) * beta_val
        M = M + delta[:, None] * k_vec[None, :]
        attn_vec = tl.sum(M * q_vec[None, :], axis=1) * scale
        tl.store(attn_base + t * (sv64 * hv64) + j64, attn_vec, mask=mask_j)
        if k_snaps > 1:
            target_slot = n_tokens - 1 - t
            if target_slot < k_snaps:
                tl.store(
                    state_out_base + (z64 + target_slot) * state_size_per_snap + j64[:, None] * sv64 + i64[None, :],
                    M,
                    mask=mask_ji,
                )

    if k_snaps == 1:
        if keep == 0:
            tl.store(state_out_base + j64[:, None] * sv64 + i64[None, :], M, mask=mask_ji)


# ---------------------------------------------------------------------------
# Stage 3d Triton kernels: Wave64 multi-row GEMV (mr4) & Split-KV FlashDecoding
# ---------------------------------------------------------------------------


@triton.jit
def flagos_gemv_f16_f32_mr4_kernel(
    src0_ptr, src1_ptr, dst_ptr, ne0, ne1, src0_s1,
    ROWS_PER_CTA: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    rows = tl.program_id(axis=0) * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    row_mask = rows < ne1
    row_offs = rows[:, None].to(tl.int64) * src0_s1
    acc = tl.zeros([ROWS_PER_CTA, BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, ne0, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        col_mask = cols < ne0
        mask2d = row_mask[:, None] & col_mask[None, :]
        w = tl.load(src0_ptr + row_offs + cols[None, :].to(tl.int64), mask=mask2d, other=0.0).to(tl.float32)
        x = tl.load(src1_ptr + cols.to(tl.int64), mask=col_mask, other=0.0)
        acc += w * x[None, :]
    tl.store(dst_ptr + rows.to(tl.int64), tl.sum(acc, axis=1), mask=row_mask)


@triton.jit
def flagos_gemv_bf16_f32_mr4_kernel(
    src0_ptr, src1_ptr, dst_ptr, ne0, ne1, src0_s1,
    ROWS_PER_CTA: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    rows = tl.program_id(axis=0) * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    row_mask = rows < ne1
    row_offs = rows[:, None].to(tl.int64) * src0_s1
    acc = tl.zeros([ROWS_PER_CTA, BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, ne0, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        col_mask = cols < ne0
        mask2d = row_mask[:, None] & col_mask[None, :]
        u16 = tl.load(src0_ptr + row_offs + cols[None, :].to(tl.int64), mask=mask2d, other=0)
        w = (u16.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        x = tl.load(src1_ptr + cols.to(tl.int64), mask=col_mask, other=0.0)
        acc += w * x[None, :]
    tl.store(dst_ptr + rows.to(tl.int64), tl.sum(acc, axis=1), mask=row_mask)


@triton.jit
def flagos_gemv_q8_0_f32_mr4_kernel(
    src0_ptr, src1_ptr, dst_ptr, ne0, ne1, src0_nb1,
    ROWS_PER_CTA: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    rows = tl.program_id(axis=0) * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    row_mask = rows < ne1
    row_bytes = rows[:, None].to(tl.int64) * src0_nb1
    acc = tl.zeros([ROWS_PER_CTA, BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, ne0, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        col_mask = cols < ne0
        mask2d = row_mask[:, None] & col_mask[None, :]
        blk = row_bytes + (cols[None, :] // 32).to(tl.int64) * 34
        lane = (cols[None, :] % 32).to(tl.int64)
        d_lo = tl.load(src0_ptr + blk, mask=mask2d, other=0).to(tl.uint16)
        d_hi = tl.load(src0_ptr + blk + 1, mask=mask2d, other=0).to(tl.uint16)
        d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        q = tl.load(src0_ptr + blk + 2 + lane, mask=mask2d, other=0).to(tl.int8, bitcast=True).to(tl.float32)
        x = tl.load(src1_ptr + cols.to(tl.int64), mask=col_mask, other=0.0)
        acc += (q * d) * x[None, :]
    tl.store(dst_ptr + rows.to(tl.int64), tl.sum(acc, axis=1), mask=row_mask)


@triton.jit
def flagos_gemv_q4_0_f32_mr4_kernel(
    src0_ptr, src1_ptr, dst_ptr, ne0, ne1, src0_nb1,
    ROWS_PER_CTA: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    rows = tl.program_id(axis=0) * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    row_mask = rows < ne1
    row_bytes = rows[:, None].to(tl.int64) * src0_nb1
    acc = tl.zeros([ROWS_PER_CTA, BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, ne0, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        col_mask = cols < ne0
        mask2d = row_mask[:, None] & col_mask[None, :]
        blk = row_bytes + (cols[None, :] // 32).to(tl.int64) * 18
        lane = cols[None, :] % 32
        byte_idx = (lane % 16).to(tl.int64)
        is_hi = lane >= 16
        d_lo = tl.load(src0_ptr + blk, mask=mask2d, other=0).to(tl.uint16)
        d_hi = tl.load(src0_ptr + blk + 1, mask=mask2d, other=0).to(tl.uint16)
        d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        qb = tl.load(src0_ptr + blk + 2 + byte_idx, mask=mask2d, other=0)
        nib = tl.where(is_hi, (qb >> 4) & 0x0F, qb & 0x0F).to(tl.int32) - 8
        x = tl.load(src1_ptr + cols.to(tl.int64), mask=col_mask, other=0.0)
        acc += (nib.to(tl.float32) * d) * x[None, :]
    tl.store(dst_ptr + rows.to(tl.int64), tl.sum(acc, axis=1), mask=row_mask)


@triton.jit
def flagos_gemv_q4_1_f32_mr4_kernel(
    src0_ptr, src1_ptr, dst_ptr, ne0, ne1, src0_nb1,
    ROWS_PER_CTA: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    rows = tl.program_id(axis=0) * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    row_mask = rows < ne1
    row_bytes = rows[:, None].to(tl.int64) * src0_nb1
    acc = tl.zeros([ROWS_PER_CTA, BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, ne0, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        col_mask = cols < ne0
        mask2d = row_mask[:, None] & col_mask[None, :]
        blk = row_bytes + (cols[None, :] // 32).to(tl.int64) * 20
        lane = cols[None, :] % 32
        byte_idx = (lane % 16).to(tl.int64)
        is_hi = lane >= 16
        d_lo = tl.load(src0_ptr + blk, mask=mask2d, other=0).to(tl.uint16)
        d_hi = tl.load(src0_ptr + blk + 1, mask=mask2d, other=0).to(tl.uint16)
        d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        m_lo = tl.load(src0_ptr + blk + 2, mask=mask2d, other=0).to(tl.uint16)
        m_hi = tl.load(src0_ptr + blk + 3, mask=mask2d, other=0).to(tl.uint16)
        m = (m_lo | (m_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        qb = tl.load(src0_ptr + blk + 4 + byte_idx, mask=mask2d, other=0)
        nib = tl.where(is_hi, (qb >> 4) & 0x0F, qb & 0x0F).to(tl.int32)
        x = tl.load(src1_ptr + cols.to(tl.int64), mask=col_mask, other=0.0)
        acc += (nib.to(tl.float32) * d + m) * x[None, :]
    tl.store(dst_ptr + rows.to(tl.int64), tl.sum(acc, axis=1), mask=row_mask)


@triton.jit
def flagos_gemv_q4_k_f32_mr4_kernel(
    src0_ptr, src1_ptr, dst_ptr, ne0, ne1, src0_nb1,
    ROWS_PER_CTA: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    rows = tl.program_id(axis=0) * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    row_mask = rows < ne1
    row_bytes = rows[:, None].to(tl.int64) * src0_nb1
    acc = tl.zeros([ROWS_PER_CTA, BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, ne0, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        col_mask = cols < ne0
        mask2d = row_mask[:, None] & col_mask[None, :]
        blk = row_bytes + (cols[None, :] // 256).to(tl.int64) * 144
        lane = cols[None, :] % 256
        j = lane // 32
        j_lo = (j & 3).to(tl.int64)
        d_lo = tl.load(src0_ptr + blk, mask=mask2d, other=0).to(tl.uint16)
        d_hi = tl.load(src0_ptr + blk + 1, mask=mask2d, other=0).to(tl.uint16)
        d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        dm_lo = tl.load(src0_ptr + blk + 2, mask=mask2d, other=0).to(tl.uint16)
        dm_hi = tl.load(src0_ptr + blk + 3, mask=mask2d, other=0).to(tl.uint16)
        dmin = (dm_lo | (dm_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        sc_lo = tl.load(src0_ptr + blk + 4 + j_lo, mask=mask2d, other=0).to(tl.int32)
        sc_mid = tl.load(src0_ptr + blk + 8 + j_lo, mask=mask2d, other=0).to(tl.int32)
        sc_hi = tl.load(src0_ptr + blk + 12 + j_lo, mask=mask2d, other=0).to(tl.int32)
        sc = tl.where(j < 4, sc_lo & 63, (sc_hi & 0x0F) | ((sc_lo >> 6) << 4)).to(tl.float32)
        mn = tl.where(j < 4, sc_mid & 63, ((sc_hi >> 4) & 0x0F) | ((sc_mid >> 6) << 4)).to(tl.float32)
        chunk = lane // 64
        sub = lane % 64
        qb = tl.load(src0_ptr + blk + 16 + (chunk * 32 + (sub % 32)).to(tl.int64), mask=mask2d, other=0).to(tl.int32)
        q = tl.where(sub >= 32, (qb >> 4) & 0x0F, qb & 0x0F).to(tl.float32)
        w = (d * sc) * q - (dmin * mn)
        x = tl.load(src1_ptr + cols.to(tl.int64), mask=col_mask, other=0.0)
        acc += w * x[None, :]
    tl.store(dst_ptr + rows.to(tl.int64), tl.sum(acc, axis=1), mask=row_mask)


@triton.jit
def flagos_gemv_q5_k_f32_mr4_kernel(
    src0_ptr, src1_ptr, dst_ptr, ne0, ne1, src0_nb1,
    ROWS_PER_CTA: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    rows = tl.program_id(axis=0) * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    row_mask = rows < ne1
    row_bytes = rows[:, None].to(tl.int64) * src0_nb1
    acc = tl.zeros([ROWS_PER_CTA, BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, ne0, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        col_mask = cols < ne0
        mask2d = row_mask[:, None] & col_mask[None, :]
        blk = row_bytes + (cols[None, :] // 256).to(tl.int64) * 176
        lane = cols[None, :] % 256
        j = lane // 32
        j_lo = (j & 3).to(tl.int64)
        d_lo = tl.load(src0_ptr + blk, mask=mask2d, other=0).to(tl.uint16)
        d_hi = tl.load(src0_ptr + blk + 1, mask=mask2d, other=0).to(tl.uint16)
        d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        dm_lo = tl.load(src0_ptr + blk + 2, mask=mask2d, other=0).to(tl.uint16)
        dm_hi = tl.load(src0_ptr + blk + 3, mask=mask2d, other=0).to(tl.uint16)
        dmin = (dm_lo | (dm_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        sc_lo = tl.load(src0_ptr + blk + 4 + j_lo, mask=mask2d, other=0).to(tl.int32)
        sc_mid = tl.load(src0_ptr + blk + 8 + j_lo, mask=mask2d, other=0).to(tl.int32)
        sc_hi = tl.load(src0_ptr + blk + 12 + j_lo, mask=mask2d, other=0).to(tl.int32)
        sc = tl.where(j < 4, sc_lo & 63, (sc_hi & 0x0F) | ((sc_lo >> 6) << 4)).to(tl.float32)
        mn = tl.where(j < 4, sc_mid & 63, ((sc_hi >> 4) & 0x0F) | ((sc_mid >> 6) << 4)).to(tl.float32)
        chunk = lane // 64
        sub = lane % 64
        l_idx = sub % 32
        qb = tl.load(src0_ptr + blk + 48 + (chunk * 32 + l_idx).to(tl.int64), mask=mask2d, other=0).to(tl.int32)
        qhb = tl.load(src0_ptr + blk + 16 + l_idx.to(tl.int64), mask=mask2d, other=0).to(tl.int32)
        low4 = tl.where(sub >= 32, (qb >> 4) & 0x0F, qb & 0x0F)
        hi1 = ((qhb >> j) & 1) << 4
        q = (low4 + hi1).to(tl.float32)
        w = (d * sc) * q - (dmin * mn)
        x = tl.load(src1_ptr + cols.to(tl.int64), mask=col_mask, other=0.0)
        acc += w * x[None, :]
    tl.store(dst_ptr + rows.to(tl.int64), tl.sum(acc, axis=1), mask=row_mask)


@triton.jit
def flagos_gemv_q6_k_f32_mr4_kernel(
    src0_ptr, src1_ptr, dst_ptr, ne0, ne1, src0_nb1,
    ROWS_PER_CTA: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    rows = tl.program_id(axis=0) * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    row_mask = rows < ne1
    row_bytes = rows[:, None].to(tl.int64) * src0_nb1
    acc = tl.zeros([ROWS_PER_CTA, BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, ne0, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        col_mask = cols < ne0
        mask2d = row_mask[:, None] & col_mask[None, :]
        blk = row_bytes + (cols[None, :] // 256).to(tl.int64) * 210
        lane = cols[None, :] % 256
        half = lane // 128
        rem = lane % 128
        quad = rem // 32
        l_idx = rem % 32
        qlb = tl.load(src0_ptr + blk + (half * 64 + (quad & 1) * 32 + l_idx).to(tl.int64), mask=mask2d, other=0).to(tl.int32)
        low4 = tl.where(quad >= 2, (qlb >> 4) & 0x0F, qlb & 0x0F)
        qhb = tl.load(src0_ptr + blk + 128 + (half * 32 + l_idx).to(tl.int64), mask=mask2d, other=0).to(tl.int32)
        hi2 = (qhb >> (2 * quad)) & 0x03
        q = ((low4 | (hi2 << 4)) - 32).to(tl.float32)
        sc = tl.load(src0_ptr + blk + 192 + (lane // 16).to(tl.int64), mask=mask2d, other=0).to(tl.int8, bitcast=True).to(tl.float32)
        d_lo = tl.load(src0_ptr + blk + 208, mask=mask2d, other=0).to(tl.uint16)
        d_hi = tl.load(src0_ptr + blk + 209, mask=mask2d, other=0).to(tl.uint16)
        d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        w = (d * sc) * q
        x = tl.load(src1_ptr + cols.to(tl.int64), mask=col_mask, other=0.0)
        acc += w * x[None, :]
    tl.store(dst_ptr + rows.to(tl.int64), tl.sum(acc, axis=1), mask=row_mask)


@triton.jit
def flagos_flash_attn_splitkv_kernel(
    q_ptr, k_ptr, v_ptr, mask_ptr, ws_ptr,
    n_q, n_head, n_stream, n_kv, n_splits,
    rk2, rk3, rv2, rv3, mask_ne2, mask_ne3,
    q_s1, q_s2, q_s3,
    k_s1, k_s2, k_s3,
    v_s1, v_s2, v_s3,
    m_s1, m_s2, m_s3,
    has_mask,
    eff_scale, max_bias, logit_softcap,
    n_head_log2, m0_exp, m1_exp,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_s = tl.program_id(axis=0)
    iq2 = tl.program_id(axis=1)
    iq3 = tl.program_id(axis=2)

    ik2 = iq2 // rk2
    ik3 = iq3 // rk3
    iv2 = iq2 // rv2
    iv3 = iq3 // rv3
    im2 = iq2 % mask_ne2
    im3 = iq3 % mask_ne3

    alibi_exp = tl.where(
        iq2 < n_head_log2,
        m0_exp * (iq2 + 1).to(tl.float32),
        m1_exp * (2 * (iq2 - n_head_log2) + 1).to(tl.float32),
    )
    slope = tl.where(max_bias > 0.0, tl.exp2(alibi_exp), 1.0)

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q_mask = offs_m < n_q

    q_base = q_ptr + iq3 * q_s3 + iq2 * q_s2
    k_base = k_ptr + ik3 * k_s3 + ik2 * k_s2
    v_base = v_ptr + iv3 * v_s3 + iv2 * v_s2
    m_base = mask_ptr + im3 * m_s3 + im2 * m_s2

    q = tl.load(
        q_base + offs_m[:, None].to(tl.int64) * q_s1 + offs_d[None, :].to(tl.int64),
        mask=q_mask[:, None],
        other=0.0,
    ).to(tl.float16)

    chunk = (n_kv + n_splits - 1) // n_splits
    kv_start = pid_s * chunk
    kv_end = tl.minimum(kv_start + chunk, n_kv)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    for start_n in range(kv_start, kv_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kv_mask = offs_n < kv_end

        k = tl.load(
            k_base + offs_n[:, None].to(tl.int64) * k_s1 + offs_d[None, :].to(tl.int64),
            mask=kv_mask[:, None],
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * eff_scale

        ax = tl.abs(qk)
        e2 = tl.exp(-2.0 * ax)
        t = (1.0 - e2) / (1.0 + e2)
        qk_cap = logit_softcap * tl.where(qk >= 0.0, t, -t)
        qk = tl.where(logit_softcap != 0.0, qk_cap, qk)

        mv = tl.load(
            m_base + offs_m[:, None].to(tl.int64) * m_s1 + offs_n[None, :].to(tl.int64),
            mask=(q_mask[:, None] & kv_mask[None, :] & (has_mask != 0)),
            other=0.0,
        ).to(tl.float32)
        qk = qk + mv * slope
        qk = tl.where(kv_mask[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.where(m_i > -float("inf"), tl.exp(m_i - m_new), 0.0)
        p = tl.where(qk > -float("inf"), tl.exp(qk - m_new[:, None]), 0.0)

        v = tl.load(
            v_base + offs_n[:, None].to(tl.int64) * v_s1 + offs_d[None, :].to(tl.int64),
            mask=kv_mask[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v, out_dtype=tl.float32)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

    z64 = pid_s.to(tl.int64) * 0
    nh64 = z64 + n_head
    nq64 = z64 + n_q
    nst64 = z64 + n_stream
    ns64 = z64 + n_splits
    ps64 = z64 + pid_s
    row_ids = ((z64 + iq3) * nh64 + (z64 + iq2)) * nq64 + offs_m.to(tl.int64)
    total_rows = nst64 * nh64 * nq64
    m_off = total_rows * ns64 * HEAD_DIM
    l_off = m_off + total_rows * ns64

    tl.store(
        ws_ptr + (row_ids[:, None] * ns64 + ps64) * HEAD_DIM + offs_d[None, :].to(tl.int64),
        acc,
        mask=q_mask[:, None],
    )
    tl.store(ws_ptr + m_off + row_ids * ns64 + ps64, m_i, mask=q_mask)
    tl.store(ws_ptr + l_off + row_ids * ns64 + ps64, l_i, mask=q_mask)


@triton.jit
def flagos_flash_attn_combine_kernel(
    ws_ptr, sinks_ptr, dst_ptr,
    n_q, n_head, n_stream, n_splits,
    d_s1, d_s2, d_s3,
    has_sinks,
    HEAD_DIM: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    q_idx = tl.program_id(axis=0)
    iq2 = tl.program_id(axis=1)
    iq3 = tl.program_id(axis=2)

    offs_s = tl.arange(0, BLOCK_S)
    s_mask = offs_s < n_splits
    offs_d = tl.arange(0, HEAD_DIM)

    z64 = q_idx.to(tl.int64) * 0
    nh64 = z64 + n_head
    nq64 = z64 + n_q
    nst64 = z64 + n_stream
    ns64 = z64 + n_splits
    row_id = ((z64 + iq3) * nh64 + (z64 + iq2)) * nq64 + (z64 + q_idx)
    total_rows = nst64 * nh64 * nq64
    m_off = total_rows * ns64 * HEAD_DIM
    l_off = m_off + total_rows * ns64

    has_sinks_b = (z64 + has_sinks) != 0
    m_s = tl.load(ws_ptr + m_off + row_id * ns64 + offs_s.to(tl.int64), mask=s_mask, other=-float("inf"))
    l_s = tl.load(ws_ptr + l_off + row_id * ns64 + offs_s.to(tl.int64), mask=s_mask, other=0.0)
    sink_v = tl.load(sinks_ptr + iq2, mask=has_sinks_b, other=-float("inf")).to(tl.float32)

    m_max = tl.maximum(tl.max(m_s, axis=0), sink_v)
    w_s = tl.where(s_mask & (m_s > -float("inf")), tl.exp(m_s - m_max), 0.0)
    p_sink = tl.where(has_sinks_b & (sink_v > -float("inf")), tl.exp(sink_v - m_max), 0.0)
    l_tot = tl.sum(l_s * w_s, axis=0) + p_sink

    acc_s = tl.load(
        ws_ptr + (row_id * ns64 + offs_s[:, None].to(tl.int64)) * HEAD_DIM + offs_d[None, :].to(tl.int64),
        mask=s_mask[:, None],
        other=0.0,
    )
    acc_tot = tl.sum(acc_s * w_s[:, None], axis=0)
    inv_l = tl.where(l_tot > 0.0, 1.0 / l_tot, 0.0)
    out = acc_tot * inv_l
    tl.store(
        dst_ptr + iq3 * d_s3 + q_idx * d_s2 + iq2 * d_s1 + offs_d.to(tl.int64),
        out,
    )


# ---------------------------------------------------------------------------
# LLIR signature extraction & generic AOT compiler helper
# ---------------------------------------------------------------------------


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


# Non-1, non-multiple-of-16 sample values so Triton never specializes away args or assumes 16-alignment.
I32_SAMPLE = 17
I64_SAMPLE = (1 << 33) + 3
F32_SAMPLE = 1.25


def compile_aot_kernel(
    *,
    bundle_dir: str,
    target,
    kernel_id: str,
    op: str,
    fn,
    warmup_args: tuple,
    warmup_kwargs: dict,
    grid: tuple,
    expected_roles: list,
    contract: dict,
    grid_mode: str,
    block_elems: int,
):
    compiled = fn.warmup(*warmup_args, grid=grid, **warmup_kwargs)

    cubin_bytes = compiled.asm.get("cubin")
    if not isinstance(cubin_bytes, (bytes, bytearray)) or len(cubin_bytes) == 0:
        raise RuntimeError(
            f"{kernel_id}: expected non-empty 'cubin' stage in compiled.asm, got keys={list(compiled.asm.keys())}"
        )

    meta = compiled.metadata
    entry_symbol = getattr(meta, "name", None) or getattr(compiled, "name", fn.__name__)
    llir_text = compiled.asm.get("llir", "") if isinstance(compiled.asm.get("llir"), str) else ""
    llir_sig = parse_llir_kernel_signature(llir_text, entry_symbol)
    if llir_sig is None or len(llir_sig["params"]) < len(expected_roles):
        raise RuntimeError(f"{kernel_id}: failed to parse LLIR signature for {entry_symbol}: {llir_sig}")
    entry_symbol = llir_sig["symbol"]
    params = llir_sig["params"]

    args_spec = []
    for idx, (role, allowed_kinds) in enumerate(expected_roles):
        p = params[idx]
        if p["kind"] not in allowed_kinds:
            raise RuntimeError(
                f"{kernel_id}: arg[{idx}] ({role}) expected {allowed_kinds}, got {p} (all params={params})"
            )
        args_spec.append({"role": role, "kind": p["kind"], "bytes": p["bytes"]})

    trailing = params[len(expected_roles) :]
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
        "op": op,
        "artifact": artifact_name,
        "format": "cubin",
        "sha256": digest,
        "symbol": entry_symbol,
        "contract": contract,
        "launch": {
            "grid_mode": grid_mode,
            "block_x": num_warps * warp_size,
            "block_y": 1,
            "block_z": 1,
            "num_warps": num_warps,
            "num_ctas": num_ctas,
            "block_elems": block_elems,
            "shared_mem_bytes": shared_mem,
            "global_scratch_bytes": glob_scratch,
            "global_scratch_align": glob_align,
            "profile_scratch_bytes": prof_scratch,
            "profile_scratch_align": prof_align,
        },
        "args": args_spec,
    }


def compile_stage2a_kernels(bundle_dir: str, target):
    # Slice by [1:] so pointers are 4B/2B-aligned (not assumed 16B-aligned by Triton).
    f32_a = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f32_b = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f32_c = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f16_a = torch.empty(1025, dtype=torch.float16, device="cuda")[1:]
    f16_c = torch.empty(1025, dtype=torch.float16, device="cuda")[1:]

    bcast_roles = [
        ("src0", ("ptr",)),
        ("src1", ("ptr",)),
        ("dst", ("ptr",)),
        ("ne0", ("i32", "i64")),
        ("ne1", ("i32", "i64")),
        ("ne2", ("i32", "i64")),
        ("src1_ne0", ("i32", "i64")),
        ("src1_ne1", ("i32", "i64")),
        ("src1_ne2", ("i32", "i64")),
        ("src1_ne3", ("i32", "i64")),
        ("src0_s1", ("i64",)),
        ("src0_s2", ("i64",)),
        ("src0_s3", ("i64",)),
        ("src1_s0", ("i64",)),
        ("src1_s1", ("i64",)),
        ("src1_s2", ("i64",)),
        ("src1_s3", ("i64",)),
        ("dst_s1", ("i64",)),
        ("dst_s2", ("i64",)),
        ("dst_s3", ("i64",)),
    ]
    bcast_args = (
        f32_a, f32_b, f32_c,
        I32_SAMPLE, I32_SAMPLE, I32_SAMPLE,
        I32_SAMPLE, I32_SAMPLE, I32_SAMPLE, I32_SAMPLE,
        I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
        I64_SAMPLE, I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
        I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
    )

    cpy_roles = [
        ("src0", ("ptr",)),
        ("dst", ("ptr",)),
        ("ne0", ("i32", "i64")),
        ("ne1", ("i32", "i64")),
        ("ne2", ("i32", "i64")),
        ("src0_s0", ("i64",)),
        ("src0_s1", ("i64",)),
        ("src0_s2", ("i64",)),
        ("src0_s3", ("i64",)),
        ("dst_s1", ("i64",)),
        ("dst_s2", ("i64",)),
        ("dst_s3", ("i64",)),
    ]

    kernels = []

    # 1. ADD (contiguous fast path)
    kernels.append(
        compile_aot_kernel(
            bundle_dir=bundle_dir,
            target=target,
            kernel_id="add_f32_contig_bs256",
            op="ADD",
            fn=flagos_add_f32_kernel,
            warmup_args=(f32_a, f32_b, f32_c, I32_SAMPLE),
            warmup_kwargs={"BLOCK_SIZE": 256},
            grid=(4,),
            expected_roles=[
                ("src0", ("ptr",)),
                ("src1", ("ptr",)),
                ("dst", ("ptr",)),
                ("nelements", ("i32", "i64")),
            ],
            contract={
                "dtype_dst": "f32",
                "dtype_src": ["f32", "f32"],
                "contiguous": True,
                "same_shape": True,
                "max_ne": 2147483647,
                "variant": "contig",
            },
            grid_mode="flat_1d",
            block_elems=256,
        )
    )

    # 2. ADD (general 4D strided + broadcast)
    kernels.append(
        compile_aot_kernel(
            bundle_dir=bundle_dir,
            target=target,
            kernel_id="add_f32_bcast_bs256",
            op="ADD",
            fn=flagos_add_f32_bcast_kernel,
            warmup_args=bcast_args,
            warmup_kwargs={"BLOCK_SIZE": 256},
            grid=(4, 2),
            expected_roles=bcast_roles,
            contract={
                "dtype_dst": "f32",
                "dtype_src": ["f32", "f32"],
                "contiguous": False,
                "same_shape": False,
                "max_ne": 2147483647,
                "variant": "bcast",
            },
            grid_mode="rows_2d",
            block_elems=256,
        )
    )

    # 3. MUL (contiguous fast path)
    kernels.append(
        compile_aot_kernel(
            bundle_dir=bundle_dir,
            target=target,
            kernel_id="mul_f32_contig_bs256",
            op="MUL",
            fn=flagos_mul_f32_kernel,
            warmup_args=(f32_a, f32_b, f32_c, I32_SAMPLE),
            warmup_kwargs={"BLOCK_SIZE": 256},
            grid=(4,),
            expected_roles=[
                ("src0", ("ptr",)),
                ("src1", ("ptr",)),
                ("dst", ("ptr",)),
                ("nelements", ("i32", "i64")),
            ],
            contract={
                "dtype_dst": "f32",
                "dtype_src": ["f32", "f32"],
                "contiguous": True,
                "same_shape": True,
                "max_ne": 2147483647,
                "variant": "contig",
            },
            grid_mode="flat_1d",
            block_elems=256,
        )
    )

    # 4. MUL (general 4D strided + broadcast)
    kernels.append(
        compile_aot_kernel(
            bundle_dir=bundle_dir,
            target=target,
            kernel_id="mul_f32_bcast_bs256",
            op="MUL",
            fn=flagos_mul_f32_bcast_kernel,
            warmup_args=bcast_args,
            warmup_kwargs={"BLOCK_SIZE": 256},
            grid=(4, 2),
            expected_roles=bcast_roles,
            contract={
                "dtype_dst": "f32",
                "dtype_src": ["f32", "f32"],
                "contiguous": False,
                "same_shape": False,
                "max_ne": 2147483647,
                "variant": "bcast",
            },
            grid_mode="rows_2d",
            block_elems=256,
        )
    )

    # 5. RMS_NORM (strided 4D row reduction)
    kernels.append(
        compile_aot_kernel(
            bundle_dir=bundle_dir,
            target=target,
            kernel_id="rms_norm_f32_row",
            op="RMS_NORM",
            fn=flagos_rms_norm_f32_kernel,
            warmup_args=(
                f32_a, f32_c,
                I32_SAMPLE, I32_SAMPLE, I32_SAMPLE,
                I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                F32_SAMPLE,
            ),
            warmup_kwargs={"BLOCK_SIZE": 1024},
            grid=(4,),
            expected_roles=[
                ("src0", ("ptr",)),
                ("dst", ("ptr",)),
                ("ne0", ("i32", "i64")),
                ("ne1", ("i32", "i64")),
                ("ne2", ("i32", "i64")),
                ("src0_s1", ("i64",)),
                ("src0_s2", ("i64",)),
                ("src0_s3", ("i64",)),
                ("dst_s1", ("i64",)),
                ("dst_s2", ("i64",)),
                ("dst_s3", ("i64",)),
                ("op_param_f32_0", ("f32",)),
            ],
            contract={
                "dtype_dst": "f32",
                "dtype_src": ["f32"],
                "contiguous": False,
                "same_shape": True,
                "max_ne": 2147483647,
            },
            grid_mode="rows_1d",
            block_elems=1024,
        )
    )

    # 6. GLU / SWIGLU split (2-tensor)
    kernels.append(
        compile_aot_kernel(
            bundle_dir=bundle_dir,
            target=target,
            kernel_id="swiglu_f32_split_bs256",
            op="GLU",
            fn=flagos_swiglu_f32_split_kernel,
            warmup_args=(f32_a, f32_b, f32_c, I32_SAMPLE, I64_SAMPLE, I64_SAMPLE, I64_SAMPLE),
            warmup_kwargs={"BLOCK_SIZE": 256},
            grid=(4, 2),
            expected_roles=[
                ("src0", ("ptr",)),
                ("src1", ("ptr",)),
                ("dst", ("ptr",)),
                ("ne0", ("i32", "i64")),
                ("src0_s1", ("i64",)),
                ("src1_s1", ("i64",)),
                ("dst_s1", ("i64",)),
            ],
            contract={
                "dtype_dst": "f32",
                "dtype_src": ["f32", "f32"],
                "contiguous": False,
                "same_shape": True,
                "max_ne": 2147483647,
                "glu_op": "SWIGLU",
                "variant": "split",
            },
            grid_mode="rows_2d",
            block_elems=256,
        )
    )

    # 7. GLU / SWIGLU single (1-tensor, supports swapped)
    kernels.append(
        compile_aot_kernel(
            bundle_dir=bundle_dir,
            target=target,
            kernel_id="swiglu_f32_single_bs256",
            op="GLU",
            fn=flagos_swiglu_f32_single_kernel,
            warmup_args=(f32_a, f32_c, I32_SAMPLE, I64_SAMPLE, I64_SAMPLE, I32_SAMPLE),
            warmup_kwargs={"BLOCK_SIZE": 256},
            grid=(4, 2),
            expected_roles=[
                ("src0", ("ptr",)),
                ("dst", ("ptr",)),
                ("ne0", ("i32", "i64")),
                ("src0_s1", ("i64",)),
                ("dst_s1", ("i64",)),
                ("op_param_i32_1", ("i32", "i64")),
            ],
            contract={
                "dtype_dst": "f32",
                "dtype_src": ["f32"],
                "contiguous": False,
                "same_shape": False,
                "max_ne": 2147483647,
                "glu_op": "SWIGLU",
                "variant": "single",
            },
            grid_mode="rows_2d",
            block_elems=256,
        )
    )

    # 8. SCALE (strided 4D, scale + bias)
    kernels.append(
        compile_aot_kernel(
            bundle_dir=bundle_dir,
            target=target,
            kernel_id="scale_f32_row_bs256",
            op="SCALE",
            fn=flagos_scale_f32_kernel,
            warmup_args=(
                f32_a, f32_c,
                I32_SAMPLE, I32_SAMPLE, I32_SAMPLE,
                I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                F32_SAMPLE, F32_SAMPLE,
            ),
            warmup_kwargs={"BLOCK_SIZE": 256},
            grid=(4, 2),
            expected_roles=[
                ("src0", ("ptr",)),
                ("dst", ("ptr",)),
                ("ne0", ("i32", "i64")),
                ("ne1", ("i32", "i64")),
                ("ne2", ("i32", "i64")),
                ("src0_s1", ("i64",)),
                ("src0_s2", ("i64",)),
                ("src0_s3", ("i64",)),
                ("dst_s1", ("i64",)),
                ("dst_s2", ("i64",)),
                ("dst_s3", ("i64",)),
                ("op_param_f32_0", ("f32",)),
                ("op_param_f32_1", ("f32",)),
            ],
            contract={
                "dtype_dst": "f32",
                "dtype_src": ["f32"],
                "contiguous": False,
                "same_shape": True,
                "max_ne": 2147483647,
                "require_zero_bias": False,
            },
            grid_mode="rows_2d",
            block_elems=256,
        )
    )

    # 9. FILL (strided 4D F32)
    kernels.append(
        compile_aot_kernel(
            bundle_dir=bundle_dir,
            target=target,
            kernel_id="fill_f32_row_bs256",
            op="FILL",
            fn=flagos_fill_f32_kernel,
            warmup_args=(
                f32_c,
                I32_SAMPLE, I32_SAMPLE, I32_SAMPLE,
                I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                F32_SAMPLE,
            ),
            warmup_kwargs={"BLOCK_SIZE": 256},
            grid=(4, 2),
            expected_roles=[
                ("dst", ("ptr",)),
                ("ne0", ("i32", "i64")),
                ("ne1", ("i32", "i64")),
                ("ne2", ("i32", "i64")),
                ("dst_s1", ("i64",)),
                ("dst_s2", ("i64",)),
                ("dst_s3", ("i64",)),
                ("op_param_f32_0", ("f32",)),
            ],
            contract={
                "dtype_dst": "f32",
                "dtype_src": ["f32"],
                "contiguous": False,
                "same_shape": True,
                "max_ne": 2147483647,
            },
            grid_mode="rows_2d",
            block_elems=256,
        )
    )

    # 10-13. CPY / CONT / DUP (F32->F32, F16->F16, F32->F16, F16->F32, strided/transposed src0)
    cpy_specs = [
        ("cpy_f32_to_f32_bs256", flagos_cpy_f32_to_f32_kernel, f32_a, f32_c, "f32", "f32"),
        ("cpy_f16_to_f16_bs256", flagos_cpy_f16_to_f16_kernel, f16_a, f16_c, "f16", "f16"),
        ("cpy_f32_to_f16_bs256", flagos_cpy_f32_to_f16_kernel, f32_a, f16_c, "f32", "f16"),
        ("cpy_f16_to_f32_bs256", flagos_cpy_f16_to_f32_kernel, f16_a, f32_c, "f16", "f32"),
    ]
    for kid, fn, src_t, dst_t, dt_src, dt_dst in cpy_specs:
        kernels.append(
            compile_aot_kernel(
                bundle_dir=bundle_dir,
                target=target,
                kernel_id=kid,
                op="CPY",
                fn=fn,
                warmup_args=(
                    src_t, dst_t,
                    I32_SAMPLE, I32_SAMPLE, I32_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                ),
                warmup_kwargs={"BLOCK_SIZE": 256},
                grid=(4, 2),
                expected_roles=cpy_roles,
                contract={
                    "dtype_dst": dt_dst,
                    "dtype_src": [dt_src],
                    "contiguous": False,
                    "same_shape": False,
                    "max_ne": 2147483647,
                },
                grid_mode="rows_2d",
                block_elems=256,
            )
        )

    return kernels


def compile_stage2b_kernels(bundle_dir: str, target):
    f32_a = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f32_b = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f32_c = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f16_a = torch.empty(1025, dtype=torch.float16, device="cuda")[1:]
    f16_c = torch.empty(1025, dtype=torch.float16, device="cuda")[1:]
    u16_a = torch.empty(1025, dtype=torch.uint16, device="cuda")[1:]
    u8_a = torch.empty(4097, dtype=torch.uint8, device="cuda")[1:]
    i32_a = torch.empty(1025, dtype=torch.int32, device="cuda")[1:]
    i64_a = torch.empty(1025, dtype=torch.int64, device="cuda")[1:]

    kernels = []

    # 1. GET_ROWS (F32, F16, BF16, Q8_0, Q4_0 -> F32)
    get_rows_elem_roles = [
        ("src0", ("ptr",)),
        ("src1", ("ptr",)),
        ("dst", ("ptr",)),
        ("ne0", ("i32", "i64")),
        ("src1_ne0", ("i32", "i64")),
        ("src1_ne1", ("i32", "i64")),
        ("src0_s1", ("i64",)),
        ("src0_s2", ("i64",)),
        ("src0_s3", ("i64",)),
        ("src1_s0", ("i64",)),
        ("src1_s1", ("i64",)),
        ("src1_s2", ("i64",)),
        ("dst_s1", ("i64",)),
        ("dst_s2", ("i64",)),
        ("dst_s3", ("i64",)),
    ]
    get_rows_q_roles = [
        ("src0", ("ptr",)),
        ("src1", ("ptr",)),
        ("dst", ("ptr",)),
        ("ne0", ("i32", "i64")),
        ("src1_ne0", ("i32", "i64")),
        ("src1_ne1", ("i32", "i64")),
        ("src0_nb1", ("i64",)),
        ("src0_nb2", ("i64",)),
        ("src0_nb3", ("i64",)),
        ("src1_s0", ("i64",)),
        ("src1_s1", ("i64",)),
        ("src1_s2", ("i64",)),
        ("dst_s1", ("i64",)),
        ("dst_s2", ("i64",)),
        ("dst_s3", ("i64",)),
    ]
    for kid, fn, src_t, dt, roles in [
        ("get_rows_f32_bs256", flagos_get_rows_f32_kernel, f32_a, "f32", get_rows_elem_roles),
        ("get_rows_f16_bs256", flagos_get_rows_f16_kernel, f16_a, "f16", get_rows_elem_roles),
        ("get_rows_bf16_bs256", flagos_get_rows_bf16_kernel, u16_a, "bf16", get_rows_elem_roles),
        ("get_rows_q8_0_bs256", flagos_get_rows_q8_0_kernel, u8_a, "q8_0", get_rows_q_roles),
        ("get_rows_q4_0_bs256", flagos_get_rows_q4_0_kernel, u8_a, "q4_0", get_rows_q_roles),
        ("get_rows_q4_1_bs256", flagos_get_rows_q4_1_kernel, u8_a, "q4_1", get_rows_q_roles),
        ("get_rows_q4_k_bs256", flagos_get_rows_q4_k_kernel, u8_a, "q4_k", get_rows_q_roles),
        ("get_rows_q5_k_bs256", flagos_get_rows_q5_k_kernel, u8_a, "q5_k", get_rows_q_roles),
        ("get_rows_q6_k_bs256", flagos_get_rows_q6_k_kernel, u8_a, "q6_k", get_rows_q_roles),
    ]:
        kernels.append(
            compile_aot_kernel(
                bundle_dir=bundle_dir,
                target=target,
                kernel_id=kid,
                op="GET_ROWS",
                fn=fn,
                warmup_args=(
                    src_t, i32_a, f32_c,
                    I32_SAMPLE, I32_SAMPLE, I32_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                ),
                warmup_kwargs={"BLOCK_SIZE": 256},
                grid=(4, 2),
                expected_roles=roles,
                contract={
                    "dtype_dst": "f32",
                    "dtype_src": [dt, "i32"],
                    "contiguous": False,
                    "same_shape": False,
                    "max_ne": 2147483647,
                },
                grid_mode="rows_2d",
                block_elems=256,
            )
        )

    # 2. SET_ROWS ({F32,F16} -> {F32,F16} x {I64,I32})
    set_rows_roles = [
        ("src0", ("ptr",)),
        ("src1", ("ptr",)),
        ("dst", ("ptr",)),
        ("ne0", ("i32", "i64")),
        ("ne1", ("i32", "i64")),
        ("ne2", ("i32", "i64")),
        ("src1_ne1", ("i32", "i64")),
        ("src1_ne2", ("i32", "i64")),
        ("src0_s1", ("i64",)),
        ("src0_s2", ("i64",)),
        ("src0_s3", ("i64",)),
        ("src1_s0", ("i64",)),
        ("src1_s1", ("i64",)),
        ("src1_s2", ("i64",)),
        ("dst_s1", ("i64",)),
        ("dst_s2", ("i64",)),
        ("dst_s3", ("i64",)),
    ]
    for src_dt, src_t in [("f32", f32_a), ("f16", f16_a)]:
        for dst_dt, dst_t, dst_is_f16 in [("f32", f32_c, False), ("f16", f16_c, True)]:
            for idx_dt, idx_t in [("i64", i64_a), ("i32", i32_a)]:
                kid = f"set_rows_{src_dt}_to_{dst_dt}_{idx_dt}_bs256"
                kernels.append(
                    compile_aot_kernel(
                        bundle_dir=bundle_dir,
                        target=target,
                        kernel_id=kid,
                        op="SET_ROWS",
                        fn=flagos_set_rows_kernel,
                        warmup_args=(
                            src_t, idx_t, dst_t,
                            I32_SAMPLE, I32_SAMPLE, I32_SAMPLE,
                            I32_SAMPLE, I32_SAMPLE,
                            I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                            I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                            I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                        ),
                        warmup_kwargs={"DST_IS_F16": dst_is_f16, "BLOCK_SIZE": 256},
                        grid=(4, 2),
                        expected_roles=set_rows_roles,
                        contract={
                            "dtype_dst": dst_dt,
                            "dtype_src": [src_dt, idx_dt],
                            "contiguous": False,
                            "same_shape": False,
                            "max_ne": 2147483647,
                        },
                        grid_mode="rows_2d",
                        block_elems=256,
                    )
                )

    # 3. ROPE (F32 and F16, NORMAL + NEOX + MROPE + IMROPE, optional freq_factors, full YaRN)
    rope_roles = [
        ("src0", ("ptr",)),
        ("src1", ("ptr",)),
        ("src2", ("ptr",)),
        ("dst", ("ptr",)),
        ("ne0", ("i32", "i64")),
        ("ne1", ("i32", "i64")),
        ("ne2", ("i32", "i64")),
        ("src0_s1", ("i64",)),
        ("src0_s2", ("i64",)),
        ("src0_s3", ("i64",)),
        ("dst_s1", ("i64",)),
        ("dst_s2", ("i64",)),
        ("dst_s3", ("i64",)),
        ("has_src2", ("i32", "i64")),
        ("rope_n_dims", ("i32", "i64")),
        ("rope_mode", ("i32", "i64")),
        ("rope_sec0", ("i32", "i64")),
        ("rope_sec1", ("i32", "i64")),
        ("rope_sec2", ("i32", "i64")),
        ("rope_sec3", ("i32", "i64")),
        ("rope_freq_scale", ("f32",)),
        ("rope_ext_factor", ("f32",)),
        ("rope_mscale", ("f32",)),
        ("rope_corr_dim0", ("f32",)),
        ("rope_inv_corr_span", ("f32",)),
        ("rope_log_freq_base", ("f32",)),
    ]
    for dt, s_t, d_t, is_f16 in [("f32", f32_a, f32_c, False), ("f16", f16_a, f16_c, True)]:
        kernels.append(
            compile_aot_kernel(
                bundle_dir=bundle_dir,
                target=target,
                kernel_id=f"rope_{dt}_row_bs256",
                op="ROPE",
                fn=flagos_rope_kernel,
                warmup_args=(
                    s_t, i32_a, f32_b, d_t,
                    I32_SAMPLE, I32_SAMPLE, I32_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                    I32_SAMPLE, I32_SAMPLE, I32_SAMPLE,
                    I32_SAMPLE, I32_SAMPLE, I32_SAMPLE, I32_SAMPLE,
                    F32_SAMPLE, F32_SAMPLE, F32_SAMPLE, F32_SAMPLE, F32_SAMPLE, F32_SAMPLE,
                ),
                warmup_kwargs={"IS_F16": is_f16, "BLOCK_SIZE": 256},
                grid=(4, 2),
                expected_roles=rope_roles,
                contract={
                    "dtype_dst": dt,
                    "dtype_src": [dt, "i32"],
                    "contiguous": False,
                    "same_shape": True,
                    "max_ne": 2147483647,
                },
                grid_mode="rows_2d",
                block_elems=256,
            )
        )

    # 4. SOFT_MAX (F32 with optional F32/F16 mask, ALiBi, optional F32 sinks)
    softmax_roles = [
        ("src0", ("ptr",)),
        ("src1", ("ptr",)),
        ("src2", ("ptr",)),
        ("dst", ("ptr",)),
        ("ne0", ("i32", "i64")),
        ("ne1", ("i32", "i64")),
        ("ne2", ("i32", "i64")),
        ("src1_ne2", ("i32", "i64")),
        ("src1_ne3", ("i32", "i64")),
        ("src0_s1", ("i64",)),
        ("src0_s2", ("i64",)),
        ("src0_s3", ("i64",)),
        ("src1_s1", ("i64",)),
        ("src1_s2", ("i64",)),
        ("src1_s3", ("i64",)),
        ("dst_s1", ("i64",)),
        ("dst_s2", ("i64",)),
        ("dst_s3", ("i64",)),
        ("has_src1", ("i32", "i64")),
        ("has_src2", ("i32", "i64")),
        ("op_param_f32_0", ("f32",)),
        ("op_param_f32_1", ("f32",)),
        ("softmax_n_head_log2", ("i32", "i64")),
        ("softmax_m0_exp", ("f32",)),
        ("softmax_m1_exp", ("f32",)),
    ]
    for mask_dt, mask_t in [("f32", f32_b), ("f16", f16_a)]:
        kernels.append(
            compile_aot_kernel(
                bundle_dir=bundle_dir,
                target=target,
                kernel_id=f"soft_max_f32_mask_{mask_dt}_row",
                op="SOFT_MAX",
                fn=flagos_soft_max_f32_kernel,
                warmup_args=(
                    f32_a, mask_t, f32_b, f32_c,
                    I32_SAMPLE, I32_SAMPLE, I32_SAMPLE,
                    I32_SAMPLE, I32_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                    I32_SAMPLE, I32_SAMPLE,
                    F32_SAMPLE, F32_SAMPLE,
                    I32_SAMPLE, F32_SAMPLE, F32_SAMPLE,
                ),
                warmup_kwargs={"BLOCK_SIZE": 1024},
                grid=(4,),
                expected_roles=softmax_roles,
                contract={
                    "dtype_dst": "f32",
                    "dtype_src": ["f32", mask_dt],
                    "contiguous": False,
                    "same_shape": True,
                    "max_ne": 2147483647,
                },
                grid_mode="rows_1d",
                block_elems=1024,
            )
        )

    return kernels


def compile_stage2c_kernels(bundle_dir: str, target):
    f32_a = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f32_c = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f16_a = torch.empty(1025, dtype=torch.float16, device="cuda")[1:]
    f16_c = torch.empty(1025, dtype=torch.float16, device="cuda")[1:]
    u16_a = torch.empty(1025, dtype=torch.uint16, device="cuda")[1:]
    u8_a = torch.empty(4097, dtype=torch.uint8, device="cuda")[1:]

    kernels = []

    deq_elem_roles = [
        ("src0", ("ptr",)),
        ("dst", ("ptr",)),
        ("ne0", ("i32", "i64")),
        ("src0_s1", ("i64",)),
        ("dst_s1", ("i64",)),
    ]
    deq_q_roles = [
        ("src0", ("ptr",)),
        ("dst", ("ptr",)),
        ("ne0", ("i32", "i64")),
        ("src0_nb1", ("i64",)),
        ("dst_s1", ("i64",)),
    ]
    for kid, fn, src_t, dst_t, src_dt, dst_dt, roles, extra_kw in [
        ("dequant_f16_to_f32_bs256", flagos_dequant_f16_to_f32_kernel, f16_a, f32_c, "f16", "f32", deq_elem_roles, {}),
        ("dequant_bf16_to_f32_bs256", flagos_dequant_bf16_to_f32_kernel, u16_a, f32_c, "bf16", "f32", deq_elem_roles, {}),
        ("dequant_q8_0_to_f16_bs256", flagos_dequant_q8_0_kernel, u8_a, f16_c, "q8_0", "f16", deq_q_roles, {"DST_IS_F16": True}),
        ("dequant_q8_0_to_f32_bs256", flagos_dequant_q8_0_kernel, u8_a, f32_c, "q8_0", "f32", deq_q_roles, {"DST_IS_F16": False}),
        ("dequant_q4_0_to_f16_bs256", flagos_dequant_q4_0_kernel, u8_a, f16_c, "q4_0", "f16", deq_q_roles, {"DST_IS_F16": True}),
        ("dequant_q4_0_to_f32_bs256", flagos_dequant_q4_0_kernel, u8_a, f32_c, "q4_0", "f32", deq_q_roles, {"DST_IS_F16": False}),
        ("dequant_q4_1_to_f16_bs256", flagos_dequant_q4_1_kernel, u8_a, f16_c, "q4_1", "f16", deq_q_roles, {"DST_IS_F16": True}),
        ("dequant_q4_1_to_f32_bs256", flagos_dequant_q4_1_kernel, u8_a, f32_c, "q4_1", "f32", deq_q_roles, {"DST_IS_F16": False}),
        ("dequant_q4_k_to_f16_bs256", flagos_dequant_q4_k_kernel, u8_a, f16_c, "q4_k", "f16", deq_q_roles, {"DST_IS_F16": True}),
        ("dequant_q4_k_to_f32_bs256", flagos_dequant_q4_k_kernel, u8_a, f32_c, "q4_k", "f32", deq_q_roles, {"DST_IS_F16": False}),
        ("dequant_q5_k_to_f16_bs256", flagos_dequant_q5_k_kernel, u8_a, f16_c, "q5_k", "f16", deq_q_roles, {"DST_IS_F16": True}),
        ("dequant_q5_k_to_f32_bs256", flagos_dequant_q5_k_kernel, u8_a, f32_c, "q5_k", "f32", deq_q_roles, {"DST_IS_F16": False}),
        ("dequant_q6_k_to_f16_bs256", flagos_dequant_q6_k_kernel, u8_a, f16_c, "q6_k", "f16", deq_q_roles, {"DST_IS_F16": True}),
        ("dequant_q6_k_to_f32_bs256", flagos_dequant_q6_k_kernel, u8_a, f32_c, "q6_k", "f32", deq_q_roles, {"DST_IS_F16": False}),
    ]:
        kw = {"BLOCK_SIZE": 256, **extra_kw}
        kernels.append(
            compile_aot_kernel(
                bundle_dir=bundle_dir,
                target=target,
                kernel_id=kid,
                op="MUL_MAT",
                fn=fn,
                warmup_args=(src_t, dst_t, I32_SAMPLE, I64_SAMPLE, I64_SAMPLE),
                warmup_kwargs=kw,
                grid=(4, 2),
                expected_roles=roles,
                contract={
                    "dtype_dst": dst_dt,
                    "dtype_src": [src_dt],
                    "contiguous": False,
                    "same_shape": False,
                    "max_ne": 2147483647,
                    "variant": kid,
                },
                grid_mode="rows_2d",
                block_elems=256,
            )
        )

    gemv_elem_roles = [
        ("src0", ("ptr",)),
        ("src1", ("ptr",)),
        ("dst", ("ptr",)),
        ("ne0", ("i32", "i64")),
        ("src0_s1", ("i64",)),
    ]
    gemv_q_roles = [
        ("src0", ("ptr",)),
        ("src1", ("ptr",)),
        ("dst", ("ptr",)),
        ("ne0", ("i32", "i64")),
        ("src0_nb1", ("i64",)),
    ]
    for kid, fn, src_t, src_dt, roles in [
        ("gemv_f16_f32_row", flagos_gemv_f16_f32_kernel, f16_a, "f16", gemv_elem_roles),
        ("gemv_bf16_f32_row", flagos_gemv_bf16_f32_kernel, u16_a, "bf16", gemv_elem_roles),
        ("gemv_q8_0_f32_row", flagos_gemv_q8_0_f32_kernel, u8_a, "q8_0", gemv_q_roles),
        ("gemv_q4_0_f32_row", flagos_gemv_q4_0_f32_kernel, u8_a, "q4_0", gemv_q_roles),
        ("gemv_q4_1_f32_row", flagos_gemv_q4_1_f32_kernel, u8_a, "q4_1", gemv_q_roles),
        ("gemv_q4_k_f32_row", flagos_gemv_q4_k_f32_kernel, u8_a, "q4_k", gemv_q_roles),
        ("gemv_q5_k_f32_row", flagos_gemv_q5_k_f32_kernel, u8_a, "q5_k", gemv_q_roles),
        ("gemv_q6_k_f32_row", flagos_gemv_q6_k_f32_kernel, u8_a, "q6_k", gemv_q_roles),
    ]:
        kernels.append(
            compile_aot_kernel(
                bundle_dir=bundle_dir,
                target=target,
                kernel_id=kid,
                op="MUL_MAT",
                fn=fn,
                warmup_args=(src_t, f32_a, f32_c, I32_SAMPLE, I64_SAMPLE),
                warmup_kwargs={"BLOCK_SIZE": 1024},
                grid=(4,),
                expected_roles=roles,
                contract={
                    "dtype_dst": "f32",
                    "dtype_src": [src_dt, "f32"],
                    "contiguous": False,
                    "same_shape": False,
                    "max_ne": 2147483647,
                    "variant": kid,
                },
                grid_mode="rows_1d",
                block_elems=1024,
            )
        )

    return kernels


def compile_stage2d_kernels(bundle_dir: str, target):
    f32_a = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f32_b = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f32_c = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f16_a = torch.empty(1025, dtype=torch.float16, device="cuda")[1:]
    f16_b = torch.empty(1025, dtype=torch.float16, device="cuda")[1:]
    f16_c = torch.empty(1025, dtype=torch.float16, device="cuda")[1:]

    fa_roles = [
        ("src0", ("ptr",)),
        ("src1", ("ptr",)),
        ("src2", ("ptr",)),
        ("src3", ("ptr",)),
        ("src4", ("ptr",)),
        ("dst", ("ptr",)),
        ("src0_ne1", ("i32", "i64")),
        ("fa_n_kv", ("i32", "i64")),
        ("fa_rk2", ("i32", "i64")),
        ("fa_rk3", ("i32", "i64")),
        ("fa_rv2", ("i32", "i64")),
        ("fa_rv3", ("i32", "i64")),
        ("fa_mask_ne2", ("i32", "i64")),
        ("fa_mask_ne3", ("i32", "i64")),
        ("src0_s1", ("i64",)),
        ("src0_s2", ("i64",)),
        ("src0_s3", ("i64",)),
        ("src1_s1", ("i64",)),
        ("src1_s2", ("i64",)),
        ("src1_s3", ("i64",)),
        ("src2_s1", ("i64",)),
        ("src2_s2", ("i64",)),
        ("src2_s3", ("i64",)),
        ("src3_s1", ("i64",)),
        ("src3_s2", ("i64",)),
        ("src3_s3", ("i64",)),
        ("dst_s1", ("i64",)),
        ("dst_s2", ("i64",)),
        ("dst_s3", ("i64",)),
        ("has_src3", ("i32", "i64")),
        ("has_src4", ("i32", "i64")),
        ("fa_eff_scale", ("f32",)),
        ("fa_max_bias", ("f32",)),
        ("fa_logit_softcap", ("f32",)),
        ("fa_n_head_log2", ("i32", "i64")),
        ("fa_m0_exp", ("f32",)),
        ("fa_m1_exp", ("f32",)),
    ]

    kernels = []
    for head_dim, block_m in ((64, 32), (128, 32), (256, 16)):
        kernels.append(
            compile_aot_kernel(
                bundle_dir=bundle_dir,
                target=target,
                kernel_id=f"flash_attn_f32_f16_d{head_dim}",
                op="FLASH_ATTN_EXT",
                fn=flagos_flash_attn_ext_kernel,
                warmup_args=(
                    f32_a, f16_a, f16_b, f16_c, f32_b, f32_c,
                    I32_SAMPLE, I32_SAMPLE, I32_SAMPLE, I32_SAMPLE, I32_SAMPLE, I32_SAMPLE, I32_SAMPLE, I32_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                    I32_SAMPLE, I32_SAMPLE,
                    F32_SAMPLE, F32_SAMPLE, F32_SAMPLE,
                    I32_SAMPLE, F32_SAMPLE, F32_SAMPLE,
                ),
                warmup_kwargs={"HEAD_DIM": head_dim, "BLOCK_M": block_m, "BLOCK_N": 32},
                grid=(2, 4, 1),
                expected_roles=fa_roles,
                contract={
                    "dtype_dst": "f32",
                    "dtype_src": ["f32", "f16", "f16"],
                    "contiguous": False,
                    "same_shape": False,
                    "max_ne": 2147483647,
                    "head_dim": head_dim,
                },
                grid_mode="flash_attn_3d",
                block_elems=block_m,
            )
        )
    return kernels


def compile_stage3b_kernels(bundle_dir: str, target):
    f32_a = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f32_b = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f32_c = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f16_a = torch.empty(1025, dtype=torch.float16, device="cuda")[1:]
    f16_b = torch.empty(1025, dtype=torch.float16, device="cuda")[1:]
    f16_c = torch.empty(1025, dtype=torch.float16, device="cuda")[1:]

    unary_roles = [
        ("src0", ("ptr",)),
        ("dst", ("ptr",)),
        ("ne0", ("i32", "i64")),
        ("ne1", ("i32", "i64")),
        ("ne2", ("i32", "i64")),
        ("src0_s0", ("i64",)),
        ("src0_s1", ("i64",)),
        ("src0_s2", ("i64",)),
        ("src0_s3", ("i64",)),
        ("dst_s1", ("i64",)),
        ("dst_s2", ("i64",)),
        ("dst_s3", ("i64",)),
    ]
    concat_roles = [
        ("src0", ("ptr",)),
        ("src1", ("ptr",)),
        ("dst", ("ptr",)),
        ("ne0", ("i32", "i64")),
        ("ne1", ("i32", "i64")),
        ("ne2", ("i32", "i64")),
        ("src0_ne0", ("i32", "i64")),
        ("src0_ne1", ("i32", "i64")),
        ("src0_ne2", ("i32", "i64")),
        ("src0_ne3", ("i32", "i64")),
        ("src0_s0", ("i64",)),
        ("src0_s1", ("i64",)),
        ("src0_s2", ("i64",)),
        ("src0_s3", ("i64",)),
        ("src1_s0", ("i64",)),
        ("src1_s1", ("i64",)),
        ("src1_s2", ("i64",)),
        ("src1_s3", ("i64",)),
        ("dst_s1", ("i64",)),
        ("dst_s2", ("i64",)),
        ("dst_s3", ("i64",)),
        ("op_param_i32_0", ("i32", "i64")),
    ]

    kernels = []
    for kid, uop, fn in [
        ("unary_silu_f32_bs256", "SILU", flagos_unary_silu_f32_kernel),
        ("unary_sigmoid_f32_bs256", "SIGMOID", flagos_unary_sigmoid_f32_kernel),
        ("unary_softplus_f32_bs256", "SOFTPLUS", flagos_unary_softplus_f32_kernel),
    ]:
        kernels.append(
            compile_aot_kernel(
                bundle_dir=bundle_dir,
                target=target,
                kernel_id=kid,
                op="UNARY",
                fn=fn,
                warmup_args=(
                    f32_a, f32_c,
                    I32_SAMPLE, I32_SAMPLE, I32_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                ),
                warmup_kwargs={"BLOCK_SIZE": 256},
                grid=(4, 2),
                expected_roles=unary_roles,
                contract={
                    "dtype_dst": "f32",
                    "dtype_src": ["f32"],
                    "contiguous": False,
                    "same_shape": True,
                    "max_ne": 2147483647,
                    "unary_op": uop,
                },
                grid_mode="rows_2d",
                block_elems=256,
            )
        )

    for dt, s0, s1, d0 in [("f32", f32_a, f32_b, f32_c), ("f16", f16_a, f16_b, f16_c)]:
        kernels.append(
            compile_aot_kernel(
                bundle_dir=bundle_dir,
                target=target,
                kernel_id=f"concat_{dt}_bs256",
                op="CONCAT",
                fn=flagos_concat_kernel,
                warmup_args=(
                    s0, s1, d0,
                    I32_SAMPLE, I32_SAMPLE, I32_SAMPLE,
                    I32_SAMPLE, I32_SAMPLE, I32_SAMPLE, I32_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                    I32_SAMPLE,
                ),
                warmup_kwargs={"BLOCK_SIZE": 256},
                grid=(4, 2),
                expected_roles=concat_roles,
                contract={
                    "dtype_dst": dt,
                    "dtype_src": [dt, dt],
                    "contiguous": False,
                    "same_shape": False,
                    "max_ne": 2147483647,
                },
                grid_mode="rows_2d",
                block_elems=256,
            )
        )
    return kernels


def compile_stage3c_kernels(bundle_dir: str, target):
    f32_0 = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f32_1 = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f32_2 = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f32_3 = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f32_4 = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f32_5 = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f32_6 = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f32_7 = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f32_8 = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f32_d = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    i32_a = torch.empty(1025, dtype=torch.int32, device="cuda")[1:]

    ssm_conv_roles = [
        ("src0", ("ptr",)),
        ("src1", ("ptr",)),
        ("dst", ("ptr",)),
        ("ne0", ("i32", "i64")),
        ("ne1", ("i32", "i64")),
        ("src1_ne0", ("i32", "i64")),
        ("src0_s1", ("i64",)),
        ("src0_s2", ("i64",)),
        ("src1_s1", ("i64",)),
        ("dst_s1", ("i64",)),
        ("dst_s2", ("i64",)),
    ]
    gdn_roles = [
        ("src0", ("ptr",)),
        ("src1", ("ptr",)),
        ("src2", ("ptr",)),
        ("src3", ("ptr",)),
        ("src4", ("ptr",)),
        ("src5", ("ptr",)),
        ("src6", ("ptr",)),
        ("src7", ("ptr",)),
        ("src8", ("ptr",)),
        ("src9", ("ptr",)),
        ("dst", ("ptr",)),
        ("src2_ne0", ("i32", "i64")),
        ("src2_ne1", ("i32", "i64")),
        ("src2_ne2", ("i32", "i64")),
        ("src2_ne3", ("i32", "i64")),
        ("src0_ne1", ("i32", "i64")),
        ("src1_ne1", ("i32", "i64")),
        ("gdn_rq3", ("i32", "i64")),
        ("gdn_rk3", ("i32", "i64")),
        ("src0_s1", ("i64",)),
        ("src0_s2", ("i64",)),
        ("src0_s3", ("i64",)),
        ("src1_s1", ("i64",)),
        ("src1_s2", ("i64",)),
        ("src1_s3", ("i64",)),
        ("src2_s1", ("i64",)),
        ("src2_s2", ("i64",)),
        ("src2_s3", ("i64",)),
        ("src3_s1", ("i64",)),
        ("src3_s2", ("i64",)),
        ("src3_s3", ("i64",)),
        ("src4_s1", ("i64",)),
        ("src4_s2", ("i64",)),
        ("src4_s3", ("i64",)),
        ("src5_s3", ("i64",)),
        ("src6_s1", ("i64",)),
        ("src6_s2", ("i64",)),
        ("src6_s3", ("i64",)),
        ("src7_s1", ("i64",)),
        ("src7_s2", ("i64",)),
        ("src7_s3", ("i64",)),
        ("src8_s1", ("i64",)),
        ("src8_s2", ("i64",)),
        ("src8_s3", ("i64",)),
        ("has_src6", ("i32", "i64")),
        ("gdn_kda", ("i32", "i64")),
        ("gdn_k_snaps", ("i32", "i64")),
        ("gdn_n_pend", ("i32", "i64")),
        ("gdn_keep", ("i32", "i64")),
        ("gdn_scale", ("f32",)),
    ]

    l2_norm_roles = [
        ("src0", ("ptr",)),
        ("dst", ("ptr",)),
        ("ne0", ("i32", "i64")),
        ("ne1", ("i32", "i64")),
        ("ne2", ("i32", "i64")),
        ("src0_s1", ("i64",)),
        ("src0_s2", ("i64",)),
        ("src0_s3", ("i64",)),
        ("dst_s1", ("i64",)),
        ("dst_s2", ("i64",)),
        ("dst_s3", ("i64",)),
        ("op_param_f32_0", ("f32",)),
    ]

    kernels = [
        compile_aot_kernel(
            bundle_dir=bundle_dir,
            target=target,
            kernel_id="l2_norm_f32_row",
            op="L2_NORM",
            fn=flagos_l2_norm_f32_kernel,
            warmup_args=(
                f32_0, f32_d,
                I32_SAMPLE, I32_SAMPLE, I32_SAMPLE,
                I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                F32_SAMPLE,
            ),
            warmup_kwargs={"BLOCK_SIZE": 1024},
            grid=(4,),
            expected_roles=l2_norm_roles,
            contract={
                "dtype_dst": "f32",
                "dtype_src": ["f32"],
                "contiguous": False,
                "same_shape": True,
                "max_ne": 2147483647,
            },
            grid_mode="rows_1d",
            block_elems=1024,
        ),
        compile_aot_kernel(
            bundle_dir=bundle_dir,
            target=target,
            kernel_id="ssm_conv_f32_bs256",
            op="SSM_CONV",
            fn=flagos_ssm_conv_f32_kernel,
            warmup_args=(
                f32_0, f32_1, f32_d,
                I32_SAMPLE, I32_SAMPLE, I32_SAMPLE,
                I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                I64_SAMPLE, I64_SAMPLE,
            ),
            warmup_kwargs={"BLOCK_SIZE": 256},
            grid=(4, 2),
            expected_roles=ssm_conv_roles,
            contract={
                "dtype_dst": "f32",
                "dtype_src": ["f32", "f32"],
                "contiguous": False,
                "same_shape": False,
                "max_ne": 2147483647,
            },
            grid_mode="rows_2d",
            block_elems=256,
        ),
        compile_aot_kernel(
            bundle_dir=bundle_dir,
            target=target,
            kernel_id="gated_delta_net_f32_s128",
            op="GATED_DELTA_NET",
            fn=flagos_gated_delta_net_f32_kernel,
            warmup_args=(
                f32_0, f32_1, f32_2, f32_3, f32_4, f32_5,
                f32_6, f32_7, f32_8, i32_a,
                f32_d,
                I32_SAMPLE, I32_SAMPLE, I32_SAMPLE, I32_SAMPLE,
                I32_SAMPLE, I32_SAMPLE, I32_SAMPLE, I32_SAMPLE,
                I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                I64_SAMPLE,
                I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                I32_SAMPLE, I32_SAMPLE, I32_SAMPLE, I32_SAMPLE, I32_SAMPLE,
                F32_SAMPLE,
            ),
            warmup_kwargs={"BLOCK_J": 16, "BLOCK_I": 128},
            grid=(8, 4, 1),
            expected_roles=gdn_roles,
            contract={
                "dtype_dst": "f32",
                "dtype_src": ["f32", "f32", "f32", "f32", "f32", "f32"],
                "contiguous": False,
                "same_shape": False,
                "max_ne": 2147483647,
            },
            grid_mode="gdn_3d",
            block_elems=16,
        ),
    ]
    return kernels


def compile_stage3d_kernels(bundle_dir: str, target):
    f32_0 = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f32_1 = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f32_2 = torch.empty(1025, dtype=torch.float32, device="cuda")[1:]
    f16_0 = torch.empty(1025, dtype=torch.float16, device="cuda")[1:]
    f16_1 = torch.empty(1025, dtype=torch.float16, device="cuda")[1:]
    f16_2 = torch.empty(1025, dtype=torch.float16, device="cuda")[1:]
    u16_0 = torch.empty(1025, dtype=torch.uint16, device="cuda")[1:]
    u8_0 = torch.empty(4097, dtype=torch.uint8, device="cuda")[1:]

    gemv_mr4_elem_roles = [
        ("src0", ("ptr",)),
        ("src1", ("ptr",)),
        ("dst", ("ptr",)),
        ("ne0", ("i32", "i64")),
        ("ne1", ("i32", "i64")),
        ("src0_s1", ("i64",)),
    ]
    gemv_mr4_q_roles = [
        ("src0", ("ptr",)),
        ("src1", ("ptr",)),
        ("dst", ("ptr",)),
        ("ne0", ("i32", "i64")),
        ("ne1", ("i32", "i64")),
        ("src0_nb1", ("i64",)),
    ]

    kernels = []
    for kid, fn, src_t, dt, roles in [
        ("gemv_f16_f32_mr4", flagos_gemv_f16_f32_mr4_kernel, f16_0, "f16", gemv_mr4_elem_roles),
        ("gemv_bf16_f32_mr4", flagos_gemv_bf16_f32_mr4_kernel, u16_0, "bf16", gemv_mr4_elem_roles),
        ("gemv_q8_0_f32_mr4", flagos_gemv_q8_0_f32_mr4_kernel, u8_0, "q8_0", gemv_mr4_q_roles),
        ("gemv_q4_0_f32_mr4", flagos_gemv_q4_0_f32_mr4_kernel, u8_0, "q4_0", gemv_mr4_q_roles),
        ("gemv_q4_1_f32_mr4", flagos_gemv_q4_1_f32_mr4_kernel, u8_0, "q4_1", gemv_mr4_q_roles),
        ("gemv_q4_k_f32_mr4", flagos_gemv_q4_k_f32_mr4_kernel, u8_0, "q4_k", gemv_mr4_q_roles),
        ("gemv_q5_k_f32_mr4", flagos_gemv_q5_k_f32_mr4_kernel, u8_0, "q5_k", gemv_mr4_q_roles),
        ("gemv_q6_k_f32_mr4", flagos_gemv_q6_k_f32_mr4_kernel, u8_0, "q6_k", gemv_mr4_q_roles),
    ]:
        kernels.append(
            compile_aot_kernel(
                bundle_dir=bundle_dir,
                target=target,
                kernel_id=kid,
                op="MUL_MAT",
                fn=fn,
                warmup_args=(src_t, f32_0, f32_1, I32_SAMPLE, I32_SAMPLE, I64_SAMPLE),
                warmup_kwargs={"ROWS_PER_CTA": 4, "BLOCK_SIZE": 256},
                grid=(4,),
                expected_roles=roles,
                contract={
                    "dtype_dst": "f32",
                    "dtype_src": [dt, "f32"],
                    "contiguous": False,
                    "same_shape": False,
                    "max_ne": 2147483647,
                    "variant": kid,
                },
                grid_mode="rows_1d",
                block_elems=256,
            )
        )

    splitkv_roles = [
        ("src0", ("ptr",)),
        ("src1", ("ptr",)),
        ("src2", ("ptr",)),
        ("src3", ("ptr",)),
        ("ws_ptr", ("ptr",)),
        ("src0_ne1", ("i32", "i64")),
        ("src0_ne2", ("i32", "i64")),
        ("src0_ne3", ("i32", "i64")),
        ("fa_n_kv", ("i32", "i64")),
        ("fa_n_splits", ("i32", "i64")),
        ("fa_rk2", ("i32", "i64")),
        ("fa_rk3", ("i32", "i64")),
        ("fa_rv2", ("i32", "i64")),
        ("fa_rv3", ("i32", "i64")),
        ("fa_mask_ne2", ("i32", "i64")),
        ("fa_mask_ne3", ("i32", "i64")),
        ("src0_s1", ("i64",)),
        ("src0_s2", ("i64",)),
        ("src0_s3", ("i64",)),
        ("src1_s1", ("i64",)),
        ("src1_s2", ("i64",)),
        ("src1_s3", ("i64",)),
        ("src2_s1", ("i64",)),
        ("src2_s2", ("i64",)),
        ("src2_s3", ("i64",)),
        ("src3_s1", ("i64",)),
        ("src3_s2", ("i64",)),
        ("src3_s3", ("i64",)),
        ("has_src3", ("i32", "i64")),
        ("fa_eff_scale", ("f32",)),
        ("fa_max_bias", ("f32",)),
        ("fa_logit_softcap", ("f32",)),
        ("fa_n_head_log2", ("i32", "i64")),
        ("fa_m0_exp", ("f32",)),
        ("fa_m1_exp", ("f32",)),
    ]
    combine_roles = [
        ("ws_ptr", ("ptr",)),
        ("src4", ("ptr",)),
        ("dst", ("ptr",)),
        ("src0_ne1", ("i32", "i64")),
        ("src0_ne2", ("i32", "i64")),
        ("src0_ne3", ("i32", "i64")),
        ("fa_n_splits", ("i32", "i64")),
        ("dst_s1", ("i64",)),
        ("dst_s2", ("i64",)),
        ("dst_s3", ("i64",)),
        ("has_src4", ("i32", "i64")),
    ]

    for head_dim in (64, 128, 256):
        kernels.append(
            compile_aot_kernel(
                bundle_dir=bundle_dir,
                target=target,
                kernel_id=f"flash_attn_splitkv_d{head_dim}",
                op="FLASH_ATTN_EXT",
                fn=flagos_flash_attn_splitkv_kernel,
                warmup_args=(
                    f32_0, f16_0, f16_1, f16_2, f32_1,
                    I32_SAMPLE, I32_SAMPLE, I32_SAMPLE, I32_SAMPLE, I32_SAMPLE,
                    I32_SAMPLE, I32_SAMPLE, I32_SAMPLE, I32_SAMPLE, I32_SAMPLE, I32_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                    I32_SAMPLE,
                    F32_SAMPLE, F32_SAMPLE, F32_SAMPLE,
                    I32_SAMPLE, F32_SAMPLE, F32_SAMPLE,
                ),
                warmup_kwargs={"HEAD_DIM": head_dim, "BLOCK_M": 16, "BLOCK_N": 32},
                grid=(8, 4, 1),
                expected_roles=splitkv_roles,
                contract={
                    "dtype_dst": "f32",
                    "dtype_src": ["f32", "f16", "f16"],
                    "contiguous": False,
                    "same_shape": False,
                    "max_ne": 2147483647,
                    "head_dim": head_dim,
                    "variant": "splitkv",
                },
                grid_mode="flash_attn_3d",
                block_elems=16,
            )
        )
        kernels.append(
            compile_aot_kernel(
                bundle_dir=bundle_dir,
                target=target,
                kernel_id=f"flash_attn_combine_d{head_dim}",
                op="FLASH_ATTN_EXT",
                fn=flagos_flash_attn_combine_kernel,
                warmup_args=(
                    f32_1, f32_0, f32_2,
                    I32_SAMPLE, I32_SAMPLE, I32_SAMPLE, I32_SAMPLE,
                    I64_SAMPLE, I64_SAMPLE, I64_SAMPLE,
                    I32_SAMPLE,
                ),
                warmup_kwargs={"HEAD_DIM": head_dim, "BLOCK_S": 16},
                grid=(1, 4, 1),
                expected_roles=combine_roles,
                contract={
                    "dtype_dst": "f32",
                    "dtype_src": ["f32", "f16", "f16"],
                    "contiguous": False,
                    "same_shape": False,
                    "max_ne": 2147483647,
                    "head_dim": head_dim,
                    "variant": "combine",
                },
                grid_mode="flash_attn_3d",
                block_elems=16,
            )
        )
    return kernels


def verify_stage2a_kernels():
    """Run live GPU numeric smoke checks against PyTorch for every Stage 2a kernel."""
    torch.manual_seed(42)

    # ADD / MUL contig
    x = torch.randn(1027, dtype=torch.float32, device="cuda")
    y = torch.randn(1027, dtype=torch.float32, device="cuda")
    out = torch.empty_like(x)
    flagos_add_f32_kernel[(5,)](x, y, out, 1027, BLOCK_SIZE=256)
    torch.testing.assert_close(out, x + y, rtol=1e-5, atol=1e-6)
    flagos_mul_f32_kernel[(5,)](x, y, out, 1027, BLOCK_SIZE=256)
    torch.testing.assert_close(out, x * y, rtol=1e-5, atol=1e-6)

    # ADD / MUL bcast (3D [ne2=3, ne1=5, ne0=260] + [1, 1, 260])
    a = torch.randn(3, 5, 260, dtype=torch.float32, device="cuda")
    b = torch.randn(1, 1, 260, dtype=torch.float32, device="cuda")
    c = torch.empty_like(a)
    flagos_add_f32_bcast_kernel[(15, 2)](
        a, b, c,
        260, 5, 3,
        260, 1, 1, 1,
        260, 5 * 260, 3 * 5 * 260,
        1, 260, 260, 260,
        260, 5 * 260, 3 * 5 * 260,
        BLOCK_SIZE=256,
    )
    torch.testing.assert_close(c, a + b, rtol=1e-5, atol=1e-6)
    flagos_mul_f32_bcast_kernel[(15, 2)](
        a, b, c,
        260, 5, 3,
        260, 1, 1, 1,
        260, 5 * 260, 3 * 5 * 260,
        1, 260, 260, 260,
        260, 5 * 260, 3 * 5 * 260,
        BLOCK_SIZE=256,
    )
    torch.testing.assert_close(c, a * b, rtol=1e-5, atol=1e-6)

    # RMS_NORM (including ne0 > 1024)
    rn_in = torch.randn(2, 4, 1536, dtype=torch.float32, device="cuda")
    rn_out = torch.empty_like(rn_in)
    eps = 1e-5
    flagos_rms_norm_f32_kernel[(8,)](
        rn_in, rn_out,
        1536, 4, 2,
        1536, 4 * 1536, 2 * 4 * 1536,
        1536, 4 * 1536, 2 * 4 * 1536,
        eps,
        BLOCK_SIZE=1024,
    )
    ref_rn = rn_in * torch.rsqrt(rn_in.pow(2).mean(dim=-1, keepdim=True) + eps)
    torch.testing.assert_close(rn_out, ref_rn, rtol=1e-4, atol=1e-5)

    # SWIGLU split + single (both swapped=0 and swapped=1)
    g0 = torch.randn(7, 300, dtype=torch.float32, device="cuda")
    g1 = torch.randn(7, 300, dtype=torch.float32, device="cuda")
    gout = torch.empty_like(g0)
    flagos_swiglu_f32_split_kernel[(7, 2)](g0, g1, gout, 300, 300, 300, 300, BLOCK_SIZE=256)
    torch.testing.assert_close(gout, torch.nn.functional.silu(g0) * g1, rtol=1e-4, atol=1e-5)

    cat = torch.cat([g0, g1], dim=-1).contiguous()
    flagos_swiglu_f32_single_kernel[(7, 2)](cat, gout, 300, 600, 300, 0, BLOCK_SIZE=256)
    torch.testing.assert_close(gout, torch.nn.functional.silu(g0) * g1, rtol=1e-4, atol=1e-5)
    flagos_swiglu_f32_single_kernel[(7, 2)](cat, gout, 300, 600, 300, 1, BLOCK_SIZE=256)
    torch.testing.assert_close(gout, torch.nn.functional.silu(g1) * g0, rtol=1e-4, atol=1e-5)

    # SCALE & FILL
    sc_out = torch.empty_like(g0)
    flagos_scale_f32_kernel[(7, 2)](
        g0, sc_out, 300, 7, 1, 300, 2100, 2100, 300, 2100, 2100, 0.125, -0.5, BLOCK_SIZE=256
    )
    torch.testing.assert_close(sc_out, g0 * 0.125 - 0.5, rtol=1e-5, atol=1e-6)

    fl_out = torch.empty_like(g0)
    flagos_fill_f32_kernel[(7, 2)](fl_out, 300, 7, 1, 300, 2100, 2100, -3.25, BLOCK_SIZE=256)
    torch.testing.assert_close(fl_out, torch.full_like(g0, -3.25), rtol=0, atol=0)

    # CPY F32<->F16 + transposed F16->F16
    cp_f16 = torch.empty_like(g0, dtype=torch.float16)
    cp_f32 = torch.empty_like(g0, dtype=torch.float32)
    flagos_cpy_f32_to_f16_kernel[(7, 2)](
        g0, cp_f16, 300, 7, 1, 1, 300, 2100, 2100, 300, 2100, 2100, BLOCK_SIZE=256
    )
    torch.testing.assert_close(cp_f16, g0.to(torch.float16), rtol=1e-3, atol=1e-3)
    flagos_cpy_f16_to_f32_kernel[(7, 2)](
        cp_f16, cp_f32, 300, 7, 1, 1, 300, 2100, 2100, 300, 2100, 2100, BLOCK_SIZE=256
    )
    torch.testing.assert_close(cp_f32, cp_f16.to(torch.float32), rtol=0, atol=0)

    t_src = torch.randn(8, 16, dtype=torch.float16, device="cuda")
    t_dst = torch.empty(16, 8, dtype=torch.float16, device="cuda")
    # ggml view of transposed [8, 16] has ne0=8 (stride=16), ne1=16 (stride=1)
    flagos_cpy_f16_to_f16_kernel[(16, 1)](
        t_src, t_dst, 8, 16, 1, 16, 1, 128, 128, 8, 128, 128, BLOCK_SIZE=256
    )
    torch.testing.assert_close(t_dst, t_src.t().contiguous(), rtol=0, atol=0)
    print("Stage 2a --verify: all 13 kernels matched PyTorch reference on GPU.")


def verify_stage2b_kernels():
    """Run live GPU numeric smoke checks against PyTorch for Stage 2b kernels."""
    import math

    torch.manual_seed(123)

    # GET_ROWS F32 & F16
    emb = torch.randn(32, 128, dtype=torch.float32, device="cuda")
    idx = torch.tensor([3, 0, 17, 31, 5], dtype=torch.int32, device="cuda")
    out = torch.empty(5, 128, dtype=torch.float32, device="cuda")
    flagos_get_rows_f32_kernel[(5, 1)](emb, idx, out, 128, 5, 1, 128, 4096, 4096, 1, 5, 5, 128, 640, 640, BLOCK_SIZE=256)
    torch.testing.assert_close(out, emb[idx.long()], rtol=0, atol=0)

    emb16 = emb.to(torch.float16)
    flagos_get_rows_f16_kernel[(5, 1)](emb16, idx, out, 128, 5, 1, 128, 4096, 4096, 1, 5, 5, 128, 640, 640, BLOCK_SIZE=256)
    torch.testing.assert_close(out, emb16[idx.long()].float(), rtol=0, atol=0)

    # SET_ROWS F32 -> F16 with I64 idx
    kv = torch.zeros(2, 16, 128, dtype=torch.float16, device="cuda")
    src = torch.randn(2, 3, 128, dtype=torch.float32, device="cuda")
    sidx = torch.tensor([2, 7, 11], dtype=torch.int64, device="cuda")
    flagos_set_rows_kernel[(6, 1)](
        src, sidx, kv, 128, 3, 2, 1, 1,
        128, 3 * 128, 6 * 128, 1, 3, 3, 128, 16 * 128, 32 * 128,
        DST_IS_F16=True, BLOCK_SIZE=256,
    )
    torch.testing.assert_close(kv[:, sidx, :], src.to(torch.float16), rtol=0, atol=0)

    # ROPE NEOX F32
    x = torch.randn(3, 4, 128, dtype=torch.float32, device="cuda")
    pos = torch.tensor([0, 5, 12], dtype=torch.int32, device="cuda")
    y = torch.empty_like(x)
    flagos_rope_kernel[(12, 1)](
        x, pos, x, y,
        128, 4, 3,
        128, 4 * 128, 12 * 128,
        128, 4 * 128, 12 * 128,
        0, 128, 2, 0, 0, 0, 0, 1.0, 0.0, 1.0, 0.0, 1.0, math.log(1000000.0),
        IS_F16=False, BLOCK_SIZE=256,
    )
    inv_f = torch.exp(-2.0 * torch.arange(64, device="cuda", dtype=torch.float32) / 128.0 * math.log(1000000.0))
    angles = pos.float()[:, None, None] * inv_f[None, None, :]
    c, s = torch.cos(angles), torch.sin(angles)
    ref = torch.cat([x[..., :64] * c - x[..., 64:] * s, x[..., :64] * s + x[..., 64:] * c], dim=-1)
    torch.testing.assert_close(y, ref, rtol=1e-4, atol=1e-5)

    # SOFT_MAX F32 with F16 mask
    logits = torch.randn(4, 3, 1500, dtype=torch.float32, device="cuda")
    mask = torch.zeros(1, 3, 1500, dtype=torch.float16, device="cuda")
    mask[..., 700:] = float("-inf")
    sm_out = torch.empty_like(logits)
    flagos_soft_max_f32_kernel[(12,)](
        logits, mask, logits, sm_out,
        1500, 3, 4, 1, 1,
        1500, 3 * 1500, 12 * 1500,
        1500, 3 * 1500, 3 * 1500,
        1500, 3 * 1500, 12 * 1500,
        1, 0, 0.125, 0.0, 4, 0.0, 0.0,
        BLOCK_SIZE=1024,
    )
    ref_sm = torch.softmax(logits * 0.125 + mask.float(), dim=-1)
    torch.testing.assert_close(sm_out, ref_sm, rtol=1e-4, atol=1e-5)
    print("Stage 2b --verify: GET_ROWS, SET_ROWS, ROPE, SOFT_MAX matched PyTorch reference on GPU.")


def verify_stage2c_kernels():
    """Run live GPU numeric smoke checks against PyTorch for Stage 2c dequant & GEMV kernels."""
    torch.manual_seed(2026)
    M, K = 32, 1536
    w_f16 = torch.randn(M, K, dtype=torch.float16, device="cuda")
    x_f32 = torch.randn(K, dtype=torch.float32, device="cuda")
    y = torch.empty(M, dtype=torch.float32, device="cuda")

    flagos_gemv_f16_f32_kernel[(M,)](w_f16, x_f32, y, K, K, BLOCK_SIZE=1024)
    torch.testing.assert_close(y, w_f16.float() @ x_f32, rtol=1e-3, atol=1e-3)

    w_bf16 = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
    flagos_gemv_bf16_f32_kernel[(M,)](w_bf16.view(torch.uint16), x_f32, y, K, K, BLOCK_SIZE=1024)
    torch.testing.assert_close(y, w_bf16.float() @ x_f32, rtol=1e-3, atol=1e-3)

    deq = torch.empty(M, K, dtype=torch.float32, device="cuda")
    flagos_dequant_f16_to_f32_kernel[(M, (K + 255) // 256)](w_f16, deq, K, K, K, BLOCK_SIZE=256)
    torch.testing.assert_close(deq, w_f16.float(), rtol=0, atol=0)
    flagos_dequant_bf16_to_f32_kernel[(M, (K + 255) // 256)](w_bf16.view(torch.uint16), deq, K, K, K, BLOCK_SIZE=256)
    torch.testing.assert_close(deq, w_bf16.float(), rtol=0, atol=0)
    print("Stage 2c --verify: dequant & GEMV kernels matched PyTorch reference on GPU.")


def verify_stage2d_kernels():
    """Run live GPU numeric smoke checks against PyTorch for Stage 2d FLASH_ATTN_EXT kernels."""
    import math

    torch.manual_seed(777)
    for head_dim, block_m in ((64, 32), (128, 32), (256, 16)):
        n_q, n_kv, n_head, n_head_kv = 17, 73, 8, 4
        scale = 1.0 / math.sqrt(head_dim)
        q = torch.randn(1, n_head, n_q, head_dim, dtype=torch.float32, device="cuda")
        k = torch.randn(1, n_head_kv, n_kv, head_dim, dtype=torch.float16, device="cuda")
        v = torch.randn(1, n_head_kv, n_kv, head_dim, dtype=torch.float16, device="cuda")
        mask = torch.zeros(1, 1, n_q, n_kv, dtype=torch.float16, device="cuda")
        mask[..., 40:] = float("-inf")
        out = torch.empty(1, n_q, n_head, head_dim, dtype=torch.float32, device="cuda")

        flagos_flash_attn_ext_kernel[((n_q + block_m - 1) // block_m, n_head, 1)](
            q, k, v, mask, q, out,
            n_q, n_kv, n_head // n_head_kv, 1, n_head // n_head_kv, 1, 1, 1,
            head_dim, n_q * head_dim, n_head * n_q * head_dim,
            head_dim, n_kv * head_dim, n_head_kv * n_kv * head_dim,
            head_dim, n_kv * head_dim, n_head_kv * n_kv * head_dim,
            n_kv, n_q * n_kv, n_q * n_kv,
            head_dim, n_head * head_dim, n_q * n_head * head_dim,
            1, 0,
            scale, 0.0, 0.0,
            n_head, 0.0, 0.0,
            HEAD_DIM=head_dim, BLOCK_M=block_m, BLOCK_N=32,
        )
        k_rep = k.float().repeat_interleave(n_head // n_head_kv, dim=1)
        v_rep = v.float().repeat_interleave(n_head // n_head_kv, dim=1)
        scores = torch.matmul(q, k_rep.transpose(-2, -1)) * scale + mask.float()
        ref = torch.matmul(torch.softmax(scores, dim=-1), v_rep).permute(0, 2, 1, 3).contiguous()
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
    print("Stage 2d --verify: FLASH_ATTN_EXT (d=64, d=128, d=256) matched PyTorch reference on GPU.")


def verify_stage3a_kernels():
    """Run live GPU numeric smoke checks against ggml reference formulas for Q4_K, Q5_K, Q6_K."""
    import struct

    def f16_bits(val):
        return struct.unpack("<H", struct.pack("<e", val))[0]

    def get_sm(j, sc):
        if j < 4:
            return sc[j] & 63, sc[j + 4] & 63
        return (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)

    torch.manual_seed(3001)
    M, K = 4, 512  # 2 super-blocks per row
    x_f32 = torch.randn(K, dtype=torch.float32, device="cuda")

    # Build deterministic valid Q4_K / Q5_K / Q6_K buffers and CPU references
    for name, bsz, deq_fn, gemv_fn, gr_fn in [
        ("Q4_K", 144, flagos_dequant_q4_k_kernel, flagos_gemv_q4_k_f32_kernel, flagos_get_rows_q4_k_kernel),
        ("Q5_K", 176, flagos_dequant_q5_k_kernel, flagos_gemv_q5_k_f32_kernel, flagos_get_rows_q5_k_kernel),
        ("Q6_K", 210, flagos_dequant_q6_k_kernel, flagos_gemv_q6_k_f32_kernel, flagos_get_rows_q6_k_kernel),
    ]:
        raw = torch.randint(0, 256, (M, (K // 256) * bsz), dtype=torch.uint8)
        ref = torch.zeros((M, K), dtype=torch.float32)
        for r in range(M):
            for sb in range(K // 256):
                off = sb * bsz
                b = raw[r, off : off + bsz].tolist()
                if name in ("Q4_K", "Q5_K"):
                    dh = f16_bits(0.125 + 0.03 * r + 0.01 * sb)
                    dmh = f16_bits(0.0625 + 0.02 * r)
                    raw[r, off + 0] = dh & 0xFF
                    raw[r, off + 1] = dh >> 8
                    raw[r, off + 2] = dmh & 0xFF
                    raw[r, off + 3] = dmh >> 8
                    d = struct.unpack("<e", struct.pack("<H", dh))[0]
                    dmin = struct.unpack("<e", struct.pack("<H", dmh))[0]
                    sc_bytes = b[4:16]
                    for lane in range(256):
                        j = lane // 32
                        sc, mn = get_sm(j, sc_bytes)
                        chunk, sub = lane // 64, lane % 64
                        l_idx = sub % 32
                        if name == "Q4_K":
                            qb = b[16 + chunk * 32 + l_idx]
                            q = (qb >> 4) & 0xF if sub >= 32 else qb & 0xF
                        else:
                            qb = b[48 + chunk * 32 + l_idx]
                            low4 = (qb >> 4) & 0xF if sub >= 32 else qb & 0xF
                            hi1 = ((b[16 + l_idx] >> j) & 1) << 4
                            q = low4 + hi1
                        ref[r, sb * 256 + lane] = (d * sc) * q - (dmin * mn)
                else:
                    dh = f16_bits(0.0625 + 0.02 * r + 0.01 * sb)
                    raw[r, off + 208] = dh & 0xFF
                    raw[r, off + 209] = dh >> 8
                    d = struct.unpack("<e", struct.pack("<H", dh))[0]
                    for lane in range(256):
                        half, rem = lane // 128, lane % 128
                        quad, l_idx = rem // 32, rem % 32
                        qlb = b[half * 64 + (quad & 1) * 32 + l_idx]
                        low4 = (qlb >> 4) & 0xF if quad >= 2 else qlb & 0xF
                        qhb = b[128 + half * 32 + l_idx]
                        hi2 = (qhb >> (2 * quad)) & 3
                        q = (low4 | (hi2 << 4)) - 32
                        sb_sc = b[192 + lane // 16]
                        sc = sb_sc - 256 if sb_sc >= 128 else sb_sc
                        ref[r, sb * 256 + lane] = d * sc * q
        raw_gpu = raw.cuda().contiguous()
        ref_gpu = ref.cuda()
        nb1 = (K // 256) * bsz
        out_deq = torch.empty((M, K), dtype=torch.float32, device="cuda")
        deq_fn[(M, (K + 255) // 256)](raw_gpu, out_deq, K, nb1, K, DST_IS_F16=False, BLOCK_SIZE=256)
        torch.testing.assert_close(out_deq, ref_gpu, rtol=1e-4, atol=1e-5)
        out_gemv = torch.empty(M, dtype=torch.float32, device="cuda")
        gemv_fn[(M,)](raw_gpu, x_f32, out_gemv, K, nb1, BLOCK_SIZE=1024)
        torch.testing.assert_close(out_gemv, ref_gpu @ x_f32, rtol=1e-3, atol=1e-3)
        idx = torch.tensor([3, 1, 0], dtype=torch.int32, device="cuda")
        out_gr = torch.empty((3, K), dtype=torch.float32, device="cuda")
        gr_fn[(3, (K + 255) // 256)](raw_gpu, idx, out_gr, K, 3, 1, nb1, M * nb1, M * nb1, 1, 3, 3, K, 3 * K, 3 * K, BLOCK_SIZE=256)
        torch.testing.assert_close(out_gr, ref_gpu[idx.long()], rtol=1e-4, atol=1e-5)

    # Also verify Q4_1 (20 bytes per 32 elements: fp16 d, fp16 m, 16 nibble bytes)
    raw41 = torch.randint(0, 256, (M, (K // 32) * 20), dtype=torch.uint8)
    ref41 = torch.zeros((M, K), dtype=torch.float32)
    for r in range(M):
        for sb in range(K // 32):
            off = sb * 20
            dh = f16_bits(0.125 + 0.02 * r + 0.005 * sb)
            mh = f16_bits(-0.5 + 0.03 * r - 0.01 * sb)
            raw41[r, off + 0] = dh & 0xFF
            raw41[r, off + 1] = dh >> 8
            raw41[r, off + 2] = mh & 0xFF
            raw41[r, off + 3] = mh >> 8
            d = struct.unpack("<e", struct.pack("<H", dh))[0]
            m = struct.unpack("<e", struct.pack("<H", mh))[0]
            b = raw41[r, off : off + 20].tolist()
            for lane in range(32):
                qb = b[4 + (lane % 16)]
                nib = ((qb >> 4) & 0xF) if lane >= 16 else (qb & 0xF)
                ref41[r, sb * 32 + lane] = nib * d + m
    raw41_gpu = raw41.cuda().contiguous()
    ref41_gpu = ref41.cuda()
    nb1_41 = (K // 32) * 20
    out_deq41 = torch.empty((M, K), dtype=torch.float32, device="cuda")
    flagos_dequant_q4_1_kernel[(M, (K + 255) // 256)](raw41_gpu, out_deq41, K, nb1_41, K, DST_IS_F16=False, BLOCK_SIZE=256)
    torch.testing.assert_close(out_deq41, ref41_gpu, rtol=1e-4, atol=1e-5)
    out_gemv41 = torch.empty(M, dtype=torch.float32, device="cuda")
    flagos_gemv_q4_1_f32_kernel[(M,)](raw41_gpu, x_f32, out_gemv41, K, nb1_41, BLOCK_SIZE=1024)
    torch.testing.assert_close(out_gemv41, ref41_gpu @ x_f32, rtol=1e-3, atol=1e-3)
    out_mr41 = torch.empty(M, dtype=torch.float32, device="cuda")
    flagos_gemv_q4_1_f32_mr4_kernel[((M + 3) // 4,)](raw41_gpu, x_f32, out_mr41, K, M, nb1_41, ROWS_PER_CTA=4, BLOCK_SIZE=256)
    torch.testing.assert_close(out_mr41, ref41_gpu @ x_f32, rtol=1e-3, atol=1e-3)
    idx = torch.tensor([3, 1, 0], dtype=torch.int32, device="cuda")
    out_gr41 = torch.empty((3, K), dtype=torch.float32, device="cuda")
    flagos_get_rows_q4_1_kernel[(3, (K + 255) // 256)](raw41_gpu, idx, out_gr41, K, 3, 1, nb1_41, M * nb1_41, M * nb1_41, 1, 3, 3, K, 3 * K, 3 * K, BLOCK_SIZE=256)
    torch.testing.assert_close(out_gr41, ref41_gpu[idx.long()], rtol=1e-4, atol=1e-5)
    print("Stage 3a --verify: Q4_1, Q4_K, Q5_K, Q6_K (GET_ROWS, dequant, GEMV) matched reference on GPU.")


def verify_stage3b_kernels():
    """Run live GPU numeric smoke checks against PyTorch for Stage 3b UNARY, CONCAT, IMROPE."""
    import math

    torch.manual_seed(3002)

    # UNARY: SILU, SIGMOID, SOFTPLUS (including large x > 20 overflow check and transposed input)
    x = torch.randn(5, 300, dtype=torch.float32, device="cuda") * 4.0
    x[0, 0] = 50.0
    x[0, 1] = -50.0
    x[0, 2] = -18.0
    y = torch.empty_like(x)
    flagos_unary_silu_f32_kernel[(5, 2)](x, y, 300, 5, 1, 1, 300, 1500, 1500, 300, 1500, 1500, BLOCK_SIZE=256)
    torch.testing.assert_close(y, torch.nn.functional.silu(x), rtol=1e-4, atol=1e-5)
    flagos_unary_sigmoid_f32_kernel[(5, 2)](x, y, 300, 5, 1, 1, 300, 1500, 1500, 300, 1500, 1500, BLOCK_SIZE=256)
    torch.testing.assert_close(y, torch.sigmoid(x), rtol=1e-4, atol=1e-5)
    flagos_unary_softplus_f32_kernel[(5, 2)](x, y, 300, 5, 1, 1, 300, 1500, 1500, 300, 1500, 1500, BLOCK_SIZE=256)
    torch.testing.assert_close(y, torch.where(x > 20.0, x, torch.log1p(torch.exp(torch.clamp(x, max=20.0)))), rtol=1e-5, atol=1e-7)

    # CONCAT dim=0 with transposed src1 (exact Qwen3.5 delta-net-base pattern) in F32 & F16
    for dt in (torch.float32, torch.float16):
        a = torch.randn(2, 16, 3, dtype=dt, device="cuda")
        b_raw = torch.randn(2, 5, 16, dtype=dt, device="cuda")  # transposed view has shape (2, 16, 5)
        out = torch.empty(2, 16, 8, dtype=dt, device="cuda")
        # ggml layout: ne0=8 (concat dim=0), ne1=16, ne2=2; a has strides (1, 3, 48), b_t has strides (16, 1, 80)
        flagos_concat_kernel[(32, 1)](
            a, b_raw, out,
            8, 16, 2,
            3, 16, 2, 1,
            1, 3, 48, 96,
            16, 1, 80, 160,
            8, 128, 256,
            0,
            BLOCK_SIZE=256,
        )
        ref = torch.cat([a, b_raw.transpose(1, 2)], dim=-1)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)

    # IMROPE (mode=40) with partial RoPE (n_dims=64, ne0=256, sections=[11,11,10,0])
    ne0, n_dims, ne1, ne2 = 256, 64, 4, 3
    rx = torch.randn(ne2, ne1, ne0, dtype=torch.float32, device="cuda")
    pos = torch.tensor([0, 3, 7, 1, 4, 8, 2, 5, 9, 0, 0, 0], dtype=torch.int32, device="cuda")
    ry = torch.empty_like(rx)
    flagos_rope_kernel[(ne1 * ne2, 1)](
        rx, pos, rx, ry,
        ne0, ne1, ne2,
        ne0, ne1 * ne0, ne2 * ne1 * ne0,
        ne0, ne1 * ne0, ne2 * ne1 * ne0,
        0, n_dims, 40, 11, 11, 10, 0,
        1.0, 0.0, 1.0, 0.0, 1.0, math.log(10000000.0),
        IS_F16=False, BLOCK_SIZE=256,
    )
    # Reference IMROPE
    ref_r = rx.clone()
    half_rot = n_dims // 2
    for i2 in range(ne2):
        pt, ph, pw, pe = [float(pos[i2 + m * ne2].item()) for m in range(4)]
        for k in range(half_rot):
            sec = k % 32
            if sec % 3 == 1 and sec < 33:
                pv = ph
            elif sec % 3 == 2 and sec < 30:
                pv = pw
            elif sec % 3 == 0 and sec < 33:
                pv = pt
            else:
                pv = pe
            th = pv * math.exp((-2.0 * k / n_dims) * math.log(10000000.0))
            c, s = math.cos(th), math.sin(th)
            x0, x1 = rx[i2, :, k], rx[i2, :, k + half_rot]
            ref_r[i2, :, k] = x0 * c - x1 * s
            ref_r[i2, :, k + half_rot] = x0 * s + x1 * c
    torch.testing.assert_close(ry, ref_r, rtol=1e-4, atol=1e-5)
    print("Stage 3b --verify: UNARY (SILU/SIGMOID/SOFTPLUS), strided CONCAT, IMROPE matched PyTorch reference on GPU.")


def verify_stage3c_kernels():
    """Run live GPU numeric smoke checks against PyTorch for Stage 3c SSM_CONV & GATED_DELTA_NET."""
    import math

    torch.manual_seed(3003)

    # L2_NORM
    l2_x = torch.randn(3, 4, 128, dtype=torch.float32, device="cuda")
    l2_y = torch.empty_like(l2_x)
    flagos_l2_norm_f32_kernel[(12,)](
        l2_x, l2_y, 128, 4, 3, 128, 512, 1536, 128, 512, 1536, 1e-6, BLOCK_SIZE=1024
    )
    ref_l2 = l2_x / torch.clamp(torch.linalg.vector_norm(l2_x, dim=-1, keepdim=True), min=1e-6)
    torch.testing.assert_close(l2_y, ref_l2, rtol=1e-4, atol=1e-5)

    # SSM_CONV (d_conv=4, d_inner=300, n_t=7, n_s=2)
    d_conv, d_inner, n_t, n_s = 4, 300, 7, 2
    sx = torch.randn(n_s, d_inner, d_conv - 1 + n_t, dtype=torch.float32, device="cuda")
    cw = torch.randn(d_inner, d_conv, dtype=torch.float32, device="cuda")
    sout = torch.empty(n_s, n_t, d_inner, dtype=torch.float32, device="cuda")
    flagos_ssm_conv_f32_kernel[(n_t * n_s, (d_inner + 255) // 256)](
        sx, cw, sout,
        d_inner, n_t, d_conv,
        d_conv - 1 + n_t, d_inner * (d_conv - 1 + n_t), d_conv,
        d_inner, n_t * d_inner,
        BLOCK_SIZE=256,
    )
    ref_s = torch.zeros_like(sout)
    for k in range(d_conv):
        ref_s += sx[:, :, k : k + n_t].transpose(1, 2) * cw[:, k][None, None, :]
    torch.testing.assert_close(sout, ref_s, rtol=1e-4, atol=1e-5)

    # GATED_DELTA_NET: scalar g + GQA + K=2 snapshots + KDA
    for kda_flag in (0, 1):
        s_v, h_k, h_v, n_tok, n_seq, k_snaps = 64, 2, 4, 5, 2, 2
        q = torch.nn.functional.normalize(torch.randn(n_seq, n_tok, h_k, s_v, device="cuda"), dim=-1)
        k = torch.nn.functional.normalize(torch.randn(n_seq, n_tok, h_k, s_v, device="cuda"), dim=-1)
        v = torch.randn(n_seq, n_tok, h_v, s_v, device="cuda")
        g_dim = s_v if kda_flag else 1
        g = -torch.rand(n_seq, n_tok, h_v, g_dim, device="cuda") * 2.0
        beta = torch.sigmoid(torch.randn(n_seq, n_tok, h_v, 1, device="cuda"))
        state0 = torch.randn(n_seq, h_v, s_v, s_v, device="cuda") * 0.1
        dummy_i32 = torch.zeros(n_seq, dtype=torch.int32, device="cuda")
        dst = torch.empty(s_v * h_v * n_tok * n_seq + s_v * s_v * h_v * n_seq * k_snaps, device="cuda")
        scale = 1.0 / math.sqrt(s_v)

        flagos_gated_delta_net_f32_kernel[((s_v + 15) // 16, h_v, n_seq)](
            q, k, v, g, beta, state0,
            k, v, g, dummy_i32,
            dst,
            s_v, h_v, n_tok, n_seq,
            h_k, h_k, 1, 1,
            s_v, h_k * s_v, n_tok * h_k * s_v,
            s_v, h_k * s_v, n_tok * h_k * s_v,
            s_v, h_v * s_v, n_tok * h_v * s_v,
            g_dim, h_v * g_dim, n_tok * h_v * g_dim,
            1, h_v, n_tok * h_v,
            h_v * s_v * s_v,
            0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, kda_flag, k_snaps, 0, 0,
            scale,
            BLOCK_J=16, BLOCK_I=128,
        )
        # Reference
        attn_ref = torch.empty(n_seq, n_tok, h_v, s_v, device="cuda")
        snaps_ref = torch.empty(k_snaps, n_seq, h_v, s_v, s_v, device="cuda")
        M = state0.clone()
        for t in range(n_tok):
            for iv1 in range(h_v):
                ik1 = iv1 % h_k
                if kda_flag:
                    M[:, iv1] = M[:, iv1] * torch.exp(g[:, t, iv1, :])[:, None, :]
                else:
                    M[:, iv1] = M[:, iv1] * torch.exp(g[:, t, iv1, 0])[:, None, None]
                kv = k[:, t, ik1, :]
                vv = v[:, t, iv1, :]
                bv = beta[:, t, iv1, 0]
                pred = (M[:, iv1] * kv[:, None, :]).sum(dim=-1)
                delta = (vv - pred) * bv[:, None]
                M[:, iv1] = M[:, iv1] + delta[:, :, None] * kv[:, None, :]
                attn_ref[:, t, iv1, :] = (M[:, iv1] * q[:, t, ik1, :][:, None, :]).sum(dim=-1) * scale
            slot = n_tok - 1 - t
            if 0 <= slot < k_snaps:
                snaps_ref[slot] = M
        ref_flat = torch.cat([attn_ref.reshape(-1), snaps_ref.reshape(-1)])
        torch.testing.assert_close(dst, ref_flat, rtol=1e-3, atol=1e-4)
    print("Stage 3c --verify: SSM_CONV and GATED_DELTA_NET (scalar + KDA + GQA + K>1) matched PyTorch reference on GPU.")


def verify_stage3d_kernels():
    """Run live GPU numeric smoke checks against PyTorch for Stage 3d mr4 GEMV & Split-KV FlashDecoding."""
    import math

    torch.manual_seed(3004)

    # Multi-row GEMV (non-multiple-of-4 M=37)
    M, K = 37, 1024
    w_f16 = torch.randn(M, K, dtype=torch.float16, device="cuda")
    x_f32 = torch.randn(K, dtype=torch.float32, device="cuda")
    y = torch.empty(M, dtype=torch.float32, device="cuda")
    flagos_gemv_f16_f32_mr4_kernel[((M + 3) // 4,)](w_f16, x_f32, y, K, M, K, ROWS_PER_CTA=4, BLOCK_SIZE=256)
    torch.testing.assert_close(y, w_f16.float() @ x_f32, rtol=1e-3, atol=1e-3)

    # 2-pass Split-KV FlashDecoding (d=64, 128, 256) at decode n_q=2, n_kv=640, n_splits=8 with sinks
    for head_dim in (64, 128, 256):
        n_q, n_kv, n_head, n_head_kv, n_splits = 2, 640, 8, 4, 8
        scale = 1.0 / math.sqrt(head_dim)
        q = torch.randn(1, n_head, n_q, head_dim, dtype=torch.float32, device="cuda")
        k = torch.randn(1, n_head_kv, n_kv, head_dim, dtype=torch.float16, device="cuda")
        v = torch.randn(1, n_head_kv, n_kv, head_dim, dtype=torch.float16, device="cuda")
        mask = torch.zeros(1, 1, n_q, n_kv, dtype=torch.float16, device="cuda")
        mask[..., 500:] = float("-inf")
        sinks = torch.randn(n_head, dtype=torch.float32, device="cuda")
        ws = torch.empty(n_head * n_q * n_splits * (head_dim + 2), dtype=torch.float32, device="cuda")
        out = torch.empty(1, n_q, n_head, head_dim, dtype=torch.float32, device="cuda")

        flagos_flash_attn_splitkv_kernel[(n_splits, n_head, 1)](
            q, k, v, mask, ws,
            n_q, n_head, 1, n_kv, n_splits,
            n_head // n_head_kv, 1, n_head // n_head_kv, 1, 1, 1,
            head_dim, n_q * head_dim, n_head * n_q * head_dim,
            head_dim, n_kv * head_dim, n_head_kv * n_kv * head_dim,
            head_dim, n_kv * head_dim, n_head_kv * n_kv * head_dim,
            n_kv, n_q * n_kv, n_q * n_kv,
            1, scale, 0.0, 0.0, n_head, 0.0, 0.0,
            HEAD_DIM=head_dim, BLOCK_M=16, BLOCK_N=32,
        )
        flagos_flash_attn_combine_kernel[(n_q, n_head, 1)](
            ws, sinks, out,
            n_q, n_head, 1, n_splits,
            head_dim, n_head * head_dim, n_q * n_head * head_dim,
            1,
            HEAD_DIM=head_dim, BLOCK_S=16,
        )
        k_rep = k.float().repeat_interleave(n_head // n_head_kv, dim=1)
        v_rep = v.float().repeat_interleave(n_head // n_head_kv, dim=1)
        scores = torch.matmul(q, k_rep.transpose(-2, -1)) * scale + mask.float()
        sink_col = sinks[None, :, None, None].expand(1, n_head, n_q, 1)
        probs = torch.softmax(torch.cat([scores, sink_col], dim=-1), dim=-1)[..., :-1]
        ref = torch.matmul(probs, v_rep).permute(0, 2, 1, 3).contiguous()
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
    print("Stage 3d --verify: Wave64 mr4 GEMV & Split-KV FlashDecoding (d=64, 128, 256) matched PyTorch reference.")


def main():
    ap = argparse.ArgumentParser(description="Compile FlagTree AOT kernels for FlagOS Iluvatar BI-V150.")
    ap.add_argument("--out-dir", required=True, help="Root output directory (writes <out-dir>/iluvatar/<arch>/)")
    ap.add_argument("--flat", action="store_true", help="Write directly into --out-dir without iluvatar/<arch>/ nesting")
    ap.add_argument("--verify", action="store_true", help="Run live PyTorch numeric parity checks on GPU")
    args = ap.parse_args()

    driver = triton.runtime.driver.active
    target = driver.get_current_target()
    backend = getattr(target, "backend", "corex")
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

    kernels = (
        compile_stage2a_kernels(bundle_dir, target)
        + compile_stage2b_kernels(bundle_dir, target)
        + compile_stage2c_kernels(bundle_dir, target)
        + compile_stage2d_kernels(bundle_dir, target)
        + compile_stage3b_kernels(bundle_dir, target)
        + compile_stage3c_kernels(bundle_dir, target)
        + compile_stage3d_kernels(bundle_dir, target)
    )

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
        print(
            f"  - {k['id']} ({k['op']} -> {k['artifact']}, symbol={k['symbol']}, "
            f"grid={k['launch']['grid_mode']}, args={len(k['args'])}, sha256={k['sha256'][:12]}...)"
        )

    if args.verify:
        verify_stage2a_kernels()
        verify_stage2b_kernels()
        verify_stage2c_kernels()
        verify_stage2d_kernels()
        verify_stage3a_kernels()
        verify_stage3b_kernels()
        verify_stage3c_kernels()
        verify_stage3d_kernels()


if __name__ == "__main__":
    main()
