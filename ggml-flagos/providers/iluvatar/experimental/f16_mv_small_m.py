# Copyright (c) 2026 BAAI / FlagOS Contributors. All rights reserved.
#
# Weight-sharing direct F16/BF16 x F32 -> F32 small-batch decode GEMV kernel
# for ggml-flagos Iluvatar BI-V150 (ivcore11, CoreX 4.5.0, warp_size=64).
#
# Design highlights:
#   1. 1D grid (grid_mode = "mv_1d"): (cdiv(N, BN), 1, 1) — keeps N on grid.x
#      so vocab projections (N = 151936+) never exceed the 65535 grid.y limit.
#   2. Direct FP16/BF16 weight loads (K-contiguous [N, K], stride_wk = 1) x
#      FP32 activation loads ([M, K], stride_xk = 1) -> FP32 output ([M, N],
#      stride_yn = 1) with zero workspace allocation and zero F32->F16 casts.
#   3. Compile-time specialized BATCH_M in {1, 2} loads each W(BN, BK) tile
#      once from HBM and shares it across M activation rows, with zero runtime
#      branches inside the K-loop so Triton software pipelining (num_stages=2..3)
#      lowers cleanly.
#   4. Explicit tl.int64 pointer offsets throughout (safe for N * K > 2^31)
#      and optional eviction_policy="evict_first" on streaming weight loads.
#   5. Strict Triton 3.6.0 compliance: no future annotations, no local
#      AnnAssign/IfExp in @triton.jit, and every shape arg is an int literal
#      or explicit tl.constexpr parameter.

import triton
import triton.language as tl


@triton.jit
def mv_ws_valu_kernel(
    W,
    X,
    Y,
    M,
    N,
    K,
    stride_wn,
    stride_xm,
    stride_ym,
    BATCH_M: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    EVEN_K: tl.constexpr,
    USE_EVICT_FIRST: tl.constexpr,
):
    """Weight-sharing direct F16/BF16 x F32 -> F32 small-batch GEMV (M = 1 or 2).

    Grid: (cdiv(N, BN), 1, 1).
    W: [N, K] fp16 or bf16, K-contiguous (stride_wn, stride_wk=1).
    X: [M, K] fp32, K-contiguous (stride_xm, stride_xk=1).
    Y: [M, N] fp32, N-contiguous (stride_ym, stride_yn=1).
    """
    pid_n = tl.program_id(0)
    n_offs = pid_n * BN + tl.arange(0, BN)
    n_mask = n_offs < N
    k_arange = tl.arange(0, BK)

    # Explicit int64 pointer offsets (never calling .to() on stride arguments).
    w_base = W + n_offs[:, None].to(tl.int64) * stride_wn

    acc0 = tl.zeros((BN, BK), dtype=tl.float32)
    if BATCH_M >= 2:
        x1_base = X + tl.full((), 1, dtype=tl.int64) * stride_xm
        acc1 = tl.zeros((BN, BK), dtype=tl.float32)

    n_tiles = tl.cdiv(K, BK)
    for tile in range(0, n_tiles):
        k_offs = tile * BK + k_arange
        k_offs_i64 = k_offs.to(tl.int64)
        w_ptrs = w_base + k_offs_i64[None, :]

        if EVEN_K:
            if USE_EVICT_FIRST:
                w = tl.load(
                    w_ptrs,
                    mask=n_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            else:
                w = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
            x0 = tl.load(X + k_offs_i64).to(tl.float32)
        else:
            k_mask = k_offs < K
            w_mask = n_mask[:, None] & k_mask[None, :]
            if USE_EVICT_FIRST:
                w = tl.load(
                    w_ptrs,
                    mask=w_mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            else:
                w = tl.load(w_ptrs, mask=w_mask, other=0.0).to(tl.float32)
            x0 = tl.load(X + k_offs_i64, mask=k_mask, other=0.0).to(tl.float32)

        acc0 += w * x0[None, :]

        if BATCH_M >= 2:
            if EVEN_K:
                x1 = tl.load(x1_base + k_offs_i64).to(tl.float32)
            else:
                x1 = tl.load(x1_base + k_offs_i64, mask=k_mask, other=0.0).to(tl.float32)
            acc1 += w * x1[None, :]

    n_offs_i64 = n_offs.to(tl.int64)
    out0 = tl.sum(acc0, axis=1)
    if M > 0:
        tl.store(Y + n_offs_i64, out0, mask=n_mask)

    if BATCH_M >= 2:
        out1 = tl.sum(acc1, axis=1)
        y1_ptr = Y + tl.full((), 1, dtype=tl.int64) * stride_ym + n_offs_i64
        if M > 1:
            tl.store(y1_ptr, out1, mask=n_mask)
