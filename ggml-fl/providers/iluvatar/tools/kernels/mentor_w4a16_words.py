# Copyright (c) 2026 BAAI / FlagOS Contributors. All rights reserved.
#
# Experimental adaptation of kevinzs2048/FlagGems (release/mr100-w4a16-r2, commit 27dc16d)
# `src/flag_gems/fused/qwen4_w4a16_expert_word.py::_words` for ggml-flagos Iluvatar BI-V150
# Q4_0 (symmetric group-32 W4A16) dense & MoE small-batch decode (M = 1..4).
#
# The local W4A16 kernel adapts the upstream `_words` implementation in four ways.
#   1. Grid axes swapped: pid_0 = ceil(N / BN), pid_1 = route (avoids gridY > 65535 on vocab N=151936).
#   2. Direct FP32 activations/output + FP16 group-32 scales (eliminates per-op F32<->F16 casts).
#   3. Runtime N, K, and strides + boundary masks (n < N, and word < K//8 when K_DIVISIBLE=False)
#      plus expert < 0 guard for skipped GGML MUL_MAT_ID slots.
#   4. Zero-overhead K_DIVISIBLE=True fast path (WORDS=64 -> K % 512 == 0, covering all Qwen3-4B shapes)
#      with K_DIVISIBLE=False fallback (WORDS=32 -> arbitrary K % 32 == 0).

import triton
import triton.language as tl


@triton.jit
def _x8_columns(x_ptr, kw, k_words, BLOCK_KW: tl.constexpr, K_DIVISIBLE: tl.constexpr):
    """Load x[kw*8 : kw*8+8] contiguously and split into 8 nibble-aligned column vectors."""
    offs_i = tl.arange(0, 8)
    if K_DIVISIBLE:
        x8 = tl.load(x_ptr + (kw * 8)[:, None] + offs_i[None, :]).to(tl.float32)
    else:
        x8 = tl.load(
            x_ptr + (kw * 8)[:, None] + offs_i[None, :],
            mask=(kw < k_words)[:, None],
            other=0.0,
        ).to(tl.float32)
    e, o = tl.split(tl.reshape(x8, (BLOCK_KW, 4, 2)))
    e04, e26 = tl.split(tl.reshape(e, (BLOCK_KW, 2, 2)))
    o15, o37 = tl.split(tl.reshape(o, (BLOCK_KW, 2, 2)))
    x0, x4 = tl.split(e04)
    x2, x6 = tl.split(e26)
    x1, x5 = tl.split(o15)
    x3, x7 = tl.split(o37)
    return x0, x1, x2, x3, x4, x5, x6, x7


@triton.jit
def _dot_words(wq, x0, x1, x2, x3, x4, x5, x6, x7):
    part = (((wq >> 0) & 0xF).to(tl.float32) - 8.0) * x0[None, :]
    part += (((wq >> 4) & 0xF).to(tl.float32) - 8.0) * x1[None, :]
    part += (((wq >> 8) & 0xF).to(tl.float32) - 8.0) * x2[None, :]
    part += (((wq >> 12) & 0xF).to(tl.float32) - 8.0) * x3[None, :]
    part += (((wq >> 16) & 0xF).to(tl.float32) - 8.0) * x4[None, :]
    part += (((wq >> 20) & 0xF).to(tl.float32) - 8.0) * x5[None, :]
    part += (((wq >> 24) & 0xF).to(tl.float32) - 8.0) * x6[None, :]
    part += (((wq >> 28) & 0xF).to(tl.float32) - 8.0) * x7[None, :]
    return part


@triton.jit
def w4a16_words_kernel(
    X,
    W,
    S,
    I,
    Y,
    N,
    K,
    stride_am,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    stride_cm,
    INPUT_ROUTES: tl.constexpr,
    BN: tl.constexpr,
    WORDS: tl.constexpr,
    K_DIVISIBLE: tl.constexpr,
):
    pid_n = tl.program_id(0)
    route = tl.program_id(1)
    n = pid_n * BN + tl.arange(0, BN)
    n_mask = n < N

    expert = tl.load(I + route).to(tl.int64)
    acc = tl.zeros((BN,), dtype=tl.float32)
    if expert >= 0:
        lane = tl.arange(0, WORDS)
        k_words = K // 8
        n_tiles = tl.cdiv(k_words, WORDS)
        a = X + (route // INPUT_ROUTES).to(tl.int64) * stride_am
        w_base = W + expert * stride_we + n[:, None].to(tl.int64) * stride_wn
        s_base = S + expert * stride_se + n[:, None].to(tl.int64) * stride_sn

        for tile in range(0, n_tiles):
            word = tile * WORDS + lane
            if K_DIVISIBLE:
                w = tl.load(w_base + word[None, :], mask=n_mask[:, None], other=0)
                scale = tl.load(s_base + (word[None, :] // 4), mask=n_mask[:, None], other=0.0).to(tl.float32)
            else:
                w_mask = n_mask[:, None] & (word[None, :] < k_words)
                w = tl.load(w_base + word[None, :], mask=w_mask, other=0)
                scale = tl.load(s_base + (word[None, :] // 4), mask=w_mask, other=0.0).to(tl.float32)
            x0, x1, x2, x3, x4, x5, x6, x7 = _x8_columns(a, word, k_words, WORDS, K_DIVISIBLE)
            part = _dot_words(w, x0, x1, x2, x3, x4, x5, x6, x7) * scale
            acc += tl.sum(part, axis=1)

    tl.store(Y + route.to(tl.int64) * stride_cm + n, acc, mask=n_mask)


@triton.jit
def _x8_columns_f16(x_ptr, kw, k_words, BLOCK_KW: tl.constexpr, K_DIVISIBLE: tl.constexpr):
    """Load x[kw*8 : kw*8+8] contiguously as FP16 and split into 8 nibble-aligned vectors."""
    offs_i = tl.arange(0, 8)
    if K_DIVISIBLE:
        x8 = tl.load(x_ptr + (kw.to(tl.int64) * 8)[:, None] + offs_i[None, :]).to(tl.float16)
    else:
        x8 = tl.load(
            x_ptr + (kw.to(tl.int64) * 8)[:, None] + offs_i[None, :],
            mask=(kw < k_words)[:, None],
            other=0.0,
        ).to(tl.float16)
    e, o = tl.split(tl.reshape(x8, (BLOCK_KW, 4, 2)))
    e04, e26 = tl.split(tl.reshape(e, (BLOCK_KW, 2, 2)))
    o15, o37 = tl.split(tl.reshape(o, (BLOCK_KW, 2, 2)))
    x0, x4 = tl.split(e04)
    x2, x6 = tl.split(e26)
    x1, x5 = tl.split(o15)
    x3, x7 = tl.split(o37)
    return x0, x1, x2, x3, x4, x5, x6, x7


@triton.jit
def w4a16_dense_fp16_valu_kernel(
    X,
    W,
    S,
    Y,
    M,
    N,
    K,
    stride_am,
    stride_wn,
    stride_sn,
    stride_cm,
    BATCH_M: tl.constexpr,      # 1, 2, or 4 (M=3 uses BATCH_M=4 with M > r guard)
    BN: tl.constexpr,           # e.g. 8, 16
    WORDS: tl.constexpr,        # e.g. 64, 128 (K_DIVISIBLE=True requires K % (WORDS*8) == 0)
    GROUPS: tl.constexpr,       # WORDS // 4 (explicit constexpr param for Triton 3.6.0)
    K_DIVISIBLE: tl.constexpr,  # True for K % (WORDS*8) == 0, False for general K % 32 == 0
    USE_EVICT_FIRST: tl.constexpr,
):
    """Dense Q4_0 W4A16 weight-sharing FP16-VALU decode kernel (grid_mode = 'mv_1d').

    Grid: (cdiv(N, BN), 1, 1).
    - Operates directly on repacked K-contiguous Q4_0 weights:
        W: int32[N, K // 8] (stride_wn = K // 8, 8 little-endian 4-bit nibbles/word, ZP = 8)
        S: fp16[N, K // 32] (stride_sn = K // 32, 1 scale per 4 int32 words)
      with direct FP32 activations X[M, K] and direct FP32 output Y[M, N] (zero casts, zero WS).
    - Streams weights once across BATCH_M rows (M = 1..4), loads unique group-32 scales
      (BN, GROUPS), unpacks signed nibbles ((w >> s) & 0xF) - 8 to FP16 for packed hfma2
      group-32 inner accumulation, then scales and accumulates outer K in FP32 with a single
      deferred reduction after the K loop.
    """
    pid_n = tl.program_id(0)

    n = pid_n.to(tl.int64) * BN + tl.arange(0, BN).to(tl.int64)
    n_mask = n < N

    m_max = (tl.full((), 0, dtype=tl.int64) + M) - 1
    stride_am64 = tl.full((), 0, dtype=tl.int64) + stride_am
    stride_wn64 = tl.full((), 0, dtype=tl.int64) + stride_wn
    stride_sn64 = tl.full((), 0, dtype=tl.int64) + stride_sn
    stride_cm64 = tl.full((), 0, dtype=tl.int64) + stride_cm

    w_base = W + n[:, None] * stride_wn64
    s_base = S + n[:, None] * stride_sn64

    a0 = X
    if BATCH_M >= 2:
        a1 = X + tl.minimum(tl.full((), 1, dtype=tl.int64), m_max) * stride_am64
    if BATCH_M >= 4:
        a2 = X + tl.minimum(tl.full((), 2, dtype=tl.int64), m_max) * stride_am64
        a3 = X + tl.minimum(tl.full((), 3, dtype=tl.int64), m_max) * stride_am64

    lane = tl.arange(0, WORDS)
    grp_lane = tl.arange(0, GROUPS)
    k_words = K // 8
    k_groups = K // 32
    n_tiles = tl.cdiv(k_words, WORDS)

    acc0_g = tl.zeros((BN, GROUPS), dtype=tl.float32)
    if BATCH_M >= 2:
        acc1_g = tl.zeros((BN, GROUPS), dtype=tl.float32)
    if BATCH_M >= 4:
        acc2_g = tl.zeros((BN, GROUPS), dtype=tl.float32)
        acc3_g = tl.zeros((BN, GROUPS), dtype=tl.float32)

    for tile in range(0, n_tiles):
        word = tile * WORDS + lane
        grp = tile * GROUPS + grp_lane

        if K_DIVISIBLE:
            if USE_EVICT_FIRST:
                w = tl.load(
                    w_base + word[None, :].to(tl.int64),
                    mask=n_mask[:, None],
                    other=0,
                    eviction_policy="evict_first",
                )
            else:
                w = tl.load(w_base + word[None, :].to(tl.int64), mask=n_mask[:, None], other=0)
            s_tile = tl.load(
                s_base + grp[None, :].to(tl.int64),
                mask=n_mask[:, None],
                other=0.0,
            ).to(tl.float32)
        else:
            w_mask = n_mask[:, None] & (word[None, :] < k_words)
            s_mask = n_mask[:, None] & (grp[None, :] < k_groups)
            if USE_EVICT_FIRST:
                w = tl.load(
                    w_base + word[None, :].to(tl.int64),
                    mask=w_mask,
                    other=0,
                    eviction_policy="evict_first",
                )
            else:
                w = tl.load(w_base + word[None, :].to(tl.int64), mask=w_mask, other=0)
            s_tile = tl.load(
                s_base + grp[None, :].to(tl.int64),
                mask=s_mask,
                other=0.0,
            ).to(tl.float32)

        x0_0, x1_0, x2_0, x3_0, x4_0, x5_0, x6_0, x7_0 = _x8_columns_f16(a0, word, k_words, WORDS, K_DIVISIBLE)
        if BATCH_M >= 2:
            x0_1, x1_1, x2_1, x3_1, x4_1, x5_1, x6_1, x7_1 = _x8_columns_f16(a1, word, k_words, WORDS, K_DIVISIBLE)
        if BATCH_M >= 4:
            x0_2, x1_2, x2_2, x3_2, x4_2, x5_2, x6_2, x7_2 = _x8_columns_f16(a2, word, k_words, WORDS, K_DIVISIBLE)
            x0_3, x1_3, x2_3, x3_3, x4_3, x5_3, x6_3, x7_3 = _x8_columns_f16(a3, word, k_words, WORDS, K_DIVISIBLE)

        # Unpack one signed 4-bit nibble at a time into FP16 and reuse across BATCH_M rows.
        qf = ((w & 0xF) - 8).to(tl.float16)
        p0 = qf * x0_0[None, :]
        if BATCH_M >= 2:
            p1 = qf * x0_1[None, :]
        if BATCH_M >= 4:
            p2 = qf * x0_2[None, :]
            p3 = qf * x0_3[None, :]

        qf = (((w >> 4) & 0xF) - 8).to(tl.float16)
        p0 += qf * x1_0[None, :]
        if BATCH_M >= 2:
            p1 += qf * x1_1[None, :]
        if BATCH_M >= 4:
            p2 += qf * x1_2[None, :]
            p3 += qf * x1_3[None, :]

        qf = (((w >> 8) & 0xF) - 8).to(tl.float16)
        p0 += qf * x2_0[None, :]
        if BATCH_M >= 2:
            p1 += qf * x2_1[None, :]
        if BATCH_M >= 4:
            p2 += qf * x2_2[None, :]
            p3 += qf * x2_3[None, :]

        qf = (((w >> 12) & 0xF) - 8).to(tl.float16)
        p0 += qf * x3_0[None, :]
        if BATCH_M >= 2:
            p1 += qf * x3_1[None, :]
        if BATCH_M >= 4:
            p2 += qf * x3_2[None, :]
            p3 += qf * x3_3[None, :]

        qf = (((w >> 16) & 0xF) - 8).to(tl.float16)
        p0 += qf * x4_0[None, :]
        if BATCH_M >= 2:
            p1 += qf * x4_1[None, :]
        if BATCH_M >= 4:
            p2 += qf * x4_2[None, :]
            p3 += qf * x4_3[None, :]

        qf = (((w >> 20) & 0xF) - 8).to(tl.float16)
        p0 += qf * x5_0[None, :]
        if BATCH_M >= 2:
            p1 += qf * x5_1[None, :]
        if BATCH_M >= 4:
            p2 += qf * x5_2[None, :]
            p3 += qf * x5_3[None, :]

        qf = (((w >> 24) & 0xF) - 8).to(tl.float16)
        p0 += qf * x6_0[None, :]
        if BATCH_M >= 2:
            p1 += qf * x6_1[None, :]
        if BATCH_M >= 4:
            p2 += qf * x6_2[None, :]
            p3 += qf * x6_3[None, :]

        qf = (((w >> 28) & 0xF) - 8).to(tl.float16)
        p0 += qf * x7_0[None, :]
        if BATCH_M >= 2:
            p1 += qf * x7_1[None, :]
        if BATCH_M >= 4:
            p2 += qf * x7_2[None, :]
            p3 += qf * x7_3[None, :]

        # Reduce 4 words per group-32 in FP16, then scale and accumulate outer K in FP32.
        p0_g = tl.sum(tl.reshape(p0, (BN, GROUPS, 4)), axis=2).to(tl.float32)
        acc0_g += p0_g * s_tile
        if BATCH_M >= 2:
            p1_g = tl.sum(tl.reshape(p1, (BN, GROUPS, 4)), axis=2).to(tl.float32)
            acc1_g += p1_g * s_tile
        if BATCH_M >= 4:
            p2_g = tl.sum(tl.reshape(p2, (BN, GROUPS, 4)), axis=2).to(tl.float32)
            p3_g = tl.sum(tl.reshape(p3, (BN, GROUPS, 4)), axis=2).to(tl.float32)
            acc2_g += p2_g * s_tile
            acc3_g += p3_g * s_tile

    acc0 = tl.sum(acc0_g, axis=1)
    tl.store(Y + n, acc0, mask=n_mask)
    if BATCH_M >= 2:
        acc1 = tl.sum(acc1_g, axis=1)
        if M > 1:
            tl.store(Y + 1 * stride_cm64 + n, acc1, mask=n_mask)
    if BATCH_M >= 4:
        acc2 = tl.sum(acc2_g, axis=1)
        acc3 = tl.sum(acc3_g, axis=1)
        if M > 2:
            tl.store(Y + 2 * stride_cm64 + n, acc2, mask=n_mask)
        if M > 3:
            tl.store(Y + 3 * stride_cm64 + n, acc3, mask=n_mask)
