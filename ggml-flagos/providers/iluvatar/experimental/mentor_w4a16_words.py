# Copyright (c) 2026 BAAI / FlagOS Contributors. All rights reserved.
#
# Experimental adaptation of kevinzs2048/FlagGems (release/mr100-w4a16-r2, commit 27dc16d)
# `src/flag_gems/fused/qwen4_w4a16_expert_word.py::_words` for ggml-flagos Iluvatar BI-V150
# Q4_0 (symmetric group-32 W4A16) dense & MoE small-batch decode (M = 1..4).
#
# Four minimal adaptations from upstream mentor `_words`:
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
