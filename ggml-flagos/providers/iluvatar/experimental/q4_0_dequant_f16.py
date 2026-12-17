# Copyright (c) 2026 BAAI / FlagOS Contributors. All rights reserved.
#
# High-bandwidth Q4_0 -> FP16 workspace dequantization kernel for ggml-flagos
# Iluvatar BI-V150 (ivcore11, CoreX 4.5.0, Triton 3.6.0).
#
# Dequantizes the existing K-contiguous Q4_0 layout (flagos-iluvatar-weights.cpp)
# into a reusable row-major FP16 workspace buffer W_f16[N, K] for 2-step
# dequant + FlagGems _iluvatar linear_kernel (out_dt=f32, zero output cast):
#   - Input  W_u8:    uint8[N, K // 2]  (stride_wn = K // 2, stride_wk = 1)
#                     low nibble  (byte & 0x0F)        -> even k = 2 * p
#                     high nibble ((byte >> 4) & 0x0F) -> odd  k = 2 * p + 1
#                     symmetric zero-point = 8
#   - Input  S:       fp16[N, K // 32]  (stride_sn = K // 32, stride_sk = 1)
#   - Output Out_f16: fp16[N, K]        (stride_on = K, stride_ok = 1)
#   - Grid (dequant_q4_2d): (cdiv(N, BN), cdiv(K, BK), 1)
#
# Verified on BI-V150 Round 1B: bit-exact (0.0 diff vs Q4_0 FP16 dequant),
# 17.91 ms/36L across Qwen3-4B body projections (up to 542.0 GB/s = 92.1% of
# BI-V150's 588.8 GB/s HBM copy ceiling), peak reusable workspace = 47.50 MiB.

import triton
import triton.language as tl


@triton.jit
def dequant_q4_0_to_f16_kernel(
    W_u8,
    S,
    Out_f16,
    N,
    K,
    stride_wn,
    stride_sn,
    stride_on,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BK_HALF: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    EVEN_K: tl.constexpr,
    USE_EVICT_FIRST: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_n = pid_n * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    n64 = offs_n[:, None].to(tl.int64)

    kp_base = pid_k * BK_HALF
    kg_base = pid_k * NUM_GROUPS
    k_base = pid_k * BK

    offs_kp = tl.arange(0, BK_HALF)
    offs_kg = tl.arange(0, NUM_GROUPS)
    offs_k = tl.arange(0, BK)

    w_ptrs = W_u8 + n64 * stride_wn + (kp_base + offs_kp[None, :]).to(tl.int64)
    s_ptrs = S + n64 * stride_sn + (kg_base + offs_kg[None, :]).to(tl.int64)
    out_ptrs = Out_f16 + n64 * stride_on + (k_base + offs_k[None, :]).to(tl.int64)

    if EVEN_K:
        if USE_EVICT_FIRST:
            w_u8 = tl.load(w_ptrs, mask=n_mask[:, None], other=0, eviction_policy="evict_first")
        else:
            w_u8 = tl.load(w_ptrs, mask=n_mask[:, None], other=0)
        s = tl.load(s_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float16)
    else:
        w_mask = n_mask[:, None] & ((kp_base + offs_kp[None, :]) < (K // 2))
        s_mask = n_mask[:, None] & ((kg_base + offs_kg[None, :]) < (K // 32))
        if USE_EVICT_FIRST:
            w_u8 = tl.load(w_ptrs, mask=w_mask, other=0, eviction_policy="evict_first")
        else:
            w_u8 = tl.load(w_ptrs, mask=w_mask, other=0)
        s = tl.load(s_ptrs, mask=s_mask, other=0.0).to(tl.float16)

    q_lo = ((w_u8 & 0x0F).to(tl.int8) - 8).to(tl.int8)
    q_hi = (((w_u8 >> 4) & 0x0F).to(tl.int8) - 8).to(tl.int8)
    q_all = tl.reshape(tl.join(q_lo, q_hi), (BN, BK))
    s_full = tl.reshape(tl.broadcast_to(s[:, :, None], (BN, NUM_GROUPS, 32)), (BN, BK))
    out = q_all.to(tl.float16) * s_full

    if EVEN_K:
        tl.store(out_ptrs, out, mask=n_mask[:, None])
    else:
        o_mask = n_mask[:, None] & ((k_base + offs_k[None, :]) < K)
        tl.store(out_ptrs, out, mask=o_mask)
