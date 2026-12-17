# Copyright (c) 2026 BAAI / FlagOS Contributors. All rights reserved.
#
# Masked Split-KV decode FlashAttention pair for ggml-flagos Iluvatar BI-V150:
#   - Stage 1: masked_attn_decode_splitk_kernel
#       Grid: (SPLIT_K, Q_CTX * Z * q_head_num, 1)  [grid_mode = "attn_masked_decode_2d"]
#   - Stage 2: masked_attn_decode_reduce_kernel
#       Grid: (Q_CTX * Z * q_head_num, 1, 1)       [grid_mode = "attn_masked_reduce_1d"]
#
# Design goals:
#   1. Supports Q_CTX = 1..8 (covering llama-server c = 1, 2, 4 unified-KV decode)
#      with arbitrary attn_mask (f16/f32) or unmasked (HAS_ATTN_MASK = False).
#   2. Direct FP32 Q input and FP32 Out output (zero Q F32->F16 cast, zero LOG2E mask pre-scale).
#   3. Skips fully masked (-inf) KV tiles before loading K/V from HBM (2x HBM savings on c = 2).
#   4. NaN-safe online softmax & split reduction (guards all exp inputs against -inf to avoid
#      CoreX BI-V150 LLVM exp(-inf) mis-folding).

import triton
import triton.language as tl


@triton.jit
def masked_attn_decode_splitk_kernel(
    Q,
    K,
    V,
    Mask,
    sm_scale,
    Out_partial,
    L_partial,
    M_partial,
    stride_q_b,
    stride_q_h,
    stride_q_s,
    stride_k_b,
    stride_k_h,
    stride_k_s,
    stride_v_b,
    stride_v_h,
    stride_v_s,
    stride_m_b,
    stride_m_h,
    stride_m_q,
    stride_m_kv,
    Z,
    q_head_num,
    Q_CTX,
    KV_CTX,
    GROUP_HEAD: tl.constexpr,
    SPLIT_K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    HAS_ATTN_MASK: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_qh = tl.program_id(1)

    qh_total = Z * q_head_num
    q_idx = pid_qh // qh_total
    rem = pid_qh % qh_total
    batch_id = rem // q_head_num
    head_id = rem % q_head_num
    kv_head_id = head_id // GROUP_HEAD

    if q_idx < Q_CTX:
        d_offs = tl.arange(0, HEAD_DIM)
        q_base = (
            batch_id.to(tl.int64) * stride_q_b
            + head_id.to(tl.int64) * stride_q_h
            + q_idx.to(tl.int64) * stride_q_s
        )
        q = tl.load(Q + q_base + d_offs).to(tl.float32)

        k_base = batch_id.to(tl.int64) * stride_k_b + kv_head_id.to(tl.int64) * stride_k_h
        v_base = batch_id.to(tl.int64) * stride_v_b + kv_head_id.to(tl.int64) * stride_v_h
        if HAS_ATTN_MASK:
            m_base = (
                batch_id.to(tl.int64) * stride_m_b
                + head_id.to(tl.int64) * stride_m_h
                + q_idx.to(tl.int64) * stride_m_q
            )

        n_tiles = tl.cdiv(KV_CTX, BLOCK_KV)
        tiles_per_split = tl.cdiv(n_tiles, SPLIT_K)
        t_start = tl.minimum(pid_s * tiles_per_split, n_tiles)
        t_end = tl.minimum(t_start + tiles_per_split, n_tiles)

        m_i = tl.full((), -float("inf"), dtype=tl.float32)
        l_i = tl.full((), 0.0, dtype=tl.float32)
        acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)

        for tb in range(t_start, t_end):
            kv_offs = tb * BLOCK_KV + tl.arange(0, BLOCK_KV)
            kv_mask = kv_offs < KV_CTX
            if HAS_ATTN_MASK:
                m_val = tl.load(
                    Mask + m_base + kv_offs.to(tl.int64) * stride_m_kv,
                    mask=kv_mask,
                    other=-float("inf"),
                ).to(tl.float32)
                if tl.max(m_val, axis=0) > -1e30:
                    k_ptrs = (
                        K
                        + k_base
                        + kv_offs[:, None].to(tl.int64) * stride_k_s
                        + d_offs[None, :]
                    )
                    k = tl.load(k_ptrs, mask=kv_mask[:, None], other=0.0).to(tl.float32)
                    scores = tl.sum(k * q[None, :], axis=1) * sm_scale + m_val
                    scores = tl.where(kv_mask, scores, -float("inf"))
                    tile_max = tl.max(scores, axis=0)
                    if tile_max > -1e30:
                        m_new = tl.maximum(m_i, tile_max)
                        m_diff = tl.where(m_i > -1e30, m_i - m_new, 0.0)
                        alpha = tl.where(m_i > -1e30, tl.exp(m_diff), 0.0)
                        s_diff = tl.where(scores > -1e30, scores - m_new, 0.0)
                        p = tl.where(scores > -1e30, tl.exp(s_diff), 0.0)
                        v_ptrs = (
                            V
                            + v_base
                            + kv_offs[:, None].to(tl.int64) * stride_v_s
                            + d_offs[None, :]
                        )
                        v = tl.load(v_ptrs, mask=kv_mask[:, None], other=0.0).to(tl.float32)
                        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
                        l_i = l_i * alpha + tl.sum(p, axis=0)
                        m_i = m_new
            else:
                k_ptrs = (
                    K
                    + k_base
                    + kv_offs[:, None].to(tl.int64) * stride_k_s
                    + d_offs[None, :]
                )
                k = tl.load(k_ptrs, mask=kv_mask[:, None], other=0.0).to(tl.float32)
                scores = tl.sum(k * q[None, :], axis=1) * sm_scale
                scores = tl.where(kv_mask, scores, -float("inf"))
                tile_max = tl.max(scores, axis=0)
                if tile_max > -1e30:
                    m_new = tl.maximum(m_i, tile_max)
                    m_diff = tl.where(m_i > -1e30, m_i - m_new, 0.0)
                    alpha = tl.where(m_i > -1e30, tl.exp(m_diff), 0.0)
                    s_diff = tl.where(scores > -1e30, scores - m_new, 0.0)
                    p = tl.where(scores > -1e30, tl.exp(s_diff), 0.0)
                    v_ptrs = (
                        V
                        + v_base
                        + kv_offs[:, None].to(tl.int64) * stride_v_s
                        + d_offs[None, :]
                    )
                    v = tl.load(v_ptrs, mask=kv_mask[:, None], other=0.0).to(tl.float32)
                    acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
                    l_i = l_i * alpha + tl.sum(p, axis=0)
                    m_i = m_new

        partial_slot = pid_qh.to(tl.int64) * SPLIT_K + pid_s.to(tl.int64)
        tl.store(Out_partial + partial_slot * HEAD_DIM + d_offs, acc)
        tl.store(L_partial + partial_slot, l_i)
        tl.store(M_partial + partial_slot, m_i)


@triton.jit
def masked_attn_decode_gqa_splitk_kernel(
    Q,
    K,
    V,
    Mask,
    sm_scale,
    Out_partial,
    L_partial,
    M_partial,
    stride_q_b,
    stride_q_h,
    stride_q_s,
    stride_k_b,
    stride_k_h,
    stride_k_s,
    stride_v_b,
    stride_v_h,
    stride_v_s,
    stride_m_b,
    stride_m_q,
    stride_m_kv,
    Z,
    kv_head_num,
    Q_CTX,
    KV_CTX,
    GROUP_HEAD: tl.constexpr,
    SPLIT_K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    HAS_ATTN_MASK: tl.constexpr,
):
    """GQA-grouped Stage 1 masked Split-KV decode kernel (grid_mode = 'attn_masked_decode_gqa_2d').

    Grid: (SPLIT_K, Q_CTX * Z * kv_head_num, 1).
    Loads each K/V tile once per KV head and computes all GROUP_HEAD query heads via tl.dot
    (M_PAD = 16, K/V native fp16/bf16, FP32 accumulation), writing the same Out_partial /
    L_partial / M_partial layout consumed by masked_attn_decode_reduce_kernel.
    Requires broadcast mask (mask->ne[2] == 1) or HAS_ATTN_MASK == False.
    """
    pid_s = tl.program_id(0)
    pid_qkvh = tl.program_id(1)

    qkvh_total = Z * kv_head_num
    q_idx = pid_qkvh // qkvh_total
    rem = pid_qkvh % qkvh_total
    batch_id = rem // kv_head_num
    kv_head_id = rem % kv_head_num

    if q_idx < Q_CTX:
        kv_dtype = K.dtype.element_ty
        q_head_num = kv_head_num * GROUP_HEAD
        head_start = kv_head_id * GROUP_HEAD
        g_offs = tl.arange(0, 16)
        g_mask = g_offs < GROUP_HEAD
        d_offs = tl.arange(0, HEAD_DIM)

        q_ptrs = (
            Q
            + batch_id.to(tl.int64) * stride_q_b
            + (head_start + g_offs[:, None]).to(tl.int64) * stride_q_h
            + q_idx.to(tl.int64) * stride_q_s
            + d_offs[None, :]
        )
        q_low = tl.load(q_ptrs, mask=g_mask[:, None], other=0.0).to(kv_dtype)

        k_base = batch_id.to(tl.int64) * stride_k_b + kv_head_id.to(tl.int64) * stride_k_h
        v_base = batch_id.to(tl.int64) * stride_v_b + kv_head_id.to(tl.int64) * stride_v_h
        if HAS_ATTN_MASK:
            m_base = batch_id.to(tl.int64) * stride_m_b + q_idx.to(tl.int64) * stride_m_q

        n_tiles = tl.cdiv(KV_CTX, BLOCK_KV)
        tiles_per_split = tl.cdiv(n_tiles, SPLIT_K)
        t_start = tl.minimum(pid_s * tiles_per_split, n_tiles)
        t_end = tl.minimum(t_start + tiles_per_split, n_tiles)

        m_i = tl.full((16,), -float("inf"), dtype=tl.float32)
        l_i = tl.full((16,), 0.0, dtype=tl.float32)
        acc = tl.zeros((16, HEAD_DIM), dtype=tl.float32)

        for tb in range(t_start, t_end):
            kv_offs = tb * BLOCK_KV + tl.arange(0, BLOCK_KV)
            kv_mask = kv_offs < KV_CTX
            if HAS_ATTN_MASK:
                m_val = tl.load(
                    Mask + m_base + kv_offs.to(tl.int64) * stride_m_kv,
                    mask=kv_mask,
                    other=-float("inf"),
                ).to(tl.float32)
                if tl.max(m_val, axis=0) > -1e30:
                    k_ptrs = (
                        K
                        + k_base
                        + kv_offs[:, None].to(tl.int64) * stride_k_s
                        + d_offs[None, :]
                    )
                    k = tl.load(k_ptrs, mask=kv_mask[:, None], other=0.0).to(kv_dtype)
                    scores = tl.dot(q_low, tl.trans(k)).to(tl.float32) * sm_scale + m_val[None, :]
                    scores = tl.where(kv_mask[None, :], scores, -float("inf"))
                    tile_max = tl.max(scores, axis=1)
                    has_valid = tile_max > -1e30
                    m_new = tl.maximum(m_i, tile_max)
                    m_diff = tl.where((m_i > -1e30) & has_valid, m_i - m_new, 0.0)
                    alpha = tl.where(
                        (m_i > -1e30) & has_valid,
                        tl.exp(m_diff),
                        tl.where(has_valid, 0.0, 1.0),
                    )
                    s_diff = tl.where((scores > -1e30) & has_valid[:, None], scores - m_new[:, None], 0.0)
                    p = tl.where((scores > -1e30) & has_valid[:, None], tl.exp(s_diff), 0.0)
                    v_ptrs = (
                        V
                        + v_base
                        + kv_offs[:, None].to(tl.int64) * stride_v_s
                        + d_offs[None, :]
                    )
                    v = tl.load(v_ptrs, mask=kv_mask[:, None], other=0.0).to(kv_dtype)
                    pv = tl.dot(p.to(kv_dtype), v).to(tl.float32)
                    acc = acc * alpha[:, None] + pv
                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    m_i = tl.where(has_valid, m_new, m_i)
            else:
                k_ptrs = (
                    K
                    + k_base
                    + kv_offs[:, None].to(tl.int64) * stride_k_s
                    + d_offs[None, :]
                )
                k = tl.load(k_ptrs, mask=kv_mask[:, None], other=0.0).to(kv_dtype)
                scores = tl.dot(q_low, tl.trans(k)).to(tl.float32) * sm_scale
                scores = tl.where(kv_mask[None, :], scores, -float("inf"))
                tile_max = tl.max(scores, axis=1)
                has_valid = tile_max > -1e30
                m_new = tl.maximum(m_i, tile_max)
                m_diff = tl.where((m_i > -1e30) & has_valid, m_i - m_new, 0.0)
                alpha = tl.where(
                    (m_i > -1e30) & has_valid,
                    tl.exp(m_diff),
                    tl.where(has_valid, 0.0, 1.0),
                )
                s_diff = tl.where((scores > -1e30) & has_valid[:, None], scores - m_new[:, None], 0.0)
                p = tl.where((scores > -1e30) & has_valid[:, None], tl.exp(s_diff), 0.0)
                v_ptrs = (
                    V
                    + v_base
                    + kv_offs[:, None].to(tl.int64) * stride_v_s
                    + d_offs[None, :]
                )
                v = tl.load(v_ptrs, mask=kv_mask[:, None], other=0.0).to(kv_dtype)
                pv = tl.dot(p.to(kv_dtype), v).to(tl.float32)
                acc = acc * alpha[:, None] + pv
                l_i = l_i * alpha + tl.sum(p, axis=1)
                m_i = tl.where(has_valid, m_new, m_i)

        pid_qh = (q_idx * Z + batch_id) * q_head_num + head_start + g_offs
        partial_slot = pid_qh.to(tl.int64) * SPLIT_K + pid_s.to(tl.int64)
        tl.store(
            Out_partial + partial_slot[:, None] * HEAD_DIM + d_offs[None, :],
            acc,
            mask=g_mask[:, None],
        )
        tl.store(L_partial + partial_slot, l_i, mask=g_mask)
        tl.store(M_partial + partial_slot, m_i, mask=g_mask)


@triton.jit
def masked_attn_decode_reduce_kernel(
    Out_partial,
    L_partial,
    M_partial,
    Out,
    stride_o_b,
    stride_o_h,
    stride_o_s,
    Z,
    q_head_num,
    Q_CTX,
    SPLIT_K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid_qh = tl.program_id(0)

    qh_total = Z * q_head_num
    q_idx = pid_qh // qh_total
    rem = pid_qh % qh_total
    batch_id = rem // q_head_num
    head_id = rem % q_head_num

    if q_idx < Q_CTX:
        d_offs = tl.arange(0, HEAD_DIM)
        if SPLIT_K == 1:
            m_val = tl.load(M_partial + pid_qh.to(tl.int64))
            l_val = tl.load(L_partial + pid_qh.to(tl.int64))
            acc = tl.load(Out_partial + pid_qh.to(tl.int64) * HEAD_DIM + d_offs)
            valid = (m_val > -1e30) & (l_val > 0.0)
            inv_l = tl.where(valid, 1.0 / tl.where(valid, l_val, 1.0), 0.0)
            out = acc * inv_l
        else:
            s_offs = tl.arange(0, SPLIT_K)
            m_s = tl.load(M_partial + pid_qh.to(tl.int64) * SPLIT_K + s_offs)
            l_s = tl.load(L_partial + pid_qh.to(tl.int64) * SPLIT_K + s_offs)
            m_max = tl.max(m_s, axis=0)
            valid_s = (m_s > -1e30) & (m_max > -1e30)
            m_diff = tl.where(valid_s, m_s - m_max, 0.0)
            scale_s = tl.where(valid_s, tl.exp(m_diff), 0.0)
            l_sum = tl.sum(l_s * scale_s, axis=0)
            out_s = tl.load(
                Out_partial
                + (pid_qh.to(tl.int64) * SPLIT_K + s_offs[:, None].to(tl.int64)) * HEAD_DIM
                + d_offs[None, :]
            )
            acc = tl.sum(out_s * scale_s[:, None], axis=0)
            inv_l = tl.where(l_sum > 0.0, 1.0 / tl.where(l_sum > 0.0, l_sum, 1.0), 0.0)
            out = acc * inv_l

        out_base = (
            batch_id.to(tl.int64) * stride_o_b
            + head_id.to(tl.int64) * stride_o_h
            + q_idx.to(tl.int64) * stride_o_s
        )
        tl.store(Out + out_base + d_offs, out)


@triton.jit
def masked_attn_prefill_kernel(
    Q,
    K,
    V,
    Mask,
    sm_scale,
    Out,
    stride_q_b,
    stride_q_h,
    stride_q_s,
    stride_k_b,
    stride_k_h,
    stride_k_s,
    stride_v_b,
    stride_v_h,
    stride_v_s,
    stride_m_b,
    stride_m_h,
    stride_m_q,
    stride_m_kv,
    stride_o_b,
    stride_o_h,
    stride_o_s,
    Z,
    q_head_num,
    Q_CTX,
    KV_CTX,
    GROUP_HEAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_ATTN_MASK: tl.constexpr,
):
    """NaN-safe, tile-skipping prefill FlashAttention kernel (grid_mode = 'attn_fwd_2d').

    Grid: (cdiv(Q_CTX, BLOCK_M), Z * q_head_num, 1).
    - Accepts FP32 Q directly, casts to K/V dtype in registers, writes FP32 Out directly.
    - Accepts arbitrary K/V strides and F16/F32 Mask without LOG2E pre-scaling or row padding.
    - Skips any [BLOCK_M, BLOCK_N] KV tile whose mask entries are all <= -1e30 before loading K/V.
    - Guards all-'-inf' leading/partial/full query rows against (-inf) - (-inf) = NaN on BI-V150.
    """
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    batch_id = pid_bh // q_head_num
    head_id = pid_bh % q_head_num
    kv_head_id = head_id // GROUP_HEAD

    if batch_id < Z:
        kv_dtype = K.dtype.element_ty
        q_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        q_mask = q_offs < Q_CTX
        d_offs = tl.arange(0, HEAD_DIM)

        q_base = batch_id.to(tl.int64) * stride_q_b + head_id.to(tl.int64) * stride_q_h
        q_ptrs = Q + q_base + q_offs[:, None].to(tl.int64) * stride_q_s + d_offs[None, :]
        q_low = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0).to(kv_dtype)

        k_base = batch_id.to(tl.int64) * stride_k_b + kv_head_id.to(tl.int64) * stride_k_h
        v_base = batch_id.to(tl.int64) * stride_v_b + kv_head_id.to(tl.int64) * stride_v_h
        if HAS_ATTN_MASK:
            m_base = batch_id.to(tl.int64) * stride_m_b + head_id.to(tl.int64) * stride_m_h

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.full((BLOCK_M,), 0.0, dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

        for kv_start in range(0, KV_CTX, BLOCK_N):
            kv_offs = kv_start + tl.arange(0, BLOCK_N)
            kv_mask = kv_offs < KV_CTX
            if HAS_ATTN_MASK:
                m_ptrs = (
                    Mask
                    + m_base
                    + q_offs[:, None].to(tl.int64) * stride_m_q
                    + kv_offs[None, :].to(tl.int64) * stride_m_kv
                )
                m_val = tl.load(
                    m_ptrs,
                    mask=q_mask[:, None] & kv_mask[None, :],
                    other=-float("inf"),
                ).to(tl.float32)
                if tl.max(tl.max(m_val, axis=1), axis=0) > -1e30:
                    k_ptrs = K + k_base + kv_offs[:, None].to(tl.int64) * stride_k_s + d_offs[None, :]
                    k = tl.load(k_ptrs, mask=kv_mask[:, None], other=0.0).to(kv_dtype)
                    scores = tl.dot(q_low, tl.trans(k)).to(tl.float32) * sm_scale + m_val
                    scores = tl.where(q_mask[:, None] & kv_mask[None, :], scores, -float("inf"))
                    tile_max = tl.max(scores, axis=1)
                    has_valid = tile_max > -1e30
                    m_new = tl.maximum(m_i, tile_max)
                    m_diff = tl.where((m_i > -1e30) & has_valid, m_i - m_new, 0.0)
                    alpha = tl.where(
                        (m_i > -1e30) & has_valid,
                        tl.exp(m_diff),
                        tl.where(has_valid, 0.0, 1.0),
                    )
                    s_diff = tl.where((scores > -1e30) & has_valid[:, None], scores - m_new[:, None], 0.0)
                    p = tl.where((scores > -1e30) & has_valid[:, None], tl.exp(s_diff), 0.0)
                    v_ptrs = V + v_base + kv_offs[:, None].to(tl.int64) * stride_v_s + d_offs[None, :]
                    v = tl.load(v_ptrs, mask=kv_mask[:, None], other=0.0).to(kv_dtype)
                    pv = tl.dot(p.to(kv_dtype), v).to(tl.float32)
                    acc = acc * alpha[:, None] + pv
                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    m_i = tl.where(has_valid, m_new, m_i)
            else:
                k_ptrs = K + k_base + kv_offs[:, None].to(tl.int64) * stride_k_s + d_offs[None, :]
                k = tl.load(k_ptrs, mask=kv_mask[:, None], other=0.0).to(kv_dtype)
                scores = tl.dot(q_low, tl.trans(k)).to(tl.float32) * sm_scale
                scores = tl.where(q_mask[:, None] & kv_mask[None, :], scores, -float("inf"))
                tile_max = tl.max(scores, axis=1)
                has_valid = tile_max > -1e30
                m_new = tl.maximum(m_i, tile_max)
                m_diff = tl.where((m_i > -1e30) & has_valid, m_i - m_new, 0.0)
                alpha = tl.where(
                    (m_i > -1e30) & has_valid,
                    tl.exp(m_diff),
                    tl.where(has_valid, 0.0, 1.0),
                )
                s_diff = tl.where((scores > -1e30) & has_valid[:, None], scores - m_new[:, None], 0.0)
                p = tl.where((scores > -1e30) & has_valid[:, None], tl.exp(s_diff), 0.0)
                v_ptrs = V + v_base + kv_offs[:, None].to(tl.int64) * stride_v_s + d_offs[None, :]
                v = tl.load(v_ptrs, mask=kv_mask[:, None], other=0.0).to(kv_dtype)
                pv = tl.dot(p.to(kv_dtype), v).to(tl.float32)
                acc = acc * alpha[:, None] + pv
                l_i = l_i * alpha + tl.sum(p, axis=1)
                m_i = tl.where(has_valid, m_new, m_i)

        inv_l = tl.where(l_i > 0.0, 1.0 / tl.where(l_i > 0.0, l_i, 1.0), 0.0)
        out = acc * inv_l[:, None]

        o_base = batch_id.to(tl.int64) * stride_o_b + head_id.to(tl.int64) * stride_o_h
        o_ptrs = Out + o_base + q_offs[:, None].to(tl.int64) * stride_o_s + d_offs[None, :]
        tl.store(o_ptrs, out, mask=q_mask[:, None])


@triton.jit
def mask_tile_classify_v2_kernel(
    Mask,
    TileType,
    stride_m_q,
    Q_CTX,
    KV_CTX,
    N_KV_BLOCKS,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Classify each (BLOCK_M, BLOCK_N) mask tile into uint8: 0=SKIP, 1=ALL_ZERO, 2=PARTIAL.

    Grid (attn_mask_classify_2d): (cdiv(Q_CTX, BLOCK_M), cdiv(KV_CTX, BLOCK_N), 1).
    Assumes contiguous inner dim (stride_m_kv == 1) and i32 strides.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    valid = (offs_m[:, None] < Q_CTX) & (offs_n[None, :] < KV_CTX)
    vals = tl.load(
        Mask + offs_m[:, None] * stride_m_q + offs_n[None, :],
        mask=valid,
        other=0.0,
    ).to(tl.float32)
    any_valid = tl.sum(tl.where(valid & (vals > -1e30), 1, 0))
    any_nonzero = tl.sum(tl.where(valid & (vals != 0.0), 1, 0))
    full_kv = (pid_n * BLOCK_N + BLOCK_N) <= KV_CTX
    tt = tl.where(any_valid == 0, 0, tl.where((any_nonzero == 0) & full_kv, 1, 2)).to(tl.uint8)
    tl.store(TileType + pid_m * N_KV_BLOCKS + pid_n, tt)


@triton.jit
def mask_build_schedule_v2_kernel(
    TileType,
    ZeroRange,
    PartialIdx,
    N_KV_BLOCKS,
):
    """Find longest contiguous all-zero KV block run [best_s, best_e) and compact remaining active tiles.

    Grid (attn_mask_schedule_1d): (cdiv(Q_CTX, BLOCK_M), 1, 1).
    Stores (best_s, best_e, n_p) into ZeroRange[pid_m * 3 + 0..2] and compacted block indices
    into PartialIdx[pid_m * N_KV_BLOCKS + 0..n_p).
    """
    pid_m = tl.program_id(0)
    base = TileType + pid_m * N_KV_BLOCKS
    best_s = 0
    best_e = 0
    cur_s = 0
    in_run = 0
    for i in range(0, N_KV_BLOCKS):
        tt = tl.load(base + i)
        if tt == 1:
            if in_run == 0:
                cur_s = i
                in_run = 1
            cur_len = (i + 1) - cur_s
            if cur_len > (best_e - best_s):
                best_s = cur_s
                best_e = i + 1
        else:
            in_run = 0
    p_base = PartialIdx + pid_m * N_KV_BLOCKS
    n_p = 0
    for i in range(0, N_KV_BLOCKS):
        in_fast = (i >= best_s) & (i < best_e)
        if not in_fast:
            tt = tl.load(base + i)
            if tt != 0:
                tl.store(p_base + n_p, i)
                n_p += 1
    tl.store(ZeroRange + pid_m * 3 + 0, best_s)
    tl.store(ZeroRange + pid_m * 3 + 1, best_e)
    tl.store(ZeroRange + pid_m * 3 + 2, n_p)


@triton.jit
def masked_attn_prefill_v2_kernel(
    Q,
    K,
    V,
    Mask,
    sm_scale,
    ZeroRange,
    PartialIdx,
    Out,
    stride_q_h,
    stride_q_s,
    stride_k_h,
    stride_k_s,
    stride_v_h,
    stride_v_s,
    stride_m_q,
    stride_o_h,
    stride_o_s,
    Q_CTX,
    KV_CTX,
    N_KV_BLOCKS,
    GROUP_HEAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Scheduled dirKT + CoreX SME prefill FlashAttention v2 (grid_mode = 'attn_prefill_2d').

    Grid: (q_head_num, cdiv(Q_CTX, BLOCK_M), 1) (head-first for GQA L2 locality).
    Assumes Z == 1, broadcast mask, unit inner strides, i32 strides, and 16-divisible Q/K/V/Out outer strides.
    """
    pid_h = tl.program_id(0)
    pid_m = tl.program_id(1)
    kv_h = pid_h // GROUP_HEAD
    kv_dtype = K.dtype.element_ty
    log2e = 1.4426950408889634
    sm_scale_log2 = sm_scale * log2e

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)
    q_mask = offs_m < Q_CTX

    q = tl.load(
        Q + pid_h * stride_q_h + offs_m[:, None] * stride_q_s + offs_d[None, :],
        mask=q_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    q_scaled = (q * sm_scale_log2).to(kv_dtype)

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    k_base = K + kv_h * stride_k_h
    v_base = V + kv_h * stride_v_h
    step_k = BLOCK_N * stride_k_s
    step_v = BLOCK_N * stride_v_s

    z_start = tl.load(ZeroRange + pid_m * 3 + 0)
    z_end = tl.load(ZeroRange + pid_m * 3 + 1)
    n_p = tl.load(ZeroRange + pid_m * 3 + 2)
    z_count = z_end - z_start

    # Pass 1: tight unmasked contiguous run [z_start, z_end)
    # Scalar base advance preserves 2D vector contiguity and CoreX SME matching on kt_ptrs / v_ptrs.
    k_start = k_base + (z_start * BLOCK_N) * stride_k_s
    v_start = v_base + (z_start * BLOCK_N) * stride_v_s
    kt_ptrs = k_start + offs_n[None, :] * stride_k_s + offs_d[:, None]
    v_ptrs = v_start + offs_n[:, None] * stride_v_s + offs_d[None, :]
    for _ in range(0, z_count):
        kt = tl.load(kt_ptrs)
        qk = tl.dot(q_scaled, kt)
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        v = tl.load(v_ptrs)
        acc = acc * alpha[:, None]
        l_ij = tl.sum(p, axis=1)
        acc = tl.dot(p.to(kv_dtype), v, acc)
        l_i = l_i * alpha + l_ij
        m_i = m_ij
        kt_ptrs += step_k
        v_ptrs += step_v

    # Pass 2: compact partial/masked tiles (NaN-safe, handles arbitrary masks and odd KV_CTX)
    m_base = Mask + offs_m[:, None] * stride_m_q
    p_base = PartialIdx + pid_m * N_KV_BLOCKS
    for pi in range(0, n_p):
        blk_n = tl.load(p_base + pi)
        kn = blk_n * BLOCK_N + offs_n
        kn_mask = kn < KV_CTX
        bias = tl.load(
            m_base + kn[None, :],
            mask=q_mask[:, None] & kn_mask[None, :],
            other=-float("inf"),
        ).to(tl.float32)
        kt = tl.load(
            k_base + kn[None, :] * stride_k_s + offs_d[:, None],
            mask=kn_mask[None, :],
            other=0.0,
        )
        qk = tl.dot(q_scaled, kt) + bias * log2e
        qk = tl.where(kn_mask[None, :], qk, -float("inf"))
        tile_max = tl.max(qk, axis=1)
        has_valid = tile_max > -1e30
        m_new = tl.maximum(m_i, tile_max)
        m_diff = tl.where((m_i > -1e30) & has_valid, m_i - m_new, 0.0)
        alpha = tl.where(
            (m_i > -1e30) & has_valid,
            tl.math.exp2(m_diff),
            tl.where(has_valid, 0.0, 1.0),
        )
        s_diff = tl.where((qk > -1e30) & has_valid[:, None], qk - m_new[:, None], 0.0)
        p = tl.where((qk > -1e30) & has_valid[:, None], tl.math.exp2(s_diff), 0.0)
        v = tl.load(
            v_base + kn[:, None] * stride_v_s + offs_d[None, :],
            mask=kn_mask[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None]
        l_ij = tl.sum(p, axis=1)
        acc = tl.dot(p.to(kv_dtype), v, acc)
        l_i = l_i * alpha + l_ij
        m_i = tl.where(has_valid, m_new, m_i)

    inv_l = tl.where(l_i > 0.0, 1.0 / tl.where(l_i > 0.0, l_i, 1.0), 0.0)
    tl.store(
        Out + pid_h * stride_o_h + offs_m[:, None] * stride_o_s + offs_d[None, :],
        acc * inv_l[:, None],
        mask=q_mask[:, None],
    )
