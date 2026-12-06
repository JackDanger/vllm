# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse latent MLA with a learnable sink for HYV4 Flash on gfx906.

The latent cache row of a token is `[kv_c (kv_lora_rank) | k_pe (rope_dim)]`
in fp16. Each query row attends to the cache slots its top-k row names; live
slots are packed to the front of the row and `counts` says how many there are,
so the loop never reads a dead tail. Scores, the running max and the softmax
denominator stay in fp32; the sink enters the denominator as one more logit.
"""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _write_latent_cache_kernel(
    kv_c_ptr,
    k_pe_ptr,
    slots_ptr,
    cache_ptr,
    kv_c_stride,
    k_pe_stride,
    LORA: tl.constexpr,
    ROPE: tl.constexpr,
    BLOCK_LORA: tl.constexpr,
    BLOCK_ROPE: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots_ptr + token).to(tl.int64)
    if slot >= 0:
        row = cache_ptr + slot * (LORA + ROPE)
        lanes = tl.arange(0, BLOCK_LORA)
        kv_c = tl.load(kv_c_ptr + token * kv_c_stride + lanes, mask=lanes < LORA)
        tl.store(row + lanes, kv_c.to(cache_ptr.dtype.element_ty), mask=lanes < LORA)
        rope = tl.arange(0, BLOCK_ROPE)
        k_pe = tl.load(k_pe_ptr + token * k_pe_stride + rope, mask=rope < ROPE)
        tl.store(
            row + LORA + rope, k_pe.to(cache_ptr.dtype.element_ty), mask=rope < ROPE
        )


def write_latent_cache(
    kv_c: torch.Tensor, k_pe: torch.Tensor, slots: torch.Tensor, cache: torch.Tensor
) -> None:
    """Store each token's `[kv_c | k_pe]` at its cache slot; slot < 0 skips it.

    Args:
        kv_c: `[T, lora]` normalized latent.
        k_pe: `[T, rope]` rotated key position part (any trailing unit dims).
        slots: `[>= T]` int slot of each token.
        cache: `[blocks, block_size, lora + rope]` latent cache.
    """
    num_tokens = kv_c.shape[0]
    if num_tokens == 0:
        return
    k_pe = k_pe.reshape(num_tokens, -1)
    lora, rope = kv_c.shape[1], k_pe.shape[1]
    assert cache.shape[-1] == lora + rope and cache.is_contiguous()
    assert kv_c.stride(1) == 1 and k_pe.stride(1) == 1
    _write_latent_cache_kernel[(num_tokens,)](
        kv_c,
        k_pe,
        slots,
        cache,
        kv_c.stride(0),
        k_pe.stride(0),
        LORA=lora,
        ROPE=rope,
        BLOCK_LORA=triton.next_power_of_2(lora),
        BLOCK_ROPE=triton.next_power_of_2(rope),
        num_warps=4,
    )


@triton.jit
def _sparse_mla_kernel(
    q_ptr,
    cache_ptr,
    indices_ptr,
    counts_ptr,
    sinks_ptr,
    out_ptr,
    q_stride_t,
    q_stride_h,
    indices_stride,
    out_stride_t,
    out_stride_h,
    scale,
    HEADS: tl.constexpr,
    LORA: tl.constexpr,
    ROPE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_SINKS: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    head_mask = head < HEADS
    lora = tl.arange(0, LORA)
    rope = tl.arange(0, ROPE)
    q_row = q_ptr + token * q_stride_t + head[:, None] * q_stride_h
    q_lat = tl.load(q_row + lora[None, :], mask=head_mask[:, None], other=0.0)
    q_pe = tl.load(q_row + LORA + rope[None, :], mask=head_mask[:, None], other=0.0)

    if HAS_SINKS:
        m_i = tl.load(sinks_ptr + head, mask=head_mask, other=0.0).to(tl.float32)
        l_i = tl.full((BLOCK_H,), 1.0, tl.float32)
    else:
        m_i = tl.full((BLOCK_H,), float("-inf"), tl.float32)
        l_i = tl.zeros((BLOCK_H,), tl.float32)
    acc = tl.zeros((BLOCK_H, LORA), tl.float32)

    count = tl.load(counts_ptr + token)
    columns = tl.arange(0, BLOCK_N)
    for start in range(0, count, BLOCK_N):
        live = start + columns < count
        slot = tl.load(
            indices_ptr + token * indices_stride + start + columns, mask=live, other=-1
        )
        live = live & (slot >= 0)
        row = cache_ptr + tl.maximum(slot, 0).to(tl.int64)[:, None] * (LORA + ROPE)
        kv_lat = tl.load(row + lora[None, :], mask=live[:, None], other=0.0)
        kv_pe = tl.load(row + LORA + rope[None, :], mask=live[:, None], other=0.0)
        scores = tl.dot(q_lat, tl.trans(kv_lat)) + tl.dot(q_pe, tl.trans(kv_pe))
        scores = tl.where(live[None, :], scores * scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(kv_lat.dtype), kv_lat)
        m_i = m_new

    l_i = tl.where(l_i > 0, l_i, 1.0)
    out = acc / l_i[:, None]
    tl.store(
        out_ptr + token * out_stride_t + head[:, None] * out_stride_h + lora[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=head_mask[:, None],
    )


def sparse_mla(
    q: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    counts: torch.Tensor,
    sinks: torch.Tensor | None,
    scale: float,
    lora: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Latent attention of each query row over its selected cache slots.

    Args:
        q: `[T, H, lora + rope]` absorbed queries (latent part, then rope part).
        cache: `[blocks, block_size, lora + rope]` latent cache.
        indices: `[T, K]` global cache slots, live ones packed to the front.
        counts: `[T]` int32 live slots per row.
        sinks: `[H]` fp32 learnable sink logits, or None.
        scale: softmax scale applied to the raw dot products.
        lora: width of the latent part.
        out: optional `[T, H, lora]` output.

    Returns:
        `[T, H, lora]` attention-weighted latent values.
    """
    num_tokens, heads, width = q.shape
    rope = width - lora
    assert cache.shape[-1] == width and q.stride(2) == 1 and indices.stride(1) == 1
    assert lora == triton.next_power_of_2(lora) and rope == triton.next_power_of_2(rope)
    if out is None:
        out = q.new_empty((num_tokens, heads, lora))
    if num_tokens == 0:
        return out
    block_h = 16
    _sparse_mla_kernel[(num_tokens, triton.cdiv(heads, block_h))](
        q,
        cache,
        indices,
        counts,
        sinks if sinks is not None else q,
        out,
        q.stride(0),
        q.stride(1),
        indices.stride(0),
        out.stride(0),
        out.stride(1),
        scale,
        HEADS=heads,
        LORA=lora,
        ROPE=rope,
        BLOCK_H=block_h,
        BLOCK_N=32,
        HAS_SINKS=sinks is not None,
        num_warps=4,
    )
    return out


def sparse_mla_reference(q, cache, indices, counts, sinks, scale, lora):
    """fp32 torch reference of `sparse_mla`, one row at a time."""
    flat = cache.reshape(-1, cache.shape[-1]).float()
    out = torch.zeros(q.shape[0], q.shape[1], lora, device=q.device)
    for t in range(q.shape[0]):
        slots = indices[t, : int(counts[t])].long()
        slots = slots[slots >= 0]
        kv = flat[slots]
        scores = (q[t].float() @ kv.T) * scale
        if sinks is not None:
            scores = torch.cat((scores, sinks.float()[:, None]), 1)
        probs = scores.softmax(-1)[:, : kv.shape[0]]
        out[t] = probs @ kv[:, :lora]
    return out
