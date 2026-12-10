# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse latent MLA with a learnable sink for HYV4 Flash on gfx906.

The latent cache row of a token is `[kv_c (kv_lora_rank) | k_pe (rope_dim)]`
in fp16. Each query row attends to the cache slots its top-k row names; live
slots are packed to the front of the row and `counts` says how many there are,
so the loop never reads a dead tail. Scores, the running max and the softmax
denominator stay in fp32; the sink enters the denominator as one more logit.
"""

import dataclasses

import torch

from vllm.triton_utils import tl, triton

from .sparse_mla_prefill import prefill_applies, sparse_mla_prefill


@triton.jit
def _write_latent_rows_kernel(
    kv_ptr,
    weight_ptr,
    positions_ptr,
    cos_sin_ptr,
    slots_ptr,
    cache_ptr,
    kv_stride,
    eps,
    max_position,
    LORA: tl.constexpr,
    HALF: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots_ptr + token).to(tl.int64)
    if slot >= 0:
        lanes = tl.arange(0, LORA)
        x = tl.load(kv_ptr + token * kv_stride + lanes).to(tl.float32)
        scale = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / LORA + eps)
        normed = (x * scale).to(tl.float16).to(tl.float32)
        weight = tl.load(weight_ptr + lanes).to(tl.float32)
        row = cache_ptr + slot * (LORA + 2 * HALF)
        tl.store(row + lanes, (normed * weight).to(cache_ptr.dtype.element_ty))
        pairs = tl.arange(0, HALF)
        position = tl.minimum(tl.load(positions_ptr + token), max_position - 1).to(tl.int64)
        cos = tl.load(cos_sin_ptr + position * 2 * HALF + pairs).to(tl.float32)
        sin = tl.load(cos_sin_ptr + position * 2 * HALF + HALF + pairs).to(tl.float32)
        pe = kv_ptr + token * kv_stride + LORA + 2 * pairs
        even = tl.load(pe).to(tl.float32)
        odd = tl.load(pe + 1).to(tl.float32)
        tl.store(row + LORA + 2 * pairs, (even * cos - odd * sin).to(cache_ptr.dtype.element_ty))
        tl.store(row + LORA + 2 * pairs + 1, (odd * cos + even * sin).to(cache_ptr.dtype.element_ty))


def write_latent_rows(
    kv: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
) -> None:
    """Store each token's latent cache row straight from `kv_a_proj`'s output.

    `kv` `[T, lora + rope]` holds the raw latent and the unrotated key RoPE part;
    the row written at the token's slot (slot < 0 skips it) is the latent
    RMS-normalized like vLLM's `rms_norm` (fp32 statistics, fp16 product with the
    weight), then the RoPE part rotated GPT-J style at the token's position
    from `cos_sin` (`[max_position, rope]`, cosines then sines).
    """
    num_tokens = kv.shape[0]
    if num_tokens == 0:
        return
    lora = norm_weight.shape[0]
    rope = kv.shape[1] - lora
    assert cache.shape[-1] == lora + rope and cache.is_contiguous() and kv.stride(1) == 1
    assert cos_sin.shape[1] == rope and cos_sin.is_contiguous()
    _write_latent_rows_kernel[(num_tokens,)](
        kv, norm_weight, positions, cos_sin, slots, cache, kv.stride(0), eps, cos_sin.shape[0],
        LORA=lora, HALF=rope // 2, num_warps=4,
    )


@triton.jit
def _rope_query_kernel(
    q_ptr,
    positions_ptr,
    cos_sin_ptr,
    out_ptr,
    q_stride_t,
    q_stride_h,
    out_stride_t,
    out_stride_h,
    max_position,
    NOPE: tl.constexpr,
    HEADS: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    heads = tl.arange(0, BLOCK_H)
    live = heads < HEADS
    pairs = tl.arange(0, HALF)
    position = tl.minimum(tl.load(positions_ptr + token), max_position - 1).to(tl.int64)
    cos = tl.load(cos_sin_ptr + position * 2 * HALF + pairs).to(tl.float32)[None, :]
    sin = tl.load(cos_sin_ptr + position * 2 * HALF + HALF + pairs).to(tl.float32)[None, :]
    source = q_ptr + token * q_stride_t + heads[:, None] * q_stride_h + NOPE + 2 * pairs[None, :]
    even = tl.load(source, mask=live[:, None], other=0.0).to(tl.float32)
    odd = tl.load(source + 1, mask=live[:, None], other=0.0).to(tl.float32)
    target = out_ptr + token * out_stride_t + heads[:, None] * out_stride_h + 2 * pairs[None, :]
    tl.store(target, (even * cos - odd * sin).to(out_ptr.dtype.element_ty), mask=live[:, None])
    tl.store(target + 1, (odd * cos + even * sin).to(out_ptr.dtype.element_ty), mask=live[:, None])


def rope_query(
    q: torch.Tensor, positions: torch.Tensor, cos_sin: torch.Tensor, nope: int, out: torch.Tensor
) -> None:
    """Rotate each head's trailing RoPE part of `q` `[T, H, nope + rope]` GPT-J
    style at the token's position into `out` `[T, H, rope]` (a column slice of
    the absorbed query is fine)."""
    num_tokens, heads, width = q.shape
    rope = width - nope
    assert q.stride(2) == 1 and out.stride(2) == 1 and out.shape == (num_tokens, heads, rope)
    if num_tokens == 0:
        return
    _rope_query_kernel[(num_tokens,)](
        q, positions, cos_sin, out, q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        cos_sin.shape[0], NOPE=nope, HEADS=heads, HALF=rope // 2,
        BLOCK_H=triton.next_power_of_2(heads), num_warps=2,
    )


@triton.jit
def _sparse_mla_kernel(
    q_ptr,
    cache_ptr,
    indices_ptr,
    counts_ptr,
    sinks_ptr,
    out_ptr,
    part_acc_ptr,
    part_ml_ptr,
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
    BLOCK_L: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    SPLITS: tl.constexpr,
):
    """One (row, head block, latent slice, split) program: full Q.K scores over
    the split's slots, P.V into its `BLOCK_L`-wide slice of the latent output.
    Q.K runs in `BLOCK_D`-wide column chunks and P.V per slice, so no dot
    operand holds a whole 576-wide row (on gfx906's FMA dot path those are
    replicated across lanes and spill); the first slice also writes the
    split's max and sum."""
    token = tl.program_id(0).to(tl.int64)
    slices: tl.constexpr = LORA // BLOCK_L
    head = (tl.program_id(1) // slices) * BLOCK_H + tl.arange(0, BLOCK_H)
    latent_slice = tl.program_id(1) % slices
    split = tl.program_id(2)
    head_mask = head < HEADS
    value = latent_slice * BLOCK_L + tl.arange(0, BLOCK_L)
    q_row = q_ptr + token * q_stride_t + head[:, None] * q_stride_h

    if HAS_SINKS and SPLITS == 1:
        m_i = tl.load(sinks_ptr + head, mask=head_mask, other=0.0).to(tl.float32)
        l_i = tl.full((BLOCK_H,), 1.0, tl.float32)
    else:
        m_i = tl.full((BLOCK_H,), float("-inf"), tl.float32)
        l_i = tl.zeros((BLOCK_H,), tl.float32)
    acc = tl.zeros((BLOCK_H, BLOCK_L), tl.float32)

    count = tl.load(counts_ptr + token)
    split_len = tl.cdiv(tl.cdiv(count, SPLITS), BLOCK_N) * BLOCK_N
    first = split * split_len
    last = tl.minimum(count, first + split_len)
    columns = tl.arange(0, BLOCK_N)
    for start in range(first, last, BLOCK_N):
        live = start + columns < last
        slot = tl.load(
            indices_ptr + token * indices_stride + start + columns, mask=live, other=-1
        )
        live = live & (slot >= 0)
        row = cache_ptr + tl.maximum(slot, 0).to(tl.int64)[:, None] * (LORA + ROPE)
        scores = tl.zeros((BLOCK_H, BLOCK_N), tl.float32)
        for chunk in range(0, LORA + ROPE, BLOCK_D):
            dims = chunk + tl.arange(0, BLOCK_D)
            q_chunk = tl.load(q_row + dims[None, :], mask=head_mask[:, None], other=0.0)
            kv_chunk = tl.load(row + dims[None, :], mask=live[:, None], other=0.0)
            scores += tl.dot(q_chunk, tl.trans(kv_chunk))
        scores = tl.where(live[None, :], scores * scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        alpha = tl.where(m_new == float("-inf"), 1.0, tl.exp(m_i - m_new))
        p = tl.exp(scores - m_new[:, None])
        p = tl.where(live[None, :], p, 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        kv_value = tl.load(row + value[None, :], mask=live[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(kv_value.dtype), kv_value)
        m_i = m_new

    if SPLITS == 1:
        l_i = tl.where(l_i > 0, l_i, 1.0)
        out = acc / l_i[:, None]
        tl.store(
            out_ptr + token * out_stride_t + head[:, None] * out_stride_h + value[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=head_mask[:, None],
        )
    else:
        part = (token * SPLITS + split) * HEADS + head
        tl.store(
            part_acc_ptr + part[:, None] * LORA + value[None, :],
            acc,
            mask=head_mask[:, None],
        )
        if latent_slice == 0:
            tl.store(part_ml_ptr + part * 2, m_i, mask=head_mask)
            tl.store(part_ml_ptr + part * 2 + 1, l_i, mask=head_mask)


@triton.jit
def _combine_splits_kernel(
    part_acc_ptr,
    part_ml_ptr,
    sinks_ptr,
    out_ptr,
    out_stride_t,
    out_stride_h,
    HEADS: tl.constexpr,
    LORA: tl.constexpr,
    SPLITS: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    lora = tl.program_id(2) * BLOCK_L + tl.arange(0, BLOCK_L)
    m_all = tl.full((), float("-inf"), tl.float32)
    if HAS_SINKS:
        sink = tl.load(sinks_ptr + head).to(tl.float32)
        m_all = tl.maximum(m_all, sink)
    for first in range(0, SPLITS, BLOCK_S):
        splits = first + tl.arange(0, BLOCK_S)
        part = (token * SPLITS + splits) * HEADS + head
        m = tl.load(part_ml_ptr + part * 2, mask=splits < SPLITS, other=float("-inf"))
        m_all = tl.maximum(m_all, tl.max(m, axis=0))
    total = tl.full((), 0.0, tl.float32)
    if HAS_SINKS:
        total = tl.where(m_all == float("-inf"), 0.0, tl.exp(sink - m_all))
    acc = tl.zeros((BLOCK_L,), tl.float32)
    for first in range(0, SPLITS, BLOCK_S):
        splits = first + tl.arange(0, BLOCK_S)
        live = splits < SPLITS
        part = (token * SPLITS + splits) * HEADS + head
        m = tl.load(part_ml_ptr + part * 2, mask=live, other=float("-inf"))
        l = tl.load(part_ml_ptr + part * 2 + 1, mask=live, other=0.0)
        weight = tl.where(m == float("-inf"), 0.0, tl.exp(m - m_all))
        total += tl.sum(l * weight, axis=0)
        part_acc = tl.load(
            part_acc_ptr + part[:, None] * LORA + lora[None, :], mask=live[:, None], other=0.0
        )
        acc += tl.sum(part_acc * weight[:, None], axis=0)
    out = acc / tl.where(total > 0, total, 1.0)
    tl.store(
        out_ptr + token * out_stride_t + head * out_stride_h + lora,
        out.to(out_ptr.dtype.element_ty),
    )


@dataclasses.dataclass(frozen=True)
class DecodeLaunch:
    """Split-K launch shape for batches of at most `DECODE_SPLIT_TOKENS` rows.

    One decode row has too few heads to fill an MI50's 60 CUs, so its slots are
    split until the batch issues about `programs` programs, never into more
    slices than one `block_n` tile each of the widest selection; each row
    divides its own live count evenly over the slices.
    """

    programs: int
    block_n: int
    block_l: int
    num_warps: int
    num_stages: int

    def splits(self, num_tokens: int, head_programs: int, width: int) -> int:
        wanted = max(1, self.programs // (num_tokens * head_programs))
        widest = triton.next_power_of_2(triton.cdiv(width, self.block_n))
        return min(triton.next_power_of_2(wanted), widest)


DECODE_SPLIT_TOKENS = 32
DECODE_LAUNCH = DecodeLaunch(programs=128, block_n=16, block_l=512, num_warps=2, num_stages=1)
PREFILL_BLOCK_N = 16
MLA_BLOCK_D = 64
COMBINE_BLOCK_S = 16
COMBINE_BLOCK_L = 128


def sparse_mla(
    q: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    counts: torch.Tensor,
    sinks: torch.Tensor | None,
    scale: float,
    lora: int,
    out: torch.Tensor | None = None,
    launch: DecodeLaunch | None = None,
) -> torch.Tensor:
    """Latent attention of each query row over its selected cache slots.

    Batches of at most `DECODE_SPLIT_TOKENS` rows split each row's slots into
    slices run in parallel and merged afterwards (`launch`, default
    `DECODE_LAUNCH`); larger batches have enough rows to fill the GPU one
    program per row, on `sparse_mla_prefill`'s v_dot2 kernel when it applies.

    Args:
        q: `[T, H, lora + rope]` absorbed queries (latent part, then rope part).
        cache: `[blocks, block_size, lora + rope]` latent cache.
        indices: `[T, K]` global cache slots, live ones packed to the front.
        counts: `[T]` int32 live slots per row.
        sinks: `[H]` fp32 learnable sink logits, or None.
        scale: softmax scale applied to the raw dot products.
        lora: width of the latent part.
        out: optional `[T, H, lora]` output.
        launch: decode split-K shape, for tuning.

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
    if num_tokens > DECODE_SPLIT_TOKENS and launch is None and prefill_applies(q, cache, out, lora):
        return sparse_mla_prefill(q, cache, indices, counts, sinks, scale, out)
    width_k = indices.shape[1]
    block_h = 16
    splits, block_n, block_l, num_warps, num_stages = 1, PREFILL_BLOCK_N, lora, 4, 1
    if num_tokens <= DECODE_SPLIT_TOKENS:
        launch = launch or DECODE_LAUNCH
        block_n, block_l = launch.block_n, launch.block_l
        num_warps, num_stages = launch.num_warps, launch.num_stages
    head_programs = triton.cdiv(heads, block_h) * (lora // block_l)
    if num_tokens <= DECODE_SPLIT_TOKENS:
        splits = launch.splits(num_tokens, head_programs, width_k)
    if splits > 1:
        part_acc = torch.empty(
            (num_tokens * splits * heads, lora), dtype=torch.float32, device=q.device
        )
        part_ml = torch.empty(
            (num_tokens * splits * heads, 2), dtype=torch.float32, device=q.device
        )
    else:
        part_acc = part_ml = out
    _sparse_mla_kernel[(num_tokens, head_programs, splits)](
        q,
        cache,
        indices,
        counts,
        sinks if sinks is not None else q,
        out,
        part_acc,
        part_ml,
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
        BLOCK_N=block_n,
        BLOCK_L=block_l,
        BLOCK_D=MLA_BLOCK_D,
        HAS_SINKS=sinks is not None,
        SPLITS=splits,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    if splits > 1:
        _combine_splits_kernel[(num_tokens, heads, triton.cdiv(lora, COMBINE_BLOCK_L))](
            part_acc,
            part_ml,
            sinks if sinks is not None else q,
            out,
            out.stride(0),
            out.stride(1),
            HEADS=heads,
            LORA=lora,
            SPLITS=splits,
            HAS_SINKS=sinks is not None,
            BLOCK_S=COMBINE_BLOCK_S,
            BLOCK_L=COMBINE_BLOCK_L,
            num_warps=2,
        )
    return out


@triton.jit
def _contiguous_pass(
    acc, m_i, l_i, q_row, cache_ptr, list_ptr, list_first, n_keys,
    low, position, row_mask, scale, value,
    LORA: tl.constexpr, ROPE: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    columns = tl.arange(0, BLOCK_N)
    for start in range(0, n_keys, BLOCK_N):
        live = start + columns < n_keys
        slot = tl.load(list_ptr + start + columns, mask=live, other=-1)
        live = live & (slot >= 0)
        key_position = list_first + start + columns
        row_live = (
            live[None, :]
            & (key_position[None, :] >= low[:, None])
            & (key_position[None, :] <= position[:, None])
            & row_mask[:, None]
        )
        key = cache_ptr + tl.maximum(slot, 0).to(tl.int64)[:, None] * (LORA + ROPE)
        scores = tl.zeros(row_live.shape, tl.float32)
        for chunk in range(0, LORA + ROPE, BLOCK_D):
            dims = chunk + tl.arange(0, BLOCK_D)
            q_chunk = tl.load(q_row + dims[None, :], mask=row_mask[:, None], other=0.0)
            kv_chunk = tl.load(key + dims[None, :], mask=live[:, None], other=0.0)
            scores += tl.dot(q_chunk, tl.trans(kv_chunk))
        scores = tl.where(row_live, scores * scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        alpha = tl.where(m_new == float("-inf"), 1.0, tl.exp(m_i - m_new))
        p = tl.where(row_live, tl.exp(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        kv_value = tl.load(key + value[None, :], mask=live[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(kv_value.dtype), kv_value)
        m_i = m_new
    return acc, m_i, l_i


@triton.jit
def _contiguous_mla_kernel(
    q_ptr,
    cache_ptr,
    indices_ptr,
    counts_ptr,
    positions_ptr,
    sinks_ptr,
    out_ptr,
    row_start,
    row_end,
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
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SINKS: tl.constexpr,
):
    """ROWS consecutive query rows x BLOCK_H heads share one pass over keys.

    Every row selects a contiguous run of positions ending at its own, so the
    group's keys are the first row's run before the last row's, then the last
    row's run; each row keeps only keys inside its own run. As in
    `_sparse_mla_kernel`, Q.K runs in `BLOCK_D` column chunks and each program
    accumulates one `BLOCK_L` slice of the latent output.
    """
    slices: tl.constexpr = LORA // BLOCK_L
    first_row = row_start + tl.program_id(0) * ROWS
    last_row = tl.minimum(first_row + ROWS, row_end) - 1
    m = tl.arange(0, ROWS * BLOCK_H)
    row = first_row + m // BLOCK_H
    head = (tl.program_id(1) // slices) * BLOCK_H + m % BLOCK_H
    value = (tl.program_id(1) % slices) * BLOCK_L + tl.arange(0, BLOCK_L)
    row_mask = (row <= last_row) & (head < HEADS)
    q_row = q_ptr + row.to(tl.int64)[:, None] * q_stride_t + head[:, None] * q_stride_h
    position = tl.load(positions_ptr + row, mask=row_mask, other=0)
    count = tl.load(counts_ptr + row, mask=row_mask, other=0)
    low = position - count + 1
    last_count = tl.load(counts_ptr + last_row)
    last_first = tl.load(positions_ptr + last_row) - last_count + 1
    first_count = tl.load(counts_ptr + first_row)
    first_first = tl.load(positions_ptr + first_row) - first_count + 1

    if HAS_SINKS:
        m_i = tl.load(sinks_ptr + head, mask=row_mask, other=0.0).to(tl.float32)
        l_i = tl.full((ROWS * BLOCK_H,), 1.0, tl.float32)
    else:
        m_i = tl.full((ROWS * BLOCK_H,), float("-inf"), tl.float32)
        l_i = tl.zeros((ROWS * BLOCK_H,), tl.float32)
    acc = tl.zeros((ROWS * BLOCK_H, BLOCK_L), tl.float32)
    acc, m_i, l_i = _contiguous_pass(
        acc, m_i, l_i, q_row, cache_ptr,
        indices_ptr + first_row.to(tl.int64) * indices_stride, first_first,
        tl.minimum(first_count, last_first - first_first),
        low, position, row_mask, scale, value, LORA, ROPE, BLOCK_N, BLOCK_D,
    )
    acc, m_i, l_i = _contiguous_pass(
        acc, m_i, l_i, q_row, cache_ptr,
        indices_ptr + last_row.to(tl.int64) * indices_stride, last_first, last_count,
        low, position, row_mask, scale, value, LORA, ROPE, BLOCK_N, BLOCK_D,
    )
    out = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]
    tl.store(
        out_ptr + row.to(tl.int64)[:, None] * out_stride_t + head[:, None] * out_stride_h
        + value[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=row_mask[:, None],
    )


@dataclasses.dataclass(frozen=True)
class ContiguousLaunch:
    """Launch shape of `contiguous_mla`: rows x heads per program, key tile,
    latent slice width and warps."""

    rows: int
    block_h: int
    block_n: int
    block_l: int
    num_warps: int


CONTIGUOUS_LAUNCH = ContiguousLaunch(rows=2, block_h=8, block_n=32, block_l=512, num_warps=4)


def contiguous_mla(
    q: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    counts: torch.Tensor,
    positions: torch.Tensor,
    segments: list[tuple[int, int]],
    sinks: torch.Tensor | None,
    scale: float,
    lora: int,
    out: torch.Tensor | None = None,
    launch: ContiguousLaunch | None = None,
) -> torch.Tensor:
    """`sparse_mla` for rows whose selections are contiguous runs ending at their
    own position (window or all-causal), as at prefill; on `sparse_mla_prefill`'s
    v_dot2 kernel, row by row, when it applies and no `launch` is given.

    Args:
        positions: `[T]` logical position of each row.
        segments: `(start, end)` row ranges, each within one request.
        launch: launch shape, for tuning.
    """
    num_tokens, heads, width = q.shape
    if out is None:
        out = q.new_empty((num_tokens, heads, lora))
    if launch is None and prefill_applies(q, cache, out, lora):
        return sparse_mla_prefill(q, cache, indices, counts, sinks, scale, out)
    launch = launch or CONTIGUOUS_LAUNCH
    block_h = min(launch.block_h, triton.next_power_of_2(heads))
    programs_per_rows = triton.cdiv(heads, block_h) * (lora // launch.block_l)
    for row_start, row_end in segments:
        if row_end <= row_start:
            continue
        _contiguous_mla_kernel[(triton.cdiv(row_end - row_start, launch.rows), programs_per_rows)](
            q, cache, indices, counts, positions,
            sinks if sinks is not None else q, out,
            row_start, row_end,
            q.stride(0), q.stride(1), indices.stride(0), out.stride(0), out.stride(1),
            scale,
            HEADS=heads, LORA=lora, ROPE=width - lora, BLOCK_H=block_h, ROWS=launch.rows,
            BLOCK_N=launch.block_n, BLOCK_L=launch.block_l, BLOCK_D=MLA_BLOCK_D,
            HAS_SINKS=sinks is not None, num_warps=launch.num_warps,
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
