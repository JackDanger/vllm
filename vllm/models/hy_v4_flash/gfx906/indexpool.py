# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""IndexPool cache writes, group pooling, scoring and selection on gfx906.

Every row of a batch is handled by its own slot and position alone, with no
host-side batch bookkeeping, so prefill, decode and CUDA-graph replays of
decode run the same kernels and write identical cache rows. A row whose slot
is negative (CUDA-graph padding) writes nothing and selects nothing.

Pooled keys are computed in a channel order that puts the rotary half's even
channels before its odd ones, which is the order the indexer RoPE produces,
so the rotation needs no shuffle; `PoolWeights` holds the weights permuted to
match.
"""

from dataclasses import dataclass

import torch

from vllm.triton_utils import tl, triton

INDEX_DIM = 128
POOL_K_CHUNK = 64
POOL_WARPS = 1
NOPE_DIM = 64
HALF_ROPE = 32


@triton.jit
def _write_keys_kernel(keys_ptr, slots_ptr, rows_ptr, keys_stride, rows_stride, DIM: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots_ptr + token).to(tl.int64)
    if slot >= 0:
        lanes = tl.arange(0, DIM)
        key = tl.load(keys_ptr + token * keys_stride + lanes)
        tl.store(rows_ptr + slot * rows_stride + lanes, key.to(rows_ptr.dtype.element_ty))


def write_keys(keys: torch.Tensor, slots: torch.Tensor, rows: torch.Tensor) -> None:
    """Store each token's raw indexer key in the first half of its cache row."""
    num_tokens = keys.shape[0]
    if num_tokens == 0:
        return
    assert keys.shape[1] == INDEX_DIM and keys.stride(1) == 1 and rows.stride(1) == 1
    _write_keys_kernel[(num_tokens,)](
        keys, slots, rows, keys.stride(0), rows.stride(0), DIM=INDEX_DIM, num_warps=1
    )


@dataclass
class PoolWeights:
    """Group-pooling weights, transposed to `[in, out]` and permuted to the
    pooled key's `[nope | rope even | rope odd]` channel order."""

    value: torch.Tensor
    gate: torch.Tensor
    ape: torch.Tensor
    norm: torch.Tensor
    inverse_frequency: torch.Tensor

    @classmethod
    def build(cls, value_weight, gate_weight, ape, norm_weight, inverse_frequency):
        rope = torch.arange(NOPE_DIM, INDEX_DIM, device=value_weight.device)
        order = torch.cat(
            (torch.arange(NOPE_DIM, device=value_weight.device), rope[0::2], rope[1::2])
        )
        return cls(
            value=value_weight.float().t()[:, order].contiguous(),
            gate=gate_weight.float().t()[:, order].contiguous(),
            ape=ape.float()[:, order].contiguous(),
            norm=norm_weight.float()[order].contiguous(),
            inverse_frequency=inverse_frequency.float().to(value_weight.device).contiguous(),
        )


@triton.jit
def _project(raw_ptr, member_slots, weight_ptr, columns, rows_stride, DIM: tl.constexpr, WIDTH: tl.constexpr,
             K_CHUNK: tl.constexpr):
    acc = tl.zeros((4, WIDTH), tl.float32)
    for k0 in range(0, DIM, K_CHUNK):
        depth = k0 + tl.arange(0, K_CHUNK)
        x = tl.load(raw_ptr + member_slots[:, None] * rows_stride + depth[None, :]).to(tl.float32)
        w = tl.load(weight_ptr + depth[:, None] * DIM + columns[None, :])
        acc += tl.sum(x[:, :, None] * w[None, :, :], axis=1)
    return acc


@triton.jit
def _pool_part(raw_ptr, member_slots, value_ptr, gate_ptr, ape_ptr, columns, rows_stride,
               DIM: tl.constexpr, WIDTH: tl.constexpr, K_CHUNK: tl.constexpr):
    values = _project(raw_ptr, member_slots, value_ptr, columns, rows_stride, DIM, WIDTH, K_CHUNK)
    gates = _project(raw_ptr, member_slots, gate_ptr, columns, rows_stride, DIM, WIDTH, K_CHUNK)
    members = tl.arange(0, 4)
    gates += tl.load(ape_ptr + members[:, None] * DIM + columns[None, :])
    gates = gates - tl.max(gates, axis=0)[None, :]
    weights = tl.exp(gates)
    return tl.sum(values * weights, axis=0) / tl.sum(weights, axis=0)


@triton.jit
def _pool_groups_kernel(
    rows_ptr,
    slots_ptr,
    positions_ptr,
    requests_ptr,
    block_table_ptr,
    value_ptr,
    gate_ptr,
    ape_ptr,
    norm_ptr,
    inverse_ptr,
    rows_stride,
    block_table_stride,
    block_size,
    eps,
    RATIO: tl.constexpr,
    DIM: tl.constexpr,
    NOPE: tl.constexpr,
    HALF: tl.constexpr,
    K_CHUNK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots_ptr + token).to(tl.int64)
    position = tl.load(positions_ptr + token).to(tl.int64)
    if (slot >= 0) & ((position + 1) % RATIO == 0):
        request = tl.load(requests_ptr + token).to(tl.int64)
        first = position + 1 - RATIO
        member = first + tl.arange(0, RATIO)
        block = tl.load(block_table_ptr + request * block_table_stride + member // block_size)
        member_slots = block.to(tl.int64) * block_size + member % block_size
        nope_cols = tl.arange(0, NOPE)
        even_cols = NOPE + tl.arange(0, HALF)
        odd_cols = NOPE + HALF + tl.arange(0, HALF)
        nope = _pool_part(rows_ptr, member_slots, value_ptr, gate_ptr, ape_ptr, nope_cols,
                          rows_stride, DIM, NOPE, K_CHUNK)
        even = _pool_part(rows_ptr, member_slots, value_ptr, gate_ptr, ape_ptr, even_cols,
                          rows_stride, DIM, HALF, K_CHUNK)
        odd = _pool_part(rows_ptr, member_slots, value_ptr, gate_ptr, ape_ptr, odd_cols,
                         rows_stride, DIM, HALF, K_CHUNK)
        square = tl.sum(nope * nope, axis=0) + tl.sum(even * even, axis=0) + tl.sum(odd * odd, axis=0)
        scale = 1.0 / tl.sqrt(square / DIM + eps)
        nope = nope * scale * tl.load(norm_ptr + nope_cols)
        even = even * scale * tl.load(norm_ptr + even_cols)
        odd = odd * scale * tl.load(norm_ptr + odd_cols)
        angle = first.to(tl.float32) * tl.load(inverse_ptr + tl.arange(0, HALF))
        cos, sin = tl.cos(angle), tl.sin(angle)
        out = rows_ptr + slot * rows_stride + DIM
        tl.store(out + nope_cols, nope.to(rows_ptr.dtype.element_ty))
        tl.store(out + even_cols, (even * cos - odd * sin).to(rows_ptr.dtype.element_ty))
        tl.store(out + odd_cols, (odd * cos + even * sin).to(rows_ptr.dtype.element_ty))


def pool_completed_groups(
    rows: torch.Tensor,
    slots: torch.Tensor,
    positions: torch.Tensor,
    requests: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    weights: PoolWeights,
    ratio: int,
    eps: float,
) -> None:
    """Write the pooled key of every group a row of this batch completes.

    A row at position `p` with `(p + 1) % ratio == 0` completes the group of
    positions `p + 1 - ratio .. p`; its pooled key (gated softmax pool of the
    members' raw keys, RMS-normalized, rotated at the group's first position)
    goes in the second half of the row's own cache row. Members written by
    earlier rows of the same batch must already be in the cache.
    """
    num_tokens = slots.shape[0]
    if num_tokens == 0:
        return
    assert rows.shape[1] >= 2 * INDEX_DIM and ratio == 4
    _pool_groups_kernel[(num_tokens,)](
        rows, slots, positions, requests, block_table,
        weights.value, weights.gate, weights.ape, weights.norm, weights.inverse_frequency,
        rows.stride(0), block_table.stride(0), block_size, eps,
        RATIO=ratio, DIM=INDEX_DIM, NOPE=NOPE_DIM, HALF=HALF_ROPE, K_CHUNK=POOL_K_CHUNK, num_warps=POOL_WARPS,
    )


@triton.jit
def _score_kernel(
    query_ptr,
    weights_ptr,
    rows_ptr,
    slots_ptr,
    positions_ptr,
    requests_ptr,
    block_table_ptr,
    logits_ptr,
    rows_stride,
    block_table_stride,
    block_size,
    logits_stride,
    width,
    budget,
    RATIO: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1) * BLOCK_G + tl.arange(0, BLOCK_G)
    slot = tl.load(slots_ptr + token)
    position = tl.load(positions_ptr + token).to(tl.int64)
    upper = tl.where(slot >= 0, position // RATIO, 0)
    live = group < upper
    logits = tl.full((BLOCK_G,), float("-inf"), tl.float32)
    if (upper > budget) & (tl.program_id(1) * BLOCK_G < upper):
        request = tl.load(requests_ptr + token).to(tl.int64)
        last = group.to(tl.int64) * RATIO + RATIO - 1
        block = tl.load(
            block_table_ptr + request * block_table_stride + last // block_size, mask=live, other=0
        )
        key_slots = block.to(tl.int64) * block_size + last % block_size
        dims = tl.arange(0, DIM)
        keys = tl.load(
            rows_ptr + key_slots[:, None] * rows_stride + DIM + dims[None, :],
            mask=live[:, None], other=0.0,
        ).to(tl.float32)
        heads = tl.arange(0, HEADS)
        query = tl.load(query_ptr + token * HEADS * DIM + heads[:, None] * DIM + dims[None, :])
        scores = tl.dot(query, tl.trans(keys), input_precision="ieee")
        head_weights = tl.load(weights_ptr + token * HEADS + heads)
        total = tl.sum(tl.maximum(scores, 0.0) * head_weights[:, None], axis=0)
        logits = tl.where(live, total, float("-inf"))
    tl.store(logits_ptr + token * logits_stride + group, logits, mask=group < width)


def score_groups(
    query: torch.Tensor,
    weights: torch.Tensor,
    rows: torch.Tensor,
    slots: torch.Tensor,
    positions: torch.Tensor,
    requests: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    ratio: int,
    budget: int,
    width: int,
) -> torch.Tensor:
    """`[T, width]` fp32 `sum_h w_h relu(q_h . k_g)` over each row's complete
    groups `g < position // ratio`, -inf past them and for rows that select
    every causal position (at most `budget` complete groups) or are padding."""
    num_tokens, heads, dim = query.shape
    assert dim == INDEX_DIM and query.is_contiguous() and weights.is_contiguous()
    logits = torch.empty((num_tokens, width), dtype=torch.float32, device=query.device)
    if num_tokens == 0:
        return logits
    block_g = 16
    _score_kernel[(num_tokens, triton.cdiv(width, block_g))](
        query, weights, rows, slots, positions, requests, block_table, logits,
        rows.stride(0), block_table.stride(0), block_size, logits.stride(0), width, budget,
        RATIO=ratio, HEADS=heads, DIM=INDEX_DIM, BLOCK_G=block_g, num_warps=4,
    )
    return logits


@triton.jit
def _assemble_kernel(
    chosen_ptr,
    slots_ptr,
    positions_ptr,
    logical_ptr,
    counts_ptr,
    chosen_stride,
    logical_stride,
    budget,
    RATIO: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(slots_ptr + token)
    position = tl.load(positions_ptr + token).to(tl.int64)
    upper = position // RATIO
    history = budget * RATIO
    padding = slot < 0
    short = upper <= budget
    group = tl.load(
        chosen_ptr + token * chosen_stride + column // RATIO,
        mask=(column < history) & ~short & ~padding,
        other=0,
    )
    tail = upper * RATIO + column - history
    long_logical = tl.where(
        column < history, group * RATIO + column % RATIO, tl.where(tail <= position, tail, -1)
    )
    short_logical = tl.where(column <= position, column.to(tl.int64), -1)
    logical = tl.where(padding, -1, tl.where(short, short_logical, long_logical))
    count = tl.where(
        padding, 0, tl.where(short, position + 1, history + position - upper * RATIO + 1)
    )
    tl.store(logical_ptr + token * logical_stride + column, logical.to(tl.int32), mask=column < WIDTH)
    if tl.program_id(1) == 0:
        tl.store(counts_ptr + token, count.to(tl.int32))


def assemble_selection(
    chosen: torch.Tensor,
    slots: torch.Tensor,
    positions: torch.Tensor,
    ratio: int,
    budget: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's selected logical positions, live ones first, and their count.

    A row with at most `budget` complete groups selects positions `0..p` in
    order; a longer row selects the `budget` chosen groups' positions in
    `chosen`'s order, then its open group's positions up to `p`. Padding rows
    select nothing.
    """
    num_tokens = slots.shape[0]
    assert width == ratio * (budget + 1)
    logical = torch.empty((num_tokens, width), dtype=torch.int32, device=slots.device)
    counts = torch.empty((num_tokens,), dtype=torch.int32, device=slots.device)
    if num_tokens == 0:
        return logical, counts
    block = 256
    _assemble_kernel[(num_tokens, triton.cdiv(width, block))](
        chosen, slots, positions, logical, counts, chosen.stride(0), logical.stride(0), budget,
        RATIO=ratio, WIDTH=width, BLOCK=block, num_warps=4,
    )
    return logical, counts


SELECT_MAX_WIDTH = 8192


@triton.jit
def _select_kernel(
    logits_ptr,
    slots_ptr,
    positions_ptr,
    chosen_ptr,
    logits_stride,
    chosen_stride,
    width,
    budget,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots_ptr + token)
    position = tl.load(positions_ptr + token).to(tl.int64)
    upper = tl.where(slot >= 0, position // RATIO, 0)
    if upper > budget:
        groups = tl.arange(0, BLOCK)
        live = groups < tl.minimum(upper, width)
        logit = tl.load(logits_ptr + token * logits_stride + groups, mask=live, other=float("-inf"))
        bits = logit.to(tl.int32, bitcast=True)
        key = (bits ^ ((bits >> 31) | -2147483648)).to(tl.uint32, bitcast=True)
        key = tl.where(live, key, 0)
        threshold = tl.zeros((), tl.uint32)
        for bit in tl.static_range(31, -1, -1):
            candidate = threshold | (1 << bit)
            if tl.sum((key >= candidate).to(tl.int32), axis=0) >= budget:
                threshold = candidate
        above = key > threshold
        ties = (key == threshold) & live
        room = budget - tl.sum(above.to(tl.int32), axis=0)
        keep = above | (ties & (tl.cumsum(ties.to(tl.int32), axis=0) <= room))
        rank = tl.cumsum(keep.to(tl.int32), axis=0) - 1
        tl.store(chosen_ptr + token * chosen_stride + rank, groups.to(tl.int64), mask=keep)


def stable_topk(logits: torch.Tensor, budget: int) -> torch.Tensor:
    """The `budget` highest-scoring groups of every row, ties broken toward lower groups as in `select_groups`,
    in descending score order. `torch.topk`'s multi-block radix select returns any of the tied groups at the
    cut, and scores tie exactly (sums of ReLUs at 0.0) once a row has more complete groups than the budget,
    so identical requests attended different positions. Each fp32 score's order-preserving bits (-0.0 counted
    as 0.0) sit above its reversed group index, so no two keys tie."""
    bits = (logits + 0.0).contiguous().view(torch.int32).to(torch.int64)
    ordered = torch.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
    width = logits.shape[-1]
    reversed_index = width - 1 - torch.arange(width, device=logits.device, dtype=torch.int64)
    return ((ordered << 32) | reversed_index).topk(budget, dim=-1).indices


def select_groups(logits: torch.Tensor, slots: torch.Tensor, positions: torch.Tensor, ratio: int,
                  budget: int) -> torch.Tensor:
    """The `budget` highest-scoring groups of every row with more than `budget`
    complete groups, in ascending group order (ties broken toward lower
    groups); rows with fewer are left unset, as `assemble_selection` ignores
    them. `torch.topk` picks the same set up to ties, in score order."""
    num_tokens, width = logits.shape
    assert width <= SELECT_MAX_WIDTH
    chosen = torch.empty((num_tokens, budget), dtype=torch.int64, device=logits.device)
    if num_tokens == 0:
        return chosen
    _select_kernel[(num_tokens,)](
        logits, slots, positions, chosen, logits.stride(0), chosen.stride(0), width, budget,
        RATIO=ratio, BLOCK=triton.next_power_of_2(width), num_warps=4,
    )
    return chosen


@triton.jit
def _prepare_query_kernel(query_ptr, head_weights_ptr, positions_ptr, inverse_ptr, query_out_ptr, weights_out_ptr,
                          query_stride, weights_stride, weight_scale,
                          HEADS: tl.constexpr, DIM: tl.constexpr, NOPE: tl.constexpr, HALF: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    heads = tl.arange(0, HEADS)
    row = query_ptr + token * query_stride + heads[:, None] * DIM
    out = query_out_ptr + token * HEADS * DIM + heads[:, None] * DIM
    nope = tl.arange(0, NOPE)
    tl.store(out + nope[None, :], tl.load(row + nope[None, :]).to(tl.float32))
    pairs = tl.arange(0, HALF)
    angle = tl.load(positions_ptr + token).to(tl.float32) * tl.load(inverse_ptr + pairs)
    cos, sin = tl.cos(angle)[None, :], tl.sin(angle)[None, :]
    even = tl.load(row + NOPE + 2 * pairs[None, :]).to(tl.float32)
    odd = tl.load(row + NOPE + 2 * pairs[None, :] + 1).to(tl.float32)
    tl.store(out + NOPE + pairs[None, :], even * cos - odd * sin)
    tl.store(out + NOPE + HALF + pairs[None, :], odd * cos + even * sin)
    weights = tl.load(head_weights_ptr + token * weights_stride + heads).to(tl.float32)
    tl.store(weights_out_ptr + token * HEADS + heads, weights * weight_scale)


def prepare_query(query: torch.Tensor, head_weights: torch.Tensor, positions: torch.Tensor,
                  inverse_frequency: torch.Tensor, weight_scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 indexer queries `[T, H, 128]` rotated like `indexer.rotate_indexer` (nope part, then the
    RoPE part's even then odd channels rotated at the token's position) and fp32 head weights times
    `weight_scale`."""
    tokens, heads, dim = query.shape
    assert dim == INDEX_DIM and query.stride(2) == 1 and query.stride(1) == dim and head_weights.stride(1) == 1
    query_out = torch.empty((tokens, heads, dim), dtype=torch.float32, device=query.device)
    weights_out = torch.empty((tokens, heads), dtype=torch.float32, device=query.device)
    if tokens:
        _prepare_query_kernel[(tokens,)](
            query, head_weights, positions, inverse_frequency, query_out, weights_out,
            query.stride(0), head_weights.stride(0), weight_scale,
            HEADS=heads, DIM=dim, NOPE=NOPE_DIM, HALF=HALF_ROPE, num_warps=4,
        )
    return query_out, weights_out
