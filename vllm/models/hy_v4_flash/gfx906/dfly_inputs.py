# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFly draft-block inputs built from a target step, in device-only torch.

Both functions fill the speculator's persistent buffers for `padded_batch`
requests; rows past `num_reqs` are inactive padding that write no cache row
and attend nothing, so `num_reqs=0` gives the all-padding block that dummy
runs and CUDA-graph capture use. Neither synchronizes with the host.
"""

import torch

from vllm.triton_utils import tl, triton

PAD_SLOT = -1


def prepare_query(
    *,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    slot_mapping: torch.Tensor,
    active: torch.Tensor,
    anchors: torch.Tensor,
    snapshot_rows: torch.Tensor,
    target_hidden_out: torch.Tensor,
    draft_idx_mapping: torch.Tensor,
    target_query_start_loc: torch.Tensor,
    target_positions: torch.Tensor,
    target_hidden: torch.Tensor,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    last_sampled: torch.Tensor,
    idx_mapping: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    mask_token_id: int,
    query_width: int,
    max_model_len: int,
    num_reqs: int,
    padded_batch: int,
) -> None:
    """Fill each request's block `[bonus, mask x N]` at positions
    `anchor .. anchor + N`, where `anchor` follows the request's last accepted
    target row; the slots it writes in the target's latent cache; the target's
    final hidden state at that row; and the snapshot row of its selection.

    A request drafts only once it has sampled (not mid-prefill) and while its
    block fits in `max_model_len`.
    """
    device = active.device
    width = query_width
    request = torch.arange(padded_batch, device=device)
    real = request < num_reqs
    end = torch.zeros(padded_batch, dtype=torch.long, device=device)
    rejected = torch.zeros_like(end)
    sampled = torch.zeros_like(end)
    state = torch.full_like(end, -1)
    anchor = torch.zeros_like(end)
    hidden = target_hidden_out[:padded_batch]
    hidden.zero_()
    if num_reqs:
        end[:num_reqs] = target_query_start_loc[1 : num_reqs + 1]
        rejected[:num_reqs] = num_rejected[:num_reqs]
        sampled[:num_reqs] = num_sampled[:num_reqs]
        state[:num_reqs] = idx_mapping[:num_reqs]
        source = (end - rejected - 1)[:num_reqs]
        anchor[:num_reqs] = target_positions[source] + 1
        hidden[:num_reqs] = target_hidden[source].to(hidden.dtype)
    live = real & (sampled > 0) & (anchor + width <= max_model_len)
    offsets = torch.arange(width, device=device)
    position = torch.where(live[:, None], anchor[:, None] + offsets, offsets)
    bonus = last_sampled.reshape(last_sampled.shape[0], -1)[state.clamp_min(0), 0]
    bonus = torch.where(live, bonus, 0)
    tokens = torch.where(offsets == 0, bonus[:, None], mask_token_id)
    count = padded_batch * width
    input_ids[:count] = tokens.flatten().to(input_ids.dtype)
    positions[:count] = position.flatten().to(positions.dtype)
    query_start_loc[: padded_batch + 1] = (
        torch.arange(padded_batch + 1, device=device) * width
    ).to(query_start_loc.dtype)
    seq_lens[:padded_batch] = (torch.where(live, anchor, 0) + width).to(seq_lens.dtype)
    slot_mapping[:count] = cache_slots(
        position,
        live[:, None].expand_as(position),
        block_table[:padded_batch],
        block_size,
    ).flatten()
    active[:padded_batch] = live
    anchors[:padded_batch] = anchor
    snapshot_rows[:padded_batch] = (
        request * width + width - 1 - rejected.clamp(0, width - 1)
    )
    draft_idx_mapping[:padded_batch] = torch.where(live, state, -1).to(
        draft_idx_mapping.dtype
    )


@triton.jit
def _build_selection_kernel(
    out_slots_ptr, out_counts_ptr, snapshot_logical_ptr, snapshot_counts_ptr, snapshot_rows_ptr, active_ptr,
    anchors_ptr, table_ptr, out_stride, snapshot_stride, snapshot_width, table_stride, num_blocks, block_size,
    window, width, QUERY_WIDTH: tl.constexpr, BLOCK: tl.constexpr,
):
    request = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    inside = columns < width
    live = tl.load(active_ptr + request) != 0
    anchor = tl.load(anchors_ptr + request).to(tl.int64)
    row = tl.load(snapshot_rows_ptr + request).to(tl.int64)
    history_count = tl.where(live, tl.load(snapshot_counts_ptr + row).to(tl.int64), 0)
    history = tl.load(snapshot_logical_ptr + row * snapshot_stride + columns,
                      mask=inside & (columns < snapshot_width), other=-1).to(tl.int64)
    history = tl.where((history >= 0) & (history < anchor - window), history, -1)
    tail = columns - history_count
    local = anchor - window + tail
    local = tl.where((tail >= 0) & (tail < window + QUERY_WIDTH) & (local >= 0), local, -1)
    logical = tl.where(columns < history_count, history, local)
    valid = live & (logical >= 0)
    safe = tl.maximum(logical, 0)
    block = safe // block_size
    block_id = tl.load(table_ptr + request * table_stride + tl.minimum(block, num_blocks - 1),
                       mask=inside & valid, other=0).to(tl.int64)
    valid = valid & (block < num_blocks) & (block_id != 0)
    slot = tl.where(valid, block_id * block_size + safe % block_size, -1).to(tl.int32)
    for step in tl.static_range(QUERY_WIDTH):
        tl.store(out_slots_ptr + (request * QUERY_WIDTH + step) * out_stride + columns, slot, mask=inside)
        if tl.program_id(1) == 0:
            count = tl.where(live, history_count + window + step + 1, 0)
            tl.store(out_counts_ptr + request * QUERY_WIDTH + step, count.to(out_counts_ptr.dtype.element_ty))


def build_selection(
    *,
    out_slots: torch.Tensor,
    out_counts: torch.Tensor,
    snapshot_logical: torch.Tensor,
    snapshot_counts: torch.Tensor,
    snapshot_rows: torch.Tensor,
    active: torch.Tensor,
    anchors: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    window: int,
    query_width: int,
    padded_batch: int,
) -> None:
    """Fill one draft layer's cache slots `[padded_batch * query_width, W]`
    and their counts, in one kernel.

    Every row of a request shares one packed list: the target's selection at
    the request's snapshot row (positions before `anchor - window`), then the
    `window` positions before `anchor`, then the block `anchor .. anchor + N`.
    Row `k` of the block counts through `anchor + k`, which makes the block
    causal; -1 inside a count is a hole `sparse_mla` skips. Slots follow
    `cache_slots`: -1 past the table or in the null block 0.
    """
    if padded_batch == 0:
        return
    if not out_slots.is_cuda:
        _build_selection_reference(
            out_slots=out_slots, out_counts=out_counts, snapshot_logical=snapshot_logical,
            snapshot_counts=snapshot_counts, snapshot_rows=snapshot_rows, active=active, anchors=anchors,
            block_table=block_table, block_size=block_size, window=window, query_width=query_width,
            padded_batch=padded_batch,
        )
        return
    width = out_slots.shape[-1]
    block = 256
    assert out_slots.stride(1) == 1 and snapshot_logical.stride(1) == 1
    _build_selection_kernel[(padded_batch, triton.cdiv(width, block))](
        out_slots, out_counts, snapshot_logical, snapshot_counts, snapshot_rows, active, anchors,
        block_table, out_slots.stride(0), snapshot_logical.stride(0), snapshot_logical.shape[1],
        block_table.stride(0), block_table.shape[1], block_size, window, width,
        QUERY_WIDTH=query_width, BLOCK=block, num_warps=4,
    )


def _build_selection_reference(
    *,
    out_slots: torch.Tensor,
    out_counts: torch.Tensor,
    snapshot_logical: torch.Tensor,
    snapshot_counts: torch.Tensor,
    snapshot_rows: torch.Tensor,
    active: torch.Tensor,
    anchors: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    window: int,
    query_width: int,
    padded_batch: int,
) -> None:
    """`build_selection` in torch, for tensors off the GPU."""
    width = out_slots.shape[-1]
    rows = snapshot_rows[:padded_batch]
    live = active[:padded_batch]
    anchor = anchors[:padded_batch]
    history_count = torch.where(live, snapshot_counts[rows].long(), 0)
    history = snapshot_logical[rows].long()
    history = torch.where(
        (history >= 0) & (history < (anchor - window)[:, None]), history, -1
    )
    history = torch.nn.functional.pad(history, (0, width - history.shape[1]), value=-1)
    columns = torch.arange(width, device=anchor.device)
    tail = columns[None] - history_count[:, None]
    local = anchor[:, None] - window + tail
    local = torch.where(
        (tail >= 0) & (tail < window + query_width) & (local >= 0), local, -1
    )
    logical = torch.where(columns[None] < history_count[:, None], history, local)
    slots = cache_slots(
        logical, live[:, None] & (logical >= 0), block_table[:padded_batch], block_size
    )
    out_slots[: padded_batch * query_width].view(
        padded_batch, query_width, width
    ).copy_(slots[:, None, :].expand(padded_batch, query_width, width))
    step = torch.arange(query_width, device=anchor.device)
    counts = history_count[:, None] + window + step + 1
    out_counts[: padded_batch * query_width] = torch.where(
        live[:, None], counts, 0
    ).flatten()


def cache_slots(
    positions: torch.Tensor,
    valid: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """Slot of each request-row's `positions` `[R, K]` through `block_table`
    `[R, blocks]`; -1 where not `valid`, past the table, or in the null
    block 0."""
    safe = positions.clamp_min(0).long()
    block = safe // block_size
    num_blocks = block_table.shape[1]
    rows = torch.arange(block_table.shape[0], device=positions.device)[:, None]
    block_id = block_table[rows, block.clamp(max=num_blocks - 1)].long()
    valid = valid & (block < num_blocks) & (block_id != 0)
    return torch.where(valid, block_id * block_size + safe % block_size, PAD_SLOT)
