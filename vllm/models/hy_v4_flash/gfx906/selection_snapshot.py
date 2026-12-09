# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""What a target sparse layer selected for the rows a DFly draft starts from.

A draft block for request `r` starts after its last accepted token, which is
one of the last `query_width` rows of `r` in the target batch (the bonus row
of a verify, or the last prompt row of a prefill). Every target step therefore
keeps each request's last `query_width` selections, at row
`r * query_width + (query_width - 1 - back)` for the row `back` rows before the
request's last; the drafter reads the one its rejection count names. Other
rows go to a spare row, so the copy has a fixed shape and runs inside a FULL
CUDA graph on uniform batches. One kernel does the whole record: as about twenty
torch ops it put ~100 nodes into every verify graph, and on gfx906 each node also
costs idle time when the graph completes.
"""

import torch

from vllm.triton_utils import tl, triton

from .cache import FlashCacheMetadata

_RECORD_BLOCK = 256


@triton.jit
def _record_kernel(
    request_ptr, start_ptr, slot_ptr, position_ptr, logical_ptr, counts_ptr,
    out_logical_ptr, out_counts_ptr, logical_stride, max_reqs, spare_row,
    QUERY_WIDTH: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr, SELECTED: tl.constexpr,
):
    row = tl.program_id(0)
    request = tl.load(request_ptr + row).to(tl.int64)
    back = tl.load(start_ptr + request + 1).to(tl.int64) - 1 - row
    slot = tl.load(slot_ptr + row)
    keep = (back >= 0) & (back < QUERY_WIDTH) & (request < max_reqs) & (slot >= 0)
    destination = tl.where(keep, request * QUERY_WIDTH + QUERY_WIDTH - 1 - back, spare_row)
    if SELECTED:
        count = tl.load(counts_ptr + row)
    else:
        position = tl.load(position_ptr + row).to(tl.int64)
        count = tl.minimum(position + 1, WIDTH).to(tl.int32)
    tl.store(out_counts_ptr + destination, count)
    for start in tl.static_range(0, WIDTH, BLOCK):
        columns = start + tl.arange(0, BLOCK)
        mask = columns < WIDTH
        if SELECTED:
            values = tl.load(logical_ptr + row * logical_stride + columns, mask=mask)
        else:
            values = tl.where(columns <= position, columns, -1).to(tl.int32)
        tl.store(out_logical_ptr + destination * WIDTH + columns, values, mask=mask)


class SelectionSnapshot:
    def __init__(
        self, max_num_reqs: int, query_width: int, width: int, device: torch.device
    ) -> None:
        self.max_num_reqs = max_num_reqs
        self.query_width = query_width
        self.width = width
        self.spare_row = max_num_reqs * query_width
        self.logical = torch.full(
            (self.spare_row + 1, width), -1, dtype=torch.int32, device=device
        )
        self.counts = torch.zeros(self.spare_row + 1, dtype=torch.int32, device=device)

    def record(
        self,
        meta: FlashCacheMetadata,
        selected: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> None:
        """Keep this step's selections (logical positions, live first, and
        their counts) of each request's last rows; None means every row
        selected all of its causal positions."""
        tokens = meta.num_actual_tokens
        if tokens == 0:
            return
        logical, counts = selected if selected is not None else (self.logical, self.counts)
        assert logical.dtype == torch.int32 and logical.stride(1) == 1 and counts.dtype == torch.int32
        _record_kernel[(tokens,)](
            meta.token_request(), meta.query_start_loc, meta.slot_mapping, meta.token_position,
            logical, counts, self.logical, self.counts, logical.stride(0),
            self.max_num_reqs, self.spare_row,
            QUERY_WIDTH=self.query_width, WIDTH=self.width, BLOCK=_RECORD_BLOCK,
            SELECTED=selected is not None,
        )
