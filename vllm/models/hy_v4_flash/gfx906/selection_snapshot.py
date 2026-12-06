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
CUDA graph on uniform batches.
"""

import torch

from .cache import FlashCacheMetadata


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
        row = torch.arange(tokens, device=self.logical.device)
        request = meta.token_request()[:tokens].long()
        back = meta.query_start_loc[request + 1].long() - 1 - row
        keep = (
            (back >= 0)
            & (back < self.query_width)
            & (request < self.max_num_reqs)
            & (meta.slot_mapping[:tokens] >= 0)
        )
        destination = torch.where(
            keep,
            request * self.query_width + self.query_width - 1 - back,
            self.spare_row,
        )
        if selected is None:
            position = meta.token_position[:tokens].long()
            columns = torch.arange(self.width, device=row.device)
            logical = torch.where(columns <= position[:, None], columns, -1).int()
            counts = (position + 1).clamp(max=self.width).int()
        else:
            logical, counts = selected
        self.logical.index_copy_(0, destination, logical[:tokens])
        self.counts.index_copy_(0, destination, counts[:tokens])
