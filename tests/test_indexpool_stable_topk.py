# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.models.hy_v4_flash.gfx906.indexpool import stable_topk


def reference(logits: torch.Tensor, budget: int) -> torch.Tensor:
    rows = []
    for row in logits.tolist():
        order = sorted(range(len(row)), key=lambda group: (-row[group], group))
        rows.append(order[:budget])
    return torch.tensor(rows)


def test_ties_at_the_cut_go_to_the_lower_groups_in_score_order():
    generator = torch.Generator().manual_seed(0)
    logits = torch.zeros(5, 2048)
    logits[:, ::7] = torch.rand(5, 293, generator=generator) * 3
    logits[:, 1500:] = -torch.inf
    logits[1, 100:200] = -0.0
    logits[2, 300] = -2.5
    assert torch.equal(stable_topk(logits, 511), reference(logits, 511))


def test_every_float_keeps_its_order():
    values = torch.tensor([[-torch.inf, -1e30, -2.0, -1e-30, 0.0, 1e-30, 2.0, 1e30, torch.inf]])
    assert stable_topk(values, 9).tolist() == [[8, 7, 6, 5, 4, 3, 2, 1, 0]]
