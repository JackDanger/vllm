# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-runner state for HYV4 Flash Engram lookback on the V2 runner."""

from typing import Any

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.states import RequestState


class HYV4FlashModelState(DefaultModelState):
    """Add the token ids preceding each request's chunk, nearest first.

    Engram hashes the n-grams ending at every scheduled token, so a chunk needs
    the `engram_max_ngram_size - 1` tokens before it; -1 marks a position
    before the sequence start.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self.depth = int(getattr(model, "token_lookback_depth", 0))
        if self.depth and vllm_config.parallel_config.pipeline_parallel_size > 1:
            raise RuntimeError("Flash Engram requires pipeline_parallel_size=1")
        self.lookback = torch.full(
            (self.max_num_reqs, max(self.depth, 1)), -1, dtype=torch.int32, device=device
        )
        self.distance = torch.arange(1, self.depth + 1, dtype=torch.int64, device=device)

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, Any]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        if not self.depth:
            return model_inputs
        num_reqs = input_batch.num_reqs
        lookback = self.lookback[: input_batch.num_reqs_after_padding, : self.depth]
        lookback.fill_(-1)
        if num_reqs:
            requests = input_batch.idx_mapping[:num_reqs].long()
            computed = req_states.num_computed_tokens.gpu[requests].long()
            positions = computed[:, None] - self.distance
            tokens = req_states.all_token_ids.gpu[
                requests[:, None], positions.clamp_min(0)
            ]
            lookback[:num_reqs].copy_(torch.where(positions >= 0, tokens, -1))
        model_inputs["lookback_token_ids"] = lookback
        return model_inputs

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        if self.depth:
            lookback = self.lookback[:num_reqs, : self.depth]
            lookback.fill_(-1)
            model_inputs["lookback_token_ids"] = lookback
        return model_inputs


__all__ = ["HYV4FlashModelState"]
