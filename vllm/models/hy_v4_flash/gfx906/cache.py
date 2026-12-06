# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engine-owned paged caches for HYV4 Flash on gfx906.

Each Flash attention layer owns its latent cache (`[kv_c | k_pe]` per token)
and each sparse layer additionally owns an indexer cache (`[raw key | pooled
group key]` per token). Both are cache-only layers: vLLM allocates their pages
and builds their metadata, and the model's own kernels read and write them, so
neither depends on an MLA attention backend.
"""

from dataclasses import dataclass

import torch

from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerBackend


UNIFORM_MAX_QUERY_LEN = 8


@dataclass
class FlashCacheMetadata:
    """Per-step cache metadata for one Flash cache group.

    A uniform batch (every request has the same query length, at most
    `UNIFORM_MAX_QUERY_LEN`: decode and speculative verify) carries only device
    tensors that are the runner's persistent buffers, so a FULL CUDA graph can
    replay it; its host-side lists are None. Other batches also carry each
    request's query starts and sequence lengths on the host.
    """

    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    num_actual_tokens: int
    num_reqs: int
    block_size: int
    token_position: torch.Tensor
    uniform_query_len: int | None
    query_start_loc_cpu: list[int] | None
    seq_lens_cpu: list[int] | None
    host_token_request: torch.Tensor | None

    def token_request(self) -> torch.Tensor:
        """Request index of each token, computed once per step.

        For a uniform batch it is derived on the device inside the forward,
        so a captured graph owns the buffer it reads.
        """
        cached = self.__dict__.get("_hy4_token_request")
        if cached is None:
            if self.uniform_query_len is not None:
                cached = (
                    torch.arange(self.num_actual_tokens, device=self.slot_mapping.device)
                    // self.uniform_query_len
                )
            else:
                cached = self.host_token_request
            self.__dict__["_hy4_token_request"] = cached
        return cached

    def slots(self, requests: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Cache slot of each (request, logical position); -1 where position < 0."""
        live = positions >= 0
        safe = positions.clamp_min(0)
        block = self.block_table[requests, safe // self.block_size].long()
        return torch.where(live, block * self.block_size + safe % self.block_size, -1)


class FlashCacheMetadataBuilder(AttentionMetadataBuilder[FlashCacheMetadata]):
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.cache_block_size = kv_cache_spec.block_size

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> FlashCacheMetadata:
        cm = common_attn_metadata
        num_reqs, num_tokens = cm.num_reqs, cm.num_actual_tokens
        block_size = self.kernel_block_size or self.cache_block_size
        uniform = (
            cm.max_query_len <= UNIFORM_MAX_QUERY_LEN
            and cm.max_query_len * num_reqs == num_tokens
            and cm.positions is not None
        )
        common = dict(
            query_start_loc=cm.query_start_loc[: num_reqs + 1],
            seq_lens=cm.seq_lens[:num_reqs],
            block_table=cm.block_table_tensor[:num_reqs],
            slot_mapping=cm.slot_mapping[:num_tokens],
            num_actual_tokens=num_tokens,
            num_reqs=num_reqs,
            block_size=block_size,
        )
        if uniform:
            return FlashCacheMetadata(
                **common,
                token_position=cm.positions[:num_tokens],
                uniform_query_len=cm.max_query_len,
                query_start_loc_cpu=None,
                seq_lens_cpu=None,
                host_token_request=None,
            )
        starts = cm.query_start_loc_cpu[: num_reqs + 1].tolist()
        lengths = cm.seq_lens.cpu()[:num_reqs].tolist()
        query_lens = [starts[i + 1] - starts[i] for i in range(num_reqs)]
        request = torch.repeat_interleave(
            torch.arange(num_reqs), torch.tensor(query_lens, dtype=torch.long)
        )
        offset = torch.arange(num_tokens) - torch.tensor(starts[:-1], dtype=torch.long)[
            request
        ]
        context = torch.tensor(
            [lengths[i] - query_lens[i] for i in range(num_reqs)], dtype=torch.long
        )
        position = context[request] + offset
        return FlashCacheMetadata(
            **common,
            token_position=position.to(self.device, non_blocking=True),
            uniform_query_len=None,
            query_start_loc_cpu=starts,
            seq_lens_cpu=lengths,
            host_token_request=request.to(self.device, non_blocking=True),
        )


class FlashCacheBackend(DeepseekV32IndexerBackend):
    @staticmethod
    def get_name() -> str:
        return "HYV4_FLASH_GFX906_CACHE"

    @staticmethod
    def get_builder_cls():
        return FlashCacheMetadataBuilder

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [256, 576]

    @classmethod
    def supports_pcp(cls) -> bool:
        return False


class FlashCache(DeepseekV32IndexerCache):
    """One paged fp16 row per token, owned by a Flash attention or indexer layer."""

    def __init__(self, prefix: str, cache_config, width: int, dtype: torch.dtype):
        super().__init__(
            head_dim=width, dtype=dtype, prefix=prefix, cache_config=cache_config
        )

    def get_attn_backend(self) -> type[AttentionBackend]:
        return FlashCacheBackend

    def metadata(self) -> FlashCacheMetadata | None:
        from vllm.forward_context import get_forward_context

        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict):
            return None
        meta = metadata.get(self.prefix)
        if meta is None or meta.num_actual_tokens == 0:
            return None
        return meta
