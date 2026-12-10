# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engine-owned paged caches for HYV4 Flash on gfx906.

Each Flash attention layer owns its latent cache (`[kv_c | k_pe]` per token)
and each sparse layer additionally owns an indexer cache (`[raw key | pooled
group key]` per token). Both are cache-only layers: vLLM allocates their pages
and builds their metadata, and the model's own kernels read and write them, so
neither depends on an MLA attention backend.

A prefill chunk split into two halves for dual-batch overlap reads each half's
rows through `metadata_rows`: while it is active, every Flash cache layer's
metadata is that row range's view (`FlashCacheMetadata.rows`).
"""

import contextlib
import contextvars
from dataclasses import dataclass

import torch

from vllm.triton_utils import tl, triton

from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerBackend
from vllm.v1.kv_cache_interface import KVCacheSpec, SlidingWindowMLASpec


UNIFORM_MAX_QUERY_LEN = 8
_ROW_RANGE: contextvars.ContextVar[tuple[int, int] | None] = contextvars.ContextVar(
    "hy4_flash_metadata_rows", default=None
)


@contextlib.contextmanager
def metadata_rows(lo: int, hi: int):
    """Within this block, Flash cache metadata describes only rows [lo, hi) of the step."""
    token = _ROW_RANGE.set((lo, hi))
    try:
        yield
    finally:
        _ROW_RANGE.reset(token)


@triton.jit
def _slots_kernel(table_ptr, requests_ptr, logical_ptr, out_ptr, table_stride, logical_stride, width,
                  block_size, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    inside = columns < width
    request = tl.load(requests_ptr + row).to(tl.int64)
    position = tl.load(logical_ptr + row * logical_stride + columns, mask=inside, other=-1).to(tl.int64)
    live = position >= 0
    safe = tl.maximum(position, 0)
    block = tl.load(table_ptr + request * table_stride + safe // block_size, mask=inside & live, other=0)
    slot = tl.where(live, block.to(tl.int64) * block_size + safe % block_size, -1)
    tl.store(out_ptr + row * width + columns, slot.to(tl.int32), mask=inside)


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

    def rows(self, lo: int, hi: int) -> "FlashCacheMetadata":
        """This step's metadata for rows [lo, hi) only, computed once per range.

        Per-token fields are sliced; per-request ones (block table, sequence
        lengths) are kept, so the rows still reach their requests' earlier
        tokens through the block table. Query starts are shifted to the range
        and, on the host, clipped to it, so row-index comparisons against them
        (each request's last rows, its row segments) hold within the range.
        """
        if self.uniform_query_len is not None:
            raise ValueError("row views are for non-uniform (prefill) batches only")
        if not 0 <= lo < hi <= self.num_actual_tokens:
            raise ValueError(f"rows [{lo}, {hi}) outside a {self.num_actual_tokens}-token step")
        key = f"_hy4_rows_{lo}_{hi}"
        cached = self.__dict__.get(key)
        if cached is None:
            cached = FlashCacheMetadata(
                query_start_loc=self.query_start_loc - lo,
                seq_lens=self.seq_lens,
                block_table=self.block_table,
                slot_mapping=self.slot_mapping[lo:hi],
                num_actual_tokens=hi - lo,
                num_reqs=self.num_reqs,
                block_size=self.block_size,
                token_position=self.token_position[lo:hi],
                uniform_query_len=None,
                query_start_loc_cpu=[min(max(start - lo, 0), hi - lo) for start in self.query_start_loc_cpu],
                seq_lens_cpu=self.seq_lens_cpu,
                host_token_request=self.token_request()[lo:hi],
            )
            self.__dict__[key] = cached
        return cached

    def slots(self, requests: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """int32 cache slot of each row's logical positions `[T, W]` (row t in
        request `requests[t]`); -1 where the position is < 0."""
        rows, width = positions.shape
        out = torch.empty((rows, width), dtype=torch.int32, device=positions.device)
        if rows and width:
            block = 256
            _slots_kernel[(rows, triton.cdiv(width, block))](
                self.block_table, requests, positions, out, self.block_table.stride(0),
                positions.stride(0), width, self.block_size, BLOCK=block, num_warps=4,
            )
        return out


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
    """One paged fp16 row per token, owned by a Flash attention or indexer layer.

    A window layer's cache (`sliding_window` set) declares a sliding-window
    spec, so the engine frees its blocks behind the window and only the sparse
    layers' caches grow with the context.
    """

    def __init__(
        self,
        prefix: str,
        cache_config,
        width: int,
        dtype: torch.dtype,
        sliding_window: int | None = None,
    ):
        super().__init__(
            head_dim=width, dtype=dtype, prefix=prefix, cache_config=cache_config
        )
        self.sliding_window = sliding_window

    def get_kv_cache_spec(self, vllm_config) -> KVCacheSpec:
        if self.sliding_window is None:
            return super().get_kv_cache_spec(vllm_config)
        return SlidingWindowMLASpec(
            block_size=self.cache_config.block_size,
            num_kv_heads=1,
            head_size=self.head_dim,
            dtype=self.dtype,
            sliding_window=self.sliding_window,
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
        row_range = _ROW_RANGE.get()
        return meta if row_range is None else meta.rows(*row_range)
