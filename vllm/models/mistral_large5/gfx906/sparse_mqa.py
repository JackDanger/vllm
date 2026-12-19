# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerBackend

CACHE_ROW = 512
SCORE_ELEMENTS = 1 << 24


@dataclass
class NanoCacheMetadata:
    slot_mapping: torch.Tensor
    block_table: torch.Tensor
    num_actual_tokens: int
    num_reqs: int
    block_size: int
    query_start_loc_cpu: list[int]
    seq_lens_cpu: list[int]


class NanoCacheMetadataBuilder(AttentionMetadataBuilder[NanoCacheMetadata]):
    _cudagraph_support = AttentionCGSupport.NEVER

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.cache_block_size = kv_cache_spec.block_size

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> NanoCacheMetadata:
        cm = common_attn_metadata
        num_reqs = cm.num_reqs
        return NanoCacheMetadata(
            slot_mapping=cm.slot_mapping[: cm.num_actual_tokens],
            block_table=cm.block_table_tensor[:num_reqs],
            num_actual_tokens=cm.num_actual_tokens,
            num_reqs=num_reqs,
            block_size=self.kernel_block_size or self.cache_block_size,
            query_start_loc_cpu=cm.query_start_loc_cpu[: num_reqs + 1].tolist(),
            seq_lens_cpu=cm.seq_lens.cpu()[:num_reqs].tolist(),
        )


class NanoCacheBackend(DeepseekV32IndexerBackend):
    @staticmethod
    def get_name() -> str:
        return "MISTRAL_LARGE5_GFX906_CACHE"

    @staticmethod
    def get_builder_cls():
        return NanoCacheMetadataBuilder

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [CACHE_ROW]

    @classmethod
    def supports_pcp(cls) -> bool:
        return False


class NanoCache(DeepseekV32IndexerCache):
    def __init__(self, prefix: str, cache_config):
        super().__init__(
            head_dim=CACHE_ROW,
            dtype=torch.float16,
            prefix=prefix,
            cache_config=cache_config,
        )

    def get_attn_backend(self) -> type[AttentionBackend]:
        return NanoCacheBackend

    def metadata(self) -> NanoCacheMetadata | None:
        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict):
            return None
        meta = metadata.get(self.prefix)
        if meta is None or meta.num_actual_tokens == 0:
            return None
        if meta.block_size != self.kv_cache.shape[1]:
            raise ValueError(
                f"{self.prefix}: block table counts {meta.block_size}-token blocks, "
                f"the cache holds {self.kv_cache.shape[1]}"
            )
        return meta

    def write(self, values: torch.Tensor, slots: torch.Tensor) -> None:
        live = slots >= 0
        slots = slots[live].long()
        block_size = self.kv_cache.shape[1]
        self.kv_cache[slots // block_size, slots % block_size, : values.shape[1]] = (
            values[live].to(self.kv_cache.dtype)
        )

    def gather(self, slots: torch.Tensor, width: int) -> torch.Tensor:
        block_size = self.kv_cache.shape[1]
        return self.kv_cache[slots // block_size, slots % block_size, :width].float()


def request_slots(meta: NanoCacheMetadata, request: int, length: int) -> torch.Tensor:
    blocks = meta.block_table[request, : -(-length // meta.block_size)].long()
    offsets = torch.arange(meta.block_size, device=blocks.device)
    return (blocks[:, None] * meta.block_size + offsets).flatten()[:length]


def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float):
    return F.layer_norm(x.float(), (x.shape[-1],), weight, bias, eps)


def sparse_mqa_rows(
    q: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    positions: torch.Tensor,
    scale: float,
    topk: int,
    index_q: torch.Tensor | None,
    index_w: torch.Tensor | None,
    index_keys: torch.Tensor | None,
) -> torch.Tensor:
    length = keys.shape[0]
    key_positions = torch.arange(length, device=keys.device)
    causal = key_positions[None, :] <= positions[:, None]
    scores = torch.einsum("thd,sd->ths", q.float() * scale, keys)
    allowed = causal
    if index_q is not None and length > topk:
        index_scores = torch.einsum("thd,sd->ths", index_q, index_keys).relu()
        index_scores = torch.einsum("ths,th->ts", index_scores, index_w)
        index_scores = index_scores.masked_fill(~causal, float("-inf"))
        chosen = index_scores.topk(topk, dim=-1).indices
        selected = torch.zeros_like(causal)
        selected.scatter_(1, chosen, True)
        sparse_rows = (positions + 1 > topk)[:, None]
        allowed = torch.where(sparse_rows, selected & causal, causal)
    scores = scores.masked_fill(~allowed[:, None, :], float("-inf"))
    return torch.einsum("ths,sd->thd", scores.softmax(dim=-1), values)


class MistralSparseMQAAttention(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        hidden = config.hidden_size
        self.head_dim = config.head_dim
        total_heads = config.num_attention_heads
        if config.num_key_value_heads != 1 or self.head_dim * 2 != CACHE_ROW:
            raise ValueError("Mistral Large 5 sparse MQA expects one 256-wide kv head")
        self.q_proj = ColumnParallelLinear(
            hidden, total_heads * self.head_dim, bias=False, prefix=f"{prefix}.q_proj"
        )
        self.kv_proj = ReplicatedLinear(
            hidden, 2 * self.head_dim, bias=False, prefix=f"{prefix}.kv_proj"
        )
        self.o_proj = RowParallelLinear(
            total_heads * self.head_dim,
            hidden,
            bias=False,
            input_is_parallel=True,
            reduce_results=True,
            prefix=f"{prefix}.o_proj",
        )
        self.local_heads = self.q_proj.output_size_per_partition // self.head_dim
        self.scale = self.head_dim**-0.5
        self.topk = config.index_topk
        self.index_heads = config.index_n_heads
        self.index_dim = config.index_head_dim
        self.index_eps = config.indexer_norm_eps
        self.index_weight_scale = self.index_dim**-0.5 * self.index_heads**-0.5
        f32 = dict(dtype=torch.float32)
        self.index_q_norm_weight = nn.Parameter(torch.empty(hidden, **f32), requires_grad=False)
        self.index_q_norm_bias = nn.Parameter(torch.empty(hidden, **f32), requires_grad=False)
        self.index_wq_b = nn.Parameter(
            torch.empty(self.index_heads * self.index_dim, hidden, **f32), requires_grad=False
        )
        self.index_wk_weights = nn.Parameter(
            torch.empty(self.index_dim + self.index_heads, hidden, **f32), requires_grad=False
        )
        self.index_k_norm_weight = nn.Parameter(torch.empty(self.index_dim, **f32), requires_grad=False)
        self.index_k_norm_bias = nn.Parameter(torch.empty(self.index_dim, **f32), requires_grad=False)
        self.kv_cache = NanoCache(f"{prefix}.kv_cache", vllm_config.cache_config)
        self.index_cache = NanoCache(f"{prefix}.index_cache", vllm_config.cache_config)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        q, _ = self.q_proj(hidden_states)
        kv, _ = self.kv_proj(hidden_states)
        x = hidden_states.float()
        k_weights = F.linear(x, self.index_wk_weights)
        index_k, index_w = k_weights.split([self.index_dim, self.index_heads], dim=-1)
        index_k = layer_norm(index_k, self.index_k_norm_weight, self.index_k_norm_bias, self.index_eps)
        index_q = F.linear(
            layer_norm(x, self.index_q_norm_weight, self.index_q_norm_bias, self.index_eps),
            self.index_wq_b,
        ).view(-1, self.index_heads, self.index_dim)
        index_w = index_w * self.index_weight_scale
        out = torch.zeros(
            hidden_states.shape[0], self.local_heads, self.head_dim,
            dtype=torch.float32, device=hidden_states.device,
        )
        meta = self.kv_cache.metadata()
        if meta is not None:
            self.attend(meta, q, kv, index_q, index_k, index_w, out)
        return out.flatten(1)

    def attend(self, meta, q, kv, index_q, index_k, index_w, out) -> None:
        tokens = meta.num_actual_tokens
        index_meta = self.index_cache.metadata()
        self.kv_cache.write(kv[:tokens], meta.slot_mapping)
        self.index_cache.write(index_k[:tokens], index_meta.slot_mapping)
        q = q[:tokens].view(tokens, self.local_heads, self.head_dim)
        starts = meta.query_start_loc_cpu
        for request in range(meta.num_reqs):
            first, last = starts[request], starts[request + 1]
            if first == last:
                continue
            length = meta.seq_lens_cpu[request]
            context = length - (last - first)
            slots = request_slots(meta, request, length)
            rows = self.kv_cache.gather(slots, CACHE_ROW)
            keys, values = rows[:, : self.head_dim], rows[:, self.head_dim :]
            index_keys = None
            if length > self.topk:
                index_slots = request_slots(index_meta, request, length)
                index_keys = self.index_cache.gather(index_slots, self.index_dim)
            chunk = max(1, SCORE_ELEMENTS // (max(self.local_heads, self.index_heads) * length))
            for lo in range(first, last, chunk):
                hi = min(last, lo + chunk)
                positions = torch.arange(
                    context + lo - first, context + hi - first, device=q.device
                )
                out[lo:hi] = sparse_mqa_rows(
                    q[lo:hi],
                    keys,
                    values,
                    positions,
                    self.scale,
                    self.topk,
                    index_q[lo:hi] if index_keys is not None else None,
                    index_w[lo:hi] if index_keys is not None else None,
                    index_keys,
                )
