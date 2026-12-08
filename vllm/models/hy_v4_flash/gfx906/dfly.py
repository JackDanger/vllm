# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HYV4 Flash DFly drafter on gfx906.

Five pre-norm residual layers of gated sparse MLA plus a dense SiLU FFN, run
once over a block `[bonus, mask x N]` per request. The bonus row's embedding is
fused with the target's final hidden state; draft layer `i` attends over the
latent cache of target layer `target_kv_layers[i]` in absorbed form, writing
its own block's rows there at positions the next verify overwrites, so no
rollback is needed. Each block row's hidden state is then corrected with the
embedding of the token drafted before it, which makes the drafted chain
sequential. The embedding and LM head are the target's. Weights are fp16 and
unquantized; the checkpoint lists them in its quantization ignore list.
"""

from collections.abc import Iterable, Iterator
from copy import copy
from typing import NamedTuple

import torch
from safetensors import safe_open
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.models.hy_v4_flash.dfly_config import (
    DFLY_PREFIX,
    IGNORED_DFLY_PREFIXES,
    DFlyConfig,
    dfly_checkpoint_files,
)

from .attention import HYV4FlashGfx906Attention
from .sparse_mla import sparse_mla


class DFlyAttentionInputs(NamedTuple):
    """Per-step attention inputs of every draft layer, in persistent buffers.

    `slot_mapping` `[T]` is where each block row's latent goes in the target
    caches; `slots` `[layers, T, W]` and `counts` `[layers, T]` are each
    layer's packed selection.
    """

    slot_mapping: torch.Tensor
    slots: torch.Tensor
    counts: torch.Tensor


class DFlyGfx906Attention(HYV4FlashGfx906Attention):
    """A draft layer's gated sparse MLA, shaped and rotated like its target KV
    layer, owning neither a cache nor an indexer."""

    def _make_cache(self, vllm_config, prefix):
        return None

    def _make_indexer(self, vllm_config, config, rope_parameters, prefix):
        return None

    def forward(self, positions, hidden_states, cache, slot_mapping, slots, counts):
        """Attend over `slots` of `cache` after writing this block's rows at
        `slot_mapping`; with no cache (memory profiling) the values are zero."""
        q_c, q, kv = self.project(hidden_states)
        if cache is None:
            out = hidden_states.new_zeros(
                hidden_states.shape[0], self.num_local_heads, self.v_head_dim
            )
            return self.finish(out)
        self.write_latent(kv, positions, slot_mapping, cache)
        latent = sparse_mla(
            self.absorb_query(q, positions),
            cache,
            slots,
            counts,
            self.learnable_sink_param,
            self.scaling,
            self.kv_lora_rank,
        )
        gate = self.linear_gate(hidden_states)[0]
        return self.finish(self.expand_latent(latent, gate))


class DFlyMLP(nn.Module):
    """`down(silu(gate(x)) * up(x))`, tensor-parallel over the inner width."""

    def __init__(self, input_size: int, width: int, output_size: int, prefix: str):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size, [width, width], bias=False, prefix=f"{prefix}.gate_up_proj"
        )
        self.act = SiluAndMul()
        self.down_proj = RowParallelLinear(
            width, output_size, bias=False, prefix=f"{prefix}.down_proj"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act(self.gate_up_proj(x)[0]))[0]


class DFlyLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        text_config,
        target_layer: int,
        width: int,
        prefix: str,
    ):
        super().__init__()
        hidden, eps = text_config.hidden_size, text_config.rms_norm_eps
        self.self_attn = DFlyGfx906Attention(
            vllm_config, text_config, target_layer, f"{prefix}.self_attn"
        )
        self.input_layernorm = RMSNorm(hidden, eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps)
        self.mlp = DFlyMLP(hidden, width, hidden, f"{prefix}.mlp")

    def forward(self, positions, hidden, cache, slot_mapping, slots, counts):
        hidden = hidden + self.self_attn(
            positions, self.input_layernorm(hidden), cache, slot_mapping, slots, counts
        )
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class DFlyFusion(nn.Module):
    """Slot-0 fusion of the bonus embedding with the target's hidden state."""

    def __init__(self, hidden: int, eps: float, prefix: str):
        super().__init__()
        self.enorm = RMSNorm(hidden, eps)
        self.hnorm = RMSNorm(hidden, eps)
        self.eh_proj = ReplicatedLinear(
            2 * hidden, hidden, bias=False, prefix=f"{prefix}.eh_proj"
        )
        self.gate = nn.Parameter(torch.empty(hidden), requires_grad=False)

    def forward(
        self, embeddings: torch.Tensor, target_hidden: torch.Tensor
    ) -> torch.Tensor:
        fused = self.eh_proj(
            torch.cat((self.enorm(embeddings), self.hnorm(target_hidden)), -1)
        )[0]
        return embeddings + self.gate * fused


class DFlyHiddenCorrection(nn.Module):
    """Residual correction of a block row by the previous drafted token."""

    def __init__(self, hidden: int, width: int, eps: float, prefix: str):
        super().__init__()
        self.hidden_norm = RMSNorm(hidden, eps)
        self.embed_norm = RMSNorm(hidden, eps)
        self.mlp = DFlyMLP(2 * hidden, width, hidden, prefix)

    def forward(
        self, hidden: torch.Tensor, previous_embed: torch.Tensor
    ) -> torch.Tensor:
        combined = torch.cat(
            (self.hidden_norm(hidden), self.embed_norm(previous_embed)), -1
        )
        return hidden + self.mlp(combined)


class HYV4FlashGfx906DFly(nn.Module):
    def __init__(self, vllm_config: VllmConfig, dfly: DFlyConfig, target: nn.Module):
        super().__init__()
        text = vllm_config.model_config.hf_text_config
        unquantized = copy(vllm_config)
        unquantized.quant_config = None
        self.dfly = dfly
        self.query_width = dfly.query_width
        self.layers = nn.ModuleList(
            DFlyLayer(
                unquantized, text, target_layer, dfly.ffn_width, f"dfly.layers.{i}"
            )
            for i, target_layer in enumerate(dfly.target_kv_layers)
        )
        self.norm = RMSNorm(text.hidden_size, text.rms_norm_eps)
        self.fusion = DFlyFusion(text.hidden_size, text.rms_norm_eps, "dfly.fusion")
        self.hidden_correction = DFlyHiddenCorrection(
            text.hidden_size,
            dfly.correction_width,
            text.rms_norm_eps,
            "dfly.hidden_correction",
        )
        target_layers = target.model.layers
        for layer, index in zip(self.layers, dfly.target_kv_layers, strict=True):
            source, draft = target_layers[index].self_attn, layer.self_attn
            if source.cache is None or _latent_shape(source) != _latent_shape(draft):
                raise ValueError(
                    f"DFly target layer {index} has an incompatible latent cache"
                )
        self.target_caches = [
            target_layers[i].self_attn.cache for i in dfly.target_kv_layers
        ]
        self.target_index_attention = [
            target_layers[i].self_attn for i in dfly.target_index_layers
        ]
        if any(attention.indexer is None for attention in self.target_index_attention):
            raise ValueError("DFly target index layers must run their own indexer")
        self._embed = target.embed_input_ids
        self._target_logits = target.compute_logits
        head = copy(target.lm_head)
        head._parameters = dict(head._parameters)
        head.weight = nn.Parameter(target.lm_head.weight.detach().half(), requires_grad=False)
        self.__dict__["_draft_head"] = head
        self._logits_processor = copy(target.logits_processor)
        self._logits_processor.head_dtype = None

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden: torch.Tensor,
        attention: DFlyAttentionInputs | None,
    ) -> torch.Tensor:
        """Normalized hidden state of every block row `[T, hidden]`."""
        embeddings = self._embed(input_ids)
        blocks = embeddings.view(-1, self.query_width, embeddings.shape[-1])
        blocks[:, 0] = self.fusion(blocks[:, 0], target_hidden)
        hidden = embeddings
        for index, layer in enumerate(self.layers):
            if attention is None:
                hidden = layer(positions, hidden, None, None, None, None)
            else:
                hidden = layer(
                    positions,
                    hidden,
                    self.target_caches[index].kv_cache,
                    attention.slot_mapping,
                    attention.slots[index],
                    attention.counts[index],
                )
        return self.norm(hidden)

    def apply_hidden_correction(
        self, hidden: torch.Tensor, previous_ids: torch.Tensor
    ) -> torch.Tensor:
        return self.hidden_correction(hidden, self._embed(previous_ids))

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self._target_logits(hidden_states)

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Greedy draft tokens from an fp16 copy of the target's head shard: each
        rank's argmax over its vocabulary, then only (value, index) pairs are
        gathered. The target still verifies with its fp32 head. The drafter's
        logits processor has no fp32 head dtype, so the projection takes the
        skinny fp16 GEMV instead of an fp32-output rocBLAS GEMM four times slower."""
        return self._logits_processor.get_top_tokens(self._draft_head, hidden_states.half())

    def process_weights_after_loading(self) -> None:
        """Absorb each layer's kv_b once its linears are finalized, before any
        CUDA graph is captured."""
        for layer in self.layers:
            layer.self_attn.absorb_kv_b()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load `model.dfly_layers.*` checkpoint tensors; every parameter must
        be covered."""
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for checkpoint_name, weight in weights:
            local = checkpoint_name.removeprefix(DFLY_PREFIX)
            if local.startswith(IGNORED_DFLY_PREFIXES):
                continue
            name, shard = _parameter_name(local)
            if name not in params:
                raise ValueError(f"Unexpected DFly weight {checkpoint_name!r}")
            param = params[name]
            loader = getattr(param, "weight_loader", default_weight_loader)
            if shard is None:
                loader(param, weight)
            else:
                loader(param, weight, shard)
            loaded.add(name)
        missing = params.keys() - loaded
        if missing:
            raise ValueError(f"Missing DFly weights: {sorted(missing)}")
        return loaded


def _latent_shape(attention: HYV4FlashGfx906Attention) -> tuple[int, ...]:
    return (
        attention.num_local_heads,
        attention.qk_nope_head_dim,
        attention.qk_rope_head_dim,
        attention.kv_lora_rank,
        attention.v_head_dim,
    )


_MERGED_SHARDS = {".gate_proj.": 0, ".up_proj.": 1}


def _parameter_name(local: str) -> tuple[str, int | None]:
    """Draft parameter name (and merged shard) of a checkpoint tensor named
    relative to `model.dfly_layers.`."""
    shard = next((s for part, s in _MERGED_SHARDS.items() if part in local), None)
    for part in _MERGED_SHARDS:
        local = local.replace(part, ".gate_up_proj.")
    head, _, rest = local.partition(".")
    if head.isdigit():
        return f"layers.{head}.{rest}", shard
    if head == "final_norm":
        return f"norm.{rest}", shard
    if head == "mtp_fusion":
        return f"fusion.{rest}", shard
    if head == "hidden_correction" and rest.startswith(("gate_up_proj.", "down_proj.")):
        return f"hidden_correction.mlp.{rest}", shard
    return local, shard


def dfly_weights(model_config) -> Iterator[tuple[str, torch.Tensor]]:
    """Every `model.dfly_layers.*` tensor of the checkpoint, on the CPU."""
    for path in dfly_checkpoint_files(model_config):
        with safe_open(str(path), framework="pt", device="cpu") as file:
            for name in file.keys():
                if name.startswith(DFLY_PREFIX):
                    yield name, file.get_tensor(name)
