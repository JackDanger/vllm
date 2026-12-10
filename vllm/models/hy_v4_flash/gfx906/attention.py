# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HYV4 Flash gated sparse MLA on gfx906.

Projections follow the upstream ROCm layer. Attention runs in the absorbed
latent form: each local head's query is mapped into the 512-wide latent by
`W_UK`, attends over its selected `[kv_c | k_pe]` cache rows with the learnable
sink in the softmax denominator, and the latent result is mapped out by `W_UV`.
Window layers select the last `sliding_window` positions; sparse layers ask
the IndexPool indexer.
"""

import torch
from torch import nn

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.model_executor.layers.utils import dispatch_unquantized_gemm
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.models.hy_v4_flash.configs import SLIDING_ATTENTION

from . import trace
from .cache import FlashCache, FlashCacheMetadata
from .indexer import FlashGfx906Indexer
from .latent_heads import head_projection
from .selection_snapshot import SelectionSnapshot
from .sparse_mla import (
    DECODE_SPLIT_TOKENS,
    contiguous_mla,
    rope_query,
    sparse_mla,
    write_latent_rows,
)


def _plain_rope(parameters: dict) -> dict:
    """1-D RoPE equivalent to the config's MRoPE for text, where all axes agree."""
    return {
        k: v
        for k, v in parameters.items()
        if k not in ("mrope_section", "mrope_interleaved")
    }


def contiguous_slots(
    meta: FlashCacheMetadata, kind: str, window: int | None, width: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache slots of each row's last `window` (or all) causal positions, packed.

    Every layer of one cache group shares this batch's metadata object, so the
    result is computed once per step and kept on it. Padding rows (slot < 0)
    select nothing.
    """
    key = f"_hy4_{kind}_slots"
    cached = getattr(meta, key, None)
    if cached is not None:
        return cached
    position = meta.token_position
    first = position * 0 if window is None else (position - window + 1).clamp_min(0)
    count = position + 1 if window is None else (position + 1).clamp(0, window)
    count = torch.where(meta.slot_mapping >= 0, count, 0)
    columns = torch.arange(width, device=position.device)
    logical = torch.where(columns[None] < count[:, None], first[:, None] + columns, -1)
    cached = meta.slots(meta.token_request(), logical), count.int()
    setattr(meta, key, cached)
    return cached


class HYV4FlashGfx906Attention(nn.Module):
    def __init__(self, vllm_config, config, layer_idx, prefix):
        super().__init__()
        self.is_window_layer = config.layer_types[layer_idx] == SLIDING_ATTENTION
        rope_parameters = _plain_rope(config.rope_for_layer(layer_idx))
        self.layer_idx = layer_idx
        self.act_dtype = torch.get_default_dtype()
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        window = self.is_window_layer
        self.num_heads = (
            config.swa_num_attention_heads if window else config.num_attention_heads
        )
        tp = get_tensor_model_parallel_world_size()
        self.num_local_heads = self.num_heads // tp
        self.qk_nope_head_dim = (
            config.swa_qk_nope_head_dim if window else config.qk_nope_head_dim
        )
        self.qk_rope_head_dim = (
            config.swa_qk_rope_head_dim if window else config.qk_rope_head_dim
        )
        self.v_head_dim = config.swa_v_head_dim if window else config.v_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.scaling = self.qk_head_dim**-0.5
        self.sliding_window = config.sliding_window
        self.topk_width = config.index_topk
        if self.kv_lora_rank != 512 or self.qk_rope_head_dim != 64:
            raise ValueError("Flash sparse MLA requires latent512 + rotary64 KV")
        quant = vllm_config.quant_config
        self.q_a_proj = ReplicatedLinear(
            config.hidden_size,
            self.q_lora_rank,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.q_a_proj",
        )
        self.kv_a_proj_with_mqa = ReplicatedLinear(
            config.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.kv_a_proj_with_mqa",
        )
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, config.rms_norm_eps)
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, config.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            self.q_lora_rank,
            self.num_heads * self.qk_head_dim,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.q_b_proj",
        )
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.linear_gate = ColumnParallelLinear(
            config.hidden_size,
            self.num_heads * self.v_head_dim,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.linear_gate",
        )
        self.o_proj = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            self.qk_rope_head_dim,
            max_position=vllm_config.model_config.max_model_len,
            rope_parameters=rope_parameters,
            is_neox_style=False,
        )
        self.learnable_sink_param = nn.Parameter(
            torch.full((self.num_local_heads,), -float("inf"), dtype=torch.float32),
            requires_grad=False,
        )
        self.learnable_sink_param.weight_loader = self._load_sink
        self.cache = self._make_cache(vllm_config, prefix)
        self.indexer = (
            None
            if window
            else self._make_indexer(vllm_config, config, rope_parameters, prefix)
        )
        self.selection_snapshot: SelectionSnapshot | None = None
        self.post_proj_norm = (
            RMSNorm(config.hidden_size, config.rms_norm_eps)
            if config.sandwich_norm and (window or not config.dsa_skip_attn_post_norm)
            else None
        )
        self.w_uk: torch.Tensor | None = None
        self.w_uv: torch.Tensor | None = None
        self.input_weight: torch.Tensor | None = None
        self.input_splits: tuple[int, int, int] = (0, 0, 0)

    def _make_cache(self, vllm_config, prefix) -> FlashCache | None:
        """The latent cache this layer owns and registers with the engine."""
        return FlashCache(
            f"{prefix}.attn",
            vllm_config.cache_config,
            self.kv_lora_rank + self.qk_rope_head_dim,
            torch.get_default_dtype(),
            sliding_window=self.sliding_window if self.is_window_layer else None,
        )

    def _make_indexer(
        self, vllm_config, config, rope_parameters, prefix
    ) -> FlashGfx906Indexer | None:
        """The IndexPool indexer a sparse layer selects its history with."""
        return FlashGfx906Indexer(
            vllm_config, _IndexerConfig(config, rope_parameters), f"{prefix}.indexer"
        )

    def _load_sink(self, param: torch.Tensor, loaded: torch.Tensor) -> None:
        local = self.num_local_heads
        start = get_tensor_model_parallel_rank() * local
        default_weight_loader(param, loaded.narrow(0, start, local))

    def absorb_kv_b(self) -> None:
        """Split kv_b into per-head W_UK / W_UV, whatever its quantization.

        Runs once after loading, so the weights exist before the KV cache is
        sized and before any CUDA graph is captured.
        """
        if self.w_uk is not None:
            return
        lora = self.kv_lora_rank
        eye = torch.eye(lora, dtype=self.act_dtype, device=self.learnable_sink_param.device)
        weight_t = self.kv_b_proj(eye)[0].view(
            lora, self.num_local_heads, self.qk_nope_head_dim + self.v_head_dim
        )
        self.w_uk = weight_t[..., : self.qk_nope_head_dim].permute(1, 2, 0).contiguous()
        self.w_uv = weight_t[..., self.qk_nope_head_dim :].transpose(0, 1).contiguous()
        self._merge_input_projections()

    def _merge_input_projections(self) -> None:
        """Stack q_a, kv_a and the output gate, the three projections of the layer input, into one
        weight so a step runs one skinny GEMM for them, and point the three parameters at its rows.

        On gfx906 every graph node also costs idle time when a FULL graph completes, so two fewer
        nodes per layer matter beyond the GEMMs' own time. Quantized projections keep their own."""
        layers = (self.q_a_proj, self.kv_a_proj_with_mqa, self.linear_gate)
        weights = [layer.weight for layer in layers]
        if any(weight.dtype != self.act_dtype or weight.dim() != 2 for weight in weights):
            return
        merged = torch.cat([weight.data for weight in weights], dim=0).contiguous()
        offset = 0
        for layer, weight in zip(layers, weights):
            rows = weight.shape[0]
            layer.weight.data = merged[offset : offset + rows]
            offset += rows
        self.input_weight = merged
        self.input_splits = tuple(weight.shape[0] for weight in weights)

    def _selected_slots(
        self, meta: FlashCacheMetadata, hidden_states, q_c
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Selected cache slots per row, their counts, and whether every row's
        selection is a contiguous run ending at its own position."""
        if self.indexer is None:
            slots, counts = contiguous_slots(
                meta, "window", self.sliding_window, self.sliding_window
            )
            return slots, counts, True
        selected = self.indexer(hidden_states, q_c)
        if self.selection_snapshot is not None:
            self.selection_snapshot.record(meta, selected)
        if selected is None:
            slots, counts = contiguous_slots(meta, "causal", None, self.topk_width)
            return slots, counts, True
        logical, counts = selected
        return meta.slots(meta.token_request(), logical), counts, False

    def project(self, hidden_states):
        """Each row's compressed query `q_c`, per-head query `q` (RoPE part not
        yet rotated), raw `kv_a_proj` output `kv` (`[latent | key RoPE]`) and the
        output gate's pre-activation `gate`."""
        num_tokens = hidden_states.shape[0]
        if self.input_weight is not None:
            q_a, kv, gate = dispatch_unquantized_gemm()(
                self.q_a_proj, hidden_states, self.input_weight, None
            ).split(self.input_splits, dim=-1)
        else:
            q_a = self.q_a_proj(hidden_states)[0]
            kv = self.kv_a_proj_with_mqa(hidden_states)[0]
            gate = self.linear_gate(hidden_states)[0]
        q_c = self.q_a_layernorm(q_a)
        q = self.q_b_proj(q_c)[0].view(num_tokens, self.num_local_heads, self.qk_head_dim)
        return q_c, q, kv, gate

    def write_latent(self, kv, positions, slots, cache):
        """Normalize, rotate and store each token's latent cache row."""
        write_latent_rows(
            kv, self.kv_a_layernorm.weight, self.kv_a_layernorm.variance_epsilon, positions,
            self.rotary_emb.cos_sin_cache, slots, cache,
        )

    def absorb_query(self, q, positions):
        """`[T, H, lora + rope]` queries in the absorbed form `sparse_mla` reads."""
        q_full = q.new_empty((q.shape[0], self.num_local_heads, self.kv_lora_rank + self.qk_rope_head_dim))
        head_projection(q[:, :, : self.qk_nope_head_dim], self.w_uk, q_full[..., : self.kv_lora_rank])
        rope_query(q, positions, self.rotary_emb.cos_sin_cache, self.qk_nope_head_dim,
                   q_full[..., self.kv_lora_rank :])
        return q_full

    def expand_latent(self, latent, gate, out=None):
        """Gated per-head values `[T, H, v]` of attention-weighted latents
        `[T, H, lora]`: `latent @ W_UV` times `sigmoid(gate)`."""
        if out is None:
            out = latent.new_empty((latent.shape[0], self.num_local_heads, self.v_head_dim))
        head_projection(latent, self.w_uv, out, gate)
        return out

    def finish(self, out):
        """Project the gated per-head values out and apply the post norm."""
        out = self.o_proj(out.flatten(1))[0]
        return self.post_proj_norm(out) if self.post_proj_norm is not None else out

    @property
    def output_norm(self) -> RMSNorm | None:
        """The sandwich RMSNorm on this layer's reduced output."""
        return self.post_proj_norm

    def forward(self, positions, hidden_states):
        """This rank's o_proj partial, before the tensor-parallel reduce and `output_norm`, which the
        decoder layer applies (`finish` does both, for the drafter)."""
        q_c, q, kv, gate = self.project(hidden_states)
        out = hidden_states.new_empty(
            hidden_states.shape[0], self.num_local_heads, self.v_head_dim
        )
        _attend(self, hidden_states, q_c, q, kv, positions, gate, out)
        return self.o_proj.quant_method.apply(self.o_proj, out.flatten(1), None)


@eager_break_during_capture
def _attend(layer, hidden_states, q_c, q, kv, positions, gate, out):
    """Write `out` with the layer's gated sparse attention (the latent result
    through W_UV, times sigmoid(gate)); reads per-batch metadata.

    Everything that depends on the batch's metadata (cache writes, selection,
    the indexer and the attention kernel) runs here, so a breakable CUDA graph
    replays it eagerly between captured segments. A uniform batch issues only
    device work on the runner's persistent buffers, so a FULL graph captures
    it; it never takes the contiguous prefill kernel, whose row segments are
    host-side.
    """
    meta = layer.cache.metadata()
    if meta is None:
        out.zero_()
        return
    if layer.w_uk is None:
        raise RuntimeError("HYV4 Flash attention ran before absorb_kv_b")
    tokens = meta.num_actual_tokens
    out[tokens:].zero_()
    cache = layer.cache.kv_cache
    layer.write_latent(kv[:tokens], positions[:tokens], meta.slot_mapping, cache)
    slots, counts, contiguous = layer._selected_slots(meta, hidden_states, q_c)
    if trace.DIRECTORY:
        trace.record(f"L{layer.layer_idx}.counts", counts)
        trace.record(f"L{layer.layer_idx}.slots", slots.clamp_min(0))
    q_full = layer.absorb_query(q[:tokens], positions[:tokens])
    if contiguous and meta.uniform_query_len is None and tokens > DECODE_SPLIT_TOKENS:
        starts = meta.query_start_loc_cpu
        latent = contiguous_mla(
            q_full,
            cache,
            slots,
            counts,
            meta.token_position,
            [(starts[r], starts[r + 1]) for r in range(meta.num_reqs)],
            layer.learnable_sink_param,
            layer.scaling,
            layer.kv_lora_rank,
        )
    else:
        latent = sparse_mla(
            q_full,
            cache,
            slots,
            counts,
            layer.learnable_sink_param,
            layer.scaling,
            layer.kv_lora_rank,
        )
    layer.expand_latent(latent, gate[:tokens], out[:tokens])


class _IndexerConfig:
    """The layer's config view with its own RoPE parameters, for the indexer."""

    def __init__(self, config, rope_parameters):
        self._config = config
        self.rope_parameters = rope_parameters

    def __getattr__(self, name):
        return getattr(self._config, name)
