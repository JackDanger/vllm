# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HYV4 Flash text model on gfx906 (MI50/MI60).

gfx906 has no fp8 and no bf16 matrix hardware, so this backbone runs fp16
activations with fp32 residual hyper-connection streams, an fp32 head, and its
own sparse MLA and IndexPool kernels instead of upstream's AITER/fp8 path. Its
checkpoint loading, Engram hashing and MoE blocks are upstream's.
"""

import os
from collections.abc import Iterable

import torch
from torch import nn

from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fused_moe import moe_tripwire
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import fused_moe_make_expert_params_mapping
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    make_layers,
    maybe_prefix,
)
from vllm.models.hy_v4_flash.weight_utils import HYV4_MLP_MAPPER, HYV4_WEIGHTS_MAPPER
from vllm.models.hy_v4_flash.common.engram import FlashNgramHashState
from vllm.models.hy_v4_flash.common.model import (
    HYV4FlashForCausalLMMixin,
    HYV4FlashModelMixin,
)
from vllm.sequence import IntermediateTensors

from . import trace
from .attention import HYV4FlashGfx906Attention
from .engram import Gfx906FlashEngram
from .hc import HCHead, HCLayer
from .microbatch import measure_overlap, overlap_verdict, run_halves, run_single
from .moe import HYV4FlashFeedForward, HYV4FlashMoE

logger = init_logger(__name__)

PREFILL_DBO_MIN_TOKENS = 512
COMM_STREAM_PRIORITY = -1


def _normed(x: torch.Tensor, norm: RMSNorm | None) -> torch.Tensor:
    return norm(x) if norm is not None else x


def normalize_config(config):
    """Populate the aliases consumed by the shared HYV4 MoE implementation."""
    config.router_scaling_factor = config.routed_scaling_factor
    config.num_experts = config.n_routed_experts
    config.expert_hidden_dim = config.moe_intermediate_size
    config.num_shared_experts = config.n_shared_experts
    config.route_norm = config.norm_topk_prob
    return config


def _prefill_comm_stream() -> torch.cuda.Stream | None:
    """The stream a split prefill's collectives run on with HY4_PREFILL_DBO=1, taken at model init from the
    high-priority pool, which no other vLLM stream draws from: a stream taken from the shared pool at the first
    split prefill lands on whichever pool stream (and hardware queue) the loader and runner streams before it
    leave next, and best-3's 8K prefill ran 17% slower while the rank checkpoint took one more there."""
    if os.environ.get("HY4_PREFILL_DBO") != "1" or not torch.cuda.is_available():
        return None
    return torch.cuda.Stream(priority=COMM_STREAM_PRIORITY)


class HYV4FlashGfx906DecoderLayer(nn.Module):
    def __init__(self, config, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        self.layer_idx = int(prefix.rsplit(".", 1)[1])
        self.act_dtype = torch.get_default_dtype()
        quant_config = vllm_config.quant_config
        self.self_attn = HYV4FlashGfx906Attention(
            vllm_config, config, self.layer_idx, f"{prefix}.self_attn"
        )
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        dense = config.mlp_layer_types[self.layer_idx] == "dense"
        mlp_cls = HYV4FlashFeedForward if dense else HYV4FlashMoE
        self.mlp = mlp_cls(config, quant_config, f"{prefix}.mlp")
        self.block_type = "feedforward" if dense else "moe"
        self.hc_attn_layer = HCLayer(config, f"{prefix}.hc_attn_layer")
        self.hc_mlp_layer = HCLayer(config, f"{prefix}.hc_mlp_layer")

    def forward(self, positions: torch.Tensor, streams: torch.Tensor) -> torch.Tensor:
        return run_single(self.steps(positions, streams))

    def steps(self, positions: torch.Tensor, streams: torch.Tensor):
        """This layer as a forward generator (`microbatch`): yields its attention and MLP partials
        for their tensor-parallel reductions, then applies each sandwich norm to the reduced sum."""
        dtype = self.act_dtype
        streams = self.hc_attn_layer.prepare_input(streams)
        x, post = self.hc_attn_layer.pre(streams, dtype, self.input_layernorm)
        x = yield ("all_reduce", (self.layer_idx, "attn"), self.self_attn(positions, x))
        x = _normed(x, self.self_attn.output_norm)
        trace.record(f"L{self.layer_idx}.attn", x)
        streams, partial = HCLayer.post_into(x, streams, post, self.hc_mlp_layer)
        x, post = self.hc_mlp_layer.pre(streams, dtype, self.post_attention_layernorm, partial)
        x = yield ("all_reduce", (self.layer_idx, "mlp"), self.mlp(x))
        x = _normed(x, self.mlp.output_norm)
        trace.record(f"L{self.layer_idx}.mlp", x)
        return HCLayer.post(x, streams, post)


class HYV4FlashGfx906Model(HYV4FlashModelMixin, nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = normalize_config(vllm_config.model_config.hf_text_config)
        if not config.enable_ihc:
            raise ValueError("HYV4 Flash on gfx906 requires the iHC residual stream")
        self.config = config
        self.vocab_size = config.vocab_size
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: HYV4FlashGfx906DecoderLayer(config, vllm_config, prefix),
            prefix=f"{prefix}.layers",
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.hc_head = HCHead(config, f"{prefix}.hc_head")
        self.num_redundant_experts = 0
        self.init_engram(vllm_config, prefix)
        self.engram_hash_index = {
            layer_id - 1: index for index, layer_id in enumerate(config.engram_layer_ids or ())
        }
        self.captures_routed_experts = bool(vllm_config.model_config.enable_return_routed_experts)
        self._comm_stream = _prefill_comm_stream()
        self._overlap_confirmed = False
        self._expert_mapping = fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.num_experts,
            num_redundant_experts=0,
        )

    def init_engram(self, vllm_config: VllmConfig, prefix: str) -> None:
        from vllm.models.hy_v4_flash.common.engram import loads_dummy_weights

        self.loaded_parts = {}
        self.engram_hash = None
        self.local_engram_layer_ids = list(self.config.engram_layer_ids or ())
        dummy = loads_dummy_weights(vllm_config)
        if self.local_engram_layer_ids:
            self.engram_hash = FlashNgramHashState(self.config, dummy=dummy)
            for layer_id in self.local_engram_layer_ids:
                engram = Gfx906FlashEngram(
                    self.config,
                    self.engram_hash.layout,
                    layer_id,
                    f"{prefix}.layers.{layer_id - 1}.engram_layer",
                )
                store = getattr(self.config, "engram_external_tables", None)
                if dummy:
                    engram.multi_head_embedding.load_dummy()
                elif store:
                    engram.multi_head_embedding.load_store(store["manifest"], layer_id - 1)
                self.layers[layer_id - 1].engram_layer = engram
        self.token_lookback_depth = (
            self.config.engram_max_ngram_size - 1 if self.config.engram_layer_ids else 0
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self._expert_mapping

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        trace.begin_forward()
        hidden = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        trace.record("input_ids", input_ids)
        if lookback_token_ids is not None:
            trace.record("lookback", lookback_token_ids)
        hashes = None
        if self.engram_hash is not None:
            hashes = input_ids.new_empty(
                (
                    len(self.config.engram_layer_ids),
                    input_ids.numel(),
                    self.engram_hash.offsets.shape[1],
                ),
                dtype=torch.int32,
            )
            self.engram_hash.prepare_hashes_with_output(
                input_ids,
                lookback_token_ids,
                self.layers[0].self_attn.cache.prefix,
                hashes,
            )
        if not self._overlap_confirmed and self._first_eager_prefill(hidden.shape[0]):
            self._confirm_overlap(hidden.shape[0] // 2, hidden)
        split = self._prefill_split(hidden.shape[0])
        if split is None:
            return run_single(self._steps(hidden, positions, hashes))
        first, second = run_halves(
            self._steps(hidden[:split], positions[:split], None if hashes is None else hashes[:, :split]),
            self._steps(hidden[split:], positions[split:], None if hashes is None else hashes[:, split:]),
            split, hidden.shape[0], self._comm_stream,
        )
        return torch.cat((first, second))

    def _steps(self, hidden, positions, hashes):
        """The layers, Engram and the head as a forward generator over these rows (`microbatch`)."""
        for index, layer in enumerate(self.layers):
            hash_index = self.engram_hash_index.get(index)
            if hash_index is not None:
                hidden = layer.hc_attn_layer.prepare_input(hidden)
                trace.record(f"L{index}.hashes", hashes[hash_index])
                hidden = yield from layer.engram_layer.steps(hidden, hashes[hash_index])
                trace.record(f"L{index}.engram", hidden)
            hidden = yield from layer.steps(positions, hidden)
        hidden = self.hc_head(hidden)
        return torch.nn.functional.rms_norm(
            hidden, (hidden.shape[-1],), self.norm.weight.float(), self.norm.variance_epsilon
        )

    def _first_eager_prefill(self, num_tokens: int) -> bool:
        """Whether this is an eager step of at least PREFILL_DBO_MIN_TOKENS rows at TP > 1 with a communication
        stream: the startup profile run's forward is the first, on every rank, before any request."""
        return (
            self._comm_stream is not None
            and num_tokens >= PREFILL_DBO_MIN_TOKENS
            and get_tensor_model_parallel_world_size() > 1
            and not torch.cuda.is_current_stream_capturing()
            and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE
        )

    def _confirm_overlap(self, split: int, hidden: torch.Tensor) -> None:
        """At the first eager prefill-sized step (the profile run), measure whether a half's all-reduce on the
        communication stream runs beside a GEMM on the main stream, and drop the stream (prefill runs unsplit)
        on every rank when the worst rank hides less than `DBO_MIN_HIDDEN` of it. It needs no cache metadata, so
        it runs before any request is served, and its temporaries count in the profiled peak."""
        self._overlap_confirmed = True
        keep, worst = overlap_verdict(measure_overlap(self._comm_stream, split, hidden.shape[-1], hidden.dtype))
        if keep:
            logger.info("Prefill DBO: the communication stream hides %.0f%% of a half's all-reduce", worst * 100)
            return
        logger.error("DBO comm stream does not overlap compute (hidden %.0f%%); running prefill unsplit",
                     worst * 100)
        self._comm_stream = None

    def _prefill_split(self, num_tokens: int) -> int | None:
        """Where to split this step's rows into two halves whose collectives overlap each other's
        compute (`microbatch.run_halves`), or None to run it unsplit: only an eager, untraced,
        non-uniform step of at least PREFILL_DBO_MIN_TOKENS rows, with HY4_PREFILL_DBO=1 (a communication
        stream), at TP > 1, with nothing else in the forward issuing collectives (routed-experts capture,
        MoE tripwire). A step of that many rows left unsplit logs its first refusing condition, once per
        condition."""
        if num_tokens < PREFILL_DBO_MIN_TOKENS:
            return None
        refusal = self._split_refusal(num_tokens)
        if refusal is not None:
            logger.info_once("Prefill DBO: a step of %d+ rows runs unsplit: %s", PREFILL_DBO_MIN_TOKENS, refusal,
                             scope="local")
            return None
        return num_tokens // 2

    def _split_refusal(self, num_tokens: int) -> str | None:
        refusals = (
            (lambda: self._comm_stream is None, "no communication stream"),
            (lambda: get_tensor_model_parallel_world_size() == 1, "TP 1"),
            (lambda: trace.DIRECTORY, "HY4_TRACE_DIR"),
            (lambda: self.captures_routed_experts, "routed-experts capture"),
            (lambda: moe_tripwire.ENABLED, "MoE tripwire"),
            (torch.cuda.is_current_stream_capturing, "graph capture"),
            (lambda: get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE, "CUDA graph mode"),
        )
        for refuses, reason in refusals:
            if refuses():
                return reason
        meta = self.layers[0].self_attn.cache.metadata()
        if meta is None:
            return "no Flash cache metadata"
        if meta.uniform_query_len is not None:
            return "uniform query length"
        if meta.num_actual_tokens != num_tokens:
            return "metadata token count differs from the step's"
        return None

    def verify_loaded_parts(self) -> None:
        for layer_id in self.local_engram_layer_ids:
            engram = self.layers[layer_id - 1].engram_layer
            if engram.multi_head_embedding.host is None:
                raise ValueError(f"Missing Engram table for layer {layer_id}")
        if self.engram_hash is not None and self.engram_hash.layout.lookup_table is None:
            raise ValueError("Missing Engram token map")


class HYV4FlashGfx906ForCausalLM(HYV4FlashForCausalLMMixin, nn.Module):
    supports_lora = False
    supports_pp = False
    requires_raw_input_tokens = True
    packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    hf_to_vllm_mapper = HYV4_MLP_MAPPER | WeightsMapper(
        orig_to_new_substr={".compressed_indexer.": ".indexer."},
        orig_to_new_prefix={"vit.": None},
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        if get_pp_group().world_size > 1:
            raise NotImplementedError("HYV4 Flash on gfx906 does not support PP")
        config = vllm_config.model_config.hf_text_config
        self.config = config
        quant_config = vllm_config.quant_config
        if quant_config is not None:
            quant_config.packed_modules_mapping = self.packed_modules_mapping
        self.model = HYV4FlashGfx906Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            params_dtype=torch.float32,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.init_weight_loading(vllm_config)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    @staticmethod
    def get_model_state_cls():
        from .model_state import HYV4FlashModelState

        return HYV4FlashModelState

    def process_weights_after_loading(self) -> None:
        """Absorb each attention layer's kv_b and permute IndexPool's pooling
        weights once, before the KV cache is sized and graphs are captured."""
        for layer in self.model.layers:
            layer.self_attn.absorb_kv_b()
            if layer.self_attn.indexer is not None:
                layer.self_attn.indexer.prepare()

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states.float())

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()

    def rank_checkpoint_extras(self) -> dict[str, torch.Tensor]:
        """What `load_weights` sets outside parameters: the Engram token map, which `load_lookup`
        turns into the hash's non-persistent buffers and sizes."""
        hashing = self.model.engram_hash
        if hashing is None or hashing.layout.lookup_table is None:
            return {}
        return {"engram_lookup_table": torch.from_numpy(hashing.layout.lookup_table.copy())}

    def restore_rank_checkpoint_extras(self, extras: dict[str, torch.Tensor]) -> None:
        if "engram_lookup_table" in extras:
            self.model.engram_hash.load_lookup(extras["engram_lookup_table"])

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        with self.weight_loading_session():
            loaded = AutoWeightsLoader(self).load_weights(
                self._target_weights(weights), mapper=self.hf_to_vllm_mapper
            )
            self._loaded_weights.update(loaded)
            return loaded


__all__ = ["HYV4FlashGfx906ForCausalLM", "HYV4_WEIGHTS_MAPPER"]
