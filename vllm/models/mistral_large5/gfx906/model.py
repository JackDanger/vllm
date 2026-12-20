# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import re
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncCalculator
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import HasInnerState, IsHybrid
from vllm.models.mistral_large5.gfx906.bf16_gemv import Bf16HeadMethod, bf16_linear
from vllm.models.mistral_large5.gfx906.gdp import (
    GDP_STATE_DTYPES,
    MistralGDPAttention,
    gdp_state_shape,
)
from vllm.models.mistral_large5.gfx906.mxfp4_moe import mxfp4_latent_experts
from vllm.models.mistral_large5.gfx906.sparse_mqa import MistralSparseMQAAttention
from vllm.models.mistral_large5.layer_pattern import blocks_of_sublayers
from vllm.sequence import IntermediateTensors

OUTPUT_DOWNSCALE = 1.0 / 32.0
HOST_ALL_REDUCE_FP16_ELEMENTS = 32 * 3072
MXFP8_MAX = 448.0


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * weight


def clamped_relu2(x: torch.Tensor, clamp: float) -> torch.Tensor:
    return torch.relu(clamp * torch.tanh(x.float() / clamp)).square()


def row_parallel_fp32(layer: RowParallelLinear, x: torch.Tensor) -> torch.Tensor:
    out, _ = layer((x.float() * OUTPUT_DOWNSCALE).to(layer.weight.dtype))
    return out.float() / OUTPUT_DOWNSCALE


def mxfp8_grid(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    rows, groups = scale.shape
    if weight.shape[0] != rows or weight.shape[1] % groups:
        raise ValueError(f"qscale {tuple(scale.shape)} for weight {tuple(weight.shape)}")
    grouped = weight.float().view(rows, groups, -1)
    scale = scale.float().view(rows, groups, 1)
    on_grid = (grouped / scale).clamp(-MXFP8_MAX, MXFP8_MAX).to(torch.float8_e4m3fn)
    return (on_grid.float() * scale).view_as(weight)


def fp32_param(*shape: int) -> nn.Parameter:
    return nn.Parameter(torch.empty(*shape, dtype=torch.float32), requires_grad=False)


def bf16_param(*shape: int) -> nn.Parameter:
    return nn.Parameter(torch.empty(*shape, dtype=torch.bfloat16), requires_grad=False)


def host_reducible(tokens: int, width: int) -> bool:
    return tokens * width * 2 <= HOST_ALL_REDUCE_FP16_ELEMENTS


class WideConnection(nn.Module):
    def __init__(self, streams: int, max_forget: float, writes: bool) -> None:
        super().__init__()
        self.read_logit = fp32_param(streams)
        self.max_forget = max_forget
        self.writes = writes
        if writes:
            self.write_logit = fp32_param(streams)
            self.retention_logit = fp32_param(streams)

    def prepare(self) -> None:
        self.read_weight = self.read_logit.sigmoid()
        if self.writes:
            self.write_weight = (2 * self.write_logit.sigmoid())[:, None]
            self.retention = (1 - self.max_forget * torch.sigmoid(-self.retention_logit))[:, None]

    def read(self, streams: torch.Tensor) -> torch.Tensor:
        return torch.einsum("s,tsh->th", self.read_weight, streams)

    def write(self, streams: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        return streams * self.retention + update.float()[:, None, :] * self.write_weight


class ClampedReLU2FFN(nn.Module):
    def __init__(self, hidden: int, intermediate: int, clamp: float, prefix: str):
        super().__init__()
        self.clamp = clamp
        self.w1 = ColumnParallelLinear(hidden, intermediate, bias=False, prefix=f"{prefix}.w1")
        self.w2 = RowParallelLinear(
            intermediate, hidden, bias=False, input_is_parallel=True, prefix=f"{prefix}.w2"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden, _ = self.w1(x)
        return row_parallel_fp32(self.w2, clamped_relu2(hidden, self.clamp))


class LatentMoE(nn.Module):
    def __init__(self, config, prefix: str):
        super().__init__()
        tp = get_tensor_model_parallel_world_size()
        hidden = config.hidden_size
        latent = config.moe_latent_size
        experts = config.n_routed_experts
        intermediate = config.moe_intermediate_size // tp
        self.top_k = config.num_experts_per_tok
        self.routed_scale = config.routed_scaling_factor
        self.clamp = config.activation_tanh_clamp_scale
        self.eps = config.rms_norm_eps
        self.experts = experts
        self.latent = latent
        self.gate_down = bf16_param(experts + latent, hidden)
        self.router_biases = fp32_param(experts)
        self.latent_norm = fp32_param(latent)
        self.up_proj = bf16_param(hidden, latent)
        u8 = dict(dtype=torch.uint8)
        self.w1 = nn.Parameter(torch.empty(experts, intermediate, latent // 2, **u8), requires_grad=False)
        self.w1_scale = nn.Parameter(torch.empty(experts, intermediate, latent // 32, **u8), requires_grad=False)
        self.w2 = nn.Parameter(torch.empty(experts, latent, intermediate // 2, **u8), requires_grad=False)
        self.w2_scale = nn.Parameter(torch.empty(experts, latent, intermediate // 32, **u8), requires_grad=False)
        self.shared = ClampedReLU2FFN(
            hidden, config.moe_intermediate_size, self.clamp, f"{prefix}.shared"
        )

    def routed_partial(self, shortcut: torch.Tensor) -> torch.Tensor:
        logits, latent = bf16_linear(shortcut, self.gate_down).split([self.experts, self.latent], dim=-1)
        scores = logits.sigmoid()
        topk_ids = (scores + self.router_biases).topk(self.top_k, dim=-1).indices
        weights = scores.gather(1, topk_ids)
        weights = weights / weights.sum(dim=-1, keepdim=True) * self.routed_scale
        return mxfp4_latent_experts(
            latent, topk_ids.to(torch.int32), weights, self.w1, self.w1_scale, self.w2, self.w2_scale,
            self.clamp,
        )

    def update(self, routed: torch.Tensor, ffn_input: torch.Tensor) -> torch.Tensor:
        return bf16_linear(rms_norm(routed, self.latent_norm, self.eps), self.up_proj) + self.shared(ffn_input)


class Block(nn.Module):
    def __init__(self, vllm_config: VllmConfig, index: int, prefix: str):
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        streams = config.num_residual_streams
        forget = config.wide_residual_max_forget
        self.eps = config.rms_norm_eps
        self.mixer_connection = WideConnection(streams, forget, writes=True)
        self.mixer_norm = fp32_param(config.hidden_size)
        if config.layer_types[index] == "linear_attention":
            self.mixer = MistralGDPAttention(vllm_config=vllm_config, prefix=f"{prefix}.mixer")
        else:
            self.mixer = MistralSparseMQAAttention(vllm_config=vllm_config, prefix=f"{prefix}.mixer")
        self.ffn_type = config.ffn_layer_types[index]
        if self.ffn_type == "none":
            return
        self.ffn_connection = WideConnection(streams, forget, writes=True)
        self.ffn_norm = fp32_param(config.hidden_size)
        if self.ffn_type == "moe":
            self.shortcut_connection = WideConnection(streams, forget, writes=False)
            self.shortcut_norm = fp32_param(config.hidden_size)
            self.ffn = LatentMoE(config, f"{prefix}.ffn")
        else:
            self.ffn = ClampedReLU2FFN(
                config.hidden_size,
                config.intermediate_size,
                config.activation_tanh_clamp_scale,
                f"{prefix}.ffn",
            )

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        mixer_input = rms_norm(self.mixer_connection.read(streams), self.mixer_norm, self.eps)
        mixed = self.mixer(mixer_input.to(torch.float16))
        if self.ffn_type == "moe":
            return self.moe_forward(streams, mixed)
        streams = self.mixer_connection.write(streams, row_parallel_fp32(self.mixer.o_proj, mixed))
        if self.ffn_type == "none":
            return streams
        ffn_input = rms_norm(self.ffn_connection.read(streams), self.ffn_norm, self.eps)
        return self.ffn_connection.write(streams, self.ffn(ffn_input.to(torch.float16)))

    def moe_forward(self, streams: torch.Tensor, mixed: torch.Tensor) -> torch.Tensor:
        shortcut = rms_norm(self.shortcut_connection.read(streams), self.shortcut_norm, self.eps)
        routed = self.ffn.routed_partial(shortcut)
        o_proj = self.mixer.o_proj
        if host_reducible(streams.shape[0], o_proj.output_size + routed.shape[1]):
            partial = o_proj.quant_method.apply(
                o_proj, (mixed.float() * OUTPUT_DOWNSCALE).to(o_proj.weight.dtype)
            )
            reduced = tensor_model_parallel_all_reduce(torch.cat([partial.float(), routed], dim=-1))
            mixer_update, routed = reduced.split([o_proj.output_size, routed.shape[1]], dim=-1)
            mixer_update = mixer_update / OUTPUT_DOWNSCALE
        else:
            mixer_update = row_parallel_fp32(o_proj, mixed)
            routed = tensor_model_parallel_all_reduce(routed)
        streams = self.mixer_connection.write(streams, mixer_update)
        ffn_input = rms_norm(self.ffn_connection.read(streams), self.ffn_norm, self.eps)
        return self.ffn_connection.write(streams, self.ffn.update(routed, ffn_input.to(torch.float16)))


class MistralLarge5Model(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str):
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.streams = config.num_residual_streams
        self.eps = config.rms_norm_eps
        self.embed = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, prefix=f"{prefix}.embed"
        )
        self.layers = nn.ModuleList(
            Block(vllm_config, index, f"{prefix}.layers.{index}")
            for index in range(config.num_hidden_layers)
        )
        self.readout = WideConnection(self.streams, 0.0, writes=False)
        self.norm = fp32_param(config.hidden_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embed(input_ids).float()
        streams = embedded[:, None, :].repeat(1, self.streams, 1)
        for layer in self.layers:
            streams = layer(streams)
        return rms_norm(self.readout.read(streams), self.norm, self.eps)


class MistralLarge5ForCausalLM(nn.Module, HasInnerState, IsHybrid):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        if vllm_config.cache_config.mamba_cache_mode == "all":
            raise ValueError(
                "Mistral Large 5 on gfx906 checkpoints GDP state only at aligned blocks: "
                "serve prefix caching with --mamba-cache-mode align"
            )
        if vllm_config.model_config.dtype != torch.float16:
            raise ValueError("Mistral Large 5 on gfx906 runs --dtype float16")
        self.config = config
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.model = MistralLarge5Model(vllm_config, "model")
        self.lm_head = ParallelLMHead(
            config.vocab_size, config.hidden_size, params_dtype=torch.bfloat16, prefix="lm_head"
        )
        self.lm_head.quant_method = Bf16HeadMethod()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.blocks = blocks_of_sublayers(config.hybrid_layer_pattern)

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        return GDP_STATE_DTYPES

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        return gdp_state_shape(
            vllm_config.model_config.hf_text_config,
            vllm_config.parallel_config.tensor_parallel_size,
        )

    @classmethod
    def get_mamba_state_copy_func(cls):
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_ids is None:
            raise ValueError("Mistral Large 5 on gfx906 takes token ids")
        return self.model(input_ids)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states.float())

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = CheckpointLoader(self)
        for name, tensor in weights:
            loader.load(name, tensor)
        return loader.finish()


SKIPPED = re.compile(r"^(mtp|vision_encoder|vision_language_adapter|patch_merger|pre_mm_projector_norm)[._]")
SUBLAYER = re.compile(r"^layers\.(\d+)\.(.+)$")
QSCALE = ".qscale_weight"


class CheckpointLoader:
    def __init__(self, model: MistralLarge5ForCausalLM) -> None:
        self.model = model
        self.rank = model.tp_rank
        self.tp = model.tp_size
        self.params = dict(model.named_parameters())
        self.loaded: set[str] = set()
        self.pending: dict[str, dict[str, torch.Tensor]] = {}

    def finish(self) -> set[str]:
        if self.pending:
            raise ValueError(f"weights without their qscale pair: {sorted(self.pending)[:5]}")
        missing = set(self.params) - self.loaded
        if missing:
            raise ValueError(f"{len(missing)} parameters not loaded, e.g. {sorted(missing)[:5]}")
        for module in self.model.modules():
            if isinstance(module, WideConnection):
                module.prepare()
            if isinstance(module, MistralSparseMQAAttention):
                module.warm_prefill_kernels()
        return self.loaded

    def put(self, name: str, value: torch.Tensor) -> None:
        param = self.params[name]
        if param.shape != value.shape:
            raise ValueError(f"{name}: checkpoint {tuple(value.shape)} vs {tuple(param.shape)}")
        if param.dtype.is_floating_point and not torch.isfinite(value).all():
            raise ValueError(f"{name}: non-finite values")
        if param.dtype == torch.float16 and value.float().abs().max() > 65504:
            raise ValueError(f"{name}: exceeds fp16 range")
        param.data.copy_(value.to(param.dtype))
        self.loaded.add(name)

    def put_rows(self, name: str, value: torch.Tensor, dim: int = 0) -> None:
        size = self.params[name].shape[dim]
        self.put(name, value.narrow(dim, self.rank * size, size))

    def load(self, name: str, tensor: torch.Tensor) -> None:
        if SKIPPED.match(name):
            return
        if name.endswith(QSCALE) or self.has_qscale(name):
            base = name[: -len(QSCALE)] if name.endswith(QSCALE) else name[: -len(".weight")]
            pair = self.pending.setdefault(base, {})
            pair["scale" if name.endswith(QSCALE) else "weight"] = tensor
            if len(pair) == 2:
                del self.pending[base]
                self.load_dense(base + ".weight", mxfp8_grid(pair["weight"], pair["scale"]))
            return
        self.load_dense(name, tensor)

    def has_qscale(self, name: str) -> bool:
        match = SUBLAYER.match(name)
        if not match or not name.endswith(".weight"):
            return False
        rest = match.group(2)
        if rest.startswith(("ffn.ffn.", "shared_experts.", "attention.indexer.wq_b")):
            return True
        block = self.model.model.layers[self.model.blocks[int(match.group(1))]]
        return (
            isinstance(block.mixer, MistralSparseMQAAttention)
            and rest in ("attention.wq.weight", "attention.wk.weight", "attention.wv.weight", "attention.wo.weight")
        )

    def load_dense(self, name: str, tensor: torch.Tensor) -> None:
        top = {
            "tok_embeddings.weight": "model.embed.weight",
            "norm.weight": "model.norm",
            "wide_residual_readout.read_logit": "model.readout.read_logit",
            "output.weight": "lm_head.weight",
        }
        if name in top:
            target = top[name]
            if target.endswith(("embed.weight", "lm_head.weight")):
                self.put_vocab(target, tensor)
            else:
                self.put(target, tensor)
            return
        match = SUBLAYER.match(name)
        if not match:
            raise ValueError(f"unexpected checkpoint tensor {name}")
        sublayer, rest = int(match.group(1)), match.group(2)
        index = self.model.blocks[sublayer]
        block = self.model.model.layers[index]
        prefix = f"model.layers.{index}"
        if rest.startswith("attention.") or rest.startswith(("attention_connection.", "attention_norm.")):
            self.load_mixer(block, prefix, rest, tensor)
        else:
            self.load_ffn(prefix, rest, tensor)

    def put_vocab(self, target: str, tensor: torch.Tensor) -> None:
        param = self.params[target]
        rows = param.shape[0]
        start = self.rank * rows
        part = tensor[start : start + rows]
        if part.shape[0] < rows:
            part = torch.cat([part, part.new_zeros(rows - part.shape[0], part.shape[1])])
        self.put(target, part)

    def load_connection(self, prefix: str, kind: str, rest: str, tensor: torch.Tensor) -> None:
        leaf = {
            "reader.read_logit": "read_logit",
            "read_logit": "read_logit",
            "writer.write_logit": "write_logit",
            "writer.discount.retention_logit": "retention_logit",
        }[rest]
        self.put(f"{prefix}.{kind}.{leaf}", tensor)

    def load_mixer(self, block: Block, prefix: str, rest: str, tensor: torch.Tensor) -> None:
        if rest.startswith("attention_connection."):
            self.load_connection(prefix, "mixer_connection", rest.split(".", 1)[1], tensor)
            return
        if rest == "attention_norm.weight":
            self.put(f"{prefix}.mixer_norm", tensor)
            return
        leaf = rest.split(".", 1)[1]
        mixer = f"{prefix}.mixer"
        if isinstance(block.mixer, MistralGDPAttention):
            self.load_gdp(block.mixer, mixer, leaf, tensor)
        else:
            self.load_mqa(block.mixer, mixer, leaf, tensor)

    def load_gdp(self, gdp: MistralGDPAttention, mixer: str, leaf: str, tensor: torch.Tensor) -> None:
        parts = ("wq.weight", "wk.weight", "wv.weight", "wo_gate.weight")
        sizes = (gdp.q_dim, gdp.k_dim, gdp.v_dim, gdp.out_dim)
        convs = ("q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight")
        if leaf in parts:
            offset = sum(sizes[: parts.index(leaf)])
            size = sizes[parts.index(leaf)]
            self.put_slice(f"{mixer}.wqkv_gate.weight", tensor, offset, size)
        elif leaf in convs:
            offset = sum(sizes[: convs.index(leaf)])
            size = sizes[convs.index(leaf)]
            self.put_slice(f"{mixer}.conv_weight", tensor, offset, size)
        elif leaf == "w_decay.weight":
            self.put_slice(f"{mixer}.w_decay_beta", tensor, 0, gdp.local_heads)
        elif leaf == "w_beta.weight":
            self.put_slice(
                f"{mixer}.w_decay_beta", tensor, gdp.local_heads, gdp.local_heads * gdp.updates
            )
        elif leaf in ("decay.A_log", "decay.dt_bias"):
            self.put_rows(f"{mixer}.{leaf.split('.')[1]}", tensor)
        elif leaf == "o_norm.weight":
            self.put_rows(f"{mixer}.o_norm_weight", tensor)
        elif leaf == "wo.weight":
            self.put_rows(f"{mixer}.o_proj.weight", tensor, dim=1)
        else:
            raise ValueError(f"unexpected GDP tensor {mixer}.{leaf}")

    def put_slice(self, name: str, tensor: torch.Tensor, offset: int, size: int) -> None:
        param = self.params[name]
        part = tensor.narrow(0, self.rank * size, size)
        if part.shape[1:] != param.shape[1:]:
            raise ValueError(f"{name}: slice {tuple(part.shape)} vs {tuple(param.shape)}")
        param.data[offset : offset + size].copy_(part.to(param.dtype))
        key = f"{name}#{offset}"
        self.loaded.add(key)
        rows = self.__dict__.setdefault("slice_rows", {})
        rows[name] = rows.get(name, 0) + size
        if rows[name] == param.shape[0]:
            self.loaded.add(name)

    def load_mqa(self, mqa: MistralSparseMQAAttention, mixer: str, leaf: str, tensor: torch.Tensor) -> None:
        head = mqa.head_dim
        index_dim = mqa.index_dim
        if leaf == "wq.weight":
            self.put_rows(f"{mixer}.q_proj.weight", tensor)
        elif leaf == "wk.weight":
            self.put_replicated_part(f"{mixer}.kv_proj.weight", tensor, 0)
        elif leaf == "wv.weight":
            self.put_replicated_part(f"{mixer}.kv_proj.weight", tensor, head)
        elif leaf == "wo.weight":
            self.put_rows(f"{mixer}.o_proj.weight", tensor, dim=1)
        elif leaf == "indexer.wq_b.weight":
            self.put(f"{mixer}.index_wq_b", tensor)
        elif leaf == "indexer.wk.weight":
            self.put_replicated_part(f"{mixer}.index_wk_weights", tensor, 0)
        elif leaf == "indexer.weights_proj.weight":
            self.put_replicated_part(f"{mixer}.index_wk_weights", tensor, index_dim)
        elif leaf.startswith(("indexer.q_input_norm.", "indexer.k_norm.")):
            norm, kind = leaf.split(".")[1:]
            target = "index_q_norm" if norm == "q_input_norm" else "index_k_norm"
            self.put(f"{mixer}.{target}_{kind}", tensor)
        else:
            raise ValueError(f"unexpected attention tensor {mixer}.{leaf}")

    def put_replicated_part(self, name: str, tensor: torch.Tensor, offset: int) -> None:
        param = self.params[name]
        param.data[offset : offset + tensor.shape[0]].copy_(tensor.to(param.dtype))
        rows = self.__dict__.setdefault("slice_rows", {})
        rows[name] = rows.get(name, 0) + tensor.shape[0]
        if rows[name] == param.shape[0]:
            self.loaded.add(name)

    def load_ffn(self, prefix: str, rest: str, tensor: torch.Tensor) -> None:
        ffn = f"{prefix}.ffn"
        if rest.startswith("ffn_connection."):
            self.load_connection(prefix, "ffn_connection", rest.split(".", 1)[1], tensor)
        elif rest == "ffn_norm.weight":
            self.put(f"{prefix}.ffn_norm", tensor)
        elif rest == "shortcut_moe_reader.read_logit":
            self.put(f"{prefix}.shortcut_connection.read_logit", tensor)
        elif rest == "shortcut_moe_pre_norm.weight":
            self.put(f"{prefix}.shortcut_norm", tensor)
        elif rest in ("ffn.ffn.w1.weight", "shared_experts.w1.weight"):
            target = ffn if rest.startswith("ffn.") else f"{ffn}.shared"
            self.put_rows(f"{target}.w1.weight", tensor)
        elif rest in ("ffn.ffn.w2.weight", "shared_experts.w2.weight"):
            target = ffn if rest.startswith("ffn.") else f"{ffn}.shared"
            self.put_rows(f"{target}.w2.weight", tensor, dim=1)
        elif rest == "gate.weight":
            self.put_replicated_part(f"{ffn}.gate_down", tensor, 0)
        elif rest == "router_biases":
            self.put(f"{ffn}.router_biases", tensor)
        elif rest == "routed_expert_down_proj.weight":
            self.put_replicated_part(f"{ffn}.gate_down", tensor, self.params[f"{ffn}.router_biases"].shape[0])
        elif rest == "routed_expert_up_proj.weight":
            self.put(f"{ffn}.up_proj", tensor)
        elif rest == "routed_expert_norm.weight":
            self.put(f"{ffn}.latent_norm", tensor)
        elif rest.startswith("experts."):
            self.load_expert(ffn, rest, tensor)
        else:
            raise ValueError(f"unexpected FFN tensor {prefix}.{rest}")

    def load_expert(self, ffn: str, rest: str, tensor: torch.Tensor) -> None:
        _, expert, matrix, kind = rest.split(".")
        expert = int(expert)
        suffix = "_scale" if kind == "weight_scale" else ""
        name = f"{ffn}.{matrix}{suffix}"
        param = self.params[name]
        local = param.shape[1:]
        if matrix == "w1":
            part = tensor.narrow(0, self.rank * local[0], local[0])
        else:
            part = tensor.narrow(1, self.rank * local[1], local[1])
        if part.shape != local:
            raise ValueError(f"{name}[{expert}]: {tuple(part.shape)} vs {tuple(local)}")
        param.data[expert].copy_(part)
        counts = self.__dict__.setdefault("expert_counts", {})
        counts[name] = counts.get(name, 0) + 1
        if counts[name] == param.shape[0]:
            self.loaded.add(name)
