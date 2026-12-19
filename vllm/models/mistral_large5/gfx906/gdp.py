# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.custom_op import PluggableLayer
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.models.mistral_large5.gfx906.bf16_gemv import bf16_linear
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.third_party.flash_linear_attention.ops import chunk_gated_delta_rule
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata


def gdp_state_shape(config, tp_size: int) -> tuple[tuple[int, int], tuple[int, int, int]]:
    key_dim = config.linear_num_key_heads * config.linear_key_head_dim
    value_dim = config.linear_num_value_heads * config.linear_value_head_dim
    conv_dim = key_dim + config.linear_num_householder * (key_dim + value_dim)
    conv_len = config.linear_conv_kernel_dim - 1
    conv_shape = (
        (conv_dim // tp_size, conv_len)
        if is_conv_state_dim_first()
        else (conv_len, conv_dim // tp_size)
    )
    recurrent_shape = (
        config.linear_num_value_heads // tp_size,
        config.linear_value_head_dim,
        config.linear_key_head_dim,
    )
    return conv_shape, recurrent_shape


GDP_STATE_DTYPES = (torch.float16, torch.float32)
DECODE_BLOCK_V = 16
SOFTPLUS_THRESHOLD = 20.0
L2NORM_EPS = 1e-6


@triton.jit
def _gdp_decode_kernel(
    mixed_ptr, decay_ptr, beta_ptr, a_log_ptr, dt_bias_ptr, state_ptr, indices_ptr, out_ptr,
    mixed_stride, decay_stride, beta_stride, state_stride, out_stride, scale, lower_bound,
    HEADS: tl.constexpr, UPDATES: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BV: tl.constexpr,
    HAS_LOWER_BOUND: tl.constexpr, SOFTPLUS_THRESHOLD: tl.constexpr, EPS: tl.constexpr,
):
    block = tl.program_id(0)
    token = tl.program_id(1) // HEADS
    head = tl.program_id(1) % HEADS
    values = block * BV + tl.arange(0, BV)
    keys = tl.arange(0, K)
    out = out_ptr + token * out_stride + head * V + values
    state_index = tl.load(indices_ptr + token).to(tl.int64)
    if state_index <= 0:
        tl.store(out, tl.zeros((BV,), tl.float32))
        return
    state = state_ptr + state_index * state_stride + head * V * K + values[:, None] * K + keys[None, :]
    h = tl.load(state)
    row = mixed_ptr + token * mixed_stride
    x = tl.load(decay_ptr + token * decay_stride + head) + tl.load(dt_bias_ptr + head)
    softplus = tl.where(x <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(x)), x)
    g = -tl.exp(tl.load(a_log_ptr + head)) * softplus
    if HAS_LOWER_BOUND:
        g = tl.maximum(g, lower_bound)
    h *= tl.exp(g)
    for update in tl.static_range(UPDATES):
        k = tl.load(row + HEADS * K + (head * UPDATES + update) * K + keys).to(tl.float32)
        k = k / tl.sqrt(tl.sum(k * k) + EPS)
        v = tl.load(row + HEADS * K * (1 + UPDATES) + (head * UPDATES + update) * V + values).to(tl.float32)
        beta = tl.sigmoid(tl.load(beta_ptr + token * beta_stride + head * UPDATES + update))
        v = (v - tl.sum(h * k[None, :], 1)) * beta
        h += v[:, None] * k[None, :]
    q = tl.load(row + head * K + keys).to(tl.float32)
    q = q / tl.sqrt(tl.sum(q * q) + EPS) * scale
    tl.store(out, tl.sum(h * q[None, :], 1))
    tl.store(state, h)


def gdp_decode(mixed, decay, beta_logits, a_log, dt_bias, state, indices, out, updates, lower_bound):
    tokens, heads, v_dim = out.shape
    k_dim = state.shape[-1]
    if mixed.stride(1) != 1:
        mixed = mixed.contiguous()
    assert decay.stride(1) == 1 and beta_logits.stride(1) == 1 and out.is_contiguous()
    assert state.dtype == torch.float32 and state.stride(-1) == 1 and v_dim % DECODE_BLOCK_V == 0
    _gdp_decode_kernel[(v_dim // DECODE_BLOCK_V, tokens * heads)](
        mixed, decay, beta_logits, a_log, dt_bias, state, indices, out,
        mixed.stride(0), decay.stride(0), beta_logits.stride(0), state.stride(0), out.stride(0),
        k_dim**-0.5, float(lower_bound if lower_bound is not None else 0.0),
        HEADS=heads, UPDATES=updates, K=k_dim, V=v_dim, BV=DECODE_BLOCK_V,
        HAS_LOWER_BOUND=lower_bound is not None, SOFTPLUS_THRESHOLD=SOFTPLUS_THRESHOLD, EPS=L2NORM_EPS,
        num_warps=1,
    )


def expand_householder_updates(q, k, v, g, beta):
    tokens, _, updates, _ = k.shape
    expanded_q = q.new_zeros(tokens, updates, *q.shape[1:])
    expanded_q[:, -1] = q
    expanded_g = g.new_zeros(tokens, updates, g.shape[1])
    expanded_g[:, 0] = g
    return (
        expanded_q.flatten(0, 1).unsqueeze(0),
        k.transpose(1, 2).flatten(0, 1).unsqueeze(0),
        v.transpose(1, 2).flatten(0, 1).unsqueeze(0),
        expanded_g.flatten(0, 1).unsqueeze(0),
        beta.transpose(1, 2).flatten(0, 1).unsqueeze(0),
    )


def last_update_rows(output: torch.Tensor, updates: int) -> torch.Tensor:
    return output[0].unflatten(0, (-1, updates))[:, -1]


@PluggableLayer.register("mistral_large5_gfx906_gdp_attention")
class MistralGDPAttention(GatedDeltaNetAttention):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str) -> None:
        config = vllm_config.model_config.hf_text_config
        super().__init__(config, vllm_config, prefix)
        if self.num_spec:
            raise NotImplementedError("Mistral Large 5 on gfx906 serves no drafts")
        self.config = config
        self.num_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.updates = config.linear_num_householder
        self.decay_lower_bound = config.linear_decay_lower_bound
        self.local_heads = self.num_heads // self.tp_size
        self.q_dim = self.local_heads * self.head_k_dim
        self.k_dim = self.local_heads * self.updates * self.head_k_dim
        self.v_dim = self.local_heads * self.updates * self.head_v_dim
        self.out_dim = self.local_heads * self.head_v_dim
        hidden = config.hidden_size
        total = self.tp_size * (self.q_dim + self.k_dim + self.v_dim + self.out_dim)
        self.wqkv_gate = ColumnParallelLinear(
            hidden, total, bias=False, prefix=f"{prefix}.wqkv_gate"
        )
        self.w_decay_beta = nn.Parameter(
            torch.empty(self.local_heads * (1 + self.updates), hidden, dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.conv_weight = nn.Parameter(
            torch.empty(self.q_dim + self.k_dim + self.v_dim, config.linear_conv_kernel_dim),
            requires_grad=False,
        )
        self.A_log = nn.Parameter(torch.empty(self.local_heads, dtype=torch.float32), requires_grad=False)
        self.dt_bias = nn.Parameter(torch.empty(self.local_heads, dtype=torch.float32), requires_grad=False)
        self.o_norm_weight = nn.Parameter(torch.empty(self.out_dim, dtype=torch.float32), requires_grad=False)
        self.o_proj = RowParallelLinear(
            self.tp_size * self.out_dim,
            hidden,
            bias=False,
            input_is_parallel=True,
            reduce_results=True,
            prefix=f"{prefix}.o_proj",
        )
        self.norm_eps = config.rms_norm_eps
        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    def get_state_shape(self):
        return gdp_state_shape(self.config, self.tp_size)

    def get_state_dtype(self):
        return GDP_STATE_DTYPES

    def gates(self, decay: torch.Tensor, beta_logits: torch.Tensor):
        g = -self.A_log.exp() * F.softplus(decay + self.dt_bias)
        if self.decay_lower_bound is not None:
            g = g.clamp_min(self.decay_lower_bound)
        return g, beta_logits.sigmoid()

    def split_qkv(self, mixed: torch.Tensor):
        tokens = mixed.shape[0]
        q, k, v = mixed.split([self.q_dim, self.k_dim, self.v_dim], dim=-1)
        return (
            q.reshape(tokens, self.local_heads, self.head_k_dim),
            k.reshape(tokens, self.local_heads, self.updates, self.head_k_dim),
            v.reshape(tokens, self.local_heads, self.updates, self.head_v_dim),
        )

    def gated_norm(self, core: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        x = core.float() * F.silu(gate.float()).view_as(core)
        variance = x.square().mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.norm_eps)
        return x.flatten(-2) * self.o_norm_weight

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        projected, _ = self.wqkv_gate(hidden_states)
        mixed, gate = projected.split(
            [self.q_dim + self.k_dim + self.v_dim, self.out_dim], dim=-1
        )
        decay_beta = bf16_linear(hidden_states, self.w_decay_beta)
        decay, beta = decay_beta.split(
            [self.local_heads, self.local_heads * self.updates], dim=-1
        )
        core = torch.zeros(
            hidden_states.shape[0],
            self.local_heads,
            self.head_v_dim,
            dtype=torch.float32,
            device=hidden_states.device,
        )
        self.core(mixed.contiguous(), decay, beta, core)
        return self.gated_norm(core, gate.unflatten(-1, (self.local_heads, self.head_v_dim)))

    def metadata(self) -> GDNAttentionMetadata | None:
        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict):
            return None
        return metadata.get(self.prefix)

    def core(self, mixed, decay, beta_logits, output) -> None:
        metadata = self.metadata()
        if metadata is None:
            return
        if metadata.num_spec_decodes:
            raise NotImplementedError("Mistral Large 5 on gfx906 serves no drafts")
        tokens = metadata.num_actual_tokens
        mixed = mixed[:tokens]
        decay = decay[:tokens]
        beta_logits = beta_logits[:tokens]
        conv_state = self.kv_cache[0] if is_conv_state_dim_first() else self.kv_cache[0].transpose(-1, -2)
        ssm_state = self.kv_cache[1]
        state_indices = metadata.non_spec_state_indices_tensor
        query_start_loc = metadata.non_spec_query_start_loc
        if metadata.num_prefills:
            mixed = causal_conv1d_fn(
                mixed.transpose(0, 1),
                self.conv_weight,
                None,
                activation="silu",
                conv_states=conv_state,
                has_initial_state=metadata.has_initial_state,
                cache_indices=state_indices,
                query_start_loc=query_start_loc,
                metadata=metadata,
            ).transpose(0, 1)
        else:
            mixed = causal_conv1d_update(
                mixed,
                conv_state,
                self.conv_weight,
                None,
                "silu",
                conv_state_indices=state_indices[:tokens],
                validate_data=True,
            )
        decodes = metadata.num_decode_tokens
        if decodes:
            gdp_decode(
                mixed[:decodes], decay[:decodes], beta_logits[:decodes], self.A_log, self.dt_bias, ssm_state,
                state_indices[:decodes], output[:decodes], self.updates, self.decay_lower_bound,
            )
        if metadata.num_prefills:
            q, k, v = self.split_qkv(mixed)
            g, beta = self.gates(decay, beta_logits.unflatten(-1, (self.local_heads, self.updates)))
            indices = metadata.prefill_state_indices
            initial_state = ssm_state[indices]
            initial_state[~metadata.prefill_has_initial_state] = 0
            eq, ek, ev, eg, ebeta = expand_householder_updates(
                q[decodes:], k[decodes:], v[decodes:], g[decodes:], beta[decodes:]
            )
            out, final_state = chunk_gated_delta_rule(
                q=eq,
                k=ek,
                v=ev,
                g=eg,
                beta=ebeta,
                initial_state=initial_state,
                output_final_state=True,
                cu_seqlens=metadata.prefill_query_start_loc * self.updates,
                use_qk_l2norm_in_kernel=True,
            )
            output[decodes:tokens] = last_update_rows(out, self.updates)
            ssm_state[indices] = final_state.to(ssm_state.dtype)
