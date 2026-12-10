# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flash coarse IndexPool selection on gfx906, in fp16/fp32 instead of OCP fp8.

Semantics follow the upstream ROCm IndexPool: every `ratio` consecutive tokens
form a group whose key is the gated softmax pool of their projected raw keys,
RMS-normalized and rotated at the group's first position. A query at position
`p` scores the complete groups `g < p // ratio` with
`sum_h w_h * relu(q_h . k_g)`, keeps the best `group_topk - 1`, and attends to
their tokens plus the tokens of its own open group. Upstream quantizes queries
and keys to fp8 after an orthonormal Hadamard rotation; gfx906 has no fp8, so
the dot products here are exact and the rotation, which preserves them, is
dropped.

Each token's cache row holds `[raw key | pooled key | padding]`; the pooled
half is written at the slot of a group's last token when that group completes.
Rows are `ROW_WIDTH` wide so their page size divides the latent cache's (576),
which the engine requires once window layers use a sliding-window spec.
Writes, pooling, scoring and the assembled selection are the kernels in
`indexpool.py`, shared by prefill and decode.
"""

import torch
from torch import nn

from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.triton_utils import triton

from . import trace
from .cache import FlashCache
from .indexpool import (
    INDEX_DIM,
    SELECT_MAX_WIDTH,
    PoolWeights,
    assemble_selection,
    pool_completed_groups,
    prepare_query,
    score_groups,
    select_groups,
    stable_topk,
    write_keys,
)

SCORE_CHUNK_TOKENS = 256
ROW_WIDTH = 288


def rope_inverse_frequencies(rope_dim, parameters):
    if parameters.get("rope_type", "default") != "default":
        raise ValueError("Flash IndexPool currently requires default RoPE")
    theta = parameters.get("rope_theta", 10000.0)
    return theta ** (-torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim)


def rotate_indexer(x, positions, rope_dim, inverse):
    """Rotate the trailing `rope_dim` channels pairwise at 1-D `positions`."""
    frequency = positions.float()[:, None] * inverse
    nope, pe = x.split((x.shape[-1] - rope_dim, rope_dim), dim=-1)
    pe = pe.reshape(*pe.shape[:-1], rope_dim // 2, 2).transpose(-2, -1).reshape(pe.shape)
    frequency = torch.cat((frequency, frequency), -1)
    if pe.ndim == 3:
        frequency = frequency[:, None]
    left, right = pe.float().chunk(2, dim=-1)
    rotated = pe.float() * frequency.cos() + torch.cat((-right, left), -1) * frequency.sin()
    return torch.cat((nope.float(), rotated), dim=-1)


class FlashGfx906Indexer(nn.Module):
    def __init__(self, vllm_config, config, prefix):
        super().__init__()
        self.layer_idx = int(prefix.split(".layers.")[1].split(".")[0])
        self.ratio = config.compressed_indexer_compress_ratio
        self.group_budget = config.compressed_indexer_group_topk - 1
        self.width = config.index_topk
        if self.width != self.ratio * (self.group_budget + 1):
            raise ValueError("IndexPool selects ratio x group_topk positions per row")
        self.max_groups = max(
            triton.cdiv(vllm_config.model_config.max_model_len, self.ratio), self.group_budget
        )
        self.pool_weights: PoolWeights | None = None
        self.num_heads = config.compressed_indexer_num_attention_heads
        self.rope_dim = config.qk_rope_head_dim
        self.register_buffer(
            "rope_inverse",
            rope_inverse_frequencies(self.rope_dim, config.rope_parameters),
            persistent=False,
        )
        self.eps = config.rms_norm_eps
        quant = vllm_config.quant_config
        for name, input_size, output_size in (
            ("query_projection", config.q_lora_rank, self.num_heads * INDEX_DIM),
            ("head_weight_projection", config.hidden_size, self.num_heads),
            ("token_key_projection", config.hidden_size, INDEX_DIM),
        ):
            setattr(
                self,
                name,
                ReplicatedLinear(
                    input_size,
                    output_size,
                    bias=False,
                    quant_config=quant,
                    prefix=f"{prefix}.{name}",
                ),
            )
        self.token_key_norm = nn.RMSNorm(INDEX_DIM, eps=self.eps)
        self.key_value_projection = nn.Linear(
            INDEX_DIM, INDEX_DIM, bias=False, dtype=torch.float32
        )
        self.key_gate_projection = nn.Linear(
            INDEX_DIM, INDEX_DIM, bias=False, dtype=torch.float32
        )
        self.key_norm = nn.RMSNorm(INDEX_DIM, eps=self.eps, dtype=torch.float32)
        self.intra_group_ape = nn.Parameter(
            torch.empty(self.ratio, INDEX_DIM, dtype=torch.float32),
            requires_grad=False,
        )
        self.k_cache = FlashCache(
            f"{prefix}.k_cache",
            vllm_config.cache_config,
            ROW_WIDTH,
            torch.get_default_dtype(),
        )

    def prepare(self) -> None:
        """Permute the pooling weights for the IndexPool kernels, once after loading."""
        self.pool_weights = PoolWeights.build(
            self.key_value_projection.weight,
            self.key_gate_projection.weight,
            self.intra_group_ape,
            self.key_norm.weight,
            self.rope_inverse,
        )

    def forward(self, hidden_states, q_c):
        """Write this batch's keys and the groups it completes, then select.

        Returns None for a non-uniform batch in which no row has more than
        `group_budget` complete groups (every row selects all of its causal
        positions); otherwise each row's logical positions `[tokens, width]`,
        live ones first, and their counts. A uniform batch always returns a
        selection, so a CUDA graph can capture it.
        """
        meta = self.k_cache.metadata()
        if meta is None:
            return None
        tokens = meta.num_actual_tokens
        rows = self.k_cache.kv_cache.view(-1, ROW_WIDTH)
        slots = meta.slot_mapping[:tokens]
        positions = meta.token_position
        requests = meta.token_request()
        keys = self.token_key_norm(self.token_key_projection(hidden_states[:tokens])[0])
        write_keys(keys, slots, rows)
        pool_completed_groups(
            rows, slots, positions, requests, meta.block_table, meta.block_size,
            self.pool_weights, self.ratio, self.eps,
        )
        if meta.uniform_query_len is None:
            longest = (max(meta.seq_lens_cpu, default=0) - 1) // self.ratio
            if longest <= self.group_budget:
                return None
            width_groups, chunk = longest, SCORE_CHUNK_TOKENS
        else:
            width_groups, chunk = self.max_groups, tokens
        query, weights = prepare_query(
            self.query_projection(q_c[:tokens])[0].view(tokens, self.num_heads, INDEX_DIM),
            self.head_weight_projection(hidden_states[:tokens])[0],
            positions,
            self.rope_inverse,
            self.num_heads**-0.5 * INDEX_DIM**-0.5,
        )
        logical, counts = [], []
        for begin in range(0, tokens, chunk):
            end = min(tokens, begin + chunk)
            logits = score_groups(
                query[begin:end], weights[begin:end], rows, slots[begin:end],
                positions[begin:end], requests[begin:end], meta.block_table, meta.block_size,
                self.ratio, self.group_budget, width_groups,
            )
            if meta.uniform_query_len is not None and width_groups <= SELECT_MAX_WIDTH:
                chosen = select_groups(
                    logits, slots[begin:end], positions[begin:end], self.ratio, self.group_budget
                )
            else:
                chosen = stable_topk(logits, self.group_budget)
            part = assemble_selection(
                chosen, slots[begin:end], positions[begin:end], self.ratio,
                self.group_budget, self.width,
            )
            logical.append(part[0])
            counts.append(part[1])
        logical = logical[0] if len(logical) == 1 else torch.cat(logical)
        counts = counts[0] if len(counts) == 1 else torch.cat(counts)
        trace.record_selection(self.layer_idx, positions, logical, counts)
        return logical, counts
