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

Each token's cache row holds `[raw key | pooled key]`; the pooled half is
written at the slot of a group's last token when that group completes.
"""

import torch
import torch.nn.functional as F
from torch import nn

from vllm.model_executor.layers.linear import ReplicatedLinear

from . import trace
from .cache import FlashCache, FlashCacheMetadata

INDEX_DIM = 128
SCORE_CHUNK_TOKENS = 256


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


def pack_front(candidates: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Stably move each row's non-negative entries to its front."""
    valid = candidates >= 0
    order = torch.argsort((~valid).to(torch.int8), dim=-1, stable=True)
    return candidates.gather(-1, order), valid.sum(-1).int()


class FlashGfx906Indexer(nn.Module):
    def __init__(self, vllm_config, config, prefix):
        super().__init__()
        self.layer_idx = int(prefix.split(".layers.")[1].split(".")[0])
        self.ratio = config.compressed_indexer_compress_ratio
        self.group_budget = config.compressed_indexer_group_topk - 1
        self.width = config.index_topk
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
            2 * INDEX_DIM,
            torch.get_default_dtype(),
        )

    def _new_groups(self, meta: FlashCacheMetadata):
        """(group ids, their member slots) completed by this batch, or None.

        Every IndexPool cache shares the batch's metadata, so this is computed
        once per step and kept on it.
        """
        if hasattr(meta, "_hy4_new_groups"):
            return meta._hy4_new_groups
        requests, groups = [], []
        for r in range(meta.num_reqs):
            start, end = meta.query_start_loc_cpu[r], meta.query_start_loc_cpu[r + 1]
            length = meta.seq_lens_cpu[r]
            first, last = (length - (end - start)) // self.ratio, length // self.ratio
            if last > first:
                requests += [r] * (last - first)
                groups += range(first, last)
        found = None
        if groups:
            device = meta.token_position.device
            request = torch.tensor(requests, dtype=torch.long).to(device, non_blocking=True)
            group = torch.tensor(groups, dtype=torch.long).to(device, non_blocking=True)
            members = group[:, None] * self.ratio + torch.arange(self.ratio, device=device)
            found = group, meta.slots(request[:, None].expand_as(members), members)
        meta._hy4_new_groups = found
        return found

    def _pool_new_groups(self, meta: FlashCacheMetadata, rows: torch.Tensor) -> None:
        found = self._new_groups(meta)
        if found is None:
            return
        group, slots = found
        raw = rows[slots.flatten(), :INDEX_DIM].float().view(-1, self.ratio, INDEX_DIM)
        values = self.key_value_projection(raw)
        gates = self.key_gate_projection(raw)
        probabilities = (gates + self.intra_group_ape.float()).softmax(1)
        pooled = (values * probabilities).sum(1)
        pooled = F.rms_norm(pooled, (INDEX_DIM,), self.key_norm.weight.float(), self.eps)
        pooled = rotate_indexer(
            pooled, group * self.ratio, self.rope_dim, self.rope_inverse
        )
        rows[slots[:, -1], INDEX_DIM:] = pooled.to(rows.dtype)

    def forward(self, hidden_states, q_c, positions):
        """Write this batch's keys and pooled groups, then select.

        Returns None when every row selects all of its causal positions (no
        request has more than `group_budget` complete groups); otherwise the
        packed logical positions `[tokens, width]` and their counts.
        """
        meta = self.k_cache.metadata()
        if meta is None:
            return None
        tokens = meta.num_actual_tokens
        rows = self.k_cache.kv_cache.view(-1, 2 * INDEX_DIM)
        keys = self.token_key_norm(self.token_key_projection(hidden_states[:tokens])[0])
        rows[meta.slot_mapping[:tokens], :INDEX_DIM] = keys.to(rows.dtype)
        self._pool_new_groups(meta, rows)
        long_requests = [
            r
            for r in range(meta.num_reqs)
            if (meta.seq_lens_cpu[r] - 1) // self.ratio > self.group_budget
        ]
        if not long_requests:
            return None
        token_position = meta.token_position
        upper = token_position // self.ratio
        columns = torch.arange(self.width, device=rows.device)
        selected = torch.where(columns[None] <= token_position[:, None], columns[None], -1)
        query = self.query_projection(q_c[:tokens])[0].view(tokens, self.num_heads, INDEX_DIM)
        query = rotate_indexer(query, token_position, self.rope_dim, self.rope_inverse)
        weights = self.head_weight_projection(hidden_states[:tokens])[0].float()
        weights = weights * (self.num_heads**-0.5 * INDEX_DIM**-0.5)
        for r in long_requests:
            self._select(meta, rows, r, query, weights, upper, token_position, selected)
        logical, counts = pack_front(selected)
        trace.record_selection(self.layer_idx, token_position, logical, counts)
        return logical, counts

    def _select(self, meta, rows, r, query, weights, upper, token_position, selected):
        start, end = meta.query_start_loc_cpu[r], meta.query_start_loc_cpu[r + 1]
        complete = meta.seq_lens_cpu[r] // self.ratio
        device = rows.device
        group = torch.arange(complete, device=device)
        last = group * self.ratio + self.ratio - 1
        slots = meta.slots(torch.full_like(last, r), last)
        keys = rows[slots, INDEX_DIM:].float()
        offsets = torch.arange(self.ratio, device=device)
        for begin in range(start, end, SCORE_CHUNK_TOKENS):
            stop = min(end, begin + SCORE_CHUNK_TOKENS)
            bound = upper[begin:stop]
            if int(bound.max()) <= self.group_budget:
                continue
            scores = torch.einsum("thd,gd->thg", query[begin:stop], keys).relu_()
            logits = torch.einsum("thg,th->tg", scores, weights[begin:stop])
            logits.masked_fill_(group[None] >= bound[:, None], float("-inf"))
            values, chosen = logits.topk(self.group_budget, dim=-1)
            chosen = torch.where(values > float("-inf"), chosen, -1)
            history = chosen[..., None] * self.ratio + offsets
            history = torch.where(chosen[..., None] >= 0, history, -1).flatten(1)
            position = token_position[begin:stop]
            tail = bound[:, None] * self.ratio + offsets
            tail = torch.where(tail <= position[:, None], tail, -1)
            row = torch.cat((history, tail), -1)
            selected[begin:stop] = torch.where(
                (bound > self.group_budget)[:, None], row, selected[begin:stop]
            )
