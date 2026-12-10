# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""iHC (independent Hyper-Connections) on gfx906 with fp32 residual streams.

The math is upstream's eager HYV4 path. The `hc_mult` residual streams stay in
fp32 for the whole forward because fp16 lacks the range bf16 gives them
upstream; only the reduced sub-block input is fp16.
"""

import torch
from torch import nn

from vllm.model_executor.layers.linear import ReplicatedLinear

from .ihc_kernels import ihc_post, ihc_pre, post_partials_apply


HEAD_ROWS_PER_CHUNK = 256


def fixed_order_projection(flat: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """`flat @ weight.T` for a few output columns, summed in the same order on every call: rocBLAS's fp32
    GEMM picks solutions whose sums differ between identical calls at 1-1024 rows on gfx906, which flips greedy
    tokens. Chunks of rows bound the `[rows, columns, K]` product."""
    out = flat.new_empty((flat.shape[0], weight.shape[0]))
    for begin in range(0, flat.shape[0], HEAD_ROWS_PER_CHUNK):
        rows = flat[begin:begin + HEAD_ROWS_PER_CHUNK]
        torch.sum(rows[:, None, :] * weight[None], dim=-1, out=out[begin:begin + HEAD_ROWS_PER_CHUNK])
    return out


class HCPre(nn.Module):
    def __init__(self, config, prefix: str):
        super().__init__()
        self.hc_mult = config.hc_mult
        self.magnitude = config.hc_magnitude
        self.hc_eps = config.hc_eps
        self.norm_eps = config.rms_norm_eps
        self.hc_fn = ReplicatedLinear(
            config.hc_mult * config.hidden_size,
            2 * config.hc_mult,
            params_dtype=torch.float32,
            bias=False,
            prefix=f"{prefix}.hc_fn",
        )
        self.hc_scale = nn.Parameter(torch.empty(2, dtype=torch.float32), requires_grad=False)
        self.hc_base = nn.Parameter(
            torch.empty(2 * config.hc_mult, dtype=torch.float32), requires_grad=False
        )

    def forward(
        self, streams: torch.Tensor, out_dtype: torch.dtype, norm=None, partial=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`[T, hc, d]` fp32 streams -> (`[T, d]` sub-block input, `[T, hc]` post gates); with an
        RMSNorm `norm`, the input comes back normalized by it. `partial` is the first stage
        `HCLayer.post` computed for this pre, if it did."""
        if streams.is_cuda:
            return ihc_pre(
                streams, self.hc_fn.weight, self.hc_scale, self.hc_base,
                self.magnitude, self.hc_eps, self.norm_eps, out_dtype,
                norm.weight if norm is not None else None,
                norm.variance_epsilon if norm is not None else 0.0,
                partial,
            )
        reduced, post = self.forward_native(streams, out_dtype)
        return (norm(reduced) if norm is not None else reduced), post

    def forward_native(self, streams, out_dtype):
        hc = self.hc_mult
        flat = streams.flatten(1)
        rsqrt = torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = torch.nn.functional.linear(flat, self.hc_fn.weight) * rsqrt
        pre = torch.sigmoid(mixes[:, :hc] * self.hc_scale[0] + self.hc_base[:hc]) + self.hc_eps
        post = (
            self.magnitude
            * torch.sigmoid(mixes[:, hc:] * self.hc_scale[1] + self.hc_base[hc:])
            + self.hc_eps
        )
        reduced = torch.einsum("th,thd->td", pre, streams)
        return reduced.to(out_dtype), post


class HCLayer(nn.Module):
    """One iHC boundary (pre + post) around a decoder sub-block."""

    def __init__(self, config, prefix: str):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.hc_mult = config.hc_mult
        self.hc_pre = HCPre(config, f"{prefix}.hc_pre")

    def prepare_input(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """`[T, d]` embeddings (broadcast) or `[T, hc, d]` streams -> fp32 streams."""
        if hidden_states.dim() == 2:
            hidden_states = hidden_states.unsqueeze(1).repeat(1, self.hc_mult, 1)
        return hidden_states.float()

    def pre(self, streams, out_dtype, norm=None, partial=None):
        return self.hc_pre(streams, out_dtype, norm, partial)

    @staticmethod
    def post(output: torch.Tensor, streams: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        if streams.is_cuda:
            return ihc_post(output, streams, post)
        return post.unsqueeze(-1) * output.float().unsqueeze(1) + streams

    @staticmethod
    def post_into(
        output: torch.Tensor, streams: torch.Tensor, post: torch.Tensor, following: "HCLayer"
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """`post`, plus the first stage of `following`'s pre when a kernel can compute it here."""
        if streams.is_cuda and post_partials_apply(streams):
            return ihc_post(output, streams, post, following.hc_pre.hc_fn.weight)
        return HCLayer.post(output, streams, post), None


class HCHead(nn.Module):
    def __init__(self, config, prefix: str):
        super().__init__()
        self.hc_mult = config.hc_mult
        self.hc_eps = config.hc_eps
        self.norm_eps = config.rms_norm_eps
        self.hc_head_fn = ReplicatedLinear(
            config.hc_mult * config.hidden_size,
            config.hc_mult,
            params_dtype=torch.float32,
            bias=False,
            prefix=f"{prefix}.hc_head_fn",
        )
        self.hc_head_base = nn.Parameter(
            torch.empty(config.hc_mult, dtype=torch.float32), requires_grad=False
        )
        self.hc_head_scale = nn.Parameter(
            torch.empty(1, dtype=torch.float32), requires_grad=False
        )

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        flat = streams.flatten(1)
        rsqrt = torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = fixed_order_projection(flat, self.hc_head_fn.weight) * rsqrt
        pre = torch.sigmoid(mixes * self.hc_head_scale + self.hc_head_base) + self.hc_eps
        return torch.einsum("th,thd->td", pre, streams)
