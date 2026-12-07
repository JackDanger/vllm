# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-head projections into and out of the MLA latent at decode on gfx906.

Absorbed MLA multiplies every head's query by its own `W_UK` and every head's
latent output by its own `W_UV`. At decode each head has one row per token, a
shape rocBLAS's batched GEMM runs far below HBM bandwidth on gfx906, so a
batch of at most `MAX_ROWS` tokens goes through one Triton kernel per
projection that reads each head's weight once and writes straight into the
destination (the absorbed query buffer's latent columns, or the attention
output), leaving larger batches to `torch.bmm`.
"""

import torch

from vllm.triton_utils import tl, triton

MAX_ROWS = 32
BLOCK_T = 16
BLOCK_K = 64
BLOCK_N = 64
NUM_WARPS = 4


@triton.jit
def _head_projection_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    gate_ptr,
    rows,
    x_stride_t,
    x_stride_h,
    w_stride_h,
    w_stride_k,
    y_stride_t,
    y_stride_h,
    gate_stride_t,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GATED: tl.constexpr,
):
    head = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    tokens = tl.program_id(2) * BLOCK_T + tl.arange(0, BLOCK_T)
    live = tokens < rows
    acc = tl.zeros((BLOCK_T, BLOCK_N), tl.float32)
    for k in range(0, K, BLOCK_K):
        depth = k + tl.arange(0, BLOCK_K)
        x = tl.load(
            x_ptr + tokens.to(tl.int64)[:, None] * x_stride_t + head * x_stride_h + depth[None, :],
            mask=live[:, None],
            other=0.0,
        )
        w = tl.load(w_ptr + head * w_stride_h + depth[:, None] * w_stride_k + columns[None, :])
        acc += tl.dot(x, w)
    if GATED:
        gate = tl.load(
            gate_ptr + tokens.to(tl.int64)[:, None] * gate_stride_t + head * N + columns[None, :],
            mask=live[:, None],
            other=0.0,
        ).to(tl.float32)
        acc = acc * tl.sigmoid(gate)
    tl.store(
        y_ptr + tokens.to(tl.int64)[:, None] * y_stride_t + head * y_stride_h + columns[None, :],
        acc.to(y_ptr.dtype.element_ty),
        mask=live[:, None],
    )


def head_projection(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, gate: torch.Tensor | None = None
) -> None:
    """`out[t, h] = x[t, h] @ weight[h]` for `x` `[T, H, K]`, `weight` `[H, K, N]`,
    times `sigmoid(gate[t, h * N : (h + 1) * N])` in fp32 when `gate` `[T, H * N]`
    is given (the gated MLA output gate).

    `x` and `out` may be column slices of wider buffers (unit stride in the
    last dimension); `weight` must be contiguous.
    """
    rows, heads, depth = x.shape
    width = weight.shape[2]
    assert weight.shape[:2] == (heads, depth) and weight.is_contiguous()
    assert out.shape == (rows, heads, width) and x.stride(2) == 1 and out.stride(2) == 1
    if rows == 0:
        return
    if gate is not None:
        assert gate.shape == (rows, heads * width) and gate.stride(1) == 1
    if rows > MAX_ROWS or depth % BLOCK_K or width % BLOCK_N:
        projected = torch.bmm(x.transpose(0, 1), weight).transpose(0, 1)
        if gate is not None:
            projected = (projected.flatten(1).float() * torch.sigmoid(gate.float())).view(projected.shape)
        out.copy_(projected)
        return
    _head_projection_kernel[(heads, width // BLOCK_N, triton.cdiv(rows, BLOCK_T))](
        x, weight, out, gate if gate is not None else out, rows,
        x.stride(0), x.stride(1), weight.stride(0), weight.stride(1), out.stride(0), out.stride(1),
        gate.stride(0) if gate is not None else 0,
        K=depth, N=width, BLOCK_T=BLOCK_T, BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N,
        GATED=gate is not None, num_warps=NUM_WARPS,
    )
