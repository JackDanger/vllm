# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch.distributed as dist

from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce
from vllm.triton_utils import tl, triton


@triton.jit
def _row_norm_kernel(x_ptr, w_ptr, b_ptr, y_ptr, H, stride_x, stride_y, eps,
                     CENTER: tl.constexpr, HAS_WEIGHT: tl.constexpr, HAS_BIAS: tl.constexpr,
                     BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < H
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    if CENTER:
        x = tl.where(mask, x - tl.sum(x, axis=0) / H, 0.0)
    y = x * tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
    if HAS_WEIGHT:
        y = y * tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        y = y + tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + row * stride_y + cols, y, mask=mask)


def _row_norm(x: torch.Tensor, weight: torch.Tensor | None, bias: torch.Tensor | None, eps: float,
              center: bool) -> torch.Tensor:
    hidden = x.shape[-1]
    x2 = x.reshape(-1, hidden)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    y = torch.empty(x2.shape, dtype=torch.float32, device=x.device)
    if x2.shape[0]:
        block = triton.next_power_of_2(hidden)
        _row_norm_kernel[(x2.shape[0],)](
            x2, weight if weight is not None else x2, bias if bias is not None else x2, y, hidden,
            x2.stride(0), y.stride(0), eps, CENTER=center, HAS_WEIGHT=weight is not None,
            HAS_BIAS=bias is not None, BLOCK=block, num_warps=min(8, max(1, block // 256)),
        )
    return y.view(*x.shape)


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    return _row_norm(x, weight, None, eps, center=False)


def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    return _row_norm(x, weight, bias, eps, center=True)


def ordered_sum(columns: torch.Tensor, dim: int) -> torch.Tensor:
    total = columns.select(dim, 0).clone()
    for index in range(1, columns.shape[dim]):
        total += columns.select(dim, index)
    return total


def weighted_sum(weights: torch.Tensor, streams: torch.Tensor) -> torch.Tensor:
    total = streams[:, 0] * weights[0]
    for index in range(1, streams.shape[1]):
        total += streams[:, index] * weights[index]
    return total


def all_reduce(x: torch.Tensor) -> torch.Tensor:
    group = get_tp_group()
    host = group.device_communicator.host_ar_comm
    if host is None:
        raise RuntimeError("Nano on gfx906 needs the host-memory all-reduce for row-invariant TP sums")
    x = x.contiguous()
    if host.should_use(x):
        return tensor_model_parallel_all_reduce(x)
    world = group.world_size
    flat = x.view(-1)
    shard = -(-flat.numel() // world)
    padded = flat.new_zeros(shard * world)
    padded[:flat.numel()] = flat
    received = torch.empty_like(padded)
    dist.all_to_all_single(received, padded, group=group.device_group)
    total = torch.zeros(shard, dtype=torch.float32, device=x.device)
    for part in received.view(world, shard):
        total += part.float()
    gathered = torch.empty_like(padded)
    dist.all_gather_into_tensor(gathered, total.to(x.dtype), group=group.device_group)
    return gathered[:flat.numel()].view_as(x)
