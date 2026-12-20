# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch.distributed as dist

from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce
from vllm.model_executor.layers.gfx906_invariant_gemm import (
    invariant_gemm,
    invariant_gemm_applies,
    warm_invariant_gemm,
)
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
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


@triton.jit
def _ordered_sum_kernel(x_ptr, w_ptr, y_ptr, outputs, inner, stride_t, stride_s,
                        S: tl.constexpr, HAS_WEIGHTS: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < outputs
    base = x_ptr + (offs // inner) * stride_t + offs % inner
    total = tl.load(base, mask=mask, other=0.0).to(tl.float32)
    if HAS_WEIGHTS:
        total = total * tl.load(w_ptr).to(tl.float32)
    for index in tl.static_range(1, S):
        part = tl.load(base + index * stride_s, mask=mask, other=0.0).to(tl.float32)
        if HAS_WEIGHTS:
            part = part * tl.load(w_ptr + index).to(tl.float32)
        total += part
    tl.store(y_ptr + offs, total, mask=mask)


def _sum_middle(x: torch.Tensor, weights: torch.Tensor | None) -> torch.Tensor:
    x = x.contiguous()
    tokens, short = x.shape[0], x.shape[1]
    inner = x[0, 0].numel()
    y = torch.empty((tokens, *x.shape[2:]), dtype=torch.float32, device=x.device)
    outputs = tokens * inner
    if outputs:
        _ordered_sum_kernel[(triton.cdiv(outputs, 1024),)](
            x, weights if weights is not None else x, y, outputs, inner, short * inner, inner,
            S=short, HAS_WEIGHTS=weights is not None, BLOCK=1024, num_warps=4,
        )
    return y


def ordered_sum(columns: torch.Tensor) -> torch.Tensor:
    return _sum_middle(columns, None)


def weighted_sum(weights: torch.Tensor, streams: torch.Tensor) -> torch.Tensor:
    return _sum_middle(streams, weights.contiguous())


def all_reduce(x: torch.Tensor) -> torch.Tensor:
    group = get_tp_group()
    if group.world_size == 1:
        return x
    host = group.device_communicator.host_ar_comm
    if host is None:
        raise RuntimeError("Nano on gfx906 needs the host-memory all-reduce for row-invariant TP sums")
    x = x.contiguous()
    if host.should_use(x):
        return tensor_model_parallel_all_reduce(x)
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f"a {x.numel()}-element TP sum is past the host all-reduce inside a CUDA graph")
    return ordered_all_reduce(x, group.device_group, group.world_size)


def ordered_all_reduce(x: torch.Tensor, device_group, world: int) -> torch.Tensor:
    flat = x.view(-1)
    shard = -(-flat.numel() // world)
    if shard * world != flat.numel():
        flat = torch.cat([flat, flat.new_zeros(shard * world - flat.numel())])
    received = torch.empty_like(flat)
    dist.all_to_all_single(received, flat, group=device_group)
    total = torch.zeros(shard, dtype=torch.float32, device=x.device)
    for part in received.view(world, shard):
        total += part.float()
    gathered = torch.empty_like(flat)
    dist.all_gather_into_tensor(gathered, total.to(x.dtype), group=device_group)
    return gathered[:x.numel()].view_as(x)


class InvariantLinearMethod(UnquantizedLinearMethod):
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        warm_invariant_gemm(layer.weight)

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        if not invariant_gemm_applies(x, layer.weight):
            raise ValueError(f"Nano's row-invariant GEMM takes fp16 row-major weights, got {layer.weight.dtype} "
                             f"{tuple(layer.weight.stride())} for {x.dtype} input")
        return invariant_gemm(x, layer.weight, bias)


def use_invariant_linears(model: torch.nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, LinearBase) and type(module.quant_method) is UnquantizedLinearMethod:
            module.quant_method = InvariantLinearMethod()
