# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.distributed.device_communicators.gfx906_host_all_reduce import MAX_ELEMS, HostAllReduce, checksum_retries
from vllm.models.mistral_large5.gfx906.invariant import ordered_all_reduce

WORLD = 4


def ordered_reference(parts: list[torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
    total = torch.zeros(parts[0].shape, dtype=torch.float32)
    for part in parts:
        total += part.float()
    return total.to(dtype)


def compare_paths(rank: int, failures) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29534")
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    rccl = dist.new_group(backend="nccl")
    reducer = HostAllReduce(dist.group.WORLD, torch.device("cuda", rank))
    for dtype, limit in ((torch.float16, MAX_ELEMS), (torch.float32, MAX_ELEMS // 2)):
        for n in (limit - 3, limit, limit + 1, 6 * limit + 5):
            generator = torch.Generator().manual_seed(n)
            parts = [torch.randn(n, generator=generator).to(dtype) for _ in range(WORLD)]
            mine = parts[rank].cuda()
            ordered = ordered_all_reduce(mine, rccl, WORLD).cpu()
            if not torch.equal(ordered, ordered_reference(parts, dtype)):
                failures.put((rank, str(dtype), n, "ordered differs from the reference order"))
            if n <= limit and not torch.equal(reducer.all_reduce(mine).cpu(), ordered):
                failures.put((rank, str(dtype), n, "host kernel differs from the ordered path"))
    if checksum_retries(torch.device("cuda", rank)):
        failures.put((rank, "checksum retries"))
    dist.barrier()


@pytest.mark.skipif(torch.cuda.device_count() < WORLD, reason="needs four GPUs")
def test_ordered_all_reduce_matches_the_host_kernel_bit_for_bit_at_and_past_its_limit():
    failures = mp.get_context("spawn").SimpleQueue()
    mp.spawn(compare_paths, args=(failures,), nprocs=WORLD)
    assert failures.empty()
