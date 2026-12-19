# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import random

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.distributed.device_communicators.gfx906_host_all_reduce import HostAllReduce, checksum_retries

WORLD = 4
SHAPES = [(torch.float16, n) for n in (3072, 20736, 98304)] + [
    (torch.float32, n) for n in (768, 3840, 20736, 49152)
]


def interleave_dtypes_with_skewed_ranks(rank: int, failures) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29533")
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    reducer = HostAllReduce(dist.group.WORLD, torch.device("cuda", rank))
    inputs, sums = {}, {}
    for dtype, n in SHAPES:
        generator = torch.Generator().manual_seed(n)
        parts = [torch.randn(n, generator=generator).to(dtype) for _ in range(WORLD)]
        inputs[dtype, n] = parts[rank].cuda()
        sums[dtype, n] = sum(p.float() for p in parts).cuda()
    order = SHAPES * 100
    random.Random(0).shuffle(order)
    skew = random.Random(rank)
    worst = 0.0
    for start in range(0, len(order), 50):
        outputs = []
        for key in order[start : start + 50]:
            if skew.random() < 0.2:
                torch.cuda._sleep(50000)
            outputs.append((key, reducer.all_reduce(inputs[key])))
        torch.cuda.synchronize()
        worst = max(worst, *((out.float() - sums[key]).abs().max().item() for key, out in outputs))
    if worst > 0.01 or checksum_retries(torch.device("cuda", rank)):
        failures.put((rank, worst))
    dist.barrier()


@pytest.mark.skipif(torch.cuda.device_count() < WORLD, reason="needs four GPUs")
def test_fp16_and_fp32_reductions_interleave_while_ranks_drift():
    failures = mp.get_context("spawn").SimpleQueue()
    mp.spawn(interleave_dtypes_with_skewed_ranks, args=(failures,), nprocs=WORLD)
    assert failures.empty()
