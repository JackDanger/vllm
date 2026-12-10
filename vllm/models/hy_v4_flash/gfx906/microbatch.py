# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill dual-batch overlap for HYV4 Flash on gfx906.

A forward is written as a generator that yields at every tensor-parallel collective a
`(kind, tag, tensor)` triple and is sent back the collective's result. `run_single` issues each on
the current stream, which is the unsplit forward. `run_halves` runs two generators over the two
halves of a prefill chunk's rows: while one half's collective runs on a dedicated communication
stream, the other half computes on the main stream. Host-staged RCCL all-reduces of a 2048-token
chunk were 3.05 s of a 19.9 s 8K prefill, and one runs beside a GEMM nearly fully hidden.

Correctness rests on four rules. Every rank issues the collectives in the same host order (A1, B1,
A2, B2, ...) on one stream, so RCCL pairs them; the halves must yield the same (kind, tag) at each
step, which is checked. The first half advances before the second at every step, so at every layer
the first half's cache rows (latent KV, indexer keys, pooled groups) are written before the second
half reads them. A half's Flash cache metadata is its row range's view while, and only while, it
advances (`metadata_rows`, set and reset here, never inside a generator, whose context would leak).
While the halves run, a collective issued anywhere but here raises instead of deadlocking.
"""

import time
from collections.abc import Callable, Generator, Sequence
from typing import Any

import torch

from vllm.distributed import get_tp_group

from .cache import metadata_rows

Collective = tuple[str, Any, torch.Tensor]
Forward = Generator[Collective, torch.Tensor, Any]

DBO_MIN_HIDDEN = 0.5
OVERLAP_TRIALS = 3


def hidden_fraction(collective_s: float, compute_s: float, together_s: float) -> float:
    """The share of the shorter of a collective and a computation that ran beside the other: 1 when issuing
    both together took no longer than the longer one alone, 0 when it took their sum."""
    shorter = min(collective_s, compute_s)
    if shorter <= 0:
        return 0.0
    return max(0.0, min(1.0, (collective_s + compute_s - together_s) / shorter))


def overlap_verdict(fractions: Sequence[float], minimum: float = DBO_MIN_HIDDEN) -> tuple[bool, float]:
    """Whether every rank hid at least `minimum` of its collective, and the worst rank's share."""
    worst = min(fractions)
    return worst >= minimum, worst


def measure_overlap(comm: torch.cuda.Stream, rows: int, width: int, dtype: torch.dtype) -> list[float]:
    """Every rank's hidden share of a `rows` x `width` all-reduce issued on `comm` as `run_halves` issues it,
    beside GEMMs on the current stream sized to last about as long: each timed alone and both together, best
    of `OVERLAP_TRIALS`, every rank starting each trial with the collective together. Every rank must call it
    at the same step."""
    group = get_tp_group()
    main = torch.cuda.current_stream()
    payload = torch.zeros(rows, width, dtype=dtype, device=main.device)
    left = torch.randn(rows, width, dtype=dtype, device=main.device)
    right = torch.randn(width, width, dtype=dtype, device=main.device)
    flag = torch.zeros(1, dtype=torch.float32, device=main.device)

    def collective() -> None:
        comm.wait_stream(main)
        with torch.cuda.stream(comm):
            group.all_reduce(payload)

    def compute(count: int) -> None:
        for _ in range(count):
            torch.mm(left, right)

    def timed(work: Callable[[], None], aligned: bool) -> float:
        best = float("inf")
        for _ in range(OVERLAP_TRIALS):
            if aligned:
                group.all_reduce(flag)
            torch.cuda.synchronize()
            start = time.perf_counter()
            work()
            torch.cuda.synchronize()
            best = min(best, time.perf_counter() - start)
        return best

    collective()
    compute(1)
    reduce_s = timed(collective, aligned=True)
    count = max(1, round(reduce_s / timed(lambda: compute(1), aligned=False)))
    compute_s = timed(lambda: compute(count), aligned=False)
    both_s = timed(lambda: (collective(), compute(count)), aligned=True)
    share = torch.tensor([hidden_fraction(reduce_s, compute_s, both_s)], dtype=torch.float32, device=main.device)
    return group.all_gather(share, 0).tolist()


def issue(kind: str, tensor: torch.Tensor, all_reduce: Callable, all_gather: Callable) -> torch.Tensor:
    if kind == "all_reduce":
        return all_reduce(tensor)
    if kind == "all_gather":
        return all_gather(tensor, -1)
    raise ValueError(f"unknown collective {kind!r}")


def run_single(forward: Forward) -> Any:
    """Drive a forward unsplit, each collective on the current stream."""
    group = get_tp_group()
    try:
        kind, _, tensor = next(forward)
        while True:
            kind, _, tensor = forward.send(issue(kind, tensor, group.all_reduce, group.all_gather))
    except StopIteration as finished:
        return finished.value


class _Streams:
    """Main and communication streams, or synchronous on CPU (`comm` None)."""

    def __init__(self, comm: torch.cuda.Stream | None):
        self.comm = comm
        self.main = torch.cuda.current_stream() if comm is not None else None

    def start(self, kind: str, tensor: torch.Tensor, all_reduce, all_gather):
        if self.comm is None:
            return issue(kind, tensor, all_reduce, all_gather), None
        ready = torch.cuda.Event()
        ready.record(self.main)
        self.comm.wait_event(ready)
        with torch.cuda.stream(self.comm):
            result = issue(kind, tensor, all_reduce, all_gather)
            done = torch.cuda.Event()
            done.record(self.comm)
        tensor.record_stream(self.comm)
        result.record_stream(self.main)
        return result, done

    def finish(self, done) -> None:
        if done is not None:
            self.main.wait_event(done)

    def drain(self) -> None:
        if self.comm is not None:
            self.main.wait_stream(self.comm)


class _Guard:
    """While active, the TP group's collectives raise unless this driver issues them."""

    def __init__(self):
        self.group = get_tp_group()
        self.all_reduce, self.all_gather = self.group.all_reduce, self.group.all_gather

    def __enter__(self):
        def refuse(*_args, **_kwargs):
            raise RuntimeError("a tensor-parallel collective ran outside the dual-batch driver")

        self.group.all_reduce = refuse
        self.group.all_gather = refuse
        return self

    def __exit__(self, *_exc):
        del self.group.all_reduce, self.group.all_gather
        return False


def run_halves(first: Forward, second: Forward, split: int, total: int,
               comm: torch.cuda.Stream | None) -> tuple[Any, Any]:
    """Drive two halves' forwards (rows [0, split) and [split, total)) with each one's collectives
    overlapping the other's compute; returns both results."""
    halves = ((first, (0, split)), (second, (split, total)))
    streams = _Streams(comm)
    pending: list[Collective | None] = [None, None]
    started: list[tuple[torch.Tensor, Any] | None] = [None, None]
    results: list[Any] = [None, None]
    live = [True, True]
    with _Guard() as guard:
        try:
            for index, (forward, rows) in enumerate(halves):
                with metadata_rows(*rows):
                    pending[index] = next(forward)
            while any(live):
                if live[0] and live[1] and pending[0][:2] != pending[1][:2]:
                    raise RuntimeError(f"halves diverged: {pending[0][:2]} against {pending[1][:2]}")
                for index in (0, 1):
                    if live[index] and started[index] is None:
                        kind, _, tensor = pending[index]
                        started[index] = streams.start(kind, tensor, guard.all_reduce, guard.all_gather)
                for index, (forward, rows) in enumerate(halves):
                    if not live[index]:
                        continue
                    result, done = started[index]
                    streams.finish(done)
                    started[index] = None
                    try:
                        with metadata_rows(*rows):
                            pending[index] = forward.send(result)
                    except StopIteration as finished:
                        results[index] = finished.value
                        live[index] = False
                    if index == 0 and live[0]:
                        kind, _, tensor = pending[0]
                        started[0] = streams.start(kind, tensor, guard.all_reduce, guard.all_gather)
                if live[0] != live[1]:
                    raise RuntimeError("one half finished before the other")
        finally:
            first.close()
            second.close()
            streams.drain()
    return results[0], results[1]
