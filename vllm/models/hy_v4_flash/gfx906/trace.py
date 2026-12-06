# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-step activation checksums for bisecting numerical divergence (eager only;
nothing is recorded while a CUDA graph is being captured).

With HY4_TRACE_DIR set, every `record` call appends one JSON line per rank:
forward index, tensor name, float64 sum and absmax of the live rows.
"""

import json
import os

import torch

DIRECTORY = os.environ.get("HY4_TRACE_DIR")
_state = {"forward": 0, "file": None}


def begin_forward() -> None:
    if DIRECTORY:
        _state["forward"] += 1


def _off() -> bool:
    return not DIRECTORY or torch.cuda.is_current_stream_capturing()


def record(name: str, tensor: torch.Tensor, rows: int | None = None) -> None:
    if _off():
        return
    if _state["file"] is None:
        from vllm.distributed import get_tensor_model_parallel_rank

        path = os.path.join(DIRECTORY, f"rank{get_tensor_model_parallel_rank()}-{os.getpid()}.jsonl")
        _state["file"] = open(path, "a")
    t = tensor[:rows] if rows is not None else tensor
    t = t.detach().double()
    line = {"f": _state["forward"], "n": name, "rows": t.shape[0] if t.ndim else 1,
            "sum": float(t.sum()), "absmax": float(t.abs().max()) if t.numel() else 0.0}
    _state["file"].write(json.dumps(line) + "\n")
    _state["file"].flush()


FROM_POSITION = int(os.environ.get("HY4_TRACE_FROM", "-1"))


def record_selection(layer: int, positions: torch.Tensor, logical: torch.Tensor, counts: torch.Tensor) -> None:
    """Selected logical key positions of every row at or past HY4_TRACE_FROM."""
    if _off() or FROM_POSITION < 0:
        return
    rows = (positions >= FROM_POSITION).nonzero().flatten().tolist()
    if not rows:
        return
    record("__init__", positions[:1])
    for row in rows:
        chosen = sorted(logical[row, : int(counts[row])].tolist())
        _state["file"].write(json.dumps({"f": _state["forward"], "sel": layer, "pos": int(positions[row]),
                                         "keys": chosen}) + "\n")
    _state["file"].flush()
