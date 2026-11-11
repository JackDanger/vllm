# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-row finiteness tripwire for MoE blocks, enabled by VLLM_MOE_TRIPWIRE=1.

The runner calls `begin`, `observe_router_logits`, `observe_topk` and `finish`
from inside the opaque `moe_forward[_shared]` op, which checks every stage this
rank computes before the tensor-parallel all-reduce. The compiled graph calls
the `vllm.moe_tripwire_post_reduce` op on the reduced output, which adds the
final stage and writes one JSON line per event to
`$VLLM_MOE_TRIPWIRE_DIR/tripwire.jsonl`.
The first events per process also dump the block's tensors and replay this
rank's local computation (never a collective) to tell a deterministic kernel
fault from a transient one. Nothing runs while a CUDA graph is being captured.
"""

import atexit
import json
import math
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.utils.torch_utils import direct_register_custom_op

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

logger = init_logger(__name__)

ENABLED: bool = envs.VLLM_MOE_TRIPWIRE
MAX_DUMPS = 3
REPLAYS = 20
REPORTED_ROWS = 8
REPLAY_REPORTED_ROWS = 16
LOG_NAME = "tripwire.jsonl"
STAGES = (
    "input",
    "router_logits",
    "topk_weights",
    "topk_ids",
    "routed_out",
    "shared_gate",
    "shared_out",
    "pre_reduce",
    "final",
)


@dataclass
class Record:
    """What one MoE block forward has shown the tripwire so far."""

    layer_name: str
    num_tokens: int
    padding: torch.Tensor | None
    runner: "MoERunner | None" = None
    hidden_states: torch.Tensor | None = None
    router_logits: torch.Tensor | None = None
    topk_weights: torch.Tensor | None = None
    topk_ids: torch.Tensor | None = None
    stages: dict[str, dict[str, Any]] = field(default_factory=dict)
    dump: dict[str, Any] | None = None

    @property
    def layer_index(self) -> int | None:
        return layer_index(self.layer_name)

    @property
    def has_bad_rows(self) -> bool:
        return any(stage["bad_rows"] > 0 for stage in self.stages.values())


_active: Record | None = None
_pending: Record | None = None
_dumps = 0
_warned = False
_watched = {"forwards": 0, "rows": 0}
HEARTBEAT_EVERY = 2000


def layer_index(layer_name: str) -> int | None:
    """Decoder layer index in a module prefix such as `model.layers.1.mlp.experts`."""
    match = re.search(r"layers\.(\d+)", layer_name)
    return int(match.group(1)) if match else None


def output_dir() -> str:
    """Directory that receives the JSON log and the tensor dumps."""
    return envs.VLLM_MOE_TRIPWIRE_DIR or "/tmp"


def tensor_parallel_rank() -> int | None:
    """This process's tensor-parallel rank, or None outside a TP group."""
    try:
        from vllm.distributed import get_tensor_model_parallel_rank

        return get_tensor_model_parallel_rank()
    except Exception:
        return None


def capturing() -> bool:
    """Whether the current stream is recording a CUDA graph."""
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def nonfinite_per_row(t: torch.Tensor) -> torch.Tensor:
    """Count of NaN or infinite values in each row (first dimension)."""
    return (~torch.isfinite(t.reshape(t.shape[0], -1))).sum(dim=1)


def out_of_range_per_row(ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Count of expert ids outside [0, num_experts) in each row."""
    ids = ids.reshape(ids.shape[0], -1).long()
    return ((ids < 0) | (ids >= num_experts)).sum(dim=1)


def padding_mask(num_tokens: int) -> torch.Tensor | None:
    """True for rows that are padding rather than real tokens, when knowable."""
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return None
    context = get_forward_context()
    if context.is_padding is not None and context.is_padding.numel() >= num_tokens:
        return context.is_padding[:num_tokens].bool()
    mappings = context.slot_mapping
    if isinstance(mappings, list):
        mappings = mappings[0] if mappings else {}
    for slots in (mappings or {}).values():
        if slots.ndim == 1 and slots.numel() >= num_tokens:
            return slots[:num_tokens] < 0
    return None


def split_bad_rows(
    per_row: torch.Tensor, padding: torch.Tensor | None
) -> tuple[torch.Tensor, int]:
    """Indices of bad real-token rows, and how many bad rows were padding."""
    bad = per_row > 0
    if padding is not None and padding.shape[0] >= bad.shape[0]:
        pad = padding[: bad.shape[0]].to(bad.device)
        return (bad & ~pad).nonzero().flatten(), int((bad & pad).sum())
    return bad.nonzero().flatten(), 0


def summarize(per_row: torch.Tensor, padding: torch.Tensor | None) -> dict[str, Any]:
    """Bad real-row count, bad padding-row count, and the first bad real rows."""
    rows, padding_rows = split_bad_rows(per_row, padding)
    first = rows[:REPORTED_ROWS]
    return {
        "bad_rows": int(rows.numel()),
        "bad_padding_rows": padding_rows,
        "rows": first.tolist(),
        "bad_values": per_row[first].tolist(),
    }


def identical(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bitwise-equal values, counting NaN as equal to NaN."""
    return (
        a.shape == b.shape
        and torch.equal(a.isnan(), b.isnan())
        and torch.equal(a.masked_fill(a.isnan(), 0), b.masked_fill(b.isnan(), 0))
    )


def first_bad(record: Record) -> tuple[str, int] | None:
    """The earliest stage with a bad real row, and that row."""
    for name in STAGES:
        stage = record.stages.get(name)
        if stage is not None and stage["rows"]:
            return name, stage["rows"][0]
    return None


def json_number(value: float) -> float | str:
    """A float JSON can hold: non-finite values become strings."""
    return value if math.isfinite(value) else str(value)


def first_bad_detail(record: Record) -> dict[str, Any] | None:
    """Top-k routing and input magnitude of the first bad real row."""
    found = first_bad(record)
    if found is None:
        return None
    stage, row = found
    detail: dict[str, Any] = {"stage": stage, "row": row}
    if record.topk_ids is not None and row < record.topk_ids.shape[0]:
        detail["topk_ids"] = record.topk_ids[row].tolist()
    if record.topk_weights is not None and row < record.topk_weights.shape[0]:
        detail["topk_weights"] = [
            json_number(w) for w in record.topk_weights[row].float().tolist()
        ]
    if record.hidden_states is not None and row < record.hidden_states.shape[0]:
        x = record.hidden_states[row].float()
        finite = torch.isfinite(x)
        detail["input_max_abs"] = json_number(
            float(torch.where(finite, x.abs(), 0.0).max())
        )
        detail["input_nonfinite"] = int((~finite).sum())
    return detail


def write_event(record: Record) -> None:
    """Append one JSON line describing the record's bad rows."""
    now = time.time()
    line = {
        "time": now,
        "iso_time": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(now)),
        "pid": os.getpid(),
        "rank": tensor_parallel_rank(),
        "layer": record.layer_index,
        "layer_name": record.layer_name,
        "num_tokens": record.num_tokens,
        "padding_known": record.padding is not None,
        "stages": record.stages,
        "first_bad_row": first_bad_detail(record),
        "dump": record.dump,
    }
    append_line(line)


def append_line(line: dict[str, Any]) -> None:
    """Append one JSON line to the tripwire log in a single write, so ranks never interleave."""
    directory = output_dir()
    os.makedirs(directory, exist_ok=True)
    payload = (json.dumps(line) + "\n").encode()
    fd = os.open(
        os.path.join(directory, LOG_NAME), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644
    )
    try:
        os.write(fd, payload)
    finally:
        os.close(fd)


def guarded(fn: Callable[..., None], *args: Any) -> None:
    """Run a tripwire step; on failure warn once and carry on serving."""
    global _warned
    try:
        fn(*args)
    except Exception:
        if not _warned:
            _warned = True
            logger.warning("MoE tripwire step %s failed", fn.__name__, exc_info=True)


def flush_pending() -> None:
    """Write a record whose post-reduce stage never arrived, if it saw bad rows."""
    global _pending
    record, _pending = _pending, None
    if record is not None and record.has_bad_rows:
        write_event(record)


def _begin(runner: "MoERunner", hidden_states: torch.Tensor) -> None:
    global _active
    flush_pending()
    _active = None
    if capturing():
        return
    _watched["forwards"] += 1
    _watched["rows"] += hidden_states.shape[0]
    if _watched["forwards"] % HEARTBEAT_EVERY == 1:
        append_line({"heartbeat": True, "iso_time": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
                     "pid": os.getpid(), "rank": tensor_parallel_rank(), **_watched})
    _active = Record(
        layer_name=runner.layer_name,
        num_tokens=hidden_states.shape[0],
        padding=padding_mask(hidden_states.shape[0]),
        runner=runner,
        hidden_states=hidden_states,
    )


def begin(runner: "MoERunner", hidden_states: torch.Tensor) -> None:
    """Start watching one MoE block forward on this rank."""
    guarded(_begin, runner, hidden_states)


def observe_router_logits(router_logits: torch.Tensor) -> None:
    """Remember the router logits of the forward being watched."""
    if _active is not None:
        _active.router_logits = router_logits


def observe_topk(topk_weights: torch.Tensor, topk_ids: torch.Tensor) -> None:
    """Remember the top-k routing of the forward being watched."""
    if _active is not None:
        _active.topk_weights = topk_weights
        _active.topk_ids = topk_ids


def shared_gate_module(runner: "MoERunner") -> torch.nn.Module | None:
    """The shared expert's sigmoid gate projection, wherever the model put it."""
    shared = runner.shared_experts
    gate = getattr(shared._layer, "expert_gate", None) if shared is not None else None
    return gate if gate is not None else runner.shared_expert_gate


def _finish(shared_output: torch.Tensor | None, routed_output: Any) -> None:
    global _active, _pending
    record, _active = _active, None
    if record is None or record.runner is None or record.hidden_states is None:
        return
    runner = record.runner
    num_experts = getattr(
        runner.routed_experts, "global_num_experts", runner.moe_config.num_experts
    )
    routed = routed_output if isinstance(routed_output, torch.Tensor) else None
    per_row: dict[str, torch.Tensor] = {
        "input": nonfinite_per_row(record.hidden_states)
    }
    if record.router_logits is not None:
        per_row["router_logits"] = nonfinite_per_row(record.router_logits)
    if record.topk_weights is not None:
        per_row["topk_weights"] = nonfinite_per_row(record.topk_weights)
    if record.topk_ids is not None:
        per_row["topk_ids"] = out_of_range_per_row(record.topk_ids, num_experts)
    if routed is not None:
        per_row["routed_out"] = nonfinite_per_row(routed)
    gate = shared_gate_module(runner)
    if gate is not None and shared_output is not None:
        per_row["shared_gate"] = nonfinite_per_row(
            torch.sigmoid(gate(record.hidden_states)[0])
        )
    if shared_output is not None:
        per_row["shared_out"] = nonfinite_per_row(shared_output)
    if routed is not None:
        combined = routed
        if shared_output is not None and shared_output.shape == routed.shape:
            combined = shared_output + routed
        per_row["pre_reduce"] = nonfinite_per_row(combined)
    record.stages = {
        name: summarize(counts, record.padding) for name, counts in per_row.items()
    }
    if record.has_bad_rows and _dumps < MAX_DUMPS:
        record.dump = dump_and_replay(record, routed=routed, shared=shared_output)
    _pending = record


def finish(shared_output: torch.Tensor | None, routed_output: Any) -> None:
    """Check every pre-reduction stage of the watched forward on this rank."""
    guarded(_finish, shared_output, routed_output)


def _post_reduce(output: torch.Tensor) -> None:
    global _pending
    if capturing():
        return
    record, _pending = _pending, None
    if record is None or record.num_tokens != output.shape[0]:
        if record is not None and record.has_bad_rows:
            write_event(record)
        record = Record(
            layer_name="unknown",
            num_tokens=output.shape[0],
            padding=padding_mask(output.shape[0]),
        )
    record.stages["final"] = summarize(nonfinite_per_row(output), record.padding)
    if not record.has_bad_rows:
        return
    if record.dump is None and record.runner is not None and _dumps < MAX_DUMPS:
        record.dump = dump_and_replay(record, final=output)
    write_event(record)


def post_reduce(output: torch.Tensor) -> None:
    """Check the reduced block output and log the forward if any stage was bad."""
    if ENABLED:
        guarded(_post_reduce, output)


def post_reduce_fake(output: torch.Tensor) -> None:
    """Shape function for the compiled graph: the op returns nothing."""
    return None


direct_register_custom_op(
    op_name="moe_tripwire_post_reduce",
    op_func=post_reduce,
    mutates_args=["output"],
    fake_impl=post_reduce_fake,
)


def to_cpu(t: torch.Tensor | None) -> torch.Tensor | None:
    """A host copy for torch.save, or None."""
    return None if t is None else t.detach().to("cpu", copy=True)


def dump_and_replay(
    record: Record,
    routed: torch.Tensor | None = None,
    shared: torch.Tensor | None = None,
    final: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Save the block's tensors, then replay this rank's local computation."""
    global _dumps
    _dumps += 1
    rank = tensor_parallel_rank()
    directory = output_dir()
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(
        directory,
        f"moe_tripwire_r{rank}_L{record.layer_index}_p{os.getpid()}_{_dumps}.pt",
    )
    torch.save(
        {
            "layer": record.layer_index,
            "layer_name": record.layer_name,
            "rank": rank,
            "num_tokens": record.num_tokens,
            "stages": record.stages,
            "hidden_states": to_cpu(record.hidden_states),
            "router_logits": to_cpu(record.router_logits),
            "topk_weights": to_cpu(record.topk_weights),
            "topk_ids": to_cpu(record.topk_ids),
            "padding": to_cpu(record.padding),
            "routed_out": to_cpu(routed),
            "shared_out": to_cpu(shared),
            "final": to_cpu(final),
        },
        path,
    )
    return {"path": path, "replay": replay(record, routed, shared)}


def local_pre_reduce(runner: "MoERunner", x: torch.Tensor) -> torch.Tensor:
    """This rank's gate, routing, routed and shared experts, with no collective."""
    logits = runner.gate(x)[0] if runner.gate is not None else None
    assert logits is not None, "replay needs the runner's gate"
    weights, ids = runner.router._compute_routing(
        x, logits, runner._quant_method.topk_indices_dtype
    )
    ids = runner.router._convert_indices_dtype(
        ids, runner._quant_method.topk_indices_dtype
    )
    out = runner.routed_experts.forward_modular(
        x=x, topk_weights=weights, topk_ids=ids
    )
    if runner.shared_experts is not None:
        out = out + runner.shared_experts._layer(x)
    return out


def repeat(
    run: Callable[[], torch.Tensor],
    reference: torch.Tensor | None,
    padding: torch.Tensor | None,
) -> dict[str, Any]:
    """Run a replay REPLAYS times; count runs with bad rows and runs that differ."""
    runs_with_bad_rows = 0
    runs_differing = 0
    bad_rows: set[int] = set()
    for _ in range(REPLAYS):
        out = run()
        rows, _ = split_bad_rows(nonfinite_per_row(out), padding)
        if rows.numel():
            runs_with_bad_rows += 1
            bad_rows.update(rows.tolist())
        if reference is not None and not identical(out, reference):
            runs_differing += 1
    result: dict[str, Any] = {
        "runs": REPLAYS,
        "runs_with_bad_rows": runs_with_bad_rows,
        "bad_rows": sorted(bad_rows)[:REPLAY_REPORTED_ROWS],
    }
    if reference is not None:
        result["runs_differing_from_real"] = runs_differing
    return result


def replay(
    record: Record,
    routed: torch.Tensor | None,
    shared: torch.Tensor | None,
) -> dict[str, Any]:
    """Replay routed experts on the recorded routing and the whole local block,
    each on the very same input tensors and on fresh clones of them."""
    runner, x = record.runner, record.hidden_states
    assert runner is not None and x is not None
    results: dict[str, Any] = {}
    guard = routed.clone() if routed is not None else None
    weights, ids = record.topk_weights, record.topk_ids
    if weights is not None and ids is not None:
        results["experts_same_input"] = repeat(
            lambda: runner.routed_experts.forward_modular(
                x=x, topk_weights=weights, topk_ids=ids
            ),
            routed,
            record.padding,
        )
        results["experts_fresh_clone"] = repeat(
            lambda: runner.routed_experts.forward_modular(
                x=x.clone(), topk_weights=weights.clone(), topk_ids=ids.clone()
            ),
            routed,
            record.padding,
        )
    combined = None
    if routed is not None:
        combined = routed if shared is None else shared + routed
    if runner.gate is not None:
        results["local_block_same_input"] = repeat(
            lambda: local_pre_reduce(runner, x), combined, record.padding
        )
        results["local_block_fresh_clone"] = repeat(
            lambda: local_pre_reduce(runner, x.clone()), combined, record.padding
        )
    if routed is not None and guard is not None:
        clobbered = not identical(routed, guard)
        results["real_routed_out_changed_by_replay"] = clobbered
        if clobbered:
            routed.copy_(guard)
    return results


if ENABLED:
    atexit.register(lambda: guarded(flush_pending))
