# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_MOE_TRIPWIRE row checks, JSON events, dumps and replays on a stub runner."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe import moe_tripwire

TOKENS = 12
HIDDEN = 16
EXPERTS = 8
TOP_K = 2


class StubExperts:
    """Routed experts whose output is a pure function of the input, with an
    optional one-shot NaN row to imitate a transient fault."""

    global_num_experts = EXPERTS

    def __init__(self) -> None:
        self.transient_nan_row: int | None = None

    def forward_modular(self, x, topk_weights, topk_ids, **_):
        out = x * topk_weights.sum(dim=1, keepdim=True).to(x.dtype)
        if self.transient_nan_row is not None:
            out[self.transient_nan_row] = float("nan")
            self.transient_nan_row = None
        return out


class StubRouter:
    def _compute_routing(self, x, logits, indices_type):
        weights, ids = torch.topk(torch.softmax(logits.float(), dim=-1), TOP_K)
        return weights, ids

    def _convert_indices_dtype(self, ids, dtype):
        return ids if dtype is None else ids.to(dtype)


def make_runner() -> SimpleNamespace:
    torch.manual_seed(0)
    gate_weight = torch.randn(EXPERTS, HIDDEN)
    shared_gate_weight = torch.randn(1, HIDDEN)
    return SimpleNamespace(
        layer_name="model.layers.1.mlp.experts",
        routed_experts=StubExperts(),
        moe_config=SimpleNamespace(num_experts=EXPERTS),
        shared_experts=SimpleNamespace(_layer=SharedLayer(shared_gate_weight)),
        shared_expert_gate=None,
        gate=lambda x: (x @ gate_weight.T, None),
        router=StubRouter(),
        _quant_method=SimpleNamespace(topk_indices_dtype=None),
    )


class SharedLayer:
    def __init__(self, gate_weight: torch.Tensor) -> None:
        self.gate_weight = gate_weight

    def expert_gate(self, x):
        return x @ self.gate_weight.T, None

    def __call__(self, x):
        return torch.sigmoid(self.expert_gate(x)[0]) * x


def run_block(runner, x, *, topk_ids=None, final_nan_row=None):
    """Drive the hooks in the order MoERunner calls them; return the final output."""
    moe_tripwire.begin(runner, x)
    logits = runner.gate(x)[0]
    moe_tripwire.observe_router_logits(logits)
    weights, ids = runner.router._compute_routing(x, logits, None)
    if topk_ids is not None:
        ids = topk_ids
    moe_tripwire.observe_topk(weights, ids)
    routed = runner.routed_experts.forward_modular(
        x=x, topk_weights=weights, topk_ids=ids
    )
    shared = runner.shared_experts._layer(x)
    moe_tripwire.finish(shared, routed)
    final = shared + routed
    if final_nan_row is not None:
        final[final_nan_row] = float("nan")
    moe_tripwire.post_reduce(final)
    return final


def log_lines(directory: Path) -> list[dict]:
    log = directory / moe_tripwire.LOG_NAME
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines()]


def events(directory: Path) -> list[dict]:
    return [line for line in log_lines(directory) if not line.get("heartbeat")]


@pytest.fixture
def tripwire(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_MOE_TRIPWIRE_DIR", str(tmp_path))
    monkeypatch.setattr(moe_tripwire, "ENABLED", True)
    monkeypatch.setattr(moe_tripwire, "_dumps", 0)
    monkeypatch.setattr(moe_tripwire, "_warned", False)
    monkeypatch.setattr(moe_tripwire, "_pending", None)
    monkeypatch.setattr(moe_tripwire, "_active", None)
    monkeypatch.setattr(moe_tripwire, "_watched", {"forwards": 0, "rows": 0})
    return tmp_path


def test_row_counts():
    t = torch.zeros(4, 3, 2)
    t[1, 0, 0] = float("nan")
    t[3] = float("inf")
    assert moe_tripwire.nonfinite_per_row(t).tolist() == [0, 1, 0, 6]
    ids = torch.tensor([[0, 7], [8, 1], [-1, 9], [3, 4]])
    assert moe_tripwire.out_of_range_per_row(ids, 8).tolist() == [0, 1, 2, 0]


def test_summarize_separates_padding():
    per_row = torch.tensor([0, 3, 0, 5, 2])
    padding = torch.tensor([False, False, False, True, False])
    assert moe_tripwire.summarize(per_row, padding) == {
        "bad_rows": 2,
        "bad_padding_rows": 1,
        "rows": [1, 4],
        "bad_values": [3, 2],
    }


def test_layer_index():
    assert moe_tripwire.layer_index("model.layers.17.mlp.experts") == 17
    assert moe_tripwire.layer_index("lm_head") is None


def test_clean_block_writes_nothing(tripwire):
    run_block(make_runner(), torch.randn(TOKENS, HIDDEN))
    assert events(tripwire) == []
    assert list(tripwire.glob("*.pt")) == []


def test_heartbeat_proves_the_tripwire_watched(tripwire, monkeypatch):
    monkeypatch.setattr(moe_tripwire, "HEARTBEAT_EVERY", 2)
    for _ in range(3):
        run_block(make_runner(), torch.randn(TOKENS, HIDDEN))
    beats = [line for line in log_lines(tripwire) if line.get("heartbeat")]
    assert [b["forwards"] for b in beats] == [1, 3]
    assert beats[-1]["rows"] == 3 * TOKENS


def test_nan_input_row_is_deterministic(tripwire):
    x = torch.randn(TOKENS, HIDDEN)
    x[5, 3] = float("nan")
    run_block(make_runner(), x)
    [event] = events(tripwire)
    assert event["layer"] == 1
    assert event["num_tokens"] == TOKENS
    for stage in ("input", "router_logits", "topk_weights", "routed_out",
                  "shared_gate", "shared_out", "pre_reduce", "final"):
        assert event["stages"][stage]["rows"] == [5], stage
    assert event["stages"]["input"]["bad_values"] == [1]
    assert event["stages"]["topk_ids"]["bad_rows"] == 0
    first = event["first_bad_row"]
    assert first["stage"] == "input" and first["row"] == 5
    assert first["input_nonfinite"] == 1
    assert len(first["topk_ids"]) == TOP_K
    replay = event["dump"]["replay"]
    for kind in ("experts_same_input", "experts_fresh_clone",
                 "local_block_same_input", "local_block_fresh_clone"):
        assert replay[kind]["runs_with_bad_rows"] == moe_tripwire.REPLAYS, kind
        assert replay[kind]["bad_rows"] == [5], kind
        assert replay[kind]["runs_differing_from_real"] == 0, kind
    assert replay["real_routed_out_changed_by_replay"] is False
    dump = torch.load(event["dump"]["path"])
    assert dump["layer"] == 1
    assert torch.equal(dump["hidden_states"].isnan(), x.isnan())
    assert dump["topk_ids"].shape == (TOKENS, TOP_K)
    assert dump["router_logits"].shape == (TOKENS, EXPERTS)


def test_transient_routed_fault_does_not_replay(tripwire):
    runner = make_runner()
    runner.routed_experts.transient_nan_row = 7
    run_block(runner, torch.randn(TOKENS, HIDDEN))
    [event] = events(tripwire)
    assert event["stages"]["input"]["bad_rows"] == 0
    assert event["stages"]["routed_out"]["rows"] == [7]
    assert event["first_bad_row"]["stage"] == "routed_out"
    replay = event["dump"]["replay"]
    assert replay["experts_same_input"]["runs_with_bad_rows"] == 0
    assert replay["experts_same_input"]["runs_differing_from_real"] == (
        moe_tripwire.REPLAYS
    )
    assert replay["experts_fresh_clone"]["runs_with_bad_rows"] == 0


def test_bad_only_after_reduce_dumps_from_post_reduce(tripwire):
    run_block(make_runner(), torch.randn(TOKENS, HIDDEN), final_nan_row=2)
    [event] = events(tripwire)
    assert event["stages"]["pre_reduce"]["bad_rows"] == 0
    assert event["stages"]["final"]["rows"] == [2]
    assert event["first_bad_row"]["stage"] == "final"
    replay = event["dump"]["replay"]
    assert replay["local_block_same_input"]["runs_with_bad_rows"] == 0
    assert "runs_differing_from_real" not in replay["local_block_same_input"]
    assert torch.load(event["dump"]["path"])["final"][2].isnan().all()


def test_out_of_range_topk_ids(tripwire):
    ids = torch.zeros(TOKENS, TOP_K, dtype=torch.long)
    ids[4, 1] = EXPERTS
    run_block(make_runner(), torch.randn(TOKENS, HIDDEN), topk_ids=ids)
    [event] = events(tripwire)
    assert event["stages"]["topk_ids"]["rows"] == [4]
    assert event["first_bad_row"]["topk_ids"] == [0, EXPERTS]


def test_dumps_are_capped(tripwire):
    x = torch.randn(TOKENS, HIDDEN)
    x[0, 0] = float("inf")
    for _ in range(moe_tripwire.MAX_DUMPS + 2):
        run_block(make_runner(), x)
    logged = events(tripwire)
    assert len(logged) == moe_tripwire.MAX_DUMPS + 2
    assert [e["dump"] is not None for e in logged] == (
        [True] * moe_tripwire.MAX_DUMPS + [False, False]
    )
    assert len(list(tripwire.glob("*.pt"))) == moe_tripwire.MAX_DUMPS


def test_missing_post_reduce_is_flushed_by_next_block(tripwire):
    runner = make_runner()
    x = torch.randn(TOKENS, HIDDEN)
    x[9, 0] = float("nan")
    moe_tripwire.begin(runner, x)
    moe_tripwire.finish(None, x.clone())
    assert events(tripwire) == []
    moe_tripwire.begin(runner, torch.randn(TOKENS, HIDDEN))
    [event] = events(tripwire)
    assert "final" not in event["stages"]
    assert event["stages"]["routed_out"]["rows"] == [9]


def test_failure_warns_once_and_never_raises(tripwire, monkeypatch):
    warnings = []
    monkeypatch.setattr(
        moe_tripwire.logger, "warning", lambda *a, **k: warnings.append(a)
    )
    broken = make_runner()
    broken.moe_config = None
    x = torch.randn(TOKENS, HIDDEN)
    x[1, 1] = float("nan")
    run_block(broken, x)
    run_block(broken, x)
    assert len(warnings) == 1
    assert [e["layer_name"] for e in events(tripwire)] == ["unknown", "unknown"]


def test_post_reduce_op_is_registered():
    assert hasattr(torch.ops.vllm, "moe_tripwire_post_reduce")
    schema = torch.ops.vllm.moe_tripwire_post_reduce.default._schema
    assert schema.arguments[0].alias_info.is_write
