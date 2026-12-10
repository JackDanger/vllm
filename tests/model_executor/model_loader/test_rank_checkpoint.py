# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import os
import threading
import time
from pathlib import Path

import pytest
import torch
from torch import nn

from vllm.model_executor.model_loader import rank_checkpoint
from vllm.model_executor.model_loader.rank_checkpoint import Plan, UnsafeDelete, safe_unlink

KEY = "0123456789abcdef0123"
OTHER_KEY = "fedcba9876543210fedc"
STEM = "ToyForCausalLM-tp4-pp1"


@pytest.fixture
def root(tmp_path, monkeypatch) -> Path:
    cache = tmp_path / "models" / "_cache"
    cache.mkdir(parents=True)
    monkeypatch.setattr(rank_checkpoint, "ROOT", cache)
    return cache


@pytest.fixture
def key_dir(root) -> Path:
    directory = root / "toy-model-0badf00d"
    directory.mkdir()
    return directory


def cache_name(rank: int = 0, key: str = KEY) -> str:
    return f"{STEM}-rank{rank}-{key}.safetensors"


def touch(path: Path, age_seconds: float = 0) -> Path:
    path.write_bytes(b"x")
    if age_seconds:
        moment = time.time() - age_seconds
        os.utime(path, (moment, moment))
    return path


def test_deletes_a_cache_file_in_a_key_directory(key_dir):
    path = touch(key_dir / cache_name())
    safe_unlink(path)
    assert not path.exists()


def test_deleting_a_missing_cache_file_is_a_no_op(key_dir):
    safe_unlink(key_dir / cache_name())


def test_refuses_a_symlink_named_like_a_cache_file(key_dir, tmp_path):
    target = touch(tmp_path / "weights.safetensors")
    link = key_dir / cache_name()
    link.symlink_to(target)
    with pytest.raises(UnsafeDelete, match="not a regular file"):
        safe_unlink(link)
    assert link.is_symlink() and target.exists()


def test_refuses_a_directory_named_like_a_cache_file(key_dir):
    directory = key_dir / cache_name()
    directory.mkdir()
    touch(directory / "model-00001-of-00002.safetensors")
    with pytest.raises(UnsafeDelete, match="not a regular file"):
        safe_unlink(directory)
    assert directory.is_dir()


def test_refuses_a_name_that_is_not_a_cache_file(key_dir):
    for name in ("config.json", "model-00001-of-00015.safetensors", ".lock", "DISABLED",
                 f"{STEM}-rank0-{KEY}.refused", f"{cache_name()}.bak", ".tmp-anything"):
        path = touch(key_dir / name)
        with pytest.raises(UnsafeDelete, match="is not a cache file"):
            safe_unlink(path)
        assert path.exists()


def test_refuses_a_file_directly_in_the_root(root):
    path = touch(root / cache_name())
    with pytest.raises(UnsafeDelete, match="not directly inside"):
        safe_unlink(path)
    assert path.exists()


def test_refuses_a_file_nested_below_a_key_directory(key_dir):
    nested = key_dir / "sub-00000000"
    nested.mkdir()
    path = touch(nested / cache_name())
    with pytest.raises(UnsafeDelete, match="not directly inside"):
        safe_unlink(path)
    assert path.exists()


def test_refuses_a_directory_not_named_like_a_key_directory(root):
    directory = root / "hy4-flash-w4a16"
    directory.mkdir()
    path = touch(directory / cache_name())
    with pytest.raises(UnsafeDelete, match="not named like a key directory"):
        safe_unlink(path)
    assert path.exists()


def test_refuses_a_key_directory_that_resolves_outside_the_root(root, tmp_path):
    outside = tmp_path / "models" / "_retired" / "Qwen-0badf00d"
    outside.mkdir(parents=True)
    source = touch(outside / cache_name())
    (root / "escape-0badf00d").symlink_to(outside)
    with pytest.raises(UnsafeDelete, match="not directly inside"):
        safe_unlink(root / "escape-0badf00d" / cache_name())
    assert source.exists()


def test_refuses_a_parent_path_that_climbs_out_of_the_root(key_dir, tmp_path):
    sibling = tmp_path / "models" / "Qwen-0badf00d"
    sibling.mkdir(parents=True)
    source = touch(sibling / cache_name())
    with pytest.raises(UnsafeDelete, match="not directly inside"):
        safe_unlink(key_dir / ".." / ".." / "Qwen-0badf00d" / cache_name())
    assert source.exists()


def test_refuses_a_fifo_named_like_a_cache_file(key_dir):
    path = key_dir / cache_name()
    os.mkfifo(path)
    with pytest.raises(UnsafeDelete, match="not a regular file"):
        safe_unlink(path)
    assert path.exists()


def test_eviction_removes_only_this_ranks_other_keys_and_stale_temporaries(key_dir):
    current = touch(key_dir / cache_name())
    current_marker = touch(key_dir / f"{cache_name()}.verified")
    old = touch(key_dir / cache_name(key=OTHER_KEY))
    old_marker = touch(key_dir / f"{cache_name(key=OTHER_KEY)}.verified")
    other_rank = touch(key_dir / cache_name(rank=1, key=OTHER_KEY))
    refused = touch(key_dir / f"{STEM}-rank0-{OTHER_KEY}.refused")
    lock = touch(key_dir / ".lock")
    stale = touch(key_dir / f".tmp-{cache_name(rank=2)}.verified-12-0badf00d", age_seconds=5 * 3600)
    fresh = touch(key_dir / f".tmp-{cache_name(rank=3)}.verified-12-0badf00d")
    unrelated = touch(key_dir / "notes.txt")
    rank_checkpoint._evict(key_dir, f"{STEM}-rank0-", KEY)
    assert not old.exists() and not old_marker.exists() and not stale.exists()
    assert all(path.exists() for path in (current, current_marker, other_rank, refused, lock, fresh, unrelated))


def test_disabled_file_makes_every_start_load_normally(root, key_dir):
    touch(root / "DISABLED")
    assert not Plan(key_dir, STEM, 0, KEY).usable()


def test_a_refused_marker_on_any_rank_makes_the_key_load_normally(root, key_dir):
    touch(key_dir / f"{STEM}-rank2-{KEY}.refused")
    assert not Plan(key_dir, STEM, 0, KEY).usable()
    assert Plan(key_dir, STEM, 0, OTHER_KEY).usable()


def test_an_unmounted_root_loads_normally(tmp_path, monkeypatch):
    monkeypatch.setattr(rank_checkpoint, "ROOT", tmp_path / "absent")
    assert not Plan(tmp_path / "absent" / "toy-0badf00d", STEM, 0, KEY).usable()


def test_canonical_drops_runtime_fields_and_orders_sets():
    first = rank_checkpoint.canonical({"rank": 3, "master_port": 4242, "max_model_len": 1, "tp": 4,
                                       "names": {"b", "a", "c"}})
    second = rank_checkpoint.canonical({"rank": 0, "master_port": 9, "max_model_len": 2, "tp": 4,
                                        "names": {"c", "a", "b"}})
    assert first == second == {"names": ['"a"', '"b"', '"c"'], "tp": 4}


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4)
        self.register_buffer("scale", torch.ones(4), persistent=False)
        self.table = {"rows": torch.arange(6)}
        self.pad_id = 0


def test_fingerprint_is_equal_for_equal_state_and_names_the_module_that_differs():
    torch.manual_seed(0)
    first = Toy()
    second = Toy()
    second.load_state_dict(first.state_dict())
    assert rank_checkpoint._fingerprint(first) == rank_checkpoint._fingerprint(second)
    second.pad_id = 7
    second.table["rows"][2] = 9
    differing = {name for name, digest in rank_checkpoint._fingerprint(second).items()
                 if rank_checkpoint._fingerprint(first)[name] != digest}
    assert differing == {"<model>::pad_id", "<model>::table"}


def test_fingerprint_sees_tied_weights_untied():
    tied = Toy()
    tied.linear2 = nn.Linear(4, 4)
    tied.linear2.weight = tied.linear.weight
    untied = Toy()
    untied.linear2 = nn.Linear(4, 4)
    untied.load_state_dict(tied.state_dict())
    key = "linear2::param.weight"
    assert rank_checkpoint._fingerprint(tied)[key] != rank_checkpoint._fingerprint(untied)[key]


def build_then_read(key_dir: Path, change=None) -> tuple[Plan, Toy]:
    torch.manual_seed(0)
    built = Toy()
    plan = Plan(key_dir, STEM, 0, KEY)
    state = rank_checkpoint._unique_state(built)
    plan._build(built, state, rank_checkpoint._schema_hash(state), rank_checkpoint.Recording())
    fresh = Toy()
    if change:
        change(fresh)
    metadata = rank_checkpoint._metadata(plan.path)
    plan._restore(fresh, rank_checkpoint._unique_state(fresh), json.loads(metadata["fingerprint"]))
    return plan, fresh


def test_a_read_that_matches_the_build_is_verified_once(key_dir):
    plan, fresh = build_then_read(key_dir)
    assert plan.verified.exists() and not plan.refused(0).exists()
    marker = plan.verified.read_text()
    metadata = rank_checkpoint._metadata(plan.path)
    plan._restore(fresh, rank_checkpoint._unique_state(fresh), json.loads(metadata["fingerprint"]))
    assert plan.verified.read_text() == marker


def test_a_read_missing_state_is_refused_and_its_files_deleted(key_dir):
    def lose_the_table(model):
        model.table = {"rows": torch.zeros(6, dtype=torch.int64)}

    with pytest.raises(RuntimeError, match="refused"):
        build_then_read(key_dir, lose_the_table)
    plan = Plan(key_dir, STEM, 0, KEY)
    refused = json.loads(plan.refused(0).read_text())
    assert refused["first_differing"] == ["<model>::table"]
    assert not plan.path.exists() and not plan.verified.exists()
    assert not plan.usable()


def test_only_vllm_settings_and_model_paths_can_invalidate_a_checkpoint(root, monkeypatch):
    table = root.parent / "ngram-int4"
    table.mkdir()
    monkeypatch.setenv("VLLM_TABLE_DIR", str(table))
    monkeypatch.setenv("OTHER_TABLE_DIR", str(table))
    monkeypatch.setenv("FLASH_ATTENTION_TRITON_AMD_ENABLE", "FALSE")
    assert rank_checkpoint.weight_env("VLLM_GFX906_INT4_LINEAR")
    assert rank_checkpoint.weight_env("VLLM_TABLE_DIR") and rank_checkpoint.weight_env("OTHER_TABLE_DIR")
    assert not rank_checkpoint.weight_env("FLASH_ATTENTION_TRITON_AMD_ENABLE")
    assert not rank_checkpoint.weight_env("PATH") and not rank_checkpoint.weight_env("VLLM_NO_USAGE_STATS")


def test_the_checkpoint_module_and_the_env_registry_never_invalidate_a_checkpoint():
    sources = {rank_checkpoint.SELF, rank_checkpoint.ENV_REGISTRY, __file__}
    assert not set(rank_checkpoint._source_digests(sources)) & rank_checkpoint.UNCHECKED_SOURCES


def test_a_runtime_setting_held_in_a_module_does_not_refuse_a_read():
    from vllm.config import CacheConfig

    first, second = Toy(), Toy()
    second.load_state_dict(first.state_dict())
    first.cache_config = CacheConfig(gpu_memory_utilization=0.93)
    second.cache_config = CacheConfig(gpu_memory_utilization=0.95)
    assert rank_checkpoint._fingerprint(first) == rank_checkpoint._fingerprint(second)


MODULE = '''LIMIT = 4


def loads():
    return [LIMIT, 2]


def forwards():
    return 1
'''


def test_only_edits_to_functions_that_ran_or_their_constants_invalidate_a_checkpoint(tmp_path, monkeypatch):
    import importlib
    import sys

    path = tmp_path / "hy4_checkpoint_probe.py"
    path.write_text(MODULE)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(rank_checkpoint, "SOURCE_ROOTS", (str(tmp_path),))
    monkeypatch.setattr(rank_checkpoint, "VLLM_TREE", str(tmp_path) + os.sep)
    module = importlib.import_module("hy4_checkpoint_probe")
    (key, digest), = rank_checkpoint._code_digests({module.loads.__code__}).items()
    assert key.endswith("::loads") and not digest.startswith("file:")

    def after(source: str) -> str | None:
        path.write_text(source)
        importlib.reload(sys.modules["hy4_checkpoint_probe"])
        return rank_checkpoint._current_code_digest(key, digest, rank_checkpoint.CODE_SCOPE)

    assert after("\n\n" + MODULE.replace("return 1", "return 7")) == digest
    assert after(MODULE.replace("LIMIT = 4", "LIMIT = 5")) != digest
    assert after(MODULE.replace("[LIMIT, 2]", "[LIMIT, 3]")) != digest
    assert after(MODULE) == digest


PROBE = """import torch
from torch import nn

ROWS = 4
_started = 1.5
_GROUP = None


def weight_loader(param, value):
    param.data.copy_(value + 0 * _started + 0 * (_GROUP is None))


def make_cache():
    return [0]


def sizes(rows):
    return tuple(row * 2 for row in rows)


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(ROWS, 2), requires_grad=False)
        self.weight.weight_loader = weight_loader
        self.cache = make_cache()
        self.scale = 1.0

    def forward(self, x):
        return x @ self.weight.T

    def load_weights(self, weights):
        sizes(range(2))
        for name, value in weights:
            getattr(self, name).weight_loader(getattr(self, name), value)
"""


@pytest.fixture
def probe(tmp_path, monkeypatch):
    import importlib
    import sys

    path = tmp_path / "hy4_probe_model.py"
    path.write_text(PROBE)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(rank_checkpoint, "SOURCE_ROOTS", (str(tmp_path),))
    monkeypatch.setattr(rank_checkpoint, "VLLM_TREE", str(tmp_path) + os.sep)
    module = importlib.import_module("hy4_probe_model")

    def edit(source: str):
        path.write_text(source)
        return importlib.reload(sys.modules["hy4_probe_model"])

    yield module, edit
    sys.modules.pop("hy4_probe_model", None)


def as_built_before_narrowing(metadata: dict[str, str], extra_codes=()) -> dict[str, str]:
    """The same build as a file written before the narrowing: no scope, every plain global in each digest."""
    recorded = {key: rank_checkpoint._current_code_digest(key, digest)
                for key, digest in json.loads(metadata["code"]).items()}
    for code in extra_codes:
        key = f"{code.co_filename}::{code.co_qualname}"
        recorded[key] = rank_checkpoint._current_code_digest(key, "")
    old = {key: value for key, value in metadata.items() if key != "code_scope"}
    old["code"] = json.dumps(recorded)
    return old


def build_probe(key_dir: Path, module) -> dict[str, str]:
    plan = Plan(key_dir, STEM, 0, KEY)
    with rank_checkpoint.recording(True) as init:
        model = module.Probe()
    plan.load(model, init, lambda: model.load_weights([("weight", torch.ones(module.ROWS, 2))]))
    return rank_checkpoint._metadata(plan.path)


def test_a_forward_edit_keeps_the_checkpoint(key_dir, probe):
    module, edit = probe
    metadata = build_probe(key_dir, module)
    assert metadata["code_scope"] == rank_checkpoint.CODE_SCOPE
    edit(PROBE.replace("return x @ self.weight.T", "return 2 * x @ self.weight.T"))
    assert rank_checkpoint._stale_code(metadata) == []


def test_an_init_edit_that_changes_no_parameter_keeps_the_checkpoint(key_dir, probe):
    module, edit = probe
    metadata = build_probe(key_dir, module)
    edit(PROBE.replace("self.scale = 1.0", "self.scale = 1.0\n        self.extra = [3]")
              .replace("return [0]", "return [0, 1]"))
    assert rank_checkpoint._stale_code(metadata) == []


def test_an_edit_to_a_weight_loader_or_load_weights_rebuilds(key_dir, probe):
    module, edit = probe
    metadata = build_probe(key_dir, module)
    edit(PROBE.replace("param.data.copy_(value + 0 * _started + 0 * (_GROUP is None))", "param.data.copy_(value * 2)"))
    assert [key.split("::")[1] for key in rank_checkpoint._stale_code(metadata)] == ["weight_loader"]
    edit(PROBE.replace("for name, value in weights:", "for name, value in reversed(weights):"))
    assert [key.split("::")[1] for key in rank_checkpoint._stale_code(metadata)] == ["Probe.load_weights"]


def test_a_parameter_shape_change_in_init_changes_the_schema(key_dir, probe):
    module, edit = probe
    metadata = build_probe(key_dir, module)
    changed = edit(PROBE.replace("ROWS = 4", "ROWS = 5"))
    assert rank_checkpoint._stale_code(metadata) == []
    assert rank_checkpoint._schema_hash(rank_checkpoint._unique_state(changed.Probe())) != metadata["schema"]


def test_a_file_that_recorded_all_of_init_compares_only_what_is_not_an_init_body(key_dir, probe):
    module, edit = probe
    metadata = build_probe(key_dir, module)
    old = as_built_before_narrowing(metadata, (module.Probe.__init__.__code__, module.make_cache.__code__))
    edit(PROBE.replace("self.scale = 1.0", "self.scale = 2.0"))
    assert rank_checkpoint._stale_code(old) == []
    edit(PROBE.replace("return [0]", "return [0, 1]"))
    assert [key.split("::")[1] for key in rank_checkpoint._stale_code(old)] == ["make_cache"]


def test_a_member_a_newer_init_adds_does_not_refuse_a_read(key_dir):
    def add_a_member(model):
        model.group = "tp"

    plan, _ = build_then_read(key_dir, add_a_member)
    assert plan.verified.exists() and not plan.refused(0).exists()


def test_a_per_process_or_unset_module_global_does_not_invalidate_a_new_checkpoint(key_dir, probe):
    module, edit = probe
    metadata = build_probe(key_dir, module)
    assert any(key.endswith("::weight_loader") for key in json.loads(metadata["code"]))
    edit(PROBE.replace("_started = 1.5", "_started = 2.25").replace("_GROUP = None", "_GROUP = object()"))
    assert rank_checkpoint._stale_code(metadata) == []


def test_a_constant_a_weight_loader_names_still_invalidates_a_new_checkpoint(key_dir, probe):
    module, edit = probe
    metadata = build_probe(key_dir, module)
    edit(PROBE.replace("ROWS = 4", "ROWS = 4\nSCALE = 2").replace("0 * _started", "0 * _started * SCALE"))
    assert [key.split("::")[1] for key in rank_checkpoint._stale_code(metadata)] == ["weight_loader"]


def test_standard_library_and_site_packages_records_are_never_compared(key_dir, probe):
    import logging

    module, _ = probe
    metadata = build_probe(key_dir, module)
    old = as_built_before_narrowing(metadata)
    old["code"] = json.dumps({**json.loads(old["code"]), f"{logging.__file__}::LogRecord.__init__": "0000000000000000"})
    assert rank_checkpoint._stale_code(old) == []
    assert not any(key.startswith(logging.__file__) for key in json.loads(metadata["code"]))


def test_an_old_record_of_a_function_naming_a_per_process_global_is_accepted(key_dir, probe):
    module, edit = probe
    old = as_built_before_narrowing(build_probe(key_dir, module))
    assert any(key.endswith("::weight_loader") for key in json.loads(old["code"]))
    edit(PROBE.replace("_started = 1.5", "_started = 2.25"))
    assert rank_checkpoint._stale_code(old) == []
    edit(PROBE.replace("_started = 1.5", "_started = 2.25").replace("for name, value in weights:",
                                                                     "for name, value in reversed(weights):"))
    assert [key.split("::")[1] for key in rank_checkpoint._stale_code(old)] == ["Probe.load_weights"]


def test_nested_code_is_keyed_by_its_own_bytecode_and_an_old_file_record_by_its_enclosing_function(key_dir, probe):
    module, edit = probe
    metadata = build_probe(key_dir, module)
    nested = [key for key in json.loads(metadata["code"]) if key.endswith("sizes.<locals>.<genexpr>")]
    assert nested and not json.loads(metadata["code"])[nested[0]].startswith("file:")
    edit(PROBE.replace("_started = 1.5", "_started = 1.5\nUNRELATED = 3"))
    assert rank_checkpoint._stale_code(metadata) == []
    edit(PROBE.replace("row * 2 for row", "row * 3 for row"))
    assert [key.split("::")[1] for key in rank_checkpoint._stale_code(metadata)] == [
        "sizes", "sizes.<locals>.<genexpr>"]
    old = as_built_before_narrowing(build_probe(key_dir, edit(PROBE)))
    recorded = json.loads(old["code"])
    recorded[nested[0]] = "file:" + rank_checkpoint._file_digest(nested[0].split("::")[0])
    old["code"] = json.dumps(recorded)
    edit(PROBE.replace("_started = 1.5", "_started = 1.5\nUNRELATED = 3"))
    assert rank_checkpoint._stale_code(old) == []


def test_monitoring_records_the_same_functions_as_a_profile_function(key_dir, probe):
    module, _ = probe

    def run(recorder) -> tuple[set, dict]:
        record = rank_checkpoint.Recording()
        with recorder(record):
            model = module.Probe()
            model.load_weights([("weight", torch.ones(module.ROWS, 2))])
        functions = {(code.co_filename, code.co_qualname) for code in record.code
                     if code.co_filename not in (rank_checkpoint.SELF, threading.__file__)}
        return functions, rank_checkpoint._code_digests(record.code)

    profiled, profiled_key = run(rank_checkpoint._profiling_code)
    monitored, monitored_key = run(rank_checkpoint._recording_code)
    assert monitored == profiled and monitored_key == profiled_key
    assert {"Probe.__init__", "Probe.load_weights", "weight_loader", "make_cache", "sizes",
            "sizes.<locals>.<genexpr>"} <= {qualname for _, qualname in monitored}
    assert run(rank_checkpoint._recording_code) == (monitored, monitored_key)


def set_files(key_dir: Path) -> list[str]:
    return sorted(path.name for path in key_dir.glob(f"{STEM}-rank0-{KEY}*.safetensors"))


def test_a_build_with_other_loading_code_writes_a_set_beside_the_first_and_a_read_picks_its_own(key_dir, probe):
    module, edit = probe
    build_probe(key_dir, module)
    first = set_files(key_dir)
    changed = PROBE.replace("param.data.copy_(value + 0 * _started", "param.data.copy_(value * 2 + 0 * _started")
    build_probe(key_dir, edit(changed))
    both = set_files(key_dir)
    assert len(first) == 1 and len(both) == 2 and first[0] in both
    reader = Plan(key_dir, STEM, 0, KEY)
    assert reader.choose() and reader.path.name != first[0]
    edit(PROBE)
    reader = Plan(key_dir, STEM, 0, KEY)
    assert reader.choose() and reader.path.name == first[0]
    build_probe(key_dir, edit(PROBE.replace("param.data.copy_(value + 0 * _started", "param.data.copy_(value * 3 + 0 * _started")))
    assert len(set_files(key_dir)) == rank_checkpoint.MAX_SETS and first[0] not in set_files(key_dir)


def test_a_file_named_before_sets_is_still_read(key_dir, probe):
    module, _ = probe
    build_probe(key_dir, module)
    (built,) = key_dir.glob(f"{STEM}-rank0-{KEY}-*.safetensors")
    built.rename(key_dir / cache_name())
    reader = Plan(key_dir, STEM, 0, KEY)
    assert reader.choose() and reader.set_id is None and reader.path.name == cache_name()


def test_a_changed_weight_setting_is_reported_with_the_code(key_dir, probe, monkeypatch):
    module, _ = probe
    metadata = build_probe(key_dir, module)
    metadata = dict(metadata, env=json.dumps({"VLLM_GFX906_INT4_LINEAR": rank_checkpoint._env_digest("VLLM_GFX906_INT4_LINEAR")}))
    assert rank_checkpoint._stale(metadata) == []
    monkeypatch.setenv("VLLM_GFX906_INT4_LINEAR", "1")
    assert rank_checkpoint._stale(metadata) == ["setting VLLM_GFX906_INT4_LINEAR"]


def test_set_files_are_names_the_cache_may_delete(key_dir):
    named = touch(key_dir / f"{STEM}-rank0-{KEY}-0123456789ab.safetensors")
    marker = touch(key_dir / f"{STEM}-rank0-{KEY}-0123456789ab.safetensors.verified")
    safe_unlink(named)
    safe_unlink(marker)
    assert not named.exists() and not marker.exists()


def written(key_dir: Path, state: dict[str, torch.Tensor]) -> Path:
    path = key_dir / cache_name()
    rank_checkpoint._write(path, state, {"schema": "test"})
    return path


def test_a_read_returns_every_entry_and_extra_across_runs_smaller_than_an_entry(key_dir, monkeypatch):
    monkeypatch.setattr(rank_checkpoint, "STAGING_BYTES", 64)
    generator = torch.Generator().manual_seed(0)
    saved = {
        "one": torch.randn(1, generator=generator),
        "odd": torch.randint(0, 255, (63,), dtype=torch.uint8, generator=generator),
        "exact": torch.randn(16, generator=generator),
        "long": torch.randn(7, 13, generator=generator).half(),
        "ints": torch.arange(50, dtype=torch.int64),
        rank_checkpoint.EXTRA_PREFIX + "table": torch.arange(9, dtype=torch.int32),
    }
    path = written(key_dir, saved)
    state = {name: torch.zeros_like(tensor) for name, tensor in saved.items()
             if not name.startswith(rank_checkpoint.EXTRA_PREFIX)}
    extras = rank_checkpoint._read(path, state)
    for name, tensor in state.items():
        assert torch.equal(tensor, saved[name]), name
    assert torch.equal(extras["table"], saved[rank_checkpoint.EXTRA_PREFIX + "table"])


def test_runs_join_contiguous_pieces_up_to_the_staging_size_and_split_at_gaps(monkeypatch):
    monkeypatch.setattr(rank_checkpoint, "STAGING_BYTES", 10)
    target = torch.zeros(40, dtype=torch.uint8)
    pieces = [(0, 4, target[0:4]), (4, 6, target[4:10]), (10, 3, target[10:13]), (20, 2, target[13:15])]
    runs = rank_checkpoint._runs(list(reversed(pieces)))
    assert [(position, length, [(start, size) for start, size, _ in parts]) for position, length, parts in runs] == [
        (0, 10, [(0, 4), (4, 6)]), (10, 3, [(0, 3)]), (20, 2, [(0, 2)])]


def test_a_truncated_file_fails_the_read_instead_of_hanging(key_dir, monkeypatch):
    monkeypatch.setattr(rank_checkpoint, "STAGING_BYTES", 64)
    saved = {"a": torch.randn(100), "b": torch.randn(100)}
    path = written(key_dir, saved)
    os.truncate(path, path.stat().st_size - 300)
    with pytest.raises(OSError, match="short read"):
        rank_checkpoint._read(path, {name: torch.zeros_like(t) for name, t in saved.items()})


def test_a_read_without_o_direct_reads_the_same_bytes(key_dir, monkeypatch):
    monkeypatch.setattr(rank_checkpoint, "STAGING_BYTES", 8192)
    generator = torch.Generator().manual_seed(1)
    saved = {f"t{i}": torch.randn(int(n), generator=generator) for i, n in enumerate((1, 1023, 2048, 5000, 3))}
    path = written(key_dir, saved)
    direct, buffered = ({name: torch.zeros_like(t) for name, t in saved.items()} for _ in range(2))
    rank_checkpoint._read(path, direct)
    monkeypatch.setattr(rank_checkpoint, "_open_direct", lambda path: None)
    rank_checkpoint._read(path, buffered)
    for name, tensor in saved.items():
        assert torch.equal(direct[name], tensor) and torch.equal(buffered[name], tensor), name


def test_staging_starts_on_an_alignment_boundary():
    staging = rank_checkpoint._aligned_staging(False)
    assert staging.data_ptr() % rank_checkpoint.DIRECT_ALIGN == 0
    assert staging.numel() == rank_checkpoint.STAGING_BYTES + 2 * rank_checkpoint.DIRECT_ALIGN


def test_a_sample_is_the_whole_of_a_small_tensor_and_fixed_windows_of_a_big_one(monkeypatch):
    small = torch.arange(10, dtype=torch.float32)
    assert torch.equal(rank_checkpoint._sample_view("norm.weight", small), small.view(torch.uint8))
    monkeypatch.setattr(rank_checkpoint, "SAMPLE_SMALL_BYTES", 1024)
    big = torch.arange(100_000, dtype=torch.float32)
    sample = rank_checkpoint._sample_view("experts.w13", big)
    assert sample.shape == (rank_checkpoint.SAMPLE_WINDOWS, rank_checkpoint.SAMPLE_WINDOW_BYTES)
    assert torch.equal(sample, rank_checkpoint._sample_view("experts.w13", big.clone()))
    assert not torch.equal(sample, rank_checkpoint._sample_view("experts.w2", big))
    changed = big.clone()
    changed.view(torch.uint8)[int(rank_checkpoint._sample_view("experts.w13", big).data_ptr()
                                  - big.data_ptr())] += 1
    assert rank_checkpoint._sample_digests({"w": changed}) != rank_checkpoint._sample_digests({"w": big})


def test_a_value_that_changes_after_the_read_refuses_the_file(key_dir, monkeypatch):
    torch.manual_seed(0)
    built = Toy()
    plan = Plan(key_dir, STEM, 0, KEY)
    state = rank_checkpoint._unique_state(built)
    plan._build(built, state, rank_checkpoint._schema_hash(state), rank_checkpoint.Recording())
    metadata = rank_checkpoint._metadata(plan.path)
    assert "samples" in metadata
    read = rank_checkpoint._read

    def late_init_write(path, state):
        extras = read(path, state)
        next(tensor for name, tensor in state.items() if name.endswith("weight")).fill_(1.0)
        return extras

    monkeypatch.setattr(rank_checkpoint, "_read", late_init_write)
    fresh = Toy()
    with pytest.raises(RuntimeError, match="refused"):
        plan._restore(fresh, rank_checkpoint._unique_state(fresh), json.loads(metadata["fingerprint"]),
                      json.loads(metadata["samples"]))
    assert json.loads(plan.refused(0).read_text())["first_differing"][0].startswith("sample:")


def test_a_file_without_sample_hashes_is_still_read(key_dir):
    plan, fresh = build_then_read(key_dir)
    assert plan.verified.exists() and not plan.refused(0).exists()


def test_a_set_built_in_dev_mode_is_read_by_a_server_without_it(monkeypatch):
    monkeypatch.setenv("VLLM_SERVER_DEV_MODE", "1")
    monkeypatch.setenv("VLLM_GFX906_INT4_LINEAR", "1")
    recorded = {name: rank_checkpoint._env_digest(name) for name in ("VLLM_SERVER_DEV_MODE", "VLLM_GFX906_INT4_LINEAR")}
    metadata = {"code": "{}", "code_scope": rank_checkpoint.CODE_SCOPE, "env": json.dumps(recorded)}
    monkeypatch.delenv("VLLM_SERVER_DEV_MODE")
    assert rank_checkpoint._stale(metadata) == []
    monkeypatch.setenv("VLLM_GFX906_INT4_LINEAR", "0")
    assert rank_checkpoint._stale(metadata) == ["setting VLLM_GFX906_INT4_LINEAR"]


def test_settings_only_serving_acts_on_are_not_weight_settings():
    for name in rank_checkpoint.SERVING_ONLY_SETTINGS:
        assert not rank_checkpoint.weight_env(name), name
    assert rank_checkpoint.weight_env("VLLM_ROCM_USE_AITER_MOE")
