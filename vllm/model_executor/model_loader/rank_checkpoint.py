# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-rank checkpoint of a model's parameters as `load_weights` leaves them: how this build loads
weights for every target model the default loader loads.

The first start of a model on a configuration loads normally and saves each rank's parameters,
persistent buffers and declared extras to `/models/_cache/<model-dir>-<hash>/`; later starts read
that file instead (`process_weights_after_loading` still runs on every start). A file is used only
while all of this still matches; anything else loads normally and rebuilds it:
- its name: the model class, TP and PP size, rank and a key over `FORMAT_VERSION`, the model
  directory (config, index, every shard's size, inode, ctime and header), the model, load,
  parallel and cache configuration minus the fields in `RUNTIME_FIELDS`, the loader, and the
  versions of the packages in `PACKAGES`;
- its metadata: the parameter schema, a digest of the code that produces the saved bytes (its bytecode and
  the plain module constants it names, so edits to other functions in the same file, such as a forward or
  post-processing, keep the file): every function that ran during `load_weights`, and of model init only the
  functions whose qualified name names weights, loaders or mappings (`WEIGHT_CODE`: `create_weights`,
  `weight_loader`, `init_weight_loading`, a `WeightsMapper`, an expert params mapping). Other init code (module
  `__init__` bodies, cache and helper construction) is left out: a parameter it shapes differently changes the
  schema, and a member it sets differently that the build recorded refuses the read (see Proof). Files built
  before this narrowing recorded all of init in one map; of those, only the functions that are not `__init__`
  bodies or that match `WEIGHT_CODE` are compared. This module, whose file layout `FORMAT_VERSION` covers, and
  vllm/envs.py, whose values are checked below, are never keyed. Also the value of every `VLLM_` setting read
  during init and `load_weights` and of any variable naming a path under /models, with that path's file tree
  (`weight_env`), except settings only the API server or the engine's runtime acts on (`SERVING_ONLY_SETTINGS`:
  dev mode, attention softmax segments, the shared-experts stream, routing simulation), which no saved byte
  depends on.
Every rank must have a valid file for any rank to use its own, so ranks never diverge.

Sets: one static key keeps up to `MAX_SETS` builds side by side, named `<stem>-rank<r>-<key>-<set>` where the set is
a digest of rank 0's recorded code, environment and schema, so a build whose weight-loading code differs (a
candidate beside the base) is written beside the other instead of over it. A start reads the newest set that is
valid on every rank, in the order rank 0 lists them; a file named before sets is the oldest set. Building evicts
this key's oldest sets down to `MAX_SETS - 1` before it writes, and every other key's files as before.

Proof: a building start stores a fingerprint of every module's state after `load_weights`
(parameters, all buffers, tensor and plain attributes, nested containers, which tensors alias
which). The first start that reads the file recomputes it for the members the build recorded (members a newer
init adds are not the file's to prove); a match writes `<file>.verified`, and a
mismatch writes `<name>.refused` naming the module members that differ, deletes the rank files and fails
the start, after which this model and key always load normally. To retry after a fix, delete the
`.refused` file. State `load_weights` sets outside parameters and buffers is the model's to declare:
`rank_checkpoint_extras()` returns it as tensors and `restore_rank_checkpoint_extras(extras)`
applies it on a read.

Configuration objects a module holds are fingerprinted by type only: the key covers every field that can
change weights, and runtime fields such as memory utilization must not refuse a file.

Drafters and other secondary models, and every loader but `DefaultModelLoader`, load normally.
`/models/_cache/DISABLED` is the incident brake: while it exists every start loads normally and
says so loudly. Deletes are confined by `safe_unlink`: regular files directly inside a key
directory of `/models/_cache`, named like a cache file, a verified marker or a temporary file.
"""

import ast
import contextlib
import fcntl
import hashlib
import importlib
import importlib.metadata
import itertools
import json
import marshal
import os
import queue
import re
import shutil
import stat
import struct
import sys
import sysconfig
import threading
import time
import types
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn

from vllm.logger import init_logger

logger = init_logger(__name__)

FORMAT_VERSION = 4
ROOT = Path("/models/_cache")
DISABLED = "DISABLED"
LOCK = ".lock"
EXTRA_PREFIX = "__extra__."
ENV_FINGERPRINT = "VLLM_WEIGHT_FINGERPRINT"
_MODULE_FILES: dict[str, types.ModuleType] = {}
_UNIMPORTABLE: set[str] = set()
NONE_SUBSET_NAMES = 6
CODE_SCOPE = "vllm-tree:load_weights+weight-init:constants"
SET_DIGITS = 12
MAX_SETS = 2
WEIGHT_CODE = re.compile(r"weight|loader|mapping|mapper", re.IGNORECASE)
STALE_TEMP_SECONDS = 4 * 3600
LOCK_DEADLINE_SECONDS = 15 * 60
DISK_HEADROOM = 1.10
CHECKSUM_CHUNK = 1 << 24
STAGING_BYTES = 256 << 20
DIRECT_ALIGN = 4096
SAMPLE_SMALL_BYTES = 1 << 20
SAMPLE_WINDOWS = 64
SAMPLE_WINDOW_BYTES = 4096
SYNC_BYTES = 1 << 30
WALK_DEPTH = 4
CONFIG_DEPTH = 8
OPAQUE_MODULES = ("triton", "torch", "vllm.config", "transformers")
PATH_TREE_LIMIT = 10_000
PACKAGES = ("torch", "transformers", "safetensors", "triton", "compressed-tensors", "numpy")
RUNTIME_FIELDS = re.compile(
    r"port|_ip$|^ip$|host|master_addr|placement_group|ray|executor|worker_cls|api_process|"
    r"served_model_name|max_model_len|max_logprobs|logprobs_mode|generation_config|tokenizer|"
    r"enforce_eager|max_seq_len_to_capture|disable_log|_log_|(^|_)rank$|data_parallel_index"
)
RUNTIME_ENV = re.compile(r"PORT|_IP$|ADDR|MASTER|FINGERPRINT|USAGE_STATS|MULTIPROC|OMP_NUM_THREADS|TARGET_DEVICE|LOG|CUDAGRAPH")
SERVING_ONLY_SETTINGS = frozenset({
    "VLLM_SERVER_DEV_MODE",
    "VLLM_TRITON_ATTN_NUM_PAR_SOFTMAX_SEGMENTS",
    "VLLM_DISABLE_SHARED_EXPERTS_STREAM",
    "VLLM_MOE_ROUTING_SIMULATION_STRATEGY",
})
SELF = str(Path(__file__).resolve())
ENV_REGISTRY = str(Path(__file__).resolve().parents[2] / "envs.py")
UNCHECKED_SOURCES = frozenset({SELF, ENV_REGISTRY})
VLLM_TREE = str(Path(__file__).resolve().parents[2]) + os.sep
SOURCE_ROOTS = tuple(
    {str(Path(__file__).resolve().parents[2])}
    | {sysconfig.get_paths()[name] for name in ("stdlib", "platstdlib", "purelib", "platlib")}
)

_BASE = r"[A-Za-z_][A-Za-z0-9_]*-tp\d+-pp\d+-rank\d+-[0-9a-f]{20}(?:-[0-9a-f]{12})?"
CACHE_NAME = re.compile(rf"^{_BASE}\.safetensors$")
VERIFIED_NAME = re.compile(rf"^{_BASE}\.safetensors\.verified$")
REFUSED_NAME = re.compile(rf"^{_BASE}\.refused$")
TEMP_NAME = re.compile(rf"^\.tmp-{_BASE}\.(safetensors(\.verified)?|refused)-\d+-[0-9a-f]{{8}}$")
KEY_DIR_NAME = re.compile(r"^[A-Za-z0-9._-]{1,80}-[0-9a-f]{8}$")

SAFETENSORS_DTYPES = {
    torch.float64: "F64", torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16",
    torch.int64: "I64", torch.int32: "I32", torch.int16: "I16", torch.int8: "I8",
    torch.uint8: "U8", torch.bool: "BOOL",
}
TORCH_DTYPES = {name: dtype for dtype, name in SAFETENSORS_DTYPES.items()}
_MODULE_INTERNALS = frozenset(vars(nn.Module()))


class UnsafeDelete(Exception):
    """A delete `safe_unlink` refused because the path is not a cache file it owns."""


def safe_unlink(path: Path, root: Path | None = None) -> None:
    """Deletes one regular file directly inside a key directory of the cache root whose name is a
    cache file, a verified marker or a temporary file; raises `UnsafeDelete` for anything else."""
    root_real = os.path.realpath(root or ROOT)
    parent_real = os.path.realpath(path.parent)
    if os.path.dirname(parent_real) != root_real:
        raise UnsafeDelete(f"{path}: its directory {parent_real} is not directly inside {root_real}")
    if not KEY_DIR_NAME.match(os.path.basename(parent_real)):
        raise UnsafeDelete(f"{path}: {parent_real} is not named like a key directory")
    name = path.name
    if not (CACHE_NAME.match(name) or VERIFIED_NAME.match(name) or TEMP_NAME.match(name)):
        raise UnsafeDelete(f"{path}: {name} is not a cache file, verified marker or temporary file")
    directory = os.open(parent_real, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            mode = os.lstat(name, dir_fd=directory).st_mode
        except FileNotFoundError:
            return
        if not stat.S_ISREG(mode):
            raise UnsafeDelete(f"{path}: not a regular file")
        os.unlink(name, dir_fd=directory)
    finally:
        os.close(directory)


@dataclass
class Recording:
    files: set[str] = field(default_factory=set)
    env: set[str] = field(default_factory=set)
    code: set[types.CodeType] = field(default_factory=set)


@contextlib.contextmanager
def recording(active: bool) -> Iterator[Recording]:
    """Records the functions that run and the environment variables read, in every thread."""
    record = Recording()
    if not active:
        yield record
        return
    original = os._Environ.__getitem__

    def getitem(self, key):
        if self is os.environ:
            record.env.add(key)
        return original(self, key)

    os._Environ.__getitem__ = getitem
    try:
        with _recording_code(record):
            yield record
    finally:
        os._Environ.__getitem__ = original


@contextlib.contextmanager
def _recording_code(record: Recording) -> Iterator[None]:
    """Adds every code object that starts or resumes to `record`.

    `sys.monitoring` reports each code object once and then stops reporting it, where a profile function ran
    on every Python call of model init and `load_weights` (~70 s more per rank on a building start of Hy4);
    the profile function remains for when another tool holds the profiler slot."""
    monitoring = sys.monitoring
    tool = monitoring.PROFILER_ID
    try:
        monitoring.use_tool_id(tool, "vllm-rank-checkpoint")
    except ValueError:
        with _profiling_code(record):
            yield
        return
    starts = (monitoring.events.PY_START, monitoring.events.PY_RESUME)

    def seen(code: types.CodeType, offset: int):
        record.files.add(code.co_filename)
        record.code.add(code)
        return monitoring.DISABLE

    try:
        for event in starts:
            monitoring.register_callback(tool, event, seen)
        monitoring.set_events(tool, starts[0] | starts[1])
        yield
    finally:
        monitoring.set_events(tool, 0)
        for event in starts:
            monitoring.register_callback(tool, event, None)
        monitoring.restart_events()
        monitoring.free_tool_id(tool)


@contextlib.contextmanager
def _profiling_code(record: Recording) -> Iterator[None]:
    def profile(frame, event, arg):
        if event == "call":
            record.files.add(frame.f_code.co_filename)
            record.code.add(frame.f_code)

    threading.setprofile_all_threads(profile)
    try:
        yield
    finally:
        threading.setprofile_all_threads(None)


def plan(loader, vllm_config, model_config) -> "Plan | None":
    """The checkpoint this start reads or builds, or None when the model loads normally."""
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
    from vllm.model_executor.model_loader.utils import get_model_architecture

    if type(loader) is not DefaultModelLoader:
        return None
    if model_config is not vllm_config.model_config:
        logger.info("Rank checkpoint: %s loads normally as a secondary model", model_config.model)
        return None
    model_class = get_model_architecture(model_config)[0].__name__
    parallel = vllm_config.parallel_config
    rank, _ = _rank_and_world()
    key = _static_key(model_class, vllm_config, model_config, loader)
    model_dir = Path(model_config.model).resolve()
    tag = re.sub(r"[^A-Za-z0-9._-]", "_", model_dir.name)[:80]
    key_dir = ROOT / f"{tag}-{hashlib.sha256(str(model_dir).encode()).hexdigest()[:8]}"
    stem = f"{model_class}-tp{parallel.tensor_parallel_size}-pp{parallel.pipeline_parallel_size}"
    checkpoint = Plan(key_dir, stem, rank, key)
    usable = checkpoint.usable()
    agreed = _all_ranks(usable, key)
    if usable and not agreed:
        logger.warning("Rank checkpoint: another rank cannot use the cache; loading normally")
    if not agreed:
        return None
    checkpoint.choose()
    return checkpoint


@dataclass
class Plan:
    key_dir: Path
    stem: str
    rank: int
    key: str
    expect_hit: bool = False
    set_id: str | None = None

    @property
    def prefix(self) -> str:
        return f"{self.stem}-rank{self.rank}-"

    @property
    def path(self) -> Path:
        suffix = f"-{self.set_id}" if self.set_id else ""
        return self.key_dir / f"{self.prefix}{self.key}{suffix}.safetensors"

    def sets(self) -> list[str | None]:
        """This rank's sets of this key, newest first; None is a file named before sets."""
        if not self.key_dir.is_dir():
            return []
        pattern = re.compile(rf"^{re.escape(self.prefix + self.key)}(?:-([0-9a-f]{{{SET_DIGITS}}}))?\.safetensors$")
        found = []
        for entry in os.scandir(self.key_dir):
            match = pattern.match(entry.name)
            if match:
                found.append((entry.stat(follow_symlinks=False).st_mtime, match.group(1)))
        return [set_id for _, set_id in sorted(found, key=lambda item: item[0], reverse=True)]

    def choose(self) -> bool:
        """Selects the newest set valid on every rank, in rank 0's order; False (and no set) when none is."""
        for set_id in _from_rank_zero(self.sets()):
            self.set_id = set_id
            if _all_ranks(self.metadata_valid(), f"{self.key}-{set_id}"):
                self.expect_hit = True
                return True
        self.set_id = None
        self.expect_hit = False
        return False

    @property
    def verified(self) -> Path:
        return self.path.with_name(self.path.name + ".verified")

    def refused(self, rank: int) -> Path:
        return self.key_dir / f"{self.stem}-rank{rank}-{self.key}.refused"

    def usable(self) -> bool:
        if not ROOT.is_dir():
            logger.warning("Rank checkpoint: %s is not mounted; this start pays the full load", ROOT)
            return False
        if (ROOT / DISABLED).exists():
            logger.warning(
                "RANK CHECKPOINT DISABLED by %s: an incident brake. Every start pays the full load "
                "until it is removed.", ROOT / DISABLED)
            return False
        if self.key_dir.is_dir():
            refused = [entry.name for entry in os.scandir(self.key_dir) if REFUSED_NAME.match(entry.name)
                       and entry.name.startswith(self.stem + "-rank") and entry.name.endswith(f"-{self.key}.refused")]
            if refused:
                logger.warning("Rank checkpoint REFUSED for this model and key (%s); loading normally. "
                               "Delete the .refused file to retry after a fix.", self.key_dir / refused[0])
                return False
        try:
            self.key_dir.mkdir(exist_ok=True)
        except OSError as error:
            logger.warning("Rank checkpoint: cannot create %s (%s); loading normally", self.key_dir, error)
            return False
        return True

    def metadata_valid(self) -> bool:
        metadata = _metadata(self.path)
        if metadata is None:
            return False
        stale = _stale(metadata)
        if stale:
            logger.info("Rank checkpoint %s predates a change to %s", self.path, stale[0])
            return False
        return True

    def load(self, model: nn.Module, init: Recording, load_weights: Callable[[], None]) -> None:
        state = _unique_state(model)
        schema = _schema_hash(state)
        if self.expect_hit:
            metadata = _metadata(self.path) or {}
            if _all_ranks(metadata.get("schema") == schema):
                samples = json.loads(metadata["samples"]) if "samples" in metadata else None
                self._restore(model, state, json.loads(metadata["fingerprint"]), samples)
                return
            logger.warning("Rank checkpoint %s has another parameter schema; loading normally and building a "
                           "set beside it", self.path)
            self.expect_hit, self.set_id = False, None
        logger.info("Rank checkpoint %s is missing or stale on some rank; loading normally and building it",
                    self.path)
        with recording(True) as during:
            load_weights()
        try:
            self._build(model, state, schema, Recording(
                init.files | during.files, init.env | during.env,
                during.code | {code for code in init.code if _weight_code(code.co_qualname)}))
        except OSError as error:
            logger.warning("Rank checkpoint %s not saved: %s", self.path, error)

    def _restore(self, model: nn.Module, state: dict[str, torch.Tensor], expected: dict[str, str],
                 samples: dict[str, int] | None = None) -> None:
        start = time.perf_counter()
        with _locked(self.key_dir, fcntl.LOCK_SH) as held:
            if not held:
                raise RuntimeError(f"rank checkpoint lock on {self.key_dir} not acquired in time")
            extras = _read(self.path, state)
        if extras:
            model.restore_rank_checkpoint_extras(extras)
        logger.info("Loaded weights from the rank checkpoint %s in %.1f s; peak host RSS %.1f GiB",
                    self.path, time.perf_counter() - start, _peak_rss_gib())
        identity = _file_identity(self.path)
        already = _marker(self.verified).get("file") == identity
        differing: list[str] = []
        if samples is None:
            logger.info("Rank checkpoint %s predates sample hashes; the values read are not checked", self.path)
        else:
            landed = _sample_digests(state)
            differing = sorted(f"sample:{name}" for name, digest in samples.items() if landed.get(name) != digest)
        if not already and not differing:
            actual = _fingerprint(model)
            differing = sorted(name for name in expected if expected[name] != actual.get(name))
        if differing:
            _write_json(self.refused(self.rank), {
                "model_class": type(model).__name__, "rank": self.rank, "key": self.key,
                "members_differing": len(differing), "first_differing": differing[:50],
                "refused_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        if _all_ranks(not differing):
            if not already:
                _write_json(self.verified, {"file": identity, "members": len(expected)})
                logger.info("Rank checkpoint %s VERIFIED: the fingerprint of %d module members matches the build",
                            self.path, len(expected))
            return
        self._delete_own()
        logger.error("RANK CHECKPOINT REFUSED for %s: the state read back differs from the build in %d "
                     "module members (first: %s). The rank files are deleted and this model and key load normally "
                     "from now on; failing this start.", type(model).__name__, len(differing), differing[:5])
        raise RuntimeError("rank checkpoint refused; restart to load normally")

    def _build(self, model: nn.Module, state: dict[str, torch.Tensor], schema: str, record: Recording) -> None:
        start = time.perf_counter()
        extras = model.rank_checkpoint_extras() if hasattr(model, "rank_checkpoint_extras") else {}
        entries = {**state, **{EXTRA_PREFIX + name: tensor for name, tensor in extras.items()}}
        size = sum(tensor.numel() * tensor.element_size() for tensor in entries.values())
        metadata = {
            "schema": schema,
            "code": json.dumps(_code_digests(record.code), sort_keys=True),
            "code_scope": CODE_SCOPE,
            "env": json.dumps({name: _env_digest(name) for name in sorted(record.env) if weight_env(name)},
                              sort_keys=True),
        }
        self.set_id = _from_rank_zero(hashlib.sha256(
            json.dumps([metadata["code"], metadata["env"], schema]).encode()).hexdigest()[:SET_DIGITS])
        with _locked(self.key_dir, fcntl.LOCK_EX) as held:
            if held:
                self._delete_own()
                _evict(self.key_dir, self.prefix, self.key, self.set_id)
        _, world = _rank_and_world()
        free = shutil.disk_usage(self.key_dir).free
        fits = free >= size * world * DISK_HEADROOM
        if not _all_ranks(fits):
            logger.warning("Rank checkpoint not saved: %d ranks need %.1f GiB with 10%% headroom and %s has "
                           "%.1f GiB free", world, size * world * DISK_HEADROOM / 2**30, self.key_dir, free / 2**30)
            return
        metadata["fingerprint"] = json.dumps(_fingerprint(model), sort_keys=True)
        metadata["samples"] = json.dumps(_sample_digests(state), sort_keys=True)
        _write(self.path, entries, metadata)
        logger.info("Saved the rank checkpoint %s (%.1f GiB) in %.1f s", self.path, size / 2**30,
                    time.perf_counter() - start)

    def _delete_own(self) -> None:
        for path in (self.path, self.verified):
            safe_unlink(path)


def log_fingerprint(model: nn.Module) -> None:
    """With VLLM_WEIGHT_FINGERPRINT set, logs one checksum over every parameter, buffer and tensor
    attribute of the processed model, so two starts can be compared bit for bit."""
    if not os.environ.get(ENV_FINGERPRINT):
        return
    total, count = 0, 0
    seen: set[int] = set()
    for _, module in sorted(model.named_modules(), key=lambda item: item[0]):
        tensors = list(module._parameters.items()) + list(module._buffers.items())
        tensors += [(name, value) for name, value in vars(module).items() if isinstance(value, torch.Tensor)]
        for _, tensor in sorted(tensors, key=lambda item: item[0]):
            if tensor is None or tensor.data_ptr() in seen or tensor.numel() == 0:
                continue
            seen.add(tensor.data_ptr())
            total = (total * 1000003 + _checksum(tensor)) % (1 << 61)
            count += 1
    rank, _ = _rank_and_world()
    torch.cuda.empty_cache()
    logger.info("Weight fingerprint rank %d: %d tensors, %d", rank, count, total)


def _rank_and_world() -> tuple[int, int]:
    if dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _from_rank_zero(value):
    """Rank 0's `value` on every rank (as is without distributed init)."""
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return value
    from vllm.distributed.parallel_state import get_world_group

    box = [value]
    dist.broadcast_object_list(box, src=0, group=get_world_group().cpu_group)
    return box[0]


def _all_ranks(flag: bool, key: str | None = None) -> bool:
    """True when every rank's flag is true and, given a key, every rank computed the same key."""
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return flag
    from vllm.distributed.parallel_state import get_world_group

    group = get_world_group().cpu_group
    digest = int(hashlib.sha256((key or "").encode()).hexdigest()[:15], 16)
    low = torch.tensor([1 if flag else 0, digest], dtype=torch.int64)
    high = torch.tensor([digest], dtype=torch.int64)
    dist.all_reduce(low, op=dist.ReduceOp.MIN, group=group)
    dist.all_reduce(high, op=dist.ReduceOp.MAX, group=group)
    if int(low[1]) != int(high[0]):
        logger.warning("Rank checkpoint: ranks computed different keys; loading normally")
        return False
    return bool(low[0])


def _static_key(model_class: str, vllm_config, model_config, loader) -> str:
    model_dir = Path(model_config.model)
    shards = []
    for shard in sorted(model_dir.glob("*.safetensors")):
        info = shard.stat()
        with open(shard, "rb") as f:
            header_length = struct.unpack("<Q", f.read(8))[0]
            header = hashlib.sha256(f.read(header_length)).hexdigest()
        shards.append([shard.name, info.st_size, info.st_ino, info.st_ctime_ns, header])
    small_files = {name: _file_digest(model_dir / name)
                   for name in ("config.json", "model.safetensors.index.json") if (model_dir / name).exists()}
    key = {
        "format": FORMAT_VERSION, "model": str(model_dir.resolve()), "class": model_class, "shards": shards,
        "files": small_files, "loader": type(loader).__name__,
        "load_format": str(vllm_config.load_config.load_format),
        "model_config": canonical(model_config), "load_config": canonical(vllm_config.load_config),
        "parallel_config": canonical(vllm_config.parallel_config),
        "cache_dtype": str(vllm_config.cache_config.cache_dtype),
        "device": str(vllm_config.device_config.device_type), "packages": _package_versions(),
    }
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:20]


def canonical(value, depth: int = 0):
    """A JSON value of a configuration that is equal across processes for equal configurations:
    dataclass and object fields by name minus `RUNTIME_FIELDS`, unordered containers sorted, and
    objects past `CONFIG_DEPTH` or without fields by type name."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Enum):
        return f"{type(value).__name__}.{value.name}"
    if isinstance(value, (torch.dtype, torch.device, Path)):
        return str(value)
    if depth >= CONFIG_DEPTH:
        return type(value).__name__
    if isinstance(value, dict):
        return {str(key): canonical(item, depth + 1) for key, item in sorted(value.items(), key=lambda kv: str(kv[0]))
                if not RUNTIME_FIELDS.search(str(key))}
    if isinstance(value, (list, tuple)):
        return [canonical(item, depth + 1) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(json.dumps(canonical(item, depth + 1), sort_keys=True) for item in value)
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return canonical(value.to_dict(), depth + 1)
    if is_dataclass(value):
        return canonical({item.name: getattr(value, item.name, None) for item in fields(value)}, depth)
    if callable(value):
        return getattr(value, "__qualname__", type(value).__name__)
    if hasattr(value, "__dict__"):
        return canonical({name: item for name, item in vars(value).items() if not name.startswith("_")}, depth)
    return type(value).__name__


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": sys.version.split()[0]}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _file_digest(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _code_digests(codes: set[types.CodeType]) -> dict[str, str]:
    """A digest per function that ran, keyed `<file>::<qualified name>`: of its bytecode and the plain module
    constants it names, without line numbers, so edits elsewhere in its file leave it valid; or of its whole
    file (`file:` digests) when the name cannot be looked up again."""
    digests = {}
    for code in codes:
        path = code.co_filename
        if code.co_qualname == "<module>" or not path.startswith(VLLM_TREE) or path in UNCHECKED_SOURCES \
                or not os.path.isfile(path):
            continue
        key = f"{path}::{code.co_qualname}"
        module = _module_of(path)
        current = _lookup(module, code.co_qualname) if module is not None else None
        nested = module is not None and current is None and "<locals>" in code.co_qualname.split(".")
        digests[key] = (_code_digest(code, vars(module), CODE_SCOPE) if current is code or nested
                        else "file:" + _file_digest(path))
    return digests


def _weight_code(qualname: str) -> bool:
    """Whether an init-time function can decide what the saved bytes are, by its qualified name."""
    return any(WEIGHT_CODE.search(part) for part in qualname.split(".") if not part.startswith("<"))


def _keyed(key: str, scope: str | None) -> bool:
    """Whether a recorded function is compared: all of a narrowed file's records; of a file that recorded
    all of init and every source root, those in the vLLM tree that are not an `__init__` body (or code nested
    in one) unless they match `WEIGHT_CODE`. Standard library and site-packages functions are never compared:
    their module globals change per process (`logging._startTime`), and `PACKAGES` versions are in the name."""
    path, qualname = key.split("::", 1)
    if not path.startswith(VLLM_TREE):
        return False
    if scope == CODE_SCOPE:
        return True
    return _weight_code(qualname) or "__init__" not in qualname.split(".")


def _stale(metadata: dict[str, str]) -> list[str]:
    """Why a file cannot be read by this build: its recorded functions or files whose code changed, then the
    settings and model paths that read differently now. `Plan.metadata_valid` and the CPU dry run both use it."""
    changed = _stale_code(metadata)
    for name, digest in json.loads(metadata.get("env", "{}")).items():
        if weight_env(name) and _env_digest(name) != digest:
            changed.append(f"setting {name}")
    return changed


def _stale_code(metadata: dict[str, str]) -> list[str]:
    """The recorded functions or files (file-level metadata) whose code changed since the build."""
    if "code" in metadata:
        scope = metadata.get("code_scope")
        recorded = json.loads(metadata["code"])
        return sorted(key for key, digest in recorded.items()
                      if _keyed(key, scope) and not _covered_by_enclosing(key, digest, recorded)
                      and not _code_matches(key, digest, scope))
    return sorted(source for source, digest in json.loads(metadata["files"]).items()
                  if source not in UNCHECKED_SOURCES
                  and (not os.path.isfile(source) or _file_digest(source) != digest))


def _covered_by_enclosing(key: str, digest: str, recorded: dict[str, str]) -> bool:
    """A whole-file record of nested code (`f.<locals>.<genexpr>`, written before nested code had its own
    digest) is checked through its enclosing function's record, whose bytecode digest contains it."""
    path, qualname = key.split("::", 1)
    if not digest.startswith("file:") or ".<locals>." not in qualname:
        return False
    enclosing = f"{path}::{qualname.split('.<locals>.', 1)[0]}"
    return enclosing in recorded and not recorded[enclosing].startswith("file:")


def _code_matches(key: str, recorded: str, scope: str | None) -> bool:
    """Whether a recorded function still has its recorded digest. A file built before `CODE_SCOPE` hashed
    every plain global, and a singleton that is None before distributed init (`_current_vllm_config`) was an
    object at build, while another (`_current_prefix`) was None then too: such a record matches when some
    subset of the globals that are None now, at most `NONE_SUBSET_NAMES` of them, was left out."""
    path, qualname = key.split("::", 1)
    if path in UNCHECKED_SOURCES:
        return True
    if not os.path.isfile(path):
        return False
    if recorded.startswith("file:"):
        return "file:" + _file_digest(path) == recorded
    candidates = _current_codes(path, qualname)
    if not candidates:
        return False
    if any(_code_digest(code, module_globals, scope) == recorded for code, module_globals in candidates):
        return True
    if scope == CODE_SCOPE:
        return False
    code, module_globals = candidates[0]
    unset = [name for name in sorted(_names(code)) if name in module_globals and module_globals[name] is None]
    if len(unset) <= NONE_SUBSET_NAMES:
        for size in range(1, len(unset) + 1):
            for dropped in itertools.combinations(unset, size):
                kept = {name: value for name, value in module_globals.items() if name not in dropped}
                if _code_digest(code, kept, scope) == recorded:
                    return True
    return bool(_per_process_globals(code, module_globals))


def _per_process_globals(code: types.CodeType, module_globals: dict) -> list[str]:
    """The lower-case plain globals a function names (`_init_trace`, a traceback of where the platform was
    first resolved): a file built before `CODE_SCOPE` hashed their build-time values, which no later process
    can reproduce, so such a record is accepted unverified rather than missing on every start."""
    return [name for name in sorted(_names(code)) if name in module_globals and module_globals[name] is not None
            and _plain(module_globals[name]) and not _constant_name(name) and not name.startswith("__")]


def _current_code(path: str, qualname: str) -> tuple[types.CodeType | None, dict]:
    candidates = _current_codes(path, qualname)
    return candidates[0] if candidates else (None, {})


def _current_codes(path: str, qualname: str) -> list[tuple[types.CodeType, dict]]:
    """The function as the running process has it; or, for nested code (`<locals>`) that cannot be looked up
    by name, every code object of that qualified name in its compiled source; or, when its module cannot be
    imported here (a CPU-only check of a module that queries the GPU on import), the same from its source
    with the module-level literal assignments as its globals."""
    module = _module_of(path)
    code = _lookup(module, qualname) if module is not None else None
    if code is not None:
        return [(code, vars(module))]
    try:
        source = Path(path).read_text()
        compiled = compile(source, path, "exec", dont_inherit=True)
    except (OSError, SyntaxError, ValueError):
        return []
    module_globals = vars(module) if module is not None else _literal_globals(source)
    return [(found, module_globals) for found in _find_codes(compiled, qualname)]


def _find_codes(code: types.CodeType, qualname: str) -> list[types.CodeType]:
    found = []
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            if const.co_qualname == qualname:
                found.append(const)
            found.extend(_find_codes(const, qualname))
    return found


def _literal_globals(source: str) -> dict:
    values: dict = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                try:
                    values[target.id] = ast.literal_eval(value)
                except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                    values.pop(target.id, None)
    return values


def _current_code_digest(key: str, recorded: str, scope: str | None = None) -> str | None:
    path, qualname = key.split("::", 1)
    if path in UNCHECKED_SOURCES:
        return recorded
    if not os.path.isfile(path):
        return None
    if recorded.startswith("file:"):
        return "file:" + _file_digest(path)
    code, module_globals = _current_code(path, qualname)
    return _code_digest(code, module_globals, scope) if code is not None else None


def _module_of(path: str) -> types.ModuleType | None:
    real = os.path.realpath(path)
    module = _MODULE_FILES.get(real)
    if module is None or sys.modules.get(module.__name__) is not module:
        _MODULE_FILES.clear()
        for loaded in list(sys.modules.values()):
            file = getattr(loaded, "__file__", None)
            if file:
                _MODULE_FILES[os.path.realpath(file)] = loaded
        module = _MODULE_FILES.get(real)
    if module is not None:
        return module
    if real in _UNIMPORTABLE:
        return None
    for root in sorted(SOURCE_ROOTS, key=len, reverse=True):
        base = os.path.dirname(root) if root == SOURCE_ROOTS[0] or os.path.basename(root) == "vllm" else root
        if real.startswith(os.path.realpath(base) + os.sep):
            name = os.path.relpath(real, os.path.realpath(base))[:-3].replace(os.sep, ".").removesuffix(".__init__")
            try:
                return importlib.import_module(name)
            except Exception:
                _UNIMPORTABLE.add(real)
                return None
    return None


def _lookup(module: types.ModuleType, qualname: str) -> types.CodeType | None:
    target: object = module
    for part in qualname.split("."):
        if part.startswith("<"):
            return None
        target = vars(target).get(part) if hasattr(target, "__dict__") else None
        if target is None:
            return None
    for attribute in ("fget", "__func__", "__wrapped__"):
        target = getattr(target, attribute, target)
    code = getattr(target, "__code__", None)
    return code if isinstance(code, types.CodeType) and code.co_qualname == qualname else None


def _normalized(code: types.CodeType) -> types.CodeType:
    consts = tuple(_normalized(c) if isinstance(c, types.CodeType) else c for c in code.co_consts)
    return code.replace(co_filename="", co_firstlineno=1, co_linetable=b"", co_consts=consts)


def _names(code: types.CodeType) -> set[str]:
    names = set(code.co_names)
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            names |= _names(const)
    return names


def _plain(value) -> bool:
    if isinstance(value, (bool, int, float, str, bytes)) or value is None:
        return True
    return isinstance(value, (tuple, frozenset)) and all(_plain(item) for item in value)


def _code_digest(code: types.CodeType, module_globals: dict, scope: str | None = None) -> str:
    """Bytecode without line numbers, plus the plain module globals it names. In `CODE_SCOPE` files only
    constants: UPPER_CASE names whose value is plain and not None, since a lower-case global can change per
    process and an unset singleton (`_TP`) is None before distributed init but an object at load time. Files
    built before that named every plain global and are compared the way they were built (`_code_matches`)."""
    digest = hashlib.sha256(marshal.dumps(_normalized(code)))
    for name in sorted(_names(code)):
        if scope == CODE_SCOPE and not _constant_name(name):
            continue
        value = module_globals.get(name)
        if scope == CODE_SCOPE and value is None:
            continue
        if name in module_globals and _plain(value):
            digest.update(f"{name}={value!r}".encode())
    return digest.hexdigest()[:16]


def _constant_name(name: str) -> bool:
    return name == name.upper() and any(character.isalpha() for character in name)


def _source_digests(files: set[str]) -> dict[str, str]:
    return {path: _file_digest(path) for path in sorted(files)
            if path.startswith(SOURCE_ROOTS) and path not in UNCHECKED_SOURCES and os.path.isfile(path)}


def weight_env(name: str) -> bool:
    """Whether an environment variable read during the build can change the weights: a `VLLM_`
    setting outside `RUNTIME_ENV` and `SERVING_ONLY_SETTINGS`, or any variable naming a path under /models.
    Files that recorded a setting this excludes still match whatever it reads now."""
    if name in SERVING_ONLY_SETTINGS:
        return False
    return (name.startswith("VLLM_") and not RUNTIME_ENV.search(name)) or _models_path(os.environ.get(name)) is not None


def _models_path(value: str | None) -> Path | None:
    if not value or not value.startswith("/"):
        return None
    candidate = Path(value)
    if not candidate.exists():
        return None
    resolved = candidate.resolve()
    inside = ROOT.parent in resolved.parents and ROOT not in (resolved, *resolved.parents)
    return candidate if inside else None


def _env_digest(name: str) -> str | None:
    value = os.environ.get(name)
    if value is None:
        return None
    digest = hashlib.sha256(value.encode())
    path = _models_path(value)
    if path is not None:
        digest.update(_path_tree(path).encode())
    return digest.hexdigest()[:16]


def _path_tree(path: Path) -> str:
    entries = []
    walked = [path] if path.is_file() else sorted(path.rglob("*"))[:PATH_TREE_LIMIT]
    for entry in walked:
        info = entry.stat()
        entries.append([str(entry), info.st_size, info.st_ino, info.st_ctime_ns])
    return json.dumps(entries)


def _metadata(path: Path) -> dict[str, str] | None:
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            header_length = struct.unpack("<Q", f.read(8))[0]
            metadata = json.loads(f.read(header_length)).get("__metadata__", {})
        if metadata.get("format") != str(FORMAT_VERSION):
            return None
        return metadata
    except (OSError, ValueError, struct.error) as error:
        logger.warning("Rank checkpoint %s is unreadable: %s", path, error)
        return None


def _unique_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """state_dict with each storage once, so tensors that share memory are saved and read once."""
    state, seen = {}, set()
    for name, tensor in model.state_dict().items():
        identity = (tensor.data_ptr(), tensor.dtype, tuple(tensor.shape), tensor.stride())
        if identity in seen:
            continue
        seen.add(identity)
        state[name] = tensor
    return state


def _schema_hash(state: dict[str, torch.Tensor]) -> str:
    schema = [[name, list(tensor.shape), str(tensor.dtype)] for name, tensor in state.items()]
    return hashlib.sha256(json.dumps(schema).encode()).hexdigest()


def _fingerprint(model: nn.Module) -> dict[str, str]:
    """A digest per module member (`<module>::<member>`) of the model's whole state: parameters,
    all buffers, plain and tensor attributes and the containers and objects holding them, and which
    tensor each aliases."""
    aliases: dict[tuple, str] = {}
    result = {}
    for module_name, module in model.named_modules():
        members = [("param." + name, value) for name, value in module._parameters.items()]
        members += [("buffer." + name, value) for name, value in module._buffers.items()]
        members += [(name, value) for name, value in vars(module).items() if name not in _MODULE_INTERNALS]
        for name, value in sorted(members, key=lambda item: item[0]):
            digest = _digest(value, f"{module_name}.{name}", aliases, 0, set())
            result[f"{module_name or '<model>'}::{name}"] = hashlib.sha256(digest.encode()).hexdigest()[:16]
    torch.cuda.empty_cache()
    return result


def _digest(value, path: str, aliases: dict[tuple, str], depth: int, visiting: set[int]) -> str:
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return f"tensor{tuple(value.shape)}{value.dtype}"
        identity = (value.data_ptr(), value.dtype, tuple(value.shape), value.stride())
        if identity in aliases:
            return "alias:" + aliases[identity]
        aliases[identity] = path
        return f"tensor{tuple(value.shape)}{value.stride()}{value.dtype}:{_checksum(value)}"
    if isinstance(value, np.ndarray):
        return f"ndarray{value.shape}{value.dtype}:{hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()}"
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return repr(value)
    if isinstance(value, (torch.dtype, torch.device, Enum)):
        return str(value)
    if isinstance(value, nn.Module):
        return "module:" + type(value).__name__
    if type(value).__module__.startswith(OPAQUE_MODULES):
        return type(value).__qualname__
    if depth >= WALK_DEPTH or id(value) in visiting:
        return type(value).__name__
    visiting = visiting | {id(value)}
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_digest(item, f"{path}[{index}]", aliases, depth + 1, visiting)
                              for index, item in enumerate(value)) + "]"
    if isinstance(value, dict):
        items = sorted(value.items(), key=lambda kv: repr(kv[0]))
        return "{" + ",".join(f"{key!r}:" + _digest(item, f"{path}[{key!r}]", aliases, depth + 1, visiting)
                              for key, item in items) + "}"
    if isinstance(value, (set, frozenset)):
        return "{" + ",".join(sorted(_digest(item, path, aliases, depth + 1, visiting) for item in value)) + "}"
    if callable(value) and not hasattr(value, "__dict__"):
        return getattr(value, "__qualname__", type(value).__name__)
    members = sorted(getattr(value, "__dict__", {}).items(), key=lambda item: item[0])
    if members or hasattr(value, "__dict__"):
        return type(value).__name__ + "(" + ",".join(
            f"{name}=" + _digest(item, f"{path}.{name}", aliases, depth + 1, visiting) for name, item in members) + ")"
    return type(value).__name__


def _sample_view(name: str, tensor: torch.Tensor) -> torch.Tensor:
    """The bytes of `tensor` the post-read check hashes: all of them up to `SAMPLE_SMALL_BYTES` (norms, sinks,
    biases, scales), else `SAMPLE_WINDOWS` windows of `SAMPLE_WINDOW_BYTES` at one stride from an offset the
    name sets, so a build and a read pick the same bytes."""
    data = tensor.detach()
    flat = (data if data.is_contiguous() else data.contiguous()).reshape(-1).view(torch.uint8)
    size = flat.numel()
    if size <= SAMPLE_SMALL_BYTES:
        return flat
    offset = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) % SAMPLE_WINDOW_BYTES
    stride = (size - offset) // SAMPLE_WINDOWS
    return flat[offset:offset + SAMPLE_WINDOWS * stride].view(SAMPLE_WINDOWS, stride)[:, :SAMPLE_WINDOW_BYTES]


def _sample_digests(state: dict[str, torch.Tensor]) -> dict[str, int]:
    """A digest of every entry's sample, computed where the entry lives and fetched with one sync per device.

    A read checked only that the file is the one built, not what landed in the parameters: a reader whose copies
    raced model init's writes would pass. This costs ~1 s per rank."""
    sums: dict[torch.device, list[tuple[str, torch.Tensor]]] = {}
    weights: dict[tuple[torch.device, int], torch.Tensor] = {}
    for name, tensor in state.items():
        sample = _sample_view(name, tensor).reshape(-1).to(torch.int64)
        key = (sample.device, sample.numel())
        if key not in weights:
            weights[key] = torch.arange(sample.numel(), device=sample.device, dtype=torch.int64) % 251 + 1
        sums.setdefault(sample.device, []).append((name, (sample * weights[key]).sum()))
    digests = {}
    for entries in sums.values():
        values = torch.stack([value for _, value in entries]).tolist()
        digests.update((name, value % (1 << 61)) for (name, _), value in zip(entries, values))
    return digests


def _checksum(tensor: torch.Tensor) -> int:
    """A position-dependent checksum of the tensor's bytes, computed on the GPU in chunks."""
    data = tensor.detach()
    data = (data if data.is_contiguous() else data.contiguous()).reshape(-1).view(torch.uint8)
    device = data.device if data.device.type != "cpu" or not torch.cuda.is_available() \
        else torch.device("cuda", torch.cuda.current_device())
    weights = torch.arange(min(CHECKSUM_CHUNK, data.numel()), device=device, dtype=torch.int64) % 251 + 1
    total = torch.zeros((), dtype=torch.int64, device=device)
    for index, start in enumerate(range(0, data.numel(), CHECKSUM_CHUNK)):
        chunk = data[start:start + CHECKSUM_CHUNK].to(device).to(torch.int64)
        total += (chunk * weights[:chunk.numel()]).sum() * (index % 65521 + 1)
    return int(total.item()) % (1 << 61)


def _file_identity(path: Path) -> list[int]:
    info = path.stat()
    return [info.st_ino, info.st_size, info.st_mtime_ns]


def _marker(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".tmp-{path.name}-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    with open(temporary, "w") as f:
        json.dump(value, f, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.rename(temporary, path)
    _sync_directory(path.parent)


def _sync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextlib.contextmanager
def _locked(directory: Path, mode: int) -> Iterator[bool]:
    """Holds the key directory's lock (shared to read, exclusive to evict), or yields False after
    `LOCK_DEADLINE_SECONDS`."""
    descriptor = os.open(directory / LOCK, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        deadline = time.monotonic() + LOCK_DEADLINE_SECONDS
        while True:
            try:
                fcntl.flock(descriptor, mode | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > deadline:
                    logger.warning("Rank checkpoint lock on %s not acquired in %d s", directory,
                                   LOCK_DEADLINE_SECONDS)
                    yield False
                    return
                time.sleep(1)
        try:
            yield True
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)


def _evict(directory: Path, prefix: str, key: str, building: str | None = None) -> None:
    """Deletes this rank's files of other keys, this key's oldest sets beyond the `MAX_SETS - 1` newest other
    than `building`, and temporary files older than `STALE_TEMP_SECONDS`."""
    now = time.time()
    own = re.compile(rf"^{re.escape(prefix + key)}(?:-([0-9a-f]{{{SET_DIGITS}}}))?\.safetensors(\.verified)?$")
    sets: dict[str | None, float] = {}
    for entry in os.scandir(directory):
        match = own.match(entry.name)
        if match and match.group(1) != building and not match.group(2):
            sets[match.group(1)] = entry.stat(follow_symlinks=False).st_mtime
    keep = set(sorted(sets, key=lambda set_id: sets[set_id], reverse=True)[:MAX_SETS - 1]) | {building}
    for entry in os.scandir(directory):
        name = entry.name
        match = own.match(name)
        cache = CACHE_NAME.match(name) or VERIFIED_NAME.match(name)
        stale_key = cache and name.startswith(prefix) and not match
        stale_set = match and match.group(1) not in keep
        stale_temp = TEMP_NAME.match(name) and now - entry.stat(follow_symlinks=False).st_mtime > STALE_TEMP_SECONDS
        if stale_key or stale_set or stale_temp:
            safe_unlink(directory / name)
            logger.info("Rank checkpoint evicted %s", directory / name)


def _write(path: Path, state: dict[str, torch.Tensor], metadata: dict[str, str]) -> None:
    """Writes the file under a temporary name (a crash's leftover is removed by the stale-temporary
    sweep) and renames it, syncing and dropping each gigabyte from the page cache as it goes, so the
    host does not fill with dirty pages."""
    header: dict[str, object] = {"__metadata__": {"format": str(FORMAT_VERSION), **metadata}}
    offset = 0
    for name, tensor in state.items():
        size = tensor.numel() * tensor.element_size()
        header[name] = {"dtype": SAFETENSORS_DTYPES[tensor.dtype], "shape": list(tensor.shape),
                        "data_offsets": [offset, offset + size]}
        offset += size
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    temporary = path.with_name(f".tmp-{path.name}-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        written = synced = 0

        def emit(data) -> None:
            nonlocal written, synced
            view = memoryview(data)
            while view:
                count = os.write(descriptor, view)
                view = view[count:]
                written += count
            if written - synced >= SYNC_BYTES:
                os.fdatasync(descriptor)
                os.posix_fadvise(descriptor, synced, written - synced, os.POSIX_FADV_DONTNEED)
                synced = written

        emit(struct.pack("<Q", len(encoded)) + encoded)
        staging = torch.empty(STAGING_BYTES, dtype=torch.uint8, pin_memory=torch.cuda.is_available())
        buffer = staging.numpy()
        for tensor in state.values():
            source = tensor.detach()
            source = (source if source.is_contiguous() else source.contiguous()).reshape(-1).view(torch.uint8)
            for begin in range(0, source.numel(), STAGING_BYTES):
                size = min(STAGING_BYTES, source.numel() - begin)
                staging[:size].copy_(source[begin:begin + size])
                emit(buffer[:size])
        os.fsync(descriptor)
        os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
        os.rename(temporary, path)
    except BaseException:
        safe_unlink(temporary)
        raise
    finally:
        os.close(descriptor)
    _sync_directory(path.parent)


def _read(path: Path, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Copies every entry into its parameter and returns the model's extras as CPU tensors.

    A reader thread fills two pinned staging buffers in turn with runs of the file of up to
    `STAGING_BYTES` (neighbouring entries share one read) while this thread copies the previous run
    into the parameters on a side stream, so the disk and the host-to-device copies overlap. Runs are
    read with O_DIRECT in `DIRECT_ALIGN`-aligned spans, past the page cache: a start reads four ranks'
    files beside 32 GiB of pinned Engram tables, and buffered reads under that memory pressure took
    145-153 s for what O_DIRECT reads in ~25 s (4.4 GB/s over four files; buffered 3.7 GB/s on an idle
    cache). A file system that refuses O_DIRECT is read buffered."""
    descriptor = os.open(path, os.O_RDONLY)
    try:
        header_length = struct.unpack("<Q", os.pread(descriptor, 8, 0))[0]
        header = json.loads(os.pread(descriptor, header_length, 8))
        base = 8 + header_length
        pieces = []
        for name, tensor in state.items():
            begin, end = header[name]["data_offsets"]
            if not tensor.is_contiguous() or end - begin != tensor.numel() * tensor.element_size():
                raise ValueError(f"rank checkpoint entry {name} does not fit its parameter")
            destination = tensor.reshape(-1).view(torch.uint8)
            for offset in range(0, end - begin, STAGING_BYTES):
                size = min(STAGING_BYTES, end - begin - offset)
                pieces.append((base + begin + offset, size, destination[offset:offset + size]))
        _stream_runs(path, descriptor, _runs(pieces))
        extras = {}
        for name, entry in header.items():
            if name.startswith(EXTRA_PREFIX):
                begin, end = entry["data_offsets"]
                data = bytearray(os.pread(descriptor, end - begin, base + begin))
                dtype = TORCH_DTYPES[entry["dtype"]]
                extras[name[len(EXTRA_PREFIX):]] = torch.frombuffer(data, dtype=dtype).reshape(entry["shape"]).clone()
        return extras
    finally:
        os.close(descriptor)


def _runs(pieces: list[tuple[int, int, torch.Tensor]]) -> list[tuple[int, int, list[tuple[int, int, torch.Tensor]]]]:
    """Pieces `(file position, size, destination)` grouped into contiguous file runs of at most
    `STAGING_BYTES`: `(position, length, [(offset in the run, size, destination)])`."""
    runs: list[tuple[int, int, list[tuple[int, int, torch.Tensor]]]] = []
    for position, size, destination in sorted(pieces, key=lambda piece: piece[0]):
        if runs and runs[-1][0] + runs[-1][1] == position and runs[-1][1] + size <= STAGING_BYTES:
            start, length, parts = runs[-1]
            parts.append((length, size, destination))
            runs[-1] = (start, length + size, parts)
        else:
            runs.append((position, size, [(0, size, destination)]))
    return runs


def _stream_runs(path: Path, descriptor: int,
                 runs: list[tuple[int, int, list[tuple[int, int, torch.Tensor]]]]) -> None:
    """Reads `runs` on a thread into two staging buffers and copies each into its destinations here.

    The copies run on the current stream, behind model init's queued writes to these same parameters (norm
    weights set to one, sinks to -inf), and take no stream of their own: a stream taken from the pool here
    shifts every later one, the prefill DBO communication stream among them, to the next stream of the pool
    and its hardware queue. The staging leaves the pinned-host cache when the read ends."""
    pinned = torch.cuda.is_available()
    staging = [_aligned_staging(pinned) for _ in range(2)]
    views = [memoryview(buffer.numpy()) for buffer in staging]
    direct = _open_direct(path)
    free: queue.Queue = queue.Queue()
    filled: queue.Queue = queue.Queue()
    for slot in range(len(staging)):
        free.put((slot, None))
    stop = threading.Event()
    failure: list[BaseException] = []

    def reader() -> None:
        nonlocal direct
        try:
            for index, (position, length, _) in enumerate(runs):
                slot, copied = free.get()
                if stop.is_set():
                    return
                if copied is not None:
                    copied.synchronize()
                shift = position % DIRECT_ALIGN if direct is not None else 0
                span = -(-(shift + length) // DIRECT_ALIGN) * DIRECT_ALIGN if direct is not None else length
                try:
                    got = os.preadv(direct if direct is not None else descriptor, [views[slot][:span]],
                                    position - shift)
                except OSError:
                    if direct is None:
                        raise
                    os.close(direct)
                    direct, shift = None, 0
                    got = os.preadv(descriptor, [views[slot][:length]], position)
                if got < shift + length:
                    raise OSError(f"short read of {length} bytes at {position}")
                filled.put((index, slot, shift))
        except BaseException as error:
            failure.append(error)
        finally:
            filled.put(None)

    thread = threading.Thread(target=reader, name="rank-checkpoint-reader", daemon=True)
    thread.start()
    try:
        while (item := filled.get()) is not None:
            index, slot, shift = item
            _, _, parts = runs[index]
            for start, size, destination in parts:
                destination.copy_(staging[slot][shift + start:shift + start + size], non_blocking=pinned)
            copied = None
            if pinned:
                copied = torch.cuda.Event()
                copied.record()
            free.put((slot, copied))
    finally:
        stop.set()
        for slot in range(len(staging)):
            free.put((slot, None))
        thread.join()
        if direct is not None:
            os.close(direct)
        del views
        if pinned:
            torch.cuda.current_stream().synchronize()
            del staging
            torch._C._host_emptyCache()
    if failure:
        raise failure[0]


def _aligned_staging(pinned: bool) -> torch.Tensor:
    """`STAGING_BYTES` plus two alignment blocks of staging, starting at a `DIRECT_ALIGN` boundary."""
    raw = torch.empty(STAGING_BYTES + 3 * DIRECT_ALIGN, dtype=torch.uint8, pin_memory=pinned)
    skip = -raw.data_ptr() % DIRECT_ALIGN
    return raw[skip:skip + STAGING_BYTES + 2 * DIRECT_ALIGN]


def _open_direct(path: Path) -> int | None:
    try:
        return os.open(path, os.O_RDONLY | os.O_DIRECT)
    except (OSError, AttributeError):
        return None


def _peak_rss_gib() -> float:
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 2**20
    return 0.0
