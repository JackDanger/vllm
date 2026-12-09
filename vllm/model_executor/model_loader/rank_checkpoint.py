# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-rank cache of a model's parameters as `load_weights` leaves them.

Loading a checkpoint whose MoE experts are stored one tensor per expert and projection is bound by
the loader's per-tensor Python work (tens of thousands of small TP-sliced copies), not by the disk.
With `VLLM_RANK_CHECKPOINT_DIR` set and the model's class named in `VLLM_RANK_CHECKPOINT_MODELS`, each rank
saves its parameters and persistent buffers after `load_weights` (before
`process_weights_after_loading`, which still runs on every start) to one safetensors file, and
later starts read that file instead.

A file is used only if all of this matches; anything else rebuilds it:
- its name: `FORMAT_VERSION` (raise it whenever the writer's layout changes), the model class, TP
  size, rank and a key over the model directory (config, index, each
  shard's size, inode, ctime and header), the dtype, the quantization config and the torch version;
- its metadata: the parameter schema (names, shapes, dtypes) the model has at init, and the content
  hash of every source file under vllm/ that ran during the `load_weights` that built it.
State that `load_weights` sets outside parameters and persistent buffers is the model's to declare:
`rank_checkpoint_extras()` returns it as tensors, saved beside the parameters, and
`restore_rank_checkpoint_extras(extras)` applies it on a hit. A fingerprint of the processed model
(`VLLM_WEIGHT_FINGERPRINT`) compared between a building and a loading start shows nothing was missed.
Every rank must have a valid file for any rank to use its own, so the ranks never diverge. Files
are written to a unique temporary name, synced and renamed, and older keys of the same rank are
removed after a successful save. Reads go through one pinned staging buffer per rank and drop each
chunk from the page cache once copied, because four ranks' files do not fit in host memory beside the
pinned Engram tables.
"""

import hashlib
import json
import os
import struct
import sys
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

from vllm.logger import init_logger

logger = init_logger(__name__)

FORMAT_VERSION = 2
EXTRA_PREFIX = "__extra__."
ENV_DIR = "VLLM_RANK_CHECKPOINT_DIR"
ENV_MODELS = "VLLM_RANK_CHECKPOINT_MODELS"
ENV_FINGERPRINT = "VLLM_WEIGHT_FINGERPRINT"
STALE_TEMP_SECONDS = 4 * 3600
FINGERPRINT_CHUNK = 1 << 23
STAGING_BYTES = 256 << 20
VLLM_ROOT = str(Path(__file__).resolve().parents[2])
SAFETENSORS_DTYPES = {
    torch.float64: "F64", torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16",
    torch.int64: "I64", torch.int32: "I32", torch.int16: "I16", torch.int8: "I8",
    torch.uint8: "U8", torch.bool: "BOOL",
}
TORCH_DTYPES = {name: dtype for dtype, name in SAFETENSORS_DTYPES.items()}


def applies(model: nn.Module) -> bool:
    names = {name.strip() for name in os.environ.get(ENV_MODELS, "").split(",") if name.strip()}
    return bool(os.environ.get(ENV_DIR)) and type(model).__name__ in names


def load_or_build(model: nn.Module, model_config, load_weights: Callable[[], None]) -> None:
    directory = Path(os.environ[ENV_DIR])
    directory.mkdir(parents=True, exist_ok=True)
    rank, world = _rank_and_world()
    prefix = f"{type(model).__name__}-tp{world}-rank{rank}-"
    path = directory / f"{prefix}{_static_key(model, model_config)}.safetensors"
    state = _unique_state(model)
    schema = _schema_hash(state)
    valid = _valid(path, schema)
    if _all_ranks(valid):
        start = time.perf_counter()
        extras = _load(path, state)
        if extras:
            model.restore_rank_checkpoint_extras(extras)
        logger.info("Loaded weights from the per-rank cache %s in %.1f s; peak host RSS %.1f GiB",
                    path, time.perf_counter() - start, _peak_rss_gib())
        return
    logger.info("Per-rank weight cache %s is missing or stale on some rank; loading normally and rebuilding it",
                path)
    files = _traced(load_weights)
    start = time.perf_counter()
    extras = model.rank_checkpoint_extras() if hasattr(model, "rank_checkpoint_extras") else {}
    entries = {**state, **{EXTRA_PREFIX + name: tensor for name, tensor in extras.items()}}
    _save(path, entries, {"schema": schema, "files": json.dumps(_file_hashes(files), sort_keys=True)})
    _evict(directory, prefix, path)
    logger.info("Saved the per-rank weight cache %s in %.1f s", path, time.perf_counter() - start)


def log_fingerprint(model: nn.Module) -> None:
    """Logs one checksum over every parameter, buffer and tensor attribute of the processed model, so
    two starts can be compared bit for bit."""
    if not os.environ.get(ENV_FINGERPRINT):
        return
    total, count = 0, 0
    seen: set[int] = set()
    for module_name, module in sorted(model.named_modules(), key=lambda item: item[0]):
        tensors = list(module._parameters.items()) + list(module._buffers.items())
        tensors += [(name, value) for name, value in vars(module).items() if isinstance(value, torch.Tensor)]
        for name, tensor in sorted(tensors, key=lambda item: item[0]):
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


def _all_ranks(valid: bool) -> bool:
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return valid
    from vllm.distributed.parallel_state import get_world_group

    flag = torch.tensor([1 if valid else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=get_world_group().cpu_group)
    return bool(flag.item())


def _static_key(model: nn.Module, model_config) -> str:
    model_dir = Path(model_config.model)
    shards = []
    for shard in sorted(model_dir.glob("*.safetensors")):
        stat = shard.stat()
        with open(shard, "rb") as f:
            header_length = struct.unpack("<Q", f.read(8))[0]
            header = hashlib.sha256(f.read(header_length)).hexdigest()
        shards.append([shard.name, stat.st_size, stat.st_ino, stat.st_ctime_ns, header])
    small_files = {name: hashlib.sha256((model_dir / name).read_bytes()).hexdigest()
                   for name in ("config.json", "model.safetensors.index.json") if (model_dir / name).exists()}
    quantization = getattr(model_config.hf_config, "quantization_config", None)
    key = {
        "format": FORMAT_VERSION, "model": str(model_dir.resolve()), "class": type(model).__name__, "shards": shards,
        "files": small_files, "dtype": str(model_config.dtype), "torch": torch.__version__,
        "quantization": json.dumps(quantization, sort_keys=True, default=str),
    }
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:20]


def _unique_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """state_dict with each storage once, so tensors that share memory are saved and loaded once."""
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


def _file_hashes(files: set[str]) -> dict[str, str]:
    return {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in sorted(files)
            if path.startswith(VLLM_ROOT) and os.path.isfile(path)}


def _valid(path: Path, schema: str) -> bool:
    if not path.exists():
        return False
    try:
        with open(path, "rb") as f:
            header_length = struct.unpack("<Q", f.read(8))[0]
            metadata = json.loads(f.read(header_length)).get("__metadata__", {})
        if metadata.get("schema") != schema:
            logger.info("Per-rank weight cache %s has another parameter schema", path)
            return False
        for source, digest in json.loads(metadata["files"]).items():
            if not os.path.isfile(source) or hashlib.sha256(Path(source).read_bytes()).hexdigest() != digest:
                logger.info("Per-rank weight cache %s predates a change to %s", path, source)
                return False
        return True
    except (OSError, ValueError, KeyError, struct.error) as error:
        logger.warning("Per-rank weight cache %s is unreadable: %s", path, error)
        return False


def _traced(load_weights: Callable[[], None]) -> set[str]:
    files: set[str] = set()

    def profile(frame, event, arg):
        if event == "call":
            files.add(frame.f_code.co_filename)

    sys.setprofile(profile)
    threading.setprofile(profile)
    try:
        load_weights()
    finally:
        sys.setprofile(None)
        threading.setprofile(None)
    return files


def _save(path: Path, state: dict[str, torch.Tensor], metadata: dict[str, str]) -> None:
    header: dict[str, object] = {"__metadata__": metadata}
    offset = 0
    for name, tensor in state.items():
        size = tensor.numel() * tensor.element_size()
        header[name] = {"dtype": SAFETENSORS_DTYPES[tensor.dtype], "shape": list(tensor.shape),
                        "data_offsets": [offset, offset + size]}
        offset += size
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    temporary = path.with_name(f".tmp-{path.name}-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    with open(temporary, "wb") as f:
        f.write(struct.pack("<Q", len(encoded)))
        f.write(encoded)
        for tensor in state.values():
            f.write(tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
        f.flush()
        os.fsync(f.fileno())
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    os.rename(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _load(path: Path, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Copies every entry into its parameter and returns the model's extras as CPU tensors."""
    fd = os.open(path, os.O_RDONLY)
    try:
        header_length = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
        header = json.loads(os.pread(fd, header_length, 8))
        base = 8 + header_length
        staging = torch.empty(STAGING_BYTES, dtype=torch.uint8, pin_memory=True)
        buffer = memoryview(staging.numpy())
        for name, tensor in state.items():
            begin, end = header[name]["data_offsets"]
            if not tensor.is_contiguous() or end - begin != tensor.numel() * tensor.element_size():
                raise ValueError(f"per-rank weight cache entry {name} does not fit its parameter")
            destination = tensor.reshape(-1).view(torch.uint8)
            for offset in range(0, end - begin, STAGING_BYTES):
                size = min(STAGING_BYTES, end - begin - offset)
                position = base + begin + offset
                read = os.preadv(fd, [buffer[:size]], position)
                if read != size:
                    raise OSError(f"short read of {name} from {path}")
                destination[offset:offset + size].copy_(staging[:size])
                os.posix_fadvise(fd, position, size, os.POSIX_FADV_DONTNEED)
        extras = {}
        for name, entry in header.items():
            if name.startswith(EXTRA_PREFIX):
                begin, end = entry["data_offsets"]
                data = bytearray(os.pread(fd, end - begin, base + begin))
                dtype = TORCH_DTYPES[entry["dtype"]]
                extras[name[len(EXTRA_PREFIX):]] = torch.frombuffer(data, dtype=dtype).reshape(entry["shape"]).clone()
        return extras
    finally:
        os.close(fd)


def _peak_rss_gib() -> float:
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 2**20
    return 0.0


def _evict(directory: Path, prefix: str, keep: Path) -> None:
    now = time.time()
    for candidate in directory.iterdir():
        if candidate.name.startswith(prefix) and candidate != keep:
            candidate.unlink(missing_ok=True)
        elif candidate.name.startswith(".tmp-") and now - candidate.stat().st_mtime > STALE_TEMP_SECONDS:
            candidate.unlink(missing_ok=True)


def _checksum(tensor: torch.Tensor) -> int:
    data = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
    total = 0
    for start in range(0, data.numel(), FINGERPRINT_CHUNK):
        chunk = data[start:start + FINGERPRINT_CHUNK].to(torch.int64)
        weights = torch.arange(start, start + chunk.numel(), device=chunk.device, dtype=torch.int64) % 251 + 1
        total = (total + int((chunk * weights).sum().item())) % (1 << 61)
    return total
