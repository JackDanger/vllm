# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flash Engram on gfx906: int4 tables in pinned host memory, one copy per box.

Hash heads are split across tensor-parallel ranks exactly as upstream does;
each rank pins only the rows of its own heads, as packed int4 with per-group
fp16 scale and minimum, and gathers them through UVA. The table comes from the
pre-quantized store the config's `engram_external_tables.manifest` names
(`hy4-engram-int4/v1`), or, when the checkpoint carries the bf16 table, is
quantized on load a chunk at a time.
"""

import json
import os

import torch
from safetensors import safe_open
from torch import nn

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.models.hy_v4_flash.common.engram import head_range
from vllm.models.hy_v4_flash.common.engram_ops import gated_update
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

from .engram_int4 import lookup_norm_int4, quantize_rows_int4
from .microbatch import run_single

logger = init_logger(__name__)

ENGRAM_GROUP = 32
QUANTIZE_CHUNK_ROWS = 1 << 20
READ_BYTES = 256 << 20
STORE_DTYPES = {"U8": torch.uint8, "F16": torch.float16, "F32": torch.float32, "BF16": torch.bfloat16}


def read_rows(path: str, first_row: int, targets: dict[str, torch.Tensor]) -> bool:
    """Reads rows `first_row ..` of each named tensor of a safetensors file straight into its contiguous target,
    a contiguous byte range each, in `READ_BYTES` pieces dropped from the page cache as they land. Returns False,
    having read nothing, when a tensor's dtype or row shape differs from its target's, for the caller's
    converting path. The mmap slices this replaces faulted the store in a page at a time (~10 s of a start).
    """
    with open(path, "rb") as f:
        header_length = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(header_length))
    base = 8 + header_length
    spans = []
    for name, target in targets.items():
        entry = header[name]
        if (STORE_DTYPES.get(entry["dtype"]) != target.dtype or tuple(entry["shape"][1:]) != tuple(target.shape[1:])
                or not target.is_contiguous() or first_row + target.shape[0] > entry["shape"][0]):
            return False
        row_bytes = target[0].numel() * target.element_size()
        spans.append((base + entry["data_offsets"][0] + first_row * row_bytes, target))
    descriptor = os.open(path, os.O_RDONLY)
    try:
        for position, target in spans:
            view = memoryview(target.view(-1).view(torch.uint8).numpy())
            for offset in range(0, len(view), READ_BYTES):
                size = min(READ_BYTES, len(view) - offset)
                if os.preadv(descriptor, [view[offset:offset + size]], position + offset) != size:
                    raise OSError(f"short read of {path} at {position + offset}")
                os.posix_fadvise(descriptor, position + offset, size, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(descriptor)
    return True


class Int4EngramTable(nn.Module):
    def __init__(self, sizes, dim, group=ENGRAM_GROUP):
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.head_start, self.head_end = head_range(
            sizes, self.tp_size, get_tensor_model_parallel_rank()
        )
        self.vocab_start = sum(sizes[: self.head_start])
        self.vocab_end = sum(sizes[: self.head_end])
        self.num_embeddings = sum(sizes)
        self.n_hash_cols = len(sizes)
        self.dim = dim
        self.group = group
        self.fp8 = False
        self.rows = self.vocab_end - self.vocab_start
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.host: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._views: list[torch.Tensor] | None = None

    def allocate(self) -> None:
        groups = self.dim // self.group
        self.host = (
            torch.empty((self.rows, self.dim // 2), dtype=torch.uint8, device="cpu", pin_memory=True),
            torch.empty((self.rows, groups), dtype=torch.float16, device="cpu", pin_memory=True),
            torch.empty((self.rows, groups), dtype=torch.float16, device="cpu", pin_memory=True),
        )
        self._views = None
        logger.info(
            "Flash Engram int4 table: %d rows x %d (heads %d-%d), %.2f GiB pinned",
            self.rows,
            self.dim,
            self.head_start,
            self.head_end,
            sum(t.numel() * t.element_size() for t in self.host) / 2**30,
        )

    def load_bf16(self, value: torch.Tensor) -> None:
        """Quantize this rank's rows of a full `[num_embeddings, dim]` table."""
        if tuple(value.shape) != (self.num_embeddings, self.dim):
            raise ValueError(f"Invalid Engram table: {tuple(value.shape)}")
        if self.host is None:
            self.allocate()
        assert self.host is not None
        packed, scales, mins = self.host
        for begin in range(0, self.rows, QUANTIZE_CHUNK_ROWS):
            end = min(self.rows, begin + QUANTIZE_CHUNK_ROWS)
            rows = value[self.vocab_start + begin : self.vocab_start + end]
            q, s, m = quantize_rows_int4(rows.to(self.device).float(), self.group)
            packed[begin:end].copy_(q)
            scales[begin:end].copy_(s)
            mins[begin:end].copy_(m)
        self._views = None

    def load_store(self, manifest_path: str, checkpoint_layer: int) -> None:
        """Pin this rank's rows from a `hy4-engram-int4/v1` store."""
        manifest = json.load(open(manifest_path))
        if manifest.get("format") != "hy4-engram-int4/v1" or manifest["dim"] != self.dim:
            raise ValueError(f"Unsupported Engram store: {manifest_path}")
        entry = manifest["layers"][str(checkpoint_layer)]
        if entry["rows"] != self.num_embeddings:
            raise ValueError(f"Engram store layer {checkpoint_layer} has {entry['rows']} rows")
        heads = entry["heads"]
        if (heads[self.head_start]["row_start"], heads[self.head_end - 1]["row_end"]) != (
            self.vocab_start,
            self.vocab_end,
        ):
            raise ValueError("Engram store head rows disagree with the config")
        self.group = manifest["group_size"]
        self.allocate()
        assert self.host is not None
        path = os.path.join(os.path.dirname(manifest_path), entry["file"])
        if read_rows(path, self.vocab_start, dict(zip(("packed", "scale", "min"), self.host))):
            self._views = None
            return
        with safe_open(path, "np") as f:
            for name, target in zip(("packed", "scale", "min"), self.host):
                source = f.get_slice(name)
                for begin in range(0, self.rows, QUANTIZE_CHUNK_ROWS * 4):
                    end = min(self.rows, begin + QUANTIZE_CHUNK_ROWS * 4)
                    rows = source[self.vocab_start + begin : self.vocab_start + end]
                    target[begin:end].copy_(torch.from_numpy(rows))
        self._views = None

    def load_dummy(self) -> None:
        if self.host is None:
            self.allocate()
        assert self.host is not None
        packed, scales, mins = self.host
        packed.random_(0, 256)
        scales.fill_(0.002)
        mins.fill_(-0.015)

    def tables(self) -> list[torch.Tensor]:
        if self._views is None:
            assert self.host is not None, "Engram table was never loaded"
            self._views = [get_accelerator_view_from_cpu_tensor(t) for t in self.host]
        return self._views


class Gfx906FlashEngram(nn.Module):
    """Upstream `FlashEngram` with the int4 host table in place of the bf16 one."""

    _PARAMETERS = {
        ("key_projs", "weight"): "proj_weight",
        ("value_proj", "weight"): "proj_weight",
        ("key_projs", "bias"): "proj_bias",
        ("value_proj", "bias"): "proj_bias",
        ("norm_key", "weight"): "key_norm_weight",
        ("norm_query", "weight"): "query_norm_weight",
        ("unified_per_hc_scales", ""): "hc_scale_weight",
        ("lookup_per_head_norms", "weight"): "lookup_norm_weight",
        ("unified_pre_gamma", ""): "unified_pre_gamma",
    }

    def __init__(self, config, layout, layer_id, prefix):
        super().__init__()
        index = layout.layer_ids.index(layer_id)
        sizes = [p for order in layout.primes[index] for p in order]
        self.layer_id = layer_id
        self.multi_head_embedding = Int4EngramTable(sizes, layout.head_dim)
        self.hidden_size, self.hc_mult = config.hidden_size, config.hc_mult
        local = self.multi_head_embedding
        local_heads = local.head_end - local.head_start
        self.total_width = len(sizes) * layout.head_dim
        self.start = local.head_start * layout.head_dim
        self.stop = local.head_end * layout.head_dim
        self.rank = get_tensor_model_parallel_rank()
        shapes = {
            "proj_weight": (self.hc_mult + 1, self.hidden_size, self.stop - self.start),
            "proj_bias": (self.hc_mult + 1, self.hidden_size),
            "lookup_norm_weight": (local_heads, layout.head_dim),
            "key_norm_weight": (self.hc_mult, self.hidden_size),
            "query_norm_weight": (self.hc_mult, self.hidden_size),
            "hc_scale_weight": (self.hc_mult, self.hidden_size),
            "unified_pre_gamma": (self.hidden_size,),
        }
        for name, shape in shapes.items():
            setattr(self, name, nn.Parameter(torch.empty(shape), requires_grad=False))

    def load_weight(self, name: str, value: torch.Tensor):
        """Load one checkpoint tensor; see upstream `FlashEngram.load_weight`."""
        embedding = self.multi_head_embedding
        if name == "multi_head_embedding.embedding.weight":
            embedding.load_bf16(value)
            return name, None
        family, _, leaf = name.partition(".")
        index = None
        if family == "value_proj":
            index = self.hc_mult
        elif family != "unified_pre_gamma":
            number, _, leaf = leaf.partition(".")
            if not number.isdigit():
                raise ValueError(f"Invalid Flash Engram checkpoint weight: {name}")
            index = int(number)
        target = self._PARAMETERS.get((family, leaf))
        if target is None:
            raise ValueError(f"Unknown Flash Engram checkpoint weight: {name}")
        if index is None:
            pass
        elif family == "lookup_per_head_norms":
            if index >= embedding.n_hash_cols:
                raise ValueError(f"Invalid Engram hash head weight: {name}")
            if not embedding.head_start <= index < embedding.head_end:
                return None
            index -= embedding.head_start
        elif family == "key_projs" and index >= self.hc_mult:
            raise ValueError(f"Invalid Flash Engram stream weight: {name}")
        if family in ("key_projs", "value_proj"):
            if leaf == "weight":
                if value.shape != (self.hidden_size, self.total_width):
                    raise ValueError("Flash Engram projection weight shape mismatch")
                value = value[:, self.start : self.stop]
            elif self.rank != 0:
                # The partial projections are summed across ranks.
                value = torch.zeros_like(value)
        parameter = getattr(self, target).data
        if index is not None:
            if index >= parameter.shape[0]:
                raise ValueError(f"Invalid Flash Engram stream weight: {name}")
            parameter = parameter[index]
        if parameter.shape != value.shape:
            raise ValueError(f"Flash Engram weight shape mismatch: {name}")
        parameter.copy_(value)
        return target, index

    def forward(self, hidden, hashes):
        return run_single(self.steps(hidden, hashes))

    def steps(self, hidden, hashes):
        """This layer as a forward generator (`microbatch`): yields the sum of the ranks' partial
        projections."""
        local = self.multi_head_embedding
        packed, scales, mins = local.tables()
        x = lookup_norm_int4(
            packed,
            scales,
            mins,
            hashes[:, local.head_start : local.head_end],
            local.vocab_start,
            local.vocab_end,
            self.lookup_norm_weight,
            local.group,
            self.proj_weight.dtype,
        )
        proj = torch.nn.functional.linear(
            x, self.proj_weight.flatten(0, 1), self.proj_bias.flatten()
        )
        if local.tp_size > 1:
            proj = yield ("all_reduce", ("engram", self.layer_id), proj)
        return gated_update(
            hidden,
            proj.to(hidden.dtype),
            hashes,
            self.key_norm_weight,
            self.query_norm_weight,
            self.unified_pre_gamma,
            self.hc_scale_weight,
        )
