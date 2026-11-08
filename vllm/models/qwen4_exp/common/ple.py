# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Common Qwen4Exp PLE helpers."""

from dataclasses import dataclass

import torch

from vllm.model_executor.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)


@dataclass(frozen=True)
class PLEShardOverlap:
    """Source and destination slices for one checkpoint embedding shard."""

    source_start: int
    destination_start: int
    row_count: int


def compute_ple_shard_overlap(
    *,
    checkpoint_start: int,
    checkpoint_rows: int,
    tp_start: int,
    tp_end: int,
) -> PLEShardOverlap | None:
    """Compute the overlap of a checkpoint shard and one TP vocabulary range."""

    if checkpoint_start < 0 or checkpoint_rows < 0:
        raise ValueError("checkpoint shard bounds must be non-negative")
    if tp_start < 0 or tp_end < tp_start:
        raise ValueError("invalid TP vocabulary range")
    checkpoint_end = checkpoint_start + checkpoint_rows
    overlap_start = max(checkpoint_start, tp_start)
    overlap_end = min(checkpoint_end, tp_end)
    if overlap_start >= overlap_end:
        return None
    return PLEShardOverlap(
        source_start=overlap_start - checkpoint_start,
        destination_start=overlap_start - tp_start,
        row_count=overlap_end - overlap_start,
    )


def copy_ple_embedding_shard_(
    destination: torch.Tensor,
    loaded_weight: torch.Tensor,
    *,
    checkpoint_start: int,
    tp_start: int,
    tp_end: int,
) -> int:
    """Copy the overlapping rows of a PLE checkpoint shard into a TP table."""

    if destination.ndim == 0 or loaded_weight.ndim != destination.ndim:
        raise ValueError("destination and loaded weight must have matching ranks")
    if destination.shape[1:] != loaded_weight.shape[1:]:
        raise ValueError(
            "embedding shard dimensions do not match: "
            f"{tuple(destination.shape[1:])} != {tuple(loaded_weight.shape[1:])}"
        )
    if destination.shape[0] < tp_end - tp_start:
        raise ValueError("destination does not cover the requested TP range")
    overlap = compute_ple_shard_overlap(
        checkpoint_start=checkpoint_start,
        checkpoint_rows=loaded_weight.shape[0],
        tp_start=tp_start,
        tp_end=tp_end,
    )
    if overlap is None:
        return 0
    source = loaded_weight.narrow(0, overlap.source_start, overlap.row_count)
    target = destination.narrow(0, overlap.destination_start, overlap.row_count)
    with torch.no_grad():
        target.copy_(source.to(device=target.device, dtype=target.dtype))
    return overlap.row_count


class PLEVocabParallelEmbedding(VocabParallelEmbedding):
    """Vocab-parallel embedding that accepts checkpoint row shards."""

    def weight_loader(
        self,
        param: torch.Tensor,
        loaded_weight: torch.Tensor,
        checkpoint_start: int | None = None,
    ) -> None:
        if checkpoint_start is None:
            super().weight_loader(param, loaded_weight)
            return
        copy_ple_embedding_shard_(
            param,
            loaded_weight,
            checkpoint_start=checkpoint_start,
            tp_start=self.shard_indices.org_vocab_start_index,
            tp_end=self.shard_indices.org_vocab_end_index,
        )
# ---- appended: int4 embedding quant-method for the PLE n-gram table ----
import glob as _glob
import os as _os

import regex as _re
import torch as _torch
from torch.nn import Parameter as _Parameter
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase as _QMB
from vllm.model_executor.utils import set_weight_attrs as _swa

_PLE_INT4_GROUP = 32

PREQUANT_DIR_ENV = "VLLM_QWEN4_NGRAM_INT4_DIR"
_NGRAM_SHARD_WEIGHT = _re.compile(r"\.ple_embedding\.ngram_embedding\.shard_\d+\.weight$")


def ngram_int4_enabled() -> bool:
    return _os.environ.get("VLLM_QWEN4_NGRAM_INT4", "0") == "1"


def ngram_int4_prequant_dir() -> str | None:
    """Directory of pre-quantized int4 n-gram shards, or None to quantize on load."""
    directory = _os.environ.get(PREQUANT_DIR_ENV) or None
    if directory is None:
        return None
    if not ngram_int4_enabled():
        raise ValueError(f"{PREQUANT_DIR_ENV} requires VLLM_QWEN4_NGRAM_INT4=1")
    if not _os.path.isdir(directory):
        raise FileNotFoundError(f"{PREQUANT_DIR_ENV}={directory} is not a directory")
    return directory


def is_ngram_shard_weight(name: str) -> bool:
    return _NGRAM_SHARD_WEIGHT.search(name) is not None

def _quantize_rows_int4(rows):
    n, dim = rows.shape
    g = _PLE_INT4_GROUP
    xg = rows.reshape(n, dim // g, g)
    scale = (xg.abs().amax(-1, keepdim=True) / 7.0).clamp_min(1e-8)
    q = _torch.clamp((xg / scale).round(), -8, 7).reshape(n, dim).to(_torch.int16)
    qn = (q + 8).to(_torch.uint8)
    packed = (qn[:, 0::2] | (qn[:, 1::2] << 4)).contiguous()
    return packed, scale.reshape(n, dim // g).to(_torch.float16)


class Int4PLEEmbeddingMethod(_QMB):
    """int4 (group-32, symmetric) storage + dequant-gather for the PLE n-gram table."""

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes,
                       input_size, output_size, params_dtype, **extra):
        dim = input_size_per_partition
        vocab = sum(output_partition_sizes)
        assert dim % _PLE_INT4_GROUP == 0 and dim % 2 == 0
        layer._ple_dim = dim
        layer._ple_compute_dtype = params_dtype
        qweight = _Parameter(_torch.empty(vocab, dim // 2, dtype=_torch.uint8), requires_grad=False)
        scales = _Parameter(_torch.empty(vocab, dim // _PLE_INT4_GROUP, dtype=_torch.float16), requires_grad=False)
        _swa(qweight, {"input_dim": 1, "output_dim": 0, **extra})
        _swa(scales, {"input_dim": 1, "output_dim": 0, **extra})
        layer.register_parameter("qweight", qweight)
        layer.register_parameter("scales", scales)

    def embedding(self, layer, input_):
        idx = input_.long()
        orig_shape = tuple(idx.shape)
        idx = idx.reshape(-1)
        packed = layer.qweight[idx].to(_torch.int16)          # [N, dim//2]
        lo = (packed & 0xF) - 8
        hi = ((packed >> 4) & 0xF) - 8
        n = idx.shape[0]
        dim = layer._ple_dim
        q = _torch.empty(n, dim, dtype=_torch.float32, device=packed.device)
        q[:, 0::2] = lo.float()
        q[:, 1::2] = hi.float()
        sc = layer.scales[idx].float().repeat_interleave(_PLE_INT4_GROUP, dim=1)  # [N, dim]
        out = (q * sc).to(layer._ple_compute_dtype)
        return out.reshape(*orig_shape, dim)

    def apply(self, layer, x, bias=None):
        raise NotImplementedError("Int4PLEEmbeddingMethod is embedding-only")


def load_ple_shard_int4(embedding, loaded_weight, checkpoint_start):
    """Quantize one BF16 PLE checkpoint shard to int4 and copy into qweight/scales."""
    tp_start = embedding.shard_indices.org_vocab_start_index
    tp_end = embedding.shard_indices.org_vocab_end_index
    overlap = compute_ple_shard_overlap(
        checkpoint_start=checkpoint_start,
        checkpoint_rows=loaded_weight.shape[0],
        tp_start=tp_start,
        tp_end=tp_end,
    )
    if overlap is None:
        return 0
    src = loaded_weight.narrow(0, overlap.source_start, overlap.row_count).float()
    packed, scales = _quantize_rows_int4(src)
    q = embedding.qweight.narrow(0, overlap.destination_start, overlap.row_count)
    s = embedding.scales.narrow(0, overlap.destination_start, overlap.row_count)
    with _torch.no_grad():
        q.copy_(packed.to(q.device))
        s.copy_(scales.to(s.device))
    return overlap.row_count


def _prequantized_shard_file(directory: str, shard_index: int) -> str:
    matches = _glob.glob(
        _os.path.join(directory, f"*.ngram_embedding.shard_{shard_index}.weight.safetensors")
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected one pre-quantized n-gram file for shard {shard_index} in "
            f"{directory}, found {len(matches)}"
        )
    return matches[0]


def load_ple_prequantized_int4(embedding, directory, shard_bounds):
    """Copy this TP rank's rows of every pre-quantized shard into qweight/scales.

    ``shard_bounds`` yields ``(shard_index, checkpoint_start, rows)``; only the
    overlapping row range of each file is read."""
    from safetensors import safe_open

    tp_start = embedding.shard_indices.org_vocab_start_index
    tp_end = embedding.shard_indices.org_vocab_end_index
    dim = embedding._ple_dim
    loaded_rows = 0
    for shard_index, checkpoint_start, rows in shard_bounds:
        overlap = compute_ple_shard_overlap(
            checkpoint_start=checkpoint_start,
            checkpoint_rows=rows,
            tp_start=tp_start,
            tp_end=tp_end,
        )
        if overlap is None:
            continue
        with safe_open(_prequantized_shard_file(directory, shard_index), "pt") as f:
            qweight, scales = f.get_slice("qweight"), f.get_slice("scales")
            if list(qweight.get_shape()) != [rows, dim // 2] or list(
                scales.get_shape()
            ) != [rows, dim // _PLE_INT4_GROUP]:
                raise ValueError(
                    f"pre-quantized n-gram shard {shard_index} has shapes "
                    f"{qweight.get_shape()}/{scales.get_shape()}, expected "
                    f"[{rows}, {dim // 2}]/[{rows}, {dim // _PLE_INT4_GROUP}]"
                )
            end = overlap.source_start + overlap.row_count
            q = embedding.qweight.narrow(0, overlap.destination_start, overlap.row_count)
            s = embedding.scales.narrow(0, overlap.destination_start, overlap.row_count)
            with _torch.no_grad():
                q.copy_(qweight[overlap.source_start:end].to(q.device))
                s.copy_(scales[overlap.source_start:end].to(s.device))
        loaded_rows += overlap.row_count
    return loaded_rows
