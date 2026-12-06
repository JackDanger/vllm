# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFly drafter configuration derived from a HYV4 Flash target checkpoint.

The checkpoint ships the drafter beside the target as `model.dfly_layers.*`
and describes it with top-level `dfly_*` fields. It does not state the dense
FFN or hidden-correction widths, so those are read from the safetensors
headers; no tensor is loaded here, which keeps this module GPU-independent.
"""

import json
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from vllm.models.hy_v4_flash.configs import SPARSE_ATTENTION

if TYPE_CHECKING:
    from vllm.config import ModelConfig

DFLY_PREFIX = "model.dfly_layers."
IGNORED_DFLY_PREFIXES = ("confidence_head.",)
_FFN_GATE = DFLY_PREFIX + "0.mlp.gate_proj.weight"
_CORRECTION_GATE = DFLY_PREFIX + "hidden_correction.gate_proj.weight"


@dataclass(frozen=True)
class DFlyConfig:
    num_layers: int
    num_speculative_tokens: int
    mask_token_id: int
    target_index_layers: tuple[int, ...]
    target_kv_layers: tuple[int, ...]
    target_index_topk: int
    context_local_window: int
    ffn_width: int
    correction_width: int

    @property
    def query_width(self) -> int:
        """Rows per request in a draft block: the bonus token, then a mask
        token per speculative position."""
        return self.num_speculative_tokens + 1

    @property
    def selection_width(self) -> int:
        """Cache positions a draft row may attend: the target's selection, the
        local window, then the causal block."""
        return self.target_index_topk + self.context_local_window + self.query_width

    @classmethod
    def from_target(
        cls, model_config: "ModelConfig", num_speculative_tokens: int | None
    ) -> "DFlyConfig":
        """Validate the checkpoint's DFly fields against its target and
        resolve `num_speculative_tokens` (default: the checkpoint block size
        less the bonus row)."""
        hf_config = model_config.hf_config
        text = model_config.hf_text_config
        num_layers = _field(hf_config, "num_hidden_layers")
        block_size = _field(hf_config, "block_size")
        if type(block_size) is not int or block_size < 2:
            raise ValueError("DFly requires dfly_block_size >= 2")
        n = block_size - 1 if num_speculative_tokens is None else num_speculative_tokens
        if type(n) is not int or not 1 <= n < block_size:
            raise ValueError(
                f"DFly num_speculative_tokens must be in [1, {block_size - 1}], "
                f"the checkpoint's block less its bonus row"
            )
        if getattr(hf_config, "dfly_mtp_fusion", "slot0") != "slot0":
            raise ValueError("DFly on gfx906 supports only slot0 fusion")
        if getattr(hf_config, "dfly_enable_hidden_correction", True) is not True:
            raise ValueError("DFly on gfx906 requires the hidden correction")
        if getattr(hf_config, "dfly_attn_causal", True) is not True:
            raise ValueError("DFly requires causal draft attention")
        index_layers = _field(hf_config, "target_index_layer")
        if type(index_layers) is int:
            index_layers = [index_layers] * num_layers
        kv_layers = _field(hf_config, "target_kv_layers")
        for name, layers in (
            ("target_index_layer", index_layers),
            ("target_kv_layers", kv_layers),
        ):
            if not isinstance(layers, list) or len(layers) != num_layers:
                raise ValueError(f"DFly {name} needs one target layer per draft layer")
            for index in layers:
                if type(index) is not int or not 0 <= index < text.num_hidden_layers:
                    raise ValueError(f"DFly {name} names no target layer: {index}")
                if text.layer_types[index] != SPARSE_ATTENTION:
                    raise ValueError(f"DFly target layer {index} must be sparse")
        if len(set(kv_layers)) != num_layers:
            raise ValueError("DFly needs a distinct target KV layer per draft layer")
        topk = getattr(hf_config, "dfly_target_index_topk", text.index_topk)
        if topk != text.index_topk:
            raise ValueError("DFly target_index_topk disagrees with the target")
        window = getattr(hf_config, "dfly_context_local_window", None) or 0
        if type(window) is not int or window < 0:
            raise ValueError("DFly context_local_window must be a nonnegative int")
        mask_token_id = _field(hf_config, "mask_token_id")
        if type(mask_token_id) is not int or not 0 <= mask_token_id < text.vocab_size:
            raise ValueError("DFly dfly_mask_token_id is outside the vocabulary")
        shapes = dict(_tensor_headers(_checkpoint_dir(model_config)))
        ffn_width = _gate_width(shapes, _FFN_GATE, text.hidden_size)
        correction_width = _gate_width(shapes, _CORRECTION_GATE, 2 * text.hidden_size)
        return cls(
            num_layers=num_layers,
            num_speculative_tokens=n,
            mask_token_id=mask_token_id,
            target_index_layers=tuple(index_layers),
            target_kv_layers=tuple(kv_layers),
            target_index_topk=topk,
            context_local_window=window,
            ffn_width=ffn_width,
            correction_width=correction_width,
        )


def dfly_checkpoint_files(model_config: "ModelConfig") -> list[Path]:
    """The safetensors files that hold `model.dfly_layers.*` tensors."""
    return _checkpoint_files(_checkpoint_dir(model_config))


def _checkpoint_files(directory: Path) -> list[Path]:
    index = directory / "model.safetensors.index.json"
    if not index.exists():
        return [directory / "model.safetensors"]
    weight_map = json.loads(index.read_text())["weight_map"]
    names = {file for name, file in weight_map.items() if name.startswith(DFLY_PREFIX)}
    return [directory / name for name in sorted(names)]


def _field(hf_config, name: str):
    value = getattr(hf_config, f"dfly_{name}", None)
    if value is None:
        raise ValueError(f"method='dfly' requires dfly_{name} in the checkpoint config")
    return value


def _checkpoint_dir(model_config: "ModelConfig") -> Path:
    directory = Path(model_config.model_weights or model_config.model)
    if not directory.is_dir():
        raise ValueError("DFly on gfx906 reads its drafter from a local checkpoint")
    return directory


def _tensor_headers(directory: Path) -> Iterator[tuple[str, tuple[str, list[int]]]]:
    """Each DFly tensor's safetensors dtype and shape, from the file headers."""
    for path in _checkpoint_files(directory):
        with path.open("rb") as file:
            (length,) = struct.unpack("<Q", file.read(8))
            header = json.loads(file.read(length))
        for name, entry in header.items():
            if name.startswith(DFLY_PREFIX):
                yield name, (entry["dtype"], entry["shape"])


def _gate_width(shapes: dict, name: str, input_size: int) -> int:
    if name not in shapes:
        raise ValueError(f"DFly checkpoint has no {name}")
    dtype, (width, columns) = shapes[name]
    if columns != input_size:
        raise ValueError(f"DFly {name} expects {input_size} inputs, has {columns}")
    if dtype != "F16":
        raise ValueError(
            f"DFly on gfx906 loads fp16 drafter weights; {name} is {dtype}"
        )
    return width
