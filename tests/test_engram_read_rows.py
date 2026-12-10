# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from vllm.models.hy_v4_flash.gfx906.engram import read_rows


def test_rows_read_straight_match_the_slices_the_store_holds(tmp_path):
    generator = torch.Generator().manual_seed(0)
    stored = {
        "packed": torch.randint(0, 255, (1000, 48), dtype=torch.uint8, generator=generator),
        "scale": torch.randn(1000, 3, generator=generator).half(),
        "min": torch.randn(1000, 3, generator=generator).half(),
    }
    path = str(tmp_path / "layer.safetensors")
    save_file(stored, path)
    targets = {"packed": torch.empty(300, 48, dtype=torch.uint8), "scale": torch.empty(300, 3, dtype=torch.float16),
               "min": torch.empty(300, 3, dtype=torch.float16)}
    assert read_rows(path, 650, targets)
    with safe_open(path, "pt") as f:
        for name, target in targets.items():
            assert torch.equal(target, f.get_slice(name)[650:950]), name


def test_a_dtype_the_table_does_not_hold_is_left_to_the_converting_path(tmp_path):
    path = str(tmp_path / "layer.safetensors")
    save_file({"packed": torch.zeros(10, 4, dtype=torch.uint8), "scale": torch.zeros(10, 1),
               "min": torch.zeros(10, 1)}, path)
    targets = {"packed": torch.empty(5, 4, dtype=torch.uint8), "scale": torch.empty(5, 1, dtype=torch.float16),
               "min": torch.empty(5, 1, dtype=torch.float16)}
    assert not read_rows(path, 0, targets)
