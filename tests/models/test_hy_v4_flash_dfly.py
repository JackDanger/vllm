# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks of HYV4 Flash DFly input preparation, selection snapshots and
checkpoint mapping; set HY4_FLASH_CHECKPOINT to also check a real checkpoint."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm.models.hy_v4_flash.gfx906.cache import FlashCacheMetadata
from vllm.models.hy_v4_flash.gfx906.dfly_inputs import (
    build_selection,
    cache_slots,
    prepare_query,
)
from vllm.models.hy_v4_flash.gfx906.selection_snapshot import SelectionSnapshot

WIDTH = 6
BLOCK = 16
MASK = 7


def _block_table(rows: int, blocks: int) -> torch.Tensor:
    return (torch.arange(rows * blocks, dtype=torch.int32).view(rows, blocks) + 1) * 3


def _prepare(num_sampled, num_rejected, padded_batch=3, max_model_len=1000):
    target_positions = torch.cat((torch.arange(100, 106), torch.arange(0, 10)))
    hidden = torch.arange(16, dtype=torch.float32)[:, None].repeat(1, 4)
    buffers = SimpleNamespace(
        input_ids=torch.zeros(32, dtype=torch.int32),
        positions=torch.zeros(32, dtype=torch.int64),
        query_start_loc=torch.zeros(8, dtype=torch.int32),
        seq_lens=torch.zeros(8, dtype=torch.int32),
        slot_mapping=torch.zeros(32, dtype=torch.int64),
        active=torch.zeros(8, dtype=torch.bool),
        anchors=torch.zeros(8, dtype=torch.int64),
        snapshot_rows=torch.zeros(8, dtype=torch.int64),
        target_hidden_out=torch.full((8, 4), 9.0, dtype=torch.float16),
        draft_idx_mapping=torch.zeros(8, dtype=torch.int32),
    )
    block_table = _block_table(8, 16)
    prepare_query(
        **vars(buffers),
        target_query_start_loc=torch.tensor([0, 6, 16], dtype=torch.int32),
        target_positions=target_positions,
        target_hidden=hidden,
        num_sampled=torch.tensor(num_sampled, dtype=torch.int32),
        num_rejected=torch.tensor(num_rejected, dtype=torch.int32),
        last_sampled=torch.tensor([[11], [22], [33], [44]]),
        idx_mapping=torch.tensor([3, 1], dtype=torch.int32),
        block_table=block_table,
        block_size=BLOCK,
        mask_token_id=MASK,
        query_width=WIDTH,
        max_model_len=max_model_len,
        num_reqs=2,
        padded_batch=padded_batch,
    )
    return buffers, block_table


def test_prepare_query_continues_from_last_accepted_row():
    buffers, table = _prepare([1, 1], [2, 0])
    assert buffers.anchors[:3].tolist() == [104, 10, 0]
    assert buffers.active[:3].tolist() == [True, True, False]
    assert buffers.snapshot_rows[:3].tolist() == [3, 11, 17]
    assert buffers.input_ids[:18].view(3, WIDTH)[:, 0].tolist() == [44, 22, 0]
    assert (buffers.input_ids[:18].view(3, WIDTH)[:, 1:] == MASK).all()
    assert buffers.positions[:6].tolist() == list(range(104, 110))
    assert buffers.positions[6:12].tolist() == list(range(10, 16))
    assert buffers.query_start_loc[:4].tolist() == [0, 6, 12, 18]
    assert buffers.seq_lens[:3].tolist() == [110, 16, 6]
    assert buffers.target_hidden_out[:3, 0].tolist() == [3.0, 15.0, 0.0]
    assert buffers.draft_idx_mapping[:3].tolist() == [3, 1, -1]
    expected = [int(table[0, p // BLOCK]) * BLOCK + p % BLOCK for p in range(104, 110)]
    assert buffers.slot_mapping[:6].tolist() == expected
    assert (buffers.slot_mapping[12:18] == -1).all()


def test_prepare_query_skips_unsampled_and_overlong_requests():
    buffers, _ = _prepare([0, 1], [0, 0], max_model_len=15)
    assert buffers.active[:2].tolist() == [False, False]
    assert (buffers.slot_mapping[:12] == -1).all()
    assert buffers.draft_idx_mapping[:2].tolist() == [-1, -1]


def test_build_selection_packs_history_window_and_causal_block():
    topk, window = 8, 2
    logical = torch.full((13, topk), -1, dtype=torch.int32)
    counts = torch.zeros(13, dtype=torch.int32)
    logical[3, :4] = torch.tensor([40, 5, 98, 103], dtype=torch.int32)
    counts[3] = 4
    active = torch.tensor([True, False])
    anchors = torch.tensor([104, 0])
    rows = torch.tensor([3, 11])
    width = topk + window + WIDTH
    out_slots = torch.zeros((2 * WIDTH, width), dtype=torch.int32)
    out_counts = torch.zeros(2 * WIDTH, dtype=torch.int32)
    table = _block_table(2, 16)
    build_selection(
        out_slots=out_slots,
        out_counts=out_counts,
        snapshot_logical=logical,
        snapshot_counts=counts,
        snapshot_rows=rows,
        active=active,
        anchors=anchors,
        block_table=table,
        block_size=BLOCK,
        window=window,
        query_width=WIDTH,
        padded_batch=2,
    )
    positions = [40, 5, 98, -1, 102, 103, 104, 105, 106, 107, 108, 109]
    expected = [
        -1 if p < 0 else int(table[0, p // BLOCK]) * BLOCK + p % BLOCK
        for p in positions
    ]
    for k in range(WIDTH):
        assert out_slots[k, : len(expected)].tolist() == expected
        assert (out_slots[k, len(expected) :] == -1).all()
    assert out_counts[:WIDTH].tolist() == [4 + window + k + 1 for k in range(WIDTH)]
    assert (out_counts[WIDTH:] == 0).all()
    assert (out_slots[WIDTH:] == -1).all()


def test_cache_slots_rejects_null_block_and_overflow():
    table = torch.tensor([[0, 5]], dtype=torch.int32)
    slots = cache_slots(
        torch.tensor([[3, 17, 40]]), torch.ones(1, 3, dtype=torch.bool), table, BLOCK
    )
    assert slots.tolist() == [[-1, 5 * BLOCK + 1, -1]]


def _meta(query_start_loc, positions, uniform):
    tokens = int(query_start_loc[-1])
    num_reqs = len(query_start_loc) - 1
    lengths = [query_start_loc[i + 1] - query_start_loc[i] for i in range(num_reqs)]
    request = torch.repeat_interleave(torch.arange(num_reqs), torch.tensor(lengths))
    return FlashCacheMetadata(
        query_start_loc=torch.tensor(query_start_loc, dtype=torch.int32),
        seq_lens=torch.zeros(num_reqs, dtype=torch.int32),
        block_table=torch.zeros((num_reqs, 1), dtype=torch.int32),
        slot_mapping=torch.arange(tokens),
        num_actual_tokens=tokens,
        num_reqs=num_reqs,
        block_size=BLOCK,
        token_position=torch.tensor(positions),
        uniform_query_len=lengths[0] if uniform else None,
        query_start_loc_cpu=None if uniform else list(query_start_loc),
        seq_lens_cpu=None,
        host_token_request=None if uniform else request,
    )


def test_snapshot_keeps_each_requests_last_rows():
    snapshot = SelectionSnapshot(4, WIDTH, 8, torch.device("cpu"))
    meta = _meta([0, 6, 12], list(range(50, 56)) + list(range(70, 76)), uniform=True)
    logical = torch.arange(12, dtype=torch.int32)[:, None].repeat(1, 8)
    counts = torch.arange(12, dtype=torch.int32) + 1
    snapshot.record(meta, (logical, counts))
    assert snapshot.logical[:12, 0].tolist() == list(range(12))
    assert snapshot.counts[:12].tolist() == list(range(1, 13))


def test_snapshot_of_short_prefill_is_causal():
    snapshot = SelectionSnapshot(4, WIDTH, 8, torch.device("cpu"))
    meta = _meta([0, 9, 11], list(range(9)) + [3, 4], uniform=False)
    snapshot.record(meta, None)
    assert snapshot.counts[5].item() == 8
    assert snapshot.logical[5].tolist() == list(range(8))
    assert snapshot.counts[4].item() == 8
    assert snapshot.logical[0].tolist() == [0, 1, 2, 3, -1, -1, -1, -1]
    assert snapshot.counts[11].item() == 5
    assert snapshot.logical[10].tolist() == [0, 1, 2, 3, -1, -1, -1, -1]
    assert snapshot.counts[6:10].tolist() == [0, 0, 0, 0]


@pytest.mark.skipif(
    not os.environ.get("HY4_FLASH_CHECKPOINT"), reason="HY4_FLASH_CHECKPOINT not set"
)
def test_checkpoint_derives_config_and_maps_every_tensor():
    from vllm.models.hy_v4_flash.dfly_config import (
        DFLY_PREFIX,
        IGNORED_DFLY_PREFIXES,
        DFlyConfig,
        _checkpoint_files,
        _tensor_headers,
    )
    from vllm.models.hy_v4_flash.gfx906.dfly import _parameter_name
    from vllm.transformers_utils.config import get_config

    directory = Path(os.environ["HY4_FLASH_CHECKPOINT"])
    hf_config = get_config(str(directory), trust_remote_code=False)
    model_config = SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=hf_config.get_text_config(),
        model=str(directory),
        model_weights=None,
    )
    dfly = DFlyConfig.from_target(model_config, None)
    assert dfly.num_speculative_tokens == 5
    assert dfly.target_kv_layers == (25, 29, 33, 37, 41)
    assert (dfly.ffn_width, dfly.correction_width) == (9216, 3072)
    assert dfly.selection_width == 2048 + 6
    assert DFlyConfig.from_target(model_config, 2).query_width == 3
    with pytest.raises(ValueError):
        DFlyConfig.from_target(model_config, 6)
    assert _checkpoint_files(directory)
    names = {
        _parameter_name(name.removeprefix(DFLY_PREFIX))[0]
        for name, _ in _tensor_headers(directory)
        if not name.removeprefix(DFLY_PREFIX).startswith(IGNORED_DFLY_PREFIXES)
    }
    assert len(names) == 5 * 14 + 1 + 4 + 4
    assert "hidden_correction.mlp.gate_up_proj.weight" in names
    assert "layers.4.mlp.gate_up_proj.weight" in names
    assert "fusion.gate" in names and "norm.weight" in names
