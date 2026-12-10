# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HYV4 Flash DFly speculator for the V2 GPU model runner on gfx906.

Each step drafts `N` tokens per request with one draft forward over a block
of `N + 1` rows and a sequential chain of `N` corrections and samples. Inputs
and selections are built eagerly into persistent buffers, so every block is
a uniform batch of `N + 1` rows that a FULL CUDA graph replays. The target's
standard rejection sampler verifies the drafts.
"""

from typing import Any, NamedTuple

import torch
import torch.nn as nn

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.models.hy_v4_flash.dfly_config import DFlyConfig
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
)
from vllm.v1.worker.gpu.dp_utils import DPSyncState, dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.utils import AttentionGroup

from .dfly import DFlyAttentionInputs, HYV4FlashGfx906DFly, dfly_weights
from .dfly_inputs import PAD_SLOT, build_selection, prepare_query
from .selection_snapshot import SelectionSnapshot

logger = init_logger(__name__)


class TargetStep(NamedTuple):
    """The target step a draft block continues from."""

    batch: InputBatch
    hidden: torch.Tensor
    num_sampled: torch.Tensor
    num_rejected: torch.Tensor
    last_sampled: torch.Tensor


class HYV4FlashGfx906DFlySpeculator(DraftModelSpeculator):
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        parallel = vllm_config.parallel_config
        if (
            parallel.pipeline_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
        ):
            raise ValueError("DFly on gfx906 requires PP=1 and DCP=1")
        if vllm_config.lora_config is not None:
            raise ValueError("DFly does not support LoRA")
        self.dfly = DFlyConfig.from_target(
            vllm_config.model_config, self.num_speculative_steps
        )
        self.query_width = self.dfly.query_width
        if self.max_num_reqs * self.query_width > self.max_num_tokens:
            raise ValueError(
                f"DFly drafts {self.query_width} rows per request: "
                f"max_num_seqs ({self.max_num_reqs}) x {self.query_width} must "
                f"not exceed max_num_batched_tokens ({self.max_num_tokens})"
            )
        rows = self.max_num_reqs * self.query_width
        layers = self.dfly.num_layers
        self.target_hidden = torch.zeros(
            self.max_num_reqs, self.hidden_size, dtype=self.dtype, device=device
        )
        self.active = torch.zeros(self.max_num_reqs, dtype=torch.bool, device=device)
        self.anchors = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=device)
        self.snapshot_rows = torch.zeros_like(self.anchors)
        self.slot_mapping = torch.full(
            (self.max_num_tokens,), PAD_SLOT, dtype=torch.int64, device=device
        )
        self.draft_slots = torch.full(
            (layers, rows, self.dfly.selection_width),
            PAD_SLOT,
            dtype=torch.int32,
            device=device,
        )
        self.draft_counts = torch.zeros(
            (layers, rows), dtype=torch.int32, device=device
        )
        self.step_columns = torch.arange(
            self.num_speculative_steps, dtype=torch.int32, device=device
        )
        self.snapshots: list[SelectionSnapshot] = []
        self.cudagraph_manager: CudaGraphManager | None = None
        self.kv_group = -1
        self.block_size = 0

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        with (
            set_current_vllm_config(self.vllm_config),
            set_default_torch_dtype(self.dtype),
            torch.device(self.device),
        ):
            draft = HYV4FlashGfx906DFly(self.vllm_config, self.dfly, target_model)
        draft.load_weights(dfly_weights(self.vllm_config.model_config))
        process_weights_after_loading(draft, self.vllm_config.model_config, self.device)
        by_layer: dict[int, SelectionSnapshot] = {}
        for index, attention in zip(
            self.dfly.target_index_layers, draft.target_index_attention, strict=True
        ):
            if index not in by_layer:
                by_layer[index] = SelectionSnapshot(
                    self.max_num_reqs,
                    self.query_width,
                    self.dfly.target_index_topk,
                    self.device,
                )
                attention.selection_snapshot = by_layer[index]
        self.snapshots = [by_layer[index] for index in self.dfly.target_index_layers]
        logger.info(
            "HYV4 Flash DFly on gfx906: %d layers over target KV layers %s, N=%d, "
            "FFN %d, correction %d, selection width %d",
            self.dfly.num_layers,
            list(self.dfly.target_kv_layers),
            self.num_speculative_steps,
            self.dfly.ffn_width,
            self.dfly.correction_width,
            self.dfly.selection_width,
        )
        return draft

    def set_attn(
        self,
        model_state: ModelState,
        kv_cache_config: KVCacheConfig,
        block_tables: BlockTables,
        target_input_buffers: InputBuffers,
        target_attn_groups: list[list[AttentionGroup]],
    ) -> None:
        """Bind the target KV group the draft writes; the draft has no
        attention layers of its own to build metadata for."""
        self.model_state = model_state
        self.kv_cache_config = kv_cache_config
        self.block_tables = block_tables
        self.target_input_buffers = target_input_buffers
        self.target_attn_groups = target_attn_groups
        self.attn_groups = []
        group_of = {
            name: group
            for group, spec in enumerate(kv_cache_config.kv_cache_groups)
            for name in spec.layer_names
        }
        groups = {group_of.get(cache.prefix) for cache in self.model.target_caches}
        if len(groups) != 1 or None in groups:
            raise ValueError("DFly target KV layers must share one KV cache group")
        self.kv_group = groups.pop()
        self.block_size = block_tables.kernel_block_sizes[self.kv_group]

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        """Capture whole draft blocks whenever the target uses CUDA graphs at
        all: the block reads only persistent buffers filled before replay, so
        it needs no metadata breaks even when the target's graphs do."""
        mode = (
            CUDAGraphMode.NONE
            if cudagraph_mode == CUDAGraphMode.NONE
            else CUDAGraphMode.FULL_DECODE_ONLY
        )
        self.cudagraph_manager = CudaGraphManager(
            self.vllm_config,
            self.device,
            mode,
            decode_query_len=self.query_width,
            follows_dynamic_speculation=False,
        )

    @torch.inference_mode()
    def capture(self) -> None:
        manager = self.cudagraph_manager
        if manager is None or not manager.needs_capture():
            return

        def create_forward_fn(desc: BatchExecutionDescriptor, warmup: bool):
            batch = desc.num_tokens // self.query_width
            self._prepare(None, batch)
            return lambda cg_mode: self._run_block(batch, cg_mode, None)

        manager.capture(
            create_forward_fn, progress_bar_desc="Capturing DFly CUDA graphs"
        )

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        width = self.query_width
        if num_reqs == 0:
            return self.draft_tokens[:0]
        self._copy_request_inputs(num_reqs, input_batch.idx_mapping, temperature, seeds)
        if dummy_run and skip_attn_for_dummy_run:
            self._prepare(None, num_reqs, attend=False)
            self._run_block(num_reqs, CUDAGraphMode.NONE, None, attend=False)
            return self.draft_tokens[:num_reqs]
        batch_sync, num_batch_tokens = (
            self._build_uniform_batch_dp_sync(dp_sync, num_reqs, width)
            if dp_sync is not None
            else (None, num_reqs * width)
        )
        desc, batch_sync = dispatch_cg_and_sync_dp(
            self.cudagraph_manager,
            num_reqs,
            num_batch_tokens,
            uniform_token_count=width,
            dp_size=self.dp_size,
            dp_rank=self.dp_rank,
            need_eager=is_profile or self.cudagraph_manager is None,
            dp_sync=batch_sync,
        )
        if desc.num_tokens % width:
            raise ValueError("DFly blocks must pad to whole requests")
        padded_batch = desc.num_tokens // width
        step = (
            None
            if dummy_run
            else TargetStep(
                input_batch, last_hidden_states, num_sampled, num_rejected, last_sampled
            )
        )
        self._prepare(step, padded_batch)
        if desc.cg_mode == CUDAGraphMode.FULL:
            assert self.cudagraph_manager is not None
            self.cudagraph_manager.run_fullgraph(desc)
        else:
            across_dp = (
                batch_sync.num_tokens_across_dp if batch_sync is not None else None
            )
            self._run_block(padded_batch, desc.cg_mode, across_dp)
        return self.draft_tokens[:num_reqs]

    def _prepare(
        self, step: TargetStep | None, padded_batch: int, attend: bool = True
    ) -> None:
        """Fill the block inputs and, when attending, every layer's selection;
        no target `step` gives an all-padding block."""
        buffers = self.input_buffers
        empty = self.anchors[:0]
        block_table = (
            self.block_tables.input_block_tables[self.kv_group]
            if attend
            else torch.zeros((padded_batch, 1), dtype=torch.int32, device=self.device)
        )
        prepare_query(
            input_ids=buffers.input_ids,
            positions=buffers.positions,
            query_start_loc=buffers.query_start_loc,
            seq_lens=buffers.seq_lens,
            slot_mapping=self.slot_mapping,
            active=self.active,
            anchors=self.anchors,
            snapshot_rows=self.snapshot_rows,
            target_hidden_out=self.target_hidden,
            draft_idx_mapping=self.idx_mapping,
            target_query_start_loc=step.batch.query_start_loc
            if step is not None
            else empty,
            target_positions=step.batch.positions if step is not None else empty,
            target_hidden=step.hidden if step is not None else self.target_hidden,
            num_sampled=step.num_sampled if step is not None else empty,
            num_rejected=step.num_rejected if step is not None else empty,
            last_sampled=step.last_sampled
            if step is not None
            else self.anchors[:, None],
            idx_mapping=step.batch.idx_mapping if step is not None else empty,
            block_table=block_table,
            block_size=max(self.block_size, 1),
            mask_token_id=self.dfly.mask_token_id,
            query_width=self.query_width,
            max_model_len=self.max_model_len,
            num_reqs=step.batch.num_reqs if step is not None else 0,
            padded_batch=padded_batch,
        )
        if not attend:
            return
        for layer, snapshot in enumerate(self.snapshots):
            build_selection(
                out_slots=self.draft_slots[layer],
                out_counts=self.draft_counts[layer],
                snapshot_logical=snapshot.logical,
                snapshot_counts=snapshot.counts,
                snapshot_rows=self.snapshot_rows,
                active=self.active,
                anchors=self.anchors,
                block_table=block_table,
                block_size=self.block_size,
                window=self.dfly.context_local_window,
                query_width=self.query_width,
                padded_batch=padded_batch,
            )

    def _run_block(
        self,
        batch: int,
        cg_mode: CUDAGraphMode,
        num_tokens_across_dp: torch.Tensor | None,
        attend: bool = True,
    ) -> None:
        count = batch * self.query_width
        with set_forward_context(
            None,
            self.vllm_config,
            num_tokens=count,
            cudagraph_runtime_mode=cg_mode,
            num_tokens_across_dp=num_tokens_across_dp,
            batch_descriptor=BatchDescriptor(num_tokens=count),
        ):
            self._draft_block(batch, attend)

    def _draft_block(self, batch: int, attend: bool) -> None:
        """One draft forward over the block, then the sequential chain that
        corrects row `s + 1` by draft `s` and samples draft `s + 1`."""
        count = batch * self.query_width
        attention = (
            DFlyAttentionInputs(
                self.slot_mapping[:count],
                self.draft_slots[:, :count],
                self.draft_counts[:, :count],
            )
            if attend
            else None
        )
        input_ids = self.input_buffers.input_ids[:count]
        hidden = self.model(
            input_ids,
            self.input_buffers.positions[:count],
            self.target_hidden[:batch],
            attention,
        ).view(batch, self.query_width, -1)
        previous = input_ids.view(batch, self.query_width)[:, 0].long()
        for step in range(self.num_speculative_steps):
            corrected = self.model.apply_hidden_correction(
                hidden[:, step + 1].contiguous(), previous
            )
            previous = self.sample_draft(
                corrected,
                self.anchors[:batch] + step,
                self.idx_mapping[:batch],
                self.temperature,
                self.seeds,
                self.step_columns[step],
                self.draft_logits,
            ).long()
            self.draft_tokens[:batch, step] = previous
