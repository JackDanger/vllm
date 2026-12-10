# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup, dynamic_draft_limit


def test_one_running_request_keeps_every_draft_and_more_keep_one():
    lookup = build_dynamic_sd_schedule_lookup([[1, 1, 3], [2, 4, 1]], vllm_max_batch_size=4,
                                              vllm_num_speculative_tokens=3)
    assert [dynamic_draft_limit(lookup, running) for running in (0, 1, 2, 3, 4, 9)] == [3, 3, 1, 1, 1, 1]


def test_no_schedule_keeps_every_draft():
    assert dynamic_draft_limit(None, 4) is None
