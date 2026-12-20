# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from vllm.entrypoints.serve.utils.api_utils import get_max_tokens, with_thinking_budget


@pytest.mark.parametrize(
    ("max_tokens", "budget", "expected"),
    [(500, 1536, 2036), (None, 1536, None), (500, None, 500), (None, None, None)],
)
def test_the_thinking_budget_rides_on_top_of_max_tokens(max_tokens, budget, expected):
    assert with_thinking_budget(max_tokens, budget) == expected


def test_the_context_still_caps_an_extended_answer():
    assert get_max_tokens(131072, with_thinking_budget(4000, 1536), 128000, {}) == 3072
