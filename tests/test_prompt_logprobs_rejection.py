# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest

from vllm import SamplingParams
from vllm.exceptions import VLLMValidationError

CONFIG = SimpleNamespace(max_logprobs=1, get_vocab_size=lambda: 100)


def test_a_server_that_rejects_prompt_logprobs_refuses_every_request_for_them(monkeypatch):
    monkeypatch.setenv("VLLM_REJECT_PROMPT_LOGPROBS", "1")
    for value in (0, 1):
        with pytest.raises(VLLMValidationError, match="prompt logprobs"):
            SamplingParams(prompt_logprobs=value)._validate_logprobs(CONFIG)
    SamplingParams(logprobs=1)._validate_logprobs(CONFIG)


def test_prompt_logprobs_are_allowed_unless_the_server_rejects_them(monkeypatch):
    monkeypatch.delenv("VLLM_REJECT_PROMPT_LOGPROBS", raising=False)
    SamplingParams(prompt_logprobs=1)._validate_logprobs(CONFIG)
