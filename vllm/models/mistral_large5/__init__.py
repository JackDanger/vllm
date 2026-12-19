# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from importlib import import_module
from typing import Any

__all__ = ["MistralLarge5ForCausalLM"]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from vllm.platforms.rocm import on_gfx906

    if not on_gfx906():
        raise NotImplementedError("This tree carries Mistral Large 5 for gfx906 only")
    model_cls = import_module(".gfx906.model", __name__).MistralLarge5ForCausalLM
    globals()[name] = model_cls
    return model_cls
