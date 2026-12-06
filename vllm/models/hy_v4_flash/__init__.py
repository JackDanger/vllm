# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HYV4 Flash model entry points; configuration imports remain GPU-independent.

gfx906 (MI50/MI60) gets its own text-only implementation in `gfx906/`, which
serves both the text and the VL architecture names; upstream's NVIDIA and
ROCm implementations are not carried in this tree.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .gfx906.model import HYV4FlashGfx906ForCausalLM

__all__ = ["HYV4FlashForCausalLM", "HYV4FlashVLForConditionalGeneration"]


def __getattr__(name: str) -> Any:
    """Load model code only when requested, keeping config-only imports light."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from vllm.platforms.rocm import on_gfx906

    if not on_gfx906():
        raise NotImplementedError("This tree carries HYV4 Flash for gfx906 only")
    model_cls = import_module(".gfx906.model", __name__).HYV4FlashGfx906ForCausalLM
    globals()[name] = model_cls
    return model_cls
