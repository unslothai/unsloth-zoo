# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""DeepSeek-V4 norm dtype: transformers gives float32 for bf16 models; DeepSeek casts to dtype."""
import inspect

import torch

from .common import TEMPORARY_PATCHES, UNSLOTH_ENABLE_LOGGING
from .utils import logger

__all__ = ["patch_deepseek_v4_rmsnorm_dtype"]

_BUGGY_RETURN = "return self.weight * hidden_states.to(input_dtype)"


def patch_deepseek_v4_rmsnorm_dtype():
    try:
        from transformers.models.deepseek_v4 import modeling_deepseek_v4
    except Exception:
        return
    cls = getattr(modeling_deepseek_v4, "DeepseekV4RMSNorm", None)
    if cls is None or getattr(cls.forward, "_unsloth_patched", False):
        return
    try:
        source = inspect.getsource(cls.forward)
    except Exception:
        return
    if _BUGGY_RETURN not in source:
        return

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).to(input_dtype)

    forward._unsloth_patched = True
    cls.forward = forward
    if UNSLOTH_ENABLE_LOGGING:
        logger.info("Unsloth: Patched DeepseekV4RMSNorm to return the input dtype like DeepSeek's reference.")
pass

TEMPORARY_PATCHES.append(patch_deepseek_v4_rmsnorm_dtype)
