# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""Opt-in Ascend PTO inference for Qwen3's frozen BF16 RMSNorm."""

import inspect
import os
import sys
from functools import wraps

import torch

from . import common
from .utils import patch_function

__all__ = ["patch_qwen3_pto_rmsnorm"]


def patch_qwen3_pto_rmsnorm(phase = "post_compile"):
    # Zoo can replace the modeling class during compilation. Patch the class that the loader will instantiate.
    if phase != "post_compile" or os.environ.get("UNSLOTH_PTO_RMSNORM") != "1":
        return
    # The PTO kernel rounds the normalized activation to BF16 before multiplying by the weight.
    # Compiled Inductor forwards can fuse this rounding away.
    if (os.environ.get("UNSLOTH_COMPILE_DISABLE") != "1" or not common.UNSLOTH_COMPILE_DISABLE
            or common.UNSLOTH_COMPILE_DISABLE_PARTIAL):
        return
    from unsloth_zoo.device_type import DEVICE_TYPE
    if DEVICE_TYPE != "npu":
        return
    modeling = sys.modules.get("transformers.models.qwen3.modeling_qwen3")
    target = getattr(modeling, "Qwen3RMSNorm", None)
    if target is None:
        return
    original = target.forward
    if getattr(original, "_unsloth_pto_rmsnorm", False):
        return
    # Preserve other vendors' or the caller's forward override.
    # A decorator can copy __module__ via functools.wraps; the defining globals still identify its code.
    source = getattr(original, "__globals__", {}).get("__name__", "")
    if source != modeling.__name__ and source.split(".")[-1] != "unsloth_compiled_module_qwen3":
        return
    params = tuple(inspect.signature(original).parameters.values())
    if (tuple(p.name for p in params) != ("self", "hidden_states")
            or any(p.kind != p.POSITIONAL_OR_KEYWORD or p.default is not p.empty for p in params)):
        return
    try:
        from unsloth_pto_rmsnorm import rms_norm
    except (ImportError, OSError):
        return

    @wraps(original)
    def forward(self, hidden_states):
        if (
            not torch.compiler.is_compiling() and type(self) is target
            and not self.training and not torch.is_grad_enabled()
            and type(hidden_states) is torch.Tensor and hidden_states.device.type == "npu"
            and hidden_states.dtype == torch.bfloat16 and hidden_states.ndim > 0
            and hidden_states.shape[-1] == 2048
            and type(self.weight) in (torch.Tensor, torch.nn.Parameter)
            and self.weight.dtype == torch.bfloat16 and not self.weight.requires_grad
        ):
            result = rms_norm(hidden_states, self.weight, self.variance_epsilon)
            if result is not None:
                return result
        return original(self, hidden_states)

    forward._unsloth_pto_rmsnorm = True
    patch_function(target, "forward", forward, store_original = False)


common.TEMPORARY_PATCHES.append(patch_qwen3_pto_rmsnorm)
