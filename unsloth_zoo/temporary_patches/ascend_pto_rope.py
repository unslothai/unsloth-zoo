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
"""Opt-in rotary embedding for one-token BF16 inference on Ascend."""

from functools import wraps
import inspect
import os
import sys

import torch

from . import common
from .utils import patch_function

__all__ = ["patch_ascend_pto_rope"]


def _install(modeling, try_rope):
    exported = getattr(modeling, "apply_rotary_pos_emb", None)
    original = exported
    wrapped = isinstance(exported, torch.nn.Module)
    if wrapped:
        # In recent Transformers, kernels wraps RoPE in a per-function module.
        # Keep that module, its hooks and the per-layer kernel dispatcher.
        decorate = getattr(sys.modules.get("kernels"), "use_kernel_forward_from_hub", None)
        forward = vars(type(exported)).get("forward")
        if (
            not inspect.isfunction(decorate) or not inspect.isfunction(forward)
            or getattr(type(exported), "kernel_layer_name", None) != "rotary_pos_emb"
            or "forward" in vars(exported) or forward.__globals__ is not decorate.__globals__
        ):
            return
        original = inspect.getclosurevars(forward).nonlocals.get("func")
    if not inspect.isfunction(original) or getattr(original, "_unsloth_pto_rope", False):
        return
    # Unsloth may regenerate an eager attention module and export its helper
    # back to Transformers. The attention function reads its defining module.
    # Check the actual globals because wraps() can copy a vendor's __module__.
    owner = modeling
    rotate = getattr(modeling, "rotate_half", None)
    if not inspect.isfunction(rotate):
        return
    if original.__globals__ is not vars(modeling) or rotate.__globals__ is not vars(modeling):
        family = modeling.__name__.split(".")[-2]
        generated = sys.modules.get(f"unsloth_compiled_module_{family}")
        if (
            generated is None
            or getattr(generated, "apply_rotary_pos_emb", None) is not exported
            or getattr(generated, "rotate_half", None) is not rotate
            or rotate.__globals__ is not vars(generated)
        ):
            return
        if original.__globals__ is vars(generated):
            owner = generated
        elif not wrapped or original.__globals__ is not vars(modeling):
            return
        # Older compilers regenerate rotate_half but import the kernels
        # module unchanged. Its fallback still reads the modeling globals.
    try:
        params = tuple(inspect.signature(original).parameters.values())
    except (TypeError, ValueError):
        return
    names = tuple(p.name for p in params)
    has_position = names == ("q", "k", "cos", "sin", "position_ids", "unsqueeze_dim")
    if not has_position and names != ("q", "k", "cos", "sin", "unsqueeze_dim"):
        return
    defaults = (None, 1) if has_position else (1,)
    if any(p.kind != p.POSITIONAL_OR_KEYWORD for p in params):
        return
    if tuple(p.default for p in params) != (inspect.Parameter.empty,) * 4 + defaults:
        return

    def dispatch(q, k, cos, sin, unsqueeze_dim):
        if (
            not torch.compiler.is_compiling()
            and not torch.jit.is_tracing()
            and torch.is_inference_mode_enabled()
            and not torch.is_grad_enabled()
            and type(unsqueeze_dim) is int and unsqueeze_dim == 1
            and type(q) is torch.Tensor and q.device.type == "npu"
            and q.dtype == torch.bfloat16 and q.ndim == 4 and q.shape[2] == 1
            and type(k) is torch.Tensor and type(cos) is torch.Tensor and type(sin) is torch.Tensor
            and getattr(owner, "rotate_half", None) is rotate
        ):
            return try_rope(q, k, cos, sin)
        return None

    if has_position:
        @wraps(original)
        def apply_rotary_pos_emb(q, k, cos, sin, position_ids = None, unsqueeze_dim = 1):
            if position_ids is None:
                result = dispatch(q, k, cos, sin, unsqueeze_dim)
                if result is not None:
                    return result
            return original(q, k, cos, sin, position_ids, unsqueeze_dim)
    else:
        @wraps(original)
        def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim = 1):
            result = dispatch(q, k, cos, sin, unsqueeze_dim)
            if result is not None:
                return result
            return original(q, k, cos, sin, unsqueeze_dim)

    apply_rotary_pos_emb._unsloth_pto_rope = True
    if wrapped:
        # Rebuild only the fallback. Require the same dispatcher implementation
        # and never replace an override installed on an individual layer.
        try:
            updated = type(decorate("rotary_pos_emb")(apply_rotary_pos_emb)).forward
        except (AttributeError, TypeError, ValueError):
            return
        if getattr(updated, "__code__", None) is forward.__code__:
            patch_function(type(exported), "forward", updated, store_original = False)
        return
    name = "apply_rotary_pos_emb"
    if not patch_function(owner, name, apply_rotary_pos_emb, store_original = False):
        return
    if owner is not modeling:
        if not patch_function(modeling, name, apply_rotary_pos_emb, store_original = False):
            owner.apply_rotary_pos_emb = original


def patch_ascend_pto_rope(phase = "post_compile"):
    if phase != "post_compile" or os.environ.get("UNSLOTH_PTO_ROPE") != "1":
        return
    if (
        os.environ.get("UNSLOTH_COMPILE_DISABLE") != "1"
        or not common.UNSLOTH_COMPILE_DISABLE
        or common.UNSLOTH_COMPILE_DISABLE_PARTIAL
    ):
        return
    from unsloth_zoo.device_type import DEVICE_TYPE

    if DEVICE_TYPE != "npu":
        return
    try:
        from unsloth_pto_rope import try_rope
    except (ImportError, OSError):
        return
    for family in ("qwen3", "qwen2", "llama"):
        modeling = sys.modules.get(f"transformers.models.{family}.modeling_{family}")
        if modeling is not None:
            _install(modeling, try_rope)


common.TEMPORARY_PATCHES.append(patch_ascend_pto_rope)
