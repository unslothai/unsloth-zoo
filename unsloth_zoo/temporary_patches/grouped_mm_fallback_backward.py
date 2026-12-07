# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Opaque backward for the grouped_mm fallback op of transformers 5.3-5.22 (5.23+ ships one): its offs.tolist() loop breaks torch.compile."""

import torch

from .common import TEMPORARY_PATCHES

__all__ = ["patch_transformers_grouped_mm_fallback_backward"]

_PATCHED = [False]


def _fallback_backward_impl(input, weight, offs, grad_output):
    grad_input = torch.zeros_like(input)
    grad_weight = torch.zeros_like(weight)
    start = 0
    for i, end in enumerate(offs.tolist()):
        if start == end:
            continue
        torch.mm(grad_output[start:end], weight[i].T, out = grad_input[start:end])
        torch.mm(input[start:end].T, grad_output[start:end], out = grad_weight[i])
        start = end
    return grad_input, grad_weight
pass


def _fallback_backward_fake(input, weight, offs, grad_output):
    return torch.empty_like(input), torch.empty_like(weight)
pass


def _setup_context(ctx, inputs, output):
    input, weight, offs = inputs
    ctx.save_for_backward(input, weight, offs)
pass


def _backward(ctx, grad_output):
    input, weight, offs = ctx.saved_tensors
    grad_input, grad_weight = torch.ops.unsloth_zoo.grouped_mm_fallback_backward(input, weight, offs, grad_output)
    return grad_input, grad_weight, None
pass


def _has_op(namespace, name):
    try:
        return hasattr(getattr(torch.ops, namespace), name)
    except Exception:
        return False
pass


def patch_transformers_grouped_mm_fallback_backward():
    if _PATCHED[0]:
        return True
    try:
        import transformers.integrations.moe  # noqa: F401  (registers transformers::grouped_mm_fallback)
    except Exception:
        pass
    if not _has_op("transformers", "grouped_mm_fallback"):
        return False
    if _has_op("transformers", "grouped_mm_fallback_backward"):
        return False  # transformers >= 5.23 ships an opaque backward
    try:
        if not _has_op("unsloth_zoo", "grouped_mm_fallback_backward"):
            torch.library.custom_op(
                "unsloth_zoo::grouped_mm_fallback_backward",
                _fallback_backward_impl,
                mutates_args = (),
                schema = "(Tensor input, Tensor weight, Tensor offs, Tensor grad_output) -> (Tensor, Tensor)",
            )
            torch.library.register_fake("unsloth_zoo::grouped_mm_fallback_backward", _fallback_backward_fake)
        torch.library.register_autograd(
            "transformers::grouped_mm_fallback", _backward, setup_context = _setup_context,
        )
    except Exception:
        return False
    _PATCHED[0] = True
    return True
pass
TEMPORARY_PATCHES.append(patch_transformers_grouped_mm_fallback_backward)
