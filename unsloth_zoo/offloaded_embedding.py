# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Host-RAM embedding lookup as one opaque op; inference only: no autograd, skips the module's forward hooks."""

from typing import Optional

import torch

__all__ = ["offloaded_embedding"]

_OP_NAME = "unsloth_zoo::offloaded_embedding"


def _offloaded_embedding_impl(
    input_ids: torch.Tensor,
    weight: torch.Tensor,
    padding_idx: Optional[int] = None,
    scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    # A non_blocking copy into the CPU can be read before it lands.
    ids = input_ids.to(weight.device)
    rows = torch.nn.functional.embedding(ids, weight, padding_idx)
    if scale is not None:
        rows = rows * scale.to(device = weight.device, dtype = weight.dtype)
    return rows.to(input_ids.device)


def _register():
    custom_op = getattr(getattr(torch, "library", None), "custom_op", None)
    if custom_op is None:
        return None
    # cudagraph_unsafe keeps the lookup out of the CUDA graph, where ids may not be copied back yet.
    tag = getattr(torch._C.Tag, "cudagraph_unsafe", None)
    attempts = ([dict(tags = (tag,))] if tag is not None else []) + [dict()]
    for kwargs in attempts:
        try:
            op = custom_op(_OP_NAME, mutates_args = (), **kwargs)(_offloaded_embedding_impl)
            break
        except Exception:
            continue
    else:
        try:
            return torch.ops.unsloth_zoo.offloaded_embedding
        except Exception:
            return None

    @op.register_fake
    def _(input_ids, weight, padding_idx = None, scale = None):
        return input_ids.new_empty((*input_ids.shape, weight.shape[-1]), dtype = weight.dtype)

    return op


offloaded_embedding = _register()
