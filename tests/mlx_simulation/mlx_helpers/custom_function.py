# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import torch


def make_custom_function(primal_fn):

    class _MLXCustom:
        def __init__(self, primal):
            self.primal_fn = primal
            self.vjp_fn = None

        def vjp(self, vjp_fn):
            self.vjp_fn = vjp_fn
            return vjp_fn

        def __call__(self, *primals):
            outer = self
            primal_fn = self.primal_fn

            class _AG(torch.autograd.Function):
                @staticmethod
                def forward(ctx, *primals_):
                    out = primal_fn(*primals_)
                    ctx.save_for_backward(*[
                        p for p in primals_ if isinstance(p, torch.Tensor)
                    ])
                    ctx._mlx_outputs = out
                    if isinstance(out, (tuple, list)):
                        return tuple(out)
                    return out

                @staticmethod
                def backward(ctx, *cotangents):
                    if outer.vjp_fn is None:
                        raise RuntimeError(
                            f"mlx-shim: custom_function {primal_fn.__name__!r} "
                            f"has no .vjp() registered."
                        )
                    primals_ = ctx.saved_tensors
                    outputs_ = ctx._mlx_outputs
                    grads = outer.vjp_fn(primals_, cotangents, outputs_)
                    if isinstance(grads, (tuple, list)):
                        return tuple(grads)
                    return (grads,)

            return _AG.apply(*primals)

    return _MLXCustom(primal_fn)
