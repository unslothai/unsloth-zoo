# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""torch.multinomial's one-draw path, argmax(p / q) with q ~ Exp(1), using a vectorized log1p."""

import functools
import os

import torch

__all__ = [
    "fast_multinomial_ok",
    "install",
    "ENGAGED",
]

ENGAGED = [0]

_MIN_NUMEL = 4096
_CHECKED = [None]


def _enabled():
    return os.environ.get("UNSLOTH_CPU_FAST_MULTINOMIAL", "1") != "0"


def _exponential(shape, dtype, generator):
    """Exp(1) as torch's CPU exponential_ forms it: -log1p(-u) with u a float64 uniform, then cast."""
    # Explicit device: torch.set_default_device may name a device that is not the input's.
    u = torch.rand(shape, dtype = torch.float64, device = "cpu", generator = generator)
    return torch.log1p(u.neg_()).neg_().to(dtype)


def fast_multinomial_ok():
    if _CHECKED[0] is None:
        ok = True
        try:
            for shape in ((1, 37), (2, 151936)):
                a = torch.Generator(device = "cpu").manual_seed(3407)
                b = torch.Generator(device = "cpu").manual_seed(3407)
                q = torch.empty(shape, dtype = torch.float32, device = "cpu").exponential_(generator = a)
                r = _exponential(shape, torch.float32, b)
                if not torch.equal(q, r) or not torch.equal(a.get_state(), b.get_state()):
                    ok = False
                    break
        except Exception:
            ok = False
        _CHECKED[0] = ok
    return _CHECKED[0]


def _wrap(original):
    @functools.wraps(original)
    def multinomial(input, num_samples, replacement = False, *, generator = None, out = None):
        # is_compiling comes first: a shape test ahead of it would add a guard under torch.compile.
        if (
            not torch.compiler.is_compiling()
            and out is None
            and type(num_samples) is int
            and num_samples == 1
            and type(replacement) is bool
            and type(input) is torch.Tensor
            and input.device.type == "cpu"
            and input.dtype == torch.float32
            and input.dim() in (1, 2)
            and input.numel() >= _MIN_NUMEL
            and input.is_contiguous()
            and not input.requires_grad
            and _enabled()
            and fast_multinomial_ok()
        ):
            # Inputs failing torch's own checks go to torch, before any draw, so the error is its own.
            low, high = torch.aminmax(input)
            sums = input.sum(-1)
            if bool(low >= 0) and bool(high < float("inf")) and not bool((sums == 0).any()):
                q = _exponential(input.shape, input.dtype, generator)
                ENGAGED[0] += 1
                return torch.div(input, q, out = q).argmax(-1, keepdim = True)
        return original(input, num_samples, replacement, generator = generator, out = out)

    multinomial._unsloth_cpu_fast_multinomial = True
    multinomial._unsloth_original = original
    return multinomial


def install():
    current = torch.multinomial
    if getattr(current, "_unsloth_cpu_fast_multinomial", False):
        return True
    if not _enabled() or not fast_multinomial_ok():
        return False
    torch.multinomial = _wrap(current)
    return True
