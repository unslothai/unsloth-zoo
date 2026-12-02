# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""A packed expert stack offload_layers evicted (its data an empty placeholder, its bytes in the swapper's host copy)
must survive Module.state_dict(), deepcopy and pickling: state_dict detaches every param (Trainer checkpoints, LoRA
saves), and detach() / __deepcopy__ / __reduce_ex__ rebuilt the stack through its constructor, which refuses the
placeholder. Covers every packed format, plus a subclass with its own constructor checks (as Unsloth's GGUF stacks)."""

import copy
import io

import pytest
import torch
import torch.nn as nn

import unsloth_zoo.packed_experts as pe
from unsloth_zoo.mxfp4_dequant import Mxfp4ExpertParam


class _StrictExpertParam(pe._PackedExpertParam):
    """Toy format whose constructor, like Unsloth's GGUF stacks, refuses anything but a (E, N, K) uint8 stack."""

    packed_format = "toy_strict"

    def __new__(cls, data, requires_grad = False, **kwargs):
        if data.dtype != torch.uint8 or data.dim() != 3:
            raise ValueError("toy stack must be uint8 (E, N, K)")
        return super().__new__(cls, data, requires_grad, **kwargs)

    def packed_dims(self):
        return tuple(self.data.shape)


def _rows():
    return torch.randn(2, 32, 64, generator = torch.Generator().manual_seed(0))


def _fp8_block():
    codes = torch.randint(0, 255, (2, 32, 64), dtype = torch.uint8)
    return pe.Fp8BlockExpertParam(codes, packed_scales = torch.rand(2, 1, 1), packed_block = (32, 64))


def _strict():
    return _StrictExpertParam(torch.randint(0, 255, (2, 32, 64), dtype = torch.uint8), packed_scales = torch.rand(2, 32))


_MAKERS = {
    "nvfp4": lambda: pe.quantize_experts_nvfp4(_rows()),
    "mxfp8": lambda: pe.quantize_experts_mxfp8(_rows()),
    "mxfp4": lambda: pe.quantize_experts_mxfp4(_rows()),
    "fp8_block": _fp8_block,
    "own_strict_ctor": _strict,
}


def _evict(p):
    # What BlockSwap's evict leaves.
    p.data = torch.empty(0, dtype = p.data.dtype)
    return p


def _meta(p):
    keep = {"_original_shape", "packed_transposed", "packed_dtype", "packed_global_mode", "packed_block",
            "mxfp4_transposed", "mxfp4_dtype"}
    return {k: v for k, v in p.__dict__.items() if k in keep}


def _same_shell(a, b):
    assert type(a) is type(b)
    assert a.numel() == 0 and a.dim() < 3
    assert _meta(a) == _meta(b)
    scales = "mxfp4_scales" if isinstance(b, Mxfp4ExpertParam) else "packed_scales"
    assert torch.equal(getattr(a, scales), getattr(b, scales))


@pytest.mark.parametrize("fmt", list(_MAKERS))
def test_evicted_stack_survives_state_dict_deepcopy_and_pickle(fmt):
    p = _MAKERS[fmt]()
    m = nn.Module()
    m.w = _evict(p)
    sd = m.state_dict()
    _same_shell(sd["w"], p)

    m2 = copy.deepcopy(m)
    _same_shell(m2.w, p)
    scales = "mxfp4_scales" if isinstance(p, Mxfp4ExpertParam) else "packed_scales"
    assert getattr(m2.w, scales).data_ptr() != getattr(p, scales).data_ptr()

    buf = io.BytesIO()
    torch.save(p, buf)
    buf.seek(0)
    _same_shell(torch.load(buf, weights_only = False), p)


@pytest.mark.parametrize("fmt", list(_MAKERS))
def test_resident_stack_still_rebuilds(fmt):
    p = _MAKERS[fmt]()
    d = p.detach()
    assert type(d) is type(p) and torch.equal(d.data, p.data)
    c = copy.deepcopy(p)
    assert type(c) is type(p) and torch.equal(c.data, p.data) and c.data_ptr() != p.data_ptr()
