# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""Packed expert stack copy_ (load_state_dict):
1. A source of another encoding with the same bytes per row (GGUF IQ4_NL into Q4_0, both 18 bytes per 32 columns)
   is refused: copying the bytes but keeping the destination's type decodes wrong, finite weights.
2. Scales are written in place, so a detached snapshot taken before the copy (state_dict(), which shares the codes)
   decodes the copied codes with the copied scales, not the old ones (MXFP8: a 2^7 scale gap)."""

import pytest
import torch
import torch.nn as nn

import unsloth_zoo.packed_experts as pe


class _TypedExpertParam(pe._PackedExpertParam):
    """Toy GGUF-like format: one fp32 scale per row, codes read as int8 or uint8 by `code_type` (same bytes)."""

    packed_format = "toy_typed"

    def __new__(cls, data, requires_grad = False, code_type = None, **kwargs):
        if isinstance(data, _TypedExpertParam):
            code_type = data.code_type if code_type is None else code_type
        param = super().__new__(cls, data, requires_grad, **kwargs)
        param.code_type = code_type
        return param

    def packed_dims(self):
        return tuple(self.data.shape)

    def _init_kwargs(self):
        kwargs = super()._init_kwargs()
        kwargs["code_type"] = self.code_type
        return kwargs

    def _decode(self, codes, scales, glob, dtype, transpose, token_counts, out = None):
        view = codes.view(torch.int8) if self.code_type == "int8" else codes
        dense = (view.to(torch.float32) * scales[..., None]).to(dtype)
        return dense.transpose(-2, -1).contiguous() if transpose else dense


def _typed(code_type, seed):
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 256, (2, 4, 64), dtype = torch.uint8, generator = g)
    return _TypedExpertParam(codes, packed_scales = torch.rand(2, 4, generator = g), code_type = code_type)


def test_copy_refuses_another_encoding_with_the_same_bytes():
    src, dst = _typed("int8", 0), _typed("uint8", 1)
    with pytest.raises(RuntimeError, match = "different layouts"):
        dst.copy_(src)
    m = nn.Module()
    m.w = _typed("uint8", 2)
    with pytest.raises(RuntimeError, match = "different layouts"):
        m.load_state_dict({"w": src})
    same = _typed("int8", 3)
    same.copy_(src)
    assert torch.equal(same.dequantize(torch.float32), src.dequantize(torch.float32))


def _mxfp8(exp, seed):
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 0x70, (2, 4, 64), dtype = torch.uint8, generator = g)
    return pe.Mxfp8ExpertParam(codes, packed_scales = torch.full((2, 4, 2), exp, dtype = torch.uint8))


def _nvfp4(seed):
    return pe.quantize_experts_nvfp4(torch.randn(2, 32, 64, generator = torch.Generator().manual_seed(seed)))


def _mxfp4(seed):
    return pe.quantize_experts_mxfp4(torch.randn(2, 32, 64, generator = torch.Generator().manual_seed(seed)))


@pytest.mark.parametrize("make", [lambda s: _mxfp8(127 - 7 * s, s), _nvfp4, _mxfp4], ids = ["mxfp8", "nvfp4", "mxfp4"])
def test_snapshot_decodes_the_copied_value(make):
    m = nn.Module()
    m.w = make(0)
    snap = m.state_dict()["w"]
    assert snap.data_ptr() == m.w.data_ptr()
    src = make(1)
    m.load_state_dict({"w": src})
    want = src.dequantize(torch.float32)
    assert torch.equal(m.w.dequantize(torch.float32), want)
    assert torch.equal(snap.dequantize(torch.float32), want)
