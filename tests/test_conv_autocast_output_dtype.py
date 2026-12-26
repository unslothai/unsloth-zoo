# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch

from unsloth_zoo.compiler import _dtype_safe_forward

_CONVS = [
    (torch.nn.Conv1d, (2, 3, 16)),
    (torch.nn.Conv2d, (2, 3, 8, 8)),
    (torch.nn.Conv3d, (2, 3, 4, 4, 4)),
    (torch.nn.ConvTranspose1d, (2, 3, 16)),
    (torch.nn.ConvTranspose2d, (2, 3, 8, 8)),
]


def _wrapped(cls, weight_dtype):
    torch.manual_seed(0)
    conv = cls(3, 4, 3).to(weight_dtype)
    stock = cls.forward
    forward = _dtype_safe_forward(stock, True, False)
    return conv, stock, forward


@pytest.mark.parametrize("cls,shape", _CONVS)
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_autocast_output_matches_stock_dtype_and_values(cls, shape, weight_dtype):
    conv, stock, forward = _wrapped(cls, weight_dtype)
    x = torch.randn(*shape)
    with torch.no_grad(), torch.autocast("cpu", dtype = torch.bfloat16):
        expected = stock(conv, x)
        got = forward(conv, x)
    assert expected.dtype == torch.bfloat16
    assert got.dtype == torch.bfloat16
    assert torch.equal(got, expected)


@pytest.mark.parametrize("cls,shape", _CONVS)
def test_without_autocast_output_follows_input_dtype(cls, shape):
    # no autocast: stock raises here, the wrapper returns the input's dtype
    conv, _, forward = _wrapped(cls, torch.bfloat16)
    with torch.no_grad():
        assert forward(conv, torch.randn(*shape)).dtype == torch.float32
        assert forward(conv, torch.randn(*shape, dtype = torch.bfloat16)).dtype == torch.bfloat16


def test_meta_tensors_still_run():
    conv = torch.nn.Conv2d(3, 4, 3, device = "meta", dtype = torch.bfloat16)
    forward = _dtype_safe_forward(torch.nn.Conv2d.forward, True, False)
    out = forward(conv, torch.empty(1, 3, 8, 8, device = "meta"))
    assert out.device.type == "meta" and out.dtype == torch.float32


def test_skipped_device_types_are_exactly_the_ones_autocast_rejects():
    import warnings
    from unsloth_zoo.compiler import _NO_AUTOCAST_DEVICE_TYPES, _no_autocast_device_types

    assert set(_NO_AUTOCAST_DEVICE_TYPES) == set(_no_autocast_device_types())
    assert "meta" in _NO_AUTOCAST_DEVICE_TYPES and "mkldnn" in _NO_AUTOCAST_DEVICE_TYPES
    assert "cpu" not in _NO_AUTOCAST_DEVICE_TYPES and "cuda" not in _NO_AUTOCAST_DEVICE_TYPES
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "mkldnn" is deprecated
        for name in _NO_AUTOCAST_DEVICE_TYPES:
            with pytest.raises(RuntimeError):
                torch.is_autocast_enabled(name)


def test_fp16_autocast_with_bf16_weight_returns_fp16():
    conv, _, forward = _wrapped(torch.nn.Conv1d, torch.bfloat16)
    with torch.no_grad(), torch.autocast("cpu", dtype = torch.float16):
        assert forward(conv, torch.randn(2, 3, 16, dtype = torch.float16)).dtype == torch.float16


def test_float64_conv_under_autocast_keeps_float64():
    # Autocast leaves float64 ops alone; the wrapper must not lower their result.
    conv = torch.nn.Conv2d(3, 4, 3).double()
    forward = _dtype_safe_forward(torch.nn.Conv2d.forward, True, False)
    x = torch.randn(1, 3, 8, 8, dtype = torch.float64)
    with torch.no_grad(), torch.autocast("cpu", dtype = torch.bfloat16):
        stock = torch.nn.Conv2d.forward(conv, x)
        out = forward(conv, x)
    assert stock.dtype == out.dtype == torch.float64
    assert torch.equal(out, stock)


def test_complex_conv_under_autocast_keeps_complex():
    conv = torch.nn.Conv1d(2, 2, 3).to(torch.complex64)
    forward = _dtype_safe_forward(torch.nn.Conv1d.forward, True, False)
    x = torch.randn(1, 2, 8, dtype = torch.complex64)
    with torch.no_grad(), torch.autocast("cpu", dtype = torch.bfloat16):
        stock = torch.nn.Conv1d.forward(conv, x)
        out = forward(conv, x)
    assert stock.dtype == out.dtype == torch.complex64
    assert torch.equal(out, stock)
