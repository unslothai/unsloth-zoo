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

"""Dilated causal conv (Qwen4 PLE short conv, transformers >= 5.25) through the Triton dispatch:
the undilated Triton kernel must not run, and `dilation` must survive the hub wrapper."""

import inspect
import os

import pytest
import torch
import torch.nn.functional as F

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

from unsloth_zoo.temporary_patches import gdn_causal_conv1d as gcc  # noqa: E402


def _stock_causal_conv1d_fn(hidden_states, weight, bias = None, activation = None, dilation: int = 1, **kwargs):
    # transformers 5.26 qwen4_moe / qwen4_exp torch fallback.
    _, hidden_size, seq_len = hidden_states.shape
    out = F.conv1d(
        hidden_states.to(weight.dtype), weight = weight.unsqueeze(1), bias = bias,
        padding = (weight.shape[-1] - 1) * dilation, groups = hidden_size, dilation = dilation,
    )[:, :, :seq_len]
    if activation is not None:
        out = F.silu(out)
    return out.to(hidden_states.dtype)


def _inputs(B = 2, D = 8, T = 23, W = 4, seed = 0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, D, T, generator = g)
    w = torch.randn(D, W, generator = g) * 0.5
    b = torch.randn(D, generator = g) * 0.1
    return x, w, b


@pytest.fixture
def fast_eligible(monkeypatch):
    """Stand in for an eligible GPU: the fast path returns the undilated conv, as the kernel does."""
    calls = []

    def fake_fast(x, weight, bias, activation, seq_idx = None):
        calls.append(seq_idx is not None)
        return gcc._causal_conv1d_reference_seq_idx(x, weight, bias, activation, seq_idx)

    monkeypatch.setattr(gcc, "_try_fast", fake_fast)
    return calls


@pytest.mark.parametrize("dilation", [2, 3])
def test_dilated_call_skips_undilated_fast_path(fast_eligible, dilation):
    x, w, b = _inputs()
    dispatch = gcc._make_hub_dispatch(_stock_causal_conv1d_fn)
    out = dispatch(x, w, b, activation = "silu", dilation = dilation)
    ref = _stock_causal_conv1d_fn(x, w, b, activation = "silu", dilation = dilation)
    torch.testing.assert_close(out, ref)
    assert fast_eligible == []


def test_undilated_call_still_uses_fast_path(fast_eligible):
    x, w, b = _inputs()
    dispatch = gcc._make_hub_dispatch(_stock_causal_conv1d_fn)
    out = dispatch(x, w, b, activation = "silu", dilation = 1)
    torch.testing.assert_close(out, _stock_causal_conv1d_fn(x, w, b, activation = "silu"))
    assert fast_eligible == [False]


def test_dilation_survives_hub_named_parameter_filter():
    # transformers' hub wrapper forwards only the implementation's named parameters.
    x, w, b = _inputs()
    dispatch = gcc._make_hub_dispatch(_stock_causal_conv1d_fn)
    names = tuple(inspect.signature(dispatch).parameters)
    kwargs = {k: v for k, v in dict(activation = "silu", dilation = 3).items() if k in names}
    out = dispatch(x, w, b, **kwargs)
    torch.testing.assert_close(out, _stock_causal_conv1d_fn(x, w, b, activation = "silu", dilation = 3))


def test_dilation_through_transformers_hub_decorator():
    hub = pytest.importorskip("transformers.integrations.hub_kernels")
    decorator = getattr(hub, "use_kernel_func_from_hub_with_fallback", None)
    if decorator is None:
        pytest.skip(reason = "transformers < 5.15 has no use_kernel_func_from_hub_with_fallback decorator to wrap")
    fn = gcc._hub_gdn_function(decorator("causal_conv1d_fn", "causal_conv1d"), _stock_causal_conv1d_fn)
    x, w, b = _inputs()
    out = fn(x, w, b, activation = "silu", dilation = 3)
    torch.testing.assert_close(out, _stock_causal_conv1d_fn(x, w, b, activation = "silu", dilation = 3))


@pytest.mark.parametrize("dilation", [1, 3])
def test_seq_idx_dilated_reference_matches_per_document_conv(fast_eligible, dilation):
    x, w, b = _inputs(B = 2, T = 23)
    lengths = [[9, 14], [23]]
    seq_idx = torch.stack([
        torch.repeat_interleave(torch.arange(len(r)), torch.tensor(r)) for r in lengths
    ]).to(torch.int32)
    dispatch = gcc._make_hub_dispatch(_stock_causal_conv1d_fn)
    out = dispatch(x, w, b, activation = "silu", seq_idx = seq_idx, dilation = dilation)
    ref = torch.empty_like(x)
    for row, r in enumerate(lengths):
        start = 0
        for n in r:
            ref[row:row + 1, :, start:start + n] = _stock_causal_conv1d_fn(
                x[row:row + 1, :, start:start + n], w, b, activation = "silu", dilation = dilation,
            )
            start += n
    torch.testing.assert_close(out, ref, rtol = 1e-5, atol = 1e-5)
    assert fast_eligible == ([True] if dilation == 1 else [])


def test_legacy_fallback_accepts_dilation():
    x, w, b = _inputs()
    out = gcc._legacy_causal_conv1d_fn(x, w, b, "silu", dilation = 3)
    torch.testing.assert_close(out, _stock_causal_conv1d_fn(x, w, b, activation = "silu", dilation = 3))
