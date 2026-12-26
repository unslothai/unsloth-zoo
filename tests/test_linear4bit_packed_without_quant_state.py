# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import pytest

# A bare torch import on a torch-less runner aborts the session.
torch = pytest.importorskip("torch")

from unsloth_zoo.temporary_patches import bitsandbytes as bnb_patch


class _FakeLinear4bit(torch.nn.Module):

    def __init__(self, weight, bias = None, out_features = 5120, in_features = 5120):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad = False)
        self.bias = bias
        self.out_features = out_features
        self.in_features = in_features
        self.quant_state = None
        self.quant_storage = torch.uint8
        self.compute_type_is_set = True
        self.compute_dtype = None


def _packed_weight(n_bytes = 8192):
    return torch.zeros((n_bytes, 1), dtype = torch.uint8)


def _real_bitsandbytes():
    """zoo's stub bitsandbytes passes importorskip but cannot be patched."""
    bitsandbytes = pytest.importorskip("bitsandbytes")
    from unsloth_zoo.stubs.bitsandbytes_stub import real_bitsandbytes_available
    if not real_bitsandbytes_available():
        pytest.skip("bitsandbytes is the unsloth_zoo stub on this host")
    return bitsandbytes


def _patched_forward():
    bitsandbytes = _real_bitsandbytes()
    bnb_patch.patch_bitsandbytes_linear4bit_forward()
    forward = bitsandbytes.nn.modules.Linear4bit.forward
    forward = getattr(forward, "__wrapped__", forward)
    # Else a silently failed patch tests upstream forward.
    assert forward.__module__ == "unsloth_zoo.temporary_patches.bitsandbytes"
    return forward


def test_packed_weight_without_quant_state_raises_instead_of_a_shape_error():
    forward = _patched_forward()
    module = _FakeLinear4bit(_packed_weight(15728640), out_features = 6144, in_features = 5120)
    x = torch.zeros(8, 5120, dtype = torch.float16)
    with pytest.raises(RuntimeError) as excinfo:
        forward(module, x)
    message = str(excinfo.value)
    assert "quant_state" in message
    assert "PACKED" in message
    assert "mat1 and mat2 shapes cannot be multiplied" not in message


def test_error_message_names_the_transformers_window_when_installed(monkeypatch):
    monkeypatch.setattr(
        bnb_patch, "_transformers_drops_prequantized_quant_state", lambda: True
    )
    monkeypatch.setattr(
        bnb_patch, "_composite_renaming_repair_installed", lambda: False
    )
    message = bnb_patch._packed_weight_without_quant_state_error(_FakeLinear4bit(_packed_weight()))
    assert "5.4.0" in message and "5.5.4" in message
    assert "#45567" in message
    assert "before regenerating anything" in message
    assert "does need rebuilding" in message
    # 4.57.6 lacks qwen3_5, so don't suggest 4.57.
    _, _, advice = message.partition("fixed by PR #45567 in 5.6.0.")
    assert advice, "the advice section moved; this assertion no longer reads it"
    assert "4.57" not in advice
    assert "most likely" in message


def test_error_message_stays_generic_outside_the_window(monkeypatch):
    monkeypatch.setattr(
        bnb_patch, "_transformers_drops_prequantized_quant_state", lambda: False
    )
    message = bnb_patch._packed_weight_without_quant_state_error(_FakeLinear4bit(_packed_weight()))
    assert "absmax" in message
    assert "#45567" not in message


@pytest.mark.parametrize(
    "version,expected",
    [
        ("5.3.0", False),
        ("5.4.0", True),
        ("5.5.0", True),
        ("5.5.4", True),
        ("5.6.0", False),
        ("5.17.0", False),
        ("4.57.6", False),
    ],
)
def test_defect_window_predicate(monkeypatch, version, expected):
    import importlib.metadata as _md

    real = _md.version
    monkeypatch.setattr(
        _md, "version", lambda name: version if name == "transformers" else real(name)
    )
    assert bnb_patch._transformers_drops_prequantized_quant_state() is expected


def test_predicate_never_raises_without_transformers(monkeypatch):
    import importlib.metadata as _md
    import sys

    def _boom(name):
        raise _md.PackageNotFoundError(name)

    monkeypatch.setattr(_md, "version", _boom)
    monkeypatch.delitem(sys.modules, "transformers", raising = False)
    assert bnb_patch._installed_transformers_version() == "unknown"
    assert bnb_patch._transformers_drops_prequantized_quant_state() is False


def test_version_falls_back_to_an_already_imported_transformers(monkeypatch):
    import importlib.metadata as _md
    import sys
    import types

    def _boom(name):
        raise _md.PackageNotFoundError(name)

    monkeypatch.setattr(_md, "version", _boom)
    fake = types.ModuleType("transformers")
    fake.__version__ = "5.5.4"
    monkeypatch.setitem(sys.modules, "transformers", fake)
    assert bnb_patch._installed_transformers_version() == "5.5.4"
    assert bnb_patch._transformers_drops_prequantized_quant_state() is True


def test_unquantized_layer_still_falls_through():
    forward = _patched_forward()
    module = _FakeLinear4bit(torch.randn(16, 8), out_features = 16, in_features = 8)
    out = forward(module, torch.randn(3, 8))
    assert tuple(out.shape) == (3, 16)


def test_a_packed_one_by_one_weight_is_not_mistaken_for_a_scalar_layer():
    forward = _patched_forward()
    packed = _FakeLinear4bit(
        torch.zeros((1, 1), dtype = torch.uint8), out_features = 1, in_features = 1,
    )
    with pytest.raises(RuntimeError) as excinfo:
        forward(packed, torch.zeros(4, 1, dtype = torch.float16))
    assert "quant_state" in str(excinfo.value)

    scalar = _FakeLinear4bit(torch.randn(1, 1), out_features = 1, in_features = 1)
    assert tuple(forward(scalar, torch.randn(4, 1)).shape) == (4, 1)


@pytest.mark.parametrize("in_features,itemsize", [(2, 1), (4, 2), (8, 4)])
def test_packed_blob_whose_rows_equal_out_features_is_still_caught(in_features, itemsize):
    """Packed rows equal out_features when in_features == 2 * itemsize."""
    forward = _patched_forward()
    out_features = 16
    packed = torch.zeros((out_features * in_features // (2 * itemsize), 1), dtype = torch.uint8)
    assert packed.shape[0] == out_features, "this test is pointless unless they coincide"
    module = _FakeLinear4bit(packed, out_features = out_features, in_features = in_features)
    with pytest.raises(RuntimeError) as excinfo:
        forward(module, torch.zeros(3, in_features, dtype = torch.float16))
    assert "mat1 and mat2 shapes cannot be multiplied" not in str(excinfo.value)
    assert "quant_state" in str(excinfo.value)


def test_unquantized_linear4bit_with_one_input_feature_is_not_accused():
    bnb = _real_bitsandbytes()
    bnb_patch.patch_bitsandbytes_linear4bit_forward()
    module = bnb.nn.Linear4bit(1, 16)
    # Fails loudly if bnb quantizes on CPU.
    assert getattr(module.weight, "quant_state", None) is None
    out = module(torch.randn(4, 1))
    assert tuple(out.shape) == (4, 16)
