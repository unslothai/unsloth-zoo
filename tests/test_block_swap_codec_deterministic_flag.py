# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""The block swap encoder never flips the process-wide torch.use_deterministic_algorithms flag (it is global, so a
training thread running meanwhile would lose determinism); under strict mode it still encodes bit exactly."""

import importlib.util
import os

import pytest
import torch

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "block_swap_codec_det_flag_under_test", os.path.join(_HERE, "unsloth_zoo", "block_swap_codec.py")
)
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)


def _weights(words, seed = 0, scale = 0.02):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(words, generator = g) * scale).to(torch.bfloat16).view(torch.uint8).clone()


def _devices():
    out = ["cpu"]
    if torch.cuda.is_available():
        out.append("cuda")
    return out


@pytest.fixture
def strict(monkeypatch):
    previous = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    torch.use_deterministic_algorithms(True)
    calls = []
    real = torch.use_deterministic_algorithms
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda *a, **k: calls.append((a, k)) or real(*a, **k))
    yield calls
    real(previous[0], warn_only = previous[1])


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("fmt, kind", [("v1", "bf16"), ("huff", "bf16"), ("huff", "bytes")])
def test_encode_never_flips_the_global_deterministic_flag(monkeypatch, strict, device, fmt, kind):
    monkeypatch.setenv("UNSLOTH_BLOCK_SWAP_CODEC", fmt)
    raw = _weights(3 * C.GROUP)
    enc = C.encode_region(raw, chunk = C.GROUP, max_ratio = 10.0, max_escape_fraction = 1.0, device = device,
                          kind = kind)
    assert enc is not None
    parts, codec = enc
    blob = torch.zeros(codec.nbytes, dtype = torch.uint8)
    C.write_parts(blob, parts)
    assert strict == [], strict
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.equal(C.decode_region_cpu(codec, blob), raw)
