# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import sys
import types

import pytest
import torch

from unsloth_zoo.gguf_kernels import GGML_BLOCK, GGML_TYPE_NAMES, dequantize_gguf, dequantize_reference, gguf_grouped_mm, gguf_linear, ops

_KINDS = sorted(set(GGML_BLOCK) - set(ops._PASSTHROUGH))


@pytest.fixture
def unsloth_decoder(monkeypatch):
    module = pytest.importorskip("unsloth.kernels.gguf_reference")
    monkeypatch.setitem(sys.modules, "unsloth.kernels.gguf_reference", module)
    calls, real = [], module.dequantize_gguf
    monkeypatch.setattr(module, "dequantize_gguf", lambda *args, **kwargs: calls.append(args[1]) or real(*args, **kwargs))
    return calls


def _packed(kind, rows, cols):
    values, size = GGML_BLOCK[kind]
    return torch.randint(0, 256, (rows, cols // values * size), dtype = torch.uint8, generator = torch.Generator().manual_seed(kind))


def _bits(x):
    return torch.where(x.isnan(), torch.zeros_like(x), x).view(torch.int32 if x.dtype == torch.float32 else torch.int16)


@pytest.mark.parametrize("kind", _KINDS, ids = [GGML_TYPE_NAMES[k] for k in _KINDS])
def test_unpacks_with_unsloths_decoder_to_the_same_bits(unsloth_decoder, kind):
    packed = _packed(kind, 24, 512)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        want = dequantize_reference(packed, kind, (24, 512), dtype)
        got = dequantize_gguf(packed, kind, (24, 512), dtype)
        assert got.dtype == dtype and torch.equal(got.isnan(), want.isnan())
        assert torch.equal(_bits(got), _bits(want))
    assert unsloth_decoder == [kind] * 3


def test_large_weights_are_unpacked_in_pieces(unsloth_decoder, monkeypatch):
    kind, shape = ops.T.Q4_K, (3, 20, 512)
    packed = _packed(kind, 60, 512)
    want = dequantize_reference(packed, kind, shape, torch.bfloat16)
    for values, pieces in ((30 * 512, 1), (8 * 512, 4), (1, 60)):
        monkeypatch.setattr(ops, "_TORCH_UNPACK_VALUES", values)
        unsloth_decoder.clear()
        assert torch.equal(_bits(dequantize_gguf(packed, kind, shape, torch.bfloat16)), _bits(want))
        assert len(unsloth_decoder) == pieces


def test_linear_and_expert_products_unpack_the_same_way(unsloth_decoder):
    kind, x = ops.T.Q8_0, torch.randn(6, 512, requires_grad = True)
    packed = torch.cat([_packed(kind, 32, 512).roll(i, 0) for i in range(3)])
    packed[:, 1::34] = 0x0C  # finite scales
    gguf_linear(x, packed[:32], kind, (32, 512)).sum().backward()
    assert x.grad is not None and len(unsloth_decoder) == 2  # forward and backward
    gguf_grouped_mm(x.detach(), packed, kind, (3, 32, 512), torch.tensor([2, 3, 1]))
    assert len(unsloth_decoder) > 2


def test_every_layer_of_a_chain_uses_unsloths_decoder(unsloth_decoder, monkeypatch):
    monkeypatch.setattr(ops, "dequantize_reference", lambda *args, **kwargs: pytest.fail("took the slow way"))
    monkeypatch.setattr(ops, "_TORCH_UNPACK_VALUES", 100 * 512)
    kinds = [kind for kind in _KINDS if 512 % GGML_BLOCK[kind][0] == 0]
    x = start = torch.randn(4, 512, requires_grad = True)
    for kind in kinds:
        x = gguf_linear(x, _packed(kind, 512, 512), kind, (512, 512))
        x = gguf_grouped_mm(x, _packed(kind, 3 * 512, 512), kind, (3, 512, 512), torch.tensor([1, 0, 3]))
        x = torch.nan_to_num(x).clamp(-1, 1)
    forward = list(unsloth_decoder)
    x.sum().backward()
    assert start.grad is not None
    for kind in kinds:
        assert forward.count(kind) >= 6 and unsloth_decoder.count(kind) > forward.count(kind)


def _refuses(*args, **kwargs):
    raise RuntimeError("self.storage_offset() must be divisible by 2")


_OTHER_UNSLOTHS = {
    "missing": None,
    "empty module": types.SimpleNamespace(),
    "no is_supported": types.SimpleNamespace(dequantize_gguf = _refuses),
    "no dequantize_gguf": types.SimpleNamespace(is_supported = lambda kind: True),
    "unknown format": types.SimpleNamespace(is_supported = lambda kind: False),
    "other signature": types.SimpleNamespace(is_supported = lambda kind: True, dequantize_gguf = lambda packed: packed),
    "refuses the weight": types.SimpleNamespace(is_supported = lambda kind: True, dequantize_gguf = _refuses),
}


@pytest.mark.parametrize("name", _OTHER_UNSLOTHS)
def test_works_without_a_usable_unsloth(monkeypatch, name):
    packed = _packed(ops.T.Q4_K, 24, 512)
    want = dequantize_reference(packed, ops.T.Q4_K, (24, 512))
    monkeypatch.setitem(sys.modules, "unsloth.kernels.gguf_reference", _OTHER_UNSLOTHS[name])
    assert torch.equal(_bits(dequantize_gguf(packed, ops.T.Q4_K, (24, 512), torch.float32)), _bits(want))


def test_out_of_memory_is_not_hidden(monkeypatch):
    def decode(*args, **kwargs):
        raise torch.OutOfMemoryError("CUDA out of memory")
    module = types.SimpleNamespace(is_supported = lambda kind: True, dequantize_gguf = decode)
    monkeypatch.setitem(sys.modules, "unsloth.kernels.gguf_reference", module)
    with pytest.raises(torch.OutOfMemoryError):
        dequantize_gguf(_packed(ops.T.Q4_K, 24, 512), ops.T.Q4_K, (24, 512), torch.float32)


@pytest.mark.parametrize("kind", _KINDS, ids = [GGML_TYPE_NAMES[k] for k in _KINDS])
def test_views_and_empty_weights(unsloth_decoder, kind):
    packed = _packed(kind, 5, 512)
    padded = torch.zeros(6, packed.shape[1] + 3, dtype = torch.uint8)
    padded[1:, 3:] = packed
    want = dequantize_reference(packed, kind, (5, 512))
    for view in (padded[1:, 3:], packed.t().contiguous().t(), packed.flatten()):
        got = dequantize_gguf(view, kind, (5, 512), torch.float32)
        assert torch.equal(got.isnan(), want.isnan()) and torch.equal(_bits(got), _bits(want))
    assert unsloth_decoder == [kind] * 3
    assert dequantize_gguf(packed[:0], kind, (0, 512), torch.float32).shape == (0, 512)
