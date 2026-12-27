# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import importlib.util
import sys
import types

import pytest
import torch

# The real 2**31 cap needs a 12 GiB stack; the integer arithmetic is identical.
SMALL_CAP = 4096
BLOCKSIZE = 64


class _QuantState:
    def __init__(self, absmax, shape, code, blocksize, quant_type, dtype, **kwargs):
        self.absmax = absmax
        self.shape = torch.Size(tuple(shape))
        self.code = code
        self.blocksize = blocksize
        self.quant_type = quant_type
        self.dtype = dtype
        # Nested absmax states from separate calls do not concatenate.
        self.nested = bool(kwargs.get("nested", False))


class _Params4bit(torch.Tensor):

    module = None
    quant_state = None

    def __new__(cls, data = None, requires_grad = False, **kwargs):
        if data is None:
            data = torch.empty(0)
        self = torch.Tensor._make_subclass(cls, data, requires_grad)
        self.quant_state = kwargs.get("quant_state")
        return self


class _Recorder:
    """bitsandbytes aborts rather than raises, so tests assert the kernels were never asked."""

    def __init__(self):
        self.quantize = []
        self.dequantize = []

    def clear(self):
        self.quantize.clear()
        self.dequantize.clear()


RECORDER = _Recorder()
_CODE = torch.arange(16, dtype = torch.float32)


def _quantize_4bit(tensor, blocksize = 64, quant_type = "nf4",
                   quant_storage = torch.uint8, compress_statistics = False, **_):
    RECORDER.quantize.append(tensor.numel())
    flat = tensor.reshape(-1).float()
    if flat.numel() % blocksize != 0:
        raise ValueError(f"{flat.numel()} is not a whole number of {blocksize}-blocks")
    blocks = flat.view(-1, blocksize)
    absmax = blocks.abs().amax(dim = 1)
    safe = torch.where(absmax == 0, torch.ones_like(absmax), absmax)
    codes = (torch.round(blocks / safe[:, None] * 7.0) + 8).clamp(0, 15)
    codes = codes.reshape(-1).to(torch.uint8)
    # Two 4-bit weights per byte, high nibble first.
    packed = ((codes[0::2] << 4) | codes[1::2]).contiguous()
    if quant_storage != torch.uint8:
        packed = packed.view(quant_storage)
    state = _QuantState(
        absmax = absmax, shape = tensor.shape, code = _CODE, blocksize = blocksize,
        quant_type = quant_type, dtype = tensor.dtype,
        nested = bool(compress_statistics),
    )
    return packed.reshape(-1, 1), state


def _dequantize_4bit(packed, quant_state = None, **_):
    state = quant_state
    data = packed.reshape(-1)
    RECORDER.dequantize.append(data.numel() * 2 * data.element_size())
    if data.dtype != torch.uint8:
        data = data.view(torch.uint8)
    nibbles = torch.stack([(data >> 4).long(), (data & 0xF).long()], dim = 1).reshape(-1)
    values = (nibbles.float() - 8.0) / 7.0
    blocks = values.view(-1, state.blocksize)
    absmax = state.absmax.float()
    if blocks.shape[0] != absmax.numel():
        raise ValueError(
            f"{blocks.shape[0]} blocks but {absmax.numel()} absmax entries: the "
            f"packed bytes and the absmax were not cut at the same boundary"
        )
    return (blocks * absmax[:, None]).reshape(state.shape).to(state.dtype)


def _install_fake_bitsandbytes(monkeypatch):
    functional = types.ModuleType("bitsandbytes.functional")
    functional.QuantState = _QuantState
    functional.quantize_4bit = _quantize_4bit
    functional.dequantize_4bit = _dequantize_4bit

    nn_module = types.ModuleType("bitsandbytes.nn")
    nn_module.Params4bit = _Params4bit

    root = types.ModuleType("bitsandbytes")
    root.functional = functional
    root.nn = nn_module
    root.__version__ = "0.0.0-test-double"

    for name, module in (("bitsandbytes", root), ("bitsandbytes.functional", functional),
                         ("bitsandbytes.nn", nn_module)):
        monkeypatch.setitem(sys.modules, name, module)
    return root


@pytest.fixture
def M(monkeypatch):
    """A private, package-prefixed copy so reloads don't leak and .common resolves."""
    _install_fake_bitsandbytes(monkeypatch)
    real = pytest.importorskip("unsloth_zoo.temporary_patches.moe_utils_bnb4bit")

    name = "unsloth_zoo.temporary_patches._moe_utils_bnb4bit_cpu_double"
    spec = importlib.util.spec_from_file_location(name, real.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)

    assert module.HAS_BNB, "the stand-in was not picked up; the copy bound something else"
    assert module.Params4bit is _Params4bit
    monkeypatch.setattr(module, "_BNB_MAX_QUANTIZE_NUMEL", SMALL_CAP)
    RECORDER.clear()
    return module


def _stack(experts = 8, out = 16, inp = 64, dtype = torch.bfloat16):
    torch.manual_seed(0)
    return torch.empty(experts, out, inp, dtype = dtype).normal_()


def test_no_single_quantize_call_exceeds_the_cap(M):
    value = _stack(experts = 8)
    assert value.numel() > SMALL_CAP

    param = M._quantize_expert_stack_in_slices(
        value, blocksize = BLOCKSIZE, quant_type = "nf4",
    )
    assert param is not None, "a stack over the cap was not sliced"
    assert len(RECORDER.quantize) > 1, "it went through in one call, so nothing was sliced"
    assert max(RECORDER.quantize) < SMALL_CAP, (
        f"a slice of {max(RECORDER.quantize)} elements still crosses the "
        f"{SMALL_CAP} cap, which is the abort this change exists to avoid"
    )


def test_the_slice_is_the_largest_that_fits(M):
    value = _stack(experts = 8)
    per_expert = value[0].numel()
    expected_per_slice = (SMALL_CAP - 1) // per_expert
    expected_calls = -(-value.shape[0] // expected_per_slice)

    M._quantize_expert_stack_in_slices(value, blocksize = BLOCKSIZE, quant_type = "nf4")
    assert len(RECORDER.quantize) == expected_calls
    assert RECORDER.quantize[0] == expected_per_slice * per_expert


def test_sliced_quantization_is_byte_identical_to_one_call(M):
    value = _stack(experts = 8)
    sliced = M._quantize_expert_stack_in_slices(
        value, blocksize = BLOCKSIZE, quant_type = "nf4",
    )
    whole, whole_state = _quantize_4bit(
        value, blocksize = BLOCKSIZE, quant_type = "nf4",
    )
    assert torch.equal(sliced.data.reshape(-1), whole.reshape(-1))
    assert torch.equal(sliced.quant_state.absmax, whole_state.absmax)
    assert tuple(sliced.quant_state.shape) == tuple(value.shape)
    assert sliced.quant_state.code is _CODE
    assert sliced.quant_state.dtype == value.dtype


def test_sliced_quantization_does_not_nest_absmax(M):
    param = M._quantize_expert_stack_in_slices(
        _stack(experts = 8), blocksize = BLOCKSIZE, quant_type = "nf4",
    )
    assert param.quant_state.nested is False
    assert param.compress_statistics is False


def test_module_is_set_on_the_sliced_param(M):
    owner = object()
    param = M._quantize_expert_stack_in_slices(
        _stack(experts = 8), blocksize = BLOCKSIZE, quant_type = "nf4", module = owner,
    )
    assert param.module is owner


def test_declines_a_one_dimensional_tensor(M):
    assert M._quantize_expert_stack_in_slices(
        torch.zeros(SMALL_CAP * 2, dtype = torch.bfloat16),
        blocksize = BLOCKSIZE, quant_type = "nf4",
    ) is None


def test_declines_an_expert_that_is_not_whole_blocks(M):
    """2 per expert is even, so only the block check can decline."""
    value = torch.zeros(8, 1, 2, dtype = torch.bfloat16)
    per_expert = value[0].numel()
    assert per_expert % BLOCKSIZE != 0 and per_expert % 2 == 0
    assert M._quantize_expert_stack_in_slices(
        value, blocksize = BLOCKSIZE, quant_type = "nf4",
    ) is None
    assert RECORDER.quantize == [], "it declined, but only after calling the kernel"


def test_declines_an_expert_with_an_odd_element_count(M):
    value = torch.zeros(8, 3, 7, dtype = torch.bfloat16)
    assert value[0].numel() % 2 == 1
    assert M._quantize_expert_stack_in_slices(
        value, blocksize = 1, quant_type = "nf4",
    ) is None
    assert RECORDER.quantize == []


def test_declines_when_one_expert_alone_is_over_the_cap(M, monkeypatch):
    monkeypatch.setattr(M, "_BNB_MAX_QUANTIZE_NUMEL", BLOCKSIZE)
    assert M._quantize_expert_stack_in_slices(
        _stack(experts = 4), blocksize = BLOCKSIZE, quant_type = "nf4",
    ) is None


def test_declines_a_storage_dtype_the_slice_does_not_divide(M):
    # 4 per expert is whole bytes but not whole float32 elements (8 weights each).
    value = torch.zeros(8, 2, 2, dtype = torch.bfloat16)
    assert M._quantize_expert_stack_in_slices(
        value, blocksize = 4, quant_type = "nf4", quant_storage = torch.float32,
    ) is None


def test_a_dividing_storage_dtype_is_honoured(M):
    value = _stack(experts = 8)
    param = M._quantize_expert_stack_in_slices(
        value, blocksize = BLOCKSIZE, quant_type = "nf4", quant_storage = torch.float32,
    )
    assert param is not None
    assert param.data.dtype == torch.float32
    assert param.quant_storage == torch.float32


def _quantized(M, value, quant_storage = torch.uint8):
    param = M._quantize_expert_stack_in_slices(
        value, blocksize = BLOCKSIZE, quant_type = "nf4", quant_storage = quant_storage,
    )
    param._original_shape = value.shape
    return param


def test_sliced_dequant_matches_one_call(M):
    value = _stack(experts = 8)
    param = _quantized(M, value)
    RECORDER.clear()

    sliced = M._dequantize_4bit_in_slices(param)
    assert sliced is not None, "a stack over the cap was read in one call"
    assert len(RECORDER.dequantize) > 1
    whole = _dequantize_4bit(param.data, param.quant_state)
    assert torch.equal(sliced, whole.reshape(value.shape))


def test_no_single_dequantize_call_exceeds_the_cap(M):
    param = _quantized(M, _stack(experts = 8))
    RECORDER.clear()
    M._dequantize_4bit_in_slices(param)
    assert max(RECORDER.dequantize) < SMALL_CAP


def test_dequant_slices_in_storage_elements_not_bytes(M):
    """A byte offset starts four times too far under float32 storage; uint8 hides this."""
    value = _stack(experts = 8)
    param = _quantized(M, value, quant_storage = torch.float32)
    assert param.data.element_size() == 4

    sliced = M._dequantize_4bit_in_slices(param)
    whole = _dequantize_4bit(param.data, param.quant_state)
    assert torch.equal(sliced, whole.reshape(value.shape))


def test_dequant_declines_below_the_cap(M):
    value = _stack(experts = 1)
    assert value.numel() < SMALL_CAP
    param = _quantized(M, value)
    assert M._dequantize_4bit_in_slices(param) is None


def test_dequant_declines_on_a_partial_block(M):
    param = _quantized(M, _stack(experts = 8))
    param._original_shape = torch.Size((8, 1, 1026))
    per_expert = 1026
    assert 8 * per_expert > SMALL_CAP
    assert per_expert % 2 == 0 and per_expert % BLOCKSIZE != 0
    assert M._dequantize_4bit_in_slices(param) is None
    assert RECORDER.dequantize == [], "it declined, but only after reading"


def test_dequant_preserves_the_logical_shape_and_dtype(M):
    value = _stack(experts = 8)
    param = _quantized(M, value)
    sliced = M._dequantize_4bit_in_slices(param)
    assert tuple(sliced.shape) == tuple(value.shape)
    assert sliced.dtype == value.dtype
    assert sliced.device == value.device


def test_round_trip_through_both_sliced_paths(M):
    value = _stack(experts = 8)
    param = _quantized(M, value)
    back = M._dequantize_4bit_in_slices(param).float()
    assert (back - value.float()).abs().mean() < 0.1


class _PretendCuda(torch.Tensor):

    @property
    def is_cuda(self):
        return True


def test_the_cap_is_the_measured_bitsandbytes_limit():
    """bitsandbytes 0.50.2 aborts at 2**31 elements (csrc/ops.cu)."""
    real = pytest.importorskip("unsloth_zoo.temporary_patches.moe_utils_bnb4bit")
    assert real._BNB_MAX_QUANTIZE_NUMEL == 2 ** 31


def test_every_threshold_comparison_is_inclusive_at_the_cap():
    import ast

    real = pytest.importorskip("unsloth_zoo.temporary_patches.moe_utils_bnb4bit")
    tree = ast.parse(open(real.__file__).read())

    seen = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        operands = [node.left] + list(node.comparators)
        if not any(isinstance(o, ast.Name) and o.id == "_BNB_MAX_QUANTIZE_NUMEL"
                   for o in operands):
            continue
        seen.append((node.lineno, ast.unparse(node), [type(o).__name__ for o in node.ops]))

    assert len(seen) >= 4, (
        f"expected the load, forward, merge and repack gates, found {len(seen)}: "
        f"{seen}. A rename would empty this test rather than fail it."
    )
    for lineno, text, ops in seen:
        assert ops in (["GtE"], ["Lt"]), (
            f"line {lineno}: `{text}` is exclusive at the cap, so a stack of "
            f"exactly {2 ** 31} elements reaches the bitsandbytes call that aborts"
        )


def test_a_stack_of_exactly_the_cap_is_sliced(M):
    value = _stack(experts = 4, out = 16, inp = 64).as_subclass(_PretendCuda)
    assert value.numel() == SMALL_CAP, "this test is only about the boundary"

    param = M._make_expert_params4bit(
        value, requires_grad = False, blocksize = BLOCKSIZE, quant_type = "nf4",
    )
    assert len(RECORDER.quantize) > 1, (
        "a stack of exactly the cap went to the unsliced path, which is the "
        "call that aborts inside bitsandbytes"
    )
    assert max(RECORDER.quantize) < SMALL_CAP
    assert tuple(param.quant_state.shape) == tuple(value.shape)


def test_a_stack_one_element_under_the_cap_is_left_alone(M):
    value = _stack(experts = 4, out = 16, inp = 64).as_subclass(_PretendCuda)
    M._BNB_MAX_QUANTIZE_NUMEL = value.numel() + 1
    M._make_expert_params4bit(
        value, requires_grad = False, blocksize = BLOCKSIZE, quant_type = "nf4",
    )
    assert RECORDER.quantize == [], "it was sliced despite fitting in one call"


def test_dequant_slices_a_stack_of_exactly_the_cap(M):
    value = _stack(experts = 4, out = 16, inp = 64)
    assert value.numel() == SMALL_CAP
    param = _quantized(M, value)

    RECORDER.clear()
    out = M._dequantize_4bit_in_slices(param)
    assert out is not None, (
        "a stack of exactly the cap was handed to the single dequantize call "
        "that aborts at ops.cu line 93"
    )
    assert len(RECORDER.dequantize) > 1
    assert max(RECORDER.dequantize) < SMALL_CAP
    assert torch.equal(out, M._dequantize_4bit_in_slices(param))


def test_a_plain_tuple_original_shape_counts_the_same(M):
    value = _stack(experts = 8)
    assert value.numel() > SMALL_CAP

    param = _quantized(M, value)
    param._original_shape = torch.Size(tuple(value.shape))
    as_size = M._dequantize_4bit_in_slices(param)

    param._original_shape = tuple(value.shape)
    assert not isinstance(param._original_shape, torch.Size)
    as_tuple = M._dequantize_4bit_in_slices(param)

    assert as_tuple is not None, (
        "a stack over the cap declined because its shape was a tuple, which "
        "puts it back on the single call that aborts"
    )
    assert torch.equal(as_size, as_tuple)
