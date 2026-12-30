# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import pathlib
import threading

import pytest
import torch

import unsloth_zoo
from _card_errors import BROKEN_CARD, FULL_CARD, driver_error, full_card_errors
from unsloth_zoo.out_of_memory import is_out_of_memory, out_of_memory_errors
from unsloth_zoo.temporary_patches import moe_routed_lora, moe_triton_kernels, moe_utils

PACKAGE = pathlib.Path(unsloth_zoo.__file__).parent


def _which(error):
    try:
        raise error
    except out_of_memory_errors() as caught:
        assert caught is error
        return "full"
    except Exception:
        return "other"


@FULL_CARD
def test_a_full_card_is_recognized(full_card):
    error = full_card_errors()[full_card]
    assert is_out_of_memory(error) and _which(error) == "full"


@pytest.mark.parametrize("text", [
    "HIP error: out of memory",
    "CUDA driver error: out of memory",
    "CUDA error: out of memory\nCUDA kernel errors might be asynchronously reported at some other API call",
    "XPU out of memory. Tried to allocate 2.00 GiB",
    "MPS backend out of memory (MPS allocated: 1.00 GB)",
    "Triton Error [CUDA]: out of memory",
    "Triton Error [HIP]:  Code: 2, Messsage: out of memory",
    "backend='inductor' raised:\nAcceleratorError: CUDA error: out of memory",
    "backend='inductor' raised:\ntorch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 MiB",
    "No valid triton configs. OutOfMemoryError: CUDA out of memory. Triton could not load the kernel f (out of memory)",
    "radix_sort: failed on 1st step: cudaErrorMemoryAllocation: out of memory",
    "cuDNN error: CUDNN_STATUS_ALLOC_FAILED",
    "cuFFT error: CUFFT_ALLOC_FAILED",
    "HIPBLAS_STATUS_ALLOC_FAILED when calling `hipblasCreate(handle)`",
    "out of memory",
])
def test_texts_of_a_full_card(text):
    error = RuntimeError(text)
    assert is_out_of_memory(error) and _which(error) == "full"


def test_other_errors_are_not():
    errors = [driver_error(what) for what in BROKEN_CARD + ["unknown error", "uncorrectable ECC error encountered"]]
    errors += [RuntimeError(text) for text in (
        "shape mismatch",
        "My reward function stopped: the tool printed 'CUDA out of memory'",
        "the sandbox ran out of memory",
        "DataLoader worker (pid 7) is killed by signal: Bus error. It is possible that dataloader's workers are "
        "out of shared memory. Please try to raise your shared memory limit.",
        "out of resource: shared memory, Required: 172032, Hardware limit: 101376",
        "DefaultCPUAllocator: can't allocate memory: you tried to allocate 8 bytes. Error code 12 (Cannot allocate memory)",
        "custom ALLOC_FAILED",
        "No valid triton configs. OutOfMemoryError: out of resource",
    )]
    errors += [ValueError("CUDA error: out of memory"), KeyError("x"), MemoryError("CUDA error: out of memory")]
    for error in errors:
        assert not is_out_of_memory(error) and _which(error) == "other", error
    assert is_out_of_memory(None) is False


def test_the_running_exception_decides():
    full, other = driver_error("out of memory"), RuntimeError("shape mismatch")
    assert out_of_memory_errors() == (torch.cuda.OutOfMemoryError,)

    try:
        raise full
    except out_of_memory_errors():
        assert _which(other) == "other"
        assert RuntimeError in out_of_memory_errors() or type(full) in out_of_memory_errors()
        seen = []
        thread = threading.Thread(target = lambda: seen.extend((out_of_memory_errors(), _which(other), _which(full))))
        thread.start()
        thread.join()
        assert seen == [(torch.cuda.OutOfMemoryError,), "other", "full"]
    try:
        raise other
    except RuntimeError:
        assert _which(full) == "full" and _which(other) == "other"

    for error, cause in ((other, full), (full, other)):
        try:
            try:
                raise cause
            except RuntimeError as inner:
                raise error from inner
        except out_of_memory_errors():
            assert error is full
        except RuntimeError:
            assert error is other

    with pytest.raises(type(full)) as raised:
        try:
            raise full
        except out_of_memory_errors():
            raise
    assert raised.value is full and _which(raised.value) == "full"


def test_the_running_exception_decides_in_a_generator():
    def guarded():
        for _ in range(2):
            try:
                yield
            except out_of_memory_errors():
                yield "full"
            except RuntimeError:
                yield "other"

    full, other = driver_error("out of memory"), RuntimeError("shape mismatch")
    for outer in (full, other):
        try:
            raise outer
        except RuntimeError:
            steps = guarded()
            next(steps)
            assert steps.throw(full) == "full"
            next(steps)
            assert steps.throw(other) == "other"


def test_compiled_code_traces_the_handlers():
    def step(x, fail):
        try:
            y = x * 2
            if fail:
                raise ValueError("shape mismatch")
        except out_of_memory_errors():
            raise
        except Exception as error:
            y = x if is_out_of_memory(error) else x + 1
        return y

    # torch 2.6 breaks the graph at any handler that names OutOfMemoryError.
    compiled = torch.compile(step, backend = "eager", fullgraph = hasattr(torch, "AcceleratorError"))
    x = torch.ones(3)
    assert compiled(x, False).tolist() == [2.0] * 3 and compiled(x, True).tolist() == [2.0] * 3
    assert compiled(x * 2, True).tolist() == [3.0] * 3


@FULL_CARD
def test_a_full_card_does_not_turn_the_routed_lora_kernels_off(full_card, monkeypatch):
    error = full_card_errors()[full_card]

    def launch(*args):
        raise error

    monkeypatch.setattr(moe_routed_lora, "triton", object())
    monkeypatch.setattr(moe_routed_lora, "_DISABLED_REASON", None)
    monkeypatch.setattr(moe_routed_lora, "moe_triton_kernels_available", lambda device: True)
    monkeypatch.setattr(moe_routed_lora, "_run", launch)
    with pytest.raises(RuntimeError) as raised:
        moe_routed_lora._impl(None, torch.zeros(1))
    assert raised.value is error and moe_routed_lora._DISABLED_REASON is None


@FULL_CARD
def test_a_full_card_does_not_turn_the_moe_kernels_off(full_card, monkeypatch):
    monkeypatch.setattr(moe_triton_kernels, "_DISABLED_REASON", None)
    error = full_card_errors()[full_card]
    with pytest.raises(RuntimeError) as raised:
        moe_triton_kernels._disable("kernel", error)
    assert raised.value is error and moe_triton_kernels._DISABLED_REASON is None
    assert moe_utils.is_out_of_memory(error)
    moe_triton_kernels._disable("kernel", driver_error(BROKEN_CARD[0]))
    assert moe_triton_kernels._DISABLED_REASON is not None


def _names_pytorchs_error(node):
    return any(
        isinstance(n, ast.Attribute) and n.attr == "OutOfMemoryError" for n in ast.walk(node)
    )


def test_no_place_looks_for_pytorchs_error_alone():
    """`except torch.OutOfMemoryError` misses the driver's error: use unsloth_zoo.out_of_memory."""
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        source = path.read_text(encoding = "utf-8")
        if path.name == "out_of_memory.py" or "OutOfMemoryError" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ExceptHandler) and node.type is not None:
                bad = _names_pytorchs_error(node.type)
            elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "isinstance":
                bad = _names_pytorchs_error(node.args[1])
            else:
                continue
            if bad:
                found.append(f"{path.relative_to(PACKAGE)}:{node.lineno}")
    assert not found, found
