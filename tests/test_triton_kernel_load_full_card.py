# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import pytest
import torch

pytest.importorskip("triton")
from triton.compiler import compiler as triton_compiler
from triton.runtime import driver as triton_driver

from _card_errors import BROKEN_CARD
from unsloth_zoo import triton_kernel_load as mod

FULL = RuntimeError("Triton Error [CUDA]: out of memory")


def _tritons_own_load():
    load = triton_compiler.CompiledKernel._init_handles
    return load.__wrapped__ if getattr(load, mod._ATTR, False) else load


@pytest.fixture
def card(monkeypatch):
    state = types.SimpleNamespace(errors = [], loads = 0, freed = 0, launched = [], capturing = False)

    def load_binary(name, kernel, shared, device):
        state.loads += 1
        if state.errors:
            raise state.errors.pop(0)
        returned = ("module", "function", 1, 0, 1024)
        return returned if "n_max_threads" in Kernel._init_handles.__wrapped__.__code__.co_names else returned[:4]

    utils = types.SimpleNamespace(load_binary = load_binary, get_device_properties = lambda d: {"max_shared_mem": 1 << 17},
                                  unload_module = lambda module: None)
    fake = types.SimpleNamespace(
        utils = utils, get_current_device = lambda: 0, get_current_target = lambda: types.SimpleNamespace(warp_size = 32),
        launcher_cls = lambda src, metadata: lambda *args: state.launched.append(args[4]))
    monkeypatch.setattr(triton_driver, "_active", fake, raising = False)
    monkeypatch.setattr(triton_driver, "active", fake, raising = False) if "active" in vars(triton_driver) else None

    class Kernel(triton_compiler.CompiledKernel):
        def __init__(self):
            self.metadata = types.SimpleNamespace(shared = 0, num_warps = 1, warp_size = 32, tmem_size = None)
            self.module = self.function = self._run = None
            self.src = self.kernel = self.metadata_group = self.hash = None
            self.name = "kernel"

    # `import unsloth` puts its own retry with the same mark there when this torch has no CUDA.
    monkeypatch.setattr(triton_compiler.CompiledKernel, "_init_handles", mod._loads_again(_tritons_own_load()))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: setattr(state, "freed", state.freed + 1))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.capturing)
    state.kernel = Kernel()
    return state


def _launch(card):
    # As JITFunction.run does.
    card.kernel.run(1, 1, 1, 0, card.kernel.function)


def test_a_full_card_gives_back_the_cache_and_loads_again(card):
    card.errors = [FULL]
    for _ in range(4):
        _launch(card)
    assert card.launched == ["function"] * 4 and (card.loads, card.freed) == (2, 1)


def test_a_card_that_stays_full_raises_and_the_kernel_loads_later(card):
    card.errors = [FULL, FULL]
    with pytest.raises(torch.cuda.OutOfMemoryError, match = "could not load the kernel"):
        _launch(card)
    assert (card.loads, card.freed, card.launched) == (2, 1, [])
    _launch(card)
    assert card.launched == ["function"] and (card.loads, card.freed) == (3, 1)


def test_the_cache_stays_during_a_capture(card):
    card.errors, card.capturing = [FULL], True
    with pytest.raises(torch.cuda.OutOfMemoryError, match = "could not load the kernel"):
        _launch(card)
    assert (card.loads, card.freed) == (1, 0)
    card.capturing = False
    _launch(card)
    assert card.launched == ["function"]


@pytest.mark.parametrize("what", BROKEN_CARD + ["unknown error", "out of resources"])
def test_other_errors_are_raised_at_once(card, what):
    card.errors = [RuntimeError(f"Triton Error [CUDA]: {what}")]
    with pytest.raises(RuntimeError, match = what):
        _launch(card)
    assert (card.loads, card.freed) == (1, 0)


def test_install_wraps_once(monkeypatch):
    monkeypatch.setattr(triton_compiler.CompiledKernel, "_init_handles", _tritons_own_load())
    monkeypatch.setattr(torch.backends.cuda, "is_built", lambda: True)
    assert mod.install_kernel_load_retry()
    installed = triton_compiler.CompiledKernel._init_handles
    assert installed.__code__ is mod._loads_again(installed).__code__
    assert mod.install_kernel_load_retry() and triton_compiler.CompiledKernel._init_handles is installed


def test_an_intel_card_keeps_tritons_own_load(monkeypatch):
    plain = _tritons_own_load()
    monkeypatch.setattr(triton_compiler.CompiledKernel, "_init_handles", plain)
    monkeypatch.setattr(torch.backends.cuda, "is_built", lambda: False)
    assert not mod.install_kernel_load_retry() and triton_compiler.CompiledKernel._init_handles is plain
