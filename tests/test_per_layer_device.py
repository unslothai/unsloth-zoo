# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from unsloth_zoo.patching_utils import verify_and_set_device


def _an_accelerator_index_is_constructible() -> bool:
    """On torch 2.10.0+cpu, torch.device(2) raises but cuda:3 does not."""
    try:
        torch.device(0)
    except RuntimeError:
        return False
    return True


_HAS_ACCELERATOR_INDEX = _an_accelerator_index_is_constructible()

_needs_an_accelerator_index = pytest.mark.skipif(
    not _HAS_ACCELERATOR_INDEX,
    reason = "torch.device(<int>) names the default accelerator, and this build has none",
)


class _FakeLayer:
    def __init__(self, *devices):
        self._devices = devices

    def parameters(self):
        for device in self._devices:
            yield SimpleNamespace(device=torch.device(device))


def _move_to_device_accepts(target_device) -> bool:
    """Copy of move_to_device's type contract, so `unsloth` need not be installed."""
    return isinstance(target_device, (int, str, torch.device))


CASES = {
    "cuda indexed": ("cuda:3", 3),
    "cuda zero": ("cuda:0", 0),
    "xpu indexed": ("xpu:1", 1),
    "cpu offloaded": ("cpu", "cpu"),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_both_attributes_are_usable(case):
    device_string, expected_index = CASES[case]
    layer = _FakeLayer(device_string)

    verify_and_set_device(layer)

    assert layer._per_layer_device == torch.device(device_string)
    assert layer._per_layer_device_index == expected_index
    assert layer._per_layer_device_index is not None, (
        "a None index is exactly the #3538 crash: move_to_device raises "
        "ValueError: Invalid target device: None"
    )
    assert _move_to_device_accepts(layer._per_layer_device)
    assert _move_to_device_accepts(layer._per_layer_device_index)


@pytest.mark.parametrize("device_string", ["cuda:0", "cuda:2", "xpu:1"])
def test_indexed_accelerators_keep_the_integer_index(device_string):
    """Readers subscript per-device layernorm buffer tuples with it."""
    layer = _FakeLayer(device_string)
    verify_and_set_device(layer)

    index = layer._per_layer_device_index
    assert isinstance(index, int) and not isinstance(index, bool)
    assert index == torch.device(device_string).index

    per_device_buffers = tuple(range(8))
    assert per_device_buffers[index] == index


def test_cpu_index_does_not_silently_become_cuda_zero():
    layer = _FakeLayer("cpu")
    verify_and_set_device(layer)

    assert layer._per_layer_device_index != 0
    assert torch.device(layer._per_layer_device_index) == torch.device("cpu")


def test_a_layer_on_two_devices_still_raises():
    layer = _FakeLayer("cpu", "cuda:0")
    with pytest.raises(ValueError, match="should be on the same device"):
        verify_and_set_device(layer)


def test_real_module_on_cpu():
    layer = torch.nn.Linear(4, 4)
    verify_and_set_device(layer)

    assert layer._per_layer_device == torch.device("cpu")
    assert layer._per_layer_device_index == "cpu"
    moved = torch.zeros(2, 4).to(torch.device(layer._per_layer_device_index))
    assert moved.device == torch.device("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a real GPU")
def test_real_module_on_cuda():
    layer = torch.nn.Linear(4, 4).cuda()
    verify_and_set_device(layer)

    assert layer._per_layer_device.type == "cuda"
    assert layer._per_layer_device_index == torch.cuda.current_device()



def test_a_meta_layer_publishes_nothing_rather_than_meta():
    """Publishing meta would turn the ref 3538 ValueError into a silent empty decode."""
    activation = torch.ones(2, 4)
    assert activation.to("meta").device.type == "meta"
    assert torch.matmul(activation.to("meta"), torch.ones(4, 4)).device.type == "meta"

    layer = _FakeLayer("meta")
    verify_and_set_device(layer)

    assert not hasattr(layer, "_per_layer_device")
    assert not hasattr(layer, "_per_layer_device_index")


def test_a_meta_layer_publishes_the_accelerate_execution_device():
    layer = _FakeLayer("meta")
    layer._hf_hook = SimpleNamespace(execution_device = "cpu")
    verify_and_set_device(layer)

    assert layer._per_layer_device == torch.device("cpu")
    assert layer._per_layer_device_index == "cpu"


@_needs_an_accelerator_index
def test_an_integer_execution_device_is_accepted_where_one_can_be_named():
    layer = _FakeLayer("meta")
    layer._hf_hook = SimpleNamespace(execution_device = 2)
    verify_and_set_device(layer)

    assert layer._per_layer_device == torch.device(2)
    assert layer._per_layer_device_index == 2


@pytest.mark.skipif(
    _HAS_ACCELERATOR_INDEX,
    reason = "this build can name an accelerator index, so the refusal below cannot happen",
)
def test_an_integer_execution_device_publishes_nothing_without_an_accelerator():
    layer = _FakeLayer("meta")
    layer._hf_hook = SimpleNamespace(execution_device = 2)
    verify_and_set_device(layer)

    assert not hasattr(layer, "_per_layer_device")
    assert not hasattr(layer, "_per_layer_device_index")


@pytest.mark.parametrize("execution_device", [None, "meta", "not-a-device", object()])
def test_a_hook_that_cannot_name_a_device_publishes_nothing(execution_device):
    layer = _FakeLayer("meta")
    layer._hf_hook = SimpleNamespace(execution_device = execution_device)
    verify_and_set_device(layer)

    assert not hasattr(layer, "_per_layer_device")


def test_a_stale_pair_is_cleared_when_the_layer_goes_back_to_meta():
    layer = _FakeLayer("cpu")
    verify_and_set_device(layer)
    assert layer._per_layer_device == torch.device("cpu")

    layer._devices = ("meta",)
    verify_and_set_device(layer)
    assert not hasattr(layer, "_per_layer_device")
    assert not hasattr(layer, "_per_layer_device_index")


def test_the_non_meta_placements_are_untouched():
    for device_string, expected in (("cuda:3", 3), ("cpu", "cpu"), ("xpu:1", 1)):
        layer = _FakeLayer(device_string)
        verify_and_set_device(layer)
        assert layer._per_layer_device == torch.device(device_string)
        assert layer._per_layer_device_index == expected


def test_a_chained_hook_is_unwrapped_to_the_alignment_device():
    # Bare 1 fails on CPU-only builds.
    outer = SimpleNamespace(
        hooks = (
            SimpleNamespace(),
            SimpleNamespace(execution_device = "cuda:1"),
        )
    )
    layer = _FakeLayer("meta")
    layer._hf_hook = outer
    verify_and_set_device(layer)

    assert layer._per_layer_device == torch.device("cuda:1")
    assert layer._per_layer_device_index == 1


def test_a_nested_chain_is_followed_and_the_outermost_real_device_wins():
    layer = _FakeLayer("meta")
    layer._hf_hook = SimpleNamespace(
        hooks = (
            SimpleNamespace(
                hooks = (
                    SimpleNamespace(execution_device = "meta"),
                    SimpleNamespace(execution_device = "cpu"),
                )
            ),
            SimpleNamespace(execution_device = 3),
        )
    )
    verify_and_set_device(layer)

    assert layer._per_layer_device == torch.device("cpu")


def test_a_chain_that_names_no_device_still_publishes_nothing():
    layer = _FakeLayer("meta")
    layer._hf_hook = SimpleNamespace(
        hooks = (
            SimpleNamespace(execution_device = "meta"),
            SimpleNamespace(execution_device = None),
            SimpleNamespace(),
        )
    )
    verify_and_set_device(layer)

    assert not hasattr(layer, "_per_layer_device")
    assert not hasattr(layer, "_per_layer_device_index")


def test_a_self_referential_hook_chain_terminates():
    loop = SimpleNamespace()
    loop.hooks = (loop,)
    layer = _FakeLayer("meta")
    layer._hf_hook = loop

    verify_and_set_device(layer)
    assert not hasattr(layer, "_per_layer_device")
