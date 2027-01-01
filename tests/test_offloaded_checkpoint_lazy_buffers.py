# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch


@pytest.fixture
def spied(monkeypatch):
    monkeypatch.setenv("UNSLOTH_ALLOW_CPU", "1")
    try:
        from unsloth_zoo import gradient_checkpointing as gc_module
    except ImportError as e:
        pytest.skip(f"unsloth_zoo import unavailable: {e}")

    names = (
        "CPU_BUFFERS", "GPU_BUFFERS", "GPU_BUFFERS_B", "USE_DOUBLE_BUFFER",
        "BUFFER_EVENTS_A", "BUFFER_EVENTS_B", "NEXT_BUFFER_SLOT", "MINIMUM_SIZE",
        "CPU_INDEX", "FIRST_PASS", "LAST_GC_INDEX", "CURRENT_GC_INDEX",
        "BACKWARD_PASS", "USE_UNSLOTH_GC", "EXTRA_STREAMS", "MAIN_STREAMS",
        "GPU_BUFFER_DTYPE",
    )
    saved = {name : getattr(gc_module, name, None) for name in names}

    touched = []
    real_empty = torch.empty

    def empty(*args, device = None, **kwargs):
        if device is not None and str(device).startswith("cuda"):
            touched.append(("buffer", torch.device(device).index))
            device = "cpu"
        return real_empty(*args, device = device, **kwargs)

    class FakeStream:
        def __init__(self, device = None, **kwargs):
            self.device = torch.device(device)
            touched.append(("stream", self.device.index))

    class FakeEvent:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(gc_module, "DEVICE_TYPE", "cuda", raising = False)
    monkeypatch.setattr(gc_module, "DEVICE_TYPE_TORCH", "cuda", raising = False)
    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(torch.cuda, "Stream", FakeStream)
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "default_stream", lambda device = None: FakeStream(device))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setenv("UNSLOTH_DISABLE_PINNED_MEMORY", "1")  # pinning needs a real device
    monkeypatch.setattr(gc_module, "_double_buffer_disabled", lambda: False, raising = False)
    try:
        gc_module.initialize_unsloth_gradient_checkpointing(torch.bfloat16)
        yield gc_module, touched
    finally:
        for name, value in saved.items(): setattr(gc_module, name, value)


def test_init_touches_no_gpu(spied):
    _, touched = spied
    assert touched == [], touched


def test_only_the_used_device_is_allocated(spied):
    gc_module, touched = spied
    gc_module._ensure_device_buffers(2)
    assert {index for _, index in touched} == {2}, touched
    assert sorted(kind for kind, _ in touched) == ["buffer", "buffer", "stream"], touched
    assert gc_module.GPU_BUFFERS[2].dtype == torch.bfloat16
    assert gc_module.EXTRA_STREAMS[2].device == torch.device("cuda:2")
    gc_module._ensure_device_buffers(2)
    assert len(touched) == 3, touched
    assert len(gc_module.GPU_BUFFERS) == 4 and len(gc_module.NEXT_BUFFER_SLOT) == 4


def test_model_parallel_gets_each_used_card(spied):
    gc_module, touched = spied
    gc_module._ensure_device_buffers(0)
    gc_module._ensure_device_buffers(3)
    assert {index for _, index in touched} == {0, 3}, touched
    assert gc_module.EXTRA_STREAMS[3].device == torch.device("cuda:3")


def test_reset_and_unpatch_do_not_allocate_untouched_devices(spied):
    gc_module, touched = spied
    gc_module._ensure_device_buffers(1)
    before = list(touched)
    gc_module.reset_unsloth_gradient_checkpointing_buffers()
    assert touched == before, touched
    gc_module._free_gpu_buffers_b()
    assert gc_module.GPU_BUFFERS_B is None and gc_module.USE_DOUBLE_BUFFER is False
    assert touched == before, touched


def test_reset_frees_grown_slot_storage(spied, monkeypatch):
    # Tensor.resize_ never shrinks storage, so a resize-only reset keeps grown slots resident.
    gc_module, touched = spied
    monkeypatch.setattr(gc_module, "_synchronize_used_devices", lambda: None)
    gc_module._ensure_device_buffers(1)
    initial_count = gc_module.INITIAL_CPU_BUFFER_COUNT
    host = gc_module.CPU_BUFFERS[0]
    host_initial = gc_module.INITIAL_CPU_BUFFER_SIZE * host.element_size()
    gpu_initial = gc_module.INITIAL_GPU_BUFFER_SIZE * gc_module.GPU_BUFFERS[1].element_size()
    grow = 1 << 22
    gc_module.CPU_BUFFERS[0].resize_(grow)
    gc_module.CPU_BUFFERS.append(torch.empty(grow, dtype = host.dtype))
    gc_module.GPU_BUFFERS[1].resize_(grow)
    gc_module.GPU_BUFFERS_B[1].resize_(grow)
    host = None

    gc_module.reset_unsloth_gradient_checkpointing_buffers()

    assert len(gc_module.CPU_BUFFERS) == initial_count
    slot = gc_module.CPU_BUFFERS[0]
    assert slot.numel() == gc_module.INITIAL_CPU_BUFFER_SIZE and slot.dtype == torch.bfloat16
    assert all(x.untyped_storage().nbytes() == host_initial for x in gc_module.CPU_BUFFERS)
    for slots in (gc_module.GPU_BUFFERS, gc_module.GPU_BUFFERS_B):
        held = list.__getitem__(slots, 1)
        assert held is None or held.untyped_storage().nbytes() == gpu_initial
        assert slots[1].numel() == gc_module.INITIAL_GPU_BUFFER_SIZE and slots[1].dtype == torch.bfloat16
    assert {index for _, index in touched} == {1}, touched


def test_a_reset_after_an_interrupted_reset_fills_the_missing_slot(spied):
    gc_module, _ = spied
    count, size = gc_module.INITIAL_CPU_BUFFER_COUNT, gc_module.INITIAL_CPU_BUFFER_SIZE
    gc_module.CPU_BUFFERS[3] = None  # Ctrl-C after the slot was freed, before its replacement
    gc_module.reset_unsloth_gradient_checkpointing_buffers()
    assert len(gc_module.CPU_BUFFERS) == count
    assert {(b.numel(), b.dtype) for b in gc_module.CPU_BUFFERS} == {(size, torch.bfloat16)}
