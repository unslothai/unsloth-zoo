# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest


@pytest.fixture
def G(monkeypatch):
    monkeypatch.setenv("UNSLOTH_ALLOW_CPU", "1")
    from unsloth_zoo import gradient_checkpointing as G
    return G


def _install(G, monkeypatch, error):
    def fail(index):
        raise RuntimeError(error)
    monkeypatch.setattr(G, "GPU_BUFFERS", G._PerDeviceSlots(1, lambda index: object()))
    monkeypatch.setattr(G, "EXTRA_STREAMS", G._PerDeviceSlots(1, lambda index: object()), raising = False)
    monkeypatch.setattr(G, "GPU_BUFFERS_B", G._PerDeviceSlots(1, fail), raising = False)
    monkeypatch.setattr(G, "USE_DOUBLE_BUFFER", True, raising = False)


def test_buffer_b_out_of_memory_is_reported(G, monkeypatch, capsys):
    _install(G, monkeypatch, "CUDA out of memory. Tried to allocate 2.00 GiB (injected)")
    G._ensure_device_buffers(0)
    assert G.GPU_BUFFERS_B is None and G.USE_DOUBLE_BUFFER is False
    assert "Disabled double buffering due to insufficient VRAM" in capsys.readouterr().out


def test_buffer_b_other_errors_raise(G, monkeypatch):
    _install(G, monkeypatch, "CUDA error: an illegal memory access was encountered")
    with pytest.raises(RuntimeError, match = "illegal memory access"):
        G._ensure_device_buffers(0)
