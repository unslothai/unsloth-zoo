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

"""Buffer B is created on a device's first offload; an out of memory there turns double buffering off with the
same message as the resize paths, not silently. Other errors still raise."""
import pytest


@pytest.fixture
def G(monkeypatch):
    monkeypatch.setenv("UNSLOTH_ALLOW_CPU", "1")
    try:
        from unsloth_zoo import gradient_checkpointing as G
    except ImportError as e:
        pytest.skip(f"unsloth_zoo import unavailable: {e}")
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
