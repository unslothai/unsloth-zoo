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

"""One CUDA GPU, no knob set: the offloader moves to side-stream copies with prefetched reloads at its first offload
when free VRAM covers what they keep on the device, and copies on the compute stream otherwise."""
import contextlib

import pytest
import torch
import torch.utils.checkpoint as ckpt

KNOBS = ("UNSLOTH_GC_OFFLOAD_BACKEND", "UNSLOTH_GC_STREAM_KEEP_LAST", "UNSLOTH_GC_MAX_INFLIGHT_COPIES",
         "UNSLOTH_GC_OFFLOAD_SNAPSHOT")


class _Stream:
    def wait_event(self, event): pass
    def wait_stream(self, other): pass
    def record_event(self): return _Event()


class _Event:
    def record(self, stream = None): pass
    def query(self): return True


@pytest.fixture
def G(monkeypatch):
    monkeypatch.setenv("UNSLOTH_ALLOW_CPU", "1")
    for name in KNOBS:
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_GC_OFFLOAD_MIN_BYTES", "0")
    from unsloth_zoo import gradient_checkpointing as G
    monkeypatch.setattr(G, "DEVICE_TYPE", "cuda")
    monkeypatch.setattr(G, "is_hip", lambda: False)
    monkeypatch.setattr(G, "is_distributed", lambda: False)
    monkeypatch.setattr(G, "PINNED_MEMORY_AVAILABLE", False)
    return G


def _offloader(G, free_bytes, **kwargs):
    class Fake(G.NonReentrantActivationOffloader):
        # CPU tensors play the device (seams of test_gc_offload_lifecycle).
        def _on_host(self, x): return x.numel() == 0
        def _streamable(self, x): return True
        def _new_stream(self, device_index): return _Stream()
        def _current_stream(self, device_index): return _Stream()
        def _stream_ctx(self, stream): return contextlib.nullcontext()
        def _new_event(self): return _Event()
        def _record_stream(self, x, stream): pass
        def _host_copy(self, x, non_blocking = True): return x.detach().clone()
        def _device_copy(self, host, device): return host.clone()
        def _empty_on_device(self, host, device): return torch.empty_like(host)
    G._device_free_bytes = lambda index: (free_bytes, free_bytes * 2)
    return Fake(**kwargs)


def _train(off):
    torch.manual_seed(0)
    w = torch.randn(64, 64, requires_grad = True)
    h = torch.randn(32, 64, requires_grad = True)
    x = h
    for _ in range(4):
        with off.hooks():
            x = ckpt.checkpoint(lambda a, b: torch.tanh(a @ b), x, w, use_reentrant = False)
    x.square().sum().backward()
    return h.grad.clone(), w.grad.clone()


@pytest.fixture(autouse = True)
def _restore_free(G):
    original = G._device_free_bytes
    yield
    G._device_free_bytes = original


def test_ample_free_memory_moves_to_side_streams_with_prefetch(G):
    off = _offloader(G, free_bytes = 64 << 30)
    assert off._auto_stream and not off.stream_mode and off.max_inflight == 0   # nothing decided before an offload
    grads = _train(off)
    assert off.stream_mode and off.max_inflight == G.GC_AUTO_STREAM_INFLIGHT
    assert off.stats["auto_stream"] == 1 and off.stats["prefetched"] > 0
    reference = _train(_offloader(G, free_bytes = 64 << 30, stream_mode = False))
    assert all(torch.equal(a, b) for a, b in zip(grads, reference))


def test_tight_free_memory_keeps_compute_stream_copies(G):
    off = _offloader(G, free_bytes = 64 << 20)   # under GC_AUTO_STREAM_MIN_FREE
    _train(off)
    assert not off.stream_mode and off.max_inflight == 0
    assert off.stats["auto_stream_declined"] == 1 and off.stats["prefetched"] == 0


@pytest.mark.parametrize("knob, value", [("UNSLOTH_GC_OFFLOAD_BACKEND", "unsloth"),
                                         ("UNSLOTH_GC_MAX_INFLIGHT_COPIES", "0")])
def test_an_explicit_knob_keeps_the_old_default(G, monkeypatch, knob, value):
    monkeypatch.setenv(knob, value)
    off = _offloader(G, free_bytes = 64 << 30)
    _train(off)
    assert not off._auto_stream and not off.stream_mode and off.max_inflight == 0


def test_distributed_rocm_and_explicit_mode_are_not_auto(G, monkeypatch):
    assert not _offloader(G, free_bytes = 64 << 30, stream_mode = False)._auto_stream
    monkeypatch.setattr(G, "is_distributed", lambda: True)
    off = _offloader(G, free_bytes = 64 << 30)
    assert not off._auto_stream and off.max_inflight == 1
    monkeypatch.setattr(G, "is_distributed", lambda: False)
    monkeypatch.setattr(G, "is_hip", lambda: True)
    assert not _offloader(G, free_bytes = 64 << 30)._auto_stream


def test_decided_on_the_first_offloaded_input_not_a_kept_one(G, monkeypatch):
    # A small kept input first: its size must not size the decision for the large offloaded one after it.
    monkeypatch.setenv("UNSLOTH_GC_OFFLOAD_MIN_BYTES", "1024")
    off = _offloader(G, free_bytes = 2 << 30)   # over GC_AUTO_STREAM_MIN_FREE, under 4 x 4 x the large input
    small, large = torch.randn(4, requires_grad = True), torch.randn(1024, 1024, 64, requires_grad = True)
    with off.hooks():
        y = ckpt.checkpoint(lambda a, b: (a.sum() * b).sum(), small, large, use_reentrant = False)
    assert off.stats["kept_small"] >= 1
    assert off.stats["auto_stream_declined"] == 1 and not off.stream_mode and off.max_inflight == 0
    y.backward()
