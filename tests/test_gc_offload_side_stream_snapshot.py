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

"""Side-stream offload copies (UNSLOTH_GC_MAX_INFLIGHT_COPIES > 0) read a checkpoint input as of its pack, even if the caller writes it after."""
import contextlib

import pytest
import torch
import torch.utils.checkpoint as ckpt


@pytest.fixture
def G(monkeypatch):
    monkeypatch.setenv("UNSLOTH_ALLOW_CPU", "1")
    for name in ("UNSLOTH_GC_OFFLOAD_BACKEND", "UNSLOTH_GC_STREAM_KEEP_LAST", "UNSLOTH_GC_MAX_INFLIGHT_COPIES",
                 "UNSLOTH_GC_OFFLOAD_SNAPSHOT"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_GC_OFFLOAD_MIN_BYTES", "0")
    from unsloth_zoo import gradient_checkpointing as G
    monkeypatch.setattr(G, "PINNED_MEMORY_AVAILABLE", True)
    monkeypatch.setattr(G, "_pinned_memory_disabled", lambda: False)
    monkeypatch.setattr(G, "_reserve_pinned", lambda nbytes: True)
    monkeypatch.setattr(G, "_release_pinned", lambda nbytes: None)
    return G


class _Event:
    """A copy event whose copies run only when a stream waits on it: the side stream is always late."""
    def __init__(self, pending):
        self.pending, self.copies = pending, []

    def record(self, stream = None):
        self.copies, self.pending[:] = list(self.pending), []

    def query(self):
        return False

    def run(self):
        for src, dst in self.copies:
            dst.copy_(src)
        self.copies = []


class _Stream:
    def wait_event(self, event):
        event.run()

    def wait_stream(self, other):
        pass


def _offloader(G, inflight, snapshot = None):
    pending = []

    class LateSideStreamOffloader(G.NonReentrantActivationOffloader):
        # CPU tensors play the device (seams of test_gc_offload_lifecycle).
        def _on_host(self, x): return x.numel() == 0
        def _streamable(self, x): return True
        def _new_stream(self, device_index): return _Stream()
        def _current_stream(self, device_index): return _Stream()
        def _stream_ctx(self, stream): return contextlib.nullcontext()
        def _new_event(self): return _Event(pending)
        def _record_stream(self, x, stream): pass
        def _device_copy(self, host, device): return host.clone()
        def _empty_on_device(self, host, device): return torch.empty_like(host)

        def _host_copy(self, x, non_blocking = True):
            dst = torch.empty_like(x)
            if self.max_inflight == 0:
                dst.copy_(x)  # the compute-stream copy: in stream order, before any later write
            else:
                pending.append((x, dst))
            return dst

    off = LateSideStreamOffloader(stream_mode = False)
    off.max_inflight = inflight
    if snapshot is not None:
        off.snapshot = snapshot
    return off


def _block(x, w):
    return (x * w).square()


def _grads(off, write_after_pack):
    w = torch.tensor([1.5, -2.0, 0.5, 3.0], requires_grad = True)
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad = True)
    h = x * 1.0
    with off.hooks():
        y = ckpt.checkpoint(_block, h, w, use_reentrant = False)
    if write_after_pack:
        h.data.mul_(10.0)  # the caller reuses the input's storage (no autograd record)
    y.sum().backward()
    return x.grad.clone(), w.grad.clone()


def test_imports_own_tree(G):
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert os.path.abspath(G.__file__).startswith(root + os.sep), (G.__file__, root)


def test_snapshot_is_on_by_default(G):
    assert G.NonReentrantActivationOffloader().snapshot is True


@pytest.mark.parametrize("write_after_pack", [False, True])
def test_side_stream_copy_matches_compute_stream_copy(G, write_after_pack):
    base = _grads(_offloader(G, inflight = 0), write_after_pack)
    side = _grads(_offloader(G, inflight = 2), write_after_pack)
    assert all(torch.equal(a, b) for a, b in zip(base, side)), (base, side)


def test_without_snapshot_a_late_side_copy_reads_the_write(G):
    base = _grads(_offloader(G, inflight = 0), True)
    racy = _grads(_offloader(G, inflight = 2, snapshot = False), True)
    assert not torch.equal(base[1], racy[1])


@pytest.fixture
def clean_host_allocator():
    yield
    # Pinned blocks this test freed stay counted until their events are processed: hand them back so later tests
    # that measure the host allocator start clean.
    import gc
    torch.cuda.synchronize()
    gc.collect()
    empty = getattr(torch._C, "_host_emptyCache", None)
    if empty is not None:
        empty()


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA streams")
def test_cuda_side_stream_copy_with_busy_copy_engine(G, monkeypatch, clean_host_allocator):
    monkeypatch.setattr(G, "PINNED_MEMORY_AVAILABLE", True)
    dev = torch.device("cuda")
    torch.manual_seed(0)
    W = [torch.nn.Parameter(torch.randn(1024, 1024, device = dev) * 0.03) for _ in range(6)]
    x0 = torch.randn(4096, 1024, device = dev)
    big, big_host, jam = torch.empty(128 << 20, dtype = torch.uint8, device = dev), \
        torch.empty(128 << 20, dtype = torch.uint8, pin_memory = True), torch.cuda.Stream()

    def run(inflight):
        monkeypatch.setenv("UNSLOTH_GC_MAX_INFLIGHT_COPIES", str(inflight))
        off = G.NonReentrantActivationOffloader()
        off.begin_forward()
        for w in W:
            w.grad = None
        h = x0.clone().requires_grad_(True)
        for i, w in enumerate(W):
            jam.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(jam):
                big_host.copy_(big, non_blocking = True)
            with off.hooks():
                out = ckpt.checkpoint(lambda a, b: a + torch.tanh(a @ b), h, w, use_reentrant = False)
            if i:
                h.data.mul_(1.5)
            h = out
        h.square().mean().backward()
        torch.cuda.synchronize()
        return [w.grad.clone() for w in W]

    base = run(0)
    for _ in range(3):
        assert all(torch.equal(a, b) for a, b in zip(base, run(2)))


def test_fresh_source_is_not_snapshot(G):
    off = _offloader(G, inflight = 2)
    seen = []
    off._host_copy = lambda x, non_blocking = True: seen.append(x) or torch.empty_like(x)
    x = torch.arange(4.0)
    for fresh in (True, False):
        assert off._to_pinned(G._OffloadedActivation(x.device, 0), x, 16, fresh = fresh)
    assert seen[0] is x and seen[1] is not x and torch.equal(seen[1], x)


def test_a_snapshot_without_room_copies_in_stream_order(G, monkeypatch):
    released = []
    monkeypatch.setattr(G, "_release_pinned", released.append)

    class Source(torch.Tensor):
        def clone(self, *args, **kwargs):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 MiB")

    x = torch.arange(4.0).as_subclass(Source)
    off = _offloader(G, inflight = 2)
    copies = []
    off._host_copy = lambda t, non_blocking = True: copies.append(t) or t.as_subclass(torch.Tensor).clone()
    record = G._OffloadedActivation(x.device, 0)
    assert off._to_pinned(record, x, 16)
    # The compute-stream copy, from x itself, with no keepalive: the side stream never reads it.
    assert len(copies) == 1 and copies[0] is x and record.keepalive is None and record.copied is None
    assert record.pinned_bytes == 16 and not released and off.stats["snapshot_oom"] == 1
    assert G.PINNED_MEMORY_AVAILABLE


def test_a_failed_snapshot_returns_its_pinned_reservation(G, monkeypatch):
    released = []
    monkeypatch.setattr(G, "_release_pinned", released.append)

    class Source(torch.Tensor):
        def clone(self, *args, **kwargs):
            raise RuntimeError("not an allocation failure")

    x = torch.arange(4.0).as_subclass(Source)
    with pytest.raises(RuntimeError, match = "not an allocation failure"):
        _offloader(G, inflight = 2)._to_pinned(G._OffloadedActivation(x.device, 0), x, 16)
    assert released == [16] and G.PINNED_MEMORY_AVAILABLE


def _stream_offloader(G, keep_last):
    off = _offloader(G, inflight = 2)
    off.stream_mode, off.keep_last = True, keep_last
    return off


@pytest.mark.parametrize("keep_last", [1, 2])
@pytest.mark.parametrize("write_after_pack", [False, True])
def test_keep_last_reads_the_input_as_packed(G, keep_last, write_after_pack):
    # Keep-last (the auto default on one CUDA GPU) defers an input's host copy to a later pack and hands the newest
    # inputs to backward from the device: a write after the pack the version counter misses must reach neither.
    def grads(off):
        w = torch.tensor([1.5, -2.0, 0.5, 3.0], requires_grad = True)
        x = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad = True)
        h = x * 1.0
        hs, outs = [], []
        for i in range(3):
            with off.hooks():  # one saved input per checkpoint: each is kept until the next one packs
                out = ckpt.checkpoint(lambda t: _block(t, w), h, use_reentrant = False)
            if write_after_pack:
                h.data.mul_(10.0)  # the caller reuses the input's storage (no autograd record)
            hs.append(h)
            outs.append(out)
            h = out * 0.1
        if write_after_pack:
            h.data.mul_(10.0)
        sum(o.sum() for o in outs).backward()
        return x.grad.clone(), w.grad.clone()

    base = grads(_offloader(G, inflight = 0))
    off = _stream_offloader(G, keep_last)
    kept = grads(off)
    assert all(torch.equal(a, b) for a, b in zip(base, kept)), (base, kept)
    assert off.stats.get("kept_snapshots", 0) > 0 and off.stats["offloaded"] > 0


def test_keep_last_snapshot_is_taken_once_per_shared_input(G):
    # A tensor several checkpoints save (encoder states, a shared KV) gets one snapshot and one host copy.
    off = _stream_offloader(G, keep_last = 1)
    w = torch.tensor([1.5, -2.0, 0.5, 3.0], requires_grad = True)
    shared = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad = True) * 1.0
    outs = []  # alive: a dropped graph's records die, and the next pack starts a new forward
    for _ in range(4):
        with off.hooks():
            outs.append(ckpt.checkpoint(_block, shared, w, use_reentrant = False))
    # w is a leaf, not a parameter: one snapshot for it and one for `shared`, each copied to the host once.
    assert off.stats["kept_snapshots"] == 2, off.stats
    assert off.stats["offloaded"] == 2 and off.stats["shared"] == 5, off.stats
