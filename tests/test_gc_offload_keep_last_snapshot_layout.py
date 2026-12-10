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

import pytest
import torch
import torch.utils.checkpoint as ckpt


@pytest.fixture
def G(monkeypatch):
    monkeypatch.setenv("UNSLOTH_ALLOW_CPU", "1")
    for name in ("UNSLOTH_GC_OFFLOAD_BACKEND", "UNSLOTH_GC_STREAM_KEEP_LAST", "UNSLOTH_GC_MAX_INFLIGHT_COPIES",
                 "UNSLOTH_GC_OFFLOAD_SNAPSHOT", "UNSLOTH_GC_OFFLOAD_SHARE", "UNSLOTH_ACTIVATION_FP8"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_GC_OFFLOAD_MIN_BYTES", "0")
    from unsloth_zoo import gradient_checkpointing as G
    monkeypatch.setattr(G, "PINNED_MEMORY_AVAILABLE", False)
    return G


class _Stream:
    def __init__(self, name):
        self.name, self.waited = name, []

    def wait_stream(self, other):
        self.waited.append(other.name)

    def wait_event(self, event):
        pass


def _offloader(G, stream_mode = True, keep_last = 1, snapshot = True):
    class CpuDeviceOffloader(G.NonReentrantActivationOffloader):
        current = _Stream("compute")
        recorded = []
        def _on_host(self, x): return x.numel() == 0
        def _streamable(self, x): return True
        def _current_stream(self, device_index): return self.current
        def _record_stream(self, x, stream): self.recorded.append(stream.name)
        def _host_copy(self, x, non_blocking = True): return x.detach().clone()
        def _device_copy(self, host, device): return host.clone()
        def _prefetch(self, index, order = None): pass
        def _fp8_capable(self, x): return True

    off = CpuDeviceOffloader(stream_mode = stream_mode)
    off.keep_last, off.max_inflight, off.snapshot, off.fp8 = keep_last, 0, snapshot, False
    return off


def _checkpoint(off, fn, x):
    with off.hooks():
        return ckpt.checkpoint(fn, x, use_reentrant = False)


def test_imports_own_tree(G):
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert os.path.abspath(G.__file__).startswith(root + os.sep), (G.__file__, root)


@pytest.mark.parametrize("view", ["gapped", "transposed"])
def test_kept_snapshot_keeps_the_input_layout(G, view):
    def run(snapshot):
        off = _offloader(G, snapshot = snapshot)
        base = torch.arange(1., 17.)
        x = (base[::2] if view == "gapped" else base.view(4, 4).t()).requires_grad_()
        seen = []

        def block(t):
            seen.append(t.stride())
            return (t * (2 if t.is_contiguous() else 1)).square()

        _checkpoint(off, block, x).sum().backward()
        return seen, x.grad, off.stats["kept_snapshots"]

    seen, grad, snapshots = run(True)
    ref_seen, ref_grad, _ = run(False)
    assert seen[0] == seen[1] == ref_seen[1], seen
    assert torch.equal(grad, ref_grad), (grad, ref_grad)
    assert snapshots == 1


def test_fp8_eligibility_follows_the_packed_input(G):
    n = G._FP8_MIN_NUMEL
    x = torch.linspace(0.1, 2, 2 * n).to(torch.bfloat16)[::2].requires_grad_()
    off = _offloader(G)
    off.fp8 = True
    one = torch.ones(1, dtype = torch.bfloat16, requires_grad = True)
    (_checkpoint(off, torch.square, x).sum() + _checkpoint(off, torch.square, one).sum()).backward()
    assert off.stats["offloaded"] == 1 and off.stats["kept_snapshots"] == 2
    assert off.stats["fp8"] == 0, off.stats
    assert torch.equal(x.grad, x.detach() * 2)


def test_a_repacked_shared_input_reads_its_own_pack(G):
    # Packed, evicted, packed again, then .data written: the second record reads its own pack.
    def run(stream_mode):
        off = _offloader(G, stream_mode = stream_mode)
        x = torch.arange(1., 5.).requires_grad_()
        outs = [_checkpoint(off, torch.square, x),
                _checkpoint(off, torch.square, torch.ones(4, requires_grad = True)),
                _checkpoint(off, torch.square, x)]
        x.data.mul_(10)
        sum(o.sum() for o in outs).backward()
        return x.grad

    assert torch.equal(run(True), run(False))
    assert torch.equal(run(True), torch.tensor([4., 8., 12., 16.]))


def test_keep_last_follows_the_sharing_contract(G, monkeypatch):
    def run(stream_mode):
        off = _offloader(G, stream_mode = stream_mode, keep_last = 2)
        x = torch.arange(1., 5.).requires_grad_()
        outs = [_checkpoint(off, torch.square, x)]
        x.data.mul_(10)
        outs.append(_checkpoint(off, torch.square, x))
        sum(o.sum() for o in outs).backward()
        return x.grad

    assert torch.equal(run(True), run(False))
    monkeypatch.setenv("UNSLOTH_GC_OFFLOAD_SHARE", "0")
    assert torch.equal(run(True), torch.tensor([22., 44., 66., 88.]))
    assert torch.equal(run(False), torch.tensor([22., 44., 66., 88.]))


def test_a_snapshot_read_on_another_stream_waits_for_its_clone(G):
    off = _offloader(G)
    first, second = _Stream("first"), _Stream("second")
    x = torch.arange(1., 5.).requires_grad_()
    off.current = first
    a = _checkpoint(off, torch.square, x)
    off.current = second  # the next pack evicts x's snapshot on another stream
    b = _checkpoint(off, torch.square, torch.ones(4, requires_grad = True))
    assert second.waited == ["first"] and "second" in off.recorded
    off.current = first
    (a.sum() + b.sum()).backward()
    assert torch.equal(x.grad, x.detach() * 2)


def test_same_stream_eviction_adds_no_wait(G):
    off = _offloader(G)
    x = torch.arange(1., 5.).requires_grad_()
    a = _checkpoint(off, torch.square, x)
    b = _checkpoint(off, torch.square, torch.ones(4, requires_grad = True))
    assert off.current.waited == [] and off.recorded == []
    (a.sum() + b.sum()).backward()


def test_a_snapshot_without_room_is_tried_once(G, monkeypatch):
    attempts = []

    class Source(torch.Tensor):
        def clone(self, *args, **kwargs):
            attempts.append(1)
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 MiB")

    monkeypatch.setattr(G, "PINNED_MEMORY_AVAILABLE", True)
    monkeypatch.setattr(G, "_pinned_memory_disabled", lambda: False)
    monkeypatch.setattr(G, "_reserve_pinned", lambda nbytes: True)
    monkeypatch.setattr(G, "_release_pinned", lambda nbytes: None)
    off = _offloader(G)
    off.max_inflight = 2
    off._new_stream = lambda index: _Stream("side")
    off._host_copy = lambda t, non_blocking = True: t.as_subclass(torch.Tensor).clone()
    x = torch.arange(1., 5.).as_subclass(Source).requires_grad_()
    packed = off.pack(x)
    assert len(attempts) == 1 and off.stats["snapshot_oom"] == 1
    assert packed.host is not None and packed.device_tensor is None
    assert torch.equal(off.unpack(packed), torch.arange(1., 5.))


@pytest.mark.parametrize("view", [
    lambda t: t.as_strided((2, 3), (3, 2)),  # interleaved, no overlap
    lambda t: t[:8].unfold(0, 3, 1),  # overlapping windows of a larger storage
])
def test_an_unproven_layout_is_still_snapshot(G, view):
    # Overlap the span check cannot rule out still gets a (dense) snapshot, so a .data write misses recompute.
    ref = torch.arange(1., 33.).requires_grad_()
    view(ref).square().sum().backward()
    off = _offloader(G)
    base = torch.arange(1., 33.).requires_grad_()
    out = _checkpoint(off, torch.square, view(base))
    base.data.mul_(10)
    out.sum().backward()
    assert off.stats["kept_snapshots"] == 1
    assert torch.equal(base.grad, ref.grad), (base.grad, ref.grad)


def test_an_expanded_input_is_kept_not_materialized(G):
    off = _offloader(G)
    x = torch.arange(1., 5.).requires_grad_()
    _checkpoint(off, torch.square, x.expand(1000, 4)).sum().backward()
    assert off.stats["kept_snapshots"] == 0
    assert torch.equal(x.grad, 2000 * x.detach())
