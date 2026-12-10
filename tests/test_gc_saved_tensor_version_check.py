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

"""Saved tensors the offload hooks keep by reference must raise on unpack if modified in place, like torch's SavedVariable."""
import contextlib

import pytest
import torch
import torch.utils.checkpoint as ckpt

VERSION_ERROR = "modified by an inplace operation"


class _FakeStream:
    def wait_event(self, event): pass
    def wait_stream(self, other): pass


class _FakeEvent:
    def record(self, stream = None): pass
    def query(self): return True


@pytest.fixture
def G(monkeypatch):
    monkeypatch.setenv("UNSLOTH_ALLOW_CPU", "1")
    for name in ("UNSLOTH_GC_OFFLOAD_BACKEND", "UNSLOTH_GC_STREAM_KEEP_LAST", "UNSLOTH_GC_MAX_INFLIGHT_COPIES"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_GC_OFFLOAD_MIN_BYTES", "0")
    from unsloth_zoo import gradient_checkpointing as G
    monkeypatch.setattr(G, "PINNED_MEMORY_AVAILABLE", False)
    return G


def _fake_device(G, stream_mode, keep_last = "1", min_bytes = 0, snapshot = True):
    # CPU tensors play the device so the record paths run on CPU (seams of test_gc_offload_lifecycle).
    class FakeDeviceOffloader(G.NonReentrantActivationOffloader):
        def _on_host(self, x): return x.numel() == 0
        def _streamable(self, x): return True
        def _new_stream(self, device_index): return _FakeStream()
        def _current_stream(self, device_index): return _FakeStream()
        def _stream_ctx(self, stream): return contextlib.nullcontext()
        def _new_event(self): return _FakeEvent()
        def _record_stream(self, x, stream): pass
        def _host_copy(self, x, non_blocking = True): return x.detach().clone()
        def _device_copy(self, host, device): return host.clone()
        def _empty_on_device(self, host, device): return torch.empty_like(host)
    off = FakeDeviceOffloader(stream_mode = stream_mode)
    off.keep_last = int(keep_last)
    off.min_bytes = min_bytes
    off.snapshot = snapshot
    return off


def _masked_square(t, m):
    return (t * m).square()


def _run(hooks, mutate):
    x = torch.tensor([1., 2.], requires_grad = True)
    mask = torch.tensor([1., 0.])
    with hooks:
        y = ckpt.checkpoint(_masked_square, x, mask, use_reentrant = False)
    if mutate: mask.copy_(torch.tensor([0., 1.]))
    y.sum().backward()
    return x.grad


def test_imports_own_tree(G):
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert os.path.abspath(G.__file__).startswith(root + os.sep), (G.__file__, root)


def test_stock_checkpoint_raises_on_mutated_input():
    with pytest.raises(RuntimeError, match = VERSION_ERROR):
        _run(contextlib.nullcontext(), mutate = True)


def test_offload_hooks_raise_on_mutated_input(G):
    # Unpatched: backward recomputed with mask [0, 1] and returned [0, 4] instead of [2, 0].
    with pytest.raises(RuntimeError, match = VERSION_ERROR):
        _run(G.non_reentrant_offload_hooks(), mutate = True)


@pytest.mark.parametrize("mode", ["small", "stream_keep_last"])
def test_record_and_keep_paths_raise_on_mutated_input(G, mode):
    # Keep-last by reference (UNSLOTH_GC_OFFLOAD_SNAPSHOT=0); its default snapshot is covered below.
    off = _fake_device(G, stream_mode = mode == "stream_keep_last", min_bytes = 1 << 20 if mode == "small" else 0,
                       snapshot = False)
    w = torch.tensor([1., 0.], requires_grad = True)
    x = torch.tensor([1., 2.], requires_grad = True)
    with off.hooks():
        y = ckpt.checkpoint(_masked_square, x, w, use_reentrant = False)
    with torch.no_grad(): w.copy_(torch.tensor([0., 1.]))
    with pytest.raises(RuntimeError, match = VERSION_ERROR):
        y.sum().backward()


def test_stream_mode_deferred_host_copy_raises(G):
    # keep_last=1 by reference: the first input is copied to the host only when the second packs, after the change.
    off = _fake_device(G, stream_mode = True, keep_last = "1", snapshot = False)
    w = torch.tensor([1., 0.], requires_grad = True)
    x = torch.tensor([1., 2.], requires_grad = True)
    with off.hooks():
        y1 = ckpt.checkpoint(_masked_square, x, w, use_reentrant = False)
    with torch.no_grad(): w.copy_(torch.tensor([0., 1.]))
    with off.hooks():
        y2 = ckpt.checkpoint(_masked_square, x.detach().requires_grad_(), torch.ones(2, requires_grad = True),
                             use_reentrant = False)
    assert off.stats["offloaded"] >= 1
    with pytest.raises(RuntimeError, match = VERSION_ERROR):
        (y1.sum() + y2.sum()).backward()


@pytest.mark.parametrize("mode", ["hooks", "fake_default", "fake_small", "fake_stream"])
def test_unmutated_grads_match_stock(G, mode):
    if mode == "hooks":
        make = G.non_reentrant_offload_hooks
    else:
        off = _fake_device(G, stream_mode = mode == "fake_stream", min_bytes = 1 << 20 if mode == "fake_small" else 0)
        make = off.hooks

    def grads(hooks_fn):
        torch.manual_seed(0)
        a = torch.randn(4, 3, requires_grad = True)
        b = torch.randn(4, 3, requires_grad = True)
        mask = (torch.rand(4, 3) > 0.5).float()
        h = a
        for _ in range(3):
            with hooks_fn():
                h = ckpt.checkpoint(lambda t, u, m: (t * u * m).tanh() + t, h, b, mask, use_reentrant = False)
        h.sum().backward()
        return a.grad, b.grad

    ref = grads(contextlib.nullcontext)
    got = grads(make)
    assert torch.equal(ref[0], got[0]) and torch.equal(ref[1], got[1])


def test_tensor_without_version_counter_is_not_checked(G):
    off = G.NonReentrantActivationOffloader()
    with torch.inference_mode():
        t = torch.ones(2)
    packed = off.pack(t)
    assert off.unpack(packed) is t


@pytest.mark.parametrize("keep_last", ["1", "2"])
def test_stream_keep_last_snapshot_reads_the_inputs_as_packed(G, keep_last):
    # With the snapshot (the default), keep-last reads what the checkpoints saw, as the copy at pack does: a later
    # in-place change, recorded or not, reaches neither the deferred host copy nor the record kept for backward.
    def grads(off):
        w = torch.tensor([1., 0.], requires_grad = True)
        x = torch.tensor([1., 2.], requires_grad = True)
        with off.hooks():
            y1 = ckpt.checkpoint(_masked_square, x, w, use_reentrant = False)
        with torch.no_grad():
            w.copy_(torch.tensor([0., 1.]))
        with off.hooks():
            y2 = ckpt.checkpoint(_masked_square, x.detach().requires_grad_(), torch.ones(2, requires_grad = True),
                                 use_reentrant = False)
        w.data.mul_(10.0)
        (y1.sum() + y2.sum()).backward()
        return x.grad, w.grad

    copied = grads(_fake_device(G, stream_mode = False))
    kept_off = _fake_device(G, stream_mode = True, keep_last = keep_last)
    kept = grads(kept_off)
    assert all(torch.equal(a, b) for a, b in zip(copied, kept)), (copied, kept)
    assert kept_off.stats.get("kept_snapshots", 0) >= 1
    assert torch.equal(copied[1], torch.tensor([2., 0.]))  # (x * w)^2 with w = [1, 0] at pack
