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

"""A weight passed into a non-reentrant checkpoint (a chunked loss's lm_head weight under full finetuning) stays on
the device: its module keeps it there anyway, so a host copy per chunk only costs PCIe and pinned memory."""
import contextlib

import pytest
import torch
import torch.utils.checkpoint as ckpt


class _Stream:
    def wait_event(self, event): pass
    def wait_stream(self, other): pass


class _Event:
    def record(self, stream = None): pass
    def query(self): return True


_COMPUTE = _Stream()


@pytest.fixture
def G(monkeypatch):
    monkeypatch.setenv("UNSLOTH_ALLOW_CPU", "1")
    for name in ("UNSLOTH_GC_OFFLOAD_BACKEND", "UNSLOTH_GC_STREAM_KEEP_LAST", "UNSLOTH_GC_PINNED_MAX_GB",
                 "UNSLOTH_GC_OFFLOAD_PARAMS"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_GC_OFFLOAD_MIN_BYTES", "0")
    monkeypatch.setenv("UNSLOTH_GC_MAX_INFLIGHT_COPIES", "1")
    try:
        from unsloth_zoo import gradient_checkpointing as G
    except ImportError as e:
        pytest.skip(f"unsloth_zoo import unavailable: {e}")
    monkeypatch.setattr(G, "_reserve_pinned", lambda nbytes: True)
    monkeypatch.setattr(G, "_release_pinned", lambda nbytes: None)
    monkeypatch.setattr(G, "PINNED_MEMORY_AVAILABLE", True)
    return G


def _offloader(G, stream_mode = False):
    class Fake(G.NonReentrantActivationOffloader):
        """CPU tensors play the device; records which tensors were copied to the "host"."""
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.copied = []

        def _on_host(self, x): return x.numel() == 0
        def _streamable(self, x): return True
        def _new_stream(self, device_index): return _Stream()
        def _current_stream(self, device_index): return _COMPUTE
        def _stream_ctx(self, stream): return contextlib.nullcontext()
        def _new_event(self): return _Event()
        def _record_stream(self, x, stream): pass

        def _host_copy(self, x, non_blocking = True):
            self.copied.append(x)
            return x.detach().clone()

        def _device_copy(self, host, device): return host.clone()
        def _empty_on_device(self, host, device): return torch.empty_like(host)

    off = Fake(stream_mode = stream_mode)
    off.snapshot = False  # `copied` records which tensors were offloaded, not their side-stream snapshots
    return off


def _param_storages(module):
    return {p.untyped_storage().data_ptr() for p in module.parameters()}


def _chunked_loss(head, hidden, checkpoint, transpose):
    def chunk(h, w):
        w = w if transpose else w.t()
        return (h.float() @ w.float()).logsumexp(-1).sum()
    weight = head.weight.t() if transpose else head.weight
    return sum(checkpoint(chunk, hidden[i : i + 4], weight) for i in range(0, hidden.shape[0], 4))


def _run(G, offloader, transpose):
    torch.manual_seed(0)
    body = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 16))
    head = torch.nn.Linear(16, 64, bias = False)
    x = torch.randn(16, 16)

    def checkpoint(fn, *args):
        if offloader is None:
            return ckpt.checkpoint(fn, *args, use_reentrant = False)
        with offloader.hooks():
            return ckpt.checkpoint(fn, *args, use_reentrant = False)

    hidden = checkpoint(body, x)
    _chunked_loss(head, hidden, checkpoint, transpose).backward()
    grads = [p.grad.clone() for p in (*body.parameters(), *head.parameters())]
    return grads, _param_storages(body) | _param_storages(head), head.weight.numel() * head.weight.element_size()


@pytest.mark.parametrize("transpose", [False, True], ids = ["weight", "weight_t_view"])
@pytest.mark.parametrize("stream_mode", [False, True], ids = ["default", "stream"])
def test_parameter_inputs_stay_on_device(G, transpose, stream_mode):
    reference, _, _ = _run(G, None, transpose)
    offloader = _offloader(G, stream_mode)
    grads, storages, weight_bytes = _run(G, offloader, transpose)
    copied = [t for t in offloader.copied if t.untyped_storage().data_ptr() in storages]
    assert copied == [], f"{len(copied)} parameter-backed saved tensors were copied to the host"
    stats = offloader.stats
    assert stats["kept_param"] == 4 and stats["kept_param_bytes"] == 4 * weight_bytes
    # The activations still go: the 4 hidden chunks.
    assert stats["offloaded"] + stats["kept"] == 4
    for a, b in zip(grads, reference):
        assert torch.equal(a, b)


@pytest.mark.parametrize("keep_last", [1, 2, 3])
def test_stream_kept_parameter_still_advances_keep_last(G, monkeypatch, keep_last):
    """Stream mode: the weight used to take a keep-last slot and push the hidden chunk before it to the host. Kept
    on the device, it still must, else the last chunk view pins the whole hidden state until backward."""
    monkeypatch.setenv("UNSLOTH_GC_STREAM_KEEP_LAST", str(keep_last))
    hidden = torch.randn(16, 16, requires_grad = True) * 2
    weight = torch.nn.Parameter(torch.randn(8, 16))

    def chunks_on_device(offloader):
        records, alive = [], []  # alive: a dead newest record would start a new forward
        for i in range(0, 16, 4):
            records.append(offloader.pack(hidden[i : i + 4]))
            alive.append(offloader.pack(weight))
        return [i for i, r in enumerate(records) if r.device_tensor is not None]

    kept = chunks_on_device(_offloader(G, stream_mode = True))
    monkeypatch.setenv("UNSLOTH_GC_OFFLOAD_PARAMS", "1")
    copied = chunks_on_device(_offloader(G, stream_mode = True))
    # Copied, the window's last keep_last slots alternate weight, chunk, weight, ...: keep_last // 2 chunks stay.
    assert kept == copied and len(kept) == keep_last // 2


def test_parameter_only_checkpoints_keep_bounded_state(G):
    """Weight-only checkpoints: each backward ends its forward, so the order never grows across steps."""
    offloader = _offloader(G, stream_mode = True)
    weight = torch.nn.Parameter(torch.randn(8, 16))
    for _ in range(1024):
        ckpt_out = None
        with offloader.hooks():
            ckpt_out = ckpt.checkpoint(lambda w: w.square().sum(), weight, use_reentrant = False)
        ckpt_out.backward()
    assert len(offloader.order) <= 1 and offloader.stats["forwards"] == 1024
    assert offloader.stats["kept_param"] == 1024


def test_expanded_parameter_view_stays_expanded(G):
    """A broadcast weight (scale.expand_as(x)) keeps its expanded classification: no keep-last slot, no eviction."""
    offloader = _offloader(G, stream_mode = True)
    scale = torch.nn.Parameter(torch.randn(1, 16))
    hidden = torch.randn(8, 16, requires_grad = True) * 2
    record = offloader.pack(hidden)
    kept = offloader.pack(scale.expand_as(hidden))
    assert offloader.stats["kept_expanded"] == 1 and offloader.stats["kept_param"] == 0
    assert record.device_tensor is not None and kept is not None


@pytest.mark.parametrize("stream_mode", [False, True], ids = ["default", "stream"])
def test_kept_parameter_unpack_closes_its_forward(G, stream_mode):
    """Backward through a weight-only checkpoint marks its forward as in backward, as the copied record did: the
    next checkpoint starts a new forward instead of evicting into the old one."""
    offloader = _offloader(G, stream_mode = stream_mode)
    weight = torch.nn.Parameter(torch.randn(8, 16))
    for step in range(3):
        with offloader.hooks():
            out = ckpt.checkpoint(lambda w: w.square().sum(), weight, use_reentrant = False)
        out.backward()
        assert offloader.order.backward_started
    hidden = torch.randn(8, 16, requires_grad = True) * 2
    record = offloader.pack(hidden)
    assert record.order is offloader.order and not offloader.order.backward_started
    assert offloader.stats["forwards"] == 4


def test_weight_only_checkpoint_still_prefetches(G):
    """Stream mode: a weight-only checkpoint after an activation checkpoint pushes that activation to the host (its
    keep-last slot), so its unpack must queue the activation's reload, as the copied weight's record did."""
    offloader = _offloader(G, stream_mode = True)
    weight = torch.nn.Parameter(torch.randn(8, 16))
    x = torch.randn(8, 16, requires_grad = True)
    with offloader.hooks():
        h = ckpt.checkpoint(lambda a: a.sin() * 2, x, use_reentrant = False)
    with offloader.hooks():
        reg = ckpt.checkpoint(lambda w: w.square().sum(), weight, use_reentrant = False)
    (h.sum() + reg).backward()
    assert offloader.stats["prefetched"] == 1


def _reload_trace(G, monkeypatch, copy_params, scenario = "weights_after_activation"):
    """Stream mode, keep_last 1, one hooks() context around (activation, weight, weight) checkpoints: when (in
    unpacks done) the activation comes back to the device during backward."""
    monkeypatch.setenv("UNSLOTH_GC_OFFLOAD_PARAMS", "1" if copy_params else "0")
    offloader = _offloader(G, stream_mode = True)
    events, unpacks = [], [0]
    device_copy, empty_on_device, unpack = offloader._device_copy, offloader._empty_on_device, offloader.unpack

    def traced(fn, kind):
        def wrapped(host, device):
            if host.shape == (8, 16): events.append((kind, unpacks[0]))
            return fn(host, device)
        return wrapped

    def traced_unpack(packed):
        unpacks[0] += 1
        return unpack(packed)

    offloader._device_copy = traced(device_copy, "reload")
    offloader._empty_on_device = traced(empty_on_device, "prefetch")
    offloader.unpack = traced_unpack
    if scenario == "weights_after_activation":
        w1, w2 = torch.nn.Parameter(torch.randn(4, 16)), torch.nn.Parameter(torch.randn(4, 16))
        x = torch.randn(8, 16, requires_grad = True)
        with torch.autograd.graph.saved_tensors_hooks(offloader.pack, offloader.unpack):
            h = ckpt.checkpoint(lambda a: a.sin() * 2, x, use_reentrant = False)
            r1 = ckpt.checkpoint(lambda w: w.square().sum(), w1, use_reentrant = False)
            r2 = ckpt.checkpoint(lambda w: w.cos().sum(), w2, use_reentrant = False)
        (h.sum() + r1 + r2).backward()
    else:
        # A chunked loss: one hooks() per checkpoint (as vision.py wraps them), each saving (hidden chunk, weight).
        head = torch.nn.Linear(16, 4, bias = False)
        hidden = torch.randn(32, 16, requires_grad = True) * 2
        loss = 0
        for i in range(0, 32, 8):
            with offloader.hooks():
                loss = loss + ckpt.checkpoint(lambda h, w: (h @ w.t()).logsumexp(-1).sum(), hidden[i : i + 8],
                                              head.weight, use_reentrant = False)
        loss.backward()
    return events


@pytest.mark.parametrize("scenario", ["weights_after_activation", "chunked_loss"])
def test_activation_reload_timing_matches_copied_parameters(G, monkeypatch, scenario):
    """A kept weight sits in the order where its copy did, so activations reload when they did then: never early
    (a reload ahead of a later checkpoint's recompute can push it out of memory), never late (a chunked loss's
    chunks still prefetch instead of reloading on the compute stream right before use)."""
    kept, copied = _reload_trace(G, monkeypatch, False, scenario), _reload_trace(G, monkeypatch, True, scenario)
    assert kept == copied
    if scenario == "chunked_loss": assert sum(kind == "prefetch" for kind, _ in kept) == 3


def test_live_kept_parameter_keeps_its_forward(G):
    """Unowned offloader: a forward ends when its newest record dies. A live kept weight is the newest record, so
    dropping an earlier auxiliary checkpoint's record does not start a new forward (which would split sharing)."""
    offloader = _offloader(G)
    aux = offloader.pack(torch.randn(8, 16, requires_grad = True) * 2)
    weight = offloader.pack(torch.nn.Parameter(torch.randn(8, 16)))
    order = offloader.order
    del aux
    offloader.pack(torch.randn(8, 16, requires_grad = True) * 2)
    assert offloader.order is order and weight.order is order


def test_kill_switch_offloads_parameters(G, monkeypatch):
    monkeypatch.setenv("UNSLOTH_GC_OFFLOAD_PARAMS", "1")
    reference, _, _ = _run(G, None, False)
    offloader = _offloader(G)
    grads, storages, _ = _run(G, offloader, False)
    assert sum(t.untyped_storage().data_ptr() in storages for t in offloader.copied) == 4
    assert offloader.stats["kept_param"] == 0
    for a, b in zip(grads, reference):
        assert torch.equal(a, b)


def test_distributed_offloads_parameters(G, monkeypatch):
    """FSDP2 / ZeRO-3 can free a parameter's storage before backward: under torch.distributed it is copied."""
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    reference, _, _ = _run(G, None, False)
    offloader = _offloader(G)
    grads, storages, _ = _run(G, offloader, False)
    assert sum(t.untyped_storage().data_ptr() in storages for t in offloader.copied) == 4
    assert offloader.stats["kept_param"] == 0
    for a, b in zip(grads, reference):
        assert torch.equal(a, b)


def test_layer_checkpoint_never_sees_weights(G):
    """The layer path (weights captured by the module, not passed in) saves only the layer input: unchanged."""
    offloader = _offloader(G)
    _, _, _ = _run(G, offloader, False)
    assert offloader.stats["offloaded"] == 4 and offloader.stats["kept_param"] == 4
    assert G.get_activation_offload_stats()["kept_param"] >= 4


def test_imports_this_tree(G):
    import os
    assert os.path.dirname(os.path.dirname(os.path.abspath(G.__file__))) == os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
