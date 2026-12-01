# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Layer-major windows under Unsloth's offloading checkpoint where it stores float32 layer inputs in bfloat16
(autocast, or UNSLOTH_OFFLOAD_FP32=bf16): the window recomputes from the same rounded inputs standard accumulation's
recompute gets back, so gradients are bitwise those of standard accumulation (it used to refuse the window).
Runs UnslothCheckpointFunction's offload path on the CPU with the device streams stubbed out."""

import contextlib
import functools

import pytest

torch = pytest.importorskip("torch")

from unsloth_zoo import gradient_checkpointing as G
from unsloth_zoo import block_swap_layer_major as lm

_SAVED = (
    "CPU_BUFFERS", "CPU_INDEX", "GPU_BUFFERS", "GPU_BUFFERS_B", "USE_DOUBLE_BUFFER", "EXTRA_STREAMS", "MAIN_STREAMS",
    "NEXT_BUFFER_SLOT", "MINIMUM_SIZE", "FP32_OFFLOAD_EXACT", "FP32_OFFLOAD_MODE", "BACKWARD_PASS", "FIRST_PASS",
    "LAST_GC_INDEX", "CURRENT_GC_INDEX", "USE_UNSLOTH_GC", "BUFFER_EVENTS_A", "BUFFER_EVENTS_B", "GPU_BUFFER_DTYPE",
)
W, L, N = 16, 4, 3


class _NoStream:
    def wait_stream(self, other): pass
    def wait_event(self, event): pass
    def record_event(self): return None


@pytest.fixture
def offload(monkeypatch):
    monkeypatch.setenv("UNSLOTH_ALLOW_CPU", "1")
    monkeypatch.setenv("UNSLOTH_DISABLE_PINNED_MEMORY", "1")
    monkeypatch.setenv("UNSLOTH_DISABLE_DOUBLE_BUFFER", "1")
    G._double_buffer_disabled.cache_clear()
    saved = {n: getattr(G, n, None) for n in _SAVED}

    def setup(env, minimum = 0):
        if env is None: monkeypatch.delenv("UNSLOTH_OFFLOAD_FP32", raising = False)
        else: monkeypatch.setenv("UNSLOTH_OFFLOAD_FP32", env)
        G.initialize_unsloth_gradient_checkpointing(torch.float32)
        stream = _NoStream()
        monkeypatch.setattr(G, "_ensure_device_buffers", lambda i: None)
        monkeypatch.setattr(G, "_compute_stream", lambda i: stream)
        monkeypatch.setattr(G, "torch_gpu_stream", lambda s: contextlib.nullcontext(), raising = False)
        G.GPU_BUFFERS = {None: torch.empty(G.INITIAL_GPU_BUFFER_SIZE)}
        G.GPU_BUFFERS_B = None
        G.USE_DOUBLE_BUFFER = False
        G.EXTRA_STREAMS = {None: stream}
        G.NEXT_BUFFER_SLOT = {None: 0}
        G.MINIMUM_SIZE = minimum
    yield setup
    for n, v in saved.items(): setattr(G, n, v)
    G._reset_cpu_slots()
    G._double_buffer_disabled.cache_clear()


class _Residual(torch.nn.Module):
    """A decoder layer with a float32 residual stream (FORCE_FLOAT32 style) and Unsloth's offloading checkpoint."""
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(W, W)
        self.gradient_checkpointing = True
        self._gradient_checkpointing_func = G.unsloth_offloaded_gradient_checkpoint

    def _inner(self, x):
        return x + torch.tanh(self.lin(x)).float()

    def forward(self, x, **kwargs):
        if self.gradient_checkpointing and self.training:
            return self._gradient_checkpointing_func(self._inner, x)
        return self._inner(x)


def _stack():
    torch.manual_seed(0)
    return torch.nn.ModuleList([_Residual() for _ in range(L)])


def _fns(layers, autocast):
    def fn(m):
        x = (torch.randn(2, 5, W, generator = torch.Generator().manual_seed(m)) * 3).requires_grad_(True)
        ctx = torch.autocast("cpu", dtype = torch.bfloat16) if autocast else contextlib.nullcontext()
        with ctx:
            for layer in layers:
                x = layer(x)
            loss = x.square().mean() / N
        loss.backward()
        return loss.detach()
    return [functools.partial(fn, m) for m in range(N)]


def _standard(layers, fns):
    for p in layers.parameters():
        p.grad = None
    losses = [f() for f in fns]
    return losses, {n: p.grad.clone() for n, p in layers.named_parameters()}


def _window(layers, fns):
    for p in layers.parameters():
        p.grad = None
    lm.layer_major_stats(reset = True)
    losses, why = lm.run_layer_major(layers, fns, model = layers)
    return losses, why, {n: p.grad.clone() for n, p in layers.named_parameters() if p.grad is not None}


def _same(a, b):
    return a.keys() == b.keys() and bool(a) and all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("env, autocast", [(None, True), ("bf16", False)])
def test_window_recomputes_from_the_rounded_offloaded_inputs(offload, monkeypatch, env, autocast):
    offload(env)
    views, real = [], G._view_bytes_as
    monkeypatch.setattr(G, "_view_bytes_as", lambda *a: views.append(a[2]) or real(*a))
    layers = _stack()
    fns = _fns(layers, autocast)
    _standard(layers, fns)                     # Unsloth's first pass: numbers the layers, keeps the last one exact
    assert not G.FIRST_PASS and G.LAST_GC_INDEX == L
    views.clear()
    base_losses, base = _standard(layers, fns)
    # (L - 1) offloads per micro-batch (the last layer stays), each viewed once at store and twice at reload (staging + host), in bfloat16.
    assert set(views) == {torch.bfloat16} and len(views) == 3 * N * (L - 1), len(views)
    losses, why, got = _window(layers, fns)
    # Failing before: "Unsloth's checkpoint stores float32 layer inputs in bfloat16 for the recompute".
    assert why is None, why
    s = lm.layer_major_stats()
    assert (s["windows"], s["recomputes"], s["aborts"]) == (1, N * L, 0), s
    assert all(torch.equal(a, b) for a, b in zip(base_losses, losses))
    assert _same(base, got), "the window's gradients differ from standard accumulation"


def test_skipping_the_rounding_changes_the_gradients(offload, monkeypatch):
    """The rounding is engaged: a window that recomputes from the exact inputs trains something else."""
    offload("bf16")
    layers = _stack()
    fns = _fns(layers, False)
    _standard(layers, fns)
    _, base = _standard(layers, fns)
    monkeypatch.setattr(G, "_offload_rounding", lambda x, k: (None, None))
    _, why, got = _window(layers, fns)
    assert why is None, why
    assert not _same(base, got)


def test_inputs_below_the_offload_size_stay_exact(offload):
    """Standard keeps inputs under MINIMUM_SIZE (and the last layer's) exact: so does the window."""
    offload("bf16", minimum = 1 << 30)
    layers = _stack()
    fns = _fns(layers, False)
    _standard(layers, fns)
    _, base = _standard(layers, fns)
    _, why, got = _window(layers, fns)
    assert why is None, why
    assert _same(base, got)


@pytest.mark.parametrize("case", ["first_pass", "numbering", "current"])
def test_unknowable_offload_decisions_are_refused(offload, case):
    offload("bf16")
    layers = _stack()
    fns = _fns(layers, False)
    if case != "first_pass":
        _standard(layers, fns)
    if case == "numbering":
        G.LAST_GC_INDEX = L + 1                # another checkpointed call in standard's forward
    elif case == "current":
        G.CURRENT_GC_INDEX = 1                 # a checkpointed call ran inside the micro-batch
    _, why, _ = _window(layers, fns)
    assert why is not None and "bfloat16" in why, why


def test_offload_rounding_matches_unsloth_checkpoint_function(offload):
    offload("bf16", minimum = 0)
    x = torch.zeros(4, W)
    G.FIRST_PASS, G.CURRENT_GC_INDEX, G.LAST_GC_INDEX = False, 0, 3
    assert G._offload_rounding(x, 1) == (torch.bfloat16, None)
    assert G._offload_rounding(x, 3) == (None, None)           # the forward's last call stays on the device
    assert G._offload_rounding(x.bfloat16(), 1) == (None, None)
    G.MINIMUM_SIZE = x.numel() * 2
    assert G._offload_rounding(x, 1) == (None, None)
    G.FIRST_PASS = True
    assert G._offload_rounding(torch.zeros(4, W), 1)[1] is not None
