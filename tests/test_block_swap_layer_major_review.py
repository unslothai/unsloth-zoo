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

"""Layer-major windows: protocol edge cases (CPU, small toy layers). Each case either refuses / rolls back the window
leaving the caller's state as it was, or matches standard accumulation bitwise."""

import collections
import functools
import importlib.util
import os
import threading

import pytest
import torch

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "block_swap_layer_major_review_under_test", os.path.join(_HERE, "unsloth_zoo", "block_swap_layer_major.py"))
lm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lm)

W = 16


def _x(m, requires_grad = True):
    return torch.randn(2, 5, W, generator = torch.Generator().manual_seed(m)).requires_grad_(requires_grad)


def _zero(mods):
    for p in mods.parameters():
        p.grad = None


def _grads(mods):
    return {n: None if p.grad is None else p.grad.clone() for n, p in mods.named_parameters()}


def _standard(layers, fn, n = 2):
    _zero(layers)
    losses = [fn(m) for m in range(n)]
    return losses, _grads(layers)


def _window(layers, fn, n = 2, model = None):
    _zero(layers)
    return lm.run_layer_major(layers, [functools.partial(fn, m) for m in range(n)], model = model or layers)


def _bitwise_or_refused(layers, fn, n = 2, model = None):
    """The window either refuses (no gradient left) or matches standard accumulation bitwise."""
    base_losses, base = _standard(layers, fn, n)
    results, why = _window(layers, fn, n, model)
    if results is None:
        assert all(p.grad is None for p in layers.parameters()), why
        return why
    assert all(torch.equal(a, b) for a, b in zip(base_losses, results))
    got = _grads(layers)
    for k in base:
        assert (base[k] is None) == (got[k] is None) and (base[k] is None or torch.equal(base[k], got[k])), k
    return None


class _Lin(torch.nn.Module):
    def __init__(self, ckpt = None):
        super().__init__()
        self.lin = torch.nn.Linear(W, W)
        self.gradient_checkpointing = ckpt is not None
        self._gradient_checkpointing_func = ckpt

    def _inner(self, x, **kwargs):
        return torch.tanh(self.lin(x))

    def forward(self, x, **kwargs):
        if self.gradient_checkpointing and self.training:
            return self._gradient_checkpointing_func(functools.partial(self._inner, **kwargs), x)
        return self._inner(x, **kwargs)


_REENTRANT = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant = True)


# ---------------------------------------------------------------- auxiliary outputs
def test_a_layer_returning_its_hidden_output_twice_counts_its_gradient_once():
    class Twice(_Lin):
        def _inner(self, x, **kwargs):
            h = torch.tanh(self.lin(x))
            return h, h

    torch.manual_seed(0)
    layers = torch.nn.ModuleList([Twice(_REENTRANT) for _ in range(3)])

    def fn(m):
        x = _x(m)
        for layer in layers:
            x = layer(x)[0]   # the alias is never used
        loss = x.square().sum()
        loss.backward()
        return loss.detach()

    assert _bitwise_or_refused(layers, fn) is None


def test_a_frozen_weight_returned_by_a_layer_stays_frozen():
    class Returns(_Lin):
        def __init__(self, ckpt = None):
            super().__init__(ckpt)
            self.frozen = torch.nn.Parameter(torch.ones(W), requires_grad = False)

        def _inner(self, x, **kwargs):
            return torch.tanh(self.lin(x)) * self.frozen, self.frozen

    torch.manual_seed(0)
    layers = torch.nn.ModuleList([Returns() for _ in range(3)])

    def fn(m):
        x, extra = _x(m), 0
        for layer in layers:
            x, f = layer(x)
            extra = extra + f.sum()
        loss = x.square().sum() + extra
        loss.backward()
        return loss.detach()

    _bitwise_or_refused(layers, fn)
    assert all(not layer.frozen.requires_grad and layer.frozen.grad is None for layer in layers)


# ---------------------------------------------------------------- mappings passed to every layer
class _Mapper(torch.nn.Module):
    """Writes its output into `shared`; the last layer reads layer 0's entry the way `read` says."""
    def __init__(self, i, read = None):
        super().__init__()
        self.lin, self.i, self.read = torch.nn.Linear(W, W), i, read

    def forward(self, x, shared = None):
        if self.read == "setdefault":
            x = x + shared.setdefault(0, torch.zeros(()))
        elif self.read == "pop":
            v = shared.pop(0)
            shared[0] = v
            x = x + v
        elif self.read == "dict.get":
            x = x + dict.get(shared, 0)
        h = torch.tanh(self.lin(x))
        shared[self.i] = h
        return h


def _mapper_fn(layers, outer_loss = False):
    def fn(m):
        x, shared = _x(m), {}
        for layer in layers:
            x = layer(x, shared = shared)
        loss = x.square().sum() + (shared[0].sum() if outer_loss else 0)
        loss.backward()
        return loss.detach()
    return fn


@pytest.mark.parametrize("read", ["setdefault", "pop", "dict.get"])
def test_reading_another_layers_mapping_entry_any_way_refuses_or_matches(read):
    torch.manual_seed(0)
    layers = torch.nn.ModuleList([_Mapper(i, read if i == 2 else None) for i in range(3)])
    why = _bitwise_or_refused(layers, _mapper_fn(layers))
    assert why is not None   # the read carries a gradient standard accumulation gives and the window cannot


def test_a_loss_reading_a_mapping_entry_refuses():
    torch.manual_seed(0)
    layers = torch.nn.ModuleList([_Mapper(i) for i in range(3)])
    why = _bitwise_or_refused(layers, _mapper_fn(layers, outer_loss = True))
    assert why is not None and "mapping" in why


def test_mapping_writes_keep_their_order():
    class Order(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(W, W)

        def forward(self, x, shared = None):
            h = torch.tanh(self.lin(x))
            shared[5 + 10 * len(shared)] = h.detach()
            shared[1 + 10 * len(shared)] = h.detach()
            return h

    torch.manual_seed(0)
    layers = torch.nn.ModuleList([Order() for _ in range(2)])
    orders = []

    def fn(m):
        x, shared = _x(m), {}
        for layer in layers:
            x = layer(x, shared = shared)
        orders.append(list(shared))
        x.sum().backward()
        return x.sum().detach()

    _standard(layers, fn)
    standard = list(orders)
    orders.clear()
    results, why = _window(layers, fn)
    assert why is None, why
    assert orders == standard


def test_a_rollback_puts_a_long_lived_mapping_back():
    torch.manual_seed(0)
    layers = torch.nn.ModuleList([_Mapper(i) for i in range(3)])
    shared = {"kept": torch.ones(1)}

    def fn(m):
        x = _x(m)
        for i, layer in enumerate(layers):
            x = layer(x, shared = shared)
        raise lm.LayerMajorAbort("injected after the layers")

    _zero(layers)
    results, why = lm.run_layer_major(layers, [functools.partial(fn, m) for m in range(2)], model = layers)
    assert results is None
    assert list(shared) == ["kept"]


def test_an_empty_list_a_layer_fills_is_emptied_again_on_the_refusal():
    class Appends(_Lin):
        def forward(self, x, out = None):
            out.append(1)
            return torch.tanh(self.lin(x))

    torch.manual_seed(0)
    layers = torch.nn.ModuleList([Appends() for _ in range(2)])
    sink = []

    def fn(m):
        x = _x(m)
        for layer in layers:
            x = layer(x, out = sink)
        x.sum().backward()

    results, why = _window(layers, fn)
    assert results is None and sink == []


# ---------------------------------------------------------------- side inputs
def test_a_trainable_first_input_with_a_side_input_derived_from_it_refuses_or_matches():
    class Side(_Lin):
        def forward(self, x, side = None):
            return torch.tanh(self.lin(x) + side)

    torch.manual_seed(0)
    layers = torch.nn.ModuleList([Side() for _ in range(2)])
    prompt = torch.nn.Parameter(torch.randn(2, 5, W))
    owner = torch.nn.Module()
    owner.layers, owner.prompt = layers, prompt

    def fn(m):
        x = prompt   # a learned prompt fed straight in
        side = (prompt * 0.5).detach() + prompt * 0.5
        for layer in layers:
            x = layer(x, side = side)
        loss = x.square().sum() * (m + 1)
        loss.backward()
        return loss.detach()

    _zero(owner)
    base = [fn(m) for m in range(2)]
    want = prompt.grad.clone()
    _zero(owner)
    results, why = lm.run_layer_major(layers, [functools.partial(fn, m) for m in range(2)], model = owner)
    if results is not None:
        assert torch.equal(prompt.grad, want)
    else:
        assert prompt.grad is None


# ---------------------------------------------------------------- decoder buffers
def test_an_inference_tensor_buffer_does_not_break_the_window():
    class Buffered(_Lin):
        def __init__(self):
            super().__init__()
            with torch.inference_mode():
                self.register_buffer("table", torch.ones(W))

        def _inner(self, x, **kwargs):
            return torch.tanh(self.lin(x)) + self.table

    torch.manual_seed(0)
    layers = torch.nn.ModuleList([Buffered() for _ in range(2)])

    def fn(m):
        x = _x(m)
        for layer in layers:
            x = layer(x)
        loss = x.square().sum()
        loss.backward()
        return loss.detach()

    assert _bitwise_or_refused(layers, fn) is None


def test_a_buffer_rebound_in_the_forward_refuses_and_is_put_back():
    class Counter(_Lin):
        def __init__(self):
            super().__init__()
            self.register_buffer("count", torch.zeros(()))

        def _inner(self, x, **kwargs):
            self.count = self.count + 1
            return torch.tanh(self.lin(x)) * self.count

    torch.manual_seed(0)
    layers = torch.nn.ModuleList([Counter() for _ in range(2)])

    def fn(m):
        x = _x(m)
        for layer in layers:
            x = layer(x)
        loss = x.square().sum()
        loss.backward()
        return loss.detach()

    before = [layer.count for layer in layers]
    results, why = _window(layers, fn)
    assert results is None and "buffer" in why, why
    assert all(layer.count is b and float(b) == 0 for layer, b in zip(layers, before))


def test_a_buffer_written_by_the_recompute_refuses_and_is_put_back():
    class RecomputeWrites(_Lin):
        def __init__(self):
            super().__init__(_REENTRANT)
            self.register_buffer("seen", torch.zeros(()))

        def _inner(self, x, **kwargs):
            if torch.is_grad_enabled():   # only the grad-mode recompute of a reentrant checkpoint
                with torch.no_grad():
                    self.seen.add_(1)
            return torch.tanh(self.lin(x)) * (1 + self.seen)

    torch.manual_seed(0)
    layers = torch.nn.ModuleList([RecomputeWrites() for _ in range(2)])

    def fn(m):
        x = _x(m)
        for layer in layers:
            x = layer(x)
        loss = x.square().sum()
        loss.backward()
        return loss.detach()

    results, why = _window(layers, fn)
    assert results is None and "buffer" in why, why
    assert all(float(layer.seen) == 0 for layer in layers)
    assert all(p.grad is None for p in layers.parameters())


# ---------------------------------------------------------------- generator snapshots
def test_snapshots_with_other_cuda_devices_are_not_the_same():
    cpu = bytes(torch.get_rng_state().numpy().tobytes())
    state = bytes(16)
    a, b = (cpu, ((0, state),)), (cpu, ((1, state),))
    assert not lm.rng_same(a, b)
    assert lm.rng_consumption((cpu, ((0, state),)), (cpu, ((0, state), (1, state)))) is None
    assert lm.rng_consumption((cpu, ((0, state), (1, state))), (cpu, ((0, state),))) is None


def test_a_failing_final_generator_snapshot_still_ends_the_window():
    torch.manual_seed(0)
    layers = torch.nn.ModuleList([_Lin() for _ in range(2)])
    real = lm.rng_snapshot

    def snapshot(*args, **kwargs):
        # The worker's final snapshot: its window is already cleared.
        if threading.current_thread().name.startswith("unsloth-layer-major") and \
                getattr(lm._TLS, "window", None) is None:
            raise RuntimeError("injected snapshot failure")
        return real(*args, **kwargs)

    def fn(m):
        x = _x(m)
        for layer in layers:
            x = layer(x)
        x.square().sum().backward()

    out = []

    def run():
        try:
            out.append(_window(layers, fn))
        except BaseException as e:
            out.append(e)

    lm.rng_snapshot = snapshot
    try:
        t = threading.Thread(target = run, daemon = True)
        t.start()
        t.join(60)
    finally:
        lm.rng_snapshot = real
    assert not t.is_alive(), "the window hung"
    assert out and (isinstance(out[0], BaseException) or out[0][0] is None)
    assert all(p.grad is None for p in layers.parameters())


# ---------------------------------------------------------------- torch.compile guard
def test_diagnostics_name_only_the_function():
    error = RuntimeError("Detected recompile when torch.compile stance is 'fail_on_recompile'. filename: "
                         "'/home/user/secret/model.py', function name: 'forward', line number: 3\n"
                         "    triggered by the following guard failure(s):\n    - 0/0: L['x'].size()[0] == 7")
    text = lm._first_line(error)
    assert "secret" not in text and "== 7" not in text and "forward" in text


def test_the_callers_force_eager_stance_is_kept():
    set_stance = getattr(getattr(torch, "compiler", None), "set_stance", None)
    if set_stance is None:
        pytest.skip("torch without set_stance")
    import torch._dynamo.eval_frame as eval_frame
    with set_stance("force_eager"):
        with lm._no_compiles():
            assert eval_frame._stance.stance == "force_eager"


def test_torch_without_set_stance_refuses_once_anything_compiled(monkeypatch):
    monkeypatch.delattr(torch.compiler, "set_stance", raising = False)
    monkeypatch.setattr(lm, "compile_epoch", lambda: (("graphs", 3),))
    layers = torch.nn.ModuleList([_Lin() for _ in range(2)])

    def fn(m):
        x = _x(m)
        for layer in layers:
            x = layer(x)
        x.sum().backward()

    results, why = _window(layers, fn)
    assert results is None and "set_stance" in why, why


def test_a_failing_checkpoint_frame_setup_leaves_the_checkpoint_flag(monkeypatch):
    torch.manual_seed(0)
    layers = torch.nn.ModuleList([_Lin(_REENTRANT) for _ in range(2)])

    class Fails:
        def __enter__(self):
            raise RuntimeError("injected frame failure")

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(lm, "_unsloth_frames", lambda *a, **k: Fails())

    def fn(m):
        x = _x(m)
        for layer in layers:
            x = layer(x)
        x.square().sum().backward()

    try:
        _window(layers, fn)
    except RuntimeError:
        pass
    assert all(layer.gradient_checkpointing for layer in layers)
