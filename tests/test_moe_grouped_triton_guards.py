# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Grouped GEMM routing decisions on CPU: tagged tensors simulate an A100, and the Triton launches are stand-ins."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from unsloth_zoo.temporary_patches import moe_grouped_fp16 as MG
from unsloth_zoo.temporary_patches import moe_lora_fold as LF
from unsloth_zoo.temporary_patches import moe_utils as MU

pytestmark = pytest.mark.skipif(
    MU._GROUPED_MM_TRITON_OP is None or MG.triton is None, reason = "needs torch.library.custom_op and triton",
)

_ENV = ("UNSLOTH_MOE_GROUPED_TRITON", "UNSLOTH_DISABLE_MOE_TRITON", "UNSLOTH_MOE_GROUPED_TRITON_MAX_ROWS",
        "UNSLOTH_MOE_LORA_FOLD")
_CUDA0 = torch.device("cuda", 0)
# A100 auto limits: a 4 x [48, 64] stack is "mid" (4096 rows per expert), LoRA rank 16 is "lora" (no limit).
E, K, N, R = 4, 48, 64, 16


class _Pass(TorchFunctionMode):
    def __torch_function__(self, fn, types, args = (), kwargs = None):
        return fn(*args, **(kwargs or {}))


class _PassDispatch(TorchDispatchMode):
    def __torch_dispatch__(self, fn, types, args = (), kwargs = None):
        return fn(*args, **(kwargs or {}))


def _simulate_nvidia(monkeypatch):
    monkeypatch.setattr(MU, "is_rocm_torch", lambda *args: False)
    monkeypatch.setattr(MU, "_TRITON_GROUPED_MM_POLICY", {})


@pytest.fixture
def sim(monkeypatch):
    for key in _ENV:
        monkeypatch.delenv(key, raising = False)
    _simulate_nvidia(monkeypatch)
    monkeypatch.setattr(MU, "_TRITON_GROUPED_MM_CAPABILITY", {0: (8, 0), None: (8, 0)})
    tagged = set()
    real_device = torch.Tensor.device

    def device(tensor):
        return _CUDA0 if id(tensor) in tagged else real_device.__get__(tensor)

    monkeypatch.setattr(torch.Tensor, "device", property(device))
    calls = []

    def raw(inputs, weight, offsets):
        calls.append("triton")
        return torch.empty((inputs.shape[0], weight.shape[-1]), dtype = inputs.dtype)

    def eager(inputs, weight, offsets):
        calls.append("eager")
        return inputs.float().matmul(weight[0].float()).to(inputs.dtype)

    monkeypatch.setattr(MU, "_grouped_mm_triton_impl", raw)
    monkeypatch.setattr(MU, "_grouped_mm_eager", eager)
    monkeypatch.setattr(MG, "triton_grouped_available", lambda device: True)
    monkeypatch.setattr(MU, "_cuda_capturing", lambda device: False)

    def make(*shape, dtype = torch.float16):
        tensor = torch.ones(*shape, dtype = dtype)
        tagged.add(id(tensor))
        return tensor

    return make, calls


def _problem(make, rows_per_expert = 513):
    x = make(E * rows_per_expert, K)
    w = make(E, K, N)
    offsets = make(E, dtype = torch.int32)
    offsets.copy_(torch.arange(1, E + 1, dtype = torch.int32) * rows_per_expert)
    return x, w, offsets


def _route(x, w, offsets):
    return MU._grouped_mm_with_backward_fix(x, w, offsets)


def test_plain_eager_call_takes_triton(sim):
    make, calls = sim
    _route(*_problem(make))
    assert calls == ["triton"]


def test_default_device_context_keeps_triton(sim):
    make, calls = sim
    problem = _problem(make)
    with torch.device("cpu"):
        _route(*problem)
    assert calls == ["triton"]


@pytest.mark.parametrize("mode", [_Pass, _PassDispatch])
def test_operator_modes_keep_the_dispatched_op(sim, mode):
    make, calls = sim
    problem = _problem(make)
    with mode():
        _route(*problem)
    assert calls == ["eager"]


def test_make_fx_records_the_computation(sim):
    from torch.fx.experimental.proxy_tensor import make_fx
    make, calls = sim
    make_fx(_route)(*_problem(make))
    assert calls == ["eager"]


@pytest.mark.skipif(not hasattr(torch.jit, "trace"), reason = "torch 2.16 removed torch.jit.trace")
def test_jit_trace_keeps_the_dispatched_op(sim):
    make, calls = sim
    torch.jit.trace(_route, _problem(make), check_trace = False)
    assert calls == ["eager"]


def test_fold_declines_under_a_dispatch_mode(sim):
    make, _ = sim
    x, w, _ = _problem(make)
    first, second = make(E, K, R), make(E, R, N)
    assert LF.lora_fold_decline_reason(x, first, second, w) is None
    with _PassDispatch():
        assert LF.lora_fold_decline_reason(x, first, second, w) == "traced"


def test_backward_under_a_dispatch_mode_keeps_the_dispatched_op(sim):
    make, calls = sim
    x, w, offsets = _problem(make)
    x.requires_grad_(True)
    out = MU._GroupedMMTriton.apply(x, w, offsets)
    with _PassDispatch():
        out.backward(torch.ones_like(out))
    assert calls == ["triton", "eager"]


@pytest.mark.parametrize("scale, folds, dtype", [
    (2.0, True, torch.float16), (-1.0, True, torch.float16), (-0.5, True, torch.bfloat16),
    (-0.5, False, torch.float16), (2.0 ** -6, False, torch.float16),
    (0.0, False, torch.float16), (0, False, torch.float16), (1e-30, False, torch.float16),
    (1e30, False, torch.float16), (float("inf"), False, torch.float16), (float("nan"), False, torch.float16),
])
def test_fold_scale_gate(sim, monkeypatch, scale, folds, dtype):
    make, _ = sim
    rows = E * 513
    x, w = make(rows, K, dtype = dtype), make(E, K, N, dtype = dtype)
    offsets = make(E, dtype = torch.int32)
    offsets.copy_(torch.arange(1, E + 1, dtype = torch.int32) * 513)
    first, second = make(E, K, R, dtype = dtype), make(E, R, N, dtype = dtype)
    applied = []
    monkeypatch.setattr(LF._GroupedLoraFold, "apply", lambda *args: applied.append(args) or x)
    out = LF.lora_fold_base_mm(x, offsets, lambda: w, False, (first, second, scale), w)
    assert bool(applied) == folds
    assert (out is not None) == folds
    if not folds:
        assert LF.LAST_DECLINE["reason"] == "scaling"


def _compiled_route_count(monkeypatch, dynamic, mark_dynamic):
    from torch._dynamo.testing import CompileCounter
    # CPU tensors under the trace: a None device index reads the simulated A100's policy.
    monkeypatch.setattr(MU, "_TRITON_GROUPED_MM_CAPABILITY", {0: (8, 0)})
    policy = MU._triton_grouped_mm_policy
    monkeypatch.setattr(MU, "_triton_grouped_mm_policy", lambda index, *a: policy(0 if index is None else index, *a))

    def gate(rows):
        return rows + (1 if MU._triton_grouped_mm_rows_ok(rows.device, rows.shape[0], E, K, N) else 0)

    torch._dynamo.reset()
    counter = CompileCounter()
    compiled = torch.compile(gate, backend = counter, fullgraph = True, dynamic = dynamic)
    routes = []
    for rows in (8000, 16000, 16388, 20000, 9000):   # cutoff 4096 * 4 = 16384
        tensor = torch.zeros(rows)
        if mark_dynamic:
            torch._dynamo.mark_dynamic(tensor, 0)
        routes.append(int(compiled(tensor)[0]))
    torch._dynamo.reset()
    return counter.frame_count, routes


@pytest.mark.parametrize("dynamic, mark_dynamic", [(True, False), (None, True)])
def test_traced_gate_has_no_row_guard(monkeypatch, dynamic, mark_dynamic):
    for key in _ENV:
        monkeypatch.delenv(key, raising = False)
    _simulate_nvidia(monkeypatch)
    frames, routes = _compiled_route_count(monkeypatch, dynamic, mark_dynamic)
    assert frames == 1, (frames, routes)
    assert routes == [1] * 5   # the Triton op throughout; its body applies the cutoff


def test_symbolic_rows_add_no_guard_outside_dynamo(monkeypatch):
    # SymInt rows under make_fx / AOT (is_compiling() can be False): no guard there either, or gfx1151 compiles a second graph.
    from torch.fx.experimental.proxy_tensor import make_fx
    for key in _ENV:
        monkeypatch.delenv(key, raising = False)
    _simulate_nvidia(monkeypatch)
    monkeypatch.setattr(MU, "_TRITON_GROUPED_MM_CAPABILITY", {0: (8, 0)})

    def gate(rows):
        return rows + (1 if MU._triton_grouped_mm_rows_ok(_CUDA0, rows.shape[0], E, K, N) else 0)

    traced = make_fx(gate, tracing_mode = "symbolic")(torch.zeros(8000))
    guards = [str(guard.expr) for guard in traced.shape_env.guards]
    assert not any("16384" in guard for guard in guards), guards


def test_traced_gate_follows_the_class(monkeypatch):
    for key in _ENV:
        monkeypatch.delenv(key, raising = False)
    _simulate_nvidia(monkeypatch)
    monkeypatch.setattr(MU, "_TRITON_GROUPED_MM_CAPABILITY", {0: (8, 0), 1: (7, 5)})
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert MU._triton_grouped_mm_rows_ok(_CUDA0, 10 ** 9, E, K, N) is True
    assert MU._triton_grouped_mm_rows_ok(torch.device("cuda", 1), 1, E, K, N) is False
    assert MU._triton_grouped_mm_rows_ok(torch.device("cuda", 1), 10 ** 9, E, K, R) is True


@pytest.mark.parametrize("rows_per_expert, route", [(4096, "triton"), (4097, "eager")])
def test_triton_op_body_applies_the_row_cutoff(sim, rows_per_expert, route):
    make, calls = sim
    torch.ops.unsloth_zoo.grouped_mm_triton(*_problem(make, rows_per_expert))
    assert calls == [route]


def test_op_body_leaves_a_class_off_call_to_the_twin(sim, monkeypatch):
    # sm75 keeps "mid" off, so the traced gate never picks the op; a direct call must match the eager twin (no row check).
    make, calls = sim
    monkeypatch.setattr(MU, "_TRITON_GROUPED_MM_CAPABILITY", {0: (7, 5), None: (7, 5)})
    torch.ops.unsloth_zoo.grouped_mm_triton(*_problem(make, 4097))
    assert calls == ["triton"]


@pytest.mark.parametrize("rows_per_expert, route", [(4096, "triton"), (4097, "eager")])
def test_slice_op_body_applies_the_row_cutoff(sim, monkeypatch, rows_per_expert, route):
    make, calls = sim
    monkeypatch.setattr(MU, "_grouped_mm_eager_all_rows", lambda *a: calls.append("eager"))
    monkeypatch.setattr(MG, "generic_grouped_mm", lambda *a, **k: calls.append("triton"))
    x, w, offsets = _problem(make, 1)
    MU._grouped_mm_slice_triton_impl(x, w, offsets, rows_per_expert * E, E)
    assert calls == [route]


@pytest.mark.parametrize("rows_per_expert, route", [(4096, ["fold"]), (4097, ["eager", "triton"])])
def test_fold_op_body_applies_the_row_cutoff(sim, monkeypatch, rows_per_expert, route):
    make, calls = sim
    monkeypatch.setattr(MG, "generic_grouped_mm_lora", lambda *a, **k: calls.append("fold"))
    x, w, offsets = _problem(make, rows_per_expert)
    LF._fold_mm_impl(x, w, offsets, make(x.shape[0], R), make(E, R, N), 2.0)
    assert calls == route


@pytest.mark.parametrize("op", ["fold", "grouped", "wgrad"])
def test_op_bodies_keep_the_kernel_inside_a_cuda_graph_capture(sim, monkeypatch, op):
    make, calls = sim
    monkeypatch.setattr(MU, "_cuda_capturing", lambda device: True)
    monkeypatch.setattr(MG, "generic_grouped_mm_lora", lambda *a, **k: calls.append("triton"))
    monkeypatch.setattr(MU, "_grouped_mm_triton_wgrad_impl", lambda *a: calls.append("triton") or torch.zeros(E, K, N))
    monkeypatch.setattr(MU, "_grouped_mm_fp16_wgrad_eager", lambda *a: calls.append("eager") or torch.zeros(E, K, N))
    x, w, offsets = _problem(make, 4097)
    if op == "fold":
        LF._fold_mm_impl(x, w, offsets, make(x.shape[0], R), make(E, R, N), 2.0)
    elif op == "grouped":
        torch.ops.unsloth_zoo.grouped_mm_triton(x, w, offsets)
    else:
        torch.ops.unsloth_zoo.grouped_mm_triton_wgrad(x, make(x.shape[0], N), offsets)
    assert calls == ["triton"]


@pytest.fixture
def no_native(sim, monkeypatch):
    make, calls = sim
    monkeypatch.setattr(MU, "_grouped_mm_eager", _REAL_GROUPED_MM_EAGER)
    monkeypatch.setattr(MU, "_grouped_mm_supported_on", lambda device: False)

    def raw(inputs, weight, offsets):
        calls.append("triton")
        return _reference(inputs, weight, offsets)

    monkeypatch.setattr(MU, "_grouped_mm_triton_impl", raw)
    return make, calls


_REAL_GROUPED_MM_EAGER = MU._grouped_mm_eager


def _reference(inputs, weight, offsets):
    out = torch.zeros(inputs.shape[0], weight.shape[-1], dtype = inputs.dtype)
    start = 0
    for e, end in enumerate(offsets.tolist()):
        out[start:end] = (inputs[start:end].float() @ weight[e].float()).to(inputs.dtype)
        start = end
    return out


def _small(make, rows = 6, ends = (2, 4), D = 16, seed = 0):
    gen = torch.Generator().manual_seed(seed)
    x = make(rows, D)
    x.copy_(torch.randint(-2, 3, (rows, D), generator = gen))
    w = make(len(ends), D, D)
    w.copy_(torch.randint(-2, 3, w.shape, generator = gen))
    offsets = make(len(ends), dtype = torch.int32)
    offsets.copy_(torch.tensor(ends, dtype = torch.int32))
    return x, w, offsets


def test_fold_op_body_above_the_cutoff_reads_offsets_once_and_keeps_every_row(no_native, monkeypatch):
    make, calls = no_native
    x, w, offsets = _problem(make, 4097)
    offsets[-1] -= 3
    lora_in, lora_w = make(x.shape[0], R), make(E, R, N)
    before = MU.grouped_mm_sync_calls()["loop"]
    out = LF._fold_mm_impl(x, w, offsets, lora_in, lora_w, 2.0)
    assert MU.grouped_mm_sync_calls()["loop"] - before == 1
    assert calls == ["triton"]
    assert out.shape == (x.shape[0], N)
    expect = _reference(x, w, offsets).float() + 2.0 * _reference(lora_in, lora_w, offsets).float()
    torch.testing.assert_close(out.float(), expect.to(out.dtype).float())


@pytest.mark.parametrize("grad", [False, True])
def test_make_fx_replays_new_offsets_without_grouped_mm(no_native, grad):
    from torch.fx.experimental.proxy_tensor import make_fx
    make, _ = no_native
    x, w, offsets = _small(make)

    def fn(x, w, offsets):
        if grad:
            x = x.detach().requires_grad_(True)
        return _route(x, w, offsets)

    with torch.enable_grad() if grad else torch.no_grad():
        gm = make_fx(fn)(x, w, offsets)
    rerouted = torch.tensor([1, 4], dtype = torch.int32)
    with torch.no_grad():
        torch.testing.assert_close(gm(x, w, rerouted), _reference(x, w, rerouted))
        torch.testing.assert_close(gm(x, w, offsets), _reference(x, w, offsets))


@pytest.mark.skipif(not hasattr(torch.jit, "trace"), reason = "torch 2.16 removed torch.jit.trace")
def test_jit_trace_replays_new_offsets_without_grouped_mm(no_native):
    make, _ = no_native
    x, w, offsets = _small(make)
    with torch.no_grad():
        traced = torch.jit.trace(_route, (x, w, offsets), check_trace = False)
        rerouted = torch.tensor([1, 4], dtype = torch.int32)
        torch.testing.assert_close(traced(x, w, rerouted), _reference(x, w, rerouted))


def test_make_fx_wgrad_replays_new_offsets_without_grouped_mm(no_native):
    from torch.fx.experimental.proxy_tensor import make_fx
    x, g = torch.randn(6, 5), torch.randn(6, 3)
    offsets = torch.tensor([2, 4], dtype = torch.int32)
    gm = make_fx(MU._grouped_mm_fp16_wgrad_eager)(x, g, offsets)
    rerouted = torch.tensor([1, 4], dtype = torch.int32)
    out = gm(x, g, rerouted)
    torch.testing.assert_close(out[0], x[:1].T @ g[:1])
    torch.testing.assert_close(out[1], x[1:4].T @ g[1:4])


def test_backward_under_a_dispatch_mode_keeps_every_row_without_grouped_mm(no_native):
    make, _ = no_native
    x, w, offsets = _small(make)
    x.requires_grad_(True)
    out = MU._GroupedMMTriton.apply(x, w, offsets)
    with _PassDispatch():
        out.backward(torch.ones_like(out))
    assert x.grad.shape == x.shape
    assert (x.grad[4:] == 0).all()


@pytest.mark.parametrize("rows_per_expert, route", [(4096, "triton"), (4097, "eager")])
def test_wgrad_op_body_applies_the_row_cutoff(sim, monkeypatch, rows_per_expert, route):
    make, calls = sim
    monkeypatch.setattr(MU, "_grouped_mm_triton_wgrad_impl", lambda *a: calls.append("triton") or torch.zeros(E, K, N))
    monkeypatch.setattr(MU, "_grouped_mm_fp16_wgrad_eager", lambda *a: calls.append("eager") or torch.zeros(E, K, N))
    x, _, offsets = _problem(make, rows_per_expert)
    torch.ops.unsloth_zoo.grouped_mm_triton_wgrad(x, make(x.shape[0], N), offsets)
    assert calls == [route]


@pytest.mark.parametrize("capability, pad", [((7, 5), True), ((8, 0), False)])
def test_traced_rank_pad_covers_the_run_time_fallback(sim, monkeypatch, capability, pad):
    # Traced, a GEMM under a finite row limit may fall back to torch._grouped_mm inside the op: rank 4 needs the pad.
    make, _ = sim
    monkeypatch.setattr(MU, "_TRITON_GROUPED_MM_CAPABILITY", {0: capability})
    monkeypatch.setattr(MU, "_triton_grouped_self_check_passed", lambda *a: True)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    x, _, _ = _problem(make, 8)
    assert MU._lora_rank_pad_needed(x, make(E, K, 4), make(E, 4, N)) is pad


def _fp16_mm(a, b):
    return (a.float() @ b.float()).to(a.dtype)


@pytest.mark.parametrize("s, x00, b00, dy", [
    (0.5, 1.0, 2.0, 40000.0),        # unscaled dY @ B^T = 80000 overflowed; separated (s dY) @ B^T = 40000
    (2.0, 1.0, 40000.0, 2.0 ** -10),  # s * B = 80000 would overflow; separated s dY = 2^-9 is finite
    (0.5, 2.0, 0.0, 40000.0),        # dB: unscaled T^T dY = 80000 overflowed; separated T^T (s dY) = 40000
])
def test_fold_backward_overflows_only_where_the_separated_path_does(monkeypatch, s, x00, b00, dy):
    monkeypatch.setattr(LF, "_fold_mm", lambda i, w, o, li, lw, sc: (i.float() @ w[0].float() + sc * (li.float() @ lw[0].float())).to(i.dtype))
    monkeypatch.setattr(LF, "_rank_mm", lambda a, b, offsets: _fp16_mm(a, b[0]))
    monkeypatch.setattr(LF, "_wgrad", lambda a, b, offsets: _fp16_mm(a.T, b)[None])
    D, r = 16, 16
    x0 = torch.zeros(2, D, dtype = torch.float16)
    x0[0, 0] = x00
    w = torch.zeros(1, D, D, dtype = torch.float16)
    a0 = torch.eye(D, r, dtype = torch.float16)[None]
    b0 = torch.zeros(1, r, D, dtype = torch.float16)
    b0[0, 0, 0] = b00
    g = torch.zeros(2, D, dtype = torch.float16)
    g[0, 0] = dy

    x, a, b = (t.clone().requires_grad_(True) for t in (x0, a0, b0))
    LF._GroupedLoraFold.apply(x, a, b, torch.tensor([2], dtype = torch.int32), s, lambda: w, False, None).backward(g)
    xs, as_, bs = (t.clone().requires_grad_(True) for t in (x0, a0, b0))
    (_fp16_mm(xs, w[0]) + _fp16_mm(_fp16_mm(xs, as_[0]), bs[0]) * s).backward(g)
    for fold, ref in ((x.grad, xs.grad), (a.grad, as_.grad), (b.grad, bs.grad)):
        assert torch.isfinite(ref).all()
        assert torch.isfinite(fold).all()
        torch.testing.assert_close(fold.float(), ref.float().reshape(fold.shape), rtol = 1e-3, atol = 0)


def _wgrad_with(monkeypatch, exc):
    def failing(*args, **kwargs):
        raise exc

    monkeypatch.setattr(MU, "_grouped_mm_supported_on", lambda device: True)
    monkeypatch.setattr(torch, "_grouped_mm", failing, raising = False)
    x, g = torch.randn(8, 4), torch.randn(8, 3)
    offsets = torch.tensor([3, 8], dtype = torch.int32)
    return MU._grouped_mm_fp16_wgrad_eager(x, g, offsets), x, g


def test_wgrad_fallback_reraises_oom(monkeypatch):
    with pytest.raises(torch.OutOfMemoryError):
        _wgrad_with(monkeypatch, torch.OutOfMemoryError("CUDA out of memory"))


def test_wgrad_fallback_still_loops_on_a_refusal(monkeypatch):
    dw, x, g = _wgrad_with(monkeypatch, RuntimeError("strides should be multiple of 16 bytes"))
    assert torch.allclose(dw[0], x[:3].T @ g[:3]) and torch.allclose(dw[1], x[3:].T @ g[3:])


# Runs the real kernel in Triton's CPU interpreter (bf16 dots are not emulated there).

_INTERPRETER = r"""
import sys, torch
sys.path.insert(0, sys.argv[1])
from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
assert mg.__file__.startswith(sys.argv[1]), mg.__file__
for activation, adapter, scale in ((40000.0, 2.0 ** -10, 2.0), (2.0 ** -10, 40000.0, 2.0), (2.0 ** -7, 0.125, 2.0 ** 20)):
    x = torch.zeros(4, 16, dtype = torch.float16); x[:, 0] = 1
    w = torch.zeros(2, 16, 16, dtype = torch.float16); w[:, 0, :] = 1
    t = torch.zeros(4, 16, dtype = torch.float16); t[:, 0] = activation
    b = torch.zeros(2, 16, 16, dtype = torch.float16); b[:, 0, :] = adapter
    offsets = torch.tensor([2, 4], dtype = torch.int32)
    fold = mg.generic_grouped_mm_lora(x, w, offsets, t, b, scale)
    kept = torch.ones_like(fold)
    acc = mg.generic_lora_accumulate_(torch.empty_like(fold), t, b, offsets, scale, base = kept)
    print(repr((fold.float().unique().tolist(), acc.float().unique().tolist())))
"""

_INTERPRETER_PROBE = r"""
import torch, triton, triton.language as tl
@triton.jit
def _add(X, Y, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.store(Y + offs, tl.load(X + offs, mask = offs < n) + 1.0, mask = offs < n)
x = torch.zeros(8, dtype = torch.float16); y = torch.empty_like(x)
_add[(1,)](x, y, 8, BLOCK = 8)
assert y.float().tolist() == [1.0] * 8
"""


def test_fold_kernel_keeps_the_scaled_rank_product_in_fp32():
    root = str(Path(MU.__file__).resolve().parents[2])
    if torch.cuda.is_available() and MG.triton_grouped_available(torch.device("cuda")):
        env = {**os.environ, "UNSLOTH_IS_PRESENT": "1"}
        script = _INTERPRETER.replace("dtype = torch.float16)", "dtype = torch.float16, device = 'cuda')") \
            .replace("dtype = torch.int32)", "dtype = torch.int32, device = 'cuda')")
    else:
        env = {**os.environ, "TRITON_INTERPRET": "1", "UNSLOTH_IS_PRESENT": "1", "CUDA_VISIBLE_DEVICES": ""}
        script = _INTERPRETER
        probe = subprocess.run([sys.executable, "-c", _INTERPRETER_PROBE], env = env, capture_output = True,
                               text = True, timeout = 600)
        if probe.returncode != 0:
            pytest.skip("this Triton's CPU interpreter cannot run a kernel: " + probe.stderr.strip().splitlines()[-1])
    result = subprocess.run([sys.executable, "-c", script, root], env = env, capture_output = True,
                            text = True, timeout = 600)
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().splitlines()[-3:] == [
        "([79.125], [79.125])", "([79.125], [79.125])", "([1025.0], [1025.0])",
    ]


@pytest.mark.parametrize("scale", [0.0, 0, 1e-30, float("inf"), float("nan")])
def test_gpt_oss_grouped_qlora_fold_scale_gate(scale):
    # The gpt-oss 4-bit grouped QLoRA path builds its own fold operands: the same scale gate applies before any work.
    from unsloth_zoo.temporary_patches import gpt_oss_grouped_qlora as GQ
    before = dict(GQ.FOLD_STATS)
    assert GQ._folded(None, None, None, (None, scale), None, False, None) is None
    assert GQ.FOLD_STATS == before


def test_gpt_oss_fp16_grouped_qlora_never_folds():
    from unsloth_zoo.temporary_patches import gpt_oss_grouped_qlora as GQ
    names = GQ._grouped_qlora_forward_fp16.__code__.co_names
    assert "_lora_add_fp16" in names and "_folded" not in names and "lora_fold_base_mm" not in names
    assert "_grouped_qlora_forward_fp16" in GQ.grouped_qlora_forward.__wrapped__.__code__.co_names \
        if hasattr(GQ.grouped_qlora_forward, "__wrapped__") else True


@pytest.mark.parametrize("scale, dtype", [(0.5, torch.float16), (-0.25, torch.float16)])
def test_gpt_oss_grouped_qlora_fold_helper_keeps_fp16_subunit_scale_separated(scale, dtype):
    from unsloth_zoo.temporary_patches import gpt_oss_grouped_qlora as GQ
    before = dict(GQ.FOLD_STATS)
    assert GQ._folded(None, None, None, (None, scale), None, False, dtype) is None
    assert GQ.FOLD_STATS == before


@pytest.mark.parametrize("base_tail", ["loop_zeros", "unwritten"])
def test_fold_op_body_above_the_cutoff_zeroes_rows_the_rank_kernel_left_unwritten(no_native, monkeypatch, base_tail):
    make, calls = no_native
    if base_tail == "unwritten":
        def native_like(inputs, weight, offsets):
            out = _reference(inputs, weight, offsets)
            out[int(offsets[-1]):] = float("nan")
            return out

        monkeypatch.setattr(MU, "_grouped_mm_eager", native_like)

    def unwritten_tail(inputs, weight, offsets):
        calls.append("triton")
        out = _reference(inputs, weight, offsets)
        out[int(offsets[-1]):] = 123
        return out

    monkeypatch.setattr(MU, "_grouped_mm_triton_impl", unwritten_tail)
    x, w, offsets = _problem(make, 4097)
    offsets[-1] -= 3
    lora_in, lora_w = make(x.shape[0], R), make(E, R, N)
    out = LF._fold_mm_impl(x, w, offsets, lora_in, lora_w, 2.0)
    assert calls == ["triton"]
    assert (out[int(offsets[-1]):] == 0).all()


def _nonfinite_problem():
    x = torch.ones(4, 3, dtype = torch.float64)
    w = torch.ones(2, 3, 2, dtype = torch.float64)
    w[1, 0, 0] = float("inf")
    return x, w, torch.tensor([2, 4], dtype = torch.int32)


def test_traced_grouped_mm_keeps_another_experts_nonfinite_weight_out_of_the_gradients():
    x, w, offsets = _nonfinite_problem()
    x.requires_grad_(True)
    w.requires_grad_(True)
    out = MU._grouped_mm_traced(x, w, offsets)
    g = torch.ones_like(out)
    g[2:] = 0
    out.backward(g)
    assert torch.isfinite(w.grad[0]).all() and torch.isfinite(x.grad[:2]).all()
    torch.testing.assert_close(w.grad[0], x[:2].detach().T @ g[:2])


def test_traced_wgrad_keeps_another_experts_nonfinite_grad_out():
    x = torch.ones(5, 2)
    g = torch.ones(5, 3)
    g[3:] = float("inf")
    offsets = torch.tensor([3, 3, 5], dtype = torch.int32)
    dw = MU._grouped_wgrad_traced(x, g, offsets)
    torch.testing.assert_close(dw[0], x[:3].T @ g[:3])
    assert (dw[1] == 0).all()


def test_traced_wgrad_keeps_the_eager_loops_dtype_under_autocast():
    x, g = torch.randn(4, 2), torch.randn(4, 3)
    offsets = torch.tensor([2, 4], dtype = torch.int32)
    with torch.autocast("cpu", dtype = torch.bfloat16):
        assert MU._grouped_wgrad_traced(x, g, offsets).dtype == torch.float32


def test_captured_wgrad_keeps_the_kernel_past_its_own_dw_limit(sim, monkeypatch):
    make, calls = sim
    monkeypatch.setattr(MU, "_cuda_capturing", lambda device: True)
    monkeypatch.setattr(MG, "generic_grouped_wgrad", lambda *a: calls.append("triton") or torch.zeros(E, K, N))
    monkeypatch.setattr(MU, "_grouped_mm_fp16_wgrad_eager", lambda *a: calls.append("eager") or torch.zeros(E, K, N))
    x, _, offsets = _problem(make, 200)
    torch.ops.unsloth_zoo.grouped_mm_triton_wgrad(x, make(x.shape[0], N), offsets)
    assert calls == ["triton"]


@pytest.mark.parametrize("strict", [False, True])
def test_grad_enabled_export_replays_new_offsets_without_grouped_mm(monkeypatch, strict):
    if not hasattr(torch, "export") or not hasattr(torch.compiler, "is_exporting"):
        pytest.skip(reason = "torch without torch.export or its export check: the fallback keeps its compile route")
    monkeypatch.setattr(MU, "_grouped_mm_supported_on", lambda device: False)
    gen = torch.Generator().manual_seed(0)

    class Experts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randint(-2, 3, (2, 8, 4), generator = gen).float())

        def forward(self, x, offsets):
            return MU._grouped_mm_with_backward_fix(x, self.weight, offsets)

    x = torch.randint(-2, 3, (6, 8), generator = gen).float()
    module = Experts()
    exported = torch.export.export(module, (x, torch.tensor([2, 4], dtype = torch.int32)), strict = strict)
    rerouted = torch.tensor([1, 4], dtype = torch.int32)
    with torch.no_grad():
        torch.testing.assert_close(exported.module()(x, rerouted), _reference(x, module.weight.detach(), rerouted))


def test_compiled_grad_call_ignores_a_folded_is_exporting(monkeypatch):
    monkeypatch.setattr(torch.compiler, "is_exporting", lambda: True)
    monkeypatch.setattr(MU, "_IS_EXPORTING", lambda: True, raising = False)
    monkeypatch.setattr(torch.compiler, "_is_exporting_flag", False, raising = False)
    assert MU._offsets_traced_here() is False


@pytest.mark.parametrize("exporting", [False, True])
def test_export_check_without_the_flag_asks_is_exporting(monkeypatch, exporting):
    monkeypatch.delattr(torch.compiler, "_is_exporting_flag", raising = False)
    monkeypatch.setattr(torch.compiler, "is_exporting", lambda: exporting, raising = False)
    assert MU._exporting() is exporting


def test_compiled_grad_call_keeps_its_route(monkeypatch):
    monkeypatch.setattr(MU, "_grouped_mm_supported_on", lambda device: False)
    seen = []
    real = MU._grouped_mm_traced
    monkeypatch.setattr(MU, "_grouped_mm_traced", lambda *a: seen.append(1) or real(*a))
    gen = torch.Generator().manual_seed(0)
    x = torch.randint(-2, 3, (6, 8), generator = gen).float()
    w = torch.randint(-2, 3, (2, 8, 4), generator = gen).float().requires_grad_()
    offsets = torch.tensor([2, 6], dtype = torch.int32)
    torch._dynamo.reset()
    out = torch.compile(MU._grouped_mm_with_backward_fix, backend = "eager")(x, w, offsets)
    torch.testing.assert_close(out, _reference(x, w.detach(), offsets))
    assert seen == []


# H100: torch's own kernel for the base alone, one GEMM for base + LoRA.
_H100 = [  # experts, K, N, rows per expert, fold, input gradient in one GEMM
    (128, 2048, 1536, 16, True, True), (128, 2048, 1536, 4096, True, True),
    (32, 2880, 5760, 64, True, True), (32, 2880, 5760, 65, True, False), (32, 2880, 5760, 257, False, False),
    (8, 4096, 28672, 32, True, True), (8, 4096, 28672, 256, True, False), (8, 4096, 28672, 257, False, False),
]


@pytest.mark.parametrize("compiling", [False, True])   # the same route where the length is known at trace time
@pytest.mark.parametrize("experts, k, n, rows, fold, dx", _H100)
def test_h100_folds_the_lora_and_keeps_torch_for_the_base(sim, monkeypatch, experts, k, n, rows, fold, dx, compiling):
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: compiling)
    monkeypatch.setattr(MU, "_TRITON_GROUPED_MM_CAPABILITY", {0: (9, 0), 1: (8, 0), None: (9, 0)})
    monkeypatch.delenv("UNSLOTH_LORA_FIRST_PEFT", raising = False)
    M = rows * experts
    assert not MU._triton_grouped_mm_rows_ok(_CUDA0, M, experts, k, n)
    for at_run in (False, True):
        assert MU._triton_lora_fold_rows_ok(_CUDA0, M, experts, k, n, at_run = at_run) is fold
        assert MU._triton_lora_fold_rows_ok(_CUDA0, M, experts, n, k, "dx", at_run = at_run) is dx
    # Without the fold all products are torch's, also the LoRA's.
    for size in ((k, 16), (16, n)):
        assert MU._triton_grouped_mm_rows_ok(_CUDA0, M, experts, *size) is fold
    # Another card: the limits of its base GEMM, for both parts.
    a100 = torch.device("cuda", 1)
    base = MU._triton_grouped_mm_rows_ok(a100, M, experts, k, n)
    assert MU._triton_lora_fold_limit(1, "dx", n, k, experts) is None
    assert MU._triton_lora_fold_rows_ok(a100, M, experts, k, n) is MU._triton_lora_fold_rows_ok(a100, M, experts, n, k, "dx") is base
    monkeypatch.setenv("UNSLOTH_LORA_FIRST_PEFT", "0")
    assert not MU._triton_lora_fold_rows_ok(_CUDA0, M, experts, k, n)
    assert MU._triton_lora_fold_rows_ok(a100, M, experts, k, n) is base


@pytest.mark.parametrize("rank", [16, 32])
def test_h100_lora_products_have_a_limit_only_with_few_experts(sim, monkeypatch, rank):
    monkeypatch.setattr(MU, "_TRITON_GROUPED_MM_CAPABILITY", {0: (9, 0), 1: (8, 0), None: (9, 0)})
    ok = lambda d, experts, rows: MU._triton_grouped_mm_rows_ok(torch.device("cuda", d), rows, experts, rank, 2048)
    rows = 8 * 256 * 16 // rank
    assert ok(0, 8, rows) and not ok(0, 8, rows + 1)
    assert ok(0, 128, 128 * 4096) and ok(1, 8, 8 * 4096)
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "1")
    assert ok(0, 8, 8 * 4096)


def test_a_few_decoded_experts_count_as_the_whole_layer(sim, monkeypatch):
    monkeypatch.setattr(MU, "_TRITON_GROUPED_MM_CAPABILITY", {0: (9, 0), None: (9, 0)})
    monkeypatch.delenv("UNSLOTH_LORA_FIRST_PEFT", raising = False)
    assert MU._triton_lora_fold_rows_ok(_CUDA0, 512 * 16, 16, 1536, 2048, "dx", experts = 128)
    assert not MU._triton_lora_fold_rows_ok(_CUDA0, 512 * 16, 16, 1536, 2048, "dx")


@pytest.mark.parametrize("rows, route", [(64, ["fold"]), (65, ["eager", "triton"])])
@pytest.mark.parametrize("compiled", [False, True])
def test_h100_input_gradient_takes_two_products_above_its_limit(sim, monkeypatch, rows, route, compiled):
    make, calls = sim
    monkeypatch.setattr(MU, "_TRITON_GROUPED_MM_CAPABILITY", {0: (9, 0), None: (9, 0)})
    monkeypatch.delenv("UNSLOTH_LORA_FIRST_PEFT", raising = False)
    monkeypatch.setattr(MG, "generic_grouped_mm_lora", lambda *a, **k: calls.append("fold"))
    monkeypatch.setattr(MU, "_grouped_mm_eager", lambda x, w, o: calls.append("eager") or torch.zeros(x.shape[0], w.shape[-1], dtype = x.dtype))
    monkeypatch.setattr(MU, "_grouped_mm_triton_op_impl", lambda x, w, o: calls.append("triton") or torch.zeros(x.shape[0], w.shape[-1], dtype = x.dtype))
    x, w, offsets = _problem(make, rows)
    if compiled:   # what the traced op runs
        assert LF._DX_OP is not None
        LF._fold_mm_impl(x, w, offsets, make(x.shape[0], R), make(E, R, N), 2.0, "dx", E)
    else:
        LF._dx_mm(x, w, offsets, make(x.shape[0], R), make(E, R, N), 2.0)
    assert calls == route


def test_input_gradient_with_two_products_is_the_folded_one(monkeypatch):
    # The whole backward on the CPU, once per route.
    g = torch.Generator().manual_seed(0)
    x = torch.randn(40, K, generator = g).bfloat16()
    w, a, b = (torch.randn(*s, generator = g).bfloat16() * 0.1 for s in ((E, K, N), (E, K, R), (E, R, N)))
    offsets, got = torch.tensor([10, 10, 32, 40], dtype = torch.int32), {}

    def mm(i, m, o):
        ends = [0, *o.tolist()]
        return torch.cat([i[lo:hi].float() @ m[e].float() for e, (lo, hi) in enumerate(zip(ends, ends[1:]))])

    monkeypatch.setattr(LF, "_fold_mm", lambda i, m, o, li, lw, s: (mm(i, m, o) + s * mm(li, lw, o)).to(i.dtype))
    monkeypatch.setattr(LF, "_rank_mm", lambda i, m, o: mm(i, m, o).to(i.dtype))
    monkeypatch.setattr(LF, "_wgrad", lambda i, d, o: torch.zeros(E, i.shape[1], d.shape[1], dtype = i.dtype))
    for name, limit in (("one", None), ("two", 0)):
        monkeypatch.setattr(MU, "_triton_lora_fold_limit", lambda index, part, *shape, _l = limit: _l)
        leaves = [t.clone().requires_grad_(True) for t in (x, a, b)]
        LF._GroupedLoraFold.apply(*leaves, offsets, 0.5, lambda: w, False, None).backward(torch.ones(40, N).bfloat16())
        got[name] = leaves[0].grad.float()
    torch.testing.assert_close(got["two"], got["one"], rtol = 2e-2, atol = 2e-2)


_SIZES = [(128, 2048, 1536), (128, 768, 2048), (256, 2048, 1024), (128, 2816, 2048), (8, 4096, 28672), (32, 2880, 5760)]


@pytest.mark.parametrize("rocm, card", [(False, c) for c in ((7, 5), (8, 0), (8, 6), (8, 9), (12, 0))]
                         + [(True, (11, 5)), (True, (12, 0))])
def test_the_product_that_starts_from_the_lora_keeps_the_kernel_of_the_base(sim, monkeypatch, rocm, card):
    """A size that a card's limits leave to the loop over experts must not reach Triton because it has a LoRA."""
    monkeypatch.setattr(MU, "is_rocm_torch", lambda *args: rocm)
    monkeypatch.setattr(MU, "_TRITON_GROUPED_MM_CAPABILITY", {0: card, None: card})
    monkeypatch.setattr(sys, "platform", "linux")
    for experts, k, n in _SIZES:
        weight = SimpleNamespace(shape = (experts, k, n), transpose = lambda a, b: torch.empty(1))   # K-major
        for rows in (1, 32, 64, 65, 512, 2048, 4097):
            inputs = SimpleNamespace(shape = (rows * experts, k), device = _CUDA0)
            assert MU._triton_takes_addend(inputs, weight) is MU._triton_grouped_mm_rows_ok(_CUDA0, rows * experts, experts, k, n)


@pytest.mark.parametrize("fold", [True, False])
@pytest.mark.parametrize("card", [(8, 0), (8, 6), (8, 9), (12, 0)])
def test_every_layer_of_a_chain_takes_the_kernel(sim, monkeypatch, card, fold):
    """Forward and backward of four MoE layers: base and LoRA of each projection go into one Triton product."""
    monkeypatch.setattr(torch.Tensor, "device", property(lambda tensor: _CUDA0))
    monkeypatch.setattr(MU, "_TRITON_GROUPED_MM_CAPABILITY", {0: card, None: card})
    monkeypatch.setattr(MU, "_TORCH_GROUPED_MM_SUPPORTED", True)
    monkeypatch.setenv("UNSLOTH_MOE_LORA_FOLD", "1" if fold else "0")
    monkeypatch.delenv("UNSLOTH_LORA_FIRST_PEFT", raising = False)
    calls = []

    def mm(x, w, offsets):
        ends = [0, *offsets.tolist()]
        return torch.cat([x[lo:hi].float() @ w[e].float() for e, (lo, hi) in enumerate(zip(ends, ends[1:]))])

    def folded(x, w, offsets, lora_in, lora_w, scale):
        calls.append("joined")
        return (mm(x, w, offsets) + scale * mm(lora_in, lora_w, offsets)).to(x.dtype)

    def addmm(x, w, offsets, addend, in_place = False):
        calls.append("joined")
        return addend.copy_(addend.float() + mm(x, w, offsets)) if in_place else (addend.float() + mm(x, w, offsets)).to(x.dtype)

    monkeypatch.setattr(MG, "generic_grouped_mm_lora", folded)
    monkeypatch.setattr(MG, "generic_grouped_addmm", addmm)
    monkeypatch.setattr(MU, "_grouped_mm_triton_impl", lambda x, w, o: mm(x, w, o).to(x.dtype))
    monkeypatch.setattr(MU, "_grouped_mm_triton_wgrad_impl", lambda x, g, o: torch.zeros(o.shape[0], x.shape[1], g.shape[1], dtype = x.dtype))

    offsets = torch.arange(1, E + 1, dtype = torch.int32) * 8
    x = torch.randn(8 * E, K).bfloat16().requires_grad_(True)
    y = x
    for _ in range(4):
        for k, n in ((K, N), (N, K)):
            w = torch.randn(E, k, n).bfloat16() * k ** -0.5
            lora = [torch.randn(E, *size).mul(0.1).requires_grad_(True) for size in ((k, R), (R, n))]
            y, left = MU._moe_base_and_lora(y, offsets, lambda experts = None, w = w: w, True, None, (*lora, 0.5), w, None, "gate_up")
            assert left is None
    assert calls == ["joined"] * 8
    y.float().square().mean().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    assert len(calls) == (16 if fold else 8)   # the input gradient of the fold is one product too
