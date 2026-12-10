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

"""Grouped GEMM routing guards, CPU only: tensors are tagged as cuda:0 on a simulated A100 and the Triton launches
are stand-ins, so only the dispatch decisions run. Raw launches under traces and dispatch modes, zero / extreme LoRA
scales, the row cutoff under torch.compile, and an OOM in the dense dW fallback."""
import os
import subprocess
import sys
from pathlib import Path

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
    # The policy tables differ on ROCm: these tests simulate the NVIDIA table on any host.
    monkeypatch.setattr(MU, "is_rocm_torch", lambda *args: False)
    monkeypatch.setattr(MU, "_TRITON_GROUPED_MM_POLICY", {})


@pytest.fixture
def sim(monkeypatch):
    """Tagged tensors report cuda:0 (sm80); raw Triton launches and torch._grouped_mm are recorded stand-ins."""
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


# Finding: newly eligible GEMMs entered the raw Triton launch under traces and dispatch modes.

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
    # A mode entered for backward only (make_fx of the backward, a dispatch-mode observer) must see ATen ops too.
    make, calls = sim
    x, w, offsets = _problem(make)
    x.requires_grad_(True)
    out = MU._GroupedMMTriton.apply(x, w, offsets)
    with _PassDispatch():
        out.backward(torch.ones_like(out))
    assert calls == ["triton", "eager"]


# Finding: a zero-scale adapter entered the fold. Extreme or non-finite scales decline too: the kernel divides its
# accumulator by the scale around the rank dot.

@pytest.mark.parametrize("scale, folds, dtype", [
    (2.0, True, torch.float16), (-1.0, True, torch.float16), (-0.5, True, torch.bfloat16),
    (-0.5, False, torch.float16), (2.0 ** -6, False, torch.float16),
    (0.0, False, torch.float16), (0, False, torch.float16), (1e-30, False, torch.float16),
    (1e30, False, torch.float16), (float("inf"), False, torch.float16), (float("nan"), False, torch.float16),
])
def test_fold_scale_gate(sim, monkeypatch, scale, folds, dtype):
    # fp16 with |scale| < 1 stays separated: the fold backward would round s * B to fp16 (B 2**-20 at s 2**-6 -> 0).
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


# Finding: the row cutoff was a guard on the symbolic row count (one more graph at the cutoff, and a
# ConstraintViolationError for a mark_dynamic range across it). Traced, the class decides; the op body checks rows.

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
    # AOT autograd and make_fx trace with SymInt rows while torch.compiler.is_compiling() can be False: the gate must
    # not guard on them either (gfx1151 compiled a second graph on `M <= 16 * E` from there).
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
    assert MU._triton_grouped_mm_rows_ok(_CUDA0, 10 ** 9, E, K, N) is True                      # mid on sm80
    assert MU._triton_grouped_mm_rows_ok(torch.device("cuda", 1), 1, E, K, N) is False          # mid off on T4
    assert MU._triton_grouped_mm_rows_ok(torch.device("cuda", 1), 10 ** 9, E, K, R) is True     # lora on T4


@pytest.mark.parametrize("rows_per_expert, route", [(4096, "triton"), (4097, "eager")])
def test_triton_op_body_applies_the_row_cutoff(sim, rows_per_expert, route):
    make, calls = sim
    torch.ops.unsloth_zoo.grouped_mm_triton(*_problem(make, rows_per_expert))
    assert calls == [route]


def test_op_body_leaves_a_class_off_call_to_the_twin(sim, monkeypatch):
    # sm75 keeps "mid" off (limit 0): the traced gate never picks the op then, and a direct call (forced, a test)
    # must match the eager twin, which takes Triton without a row check.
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


@pytest.mark.parametrize("rows_per_expert, route", [(4096, "triton"), (4097, "eager")])
def test_fold_op_body_applies_the_row_cutoff(sim, monkeypatch, rows_per_expert, route):
    make, calls = sim
    monkeypatch.setattr(MG, "generic_grouped_mm_lora", lambda *a, **k: calls.append("triton"))
    x, w, offsets = _problem(make, rows_per_expert)
    LF._fold_mm_impl(x, w, offsets, make(x.shape[0], R), make(E, R, N), 2.0)
    assert calls[0] == route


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
    """fp16, one expert: the folded dX, dA, dB against the separated autograd chain x @ W + s * ((x @ A) @ B)."""
    monkeypatch.setattr(LF, "_fold_mm", lambda i, w, o, li, lw, sc: (i.float() @ w[0].float() + sc * (li.float() @ lw[0].float())).to(i.dtype))
    monkeypatch.setattr(LF, "_rank_mm", lambda a, b, offsets: _fp16_mm(a, b[0]))
    monkeypatch.setattr(LF, "_wgrad", lambda a, b, offsets: _fp16_mm(a.T, b)[None])
    D, r = 16, 16
    x0 = torch.zeros(2, D, dtype = torch.float16); x0[0, 0] = x00
    w = torch.zeros(1, D, D, dtype = torch.float16)
    a0 = torch.eye(D, r, dtype = torch.float16)[None]
    b0 = torch.zeros(1, r, D, dtype = torch.float16); b0[0, 0, 0] = b00
    g = torch.zeros(2, D, dtype = torch.float16); g[0, 0] = dy

    x, a, b = (t.clone().requires_grad_(True) for t in (x0, a0, b0))
    LF._GroupedLoraFold.apply(x, a, b, torch.tensor([2], dtype = torch.int32), s, lambda: w, False, None).backward(g)
    xs, as_, bs = (t.clone().requires_grad_(True) for t in (x0, a0, b0))
    (_fp16_mm(xs, w[0]) + _fp16_mm(_fp16_mm(xs, as_[0]), bs[0]) * s).backward(g)
    for fold, ref in ((x.grad, xs.grad), (a.grad, as_.grad), (b.grad, bs.grad)):
        assert torch.isfinite(ref).all()
        assert torch.isfinite(fold).all()
        torch.testing.assert_close(fold.float(), ref.float().reshape(fold.shape), rtol = 1e-3, atol = 0)


# Finding: the dense dW fallback swallowed an OutOfMemoryError from torch._grouped_mm and retried with a host-synced
# per-expert loop.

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


# Finding: the fold kernel rounded scale * (X @ A) to fp16 before the second dot, so a finite rank activation of
# 40000 at scale 2 overflowed. Runs the real kernel in Triton's CPU interpreter (bf16 dots are not emulated there).

_INTERPRETER = r"""
import sys, torch
sys.path.insert(0, sys.argv[1])
from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
assert mg.__file__.startswith(sys.argv[1]), mg.__file__
x = torch.zeros(4, 16, dtype = torch.float16); x[:, 0] = 1
w = torch.zeros(2, 16, 16, dtype = torch.float16); w[:, 0, :] = 1
t = torch.zeros(4, 16, dtype = torch.float16); t[:, 0] = 40000
b = torch.zeros(2, 16, 16, dtype = torch.float16); b[:, 0, :] = 2.0 ** -10
out = mg.generic_grouped_mm_lora(x, w, torch.tensor([2, 4], dtype = torch.int32), t, b, 2.0)
print(repr(out.float().unique().tolist()))
"""


def test_fold_kernel_keeps_the_scaled_rank_product_in_fp32():
    root = str(Path(MU.__file__).resolve().parents[2])
    if torch.cuda.is_available() and MG.triton_grouped_available(torch.device("cuda")):
        # A GPU (CUDA or ROCm): the compiled kernel itself.
        env = {**os.environ, "UNSLOTH_IS_PRESENT": "1"}
        script = _INTERPRETER.replace("dtype = torch.float16)", "dtype = torch.float16, device = 'cuda')") \
            .replace("dtype = torch.int32)", "dtype = torch.int32, device = 'cuda')")
    else:
        env = {**os.environ, "TRITON_INTERPRET": "1", "UNSLOTH_IS_PRESENT": "1", "CUDA_VISIBLE_DEVICES": ""}
        script = _INTERPRETER
    result = subprocess.run([sys.executable, "-c", script, root], env = env, capture_output = True,
                            text = True, timeout = 600)
    if result.returncode != 0 and script is _INTERPRETER and "triton/runtime/interpreter.py" in result.stderr:
        pytest.skip("this Triton's CPU interpreter cannot run the kernel: " + result.stderr.strip().splitlines()[-1])
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().splitlines()[-1] == "[79.125]"   # 1 + 2 * 40000 * 2^-10, exact in fp16
