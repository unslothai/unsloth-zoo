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

"""ROCm gfx12: the compiled PEFT lora_forward computes the LoRA A / B weight gradients without a GEMM whose inner
dimension is a token count that is not a multiple of 64 (unsloth#22051). On CPU with the padding forced through the
module flag: same forward bits, fp32 gradient parity with the unpadded template and an fp64 oracle, no ragged
token-count GEMM in the backward, and the gfx12 gate reads gcnArchName."""

import types

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from unsloth_zoo import compiler

try:
    from unsloth_zoo import rocm_gemm_ktail as kt
except ImportError:  # a tree without the padding: the tests below fail on behaviour, not on this import
    kt = types.SimpleNamespace()

TOKENS = 2 * 39  # 78: the token count of the faulting R9700 GEMM (16 x 5120, K = 78)
IN, OUT, R = 96, 80, 16
_GEMMS = {"mm", "addmm", "addmm_", "matmul", "bmm"}


class _InnerDims(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.inner = []

    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        name = func.overloadpacket.__name__
        if name in _GEMMS:
            a = args[1] if name.startswith("addmm") else args[0]
            self.inner.append(int(a.shape[-1]))
        return func(*args, **(kwargs or {}))


def _lora_forward():
    namespace = {"torch": torch}
    exec(compiler.COMPILED_LORA_FORWARD, namespace)
    return namespace["lora_forward"]


@pytest.fixture
def force(monkeypatch):
    def set_force(on):
        # The template imports the flags at exec time: patch the module, then exec a fresh copy.
        monkeypatch.setattr(kt, "KTAIL_FORCE", on, raising = False)
        monkeypatch.setattr(kt, "KTAIL_OFF", not on, raising = False)
        return _lora_forward()

    return set_force


def _case(dtype, bias, seed = 0, shape = (2, 39)):
    g = torch.Generator().manual_seed(seed)
    lora_A = torch.nn.Linear(IN, R, bias = False).to(dtype)
    lora_B = torch.nn.Linear(R, OUT, bias = bias).to(dtype)
    with torch.no_grad():
        lora_A.weight.copy_(torch.randn(R, IN, generator = g) / IN**0.5)
        lora_B.weight.copy_(torch.randn(OUT, R, generator = g) / R**0.5)
        if bias:
            lora_B.bias.copy_(torch.randn(OUT, generator = g))
    x = torch.randn(*shape, IN, generator = g).to(dtype).requires_grad_(True)
    W = torch.randn(OUT, IN, generator = g).to(dtype) / IN**0.5
    cot = torch.randn(*shape, OUT, generator = g).to(dtype)
    return lora_A, lora_B, x, W, cot


def _run(fn, dtype, bias, record = False, **kw):
    lora_A, lora_B, x, W, cot = _case(dtype, bias, **kw)
    result = x @ W.t()  # the base layer's output, as PEFT passes it
    out = fn(result, lora_A, lora_B, torch.nn.Identity(), x, 0.5)
    params = [x, lora_A.weight, lora_B.weight] + ([lora_B.bias] if bias else [])
    if record:
        with _InnerDims() as dims:
            grads = torch.autograd.grad(out, params, cot)
        return out.detach(), grads, dims.inner
    return out.detach(), torch.autograd.grad(out, params, cot), None


def _rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


@pytest.mark.parametrize("bias", [False, True])
def test_no_token_count_gemm_when_padded(force, bias):
    _, _, plain = _run(force(False), torch.float32, bias, record = True)
    assert TOKENS in plain, plain  # non-vacuous: unpadded, dA and dB contract over the raw token count
    _, _, padded = _run(force(True), torch.float32, bias, record = True)
    assert TOKENS not in padded, padded


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("shape", [(2, 39), (1, 64), (3, 5), (1, 130)])
def test_padded_matches_unpadded_fp32(force, bias, shape):
    out0, g0, _ = _run(force(False), torch.float32, bias, shape = shape)
    out1, g1, _ = _run(force(True), torch.float32, bias, shape = shape)
    assert _rel(out1, out0) < 1e-6
    for a, b in zip(g1, g0):
        assert _rel(a, b) < 1e-5


def test_padded_matches_fp64_oracle(force):
    out, grads, _ = _run(force(True), torch.float32, True)
    lora_A, lora_B, x, W, cot = _case(torch.float32, True)
    xd, A, B, b = (t.detach().double().requires_grad_(True) for t in (x, lora_A.weight, lora_B.weight, lora_B.bias))
    ref = xd @ W.double().t() + 0.5 * ((xd @ A.t()) @ B.t() + b)
    want = torch.autograd.grad(ref, (xd, A, B, b), cot.double())
    assert _rel(out, ref) < 1e-6
    for got, w in zip(grads, want):
        assert _rel(got, w) < 1e-5


@pytest.mark.parametrize("K", [1, 63, 64, 65, 78, 200])
def test_tokens_mm(K):
    g = torch.Generator().manual_seed(K)
    a = torch.randn(K, 16, generator = g).t()
    b = torch.randn(K, 24, generator = g)
    assert _rel(kt.tokens_mm(a, b, 0.5), 0.5 * (a.double() @ b.double())) < 1e-6


def test_unpadded_template_unchanged_off_gfx12(force):
    # Off gfx12 (no devices, not forced) the template takes its original two GEMMs: bit for bit the old result.
    fn = force(False)
    lora_A, lora_B, x, W, _ = _case(torch.float32, False)
    result = x @ W.t()
    got = fn(result, lora_A, lora_B, torch.nn.Identity(), x, 0.5)
    want = torch.addmm(result.view(-1, OUT), (x @ lora_A.weight.t()).view(-1, R), lora_B.weight.t(), alpha = 0.5,
                       beta = 1).view(result.shape)
    assert torch.equal(got, want)


@pytest.mark.parametrize(
    "arch, picked",
    [("gfx1201", True), ("gfx1200:sramecc-:xnack-", True), ("gfx1151", False), ("gfx942:sramecc+:xnack-", False)],
)
def test_gate_reads_gcn_arch(monkeypatch, arch, picked):
    monkeypatch.setattr(kt, "KTAIL_OFF", False)
    monkeypatch.setattr(torch.version, "hip", "7.13.0")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: types.SimpleNamespace(gcnArchName = arch))
    assert (0 in kt._gfx12_device_indices()) is picked


def test_gate_off_on_cuda_and_cpu(monkeypatch):
    monkeypatch.setattr(kt, "KTAIL_FORCE", False)
    monkeypatch.setattr(kt, "KTAIL_OFF", False)
    monkeypatch.setattr(torch.version, "hip", None)
    assert kt._gfx12_device_indices() == frozenset()
    assert not kt.ktail_pad(torch.zeros(1))


@pytest.mark.parametrize("on", [False, True])
def test_compiled_lora_forward_has_no_graph_break(force, on):
    fn = force(on)
    torch._dynamo.reset()
    lora_A, lora_B, x, W, _ = _case(torch.float32, False)

    def step(x):
        out = fn(x @ W.t(), lora_A, lora_B, torch.nn.Identity(), x, 0.5)
        return torch.autograd.grad(out.square().sum(), (x, lora_A.weight, lora_B.weight))

    explained = torch._dynamo.explain(step)(x)
    assert explained.graph_break_count == 0, [r.reason for r in explained.break_reasons]


def test_gate_skips_unreadable_device(monkeypatch):
    def props(i):
        if i == 0:
            raise RuntimeError("unreadable")
        return types.SimpleNamespace(gcnArchName = "gfx1201")

    monkeypatch.setattr(kt, "KTAIL_OFF", False)
    monkeypatch.setattr(torch.version, "hip", "7.13.0")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_properties", props)
    assert kt._gfx12_device_indices() == frozenset({1})


@pytest.mark.parametrize("no_compiled_addmm", [False, True])
def test_padded_path_honours_no_compiled_addmm(force, no_compiled_addmm):
    # torch 2.8 / 2.9 inductor miscompiles a traced addmm(alpha, beta) LoRA epilogue (unsloth#3271).
    force(True)
    namespace = {"torch": torch}
    exec(compiler.COMPILED_LORA_FORWARD, namespace)
    namespace["torch_lora_no_compiled_addmm"] = no_compiled_addmm
    fn = namespace["lora_forward"]
    lora_A, lora_B, x, W, cot = _case(torch.float32, True)
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    out = torch.compile(fn, backend = backend)(x @ W.t(), lora_A, lora_B, torch.nn.Identity(), x, 0.5)
    # The autograd.Function forward is a nested subgraph of autograd_function_apply.
    subs = [m for gm in graphs for m in gm.modules() if isinstance(m, torch.fx.GraphModule)]
    ops = {str(n.target) for m in subs for n in m.graph.nodes if n.op in ("call_function", "call_method")}
    assert any("addmm" in o for o in ops) is (not no_compiled_addmm), ops
    eager, _, _ = _run(force(True), torch.float32, True)
    assert _rel(out.detach(), eager) < 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU (ROCm or CUDA)")
@pytest.mark.parametrize("compiled", [False, True])
def test_padded_on_gpu_bf16(force, compiled):
    # Real device GEMMs at a LoRA-sized shape: the padded arm is no further from fp64 than the unpadded one.
    torch.manual_seed(0)
    T, D, r, N = 78, 1024, 16, 2048
    lora_A = torch.nn.Linear(D, r, bias = False, device = "cuda", dtype = torch.bfloat16)
    lora_B = torch.nn.Linear(r, N, bias = True, device = "cuda", dtype = torch.bfloat16)
    torch.nn.init.normal_(lora_B.weight, std = 0.05)
    x = torch.randn(T, D, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
    result = torch.randn(T, N, device = "cuda", dtype = torch.bfloat16)
    cot = torch.randn(T, N, device = "cuda", dtype = torch.bfloat16)
    params = (x, lora_A.weight, lora_B.weight, lora_B.bias)
    xd, A, B, b = (p.detach().double().requires_grad_(True) for p in params)
    ref = result.double() + 0.5 * ((xd @ A.t()) @ B.t() + b)
    want = torch.autograd.grad(ref, (xd, A, B, b), cot.double())
    errs = {}
    for on in (False, True):
        fn = force(on)
        if compiled:
            torch._dynamo.reset()
            fn = torch.compile(fn)
        out = fn(result, lora_A, lora_B, torch.nn.Identity(), x, 0.5)
        grads = torch.autograd.grad(out, params, cot)
        assert all(torch.isfinite(g).all() for g in grads)
        errs[on] = [_rel(out, ref)] + [_rel(g, w) for g, w in zip(grads, want)]
    for padded, plain in zip(errs[True], errs[False]):
        assert padded <= 2 * plain + 1e-3, errs


def test_padded_backward_outside_autocast(force):
    # fp32 result + params, forward under bf16 autocast, backward outside it: the padded arm trains like the template.
    torch.manual_seed(0)
    lora_A, lora_B, x, W, cot = _case(torch.float32, True)
    grads = {}
    for on in (False, True):
        fn = force(on)
        with torch.autocast("cpu", dtype = torch.bfloat16):
            out = fn((x @ W.t()).float(), lora_A, lora_B, torch.nn.Identity(), x, 0.5)
        grads[on] = torch.autograd.grad(out.float(), (x, lora_A.weight, lora_B.weight, lora_B.bias), cot)
    for a, b in zip(grads[True], grads[False]):
        assert a.dtype == b.dtype == torch.float32
        assert _rel(a, b) < 2e-2
