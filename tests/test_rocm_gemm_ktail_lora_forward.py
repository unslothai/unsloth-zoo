# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import subprocess
import sys
import types

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from unsloth_zoo import compiler

try:
    from unsloth_zoo import rocm_gemm_ktail as kt
except ImportError:  # without the padding, tests fail on behaviour, not on this import
    kt = types.SimpleNamespace()

TOKENS = 2 * 39  # 78: token count of the faulting R9700 GEMM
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
        # Flags are read at exec time: patch the module, then exec again.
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
    result = x @ W.t()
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
def test_token_products_get_spare_memory_when_padded(force, bias, monkeypatch):
    _, _, plain = _run(force(False), torch.float32, bias, record = True)
    assert plain.count(TOKENS) == 2, plain
    behind, real = [], torch.Tensor.addmm_

    def addmm_(out, a, b, **kwargs):
        if a.shape[1] == TOKENS:
            behind.extend(t.untyped_storage().nbytes() - t.nbytes for t in (a, b))
        return real(out, a, b, **kwargs)

    monkeypatch.setattr(torch.Tensor, "addmm_", addmm_)
    _run(force(True), torch.float32, bias)
    assert behind == [kt._SPARE] * 4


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


@pytest.mark.parametrize("K", [1, 63, 64, 65, 128, 200])
def test_tokens_mm(K):
    g = torch.Generator().manual_seed(K)
    a = torch.randn(K, 16, generator = g).t()
    b = torch.randn(K, 24, generator = g)
    assert _rel(kt.tokens_mm(a, b, 0.5), 0.5 * (a.double() @ b.double())) < 1e-6


def test_unpadded_template_unchanged_off_gfx12(force):
    # Assumes no gfx12 device is visible: KTAIL_DEVICES is not patched here.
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
    monkeypatch.setattr(torch.version, "__version__", "2.11.0+cu130")
    monkeypatch.setattr(torch, "__version__", "2.11.0+cu130")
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
    subs = [m for gm in graphs for m in gm.modules() if isinstance(m, torch.fx.GraphModule)]
    ops = {str(n.target) for m in subs for n in m.graph.nodes if n.op in ("call_function", "call_method")}
    assert any("addmm" in o for o in ops) is (not no_compiled_addmm), ops
    eager, _, _ = _run(force(True), torch.float32, True)
    assert _rel(out.detach(), eager) < 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU (ROCm or CUDA)")
@pytest.mark.parametrize("compiled", [False, True])
def test_padded_on_gpu_bf16(force, compiled):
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


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_backward_inside_autocast_after_a_forward_outside(force, dtype):
    force(True)
    lora_A, lora_B, x, _, cot = _case(dtype, False)
    params = (x, lora_A.weight, lora_B.weight)
    out = kt.lora_ktail_forward(None, x, *params[1:], 0.5)
    want = torch.autograd.grad(out, params, cot.reshape(out.shape), retain_graph = True)
    with torch.autocast("cpu", dtype = torch.bfloat16):
        got = torch.autograd.grad(out, params, cot.reshape(out.shape))
    for a, b in zip(got, want):
        assert a.dtype == b.dtype == dtype and _rel(a, b) < 2e-2


def test_result_gradient_kept_exact_under_autocast():
    # fp32 output (no-addmm route): the base-layer result's gradient is passed through unrounded.
    lora_A, lora_B, x, W, cot = _case(torch.float32, False)
    result = (x @ W.t()).detach().requires_grad_(True)
    with torch.autocast("cpu", dtype = torch.bfloat16):
        out = kt.lora_ktail_forward(result, x, lora_A.weight, lora_B.weight, 0.5, True)
    assert out.dtype == torch.float32
    (g,) = torch.autograd.grad(out, (result,), cot)
    assert torch.equal(g, cot)


def _ends_before(boundary, rows, cols, transposed = False):
    block = torch.zeros(rows * cols + 4096, dtype = torch.bfloat16)
    first = (-(block.data_ptr() + 2 * rows * cols) - boundary) % 4096 // 2
    x = block[first : first + rows * cols]
    x = x.view(cols, rows).t() if transposed else x.view(rows, cols)
    assert -(x.data_ptr() + 2 * rows * cols) % 4096 == boundary % 4096
    return x


@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("behind, copied", [(0, True), (2, True), (1022, True), (1024, False), (2048, False), (4094, False)])
def test_only_an_input_at_the_end_of_its_memory_is_copied(monkeypatch, behind, copied, transposed):
    monkeypatch.setattr(kt, "KTAIL_FORCE", False)
    x = _ends_before(behind, 8, 13, transposed)
    y = kt._with_spare(x)
    assert (y is not x) is copied and torch.equal(x, y)
    if copied:
        assert y.untyped_storage().nbytes() - y.nbytes == kt._SPARE
    wide = _ends_before(behind, 3, 512)
    assert kt._with_spare(wide) is wide


@pytest.mark.parametrize("layout", ["expanded", "stepped"])
def test_the_width_limit_needs_a_layout_that_blas_takes(monkeypatch, layout):
    monkeypatch.setattr(kt, "KTAIL_FORCE", False)
    x = torch.randn(1, 512).expand(77, 512) if layout == "expanded" else torch.randn(77, 1024)[:, ::2]
    y = kt._with_spare(x.t())  # cloned as [512, 77], contiguous along the tokens
    assert torch.equal(y, x.t()) and y.stride() == (1, 512) and y.untyped_storage().nbytes() - y.nbytes == kt._SPARE
    dense = x.contiguous()
    assert kt._with_spare(dense.t()).data_ptr() == dense.data_ptr()


@pytest.mark.parametrize("width", [1, 2, 3, 12, 192])
def test_compiled_code_gets_as_much_spare_memory(monkeypatch, width):
    monkeypatch.setattr(kt, "KTAIL_FORCE", True)
    monkeypatch.setattr(kt, "KTAIL_OFF", False)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    x = torch.randn(77, width).to(torch.bfloat16)
    y = kt.spare_rows(x)
    assert torch.equal(x, y) and y.untyped_storage().nbytes() - y.nbytes >= kt._SPARE


@pytest.mark.parametrize("name, copied", [("expand_rows", True), ("expand_cols", True), ("expand_all", True), ("step_cols", True),
                                          ("step_rows", False), ("slice", False)])
@pytest.mark.parametrize("transposed", [False, True])
def test_a_layout_that_pytorch_clones_is_copied(monkeypatch, name, copied, transposed):
    monkeypatch.setattr(kt, "KTAIL_FORCE", False)
    block = _ends_before(2048, 1, 77 * 40)[0]
    x = {
        "expand_rows": lambda: block[-12:].view(1, 12).expand(77, 12),
        "expand_cols": lambda: block[-77:].view(77, 1).expand(77, 12),
        "expand_all": lambda: block[-1:].view(1, 1).expand(77, 12),
        "step_cols": lambda: block[-77 * 24:].view(77, 24)[:, 1::2],
        "step_rows": lambda: block[-76 * 40:].view(76, 40)[1::2],
        "slice": lambda: block.view(77, 40)[:, -12:],
    }[name]()
    x = x.t() if transposed else x
    y = kt._with_spare(x)
    assert (y is not x) is copied and torch.equal(x, y)
    if copied:
        assert y.untyped_storage().nbytes() - y.nbytes == kt._SPARE


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("checkpointed", [False, True])
def test_a_chain_of_layers_copies_only_at_the_end_of_memory(monkeypatch, compiled, checkpointed):
    from torch.utils.checkpoint import checkpoint
    monkeypatch.setattr(kt, "KTAIL_FORCE", False)
    layers, tokens, wide, rank = 8, 77, 512, 12
    seen, real = [], kt._with_spare

    def spy(x):
        y = real(x)
        if type(x) is torch.Tensor:
            seen.append((min(x.shape[0] * x.shape[1] // tokens, wide), -(x.data_ptr() + x.nbytes) % 4096, y is x))
        return y

    monkeypatch.setattr(kt, "_with_spare", spy)
    g = torch.Generator().manual_seed(0)
    A = [(torch.randn(rank, wide, generator = g) / wide**0.5).requires_grad_() for _ in range(layers)]
    B = [(torch.randn(wide, rank, generator = g) / wide**0.5).requires_grad_() for _ in range(layers)]

    def layer(x, a, b):
        return x + kt.lora_ktail_forward(None, x, a, b, 0.5)

    torch._dynamo.reset()
    run = torch.compile(layer, backend = "aot_eager") if compiled else layer

    def grads():
        x = torch.randn(tokens, wide, generator = torch.Generator().manual_seed(1))
        for a, b in zip(A, B):
            x = checkpoint(run, x, a, b, use_reentrant = False) if checkpointed else run(x, a, b)
        return torch.autograd.grad(x.square().sum(), A + B)

    grads()
    seen.clear()
    got = grads()
    assert len(seen) == 4 * layers
    for width, behind, kept in seen:
        assert kept is (width == wide or behind >= kt._SPARE), (width, behind)
    assert sum(kept for *_, kept in seen) >= 2 * layers
    monkeypatch.setattr(kt, "tokens_mm", lambda a, b, alpha = 1.0: alpha * (a @ b))
    torch._dynamo.reset()
    for ours, plain in zip(got, grads()):
        torch.testing.assert_close(ours, plain, rtol = 1e-4, atol = 1e-5)


@pytest.mark.parametrize("tokens, looks", [(64, 2), (128, 0), (63, 2), (77, 2), (256, 0)])
def test_one_product_for_any_token_count(monkeypatch, tokens, looks):
    seen, real = [], kt._with_spare
    monkeypatch.setattr(kt, "_with_spare", lambda x: seen.append(1) or real(x))
    a, b = torch.randn(tokens, 8), torch.randn(tokens, 30)
    with _InnerDims() as dims:
        out = kt.tokens_addmm_(torch.empty(8, 30), a.t(), b, 0.5)
    assert dims.inner == [tokens] and len(seen) == looks
    torch.testing.assert_close(out, 0.5 * a.t() @ b)


_AT_THE_END = """
import torch
from unsloth_zoo import rocm_gemm_ktail as kt

def at_end(rows, cols):
    # A block of its own, and the block behind it given back below: nothing is mapped there.
    block = torch.empty(max(10, -(-rows * cols >> 20)) << 20, dtype = torch.bfloat16, device = "cuda")
    KEEP.extend([block, torch.empty(11 << 20, dtype = torch.bfloat16, device = "cuda")])
    return block[block.numel() - rows * cols:].view(rows, cols).normal_()

KEEP = []
SHAPES = [(wide, rank, tokens) for wide in (4096, 5760) for rank in (8, 12, 16, 96) for tokens in (377, 1001)]
# Wider tiles, widths and token counts that are odd multiples of 64 (these hang instead of a fault).
SHAPES += [(2816, 2596, 1285), (3982, 96, 43), (7744, 1984, 6), (7232, 3392, 817), (81, 29, 2240), (90, 38, 1472), (5760, 53, 5809), (6016, 40, 5501)]
for wide, rank, tokens in SHAPES:
    for fn in (kt.tokens_mm, torch.compile(kt.tokens_mm), lambda a, b: sum(p @ q for p, q in kt.token_parts(a, b))):
        KEEP.clear()
        torch.cuda.empty_cache()
        g, x = at_end(tokens, rank), at_end(tokens, wide)
        want = g.float().t() @ x.float()
        del KEEP[1::2]
        torch.cuda.empty_cache()
        got = fn(g.t(), x)
        torch.cuda.synchronize()
        assert (got.float() - want).norm() < 0.01 * want.norm()
print("no fault")
"""


@pytest.mark.skipif(not kt.KTAIL_DEVICES, reason = "needs a Radeon RX 9000 (gfx12)")
def test_the_kernel_stays_inside_the_tensors(tmp_path):
    script = tmp_path / "at_the_end.py"
    script.write_text(_AT_THE_END)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    done = subprocess.run([sys.executable, str(script)], env = env, capture_output = True, text = True, timeout = 300)
    assert done.returncode == 0 and "no fault" in done.stdout, done.stdout[-1000:] + done.stderr[-2000:]


@pytest.mark.parametrize(
    "hip, tag, padded",
    [
        ("7.2.26015", "7.2", True),
        ("7.14.60850", "7.14.1", True),
        ("7.15.26333", "10.0", True),
        ("7.16.26385", "10.1", False),
        ("7.17.26434", "10.2", False),
        (None, "10.0", True),
        (None, "10", True),
        (None, "10.1", False),
        ("unknown", "10.1", True),
    ],
)
def test_no_padding_from_rocm_10_1(monkeypatch, hip, tag, padded):
    monkeypatch.setattr(kt, "KTAIL_OFF", False)
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.version, "__version__", f"2.16.0+rocm{tag}")
    monkeypatch.setattr(torch, "__version__", f"2.16.0+rocm{tag}")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda i: types.SimpleNamespace(gcnArchName = "gfx1201")
    )
    assert (0 in kt._gfx12_device_indices()) is padded
