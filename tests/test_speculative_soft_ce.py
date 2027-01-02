# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import contextlib
import importlib
import importlib.util
import os

import pytest
import torch
import torch.nn.functional as F


def _load(name):
    try:
        return importlib.import_module(f"unsloth_zoo.speculative.{name}")
    except ImportError:
        path = os.path.join(os.path.dirname(__file__), os.pardir, "unsloth_zoo", "speculative", f"{name}.py")
        spec = importlib.util.spec_from_file_location(f"_speculative_{name}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


soft_ce = _load("soft_ce")
losses = _load("losses")
cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or soft_ce.triton is None or soft_ce._rocm(),
    reason = "needs CUDA + Triton",
)


def _dtype_ok(*dtypes):
    return torch.bfloat16 not in dtypes or torch.cuda.get_device_capability()[0] >= 8


@pytest.fixture(autouse = True)
def _fused_on(monkeypatch):
    monkeypatch.delenv("UNSLOTH_FUSED_SOFT_KL", raising = False)


def _fp64(student, teacher):
    s = student.detach().double().requires_grad_()
    logp = F.log_softmax(teacher.double(), -1)
    kl = (logp.exp() * (logp - F.log_softmax(s, -1))).sum()
    kl.backward()
    hits = (student.argmax(-1) == teacher.argmax(-1)).sum()
    return kl, s.grad, hits


def _torch_path(student, teacher):
    s = student.detach().clone().requires_grad_()
    logq = F.log_softmax(s.float(), -1)
    p = F.softmax(teacher.float(), -1)
    kl = F.kl_div(logq, p, reduction = "sum")
    kl.backward()
    return kl, s.grad


def test_cpu_and_kill_switch_fall_back(monkeypatch):
    x = torch.randn(4, 11)
    assert soft_ce.fused_soft_kl(x, torch.randn(4, 11)) is None
    monkeypatch.setenv("UNSLOTH_FUSED_SOFT_KL", "0")
    assert not soft_ce.fused_soft_kl_enabled()
    if torch.cuda.is_available():
        assert soft_ce.fused_soft_kl(x.cuda(), x.cuda()) is None


@pytest.mark.parametrize("hip,version,enabled", [
    (None, "2.11.0+cu130", True), ("6.4", "2.11.0+rocm6.4", False), (None, "2.11.0+rocm7.14.0", False),
])
def test_rocm_keeps_the_torch_path(monkeypatch, hip, version, enabled):
    monkeypatch.setattr(soft_ce, "triton", soft_ce.triton or object())
    monkeypatch.setattr(torch.version, "hip", hip, raising = False)
    monkeypatch.setattr(torch, "__version__", version)
    assert soft_ce.fused_soft_kl_enabled() is enabled


@cuda
@pytest.mark.parametrize("rows,V", [(1, 1), (5, 7), (33, 4097), (64, 32000), (17, 151936)])
@pytest.mark.parametrize("sdtype,tdtype", [(torch.float32, torch.bfloat16), (torch.bfloat16, torch.bfloat16),
                                           (torch.float16, torch.float32), (torch.float32, torch.float32)])
def test_fused_matches_fp64_as_well_as_torch(rows, V, sdtype, tdtype):
    if not _dtype_ok(sdtype, tdtype):
        assert soft_ce.fused_soft_kl(torch.zeros(1, 2, device = "cuda", dtype = sdtype),
                                     torch.zeros(1, 2, device = "cuda", dtype = tdtype)) is None
        return
    g = torch.Generator(device = "cuda").manual_seed(rows * 7 + V)
    student = (4 * torch.randn(rows, V, generator = g, device = "cuda")).to(sdtype)
    teacher = (4 * torch.randn(rows, V, generator = g, device = "cuda")).to(tdtype)
    ref, ref_grad, ref_hits = _fp64(student, teacher)
    base, base_grad = _torch_path(student, teacher)
    x = student.clone().requires_grad_()
    loss, hits = soft_ce.fused_soft_kl(x, teacher)
    loss.backward()
    assert loss.dtype == torch.float32 and x.grad.dtype == sdtype
    assert int(hits) == int(ref_hits)
    tol = 1e-6 * max(1.0, ref.abs().item())
    assert abs(loss.item() - ref.item()) <= 1.5 * abs(base.item() - ref.item()) + tol
    if ref_grad.norm() == 0:
        assert x.grad.abs().max() <= 4 * torch.finfo(sdtype).eps
        return
    err = (x.grad.double() - ref_grad).norm() / ref_grad.norm()
    base_err = (base_grad.double() - ref_grad).norm() / ref_grad.norm()
    eps = torch.finfo(sdtype).eps
    assert err <= 1.5 * base_err + 4 * eps
    # Negative control: one bf16 ulp of scale on the gradient must fail the same gate.
    bad = (x.grad.double() * (1 + 2 ** -7) - ref_grad).norm() / ref_grad.norm()
    if sdtype == torch.float32:
        assert bad > 1.5 * base_err + 4 * eps


@cuda
def test_first_maximal_index_counts_as_the_argmax():
    x = torch.zeros(2, 9000, device = "cuda")
    t = torch.zeros(2, 9000, device = "cuda")
    x[:, [10, 5000]] = 3.0  # tie in the student: argmax is index 10
    t[0, 10] = 3.0
    t[1, 5000] = 3.0
    _, hits = soft_ce.fused_soft_kl(x.clone().requires_grad_(), t)
    assert int(hits) == int((x.argmax(-1) == t.argmax(-1)).sum()) == 1


@cuda
def test_chunked_lm_loss_kl_div_fused_equals_torch(monkeypatch):
    g = torch.Generator(device = "cuda").manual_seed(0)
    V, H, N = 3001, 64, 300
    w = torch.randn(V, H, generator = g, device = "cuda") / 8
    th = torch.randn(N, H, generator = g, device = "cuda")
    h0 = torch.randn(N, H, generator = g, device = "cuda")
    labels = torch.randint(0, V, (N,), generator = g, device = "cuda")
    labels[::7] = -100
    out = {}
    orig = losses._soft_ce._SoftKLSum.apply
    for flag in ("0", "1"):
        monkeypatch.setenv("UNSLOTH_FUSED_SOFT_KL", flag)
        calls = []
        monkeypatch.setattr(losses._soft_ce._SoftKLSum, "apply", lambda *a: calls.append(1) or orig(*a))
        h = h0.clone().requires_grad_()
        loss, n, c = losses.chunked_lm_loss(h, w, labels, "kl_div", teacher_hidden = th, chunk_size = 64)
        loss.backward()
        out[flag] = (loss.item(), n, c, h.grad, len(calls))
    assert out["0"][4] == 0 and out["1"][4] > 0
    assert out["0"][1:3] == out["1"][1:3]
    assert out["1"][0] == pytest.approx(out["0"][0], rel = 1e-5)
    assert torch.allclose(out["1"][3], out["0"][3], rtol = 1e-4, atol = 1e-7)


@cuda
def test_zero_probability_teacher_tokens_match_kl_div():
    g = torch.Generator(device = "cuda").manual_seed(1)
    x = torch.randn(3, 5000, generator = g, device = "cuda")
    t = torch.randn(3, 5000, generator = g, device = "cuda")
    t[:, ::3] = float("-inf")
    ref = F.kl_div(F.log_softmax(x, -1), F.softmax(t, -1), reduction = "sum")
    loss, _ = soft_ce.fused_soft_kl(x.clone().requires_grad_(), t)
    assert torch.isfinite(loss) and loss.item() == pytest.approx(ref.item(), rel = 1e-5)


@cuda
def test_large_student_teacher_offset_keeps_fp32_accuracy():
    g = torch.Generator(device = "cuda").manual_seed(2)
    x = torch.randn(4, 5000, generator = g, device = "cuda") - 500
    t = torch.randn(4, 5000, generator = g, device = "cuda") + 500
    ref, _, _ = _fp64(x, t)
    base, _ = _torch_path(x, t)
    loss, _ = soft_ce.fused_soft_kl(x.clone().requires_grad_(), t)
    assert abs(loss.item() - ref.item()) <= 4 * abs(base.item() - ref.item()) + 1e-5 * ref.abs().item()


def test_standalone_load_detects_rocm_without_the_package(tmp_path):
    # Without the package the ROCm check must still run (rocm_build.py by path), not switch the fused path off.
    import subprocess
    import sys
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "unsloth_zoo", "speculative", "soft_ce.py")
    script = tmp_path / "probe.py"
    script.write_text(
        "import importlib.util, sys, types\n"
        f"spec = importlib.util.spec_from_file_location('_sc', {os.path.abspath(path)!r})\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "cuda = types.SimpleNamespace(version = types.SimpleNamespace(hip = None), __version__ = '2.11.0+cu130')\n"
        "rocm = types.SimpleNamespace(version = types.SimpleNamespace(hip = None), __version__ = '2.11.0+rocm7.13.0')\n"
        "print(m._is_rocm_torch(cuda), m._is_rocm_torch(rocm), 'unsloth_zoo' in sys.modules)\n",
        encoding = "utf-8",
    )
    root = os.path.abspath(os.path.join(os.path.dirname(path), os.pardir, os.pardir))
    env = {**os.environ, "PYTHONPATH": root}  # the package is importable, yet a standalone load must not import it
    out = subprocess.run([sys.executable, str(script)], capture_output = True, text = True, check = True, env = env,
                         cwd = str(tmp_path))
    assert out.stdout.split() == ["False", "True", "False"]


_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1" and soft_ce.triton is not None
kernel = pytest.mark.skipif(
    not (_INTERPRET or (torch.cuda.is_available() and soft_ce.triton is not None and not soft_ce._rocm())),
    reason = "needs CUDA + Triton or TRITON_INTERPRET=1",
)
_DEV = "cuda" if torch.cuda.is_available() and not _INTERPRET else "cpu"


def _apply(monkeypatch, student, teacher):
    # Runs the autograd.Function directly, so CPU tensors reach the kernels under TRITON_INTERPRET=1.
    import contextlib
    if student.device.type == "cpu":
        monkeypatch.setattr(soft_ce.torch.cuda, "device", lambda device: contextlib.nullcontext())
    return soft_ce._SoftKLSum.apply(student, teacher)


@pytest.mark.parametrize("flag", ["0", "1"])
def test_compiled_callers_trace_the_torch_path_without_breaks(monkeypatch, flag):
    monkeypatch.setenv("UNSLOTH_FUSED_SOFT_KL", flag)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device = dev).manual_seed(3)
    V, H, N = 257, 32, 16
    w = torch.randn(V, H, generator = g, device = dev) / 8
    th = torch.randn(N, H, generator = g, device = dev)
    h = torch.randn(N, H, generator = g, device = dev, requires_grad = True)
    labels = torch.randint(0, V, (N,), generator = g, device = dev)
    torch._dynamo.reset()
    explain = torch._dynamo.explain(losses._chunk_loss)(h, labels, th, w, w, "kl_div", 3.0, None)
    assert explain.graph_break_count == 0 and explain.graph_count == 1
    torch._dynamo.reset()
    compiled = torch.compile(losses._chunk_loss, backend = "eager", fullgraph = True)
    loss, n = compiled(h, labels, th, w, w, "kl_div", 3.0, None)
    ref, ref_n = losses._chunk_loss(h, labels, th, w, w, "kl_div", 3.0, None)
    assert int(n) == int(ref_n) and loss.item() == pytest.approx(ref.item(), rel = 1e-5)


def test_fake_cuda_tensors_decline_without_touching_storage():
    import warnings
    from torch._subclasses.fake_tensor import FakeTensorMode
    if soft_ce.triton is None:
        pytest.skip("needs Triton")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with FakeTensorMode():
            x = torch.empty(4, 64, device = "cuda")
            t = torch.empty(4, 64, device = "cuda")
            assert soft_ce._fusable(x, t) is False
            assert soft_ce.fused_soft_kl(x, t) is None


class _PassDispatch(torch.utils._python_dispatch.TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        return func(*args, **(kwargs or {}))


class _PassFunction(torch.overrides.TorchFunctionMode):
    def __torch_function__(self, func, types, args = (), kwargs = None):
        return func(*args, **(kwargs or {}))


class _Sub(torch.Tensor):
    pass


@cuda
def test_fusable_declines_under_modes_transforms_and_views():
    x = torch.randn(4, 64, device = "cuda")
    t = torch.randn(4, 64, device = "cuda")
    assert soft_ce._fusable(x, t)
    seen = []
    # Plain user modes keep the kernel, so forward and checkpoint recompute pick the same backend.
    with _PassDispatch():
        assert soft_ce._fusable(x, t)
    with _PassFunction():
        assert soft_ce._fusable(x, t)
    from torch.fx.experimental.proxy_tensor import make_fx
    make_fx(lambda a: seen.append(soft_ce._fusable(x, t)) or a * 1)(torch.zeros(2, device = "cuda"))
    assert not soft_ce._fusable(x.as_subclass(_Sub), t)
    assert not soft_ce._fusable(x, t.as_subclass(_Sub))
    assert not soft_ce._fusable(torch._neg_view(x), t)
    assert not soft_ce._fusable(x, torch._neg_view(t))
    torch.func.vmap(lambda a: seen.append(soft_ce._fusable(x, t)) or a)(torch.zeros(2))
    if hasattr(torch.jit, "trace"):  # removed in torch 2.16
        torch.jit.trace(lambda a: seen.append(soft_ce._fusable(x, t)) or a * 1, torch.zeros(2), check_trace = False)
    assert seen == [False] * (3 if hasattr(torch.jit, "trace") else 2)


def _ref64(student, teacher):
    # Zero-probability teacher tokens add 0 even where the student logit is -inf (kl_div would give 0 * -inf).
    s = student.detach().double().requires_grad_()
    logp = F.log_softmax(teacher.double(), -1)
    kl = torch.where(logp > float("-inf"), logp.exp() * (logp - F.log_softmax(s, -1)), 0.0).sum()
    kl.backward()
    return kl, s.grad


@kernel
@pytest.mark.parametrize("vocab", [8, 5003])
def test_backward_preserves_independent_student_and_teacher_shifts(monkeypatch, vocab):
    # Powers of two and integer logits keep every input difference exactly representable.
    cols = torch.arange(vocab, device = _DEV)
    x = ((cols % 5).float() + 65536).expand(2, -1).clone()
    t = x - 65536
    t[1, -1] += 3
    if vocab > 4096:
        x[:, :4096] = float("-inf")
        t[:, :4096] = float("-inf")
    ref, ref_grad = _ref64(x, t)
    xs = x.clone().requires_grad_()
    loss, _ = _apply(monkeypatch, xs, t)
    loss.backward()
    torch.testing.assert_close(loss.double(), ref, rtol = 1e-4, atol = 2e-6)
    # Row zero has exactly equal distributions. A common shift cannot create a gradient.
    assert torch.count_nonzero(xs.grad[0]) == 0
    torch.testing.assert_close(xs.grad.double(), ref_grad, rtol = 5e-5, atol = 2e-7)


@kernel
def test_argmax_ties_and_wrapped_maximum_blocks(monkeypatch):
    # Ties in blocks 0 and 16 must prefer the earlier index. Block 17
    # has a partial tail. The student and teacher can peak independently.
    block = 4096
    x = torch.full((4, 17 * block + 3), 65536.0, device = _DEV)
    t = torch.zeros_like(x)
    x[0, [1, 16 * block]] += 12
    t[0, 1] += 12
    x[1, 15 * block + 3] += 12
    t[1, 16 * block + 3] += 12
    x[2, -1] += 12
    t[2, -1] += 12
    x[3, 8 * block + 7] += 12
    t[3, [2, 8 * block + 7]] += 12
    ref, ref_grad = _ref64(x, t)
    xs = x.clone().requires_grad_()
    loss, hit = _apply(monkeypatch, xs, t)
    loss.backward()
    assert hit.tolist() == [1, 0, 1, 0]
    torch.testing.assert_close(loss.double(), ref, rtol = 1e-4, atol = 2e-6)
    torch.testing.assert_close(xs.grad.double(), ref_grad, rtol = 5e-5, atol = 2e-7)


@kernel
@pytest.mark.parametrize("case", ["teacher_block0_masked", "two_blocks_masked", "both_block0_masked",
                                  "student_block0_masked_off_support", "bf16_spread"])
def test_masked_or_extreme_first_block_stays_finite(monkeypatch, case):
    g = torch.Generator(device = _DEV).manual_seed(4)
    V = 9000 if case == "two_blocks_masked" else 5000
    x = torch.randn(2, V, generator = g, device = _DEV)
    t = torch.randn(2, V, generator = g, device = _DEV)
    if case == "teacher_block0_masked":
        t[:, :4096] = float("-inf")
    elif case == "two_blocks_masked":
        t[:, :8192] = float("-inf")
        x[:, :8192] = float("-inf")
    elif case == "both_block0_masked":
        t[:, :4096] = float("-inf")
        x[:, :4096] = float("-inf")
    elif case == "student_block0_masked_off_support":
        x[:, :4096] = float("-inf")
        t[:, :4096] = float("-inf")
        t[0, 4500:] = float("-inf")
    else:
        x = x.bfloat16()
        t = t.bfloat16()
        x[:, :4096] = -2e38
        t[:, :4096] = -2e38
        x[:, 4096:] += 2e38
        t[:, 4096:] += 2e38
    ref, ref_grad = _ref64(x, t)
    assert torch.isfinite(ref) and torch.isfinite(ref_grad).all()
    xs = x.clone().requires_grad_()
    loss, hit = _apply(monkeypatch, xs, t)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(xs.grad).all()
    assert loss.item() == pytest.approx(ref.item(), rel = 1e-4, abs = 1e-4)
    assert torch.allclose(xs.grad.double(), ref_grad, rtol = 1e-2, atol = 1e-2 if x.dtype == torch.bfloat16 else 1e-5)
    assert int(hit.sum()) == int((x.float().argmax(-1) == t.float().argmax(-1)).sum())


@kernel
def test_second_backward_or_shared_logits_raise_instead_of_corrupting(monkeypatch):
    g = torch.Generator(device = _DEV).manual_seed(5)
    h = torch.randn(3, 16, generator = g, device = _DEV, requires_grad = True)
    w = torch.randn(300, 16, generator = g, device = _DEV)
    t = torch.randn(3, 300, generator = g, device = _DEV)
    loss, _ = _apply(monkeypatch, F.linear(h, w), t)
    torch.autograd.grad(loss, h, retain_graph = True)
    with pytest.raises(RuntimeError, match = "modified by an inplace operation"):
        torch.autograd.grad(loss, h)
    logits = F.linear(h, w)
    loss = 0.1 * (logits ** 2).sum() + _apply(monkeypatch, logits, t)[0]
    with pytest.raises(RuntimeError, match = "modified by an inplace operation"):
        loss.backward()


@kernel
def test_student_masked_under_teacher_support_is_inf_not_nan(monkeypatch):
    # KL is +inf when the teacher puts mass where the student logit is -inf; torch says inf, never NaN.
    g = torch.Generator(device = _DEV).manual_seed(6)
    x = torch.randn(2, 9000, generator = g, device = _DEV)
    t = torch.randn(2, 9000, generator = g, device = _DEV)
    x[:, :8192] = float("-inf")
    ref = F.kl_div(F.log_softmax(x, -1), F.softmax(t, -1), reduction = "sum")
    loss, _ = _apply(monkeypatch, x.clone().requires_grad_(), t)
    assert torch.isposinf(ref) and torch.isposinf(loss)


@cuda
def test_forward_only_mode_keeps_one_backend_through_checkpoint():
    from torch.utils.flop_counter import FlopCounterMode
    g = torch.Generator(device = "cuda").manual_seed(7)
    V, H, N = 3001, 64, 40
    w = torch.randn(V, H, generator = g, device = "cuda") / 8
    th = torch.randn(N, H, generator = g, device = "cuda")
    labels = torch.randint(0, V, (N,), generator = g, device = "cuda")
    h0 = torch.randn(N, H, generator = g, device = "cuda")
    grads = []
    for profile in (False, True):
        h = h0.clone().requires_grad_()
        with FlopCounterMode(display = False) if profile else contextlib.nullcontext():
            loss, _, _ = losses.chunked_lm_loss(h, w, labels, "kl_div", teacher_hidden = th, chunk_size = 16)
        loss.backward()
        grads.append(h.grad)
    torch.testing.assert_close(grads[1], grads[0], rtol = 1e-4, atol = 1e-6)


def test_make_fx_tracers_count_as_traced():
    from torch.fx.experimental.proxy_tensor import make_fx
    seen = []
    for pre_dispatch in (False, True):
        make_fx(lambda a: seen.append(soft_ce._traced()) or a * 1, pre_dispatch = pre_dispatch)(torch.zeros(2))
    assert seen == [True, True] and soft_ce._traced() is False


def test_kill_switch_traces_under_fx_symbolic_trace(monkeypatch):
    monkeypatch.setenv("UNSLOTH_FUSED_SOFT_KL", "0")

    class M(torch.nn.Module):
        def forward(self, x, t):
            return soft_ce.fused_soft_kl(x, t) is None

    torch.fx.symbolic_trace(M())


def test_trace_or_compile_in_another_thread_does_not_flip_this_thread():
    import threading
    from torch.fx.experimental.proxy_tensor import make_fx
    entered, release = threading.Event(), threading.Event()

    def hold(*args):
        entered.set()
        release.wait(30)

    def backend(gm, example_inputs):
        hold()
        return gm.forward

    for start in (
        lambda: make_fx(lambda a: hold() or a * 1, pre_dispatch = True)(torch.zeros(2)),
        lambda: torch.compile(lambda a: a * 2, backend = backend)(torch.zeros(2)),
    ):
        entered.clear()
        release.clear()
        torch._dynamo.reset()
        worker = threading.Thread(target = start)
        worker.start()
        assert entered.wait(60)
        try:
            assert soft_ce._traced() is False and soft_ce._is_compiling() is False
        finally:
            release.set()
            worker.join()
