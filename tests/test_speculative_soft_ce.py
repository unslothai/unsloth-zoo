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
