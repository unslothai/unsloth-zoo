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

"""Gated dq / dk dots in chunk_bwd_kernel_dqkwg: tf32 inputs broke the QK cancellation in dg under strong fp32 decay."""

import ast
import os
import pathlib

import pytest

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
os.environ.setdefault("UNSLOTH_VENDORED_FLA_NO_AUTORUN", "1")

_SRC = pathlib.Path(__file__).resolve().parents[1] / "unsloth_zoo" / "_vendored" / "fla" / "ops" / "common" / "chunk_o.py"


def _use_g_dots():
    tree = ast.parse(_SRC.read_text())
    kernel = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "chunk_bwd_kernel_dqkwg")
    branch = next(
        n for n in ast.walk(kernel)
        if isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id == "USE_G" and n.orelse
    )
    return [
        n for stmt in branch.body for n in ast.walk(stmt)
        if isinstance(n, ast.AugAssign) and getattr(n.target, "id", None) in ("b_dq", "b_dk")
        and isinstance(n.value, ast.Call) and getattr(n.value.func, "attr", None) == "dot"
    ]


def test_gated_dq_dk_dots_pin_precision():
    dots = _use_g_dots()
    assert sorted(d.target.id for d in dots) == ["b_dk", "b_dq"]
    for d in dots:
        kw = {k.arg: k.value for k in d.value.keywords}
        assert getattr(kw.get("input_precision"), "id", None) == "DOT_PRECISION", ast.unparse(d)
    src = _SRC.read_text()
    assert "DOT_PRECISION = tl.constexpr('tf32x3' if IS_TF32_SUPPORTED else 'ieee')" in src


def _tf32_cuda():
    try:
        import torch
        return torch.cuda.is_available() and not getattr(torch.version, "hip", None) \
            and torch.cuda.get_device_capability(0)[0] >= 8
    except Exception:
        return False


@pytest.mark.skipif(not _tf32_cuda(), reason="needs an NVIDIA GPU with TF32 (sm80+)")
@pytest.mark.parametrize("T", [64, 129])
def test_fp32_strong_decay_dg_matches_fp64(T):
    import importlib.machinery
    import importlib.util
    import sys
    import types

    import torch
    import torch.nn.functional as F

    if "unsloth" not in sys.modules and importlib.util.find_spec("unsloth") is None:
        stub = types.ModuleType("unsloth")
        stub.__spec__ = importlib.machinery.ModuleSpec("unsloth", loader=None)
        stub.__path__ = []
        sys.modules["unsloth"] = stub
    from unsloth_zoo.temporary_patches.fla_vendor import _inject_vendored_fla, _vendored_injection_supported

    if not _vendored_injection_supported():
        pytest.skip(reason="vendored fla kernels need CUDA + torch>=2.7 + triton>=3.3")
    injected, _ = _inject_vendored_fla()
    if not injected:
        pytest.skip(reason="vendored fla injection failed on this host")
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    B, H, D, scale = 2, 4, 16, 0.25
    torch.manual_seed(42)
    q, k, v = (torch.rand(B, T, H, D) for _ in range(3))
    beta = torch.rand(B, T, H).sigmoid()
    g = F.logsigmoid(torch.rand(B, T, H)) * 16
    h0 = torch.zeros(B, H, D, D)
    do, dht = torch.randn_like(v), torch.randn_like(h0)

    def grads(fn, dtype, device):
        ins = [t.to(device=device, dtype=dtype).requires_grad_() for t in (q, k, v, beta, g, h0)]
        o, ht = fn(*ins)
        ((o * do.to(o)).sum() + (ht * dht.to(ht)).sum()).backward()
        return [o.detach(), ht.detach()] + [t.grad for t in ins]

    def kernel(q, k, v, beta, g, h0):
        return chunk_gated_delta_rule(q=q, k=k, v=v, g=g, beta=beta, scale=scale, initial_state=h0,
                                      output_final_state=True, use_qk_l2norm_in_kernel=True)

    def recurrence(q, k, v, beta, g, h0):
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        S, out = h0, []
        for t in range(T):
            S = S * g[:, t].exp()[..., None, None]
            u = beta[:, t, :, None] * (v[:, t] - torch.einsum("bhkv,bhk->bhv", S, k[:, t]))
            S = S + k[:, t, :, :, None] * u[:, :, None, :]
            out.append(torch.einsum("bhkv,bhk->bhv", S, q[:, t]) * scale)
        return torch.stack(out, 1), S

    got = grads(kernel, torch.float32, "cuda")
    ref = grads(recurrence, torch.float64, "cpu")
    for name, a, b in zip(("o", "ht", "dq", "dk", "dv", "dbeta", "dg", "dh0"), got, ref):
        a = a.double().cpu()
        assert torch.isfinite(a).all(), name
        ratio = ((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt().clamp_min(1e-12)).item()
        print(f"T={T} {name} err_ratio={ratio:.3e}")
        assert ratio < 0.02, (name, ratio)
