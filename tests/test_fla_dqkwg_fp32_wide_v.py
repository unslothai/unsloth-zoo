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

"""chunk_bwd_kernel_dqkwg with a 4-byte operand and V > BV: every multi-stage config overflowed shared memory
(fp32 V = 256 on B200 asked for 458896 B), so single-stage siblings are offered there and only there."""

import ast
import os
import pathlib

import pytest

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
os.environ.setdefault("UNSLOTH_VENDORED_FLA_NO_AUTORUN", "1")

_SRC = pathlib.Path(__file__).resolve().parents[1] / "unsloth_zoo" / "_vendored" / "fla" / "ops" / "common" / "chunk_o.py"
_KERNEL = "chunk_bwd_kernel_dqkwg"


class _Config:
    def __init__(self, kwargs, num_warps, num_stages):
        self.kwargs, self.num_warps, self.num_stages = kwargs, num_warps, num_stages


class _Tensor:
    def __init__(self, nbytes):
        self.nbytes = nbytes

    def element_size(self):
        return self.nbytes


def _configs_and_prune(num_warps):
    tree = ast.parse(_SRC.read_text())
    env = {"NUM_WARPS": num_warps, "triton": type("T", (), {"Config": _Config})}
    kernel = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == _KERNEL)
    autotune = next(
        d for d in kernel.decorator_list
        if isinstance(d, ast.Call) and getattr(d.func, "id", None) == "fla_cache_autotune"
    )
    kw = {k.arg: k.value for k in autotune.keywords}
    configs = eval(compile(ast.Expression(kw["configs"]), str(_SRC), "eval"), env)
    prune = None
    if "prune_configs_by" in kw:
        spec = kw["prune_configs_by"]
        name = spec.values[[k.value for k in spec.keys].index("early_config_prune")].id
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.Module([fn], []), str(_SRC), "exec"), env)
        prune = env[name]
    return configs, prune


def _candidates(num_warps, nbytes, V, BV, state_nbytes=None):
    configs, prune = _configs_and_prune(num_warps)
    if prune is not None:
        t = _Tensor(nbytes)
        s = _Tensor(state_nbytes or nbytes)
        args = {"q": t, "k": t, "v": t, "do": t, "h": s, "dh": s, "w": None, "dv": None}
        configs = prune(configs, args, V=V, BV=BV)
    return sorted((c.num_warps, c.num_stages) for c in configs)


# NUM_WARPS is [2, 4] on Hopper and [2, 4, 8] elsewhere.
@pytest.mark.parametrize("num_warps", [[2, 4], [2, 4, 8]])
@pytest.mark.parametrize("nbytes", [4, 2])
@pytest.mark.parametrize("V, BV", [(64, 64), (128, 128), (256, 128), (128, 64), (256, 64), (256, 32)])
def test_dqkwg_candidates(num_warps, nbytes, V, BV):
    got = _candidates(num_warps, nbytes, V, BV)
    multi = sorted((w, s) for w in num_warps for s in (2, 3, 4))
    if nbytes == 4 and V > BV:
        single = sorted((w, 1) for w in num_warps[1:])
        assert got == sorted(multi + single), got
        # At most 2 new candidates per launch.
        assert 1 <= len(single) <= 2
    else:
        # 16-bit operands and single-block V: the list is unchanged.
        assert got == multi, got


def test_fp32_state_with_16bit_inputs_gets_single_stage():
    got = _candidates([2, 4, 8], 2, 256, 128, state_nbytes=4)
    assert (4, 1) in got and (8, 1) in got


def _hopper_tier_cuda():
    try:
        import torch
        if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
            return False
        return torch.cuda.get_device_properties(0).shared_memory_per_block_optin >= 232448
    except Exception:
        return False


@pytest.mark.skipif(not _hopper_tier_cuda(), reason="needs a B200 / H100-class GPU (128-wide fp32 tiles)")
@pytest.mark.parametrize("f32", ["tf32", "ieee"])
@pytest.mark.parametrize("K", [128, 256])
def test_fp32_wide_value_backward_runs(K, f32, monkeypatch):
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

    def recurrence(q, k, v, g, beta):
        q, k, v, g, beta = (t.double() for t in (q, k, v, g, beta))
        B, T, H, K = q.shape
        S = q.new_zeros(B, H, K, v.shape[-1])
        out = []
        for t in range(T):
            S = S * g[:, t].exp()[..., None, None]
            u = beta[:, t, :, None] * (v[:, t] - torch.einsum("bhkv,bhk->bhv", S, k[:, t]))
            S = S + k[:, t, :, :, None] * u[:, :, None, :]
            out.append(torch.einsum("bhkv,bhk->bhv", S, q[:, t]) * K ** -0.5)
        return (torch.stack(out, 1),)

    monkeypatch.setenv("TRITON_F32_DEFAULT", f32)
    torch.manual_seed(0)
    B, T, H, V = 1, 192, 2, 256
    q, k = (F.normalize(torch.randn(B, T, H, K, device="cuda"), dim=-1) for _ in range(2))
    v = torch.randn(B, T, H, V, device="cuda")
    g = F.logsigmoid(torch.randn(B, T, H, device="cuda"))
    beta = torch.rand(B, T, H, device="cuda")
    do = torch.randn(B, T, H, V, device="cuda")

    def run(fn):
        ins = [t.clone().requires_grad_() for t in (q, k, v, g, beta)]
        o = fn(*ins)[0]
        o.backward(do.to(o.dtype))
        return [o.detach()] + [t.grad for t in ins]

    got = run(chunk_gated_delta_rule)
    ref = run(recurrence)
    for name, a, b in zip(("o", "dq", "dk", "dv", "dg", "dbeta"), got, ref):
        assert torch.isfinite(a).all(), name
        err = (a.double() - b).abs().max().item() / max(b.abs().max().item(), 1e-6)
        print(f"K={K} V={V} {f32} {name} rel_max_err={err:.3e}")
        # Bound sized for TF32 dots (eps 2**-10).
        assert err < 1e-2, (name, err)
