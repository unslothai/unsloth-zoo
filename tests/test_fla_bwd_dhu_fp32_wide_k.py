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

"""fla PR 1873: single-stage GDN / KDA state backward configs for fp32 K > 128 on A100-class shared memory.

On the B200 / H100 tier (232448 bytes) every multi-stage config for fp32 GDN K = 256 and KDA
K = 192 / 256 also overflows, so that tier offers single-stage and multi-stage configs together
and the autotuner drops the ones that do not fit.
"""

import ast
import os
import pathlib

import pytest

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
os.environ.setdefault("UNSLOTH_VENDORED_FLA_NO_AUTORUN", "1")

_SRC = pathlib.Path(__file__).resolve().parents[1] / "unsloth_zoo" / "_vendored" / "fla" / "ops" / "common" / "chunk_delta_h.py"
_KERNEL = "chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64"
_ARCH_BYTES = {"hopper": 232448, "ampere": 166912, "ada": 101376}
_TIERS = {"B200 / H100": 232448, "A100": 166912, "L4": 101376, "T4": 65536}


class _Config:
    def __init__(self, kwargs, num_warps, num_stages):
        self.kwargs, self.num_warps, self.num_stages = kwargs, num_warps, num_stages


class _DType:
    def __init__(self, name):
        self.name = name


class _Torch:
    float32, bfloat16, float16 = _DType("float32"), _DType("bfloat16"), _DType("float16")


class _Tensor:
    def __init__(self, dtype):
        self.dtype = dtype


def _decorator_and_prune(smem):
    tree = ast.parse(_SRC.read_text())
    def check(arch="none", tensor_idx=0):
        return smem >= _ARCH_BYTES[arch]

    env = {"check_shared_mem": check, "torch": _Torch, "triton": type("T", (), {"Config": _Config})}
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


def _candidates(smem, dtype, K):
    configs, prune = _decorator_and_prune(smem)
    if prune is not None:
        configs = prune(configs, {"q": _Tensor(dtype), "K": K})
    return sorted((c.num_warps, c.num_stages, c.kwargs["BV"]) for c in configs)


@pytest.mark.parametrize("tier", list(_TIERS))
@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "float16"])
@pytest.mark.parametrize("K", [64, 128, 192, 256])
def test_bwd_dhu_candidates(tier, dtype, K):
    smem = _TIERS[tier]
    got = _candidates(smem, getattr(_Torch, dtype), K)
    assert got, "every bwd_dhu config pruned"
    stages = {s for _, s, _ in got}
    if tier == "A100" and dtype == "float32" and K > 128:
        assert stages == {1}, got
    elif tier == "B200 / H100" and dtype == "float32" and K > 128:
        assert stages == {1, 2, 3, 4}, got
    elif smem >= _ARCH_BYTES["ampere"]:
        assert stages == {2, 3, 4}, got
    else:
        assert stages == {1}, got
    assert {w for w, _, _ in got} == {2, 4}


def _ampere_tier_cuda():
    try:
        import torch
        if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
            return False
        smem = torch.cuda.get_device_properties(0).shared_memory_per_block_optin
        return smem >= _ARCH_BYTES["ampere"]
    except Exception:
        return False


@pytest.mark.skipif(not _ampere_tier_cuda(), reason="needs an A100 / H100 / B200-class GPU (the tiers this changes)")
# K = 128 is the control: its configs are unchanged.
# ieee = the dots Unsloth's patched fp32 gated delta takes.
@pytest.mark.parametrize("f32", ["tf32", "ieee"])
@pytest.mark.parametrize("K", [128, 192, 256])
def test_fp32_wide_key_backward_runs(K, f32, monkeypatch):
    import importlib.machinery
    import importlib.util
    import sys
    import types

    import torch
    import torch.nn.functional as F

    # unsloth_zoo's import needs find_spec("unsloth") on GPU hosts.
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
    # V stays 128: only the key width changes the bwd_dhu configs, and fp32 V > 128 is a
    # separate shared memory limit in the dq / dk / dw kernel on the B200 / H100 tier.
    B, T, H, V = 1, 192, 2, 128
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
        print(f"K={K} {f32} {name} rel_max_err={err:.3e}")
        # Bound sized for TF32 dots (eps 2**-10).
        assert err < 1e-2, (name, err)
