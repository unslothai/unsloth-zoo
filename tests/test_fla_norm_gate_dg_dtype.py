# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""fla PR 1930 backport: dg takes g's dtype, so an fp32 gate grad is not rounded."""

import ast
import os
import pathlib

import pytest

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
os.environ.setdefault("UNSLOTH_VENDORED_FLA_NO_AUTORUN", "1")

try:
    import unsloth_zoo  # noqa: F401
except ImportError as _e:
    pytest.skip(f"unsloth_zoo unavailable: {_e}", allow_module_level=True)

_VENDORED = pathlib.Path(__file__).resolve().parents[1] / "unsloth_zoo" / "_vendored" / "fla"


def _cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _load_vendored_fla():
    from unsloth_zoo.temporary_patches.fla_vendor import _inject_vendored_fla, _vendored_injection_supported

    if not _vendored_injection_supported():
        pytest.skip("vendored fla kernels need CUDA + torch>=2.7 + triton>=3.3")
    injected, _ = _inject_vendored_fla()
    if not injected:
        pytest.skip("vendored fla injection failed on this host")
    import fla.ops.gated_delta_rule.chunk as chunk_mod
    assert chunk_mod.__file__.startswith(str(_VENDORED.resolve())), chunk_mod.__file__
    return chunk_mod


def test_norm_gate_bwd_allocates_dg_with_g_dtype_source():
    src = (_VENDORED / "modules" / "fused_norm_gate.py").read_text()
    tree = ast.parse(src)
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "layer_norm_gated_bwd")
    dg = [n for n in ast.walk(fn) if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "dg" for t in n.targets)]
    assert len(dg) == 1
    assert ast.unparse(dg[0].value) == "torch.empty_like(g)"


@pytest.mark.skipif(not _cuda_available(), reason="needs CUDA")
@pytest.mark.parametrize("D", [128, 1024])
@pytest.mark.parametrize("is_rms_norm", [False, True])
def test_norm_gated_mixed_dtype_dg(D, is_rms_norm):
    import torch
    import torch.nn.functional as F

    _load_vendored_fla()
    from fla.modules import fused_norm_gate

    torch.manual_seed(42)
    T = 64
    x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(T, D, device="cuda", dtype=torch.float32)
    do = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(D, device="cuda", dtype=torch.bfloat16)

    ref_x = x.float().requires_grad_(True)
    ref_g = g.clone().requires_grad_(True)
    if is_rms_norm:
        ref_norm = ref_x * torch.rsqrt(ref_x.square().mean(-1, keepdim=True) + 1e-5) * w.float()
    else:
        ref_norm = F.layer_norm(ref_x, (D,), w.float(), None, 1e-5)
    ref_dg, = torch.autograd.grad(ref_norm * F.silu(ref_g), (ref_g,), do.float())

    _, mean, rstd, residual_out = fused_norm_gate.layer_norm_gated_fwd(
        x=x, g=g, weight=w, bias=None, eps=1e-5, residual_dtype=torch.float32, is_rms_norm=is_rms_norm,
    )
    _, dg, *_ = fused_norm_gate.layer_norm_gated_bwd(
        dy=do, x=residual_out, g=g, weight=w, bias=None, eps=1e-5, mean=mean, rstd=rstd,
        is_rms_norm=is_rms_norm, x_dtype=x.dtype,
    )
    assert dg.dtype == torch.float32, dg.dtype
    rel = ((dg - ref_dg).norm() / ref_dg.norm()).item()
    assert rel < 5e-4, rel
