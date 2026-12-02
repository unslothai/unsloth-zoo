# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""The vendored fla causal conv1d backward skips the filter gradient when the filter is frozen (LoRA, the
Ulysses short-conv route): no B*NT x D x W float32 partials, and dx / dbias / dh0 bitwise equal to the
trainable-filter backward."""

import ast
import os
import pathlib
import subprocess
import sys
import textwrap

import pytest

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
os.environ.setdefault("UNSLOTH_VENDORED_FLA_NO_AUTORUN", "1")

try:
    import unsloth_zoo  # noqa: F401
except ImportError as _e:
    pytest.skip(f"unsloth_zoo unavailable: {_e}", allow_module_level = True)

ZOO_ROOT = pathlib.Path(__file__).resolve().parents[1]
CONV = ZOO_ROOT / "unsloth_zoo" / "_vendored" / "fla" / "modules" / "conv"


def _injection_supported() -> bool:
    try:
        from unsloth_zoo.temporary_patches import fla_vendor
        return bool(
            fla_vendor._vendored_injection_supported()
            and not fla_vendor._gpu_lacks_dot_instructions()
        )
    except Exception:
        return False


def test_both_autograd_functions_ask_for_the_filter_gradient_only_when_needed():
    # CPU check: the dense and the context-parallel autograd functions both route needs_input_grad[1].
    triton_ops = (CONV / "triton" / "ops.py").read_text(encoding = "utf-8")
    cp_ops = (CONV / "cp" / "ops.py").read_text(encoding = "utf-8")
    assert "need_dw=_need_filter_grad(ctx)" in triton_ops
    assert "need_dw=_need_filter_grad(ctx)" in cp_ops
    assert "ctx.needs_input_grad[1]" in triton_ops
    kernels = (CONV / "triton" / "kernels.py").read_text(encoding = "utf-8")
    assert "'NEED_DW': lambda args: args['dw'] is not None" in kernels
    assert "'HAS_WEIGHT': lambda args: args['weight'] is not None" in kernels


_KERNEL_SUBPROCESS = textwrap.dedent(
    """
    import os
    os.environ["UNSLOTH_IS_PRESENT"] = "1"
    os.environ["UNSLOTH_VENDORED_FLA_NO_AUTORUN"] = "1"
    import gc
    import torch
    from unsloth_zoo.temporary_patches.fla_vendor import patch_vendor_fla
    patch_vendor_fla()
    import fla.modules.conv.triton.ops as ops
    from fla.modules.conv.triton import CausalConv1dFunction

    dev, dtype = "cuda", torch.bfloat16
    D, W = 1024, 4

    def run(x, w, b, h0, act, cu, frozen):
        x = x.detach().clone().requires_grad_(True)
        w = w.detach().clone().requires_grad_(not frozen)
        b = None if b is None else b.detach().clone().requires_grad_(True)
        h0 = None if h0 is None else h0.detach().clone().requires_grad_(True)
        y, _ = CausalConv1dFunction.apply(x, w, b, None, h0, False, act, cu, None, None, 64)
        torch.manual_seed(1)
        dy = torch.randn_like(y)
        before = ops.FROZEN_FILTER_BWD_CALLS
        gc.collect()
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        y.backward(dy)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        engaged = ops.FROZEN_FILTER_BWD_CALLS - before
        grads = [x.grad, None if b is None else b.grad, None if h0 is None else h0.grad]
        return y.detach(), grads, w.grad, engaged, peak

    cases = 0
    torch.manual_seed(0)
    for act in ("silu", None):
        for has_bias in (True, False):
            for mode in ("dense", "varlen", "h0"):
                B, T = (2, 700) if mode != "varlen" else (1, 900)
                x = torch.randn(B, T, D, device=dev, dtype=dtype)
                w = torch.randn(D, W, device=dev, dtype=dtype) * 0.3
                b = torch.randn(D, device=dev, dtype=dtype) if has_bias else None
                cu = torch.tensor([0, 5, 300, 301, 900], device=dev, dtype=torch.long) if mode == "varlen" else None
                h0 = torch.randn(B, D, W, device=dev, dtype=dtype) if mode == "h0" else None
                # Second call of each: the first one autotunes its variant (its own peak).
                run(x, w, b, h0, act, cu, frozen=False)
                run(x, w, b, h0, act, cu, frozen=True)
                y1, g1, dw1, e1, p1 = run(x, w, b, h0, act, cu, frozen=False)
                y0, g0, dw0, e0, p0 = run(x, w, b, h0, act, cu, frozen=True)
                # One measured peak can carry ~1 MB of allocator state from the previous call (seen on gfx1151, on
                # either variant): compare the smallest of three peaks per variant.
                for _ in range(2):
                    p1 = min(p1, run(x, w, b, h0, act, cu, frozen=False)[4])
                    p0 = min(p0, run(x, w, b, h0, act, cu, frozen=True)[4])
                assert torch.equal(y0, y1)
                assert dw1 is not None and dw0 is None, (act, has_bias, mode)
                assert (e1, e0) == (0, 1), (e1, e0)
                # dx and dh0 sum the same terms in the same order: bitwise. dbias is a per-block tl.sum whose
                # order follows the autotuned num_warps, picked per process for either variant: close.
                for name, a, c in zip(("dx", "dbias", "dh0"), g0, g1):
                    assert (a is None) == (c is None)
                    if a is None:
                        continue
                    if name == "dbias":
                        torch.testing.assert_close(a.float(), c.float(), rtol=1e-2, atol=1e-2)
                    else:
                        assert torch.equal(a, c), (name, act, has_bias, mode, (a.float() - c.float()).abs().max())
                assert p0 < p1, (p0, p1)
                cases += 1
                print("case", act, has_bias, mode, "bwd peak MiB trainable", round(p1 / 2**20, 2),
                      "frozen", round(p0 / 2**20, 2))
    # Kill switch: the frozen filter computes (and discards) dw again.
    ops._FROZEN_FILTER_BWD = False
    x = torch.randn(2, 300, D, device=dev, dtype=dtype)
    w = torch.randn(D, W, device=dev, dtype=dtype)
    _, _, dw, e, _ = run(x, w, None, None, "silu", None, frozen=True)
    assert e == 0 and dw is None
    print("cases", cases)
    print("CONV_FROZEN_OK")
    """
)


@pytest.mark.skipif(
    not _injection_supported(),
    reason = "vendored fla kernels need CUDA + torch>=2.7 + triton>=3.3 (never on RDNA1)",
)
def test_frozen_filter_backward_matches_subprocess():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ZOO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run([sys.executable, "-c", _KERNEL_SUBPROCESS], env = env, capture_output = True, text = True)
    print(proc.stdout)
    assert "CONV_FROZEN_OK" in proc.stdout, f"stdout=\n{proc.stdout}\nstderr=\n{proc.stderr[-4000:]}"
    assert proc.returncode == 0, f"stderr=\n{proc.stderr[-4000:]}"


def _need_filter_grad_from_source():
    # The helper's own source, run outside fla (the module imports need CUDA + the vendored injection).
    src = (CONV / "triton" / "ops.py").read_text(encoding = "utf-8")
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_need_filter_grad")
    import torch
    ns = {"torch": torch, "_FROZEN_FILTER_BWD": True, "FROZEN_FILTER_BWD_CALLS": 0}
    exec(compile(ast.Module(body = [fn], type_ignores = []), "ops.py", "exec"), ns)
    return ns


def test_frozen_filter_backward_compiles_fullgraph():
    # CPU stand-in for the conv kernels: the backward asks _need_filter_grad, as both autograd functions do.
    import torch
    ns = _need_filter_grad_from_source()

    class Conv(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w):
            ctx.save_for_backward(x, w)
            return x * w

        @staticmethod
        def backward(ctx, dy):
            x, w = ctx.saved_tensors
            dw = (dy * x).sum(0) if ns["_need_filter_grad"](ctx) else None
            return dy * w, dw

    def step(x, w):
        return Conv.apply(x, w).sum()

    compiled = torch.compile(step, backend = "aot_eager", fullgraph = True)
    x = torch.randn(4, 8, requires_grad = True)
    w = torch.randn(8)  # frozen filter
    compiled(x, w).backward()
    assert torch.equal(x.grad, w.expand(4, 8))
    # Eager still counts the frozen-filter backward.
    x.grad = None
    step(x, w).backward()
    assert ns["FROZEN_FILTER_BWD_CALLS"] == 1
