# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Per-group grouped GEMM fallback under torch.compile: no-grad is one opaque op, grad keeps the guarded eager path."""

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from unsloth_zoo.temporary_patches import moe_utils as M

needs_op = pytest.mark.skipif(
    not (hasattr(torch, "library") and hasattr(torch.library, "custom_op")),
    reason = "torch without torch.library.custom_op keeps the compile-disabled loop",
)


def _case(dtype, transposed, w_dtype = None):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(13, 16, generator = g).to(dtype)
    w_dtype = w_dtype or dtype
    if transposed:  # HF stores the stacks [E, out, in]; Zoo passes the [E, in, out] view
        w = torch.randn(4, 8, 16, generator = g).to(w_dtype).transpose(-2, -1)
    else:
        w = torch.randn(4, 16, 8, generator = g).to(w_dtype)
    offsets = torch.tensor([3, 3, 9, 13], dtype = torch.int32)
    return x, w, offsets


def _breaks(fn, *args):
    torch._dynamo.reset()
    explained = torch._dynamo.explain(fn)(*args)
    return explained.graph_break_count, explained.graph_count


@needs_op
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_no_grad_call_compiles_without_graph_break(dtype, transposed, backend):
    x, w, offsets = _case(dtype, transposed)
    with torch.no_grad():
        assert _breaks(M._manual_grouped_mm, x, w, offsets) == (0, 1)
        want = M._manual_grouped_mm(x, w, offsets)
        torch._dynamo.reset()
        got = torch.compile(M._manual_grouped_mm, backend = backend, fullgraph = True)(x, w, offsets)
    assert got.dtype == want.dtype and got.shape == want.shape and torch.equal(got, want)


@needs_op
def test_frozen_experts_compile_without_graph_break():
    x, w, offsets = _case(torch.bfloat16, True)
    assert _breaks(M._grouped_mm_with_backward_fix, x, w, offsets) == (0, 1)


@needs_op
@pytest.mark.parametrize(
    "x_dtype,w_dtype",
    [(torch.float32, torch.float32), (torch.float32, torch.bfloat16), (torch.float64, torch.float64)],
)
def test_autocast_dtype_matches_eager(x_dtype, w_dtype):
    x, w, offsets = _case(x_dtype, False, w_dtype = w_dtype)
    with torch.no_grad(), torch.autocast("cpu", dtype = torch.bfloat16):
        want = M._manual_grouped_mm(x, w, offsets)
        torch._dynamo.reset()
        got = torch.compile(M._manual_grouped_mm, backend = "aot_eager", fullgraph = True)(x, w, offsets)
    expected = torch.float64 if x_dtype == torch.float64 else torch.bfloat16
    assert want.dtype == expected and got.dtype == want.dtype and torch.equal(got, want)


@needs_op
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_compiled_training_keeps_the_routing_guard_under_checkpoint_replay(backend, monkeypatch):
    # Pin the manual loop (it holds the guard); a working torch._grouped_mm would bypass it.
    monkeypatch.setattr(M, "_check_torch_grouped_mm_supported", lambda *args, **kwargs: False)
    monkeypatch.setattr(M, "_triton_grouped_mm_wanted", lambda *args, **kwargs: False)
    seen = {"n": 0}

    def region(x, w):
        seen["n"] += 1
        ends = [4, 8, 12] if seen["n"] == 1 else [4, 9, 12]
        return M._grouped_mm_with_backward_fix(x, w, torch.tensor(ends, dtype = torch.int32))

    torch._dynamo.reset()
    compiled = torch.compile(region, backend = backend)
    x = torch.randn(12, 8, requires_grad = True)
    w = torch.randn(3, 8, 6, requires_grad = True)
    out = checkpoint(compiled, x, w, use_reentrant = False)
    with pytest.raises(RuntimeError, match = "assigned tokens differently"):
        out.sum().backward()


@needs_op
def test_compiled_training_matches_eager():
    x, w, offsets = _case(torch.float32, False)

    def run(fn):
        xi, wi = x.clone().requires_grad_(), w.clone().requires_grad_()
        out = fn(xi, wi, offsets)
        (out * torch.linspace(-1, 1, out.shape[-1])).sum().backward()
        return out.detach(), xi.grad, wi.grad

    eager = run(M._manual_grouped_mm)
    torch._dynamo.reset()
    for got, want in zip(run(torch.compile(M._manual_grouped_mm, backend = "aot_eager")), eager):
        assert torch.equal(got, want)


def test_eager_call_is_unchanged():
    x, w, offsets = _case(torch.float32, False)
    x.requires_grad_()
    out = M._manual_grouped_mm(x, w, offsets)
    assert type(out.grad_fn).__name__.startswith("_ManualGroupedMM")
    with torch.no_grad():
        assert torch.equal(M._manual_grouped_mm(x, w, offsets), M._grouped_matmul_loop(x, w, offsets))


@needs_op
def test_no_grad_op_skips_the_routing_signature(monkeypatch):
    x, w, offsets = _case(torch.float32, False)
    calls = []
    real = M._routing_signature
    monkeypatch.setattr(M, "_routing_signature", lambda *a: calls.append(1) or real(*a))
    with torch.no_grad():
        torch._dynamo.reset()
        got = torch.compile(M._manual_grouped_mm, backend = "aot_eager", fullgraph = True)(x, w, offsets)
        assert torch.equal(got, M._grouped_matmul_loop(x, w, offsets))
    assert not calls


@needs_op
def test_autocast_casts_only_the_active_experts():
    # Casting the whole expert stack per call would be a regression.
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm.graph)
        return gm.forward

    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 16, generator = g)
    w = torch.randn(8, 16, 8, generator = g)
    offsets = torch.tensor([0, 0, 1, 1, 1, 1, 1, 1], dtype = torch.int32)
    torch._dynamo.reset()
    with torch.no_grad(), torch.autocast("cpu", dtype = torch.bfloat16):
        got = torch.compile(M._manual_grouped_mm, backend = backend, fullgraph = True)(x, w, offsets)
        want = M._manual_grouped_mm(x, w, offsets)
    assert torch.equal(got, want) and got.dtype == torch.bfloat16
    casts = [n for graph in graphs for n in graph.nodes if n.op == "call_method" and n.target in ("to", "type")]
    assert not casts, casts


@needs_op
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_empty_batch_under_autocast_matches_eager(backend, dynamic):
    w = torch.randn(4, 16, 8)

    def f(x, offsets):
        y = M._manual_grouped_mm(x, w, offsets)
        return y * 2, y.dtype == torch.bfloat16

    empty = (torch.randn(0, 16), torch.zeros(4, dtype = torch.int32))
    with torch.no_grad(), torch.autocast("cpu", dtype = torch.bfloat16):
        want, want_bf16 = f(*empty)
        torch._dynamo.reset()
        fn = torch.compile(f, backend = backend, dynamic = dynamic, fullgraph = True)
        if dynamic:
            fn(torch.randn(5, 16), torch.tensor([2, 3, 5, 5], dtype = torch.int32))
        got, got_bf16 = fn(*empty)
    assert got.shape == want.shape and got.dtype == want.dtype and got_bf16 == want_bf16


def test_float64_takes_the_loop_where_the_gpu_has_grouped_mm(monkeypatch):
    """torch._grouped_mm refuses float64, on the CPU of a machine with a GPU too."""
    monkeypatch.setattr(M, "_grouped_mm_supported_on", lambda device: True)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(13, 16, generator = g, dtype = torch.float64, requires_grad = True)
    w = torch.randn(4, 16, 8, generator = g, dtype = torch.float64, requires_grad = True)
    offsets = torch.tensor([3, 3, 9, 13], dtype = torch.int32)
    out = M._grouped_mm_with_backward_fix(x, w, offsets)
    want = torch.cat([x[s:e] @ w[i] for i, (s, e) in enumerate(((0, 3), (3, 3), (3, 9), (9, 13)))])
    assert out.dtype == torch.float64
    torch.testing.assert_close(out, want, rtol = 1e-14, atol = 1e-14)
    got = torch.autograd.grad(out.square().sum(), (x, w))
    for a, b in zip(got, torch.autograd.grad(want.square().sum(), (x, w))):
        torch.testing.assert_close(a, b, rtol = 1e-14, atol = 1e-14)
