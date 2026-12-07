# SPDX-License-Identifier: AGPL-3.0-only
"""transformers 5.3 to 5.22 registers `transformers::grouped_mm_fallback` with a Python backward looping over
`offs.tolist()`: a compiled backward fails under fullgraph and falls back to eager otherwise. With the patch the
backward is opaque and compiled training must match eager."""
import pytest
import torch


def _fwd_impl(input, weight, offs):
    out = torch.zeros(input.size(0), weight.size(2), device = input.device, dtype = input.dtype)
    start = 0
    for i, end in enumerate(offs.tolist()):
        if start == end:
            continue
        torch.mm(input[start:end], weight[i], out = out[start:end])
        start = end
    return out


def _fwd_fake(input, weight, offs):
    return torch.empty(input.size(0), weight.size(2), device = input.device, dtype = input.dtype)


def _setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], inputs[1])
    ctx.offs = inputs[2]


def _python_backward(ctx, grad_output):
    input, weight = ctx.saved_tensors
    grad_input, grad_weight = torch.zeros_like(input), torch.zeros_like(weight)
    start = 0
    for i, end in enumerate(ctx.offs.tolist()):
        if start == end:
            continue
        torch.mm(grad_output[start:end], weight[i].T, out = grad_input[start:end])
        torch.mm(input[start:end].T, grad_output[start:end], out = grad_weight[i])
        start = end
    return grad_input, grad_weight, None


def _has(ns, name):
    return hasattr(getattr(torch.ops, ns), name)


@pytest.fixture(scope = "module")
def fallback_op():
    try:
        import transformers.integrations.moe  # noqa: F401
    except Exception:
        pass
    if _has("transformers", "grouped_mm_fallback_backward"):
        pytest.skip(reason = "transformers >= 5.23 already ships an opaque grouped_mm fallback backward")
    if not _has("transformers", "grouped_mm_fallback"):
        # Replica of the transformers 5.3 - 5.22 registration, for transformers without the op.
        torch.library.custom_op(
            "transformers::grouped_mm_fallback", _fwd_impl, mutates_args = (),
            schema = "(Tensor input, Tensor weight, Tensor offs) -> Tensor",
        )
        torch.library.register_fake("transformers::grouped_mm_fallback", _fwd_fake)
        torch.library.register_autograd("transformers::grouped_mm_fallback", _python_backward, setup_context = _setup)
    from unsloth_zoo.temporary_patches.grouped_mm_fallback_backward import (
        patch_transformers_grouped_mm_fallback_backward,
    )
    assert patch_transformers_grouped_mm_fallback_backward() is True
    assert patch_transformers_grouped_mm_fallback_backward() is True  # idempotent
    return torch.ops.transformers.grouped_mm_fallback


def _experts(x, w_up, w_down, expert_ids, op):
    ids, perm = torch.sort(expert_ids)
    xs = x[perm]
    counts = torch.histc(ids.float(), bins = w_up.shape[0], min = 0, max = w_up.shape[0] - 1)
    offs = torch.cumsum(counts, dim = 0, dtype = torch.int32)
    h = torch.nn.functional.silu(op(xs, w_up, offs))
    out = op(h, w_down, offs)
    return torch.zeros_like(out).index_copy(0, perm, out)


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("fullgraph,dynamic", [(True, True), (False, None)])
def test_compiled_backward_matches_eager(fallback_op, backend, fullgraph, dynamic):
    torch._dynamo.reset()
    torch.manual_seed(0)
    E, H, D = 4, 8, 16
    w_up = torch.randn(E, H, D, requires_grad = True)
    w_down = torch.randn(E, D, H, requires_grad = True)
    compiled = torch.compile(_experts, backend = backend, fullgraph = fullgraph, dynamic = dynamic)
    torch._dynamo.utils.counters.clear()
    for step, n in enumerate((24, 24, 40)):
        x = torch.randn(n, H, requires_grad = True)
        expert_ids = torch.randint(0, E, (n,))
        expert_ids[: n // 4] = 1  # expert 3 may get zero rows: the empty-group branch must work traced too
        expert_ids[expert_ids == 3] = 2
        grads = []
        for fn in (_experts, compiled):
            for t in (x, w_up, w_down):
                t.grad = None
            fn(x, w_up, w_down, expert_ids, fallback_op).square().mean().backward()
            grads.append([t.grad.clone() for t in (x, w_up, w_down)])
        for a, b in zip(*grads):
            torch.testing.assert_close(b, a, rtol = 1e-5, atol = 1e-6)
    counters = torch._dynamo.utils.counters
    assert sum(counters["graph_break"].values()) == 0
    # Unpatched, a non-fullgraph compile reports no graph break but compiles nothing (whole frame runs eagerly).
    assert counters["stats"]["unique_graphs"] >= 1
    assert counters["frames"]["total"] == counters["frames"]["ok"]


def test_patch_points_backward_at_opaque_op(fallback_op):
    from torch._dynamo.backends.common import aot_autograd
    assert _has("unsloth_zoo", "grouped_mm_fallback_backward")
    seen = []

    def bw(gm, example_inputs):
        seen.extend(str(n.target) for n in gm.graph.nodes if n.op == "call_function")
        return gm

    backend = aot_autograd(fw_compiler = lambda gm, _: gm, bw_compiler = bw)
    torch._dynamo.reset()
    x = torch.randn(6, 4, requires_grad = True)
    w = torch.randn(2, 4, 3, requires_grad = True)
    offs = torch.tensor([2, 6], dtype = torch.int32)
    fn = torch.compile(lambda x, w, offs: fallback_op(x, w, offs), backend = backend, fullgraph = True)
    fn(x, w, offs).sum().backward()
    assert any("unsloth_zoo.grouped_mm_fallback_backward" in t for t in seen), seen
    assert not any("tolist" in t or "_local_scalar_dense" in t for t in seen), seen
