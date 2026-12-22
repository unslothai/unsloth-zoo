# SPDX-License-Identifier: AGPL-3.0-only
"""The MoE routing op leaves a compiled trace only while MOE_ROUTING_OP_UNUSED is set, which no code here sets."""
import pytest
import torch
import torch.utils.checkpoint as ck

from unsloth_zoo import gradient_checkpointing as gc


class _Routed(torch.nn.Module):
    def forward(self, logits, index, weights):
        logits = gc.moe_checkpoint_router_logits(self, logits)
        index, weights = gc.moe_checkpoint_routing(self, index, weights)
        return weights * (index + 1) + logits.sum()


def _inputs():
    logits = torch.rand(6, 4, requires_grad = True)
    # Distinct ids, as top-k gives.
    return logits, logits.detach().topk(2, dim = -1).indices, torch.rand(6, 2, requires_grad = True)


@pytest.fixture(autouse = True)
def flag():
    yield gc.MOE_ROUTING_OP_UNUSED
    gc.MOE_ROUTING_OP_UNUSED[0] = False


@pytest.fixture
def compiled():
    """The compiled module and, for every call, how many routing ops the graph it ran holds."""
    traced, ran = [], []

    def backend(gm, example_inputs):
        ops = sum("moe_checkpoint_route" in str(n.target) for n in gm.graph.nodes)
        traced.append(ops)
        return lambda *args: ran.append(ops) or gm(*args)

    return torch.compile(_Routed().train(), backend = backend, fullgraph = True), traced, ran


def test_the_op_stays_in_every_trace_by_default(compiled):
    fn, traced, ran = compiled
    assert gc.MOE_ROUTING_OP_UNUSED == [False]
    for _ in range(2):
        fn(*_inputs()).sum().backward()
    assert traced == [2] and ran == [2, 2]


def test_the_flag_selects_a_trace_without_the_op(flag, compiled):
    fn, traced, ran = compiled
    logits, index, weights = _inputs()
    want = torch.autograd.grad(fn(logits, index, weights).sum(), (logits, weights))
    flag[0] = True
    got = torch.autograd.grad(fn(logits, index, weights).sum(), (logits, weights))
    assert traced == [2, 0] and all(map(torch.equal, got, want))
    # A later call that needs the op gets it back: the flag is part of what the compiled code checks.
    flag[0] = False
    fn(logits, index, weights)
    assert traced == [2, 0] and ran == [2, 0, 2]


def test_a_no_grad_trace_keeps_the_op(flag, compiled):
    fn, traced, _ = compiled
    flag[0] = True
    with torch.no_grad():
        fn(*_inputs())
    assert traced == [2]


def test_unused_only_in_a_grad_call_without_a_checkpoint():
    # torch < 2.8 cannot tell its non-reentrant checkpoint: never unused there.
    assert gc.moe_routing_op_unused() is hasattr(torch._C._autograd, "_top_saved_tensors_default_hooks")
    with torch.no_grad():
        assert not gc.moe_routing_op_unused()
    inside = []
    ck.checkpoint(
        lambda x: inside.append(gc.moe_routing_op_unused()) or x * x,
        torch.rand(2, requires_grad = True), use_reentrant = False,
    ).sum().backward()
    assert inside == [False, False]   # the forward and its recompute


def test_unused_is_false_in_an_unsloth_checkpoint_replay():
    inside = []
    x = torch.rand(2, requires_grad = True)

    def layer(hidden):
        inside.append((torch.is_grad_enabled(), gc.moe_routing_op_unused()))
        return (hidden * hidden,)

    gc.unsloth_gradient_checkpoint(layer, x, use_reentrant = True)[0].sum().backward()
    assert (True, False) in inside and not any(unused for _, unused in inside)
