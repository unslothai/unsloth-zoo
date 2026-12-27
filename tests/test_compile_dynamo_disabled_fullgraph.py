# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch

from unsloth_zoo.temporary_patches import utils as u

pytestmark = pytest.mark.usefixtures("compile_enabled")


@pytest.fixture(autouse = True)
def clear_checkpoint_markers():
    # Left set, these markers make later tests re-raise on the recompile limit.
    yield
    u._PACKED_COMPILED_IN_CHECKPOINT = False
    u._COMPILED_OK_LABELS.clear()


@pytest.fixture
def dynamo_off():
    prev = torch._dynamo.config.disable
    torch._dynamo.config.disable = True
    try:
        yield
    finally:
        torch._dynamo.config.disable = prev


def _add_one(x):
    return x + 1


def _counting_fn():
    """Fresh code object: torch skip marks attach to the code."""
    calls = []
    src = {}
    exec("def f(x):\n    calls.append(1)\n    return x + 1\n", {"calls": calls}, src)
    return src["f"], calls


def _checkpointed_wrapper():
    calls = []
    src = {}
    exec("def block(x, w):\n"
         "    calls.append(1)\n"
         "    return torch.nn.functional.layer_norm(x @ w, (w.shape[-1],)).sin()\n",
         {"calls": calls, "torch": torch}, src)
    return u.torch_compile_with_fallback(fullgraph = True)(src["block"]), calls


def _pack(wrapped):
    from torch.utils.checkpoint import checkpoint
    torch.manual_seed(0)
    x = torch.randn(4, 8, requires_grad = True)
    w = torch.randn(8, 8, requires_grad = True)
    return checkpoint(wrapped, x, w, use_reentrant = False), w



def test_decorated_before_disabling_runs_eagerly_and_exactly_once():
    fn, calls = _counting_fn()
    wrapped = u.torch_compile_with_fallback(fullgraph = True)(fn)
    prev = torch._dynamo.config.disable
    torch._dynamo.config.disable = True
    try:
        del calls[:]
        got = wrapped(torch.zeros(3))
    finally:
        torch._dynamo.config.disable = prev
    assert torch.equal(got, torch.ones(3))
    assert len(calls) == 1


def test_decorated_while_disabled_runs_eagerly_and_exactly_once(dynamo_off):
    fn, calls = _counting_fn()
    wrapped = u.torch_compile_with_fallback(fullgraph = True)(fn)
    del calls[:]
    got = wrapped(torch.zeros(3))
    assert torch.equal(got, torch.ones(3))
    assert len(calls) == 1


def test_a_flag_held_only_over_decoration_does_not_stick():
    fn, _ = _counting_fn()
    prev = torch._dynamo.config.disable
    torch._dynamo.config.disable = True
    try:
        wrapped = u.torch_compile_with_fallback(fullgraph = True)(fn)
    finally:
        torch._dynamo.config.disable = prev
    assert torch.equal(wrapped(torch.zeros(3)), torch.ones(3))
    assert wrapped._unsloth_fallback_state["compiler_off"] is False
    assert wrapped._unsloth_fallback_state["eager"] is False


def test_fullgraph_false_is_untouched(dynamo_off):
    wrapped = u.torch_compile_with_fallback(fullgraph = False)(_add_one)
    assert torch.equal(wrapped(torch.zeros(3)), torch.ones(3))


def test_a_real_graph_break_still_raises():
    def breaks(x):
        print("graph break")
        return x + 1
    wrapped = u.torch_compile_with_fallback(fullgraph = True)(breaks)
    with pytest.raises(Exception):
        wrapped(torch.zeros(3))


@pytest.mark.skipif(
    not hasattr(getattr(torch, "compiler", None), "set_stance"),
    reason = "torch.compiler.set_stance is new in torch 2.6; the floor is 2.4",
)
def test_the_force_eager_stance_is_left_to_torch():
    fn, calls = _counting_fn()
    wrapped = u.torch_compile_with_fallback(fullgraph = True)(fn)
    torch.compiler.set_stance("force_eager")
    try:
        del calls[:]
        got = wrapped(torch.zeros(3))
    finally:
        torch.compiler.set_stance("default")
    assert torch.equal(got, torch.ones(3))
    assert len(calls) == 1


def test_dynamo_tracing_disabled_reads_the_live_config():
    prev = torch._dynamo.config.disable
    try:
        torch._dynamo.config.disable = True
        assert u.dynamo_tracing_disabled() is True
        torch._dynamo.config.disable = False
        assert u.dynamo_tracing_disabled() is False
    finally:
        torch._dynamo.config.disable = prev


# Pack and recompute must agree on the flag; a per-call read caused CheckpointError.


@pytest.mark.parametrize("disabled", [True, False])
def test_a_checkpointed_step_runs_with_the_compiler_either_way(disabled):
    prev = torch._dynamo.config.disable
    torch._dynamo.config.disable = disabled
    try:
        wrapped, calls = _checkpointed_wrapper()
        del calls[:]
        out, w = _pack(wrapped)
        out.sum().backward()
    finally:
        torch._dynamo.config.disable = prev
    assert w.grad is not None
    if disabled:
        assert len(calls) == 2


def test_the_snapshot_survives_a_flip_between_a_forward_and_its_backward():
    prev = torch._dynamo.config.disable
    torch._dynamo.config.disable = True
    try:
        wrapped, _ = _checkpointed_wrapper()
        out, w = _pack(wrapped)
        torch._dynamo.config.disable = False
        out.sum().backward()
    finally:
        torch._dynamo.config.disable = prev
    assert w.grad is not None


def test_two_outstanding_packs_of_one_wrapper_agree():
    prev = torch._dynamo.config.disable
    torch._dynamo.config.disable = True
    try:
        wrapped, _ = _checkpointed_wrapper()
        first, w1 = _pack(wrapped)
        torch._dynamo.config.disable = False
        second, w2 = _pack(wrapped)
        (first.sum() + second.sum()).backward()
    finally:
        torch._dynamo.config.disable = prev
    assert w1.grad is not None and w2.grad is not None


def test_a_completed_checkpointed_step_leaves_no_state_to_expire():
    prev = torch._dynamo.config.disable
    torch._dynamo.config.disable = False
    try:
        wrapped, _ = _checkpointed_wrapper()
        out, w = _pack(wrapped)
        out.sum().backward()
        assert w.grad is not None
        torch._dynamo.config.disable = True
        assert wrapped._unsloth_fallback_state["compiler_off"] is False
        assert wrapped._unsloth_fallback_state["eager"] is False
    finally:
        torch._dynamo.config.disable = prev


def test_a_nested_wrapper_is_traceable_after_running_eager():
    # An outer fullgraph trace must not reach the pybind checkpoint-hook probe.
    def inner(x):
        return x * 2
    wrapped = u.torch_compile_with_fallback(fullgraph = True)(inner)
    prev = torch._dynamo.config.disable
    torch._dynamo.config.disable = True
    try:
        wrapped(torch.zeros(3))
    finally:
        torch._dynamo.config.disable = prev

    def outer(x):
        return wrapped(x) + 1
    assert torch.equal(
        torch.compile(outer, fullgraph = True)(torch.zeros(3)), torch.ones(3),
    )
