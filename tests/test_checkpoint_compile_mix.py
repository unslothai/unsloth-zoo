# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from unsloth_zoo.temporary_patches import utils as U


# aot_eager: inductor's C++ codegen fails once an earlier test touched its config.
_BACKEND = "aot_eager"


def _norm(w, x, k):
    # k is a plain int, so Dynamo specialises on it and every block recompiles.
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w * (1.0 + 0.0 * k)


class _Block(nn.Module):
    def __init__(self, d, fn, k):
        super().__init__()
        self.a = nn.Linear(d, d)
        self.b = nn.Linear(d, d)
        self.w = nn.Parameter(torch.ones(d))
        self.fn = fn
        self.k = k

    def forward(self, x):
        x = self.a(x).relu()
        x = self.fn(self.w, x, self.k)
        return self.b(x)


def _run_checkpointed_step(fn, n_blocks = 6, d = 16):
    torch.manual_seed(0)
    blocks = nn.ModuleList([_Block(d, fn, k) for k in range(n_blocks)])
    x = torch.randn(2, 4, d, requires_grad = True)
    h = x
    for block in blocks:
        h = checkpoint(block, h, use_reentrant = False)
    h.sum().backward()


def _reset_dynamo(limit):
    import torch._dynamo as dynamo
    dynamo.reset()
    for name in ("recompile_limit", "cache_size_limit"):
        if hasattr(dynamo.config, name):
            setattr(dynamo.config, name, limit)
    for name in ("accumulated_recompile_limit", "accumulated_cache_size_limit"):
        if hasattr(dynamo.config, name):
            setattr(dynamo.config, name, limit)


@pytest.fixture
def dynamo_limits():
    import torch._dynamo as dynamo
    names = ("recompile_limit", "cache_size_limit",
             "accumulated_recompile_limit", "accumulated_cache_size_limit")
    saved = {n: getattr(dynamo.config, n) for n in names
             if hasattr(dynamo.config, n)}
    n_wrappers = len(U._EAGER_FALLBACK_WRAPPERS)
    saved_states = [(_w, dict(_w._unsloth_fallback_state))
                    for _w in (_r() for _r in U._EAGER_FALLBACK_WRAPPERS)
                    if _w is not None]
    saved_global = U._GLOBAL_BUMPS
    saved_orig = dict(U._ORIGINAL_RECOMPILE_LIMITS)
    saved_bumped = {k: {kk: list(vv) for kk, vv in v.items()}
                    for k, v in U._BUMPED_RECOMPILE_LIMITS.items()}
    # The give-up decision is kept by LABEL, and every test here reuses "test_norm".
    U._LATCHED_EAGER_LABELS.discard("test_norm")
    U._PENDING_EAGER_LABELS.discard("test_norm")
    try:
        yield
    finally:
        for n, v in saved.items():
            setattr(dynamo.config, n, v)
        # Process-wide registry: truncating past the mark deregistered gemma/gemma4/qwen3.
        _tail = [_r for _r in U._EAGER_FALLBACK_WRAPPERS[n_wrappers:]
                 if _r() is not None]
        del U._EAGER_FALLBACK_WRAPPERS[n_wrappers:]
        U._EAGER_FALLBACK_WRAPPERS.extend(_tail)
        for _w, _st in saved_states:
            _w._unsloth_fallback_state.clear()
            _w._unsloth_fallback_state.update(_st)
        U._GLOBAL_BUMPS = saved_global
        U._ORIGINAL_RECOMPILE_LIMITS.clear()
        U._ORIGINAL_RECOMPILE_LIMITS.update(saved_orig)
        U._BUMPED_RECOMPILE_LIMITS.clear()
        U._BUMPED_RECOMPILE_LIMITS.update(saved_bumped)
        dynamo.reset()


@pytest.mark.skipif(
    not U._recompile_limit_errors(),
    reason = "this torch has no recompile-limit exception to raise",
)
def test_exhausted_recompile_cache_does_not_break_the_backward(dynamo_limits):
    _reset_dynamo(2)
    compiled = torch.compile(_norm, fullgraph = True, dynamic = False,
                             backend = _BACKEND)
    fn = U._fall_back_to_eager_on_recompile_limit(compiled, _norm, "test_norm")

    _run_checkpointed_step(fn)

    state = fn._unsloth_fallback_state
    assert state["pending_eager"], "the cache should have run out at all"
    assert not state["eager"], "the switch must wait for the step boundary"


@pytest.mark.skipif(
    not U._recompile_limit_errors(),
    reason = "this torch has no recompile-limit exception to raise",
)
@pytest.mark.skipif(
    U._in_non_reentrant_checkpoint() is None,
    reason = "torch < 2.8 cannot report whether a checkpoint region is live",
)
def test_a_spent_budget_ends_the_step_instead_of_flipping_mid_region(dynamo_limits):
    """Eager after compiled packing aborts backward or may silently return wrong grads."""
    _reset_dynamo(2)
    compiled = torch.compile(_norm, fullgraph = True, dynamic = False,
                             backend = _BACKEND)
    fn = U._fall_back_to_eager_on_recompile_limit(compiled, _norm, "test_norm")

    real_bump = U._bump_recompile_limits
    U._bump_recompile_limits = lambda *a, **k: False
    try:
        with pytest.raises(U._recompile_limit_errors()):
            _run_checkpointed_step(fn)
    finally:
        U._bump_recompile_limits = real_bump

    state = fn._unsloth_fallback_state
    assert state["eager"], "the wrapper must latch so the retry is consistent"
    assert state["bumps"] == 0, "no budget was borrowed"

    # torch holds _checkpoint_hook open across the yield, so the raise leaves it installed.
    U.apply_pending_eager_fallbacks()
    def plain(x): return torch.nn.functional.softmax(x * 2, dim = -1)
    checkpoint(plain, torch.randn(4, 4, requires_grad = True),
               use_reentrant = False).sum().backward()


def test_the_pre_2_8_fallback_answers_the_same_as_the_accessor():
    """torch 2.4 to 2.7 lack the accessor, so the frame walk must agree with it."""
    assert U._walk_for_checkpoint_frame() is False, "outside any region"

    seen = []
    def probe(x):
        seen.append((U._in_non_reentrant_checkpoint(), U._walk_for_checkpoint_frame()))
        return torch.nn.functional.softmax(x * 2, dim = -1)

    for reentrant, expected in ((False, True), (True, False)):
        seen.clear()
        x = torch.randn(4, 4, requires_grad = True)
        checkpoint(probe, x, use_reentrant = reentrant).sum().backward()
        assert seen, "the probe never ran"
        for accessor, walked in seen:
            assert walked is expected, f"use_reentrant={reentrant}: {walked}"
            if accessor is not None:
                assert accessor == walked, "the two disagree"


def test_a_user_hook_on_top_does_not_hide_the_region():
    seen = []
    def probe(x):
        seen.append(U._in_non_reentrant_checkpoint())
        return torch.nn.functional.softmax(x * 2, dim = -1)

    def with_user_hook(x):
        with torch.autograd.graph.save_on_cpu():
            return probe(x)

    x = torch.randn(4, 4, requires_grad = True)
    checkpoint(with_user_hook, x, use_reentrant = False).sum().backward()
    assert seen and all(s is True for s in seen), seen


def test_a_reentrant_region_does_not_hide_an_outer_non_reentrant_one():
    seen = []
    def probe(x):
        seen.append((U._in_non_reentrant_checkpoint(), U._walk_for_checkpoint_frame()))
        return torch.nn.functional.softmax(x * 2, dim = -1)

    def outer(x):
        return checkpoint(probe, x, use_reentrant = True)

    x = torch.randn(4, 4, requires_grad = True)
    checkpoint(outer, x, use_reentrant = False).sum().backward()
    assert seen, "the probe never ran"
    assert any(walked for _, walked in seen), f"outer region missed: {seen}"
    for accessor, walked in seen:
        if accessor is not None:
            assert accessor == walked, f"the two disagree: {seen}"


def test_an_older_torch_falls_through_to_the_frame_walk():
    seen = []
    def probe(x):
        seen.append(U._in_non_reentrant_checkpoint())
        return torch.nn.functional.softmax(x * 2, dim = -1)

    real = U._saved_tensor_hook_accessor
    U._saved_tensor_hook_accessor = lambda: None
    try:
        assert U._in_non_reentrant_checkpoint() is False, "outside any region"
        for reentrant, expected in ((False, True), (True, False)):
            seen.clear()
            x = torch.randn(4, 4, requires_grad = True)
            checkpoint(probe, x, use_reentrant = reentrant).sum().backward()
            assert seen and all(s is expected for s in seen), \
                f"use_reentrant={reentrant}: {seen}"
    finally:
        U._saved_tensor_hook_accessor = real


@pytest.mark.skipif(
    not U._recompile_limit_errors(),
    reason = "this torch has no recompile-limit exception to raise",
)
def test_a_spent_budget_still_falls_back_outside_a_checkpoint(dynamo_limits):
    _reset_dynamo(2)
    compiled = torch.compile(_norm, fullgraph = True, dynamic = False,
                             backend = _BACKEND)
    fn = U._fall_back_to_eager_on_recompile_limit(compiled, _norm, "test_norm")

    real_bump = U._bump_recompile_limits
    U._bump_recompile_limits = lambda *a, **k: False
    try:
        torch.manual_seed(0)
        w = torch.randn(16, requires_grad = True)
        for k in range(8):
            fn(w, torch.randn(2, 4, 16), k).sum().backward()
    finally:
        U._bump_recompile_limits = real_bump

    assert fn._unsloth_fallback_state["eager"], "it should have run out at all"


@pytest.mark.skipif(
    not U._recompile_limit_errors(),
    reason = "this torch has no recompile-limit exception to raise",
)
def test_pending_switch_is_applied_at_the_step_boundary(dynamo_limits):
    _reset_dynamo(2)
    compiled = torch.compile(_norm, fullgraph = True, dynamic = False,
                             backend = _BACKEND)
    fn = U._fall_back_to_eager_on_recompile_limit(compiled, _norm, "test_norm")
    _run_checkpointed_step(fn)
    assert fn._unsloth_fallback_state["pending_eager"]

    assert U.apply_pending_eager_fallbacks() >= 1
    assert fn._unsloth_fallback_state["eager"]
    assert not fn._unsloth_fallback_state["pending_eager"]

    assert U.apply_pending_eager_fallbacks() == 0
    _run_checkpointed_step(fn)


@pytest.mark.skipif(
    U._saved_tensor_hook_accessor() is None,
    reason = "torch < 2.8 cannot report whether the hooks are still installed",
)
def test_settlement_retries_until_the_generator_is_actually_collected():
    import gc

    def boom(x):
        raise RuntimeError("give up")

    saved = U._RAISED_INSIDE_CHECKPOINT
    abandoned = None
    try:
        try:
            checkpoint(boom, torch.randn(4, 4, requires_grad = True),
                       use_reentrant = False)
        except RuntimeError as exc:
            cycle = {"exc": exc}
            cycle["self"] = cycle
            U._RAISED_INSIDE_CHECKPOINT = True
            # torch 2.13: gen.throw unwinds; older torch abandons it, which the retry covers.
            abandoned = U._in_non_reentrant_checkpoint() is True
            U.apply_pending_eager_fallbacks()
            if abandoned:
                assert U._in_non_reentrant_checkpoint() is True, "hooks already gone"

        if not abandoned:
            assert U._RAISED_INSIDE_CHECKPOINT is False, \
                "nothing was left installed, so the first boundary had to settle"
            assert U._in_non_reentrant_checkpoint() is False
            return

        del cycle
        assert U._in_non_reentrant_checkpoint() is True, "refcounting freed it"

        U.apply_pending_eager_fallbacks()
        assert U._in_non_reentrant_checkpoint() is False, \
            "the abandoned generator was never settled"
    finally:
        U._RAISED_INSIDE_CHECKPOINT = saved
        U._CHECKPOINT_SETTLE_ATTEMPTS = 0
        gc.collect()


def test_apply_pending_is_a_no_op_without_a_pending_switch(dynamo_limits):
    fn = U._fall_back_to_eager_on_recompile_limit(
        lambda *a, **k: None, lambda *a, **k: None, "untriggered",
    )
    if not hasattr(fn, "_unsloth_fallback_state"):
        pytest.skip("no fallback wrapper on this torch")
    assert U.apply_pending_eager_fallbacks() == 0
    assert not fn._unsloth_fallback_state["eager"]


def test_bump_recompile_limits_raises_whichever_names_torch_uses(dynamo_limits):
    import torch._dynamo as dynamo
    names = [n for n in ("recompile_limit", "cache_size_limit")
             if hasattr(dynamo.config, n)]
    assert names, "no recompile limit on this torch at all"
    before = getattr(dynamo.config, names[0])
    assert U._bump_recompile_limits(7)
    assert getattr(dynamo.config, names[0]) == before + 7


def test_the_packed_marker_does_not_survive_the_step():
    U._PACKED_COMPILED_IN_CHECKPOINT = True
    U.apply_pending_eager_fallbacks()
    assert U._PACKED_COMPILED_IN_CHECKPOINT is False


def _sequential_walk(segments, use_reentrant):
    from torch.utils.checkpoint import checkpoint_sequential

    seen = []

    class Probe(nn.Module):
        def forward(self, x):
            seen.append(U._walk_for_checkpoint_frame())
            return x * 1.0

    modules = [Probe() for _ in range(4)]
    x = torch.randn(2, 2, requires_grad = True)
    checkpoint_sequential(modules, segments, x, use_reentrant = use_reentrant)
    return seen


def test_a_reentrant_sequential_is_not_read_as_a_non_reentrant_region():
    """checkpoint_sequential's closure is named forward, like CheckpointFunction's."""
    assert _sequential_walk(2, True) == [False] * 4


def test_the_last_sequential_segment_is_outside_every_region():
    assert _sequential_walk(2, False) == [True, True, False, False]


def _disabled_hook_error():
    import torch._dynamo.exc as exc
    cls = getattr(exc, "Unsupported", None)
    if cls is None:
        pytest.skip("this torch has no torch._dynamo.exc.Unsupported")
    try:
        return cls(
            "Skip calling `torch.compiler.disable()`d function\n"
            "  Explanation: Skip calling function `requires_grad_pre_hook` "
            "since it was wrapped with `torch.compiler.disable`\n"
            "  Hint: Remove the `torch.compiler.disable` call"
        )
    except Exception:
        pytest.skip("Unsupported cannot be constructed on this torch")


@pytest.fixture
def hook_label():
    label = "test_disabled_hook_under_checkpoint"
    for s in (U._LATCHED_EAGER_LABELS, U._PENDING_EAGER_LABELS,
              U._RECENT_EAGER_LABELS, U._COMPILED_OK_LABELS):
        s.discard(label)
    packed = U._PACKED_COMPILED_IN_CHECKPOINT
    yield label
    for s in (U._LATCHED_EAGER_LABELS, U._PENDING_EAGER_LABELS,
              U._RECENT_EAGER_LABELS, U._COMPILED_OK_LABELS):
        s.discard(label)
    U._PACKED_COMPILED_IN_CHECKPOINT = packed
    U._RAISED_INSIDE_CHECKPOINT = False
    U._CHECKPOINT_SETTLE_ATTEMPTS = 0


@pytest.mark.skipif(
    U._in_non_reentrant_checkpoint() is None,
    reason = "torch < 2.8 cannot report whether a checkpoint region is live",
)
def test_a_disabled_hook_does_not_flip_a_region_that_packed_compiled(hook_label):
    calls = {"n": 0}

    def compiled(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return "compiled"
        raise _disabled_hook_error()

    fn = U._fall_back_to_eager_on_recompile_limit(
        compiled, lambda *a, **k: "eager", hook_label)

    def region(x):
        assert fn(x) == "compiled"
        return fn(x) * x

    with pytest.raises(Exception) as ei:
        checkpoint(region, torch.randn(4, 4, requires_grad = True),
                   use_reentrant = False)
    message = str(ei.value)
    assert "torch.compiler.disable" in message, message[:200]

    assert hook_label in U._LATCHED_EAGER_LABELS, "the flip must be recorded"
    assert hook_label in U._RECENT_EAGER_LABELS, "and as this step's evidence"
    assert U._RAISED_INSIDE_CHECKPOINT, "the abandoned region must be settled"
    assert fn._unsloth_fallback_state["eager"], "the retry has to be eager"

    # ei roots the traceback, keeping the abandoned generator and its hooks alive.
    del ei
    U.apply_pending_eager_fallbacks()
    assert U._in_non_reentrant_checkpoint() is False, "the region never closed"


@pytest.mark.skipif(
    U._in_non_reentrant_checkpoint() is None,
    reason = "torch < 2.8 cannot report whether a checkpoint region is live",
)
def test_a_disabled_hook_still_falls_back_when_nothing_packed_compiled(hook_label):
    def compiled(*args, **kwargs):
        raise _disabled_hook_error()

    fn = U._fall_back_to_eager_on_recompile_limit(
        compiled, lambda *a, **k: "eager", hook_label)

    out = checkpoint(lambda x: fn(x) and x * 2,
                     torch.randn(4, 4, requires_grad = True),
                     use_reentrant = False)
    out.sum().backward()
    assert fn._unsloth_fallback_state["eager"]
    assert not U._RAISED_INSIDE_CHECKPOINT, "nothing was stranded"


def test_a_disabled_hook_outside_any_region_is_unchanged(hook_label):
    def compiled(*args, **kwargs):
        raise _disabled_hook_error()
    fn = U._fall_back_to_eager_on_recompile_limit(
        compiled, lambda *a, **k: "eager", hook_label)
    assert fn() == "eager"
    assert not U._RAISED_INSIDE_CHECKPOINT
