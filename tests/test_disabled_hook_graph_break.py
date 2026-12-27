# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from unsloth_zoo.temporary_patches import utils as U  # noqa: E402


@pytest.fixture(autouse = True)
def _clear_latches():
    """The latch is process-global by label; every _wrap reuses TestMod."""
    for _s in (U._LATCHED_EAGER_LABELS, U._PENDING_EAGER_LABELS,
               U._RECENT_EAGER_LABELS, U._COMPILED_OK_LABELS):
        _s.discard("TestMod")
    # An earlier file's compiled pack would end the step, not fall back.
    _packed = U._PACKED_COMPILED_IN_CHECKPOINT
    U._PACKED_COMPILED_IN_CHECKPOINT = False
    yield
    for _s in (U._LATCHED_EAGER_LABELS, U._PENDING_EAGER_LABELS,
               U._RECENT_EAGER_LABELS, U._COMPILED_OK_LABELS):
        _s.discard("TestMod")
    U._PACKED_COMPILED_IN_CHECKPOINT = _packed


DISABLE_MSG = (
    "Skip calling `torch.compiler.disable()`d function\n"
    "  Explanation: Skip calling function "
    "`<function requires_grad_for_gradient_checkpointing.<locals>."
    "requires_grad_pre_hook at 0x7f00>` since it was wrapped with "
    "`torch.compiler.disable` (reason: None)\n"
    "  Hint: Remove the `torch.compiler.disable` call"
)



def test_it_recognises_our_own_disabled_hook():
    assert U._is_our_own_disabled_hook(RuntimeError(DISABLE_MSG))


_HOOK = ("<function requires_grad_for_gradient_checkpointing.<locals>."
         "requires_grad_pre_hook at 0x7f00>")

# Disabled-callable wording varies in torch >=2.4,<2.13; a miss kills the run.
_OLD_WORDING = f"call torch._dynamo.disable() wrapped function {_HOOK}"
_NEW_WORDING = (
    "Skip calling `torch.compiler.disable()`d function\n"
    f"  Explanation: Skip calling function `{_HOOK}` since it was wrapped "
    "with `torch.compiler.disable`\n"
    "  Hint: Remove the `torch.compiler.disable` call\n"
    f"\n  Developer debug context: {_HOOK}\n"
)


@pytest.mark.parametrize("versions,message", [
    ("2.4 / 2.5 / 2.6", _OLD_WORDING),
    ("2.7", _NEW_WORDING),
    ("2.8+", DISABLE_MSG),
])
def test_every_supported_torch_wording_is_recognised(versions, message):
    assert U._is_our_own_disabled_hook(RuntimeError(message)), versions
    def compiled(*a, **k):
        raise _unsupported(message)
    assert _wrap(compiled)() == "eager", versions


def test_an_ordinary_graph_break_is_not_matched():
    for text in (
        "Unsupported: call_function BuiltinVariable(print)",
        "Unsupported Tensor.requires_grad_() call",
        "Dynamo failed to trace a data-dependent branch",
        "graph break in user code",
    ):
        assert not U._is_our_own_disabled_hook(RuntimeError(text)), text


def test_a_mention_of_disable_alone_is_not_enough():
    assert not U._is_our_own_disabled_hook(
        RuntimeError("consider using torch.compiler.disable here"))
    assert not U._is_our_own_disabled_hook(
        RuntimeError("try torch._dynamo.disable() on this function"))


def test_an_unstringifiable_exception_does_not_crash():
    class Bad(Exception):
        def __str__(self):
            raise ValueError("nope")
    assert U._is_our_own_disabled_hook(Bad()) is False



def _wrap(compiled, eager=None):
    eager = eager or (lambda *a, **k: "eager")
    return U._fall_back_to_eager_on_recompile_limit(compiled, eager, "TestMod")


def _unsupported(msg):
    import torch._dynamo.exc as exc
    cls = getattr(exc, "Unsupported", None)
    if cls is None:
        pytest.skip("this torch has no torch._dynamo.exc.Unsupported")
    try:
        return cls(msg)
    except Exception:
        pytest.skip("Unsupported cannot be constructed on this torch")


def test_our_disabled_hook_falls_back_to_eager():
    def compiled(*a, **k):
        raise _unsupported(DISABLE_MSG)
    assert _wrap(compiled)() == "eager"


def test_the_fallback_latches():
    """No per-call retry: a checkpoint pack and recompute could diverge."""
    calls = {"n": 0}

    def compiled(*a, **k):
        calls["n"] += 1
        raise _unsupported(DISABLE_MSG)

    w = _wrap(compiled)
    w(); w(); w()
    assert calls["n"] == 1, "the compiler must not be re-entered after the latch"


def test_every_later_call_takes_the_same_path():
    outcomes = iter(["ok", "fail", "ok", "ok"])
    seen = []

    def compiled(*a, **k):
        which = next(outcomes)
        seen.append(which)
        if which == "fail":
            raise _unsupported(DISABLE_MSG)
        return "compiled"

    w = _wrap(compiled)
    assert w() == "compiled"
    assert w() == "eager"
    assert w() == "eager"
    assert w() == "eager"
    assert seen == ["ok", "fail"]


def test_it_warns_once_and_not_per_call(caplog):
    import logging

    def compiled(*a, **k):
        raise _unsupported(DISABLE_MSG)

    w = _wrap(compiled)
    with caplog.at_level(logging.WARNING):
        w(); w(); w(); w()
    warnings = [r for r in caplog.records if "eagerly" in r.getMessage()]
    assert len(warnings) == 1, [r.getMessage() for r in warnings]


def test_a_real_graph_break_still_raises():
    def compiled(*a, **k):
        raise _unsupported("Unsupported: call_function on a data-dependent value")
    with pytest.raises(Exception) as ei:
        _wrap(compiled)()
    assert "data-dependent" in str(ei.value)


def test_an_unrelated_exception_still_raises():
    def compiled(*a, **k):
        raise ValueError("something else entirely")
    with pytest.raises(ValueError):
        _wrap(compiled)()


def test_a_successful_compile_is_untouched():
    assert _wrap(lambda *a, **k: "compiled")() == "compiled"


def test_arguments_reach_the_eager_function():
    def compiled(*a, **k):
        raise _unsupported(DISABLE_MSG)
    w = _wrap(compiled, eager=lambda x, y=0: x + y)
    assert w(3, y=4) == 7


def test_the_recompile_limit_fallback_still_works():
    errs = U._recompile_limit_errors()
    if not errs:
        pytest.skip("no recompile-limit exceptions on this torch")

    def compiled(*a, **k):
        raise errs[0]("recompile_limit reached with fullgraph=True")
    assert _wrap(compiled)() == "eager"


def test_the_compiled_callable_stays_reachable():
    def compiled(*a, **k):
        return "compiled"
    compiled.get_compiler_config = lambda: {}
    w = _wrap(compiled)
    assert w._unsloth_compiled_func is compiled
    assert hasattr(w, "get_compiler_config")


def test_it_degrades_to_the_compiled_function_when_torch_offers_none_of_them():
    """Supported torch has _backend_compile_errors(), so mock all three."""
    import unittest.mock as mock
    with mock.patch.object(U, "_recompile_limit_errors", lambda: ()), \
         mock.patch.object(U, "_disabled_hook_graph_break_error", lambda: ()), \
         mock.patch.object(U, "_backend_compile_errors", lambda: ()):
        sentinel = object()
        assert U._fall_back_to_eager_on_recompile_limit(
            sentinel, lambda: None, "x") is sentinel


def test_backend_errors_alone_are_enough_to_keep_the_wrapper():
    import unittest.mock as mock
    if not U._backend_compile_errors():
        pytest.skip("this torch exposes no backend compile exception")
    with mock.patch.object(U, "_recompile_limit_errors", lambda: ()), \
         mock.patch.object(U, "_disabled_hook_graph_break_error", lambda: ()):
        sentinel = object()
        assert U._fall_back_to_eager_on_recompile_limit(
            sentinel, lambda: None, "x") is not sentinel


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
