# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import contextlib
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unsloth_zoo.temporary_patches.utils import (  # noqa: E402
    _fall_back_to_eager_on_recompile_limit,
    _recompile_limit_errors,
)

import torch._dynamo.exc as _dynamo_exc  # noqa: E402

# Dynamo limit-error names differ across torch versions.
_LIMIT_ERROR = next(
    (
        e for e in (
            getattr(_dynamo_exc, n, None)
            for n in ("FailOnRecompileLimitHit", "RecompileLimitExceeded", "CacheLimitExceeded")
        )
        if isinstance(e, type) and issubclass(e, BaseException)
    ),
    None,
)

# Torch 2.4-2.6 have only cache_size_limit; config.patch raises on keys torch lacks.
_LIMIT_KEYS = (
    ("recompile_limit", "accumulated_recompile_limit")
    if hasattr(torch._dynamo.config, "recompile_limit")
    else ("cache_size_limit", "accumulated_cache_size_limit")
)

pytestmark = pytest.mark.skipif(
    _LIMIT_ERROR is None,
    reason = "this torch exposes no Dynamo recompile-limit exception",
)


@pytest.fixture(autouse = True)
def _an_unspent_recompile_budget():
    """The bump budget is process-wide; a leaked borrow makes later tests order-dependent."""
    utils = sys.modules["unsloth_zoo.temporary_patches.utils"]
    config = torch._dynamo.config
    # Save all names the bump writes, or the two budget views disagree after restore.
    limits = {key: getattr(config, key) for key in _PRISTINE_LIMITS}
    saved = (
        utils._GLOBAL_BUMPS,
        dict(utils._ORIGINAL_RECOMPILE_LIMITS),
        dict(utils._BUMPED_RECOMPILE_LIMITS),
        set(utils._LATCHED_EAGER_LABELS),
        set(utils._PENDING_EAGER_LABELS),
        set(utils._RECENT_EAGER_LABELS),
    )
    utils._GLOBAL_BUMPS = 0
    utils._ORIGINAL_RECOMPILE_LIMITS.clear()
    utils._BUMPED_RECOMPILE_LIMITS.clear()
    for key, value in _PRISTINE_LIMITS.items():
        setattr(config, key, value)
    try:
        yield
    finally:
        for key, value in limits.items():
            setattr(config, key, value)
        utils._GLOBAL_BUMPS = saved[0]
        for table, restored in (
            (utils._ORIGINAL_RECOMPILE_LIMITS, saved[1]),
            (utils._BUMPED_RECOMPILE_LIMITS, saved[2]),
        ):
            table.clear()
            table.update(restored)
        for labels, restored in (
            (utils._LATCHED_EAGER_LABELS, saved[3]),
            (utils._PENDING_EAGER_LABELS, saved[4]),
            (utils._RECENT_EAGER_LABELS, saved[5]),
        ):
            labels.clear()
            labels.update(restored)


def _pair(compiled_raises = None, calls = None):
    calls = calls if calls is not None else {"c": 0, "e": 0}

    def compiled(x):
        calls["c"] += 1
        if compiled_raises is not None:
            raise compiled_raises
        return x * 2

    def eager(x):
        """Eager docstring."""
        calls["e"] += 1
        return x * 2

    return compiled, eager, calls


def test_recompile_limit_falls_back_instead_of_raising():
    c, e, calls = _pair(_LIMIT_ERROR("recompile_limit reached"))
    w = _fall_back_to_eager_on_recompile_limit(c, e, "M.forward")
    assert w(3) == 6
    assert calls == {"c": 2, "e": 1}


def test_the_fallback_latches():
    """Latch rather than retry per call: pack and recompute run under different guards."""
    c, e, calls = _pair(_LIMIT_ERROR("recompile_limit reached"))
    w = _fall_back_to_eager_on_recompile_limit(c, e, "M.forward")
    for _ in range(5):
        assert w(1) == 2
    assert calls["c"] == 2, "the compiler must not be re-entered after the latch"
    assert calls["e"] == 5


def test_the_latch_is_per_wrapper_not_global():
    c1, e1, calls1 = _pair(_LIMIT_ERROR("recompile_limit reached"))
    c2, e2, calls2 = _pair()
    w1 = _fall_back_to_eager_on_recompile_limit(c1, e1, "A.forward")
    w2 = _fall_back_to_eager_on_recompile_limit(c2, e2, "B.forward")
    w1(1); w1(1)
    assert w2(5) == 10
    assert calls2 == {"c": 1, "e": 0}


def test_recompile_limit_exceeded_is_also_caught():
    RecompileLimitExceeded = getattr(_dynamo_exc, "RecompileLimitExceeded", None)
    if RecompileLimitExceeded is None:
        pytest.skip("this torch has no torch._dynamo.exc.RecompileLimitExceeded")
    c, e, _ = _pair(RecompileLimitExceeded("recompile_limit reached"))
    assert _fall_back_to_eager_on_recompile_limit(c, e, "M.forward")(4) == 8


def test_a_real_graph_break_still_raises():
    from torch._dynamo.exc import Unsupported
    c, e, calls = _pair(Unsupported("call_function BuiltinVariable"))
    w = _fall_back_to_eager_on_recompile_limit(c, e, "M.forward")
    with pytest.raises(Unsupported):
        w(1)
    assert calls["e"] == 0, "a graph break is a correctness signal, not a perf one"


def test_an_ordinary_error_still_raises():
    c, e, calls = _pair(ValueError("something is actually wrong"))
    w = _fall_back_to_eager_on_recompile_limit(c, e, "M.forward")
    with pytest.raises(ValueError):
        w(1)
    assert calls["e"] == 0


def test_compiled_path_is_used_when_nothing_goes_wrong():
    c, e, calls = _pair()
    w = _fall_back_to_eager_on_recompile_limit(c, e, "M.forward")
    assert w(5) == 10
    assert calls == {"c": 1, "e": 0}


def test_signature_and_metadata_survive():
    c, e, _ = _pair()
    w = _fall_back_to_eager_on_recompile_limit(c, e, "M.forward")
    import inspect
    assert list(inspect.signature(w).parameters) == ["x"]
    assert w.__doc__ == "Eager docstring."
    assert w.__wrapped__ is e


def test_unwrapping_still_reaches_the_eager_function():
    # patch_function unwraps get_compiler_config carriers via __wrapped__, so compiles must not nest.
    c, e, _ = _pair()
    c.get_compiler_config = lambda: {}
    w = _fall_back_to_eager_on_recompile_limit(c, e, "M.forward")
    assert hasattr(w, "get_compiler_config")
    assert w.__wrapped__ is e


def test_compiled_callable_stays_reachable():
    c, e, _ = _pair()
    w = _fall_back_to_eager_on_recompile_limit(c, e, "M.forward")
    assert w._unsloth_compiled_func is c


def test_no_wrapper_when_torch_exposes_no_such_errors(monkeypatch):
    import unsloth_zoo.temporary_patches.utils as u
    monkeypatch.setattr(u, "_recompile_limit_errors", lambda: ())
    monkeypatch.setattr(u, "_disabled_hook_graph_break_error", lambda: ())
    monkeypatch.setattr(u, "_backend_compile_errors", lambda: ())
    c, e, _ = _pair()
    assert u._fall_back_to_eager_on_recompile_limit(c, e, "M.forward") is c


def test_wrapper_is_added_for_the_graph_break_alone(monkeypatch):
    import unsloth_zoo.temporary_patches.utils as u
    monkeypatch.setattr(u, "_recompile_limit_errors", lambda: ())
    c, e, _ = _pair()
    if not u._disabled_hook_graph_break_error():
        pytest.skip("this torch has no torch._dynamo.exc.Unsupported")
    assert u._fall_back_to_eager_on_recompile_limit(c, e, "M.forward") is not c


def test_no_version_specific_dynamo_name_is_imported_at_module_level():
    src = Path(__file__).read_text(encoding = "utf-8")
    for name in ("FailOnRecompileLimitHit", "RecompileLimitExceeded", "CacheLimitExceeded"):
        assert f"import {name}" not in src, f"{name} must be looked up with getattr"


def test_the_dynamo_limit_keys_exist_on_this_torch():
    for key in _LIMIT_KEYS:
        assert hasattr(torch._dynamo.config, key), key


@pytest.mark.parametrize("message", [
    "cache_size_limit reached",
    "accumulated_cache_size_limit reached",
    "recompile_limit reached",
])
def test_cache_exhaustion_reported_as_a_bare_unsupported_falls_back(message):
    """torch 2.4 reports cache exhaustion as a plain Unsupported."""
    from torch._dynamo.exc import Unsupported
    c, e, calls = _pair(Unsupported(message))
    w = _fall_back_to_eager_on_recompile_limit(c, e, "M.forward")
    assert w(3) == 6
    assert calls == {"c": 2, "e": 1}
    assert w(3) == 6
    assert calls["c"] == 2


def test_error_tuple_is_non_empty_on_this_torch():
    errs = _recompile_limit_errors()
    assert _LIMIT_ERROR in errs
    assert all(issubclass(x, BaseException) for x in errs)


def test_only_fullgraph_patches_get_the_wrapper():
    src = Path(
        sys.modules["unsloth_zoo.temporary_patches.utils"].__file__
    ).read_text(encoding = "utf-8")
    i = src.index("new_func = torch.compile(")
    tail = src[i:i + 800]
    assert "if fullgraph:" in tail, "fullgraph=False already falls back by itself"
    assert "_fall_back_to_eager_on_recompile_limit(" in tail


def test_real_cache_exhaustion_completes_with_correct_numerics():
    """A per-instance int attribute is guarded by value, so it exhausts a real Dynamo cache."""
    from unsloth_zoo.temporary_patches.utils import patch_function

    class M(torch.nn.Module):
        def __init__(self, k):
            super().__init__()
            self.k = k

        def forward(self, x):
            return x * self.k

    def forward(self, x):
        return x * self.k + 0.0

    torch._dynamo.reset()
    with torch._dynamo.config.patch({key: 2 for key in _LIMIT_KEYS}):
        assert patch_function(M, "forward", forward,
                              fullgraph = True, force = True)
        got = [M(k)(torch.tensor([1.0, 2.0])).tolist() for k in range(8)]
    assert got == [[k * 1.0, k * 2.0] for k in range(8)]


def test_end_to_end_through_patch_function():
    from unsloth_zoo.temporary_patches.utils import patch_function

    class M:
        def forward(self, x):
            return x + 1

    def forward(self, x):
        return x + 1

    assert patch_function(M, "forward", forward, fullgraph = True, force = True)
    assert M().forward(torch.tensor(1.0)).item() == 2.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


@contextlib.contextmanager
def _hard_failure(enabled):
    import torch._dynamo.config as config

    names = [n for n in ("fail_on_recompile_limit_hit", "fail_on_cache_limit_hit")
             if hasattr(config, n)]
    if not names:
        pytest.skip("this torch has no recompile-limit hard-failure flag")
    previous = {n: getattr(config, n) for n in names}
    # On 2.7+ the second name is an alias of the first, so write only one.
    setattr(config, names[0], enabled)
    try:
        yield
    finally:
        for n, v in previous.items():
            setattr(config, n, v)


def test_the_hard_failure_flag_is_respected():
    """Fullgraph and the flag raise the same exception, so the flag itself must be read."""
    c, e, calls = _pair(_LIMIT_ERROR("recompile_limit reached"))
    w = _fall_back_to_eager_on_recompile_limit(c, e, "M.forward")
    with _hard_failure(True):
        with pytest.raises(_LIMIT_ERROR):
            w(3)
    assert calls == {"c": 1, "e": 0}


def test_the_flag_being_off_keeps_the_fallback():
    with _hard_failure(False):
        c, e, calls = _pair(_LIMIT_ERROR("recompile_limit reached"))
        w = _fall_back_to_eager_on_recompile_limit(c, e, "M.forward")
        assert w(3) == 6
    assert calls == {"c": 2, "e": 1}


def test_a_torch_without_the_flag_still_falls_back():
    from unsloth_zoo.temporary_patches.utils import _wants_hard_recompile_failure
    import torch._dynamo.config as config

    saved = {n: getattr(config, n) for n in
             ("fail_on_recompile_limit_hit", "fail_on_cache_limit_hit")
             if hasattr(config, n)}
    for n in saved:
        setattr(config, n, False)
    try:
        assert _wants_hard_recompile_failure() is False
    finally:
        for n, v in saved.items():
            setattr(config, n, v)


def test_an_unrelated_error_from_the_retry_is_not_swallowed():
    calls = {"c": 0, "e": 0}
    boom = RuntimeError("a real model failure, not a compiler one")

    def compiled(x):
        calls["c"] += 1
        if calls["c"] == 1:
            raise _LIMIT_ERROR("recompile_limit reached")
        raise boom

    def eager(x):
        calls["e"] += 1
        return x * 2

    with _hard_failure(False):
        w = _fall_back_to_eager_on_recompile_limit(compiled, eager, "M.forward")
        with pytest.raises(RuntimeError, match = "a real model failure"):
            w(3)

    assert calls == {"c": 2, "e": 0}


def test_the_recompile_budget_is_bounded_and_handed_back():
    from unsloth_zoo.temporary_patches import utils as u
    import torch._dynamo.config as config

    name = u._LIMIT_KEYS[0] if hasattr(u, "_LIMIT_KEYS") else _LIMIT_KEYS[0]
    before = getattr(config, name)
    saved_global, saved_orig = u._GLOBAL_BUMPS, dict(u._ORIGINAL_RECOMPILE_LIMITS)
    u._GLOBAL_BUMPS, u._ORIGINAL_RECOMPILE_LIMITS = 0, {}
    try:
        granted = sum(bool(u._bump_recompile_limits()) for _ in range(50))
        assert granted == u._MAX_TOTAL_RECOMPILE_LIMIT_BUMPS, granted
        raised = getattr(config, name)
        assert raised == before + granted * u._RECOMPILE_LIMIT_BUMP, (before, raised)

        assert u._restore_recompile_limits() >= 1
        assert getattr(config, name) == before
        assert u._GLOBAL_BUMPS == 0
    finally:
        setattr(config, name, before)
        u._GLOBAL_BUMPS, u._ORIGINAL_RECOMPILE_LIMITS = saved_global, saved_orig


def test_exhausting_the_budget_takes_the_other_borrowers_with_it():
    from unsloth_zoo.temporary_patches import utils as u

    borrower_calls = {"c": 0, "e": 0}
    bystander_calls = {"c": 0, "e": 0}

    def borrower(x):
        borrower_calls["c"] += 1
        raise _LIMIT_ERROR("recompile_limit reached")

    def borrower_eager(x):
        borrower_calls["e"] += 1
        return x * 2

    b_c, b_e, _ = _pair(_LIMIT_ERROR("recompile_limit reached"), borrower_calls)
    s_c, s_e, _ = _pair(None, bystander_calls)

    saved_global = u._GLOBAL_BUMPS
    with _hard_failure(False):
        first = _fall_back_to_eager_on_recompile_limit(b_c, b_e, "A.forward")
        second = _fall_back_to_eager_on_recompile_limit(borrower, borrower_eager,
                                                        "B.forward")
        bystander = _fall_back_to_eager_on_recompile_limit(s_c, s_e, "C.forward")
        first(1)
        u._GLOBAL_BUMPS = u._MAX_TOTAL_RECOMPILE_LIMIT_BUMPS
        second(1)

    assert second._unsloth_fallback_state["eager"] is True
    assert first._unsloth_fallback_state["eager"] is True
    assert bystander._unsloth_fallback_state["eager"] is False
    u._GLOBAL_BUMPS = saved_global


def _dead_ref():
    import weakref
    def _gone(): pass
    ref = weakref.ref(_gone)
    del _gone
    import gc; gc.collect()
    return ref


def test_a_collected_borrower_does_not_strand_the_raised_limit():
    from unsloth_zoo.temporary_patches import utils as u
    import torch._dynamo.config as config

    name = u._LIMIT_KEYS[0] if hasattr(u, "_LIMIT_KEYS") else _LIMIT_KEYS[0]
    before = getattr(config, name)
    saved_global = u._GLOBAL_BUMPS
    saved_orig = dict(u._ORIGINAL_RECOMPILE_LIMITS)
    saved_registry = list(u._EAGER_FALLBACK_WRAPPERS)
    u._GLOBAL_BUMPS, u._ORIGINAL_RECOMPILE_LIMITS = 0, {}
    u._EAGER_FALLBACK_WRAPPERS.clear()
    try:
        assert u._bump_recompile_limits()
        assert getattr(config, name) > before
        u._EAGER_FALLBACK_WRAPPERS.append(_dead_ref())

        u.apply_pending_eager_fallbacks()

        assert getattr(config, name) == before, "limit left raised for the process"
        assert u._GLOBAL_BUMPS == 0, "bump allowance left spent for later models"
    finally:
        setattr(config, name, before)
        u._GLOBAL_BUMPS = saved_global
        u._ORIGINAL_RECOMPILE_LIMITS.clear()
        u._ORIGINAL_RECOMPILE_LIMITS.update(saved_orig)
        u._EAGER_FALLBACK_WRAPPERS.clear()
        u._EAGER_FALLBACK_WRAPPERS.extend(saved_registry)


def test_a_live_borrower_still_keeps_its_headroom():
    from unsloth_zoo.temporary_patches import utils as u
    import torch._dynamo.config as config

    name = u._LIMIT_KEYS[0] if hasattr(u, "_LIMIT_KEYS") else _LIMIT_KEYS[0]
    before = getattr(config, name)
    saved_global = u._GLOBAL_BUMPS
    saved_orig = dict(u._ORIGINAL_RECOMPILE_LIMITS)
    saved_registry = list(u._EAGER_FALLBACK_WRAPPERS)
    u._GLOBAL_BUMPS, u._ORIGINAL_RECOMPILE_LIMITS = 0, {}
    u._EAGER_FALLBACK_WRAPPERS.clear()

    def _borrower(): pass
    _borrower._unsloth_fallback_state = {"eager": False, "pending_eager": False, "bumps": 1}
    _borrower._unsloth_fallback_label = "borrower"
    try:
        assert u._bump_recompile_limits()
        raised = getattr(config, name)
        import weakref
        u._EAGER_FALLBACK_WRAPPERS.append(weakref.ref(_borrower))

        u.apply_pending_eager_fallbacks()

        assert getattr(config, name) == raised, "took the headroom back mid-flight"
    finally:
        setattr(config, name, before)
        u._GLOBAL_BUMPS = saved_global
        u._ORIGINAL_RECOMPILE_LIMITS.clear()
        u._ORIGINAL_RECOMPILE_LIMITS.update(saved_orig)
        u._EAGER_FALLBACK_WRAPPERS.clear()
        u._EAGER_FALLBACK_WRAPPERS.extend(saved_registry)


@contextlib.contextmanager
def _isolated_budget():
    from unsloth_zoo.temporary_patches import utils as u
    import torch._dynamo.config as config

    keys = u._LIMIT_KEYS if hasattr(u, "_LIMIT_KEYS") else _LIMIT_KEYS
    name = keys[0]
    # Bumps raise the accumulated limit too, so restore both names.
    before_all = {k: getattr(config, k) for k in keys if hasattr(config, k)}
    before = before_all[name]
    saved_global = u._GLOBAL_BUMPS
    saved_orig = dict(u._ORIGINAL_RECOMPILE_LIMITS)
    saved_bumped = dict(u._BUMPED_RECOMPILE_LIMITS)
    saved_registry = list(u._EAGER_FALLBACK_WRAPPERS)
    # Flags left true make _give_up re-raise in later tests.
    saved_packed = u._PACKED_COMPILED_IN_CHECKPOINT
    saved_raised = u._RAISED_INSIDE_CHECKPOINT
    u._GLOBAL_BUMPS, u._ORIGINAL_RECOMPILE_LIMITS = 0, {}
    u._BUMPED_RECOMPILE_LIMITS.clear()
    u._EAGER_FALLBACK_WRAPPERS.clear()
    try:
        yield u, config, name, before
    finally:
        for key, value in before_all.items():
            setattr(config, key, value)
        u._BUMPED_RECOMPILE_LIMITS.clear()
        u._BUMPED_RECOMPILE_LIMITS.update(saved_bumped)
        u._GLOBAL_BUMPS = saved_global
        u._ORIGINAL_RECOMPILE_LIMITS.clear()
        u._ORIGINAL_RECOMPILE_LIMITS.update(saved_orig)
        u._EAGER_FALLBACK_WRAPPERS.clear()
        u._EAGER_FALLBACK_WRAPPERS.extend(saved_registry)
        u._PACKED_COMPILED_IN_CHECKPOINT = saved_packed
        u._RAISED_INSIDE_CHECKPOINT = saved_raised


@pytest.mark.parametrize("boom", [
    RuntimeError("a real model failure, not a compiler one"),
    _dynamo_exc.Unsupported("a real graph break, not a budget problem"),
], ids = ["unrelated_error", "real_graph_break"])
def test_a_retry_that_raises_hands_the_borrowed_budget_back(boom):
    with _isolated_budget() as (u, config, name, before):
        calls = {"c": 0}

        def compiled(x):
            calls["c"] += 1
            if calls["c"] == 1:
                raise _LIMIT_ERROR("recompile_limit reached")
            raise boom

        def eager(x):
            return x * 2

        with _hard_failure(False):
            w = _fall_back_to_eager_on_recompile_limit(compiled, eager, "M.forward")
            with pytest.raises(type(boom)):
                w(3)

        assert calls["c"] == 2, "the retry did not run"
        state = w._unsloth_fallback_state
        assert state["bumps"] == 0, "the failed call kept its bump"
        assert getattr(config, name) == before, "limit left raised for the process"
        assert u._GLOBAL_BUMPS == 0, "bump allowance left spent for later models"


def test_the_fixture_restores_every_limit_a_bump_raised():
    keys = [k for k in _LIMIT_KEYS if hasattr(torch._dynamo.config, k)]
    assert len(keys) > 1, "this torch exposes only one limit; nothing to leak"
    outer = {k: getattr(torch._dynamo.config, k) for k in keys}
    with _isolated_budget() as (mod, config, name, before):
        mod._bump_recompile_limits()
        assert all(getattr(config, k) > outer[k] for k in keys), "bump raised one only"
    assert {k: getattr(torch._dynamo.config, k) for k in keys} == outer


def test_a_bump_nested_inside_a_scoped_config_patch_still_settles_up():
    with _isolated_budget() as (mod, config, name, before):
        mod._bump_recompile_limits()
        first = getattr(config, name)
        assert first > before
        with torch._dynamo.config.patch({name: 2}):
            mod._bump_recompile_limits()
            assert getattr(config, name) != first, "the nested bump is a new value"
        assert getattr(config, name) == first, "dynamo restored our earlier bump"
        mod._restore_recompile_limits()
        assert getattr(config, name) == before, "the first bump was stranded"


def test_a_bump_taken_inside_a_scoped_config_patch_is_not_written_back():
    """config.patch restores on exit, so a value read inside is stale; never write it back."""
    with _isolated_budget() as (mod, config, name, before):
        with torch._dynamo.config.patch({name: 2}):
            mod._bump_recompile_limits()
            assert mod._ORIGINAL_RECOMPILE_LIMITS[name] == 2, "captured the temporary"
        assert getattr(config, name) == before, "dynamo restored the outer value"
        mod._restore_recompile_limits()
        assert getattr(config, name) == before, "clobbered the outer value"


def test_a_restore_underneath_an_active_config_patch_keeps_the_debt():
    with _isolated_budget() as (mod, config, name, before):
        mod._bump_recompile_limits()
        bumped = getattr(config, name)
        assert bumped > before
        with torch._dynamo.config.patch({name: 2}):
            mod._restore_recompile_limits()
            assert getattr(config, name) == 2, "clobbered the patched value"
        assert getattr(config, name) == bumped, "dynamo restored our bump"
        mod._restore_recompile_limits()
        assert getattr(config, name) == before, "the bump was stranded forever"


def test_a_successful_retry_keeps_its_bump():
    from torch.utils.checkpoint import checkpoint

    with _isolated_budget() as (u, config, name, before):
        if u._in_non_reentrant_checkpoint() is None:
            pytest.skip("this torch cannot report checkpoint regions")
        calls = {"c": 0}

        def compiled(x):
            calls["c"] += 1
            if calls["c"] == 1:
                raise _LIMIT_ERROR("recompile_limit reached")
            return x * 2

        def eager(x):
            return x * 2

        with _hard_failure(False):
            w = _fall_back_to_eager_on_recompile_limit(compiled, eager, "M.forward")
            x = torch.randn(2, 2, requires_grad = True)
            checkpoint(lambda t: w(t).sum(), x, use_reentrant = False).backward()

        state = w._unsloth_fallback_state
        assert state["bumps"] == 1 and state["pending_eager"] is True
        assert getattr(config, name) > before, "headroom taken back mid-flight"
        assert u._GLOBAL_BUMPS == 1


def _utils():
    import unsloth_zoo.temporary_patches.utils as U
    return U


@pytest.fixture(autouse = True)
def _leave_the_packages_kernels_as_found():
    """_latch_all_to_eager would latch the gemma/gemma4/qwen3 kernels, skewing their tests."""
    import unsloth_zoo.temporary_patches.utils as U
    saved = [(w, dict(w._unsloth_fallback_state))
             for w in (r() for r in U._EAGER_FALLBACK_WRAPPERS) if w is not None]
    yield
    for w, st in saved:
        w._unsloth_fallback_state.clear()
        w._unsloth_fallback_state.update(st)


@pytest.fixture(autouse = True)
def _forget_this_files_latches():
    import unsloth_zoo.temporary_patches.utils as U
    U._LATCHED_EAGER_LABELS -= set(_OUR_LABELS)
    U._PENDING_EAGER_LABELS -= set(_OUR_LABELS)
    yield
    U._LATCHED_EAGER_LABELS -= set(_OUR_LABELS)
    U._PENDING_EAGER_LABELS -= set(_OUR_LABELS)


_OUR_LABELS = frozenset((
    "M.forward", "A.forward", "B.forward", "C.forward", "probe",
))


def _limit_names():
    import torch._dynamo.config as cfg
    return [n for group in _utils()._RECOMPILE_LIMIT_NAMES for n in group
            if isinstance(getattr(cfg, n, None), int)]


def _snapshot_limits():
    import torch._dynamo.config as cfg
    return {n: getattr(cfg, n) for n in _limit_names()}


# Captured at import, before any test bumps.
_PRISTINE_LIMITS = _snapshot_limits()


def _reset_bump_state(U):
    import torch._dynamo.config as cfg
    U._ORIGINAL_RECOMPILE_LIMITS.clear()
    U._BUMPED_RECOMPILE_LIMITS.clear()
    U._GLOBAL_BUMPS = 0
    # Only drop this file's wrappers; a process-wide clear deregisters other kernels.
    U._EAGER_FALLBACK_WRAPPERS[:] = [
        _r for _r in U._EAGER_FALLBACK_WRAPPERS if _r() is not None
        and getattr(_r(), "_unsloth_fallback_label", None) not in _OUR_LABELS
    ]
    U._LATCHED_EAGER_LABELS -= set(_OUR_LABELS)
    U._PENDING_EAGER_LABELS -= set(_OUR_LABELS)
    for name, value in _PRISTINE_LIMITS.items():
        setattr(cfg, name, value)

def test_a_scoped_first_bump_does_not_strand_a_stale_original():
    import torch._dynamo.config as cfg
    U = _utils()
    name = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
    _reset_bump_state(U)
    outer = getattr(cfg, name)
    try:
        with torch._dynamo.config.patch({name: 2}):
            U._bump_recompile_limits(16)
        assert getattr(cfg, name) == outer, "patch exit should restore the outer value"
        U._bump_recompile_limits(16)
        U._restore_recompile_limits()
        assert getattr(cfg, name) == outer, (
            f"limit left at {getattr(cfg, name)}, expected {outer}")
    finally:
        setattr(cfg, name, outer)
        _reset_bump_state(U)


def test_the_frame_walk_has_no_depth_cap():
    """checkpoint() can sit over 60 frames up, so a depth cap would wrongly report no region."""
    import inspect
    U = _utils()
    src = inspect.getsource(U._walk_for_checkpoint_frame)
    assert "_limit" not in src, "the depth cap is back"
    assert "seen" not in src


def test_deep_nesting_still_finds_the_region():
    U = _utils()
    if U._saved_tensor_hook_accessor() is None:
        pytest.skip("needs a torch that can build the region")
    seen = {}

    def probe():
        seen["walk"] = U._walk_for_checkpoint_frame()
        return torch.zeros(1, requires_grad=True).sum()

    def deep(n):
        return probe() if n == 0 else deep(n - 1)

    x = torch.randn(4, 4, requires_grad=True)
    torch.utils.checkpoint.checkpoint(lambda _: deep(120), x, use_reentrant=False)
    assert seen["walk"] is True, "120 frames deep and the walk lost the region"


def test_an_uninspectable_hook_stack_reads_as_unknown():
    """Before torch 2.8 hooks cannot be inspected, so they must read as unknown, not False."""
    U = _utils()
    real = U._saved_tensor_hook_accessor
    U._saved_tensor_hook_accessor = lambda: None
    try:
        assert U._checkpoint_hooks_left_installed() is U._UNKNOWN
    finally:
        U._saved_tensor_hook_accessor = real


def test_settlement_stays_pending_when_it_cannot_be_inspected():
    U = _utils()
    real = U._saved_tensor_hook_accessor
    U._saved_tensor_hook_accessor = lambda: None
    try:
        U._RAISED_INSIDE_CHECKPOINT = True
        U._CHECKPOINT_SETTLE_ATTEMPTS = 0
        assert U._settle_abandoned_checkpoint_generator() is False
        assert U._RAISED_INSIDE_CHECKPOINT is True
    finally:
        U._saved_tensor_hook_accessor = real
        U._RAISED_INSIDE_CHECKPOINT = False
        U._CHECKPOINT_SETTLE_ATTEMPTS = 0


def test_settlement_still_gives_up_eventually():
    U = _utils()
    real = U._saved_tensor_hook_accessor
    U._saved_tensor_hook_accessor = lambda: None
    try:
        U._RAISED_INSIDE_CHECKPOINT = True
        U._CHECKPOINT_SETTLE_ATTEMPTS = 0
        for _ in range(U._MAX_CHECKPOINT_SETTLE_ATTEMPTS + 2):
            if U._settle_abandoned_checkpoint_generator():
                break
        else:
            pytest.fail("settlement never gave up")
    finally:
        U._saved_tensor_hook_accessor = real
        U._RAISED_INSIDE_CHECKPOINT = False
        U._CHECKPOINT_SETTLE_ATTEMPTS = 0


def test_the_early_stop_signal_is_resolvable():
    U = _utils()
    errs = U._checkpoint_early_stop_errors()
    assert isinstance(errs, tuple)
    for cls in errs:
        assert issubclass(cls, BaseException)


def test_early_stop_counts_as_a_finished_retry():
    """_StopRecomputationError counts as a finished retry."""
    U = _utils()
    errs = U._checkpoint_early_stop_errors()
    if not errs:
        pytest.skip("this torch has no _StopRecomputationError")
    stop = errs[0]
    calls = {"n": 0}

    def eager(x):
        return x

    class _Compiled:
        def __call__(self, x):
            calls["n"] += 1
            if calls["n"] == 1:
                raise U._recompile_limit_errors()[0]("cache exhausted")
            raise stop()

    wrapped = U._fall_back_to_eager_on_recompile_limit(_Compiled(), eager, "probe")
    _reset_bump_state(U)
    with pytest.raises(stop):
        wrapped(torch.zeros(1))
    assert wrapped._unsloth_fallback_state["pending_eager"] is True, \
        "the retry finished; the wrapper must still be latched for next step"
    _reset_bump_state(U)


def test_a_hidden_branch_survives_restoring_a_visible_one():
    import torch._dynamo.config as cfg
    U = _utils()
    name = _limit_names()[0]
    _reset_bump_state(U)
    outer = getattr(cfg, name)
    try:
        U._bump_recompile_limits(16)
        bumped = getattr(cfg, name)
        with torch._dynamo.config.patch({name: 2}):
            U._restore_recompile_limits()
            U._bump_recompile_limits(16)
            U._restore_recompile_limits()
            assert getattr(cfg, name) == 2
        assert getattr(cfg, name) == bumped, "patch exit hands our bump back"
        assert U._restore_recompile_limits() == 1, "the hidden debt was dropped"
        assert getattr(cfg, name) == outer, (
            f"limit left at {getattr(cfg, name)}, expected {outer}")
    finally:
        setattr(cfg, name, outer)
        _reset_bump_state(U)


def test_the_allowance_counts_what_is_actually_in_effect():
    import torch._dynamo.config as cfg
    U = _utils()
    name = _limit_names()[0]
    _reset_bump_state(U)
    outer = getattr(cfg, name)
    try:
        U._bump_recompile_limits(16)
        assert U._GLOBAL_BUMPS == 1
        with torch._dynamo.config.patch({name: 2}):
            U._restore_recompile_limits()
            # Under the patch our headroom is not in effect, so it is not charged.
            assert U._GLOBAL_BUMPS == 0
        U._bump_recompile_limits(0)
        assert U._GLOBAL_BUMPS >= 1, "a live bump stopped being counted"
        U._restore_recompile_limits()
        U._restore_recompile_limits()
        assert U._GLOBAL_BUMPS == 0, "a settled bump must be repaid"
    finally:
        setattr(cfg, name, outer)
        _reset_bump_state(U)


def test_a_branch_a_completed_patch_rolled_back_stops_counting():
    import torch._dynamo.config as cfg
    U = _utils()
    name = _limit_names()[0]
    _reset_bump_state(U)
    outer = getattr(cfg, name)
    try:
        with torch._dynamo.config.patch({name: 2}):
            U._bump_recompile_limits(16)
        U._bump_recompile_limits(16)
        U._restore_recompile_limits()
        assert getattr(cfg, name) == outer
        assert U._GLOBAL_BUMPS == 0, "an unreachable branch was still charged"
    finally:
        setattr(cfg, name, outer)
        _reset_bump_state(U)


def test_two_bumps_landing_on_the_same_value_are_two_debts():
    import torch._dynamo.config as cfg
    U = _utils()
    name = _limit_names()[0]
    _reset_bump_state(U)
    outer = getattr(cfg, name)
    try:
        U._bump_recompile_limits(16)
        bumped = getattr(cfg, name)
        with torch._dynamo.config.patch({name: outer}):
            U._bump_recompile_limits(16)
            U._restore_recompile_limits()
            assert getattr(cfg, name) == outer
        assert getattr(cfg, name) == bumped, "patch exit hands the outer one back"
        assert U._restore_recompile_limits() == 1, "the second debt was lost"
        assert getattr(cfg, name) == outer
    finally:
        setattr(cfg, name, outer)
        _reset_bump_state(U)


def test_the_total_cap_still_holds_across_scoped_patches():
    import torch._dynamo.config as cfg
    U = _utils()
    name = _limit_names()[0]
    _reset_bump_state(U)
    outer = getattr(cfg, name)
    try:
        taken = 0
        for _ in range(U._MAX_TOTAL_RECOMPILE_LIMIT_BUMPS + 4):
            if U._bump_recompile_limits(16):
                taken += 1
            with torch._dynamo.config.patch({name: 2}):
                U._restore_recompile_limits()
        assert taken == U._MAX_TOTAL_RECOMPILE_LIMIT_BUMPS, taken
    finally:
        setattr(cfg, name, outer)
        _reset_bump_state(U)


def test_a_fully_settled_name_leaves_no_bookkeeping_behind():
    import torch._dynamo.config as cfg
    U = _utils()
    name = _limit_names()[0]
    _reset_bump_state(U)
    outer = getattr(cfg, name)
    try:
        U._bump_recompile_limits(16)
        U._bump_recompile_limits(16)
        U._restore_recompile_limits()
        assert getattr(cfg, name) == outer
        assert not U._BUMPED_RECOMPILE_LIMITS
        assert not U._ORIGINAL_RECOMPILE_LIMITS
        assert U._GLOBAL_BUMPS == 0
    finally:
        setattr(cfg, name, outer)
        _reset_bump_state(U)


def test_the_reset_helper_puts_the_real_budgets_back():
    import torch._dynamo.config as cfg
    U = _utils()
    names = _limit_names()
    before = {n: getattr(cfg, n) for n in names}
    U._bump_recompile_limits(16)
    assert any(getattr(cfg, n) != before[n] for n in names), "nothing bumped"
    _reset_bump_state(U)
    assert {n: getattr(cfg, n) for n in names} == before


def test_giving_up_ends_the_step_when_an_earlier_layer_packed_compiled():
    """Give-up must end the step if an earlier layer packed compiled (eager recompute aborts)."""
    U = _utils()
    _reset_bump_state(U)
    U._PACKED_COMPILED_IN_CHECKPOINT = False

    def eager(x):
        return x

    class _Exhausted:
        def __call__(self, x):
            raise U._recompile_limit_errors()[0]("cache exhausted")

    wrapped = U._fall_back_to_eager_on_recompile_limit(_Exhausted(), eager, "M.forward")
    real_in = U._in_non_reentrant_checkpoint
    real_bump = U._bump_recompile_limits
    U._in_non_reentrant_checkpoint = lambda: False
    U._bump_recompile_limits = lambda *a, **k: False
    try:
        U._PACKED_COMPILED_IN_CHECKPOINT = True
        with pytest.raises(U._recompile_limit_errors()):
            wrapped(torch.zeros(1))
        assert U._RAISED_INSIDE_CHECKPOINT is True, \
            "the step has to be ended so the caller can retry it"
    finally:
        U._in_non_reentrant_checkpoint = real_in
        U._bump_recompile_limits = real_bump
        U._RAISED_INSIDE_CHECKPOINT = False
        U._CHECKPOINT_SETTLE_ATTEMPTS = 0
        U._PACKED_COMPILED_IN_CHECKPOINT = False
        _reset_bump_state(U)


def test_nothing_packed_this_step_still_just_goes_eager():
    U = _utils()
    _reset_bump_state(U)
    calls = {"e": 0}

    def eager(x):
        calls["e"] += 1
        return x

    class _Exhausted:
        def __call__(self, x):
            raise U._recompile_limit_errors()[0]("cache exhausted")

    wrapped = U._fall_back_to_eager_on_recompile_limit(_Exhausted(), eager, "M.forward")
    real_in = U._in_non_reentrant_checkpoint
    real_bump = U._bump_recompile_limits
    U._in_non_reentrant_checkpoint = lambda: False
    U._bump_recompile_limits = lambda *a, **k: False
    try:
        U._PACKED_COMPILED_IN_CHECKPOINT = False
        assert wrapped(torch.zeros(1)) is not None
        assert calls["e"] == 1
        assert U._RAISED_INSIDE_CHECKPOINT is False
    finally:
        U._in_non_reentrant_checkpoint = real_in
        U._bump_recompile_limits = real_bump
        U._PACKED_COMPILED_IN_CHECKPOINT = False
        _reset_bump_state(U)


def test_the_packed_marker_is_cleared_at_the_step_boundary():
    U = _utils()
    _reset_bump_state(U)
    U._PACKED_COMPILED_IN_CHECKPOINT = True
    U._restore_recompile_limits()
    assert U._PACKED_COMPILED_IN_CHECKPOINT is False


def test_the_packed_probe_is_invisible_to_dynamo():
    """The probe must be invisible to Dynamo: the pybind accessor is fatal under fullgraph."""
    U = _utils()
    real = U._dynamo_is_tracing
    U._dynamo_is_tracing = lambda: True
    try:
        U._PACKED_COMPILED_IN_CHECKPOINT = False
        U._note_packed_under_checkpoint()
        assert U._PACKED_COMPILED_IN_CHECKPOINT is False, \
            "the probe must not run, or even look, while tracing"
    finally:
        U._dynamo_is_tracing = real
        U._PACKED_COMPILED_IN_CHECKPOINT = False


def test_the_probe_still_runs_from_eager():
    U = _utils()
    real = U._dynamo_is_tracing
    U._dynamo_is_tracing = lambda: False
    saved = U._saved_tensor_hook_accessor
    def _pack(*a, **k): ...
    _pack.__qualname__ = "_checkpoint_hook.<locals>.pack_hook"
    _pack.__module__ = "torch.utils.checkpoint"
    U._saved_tensor_hook_accessor = lambda: (lambda _: [_pack, _pack])
    try:
        U._PACKED_COMPILED_IN_CHECKPOINT = False
        U._note_packed_under_checkpoint()
        assert U._PACKED_COMPILED_IN_CHECKPOINT is True
    finally:
        U._dynamo_is_tracing = real
        U._saved_tensor_hook_accessor = saved
        U._PACKED_COMPILED_IN_CHECKPOINT = False


def test_the_tracing_check_survives_a_torch_without_it():
    U = _utils()
    assert U._dynamo_is_tracing() in (True, False)


def test_a_real_compiled_region_traces_through_the_wrapper():
    U = _utils()
    _reset_bump_state(U)

    def eager(x):
        return x * 2

    wrapped = U._fall_back_to_eager_on_recompile_limit(eager, eager, "M.forward")

    def outer(x):
        return wrapped(x) + 1

    compiled = torch.compile(outer, fullgraph = True, backend = "aot_eager")
    try:
        assert torch.equal(compiled(torch.ones(3)), torch.full((3,), 3.0))
    finally:
        _reset_bump_state(U)
        torch._dynamo.reset()


def test_a_pre_2_8_torch_does_not_mark_every_call_as_packed():
    U = _utils()
    real = U._saved_tensor_hook_accessor
    U._saved_tensor_hook_accessor = lambda: None
    saved = U._PACKED_COMPILED_IN_CHECKPOINT
    try:
        U._PACKED_COMPILED_IN_CHECKPOINT = False
        U._note_packed_under_checkpoint()
        assert U._PACKED_COMPILED_IN_CHECKPOINT is False
    finally:
        U._saved_tensor_hook_accessor = real
        U._PACKED_COMPILED_IN_CHECKPOINT = saved


def test_a_pre_2_8_give_up_still_sees_a_region_around_the_failing_call():
    U = _utils()
    real_accessor = U._saved_tensor_hook_accessor
    real_walk = U._walk_for_checkpoint_frame
    U._saved_tensor_hook_accessor = lambda: None
    U._walk_for_checkpoint_frame = lambda: True
    try:
        assert U._in_non_reentrant_checkpoint() is True
    finally:
        U._saved_tensor_hook_accessor = real_accessor
        U._walk_for_checkpoint_frame = real_walk


def test_an_uninspectable_accessor_that_raises_still_latches():
    U = _utils()
    def _boom(*a, **k): raise RuntimeError("no")
    real = U._saved_tensor_hook_accessor
    U._saved_tensor_hook_accessor = lambda: _boom
    saved = U._PACKED_COMPILED_IN_CHECKPOINT
    try:
        U._PACKED_COMPILED_IN_CHECKPOINT = False
        U._note_packed_under_checkpoint()
        assert U._PACKED_COMPILED_IN_CHECKPOINT is True
    finally:
        U._saved_tensor_hook_accessor = real
        U._PACKED_COMPILED_IN_CHECKPOINT = saved


def test_an_unsettled_boundary_says_so(caplog):
    import logging
    U = _utils()
    real = U._saved_tensor_hook_accessor
    U._saved_tensor_hook_accessor = lambda: None
    try:
        U._RAISED_INSIDE_CHECKPOINT = True
        U._CHECKPOINT_SETTLE_ATTEMPTS = 0
        try: U.logger.warning_once.cache_clear()
        except Exception: pass
        with caplog.at_level(logging.WARNING):
            U.apply_pending_eager_fallbacks()
        assert "has not been finalised" in caplog.text
    finally:
        U._saved_tensor_hook_accessor = real
        U._RAISED_INSIDE_CHECKPOINT = False
        U._CHECKPOINT_SETTLE_ATTEMPTS = 0


def test_a_settled_boundary_is_quiet(caplog):
    import logging
    U = _utils()
    U._RAISED_INSIDE_CHECKPOINT = False
    with caplog.at_level(logging.WARNING):
        U.apply_pending_eager_fallbacks()
    assert "has not been finalised" not in caplog.text


def test_a_user_hook_above_the_checkpoints_does_not_hide_it():
    U = _utils()
    def _mine(*a, **k): ...
    _mine.__qualname__ = "save_on_cpu.<locals>.pack_to_cpu"
    _mine.__module__ = "torch.autograd.graph"
    saved_accessor = U._saved_tensor_hook_accessor
    saved_walk = U._walk_for_checkpoint_frame
    saved_marker = U._PACKED_COMPILED_IN_CHECKPOINT
    U._saved_tensor_hook_accessor = lambda: (lambda _: [_mine, _mine])
    U._walk_for_checkpoint_frame = lambda: True
    try:
        U._PACKED_COMPILED_IN_CHECKPOINT = False
        U._note_packed_under_checkpoint()
        assert U._PACKED_COMPILED_IN_CHECKPOINT is True
    finally:
        U._saved_tensor_hook_accessor = saved_accessor
        U._walk_for_checkpoint_frame = saved_walk
        U._PACKED_COMPILED_IN_CHECKPOINT = saved_marker


def test_a_user_hook_with_no_region_below_it_does_not_latch():
    U = _utils()
    def _mine(*a, **k): ...
    saved_accessor = U._saved_tensor_hook_accessor
    saved_walk = U._walk_for_checkpoint_frame
    saved_marker = U._PACKED_COMPILED_IN_CHECKPOINT
    U._saved_tensor_hook_accessor = lambda: (lambda _: [_mine, _mine])
    U._walk_for_checkpoint_frame = lambda: False
    try:
        U._PACKED_COMPILED_IN_CHECKPOINT = False
        U._note_packed_under_checkpoint()
        assert U._PACKED_COMPILED_IN_CHECKPOINT is False
    finally:
        U._saved_tensor_hook_accessor = saved_accessor
        U._walk_for_checkpoint_frame = saved_walk
        U._PACKED_COMPILED_IN_CHECKPOINT = saved_marker


def test_an_empty_hook_stack_never_walks_the_frames():
    U = _utils()
    walked = {"n": 0}
    saved_accessor = U._saved_tensor_hook_accessor
    saved_walk = U._walk_for_checkpoint_frame
    saved_marker = U._PACKED_COMPILED_IN_CHECKPOINT
    def _count():
        walked["n"] += 1
        return True
    U._saved_tensor_hook_accessor = lambda: (lambda _: [])
    U._walk_for_checkpoint_frame = _count
    try:
        U._PACKED_COMPILED_IN_CHECKPOINT = False
        U._note_packed_under_checkpoint()
        assert walked["n"] == 0
        assert U._PACKED_COMPILED_IN_CHECKPOINT is False
    finally:
        U._saved_tensor_hook_accessor = saved_accessor
        U._walk_for_checkpoint_frame = saved_walk
        U._PACKED_COMPILED_IN_CHECKPOINT = saved_marker


def test_a_rebuilt_wrapper_remembers_the_give_up():
    """Keyed by label, not wrapper: GRPO's accumulate_chunk is rebuilt and held weakly."""
    c1, e1, calls1 = _pair(_LIMIT_ERROR("recompile_limit reached"))
    w1 = _fall_back_to_eager_on_recompile_limit(c1, e1, "C.forward")
    w1(1)
    assert w1._unsloth_fallback_state["eager"], "the first one should have latched"
    del w1

    c2, e2, calls2 = _pair()
    w2 = _fall_back_to_eager_on_recompile_limit(c2, e2, "C.forward")
    assert w2(5) == 10
    assert calls2 == {"c": 0, "e": 1}, "the rebuilt wrapper compiled again"


def test_a_different_call_site_is_not_dragged_along():
    c1, e1, _ = _pair(_LIMIT_ERROR("recompile_limit reached"))
    _fall_back_to_eager_on_recompile_limit(c1, e1, "C.forward")(1)

    c2, e2, calls2 = _pair()
    assert _fall_back_to_eager_on_recompile_limit(c2, e2, "B.forward")(5) == 10
    assert calls2 == {"c": 1, "e": 0}


def test_a_deferred_switch_survives_the_wrapper_too():
    U = _utils()
    c, e, _ = _pair(_LIMIT_ERROR("recompile_limit reached"))
    w = _fall_back_to_eager_on_recompile_limit(c, e, "C.forward")
    w(1)
    assert "C.forward" in (U._LATCHED_EAGER_LABELS | U._PENDING_EAGER_LABELS)


def test_the_boundary_settles_a_deferred_label_with_no_live_wrapper():
    U = _utils()
    U._PENDING_EAGER_LABELS.add("C.forward")
    U.apply_pending_eager_fallbacks()
    assert "C.forward" in U._LATCHED_EAGER_LABELS
    assert "C.forward" not in U._PENDING_EAGER_LABELS

    c, e, calls = _pair()
    assert _fall_back_to_eager_on_recompile_limit(c, e, "C.forward")(5) == 10
    assert calls == {"c": 0, "e": 1}, "the rebuilt wrapper compiled again"


def test_a_rebuilt_wrapper_inherits_the_deferral_not_the_latch():
    U = _utils()
    U._PENDING_EAGER_LABELS.add("B.forward")
    c, e, _ = _pair()
    w = _fall_back_to_eager_on_recompile_limit(c, e, "B.forward")
    assert w._unsloth_fallback_state["pending_eager"] is True
    assert w._unsloth_fallback_state["eager"] is False


def test_an_untouched_call_site_is_not_settled_by_someone_elses_boundary():
    U = _utils()
    U._PENDING_EAGER_LABELS.add("A.forward")
    U.apply_pending_eager_fallbacks()
    c, e, calls = _pair()
    assert _fall_back_to_eager_on_recompile_limit(c, e, "B.forward")(5) == 10
    assert calls == {"c": 1, "e": 0}


def test_a_successful_retry_outside_a_checkpoint_settles_itself():
    """Defer only in checkpoints; outside them no step boundary comes to settle it."""
    with _isolated_budget() as (u, config, name, before):
        calls = {"c": 0}

        def compiled(x):
            calls["c"] += 1
            if calls["c"] == 1:
                raise _LIMIT_ERROR("recompile_limit reached")
            return x * 2

        def eager(x):
            return x * 2

        w = u._fall_back_to_eager_on_recompile_limit(compiled, eager, "M.forward")
        assert w(3) == 6, "the retry must still finish this call"

        assert getattr(config, name) == before, "limit left raised for the process"
        assert u._GLOBAL_BUMPS == 0, "shared bump allowance left spent"
        assert w._unsloth_fallback_state["eager"] is True, "switch never happened"

        assert w(3) == 6
        assert calls["c"] == 2, "the compiler was consulted after the switch"


def test_a_successful_retry_inside_a_checkpoint_still_defers():
    from torch.utils.checkpoint import checkpoint

    with _isolated_budget() as (u, config, name, before):
        if u._in_non_reentrant_checkpoint() is None:
            pytest.skip("this torch cannot report checkpoint regions")
        calls = {"c": 0}

        def compiled(x):
            calls["c"] += 1
            if calls["c"] == 1:
                raise _LIMIT_ERROR("recompile_limit reached")
            return x * 2

        def eager(x):
            return x * 2

        w = u._fall_back_to_eager_on_recompile_limit(compiled, eager, "M.forward")
        x = torch.randn(2, 2, requires_grad = True)
        checkpoint(lambda t: w(t).sum(), x, use_reentrant = False).backward()

        state = w._unsloth_fallback_state
        assert state["pending_eager"] is True, "the debt was not recorded"
        assert state["eager"] is False, "flipped inside a half-packed region"


@contextlib.contextmanager
def _pre_2_8_probe(walk):
    U = _utils()
    real_accessor, real_walk = U._saved_tensor_hook_accessor, U._walk_for_checkpoint_frame
    saved_flag, saved_misses = U._PACKED_COMPILED_IN_CHECKPOINT, U._CHECKPOINT_PROBE_MISSES
    calls = {"n": 0}
    def _counting():
        calls["n"] += 1
        return walk()
    U._saved_tensor_hook_accessor = lambda: None
    U._walk_for_checkpoint_frame = _counting
    U._PACKED_COMPILED_IN_CHECKPOINT, U._CHECKPOINT_PROBE_MISSES = False, 0
    try:
        yield U, calls
    finally:
        U._saved_tensor_hook_accessor, U._walk_for_checkpoint_frame = real_accessor, real_walk
        U._PACKED_COMPILED_IN_CHECKPOINT = saved_flag
        U._CHECKPOINT_PROBE_MISSES = saved_misses


def test_the_probe_does_not_walk_the_stack_under_inference_mode():
    """inference_mode records no autograd graph, so the probe may skip the stack walk."""
    with _pre_2_8_probe(lambda: True) as (U, calls):
        with torch.inference_mode():
            for _ in range(8): U._note_packed_under_checkpoint()
        assert calls["n"] == 0
        assert U._PACKED_COMPILED_IN_CHECKPOINT is False
        U._note_packed_under_checkpoint()
        assert calls["n"] == 1 and U._PACKED_COMPILED_IN_CHECKPOINT is True


def test_the_probe_still_fires_with_grad_off_inside_a_function_forward():
    """Probe must not gate on is_grad_enabled(); autograd.Function.forward runs with grad off."""
    with _pre_2_8_probe(lambda: True) as (U, calls):

        class _Region(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                assert not torch.is_grad_enabled(), "premise gone: grad is on here"
                U._note_packed_under_checkpoint()
                return x * 2

            @staticmethod
            def backward(ctx, g):
                return g

        _Region.apply(torch.randn(4, requires_grad = True)).sum().backward()
        assert calls["n"] == 1, "the probe never ran inside the Function forward"
        assert U._PACKED_COMPILED_IN_CHECKPOINT is True


def test_the_probe_stops_walking_after_a_step_of_fruitless_walks():
    with _pre_2_8_probe(lambda: False) as (U, calls):
        for _ in range(U._CHECKPOINT_PROBE_MISS_BUDGET * 4):
            U._note_packed_under_checkpoint()
        assert calls["n"] == U._CHECKPOINT_PROBE_MISS_BUDGET


def test_a_step_boundary_re_arms_the_probe():
    with _pre_2_8_probe(lambda: False) as (U, calls):
        for _ in range(U._CHECKPOINT_PROBE_MISS_BUDGET + 5):
            U._note_packed_under_checkpoint()
        spent = calls["n"]
        U.apply_pending_eager_fallbacks()
        U._note_packed_under_checkpoint()
        assert calls["n"] == spent + 1


def test_a_latch_clears_the_probe_budget():
    with _pre_2_8_probe(lambda: U._CHECKPOINT_PROBE_MISSES >= 3) as (U, calls):
        for _ in range(4): U._note_packed_under_checkpoint()
        assert U._PACKED_COMPILED_IN_CHECKPOINT is True
        assert U._CHECKPOINT_PROBE_MISSES == 0


def test_the_budget_never_delays_a_checkpointed_run():
    with _pre_2_8_probe(lambda: True) as (U, calls):
        for _ in range(200): U._note_packed_under_checkpoint()
        assert calls["n"] == 1
        assert U._CHECKPOINT_PROBE_MISSES == 0
