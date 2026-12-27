# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Retrying compiled_func is safe only because fullgraph=True raises before any op runs."""

import inspect
import sys
from pathlib import Path

import torch
import torch.utils.checkpoint as checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unsloth_zoo.temporary_patches import utils as U  # noqa: E402


def test_the_only_production_entry_point_compiles_the_function_directly():
    source = inspect.getsource(U.compile_with_eager_fallback)
    assert "_raw_torch_compile(" in source, (
        "compile_with_eager_fallback no longer compiles the function itself"
    )
    assert "_fall_back_to_eager_on_recompile_limit(compiled, func, label)" in source, (
        "the fallback is no longer wrapped around the direct compile of `func`; "
        "if it now wraps a callable that CALLS a compiled one, the recompile-limit "
        "retry re-runs work that already happened -- see this module's docstring"
    )


def test_nothing_else_in_the_package_applies_the_fallback():
    package = Path(U.__file__).resolve().parent
    callers = sorted(
        path.relative_to(package).as_posix()
        for path in package.rglob("*.py")
        if "_fall_back_to_eager_on_recompile_limit(" in path.read_text(encoding = "utf-8")
    )
    assert callers == ["utils.py"], (
        f"_fall_back_to_eager_on_recompile_limit is applied in {callers}; every "
        f"new call site has to hand it a direct compile of the eager function, "
        f"or the retry re-executes work inside a checkpoint recomputation"
    )


def _run_region(restart_once, trailing):
    state = {"recomputing": False, "fired": False}

    def inner(x):
        a = torch.sin(x)
        if state["recomputing"] and restart_once and not state["fired"]:
            state["fired"] = True
            raise RuntimeError("stand-in for FailOnRecompileLimitHit")
        return torch.cos(a) * 1.5

    def retrying(x):
        try:
            return inner(x)
        except RuntimeError:
            return inner(x)

    def region(x):
        out = retrying(retrying(x))
        for _ in range(trailing):
            out = torch.tanh(out)
        return out

    torch.manual_seed(0)
    x = torch.randn(4, 4).requires_grad_(True)
    out = checkpoint.checkpoint(region, x, use_reentrant = False)
    state["recomputing"] = True         # everything past here is the recompute
    out.sum().backward()
    return x.grad.clone()


def test_restarting_a_call_inside_a_recompute_silently_corrupts_gradients():
    for trailing in (0, 1, 3, 8):
        clean = _run_region(restart_once = False, trailing = trailing)
        restarted = _run_region(restart_once = True, trailing = trailing)
        assert not torch.allclose(clean, restarted), (
            f"trailing={trailing}: restarting a call during the recomputation "
            f"produced the same gradients as not restarting it. torch may have "
            f"started resetting recomp_counter, which would make the atomicity "
            f"requirement above unnecessary -- check before deleting anything."
        )
