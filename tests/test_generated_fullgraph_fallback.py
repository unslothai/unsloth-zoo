# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

from unsloth_zoo.temporary_patches.utils import torch_compile_with_fallback

pytestmark = pytest.mark.usefixtures("compile_enabled")

ZOO = Path(__file__).resolve().parents[1] / "unsloth_zoo"
COMPILER = ZOO / "compiler.py"
# All emitter files must be scanned, not just compiler.py.
FULLGRAPH_SITES = (COMPILER, ZOO / "rl_replacements.py",
                   ZOO / "temporary_patches" / "common.py")


def _run_in_fresh_interpreter(body, compile_disable):
    """Fresh interpreter: UNSLOTH_COMPILE_DISABLE is read at import, and reload rebinds objects."""
    env = dict(os.environ)
    if compile_disable is None:
        env.pop("UNSLOTH_COMPILE_DISABLE", None)
    else:
        env["UNSLOTH_COMPILE_DISABLE"] = compile_disable
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(body)],
        capture_output = True, text = True, env = env,
        cwd = str(ZOO.parent),
    )
    assert done.returncode == 0, done.stdout + done.stderr


def _run_with_compile_enabled(body):
    _run_in_fresh_interpreter(body, None)


def _run_with_compile_disabled(body):
    _run_in_fresh_interpreter(body, "1")



def test_no_emitter_writes_a_bare_fullgraph_compile():
    bare = []
    for path in FULLGRAPH_SITES:
        for line in path.read_text().splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if "@torch.compile(fullgraph" in line or "@torch.compile(dynamic" in line:
                bare.append(f"{path.name}: {stripped}")
    assert not bare, bare


def test_the_grpo_loss_regions_are_wrapped():
    from unsloth_zoo.rl_replacements import RL_REPLACEMENTS
    slow = RL_REPLACEMENTS["grpo_compute_loss_slow"]
    assert "@torch_compile_with_fallback(" in slow
    assert "import torch_compile_with_fallback" in slow, \
        "the name has to resolve inside the generated module"
    src = (ZOO / "rl_replacements.py").read_text()
    assert "torch_compile_with_fallback(\n            fullgraph = True," in src, \
        "accumulate_chunk is still compiled bare"


def test_maybe_compile_routes_fullgraph_through_the_fallback(monkeypatch):
    from unsloth_zoo.temporary_patches import common
    src = (ZOO / "temporary_patches" / "common.py").read_text()
    body = src.split("def _maybe_compile(", 1)[1].split("\ndef ", 1)[0]
    assert "torch_compile_with_fallback" in body
    # Without fullgraph Dynamo already falls back by itself, so leave it alone.
    assert 'if not kwargs.get("fullgraph"):' in body

    monkeypatch.setattr(common, "UNSLOTH_COMPILE_DISABLE", False)
    monkeypatch.setattr(common, "UNSLOTH_COMPILE_DISABLE_PARTIAL", False)

    def f(x):
        return x
    wrapped = common._maybe_compile(fullgraph = True, dynamic = True)(f)
    assert hasattr(wrapped, "_unsloth_fallback_state")

    # hasattr misses non-fullgraph calls, so record them.
    import unsloth_zoo.temporary_patches.utils as U
    calls = []

    def _record(**kwargs):
        calls.append(kwargs)
        return lambda fn: fn

    monkeypatch.setattr(U, "torch_compile_with_fallback", _record)
    common._maybe_compile(fullgraph = True, dynamic = True)(f)
    assert calls, "the recorder never saw the fullgraph compile, so it proves nothing"
    calls.clear()
    common._maybe_compile(dynamic = True)(f)
    assert not calls, f"a non-fullgraph compile was wrapped: {calls}"


@pytest.mark.parametrize("flag", ["UNSLOTH_COMPILE_DISABLE",
                                  "UNSLOTH_COMPILE_DISABLE_PARTIAL"])
def test_maybe_compile_is_a_no_op_when_compilation_is_switched_off(monkeypatch, flag):
    from unsloth_zoo.temporary_patches import common

    monkeypatch.setattr(common, "UNSLOTH_COMPILE_DISABLE", False)
    monkeypatch.setattr(common, "UNSLOTH_COMPILE_DISABLE_PARTIAL", False)
    monkeypatch.setattr(common, flag, True)

    def f(x):
        return x
    assert common._maybe_compile(fullgraph = True, dynamic = True)(f) is f, \
        f"{flag} did not switch the fullgraph wrapper off"


def test_the_alias_is_the_no_op_when_compilation_is_switched_off():
    _run_with_compile_disabled("""
        from unsloth_zoo.temporary_patches import common

        for name in ("torch_compile", "_torch_compile", "_raw_torch_compile"):
            assert getattr(common, name) is common.noop, name
    """)


def test_the_generated_preamble_imports_the_helper():
    src = COMPILER.read_text()
    assert "from unsloth_zoo.temporary_patches.utils import torch_compile_with_fallback" in src


def test_the_cross_entropy_template_carries_its_own_import():
    src = COMPILER.read_text()
    block = src.split("_cross_entropy_code = \"\"\"", 1)[1].split("\"\"\"", 1)[0]
    assert "@torch_compile_with_fallback(" in block
    assert "import torch_compile_with_fallback" in block



def test_fullgraph_false_is_returned_untouched():
    def f(x):
        return x + 1

    wrapped = torch_compile_with_fallback(fullgraph = False)(f)
    assert not hasattr(wrapped, "_unsloth_fallback_state")


def test_fullgraph_true_is_wrapped():
    def f(x):
        return x + 1

    wrapped = torch_compile_with_fallback(fullgraph = True)(f)
    assert hasattr(wrapped, "_unsloth_fallback_state")


# aot_eager because inductor shells out to a host compiler (cl is missing on Windows).
_BACKEND = "aot_eager"


def test_the_wrapper_still_computes_the_right_answer():
    def f(x):
        return x * 2 + 1

    wrapped = torch_compile_with_fallback(fullgraph = True, backend = _BACKEND)(f)
    x = torch.arange(4, dtype = torch.float32)
    assert torch.equal(wrapped(x), f(x))


def test_the_helper_takes_a_backend_like_torch_compile_does():
    import inspect
    sig = inspect.signature(torch_compile_with_fallback)
    assert any(p.kind is inspect.Parameter.VAR_KEYWORD
               for p in sig.parameters.values())

    def f(x):
        return x

    assert torch_compile_with_fallback(fullgraph = True, backend = "eager")(f)(1) == 1


def test_a_label_is_recorded_for_the_warning():
    def some_forward(x):
        return x

    wrapped = torch_compile_with_fallback(fullgraph = True)(some_forward)
    assert "some_forward" in wrapped._unsloth_fallback_label


def test_the_eager_path_is_the_original_function():
    def some_forward(x):
        return x

    wrapped = torch_compile_with_fallback(fullgraph = True)(some_forward)
    assert wrapped.__wrapped__ is some_forward



def _bare_fullgraph_alias_sites():
    import re
    pattern = re.compile(r"\b_?torch_compile\s*\([^)]*fullgraph\s*=\s*True", re.S)
    found = []
    for path in sorted((ZOO / "temporary_patches").glob("*.py")):
        if path.name in ("common.py", "utils.py"):
            continue
        text = path.read_text(encoding = "utf-8")
        for match in pattern.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            if text.splitlines()[line - 1].lstrip().startswith("#"):
                continue
            found.append(f"{path.name}:{line}")
    return found


def test_the_alias_sites_exist_and_are_covered_by_the_alias_itself():
    sites = _bare_fullgraph_alias_sites()
    assert sites, "the scan found no alias sites at all; has the spelling changed?"

    common = (ZOO / "temporary_patches" / "common.py").read_text(encoding = "utf-8")
    assert "def _compile_or_fall_back" in common
    assert "torch_compile_with_fallback" in common
    # Match by line: _torch_compile is a substring of _raw_torch_compile.
    lines = common.split("\n")
    for name in ("torch_compile", "_torch_compile"):
        starts = [i for i, ln in enumerate(lines)
                  if ln.strip().startswith(f"{name} = functools.partial(")]
        assert starts, f"{name} is no longer a partial; has the alias moved?"
        for i in starts:
            body = "\n".join(lines[i:i + 4])
            assert "_compile_or_fall_back" in body, \
                f"{name} still partials torch.compile directly, so {sites} stay fatal"
    raw = [ln for ln in lines
           if ln.strip().startswith("_raw_torch_compile = functools.partial(")]
    assert raw, "the raw alias compile_with_eager_fallback needs is gone"


def test_the_alias_routes_a_fullgraph_compile_through_the_fallback():
    _run_with_compile_enabled("""
        import unsloth_zoo.temporary_patches.utils as U
        seen = {}

        def _fake(**kwargs):
            seen.update(kwargs)
            return lambda fn: fn

        # `common` imports the helper lazily inside the call, so patching the
        # attribute on utils before the decorator runs is enough.
        U.torch_compile_with_fallback = _fake

        from unsloth_zoo.temporary_patches import common as C

        @C.torch_compile(dynamic = True, fullgraph = True)
        def _f(x): return x

        assert seen.get("fullgraph") is True, seen
    """)


def test_the_alias_still_accepts_a_function_positionally():
    from unsloth_zoo.temporary_patches import common as C

    def _f(x): return x * 2
    wrapped = C.torch_compile(_f, dynamic = True, fullgraph = True)
    assert callable(wrapped)
    assert wrapped(3) == 6


def test_a_non_fullgraph_compile_is_left_alone():
    """Needs a fresh interpreter and a positive control, or it can pass vacuously."""
    _run_with_compile_enabled("""
        import unsloth_zoo.temporary_patches.utils as U
        calls = []

        def _record(**kwargs):
            calls.append(kwargs)
            return lambda fn: fn

        # Both aliases import the helper lazily inside the call, so rebinding
        # the attribute on utils before the decorator runs is enough.
        U.torch_compile_with_fallback = _record

        from unsloth_zoo.temporary_patches import common as C

        def _f(x): return x

        for name in ("torch_compile", "_torch_compile"):
            calls.clear()
            getattr(C, name)(dynamic = True, fullgraph = True)(_f)
            assert calls, f"the recorder never saw {name} under fullgraph"
            calls.clear()
            # `is _f` because the recorder's decorator is the identity: reaching
            # the helper is not enough, the function has to be handed to it
            # rather than the undecorated decorator returned to the caller.
            assert getattr(C, name)(_f, dynamic = True, fullgraph = True) is _f, \
                f"positional {name} did not apply the decorator"
            assert calls, f"the recorder never saw positional {name}"
            calls.clear()
            getattr(C, name)(dynamic = True)(_f)
            assert not calls, f"{name} wrapped a non-fullgraph compile: {calls}"

        # `_raw_torch_compile` is excluded on purpose: its one caller,
        # compile_with_eager_fallback, applies the wrapper itself, and wrapping a
        # wrapper leaves the inner one swallowing the exhaustion.
        calls.clear()
        C._raw_torch_compile(_f, fullgraph = True)
        assert not calls, calls
    """)
