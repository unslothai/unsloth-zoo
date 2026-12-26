# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import re
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

FUNCS = [
    "chunked_selective_log_softmax",
    "chunked_hidden_states_selective_log_softmax",
]


def _probe(value):
    """The flag is read at import, so probe in a subprocess."""
    script = textwrap.dedent("""
        import json, torch
        import unsloth_zoo.rl_replacements as R
        out = {}
        for name in %r:
            f = getattr(R, name, None)
            if f is None:
                out[name] = "missing"
            else:
                out[name] = bool(getattr(f, "_torchdynamo_orig_callable", None)
                                 or type(f).__name__ == "OptimizedModule")
        print("PROBE " + json.dumps(out))
    """ % (FUNCS,))
    env = dict(os.environ, PYTHONPATH=str(ROOT), UNSLOTH_COMPILE_DISABLE=value)
    r = subprocess.run([sys.executable, "-c", script], capture_output=True,
                       text=True, timeout=600, env=env)
    line = [l for l in r.stdout.splitlines() if l.startswith("PROBE ")]
    assert line, (r.stdout[-2000:], r.stderr[-3000:])
    import json
    return json.loads(line[0][len("PROBE "):])


def test_the_helpers_are_compiled_by_default():
    got = _probe("0")
    assert all(v is True for v in got.values()), got


def test_the_flag_turns_them_off():
    got = _probe("1")
    assert all(v is False for v in got.values()), got


def test_partial_also_turns_them_off():
    got = _probe("partial")
    assert all(v is False for v in got.values()), got


def test_an_unset_flag_behaves_like_zero():
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    env.pop("UNSLOTH_COMPILE_DISABLE", None)
    script = ("import unsloth_zoo.rl_replacements as R;"
              "f=R.chunked_hidden_states_selective_log_softmax;"
              "print('COMPILED', bool(getattr(f,'_torchdynamo_orig_callable',None)))")
    r = subprocess.run([sys.executable, "-c", script], capture_output=True,
                       text=True, timeout=600, env=env)
    assert "COMPILED True" in r.stdout, (r.stdout[-1500:], r.stderr[-2000:])


def _src():
    return (ROOT / "unsloth_zoo" / "rl_replacements.py").read_text(encoding="utf-8")


def test_no_bare_torch_compile_decorator_remains():
    src = _src()
    bare = [n for n, line in enumerate(src.splitlines(), 1)
            if line.strip().startswith("@torch.compile")]
    assert bare == [], f"bare @torch.compile at lines {bare}"


def test_the_generated_code_string_is_left_alone():
    assert ('"@torch_compile_with_fallback(dynamic = True, fullgraph = True, '
            'options = torch_compile_options)\\n"') in _src()


def _common_src():
    return (ROOT / "unsloth_zoo" / "temporary_patches" / "common.py").read_text(encoding="utf-8")


def test_the_helper_falls_back_to_identity_not_to_none():
    src = _common_src()
    i = src.index("def _maybe_compile(")
    body = src[i:]
    assert "return lambda fn: fn" in body, body[:400]


def test_the_flag_comes_from_the_shared_definition():
    src = _src()
    assert not re.search(r"(environ\.get|environ\[|getenv)\(?\s*[\"']UNSLOTH_COMPILE_DISABLE", src), (
        "read it via _maybe_compile or the shared temporary_patches.common flag"
    )
    for line in src.splitlines():
        if "UNSLOTH_COMPILE_DISABLE" in line:
            assert "from unsloth_zoo.temporary_patches.common import UNSLOTH_COMPILE_DISABLE" in line, line
    common = _common_src()
    i = common.index("def _maybe_compile(")
    assert "UNSLOTH_COMPILE_DISABLE" in common[i:]
    assert "os.environ" not in common[i:]


def test_the_helper_is_not_defined_beside_its_callers():
    """Copied into generated trainers, a helper defined in rl_replacements would not resolve."""
    assert "def _maybe_compile(" not in _src()
    assert "def _maybe_compile(" in _common_src()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
