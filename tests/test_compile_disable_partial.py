# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_SCRIPT = textwrap.dedent("""
    import json
    try:
        import transformers.models.gemma3n.modeling_gemma3n as M
    except Exception:
        print("PROBE " + json.dumps({"skip": True})); raise SystemExit
    from unsloth_zoo.temporary_patches.common import UNSLOTH_COMPILE_DISABLE
    from unsloth_zoo.temporary_patches.gemma3n import (
        patch_Gemma3nMultimodalEmbedder_forward,
    )
    patch_Gemma3nMultimodalEmbedder_forward()
    print("PROBE " + json.dumps({
        "skip"     : False,
        "flag"     : bool(UNSLOTH_COMPILE_DISABLE),
        "compiled" : hasattr(M.Gemma3nMultimodalEmbedder.forward, "get_compiler_config"),
    }))
""")


def _probe_env(value):
    # Without unsloth, unsloth_zoo/__init__ raises first; UNSLOTH_COMPILE_DISABLE bypasses it.
    return dict(
        os.environ,
        PYTHONPATH = str(ROOT),
        UNSLOTH_COMPILE_DISABLE = value,
        UNSLOTH_ZOO_DISABLE_GPU_INIT = "1",
    )


def _probe(value):
    env = _probe_env(value)
    r = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        capture_output = True, text = True, timeout = 900, env = env,
    )
    line = [l for l in r.stdout.splitlines() if l.startswith("PROBE ")]
    assert line, (r.stdout[-2000:], r.stderr[-3000:])
    out = json.loads(line[0][len("PROBE "):])
    if out["skip"]: pytest.skip("transformers has no gemma3n")
    return out


def test_probe_survives_a_zoo_only_checkout():
    env = _probe_env("0")
    assert env["UNSLOTH_ZOO_DISABLE_GPU_INIT"] == "1"


def test_unset_still_compiles():
    out = _probe("0")
    assert out["flag"] is False
    assert out["compiled"] is True, "the patch stopped compiling altogether"


def test_one_disables_compile():
    out = _probe("1")
    assert out["flag"] is True
    assert out["compiled"] is False


def test_partial_disables_compile():
    out = _probe("partial")
    assert out["flag"] is True
    assert out["compiled"] is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
