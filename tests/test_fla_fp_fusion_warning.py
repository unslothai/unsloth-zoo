# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import pathlib
import subprocess
import sys
import textwrap

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]

_PROBE = textwrap.dedent("""
    import warnings
    import unsloth_zoo.temporary_patches.fla_vendor as fv
    assert fv.__file__.startswith({root!r}), fv.__file__
    injected, _ = fv._inject_vendored_fla()
    assert injected, "vendored fla was not injected"
    import triton
    from triton import _utils
    def outcome(fn):
        try:
            fn()
            return "silent"
        except UserWarning as e:
            return "raised"
    print("fp_fusion", outcome(lambda: triton.knobs.language.fp_fusion_enabled(None)))
    print("unrelated", outcome(lambda: warnings.warn("unrelated user warning", UserWarning)))
    print("other_triton", outcome(lambda: _utils.warn_once(_utils.CAT_CAN_REORDER_WARNING)))
""")


def _run(*w_flags):
    try:
        from triton import _utils
    except Exception:
        pytest.skip("triton is not installed")
    if not hasattr(_utils, "FP_FUSION_DEFAULT_WARNING"):
        pytest.skip("Triton < 3.9 does not emit the FP-fusion default warning")
    env = dict(os.environ, UNSLOTH_IS_PRESENT = "1", UNSLOTH_VENDORED_FLA_NO_AUTORUN = "1",
               PYTHONPATH = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    env.pop("TRITON_DEFAULT_FP_FUSION", None)
    env.pop("PYTHONWARNINGS", None)
    cmd = [sys.executable, *w_flags, "-c", _PROBE.format(root = str(ROOT))]
    out = subprocess.run(cmd, capture_output = True, text = True, env = env, timeout = 600)
    assert out.returncode == 0, out.stderr[-3000:]
    return out


def test_fp_fusion_warning_ignored_under_error_but_others_raise():
    # The CPU fallback notice and dependency deprecations are ignored; other UserWarnings still raise.
    out = _run(
        "-W", "error",
        "-W", "ignore:Triton is not supported on current platform:UserWarning",
        "-W", "ignore::FutureWarning",
        "-W", "ignore::DeprecationWarning",
        "-W", "ignore::SyntaxWarning",  # torchao 0.18 on Python 3.12
    )
    lines = dict(line.split(" ", 1) for line in out.stdout.splitlines() if " " in line)
    assert lines.get("fp_fusion") == "silent", out.stdout
    assert lines.get("unrelated") == "raised", out.stdout
    assert lines.get("other_triton") == "raised", out.stdout


def test_fp_fusion_warning_not_printed_but_others_are():
    out = _run("-W", "always")
    assert "TRITON_DEFAULT_FP_FUSION is unset" not in out.stderr
    assert "unrelated user warning" in out.stderr
    assert "tl.cat(can_reorder=True) is deprecated" in out.stderr
