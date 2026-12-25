# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth team. All rights reserved.

"""patch_torch_compile lets graphs that hold one of Unsloth's SDPA guards use the AOTAutograd cache: a second process
hits it, edited guard code or another SDPA switch misses, and UNSLOTH_CACHE_SDPA_GUARDS=0 leaves torch as it is."""

import json
import os
import shutil
import subprocess
import sys
import textwrap

import pytest

_inductor_config = pytest.importorskip("torch._inductor.config")

if not hasattr(_inductor_config, "unsafe_marked_cacheable_functions"):
    pytest.skip("this torch cannot declare a function cacheable", allow_module_level = True)
if sys.platform == "win32" and shutil.which("cl") is None:
    pytest.skip("torch needs the MSVC compiler (cl) to compile for the CPU", allow_module_level = True)

_CHILD = textwrap.dedent("""
    import json, sys
    sys.path[:0] = sys.argv[1:3]   # the unsloth of this test, then unsloth_zoo
    import torch
    from unsloth_zoo.patching_utils import patch_torch_compile
    patch_torch_compile(debug = False, O3 = False, ignore_errors = True)
    assert not [name for name in sys.modules if name.split(".")[0] == "unsloth"]
    import unsloth.import_fixes as fixes
    patch_torch_compile(debug = False, O3 = False, ignore_errors = True)
    from torch._dynamo.utils import counters
    assert fixes.__file__.startswith(sys.argv[1])
    # Without a GPU unsloth_zoo replaces triton with a stand-in that calls itself 3.0.0, and torch caches nothing below 3.2.
    if "stub" in str(getattr(sys.modules.get("triton"), "__file__", "")):
        sys.modules["triton"].__version__ = "3.2.0"
    torch._dynamo.allow_in_graph(fixes._sdpa_math_only)
    def layer(op):
        return lambda q: op(fixes._sdpa_math_only("sdpa_0", q, q * 2, q + 1))
    def run(layers):
        q = torch.linspace(-1, 1, 64).reshape(1, 2, 4, 8).requires_grad_()
        x = q
        for each in layers:
            x = each(x)
        x.sum().backward()
        return q
    layers = [layer(op) for op in (torch.cos, torch.sin, torch.tanh)]
    q, r = run([torch.compile(x) for x in layers]), run(layers)
    print("RESULT " + json.dumps({"ok": bool(torch.allclose(q.grad, r.grad, atol = 1e-5)), **counters["aot_autograd"]}))
""")
_GUARD = """
import torch
def _sdpa_math_only(token, query, key, value):
    return torch.nn.functional.scaled_dot_product_attention(query, key, value) * SCALE
"""


def _start(tmp_path, scale = 1.0, **env):
    package = tmp_path / "package" / "unsloth"
    package.mkdir(parents = True, exist_ok = True)
    (package / "__init__.py").write_text("")
    (package / "import_fixes.py").write_text(_GUARD.replace("SCALE", str(scale)))
    base = {k: v for k, v in os.environ.items()
            if k not in ("UNSLOTH_CACHE_SDPA_GUARDS", "TORCHINDUCTOR_FORCE_DISABLE_CACHES", "PYTHONPATH", "TORCH_COMPILE_DISABLE",
                         "UNSLOTH_COMPILE_DISABLE")}
    base.update(UNSLOTH_IS_PRESENT = "1", UNSLOTH_ALLOW_CPU = "1", CUDA_VISIBLE_DEVICES = "", PYTHONDONTWRITEBYTECODE = "1",
                TORCHINDUCTOR_CACHE_DIR = str(tmp_path / "inductor"), TORCHINDUCTOR_FX_GRAPH_CACHE = "1",
                TORCHINDUCTOR_AUTOGRAD_CACHE = "1", **env)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    run = subprocess.run([sys.executable, "-c", _CHILD, str(tmp_path / "package"), root], env = base, capture_output = True,
                         text = True, timeout = 900)
    lines = [x for x in run.stdout.splitlines() if x.startswith("RESULT ")]
    assert run.returncode == 0 and lines, run.stdout[-2000:] + run.stderr[-4000:]
    result = json.loads(lines[-1][len("RESULT "):])
    assert result["ok"], result
    return {k[len("autograd_cache_"):]: v for k, v in result.items() if k.startswith("autograd_cache_")}


def test_second_start_loads_and_a_changed_guard_does_not(tmp_path):
    assert _start(tmp_path).get("miss") == 3
    assert _start(tmp_path) == {"hit": 3}  # every layer of the chain
    assert _start(tmp_path, scale = 3.0).get("miss") == 3
    assert _start(tmp_path, scale = 3.0, UNSLOTH_ALLOW_ROCM_WIDE_HEAD_FUSED_SDPA = "1").get("miss") == 3


def test_switch_leaves_torch_as_it_is(tmp_path):
    for _ in range(2):
        assert set(_start(tmp_path, UNSLOTH_CACHE_SDPA_GUARDS = "0")) == {"bypass"}
