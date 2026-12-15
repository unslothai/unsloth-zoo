# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""With `kernels` installed (a transformers dependency from 5.25), `@use_kernel_forward_from_hub` turns a modeling
file's function such as apply_rotary_pos_emb into an nn.Module `Func`. The compiler could not read its source, so
RoPE stopped being compiled and Unsloth's logits moved against the same model without `kernels`."""

import functools
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch


def apply_rotary_pos_emb(q, k):
    return q, k


def _func_module(func):
    """The shape kernels' _create_func_module gives a decorated function: forward closes over `func`."""

    class Func(torch.nn.Module):
        def forward(self, *args, **kwargs):
            return func(*args, **kwargs)

    return Func()


def test_kernels_func_original_unwraps_plain_function():
    from unsloth_zoo.compiler import _kernels_func_original

    here = SimpleNamespace(__name__ = __name__)
    wrapped = _func_module(apply_rotary_pos_emb)
    assert _kernels_func_original(wrapped, here, "apply_rotary_pos_emb") is apply_rotary_pos_emb
    # Another name, another module, a plain function or a functools.wraps wrapper (the
    # use_kernel_func_from_hub_with_fallback shape) are returned unchanged.
    assert _kernels_func_original(wrapped, here, "rotate_half") is wrapped
    assert _kernels_func_original(wrapped, SimpleNamespace(__name__ = "other"), "apply_rotary_pos_emb") is wrapped
    assert _kernels_func_original(apply_rotary_pos_emb, here, "apply_rotary_pos_emb") is apply_rotary_pos_emb

    @functools.wraps(apply_rotary_pos_emb)
    def fallback(*args, **kwargs):
        return apply_rotary_pos_emb(*args, **kwargs)

    hub = _func_module(fallback)
    assert _kernels_func_original(hub, here, "apply_rotary_pos_emb") is hub

    # State space / short convolution entry points are left as transformers ships them.
    def mamba_scan_forward(x):
        return x

    scan = _func_module(mamba_scan_forward)
    assert _kernels_func_original(scan, here, "mamba_scan_forward") is scan


_CHILD = r'''
import contextlib, io, json, re, sys
import torch
from transformers.utils import is_kernels_available
from transformers.models.qwen3 import modeling_qwen3
if not is_kernels_available() or isinstance(modeling_qwen3.apply_rotary_pos_emb, type(lambda: 0)):
    print("@@@" + json.dumps({"skip": "apply_rotary_pos_emb is a plain function here (no usable kernels)"}))
    sys.exit(0)
from unsloth_zoo.compiler import unsloth_compile_transformers
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    unsloth_compile_transformers(
        model_type = "qwen3", fast_lora_forwards = False, fullgraph = True,
        import_from_cache = False, disable = False, supports_sdpa = [None],
    )
lines = [l for l in buf.getvalue().splitlines() if "apply_rotary_pos_emb" in l]
print("@@@" + json.dumps({"lines": lines}))
'''


def test_qwen3_rope_is_compiled_with_kernels_installed(tmp_path):
    pytest.importorskip("transformers.models.qwen3.modeling_qwen3")
    env = dict(os.environ)
    env.update(
        UNSLOTH_ALLOW_CPU = "1", UNSLOTH_ZOO_DISABLE_GPU_INIT = "1",
        UNSLOTH_COMPILE_DISABLE = "1", UNSLOTH_COMPILE_LOCATION = "unsloth_compiled_cache",
    )
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = os.pathsep.join(
        [repo_root] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    result = subprocess.run(
        [sys.executable, "-c", _CHILD], cwd = str(tmp_path), env = env,
        capture_output = True, text = True, timeout = 1800,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    line = [row for row in result.stdout.splitlines() if row.startswith("@@@")]
    assert line, result.stdout[-4000:] + result.stderr[-4000:]
    payload = json.loads(line[-1][3:])
    if "skip" in payload:
        pytest.skip(reason = f"kernels Func path not reachable on this install: {payload['skip']}")
    assert "Unsloth: Compiled function apply_rotary_pos_emb." in payload["lines"], payload
    assert not any("Cannot" in l for l in payload["lines"]), payload
