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

"""A generated module built a second time in one process is compiled with its own globals, not the first copy's."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _run(script, cache):
    env = dict(
        os.environ, CUDA_VISIBLE_DEVICES = "", UNSLOTH_IS_PRESENT = "1",
        UNSLOTH_ZOO_DISABLE_GPU_INIT = "1", UNSLOTH_COMPILE_LOCATION = str(cache),
    )
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(ROOT), os.environ.get("PYTHONPATH")) if p)
    for key in ("UNSLOTH_FORCE_FLOAT32", "UNSLOTH_FORCE_CUSTOM_DTYPE", "UNSLOTH_COMPILE_OVERWRITE"):
        env.pop(key, None)
    proc = subprocess.run([sys.executable, "-c", script], capture_output = True, text = True, timeout = 900, env = env)
    lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-2000:] + proc.stderr[-4000:]
    return json.loads(lines[-1][len("RESULT "):])


GLOBALS_SCRIPT = r"""
import json, pickle, sys
import torch
import unsloth_zoo.compiler as compiler

def build(top, body, name = "unsloth_probe_module"):
    source = f"{top}\nclass Mark: pass\ndef fwd(x):\n    return {body}\n"
    return compiler.create_new_function(name, source, "torch.nn", [], overwrite = True)

def run(module):
    def root(x): return module.fwd(x)
    try: return torch.compile(root, backend = "eager", fullgraph = True)(torch.zeros(1)).item()
    except Exception as e: return f"{type(e).__name__}: {e}"[:300]

out = {}
first = build("T = torch.ones(1)", "x + T")
out["first"] = run(first)
second = build("T = torch.ones(1) * 10\nEXTRA = 5", "x + T + EXTRA")
out["second"] = run(second)
third = build("T = torch.ones(1) * 100", "x + T")
out["third"] = run(third)
out["first_again"] = run(first)
early = build("ONLY = 3", "x + ONLY", "unsloth_probe_untraced")
late = build("T = torch.ones(1) * 7", "x + T", "unsloth_probe_untraced")
out["untraced_first"] = [run(early), run(late)]
out["plain_name_is_newest"] = sys.modules["unsloth_probe_module"] is third
out["module_attribute"] = [m.fwd.__module__ for m in (first, second, third)]
out["pickle"] = type(pickle.loads(pickle.dumps(third.Mark()))) is third.Mark and b"__r" not in pickle.dumps(third.Mark())
print("RESULT " + json.dumps(out))
"""


def test_each_copy_is_traced_with_its_own_globals(tmp_path):
    out = _run(GLOBALS_SCRIPT, tmp_path / "cache")
    assert (out["first"], out["second"], out["third"], out["first_again"]) == (1.0, 15.0, 100.0, 1.0), out
    assert out["untraced_first"] == [3.0, 7.0], out
    assert out["plain_name_is_newest"] and out["pickle"]
    assert out["module_attribute"] == ["unsloth_probe_module"] * 3


LORA_SCRIPT = r"""
import inspect, json, os
import torch
from unsloth_zoo.temporary_patches import TEMPORARY_PATCHES
import unsloth_zoo.compiler as compiler
from peft import LoraConfig
from peft.tuners.lora.layer import Linear

def run_patches(phase):
    for patch in TEMPORARY_PATCHES:
        try:
            if "phase" in inspect.signature(patch).parameters: patch(phase = phase)
            else: patch()
        except Exception: pass

def load(model_type, flag):
    os.environ["UNSLOTH_FORCE_FLOAT32"] = flag
    run_patches("pre_compile")
    compiler.unsloth_compile_transformers(model_type)
    run_patches("post_compile")
    base = torch.nn.Linear(1, 1, bias = False)
    lora = Linear(base, "default", config = LoraConfig(r = 1, lora_alpha = 1), r = 1, lora_alpha = 1)
    for p in lora.parameters(): p.data.fill_(1)
    return lora

def run(layer):
    # The layer sits inside a compiled block, so Dynamo inlines it. Each model has its own block class.
    scope = {}
    exec("def forward(self, x): return self.layer(x)", scope)
    block = type("Block", (torch.nn.Module,), scope)()
    block.layer = layer
    x = torch.ones(1, 1)
    with torch.no_grad():
        try: return [layer(x).item(), torch.compile(block, backend = "eager", fullgraph = True)(x).item()]
        except Exception as e: return f"{type(e).__name__}: {e}"[:300]

forced = load("gemma3", "1")
out = {"forced": run(forced)}
plain = load("llama", "0")
out["plain"] = run(plain)
out["forced_again"] = run(forced)
print("RESULT " + json.dumps(out))
"""


def test_lora_layers_compile_after_a_float16_gemma3(tmp_path):
    # Gemma 3 in float16, then any other model: the second model's LoRA layers failed to compile.
    pytest.importorskip("transformers.models.gemma3.modeling_gemma3")
    assert _run(LORA_SCRIPT, tmp_path / "cache") == {"forced": [2.0, 2.0], "plain": [2.0, 2.0], "forced_again": [2.0, 2.0]}
