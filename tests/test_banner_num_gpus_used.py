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

"""The training banner's "Num GPUs used" counts accelerators only: an int8 / fp8 LoRA base keeps its 16-bit
masters in host RAM, which made a single-GPU run print "Num GPUs used = 2"."""

import os
import re
from types import SimpleNamespace

import pytest
import torch

COMPILER = os.path.join(os.path.dirname(__file__), os.pardir, "unsloth_zoo", "compiler.py")


def _banner_expression():
    src = open(COMPILER, encoding = "utf-8").read()
    match = re.search(r"Num GPUs used = \{(.+?)\}\\\\n", src)
    assert match is not None, "banner template not found"
    return match.group(1), src


def _num_gpus_used(devices):
    expr, src = _banner_expression()
    params = [SimpleNamespace(device = torch.device(d)) for d in devices]
    model = SimpleNamespace(parameters = lambda: iter(params))
    scope = {}
    helper = re.search(r"^def _unsloth_num_gpus_used\(model\):\n(?:(?: .*)?\n)+", src, flags = re.MULTILINE)
    if helper is not None:
        exec(helper.group(0), scope)
    return eval(expr, scope, {"model": model})


@pytest.mark.parametrize(
    "devices, expected",
    [
        (["cuda:0", "cpu"], 1),  # int8 LoRA base: 16-bit masters offloaded to host RAM
        (["cuda:0", "cpu", "meta"], 1),
        (["cuda:0"], 1),
        (["cuda:0", "cuda:1"], 2),  # device_map split over two GPUs
        (["cuda:0", "cuda:1", "cpu"], 2),
        (["cpu"], 1),  # CPU-only training keeps the old banner
    ],
)
def test_num_gpus_used_counts_accelerators_only(devices, expected):
    assert _num_gpus_used(devices) == expected


_CHILD = r'''
import contextlib, io, json, os, sys
from types import SimpleNamespace
import torch
os.environ["UNSLOTH_COMPILE_LOCATION"] = "unsloth_compiled_cache"
from unsloth_zoo.compiler import unsloth_compile_transformers
with contextlib.redirect_stdout(io.StringIO()):
    unsloth_compile_transformers(
        model_type = "llama", fast_lora_forwards = False,
        import_from_cache = False, disable = False, supports_sdpa = [None],
    )
from transformers.trainer import Trainer
loop = Trainer._inner_training_loop
code = loop.__code__
names = set(code.co_names)
for const in code.co_consts:
    if hasattr(const, "co_names"):
        names |= set(const.co_names)
helper = loop.__globals__.get("_unsloth_num_gpus_used")
params = [SimpleNamespace(device = torch.device(d)) for d in ("cuda:0", "cpu")]
model = SimpleNamespace(parameters = lambda: iter(params))
print("@@@" + json.dumps({
    "name": loop.__name__,
    "uses_helper": "_unsloth_num_gpus_used" in names,
    "helper_result": helper(model) if callable(helper) else None,
}))
'''


def test_patched_training_loop_uses_the_helper(tmp_path):
    import subprocess, sys, json

    pytest.importorskip("transformers.models.llama.modeling_llama")
    env = dict(os.environ)
    env["UNSLOTH_ALLOW_CPU"] = "1"
    env["UNSLOTH_ZOO_DISABLE_GPU_INIT"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = os.pathsep.join(
        [repo_root] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    env.pop("UNSLOTH_COMPILE_DISABLE", None)
    result = subprocess.run(
        [sys.executable, "-c", _CHILD], cwd = str(tmp_path), env = env,
        capture_output = True, text = True, timeout = 1800,
    )
    line = next((l for l in result.stdout.splitlines() if l.startswith("@@@")), None)
    assert line is not None, result.stdout[-3000:] + result.stderr[-3000:]
    payload = json.loads(line[3:])
    assert payload["name"] == "_fast_inner_training_loop"
    assert payload["uses_helper"], payload
    assert payload["helper_result"] == 1, payload


def test_compile_entry_point_keeps_versions_scope():
    """The helper sits right above unsloth_compile_transformers; the versions-scope decorator must stay on the
    entry point, else every generated module re-reads package metadata per file."""
    import ast

    tree = ast.parse(open(COMPILER, encoding = "utf-8").read())
    decorators = {
        node.name: [getattr(d, "id", None) for d in node.decorator_list]
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }
    assert "_compile_versions_scope" in decorators["unsloth_compile_transformers"]
    assert decorators["_unsloth_num_gpus_used"] == []
