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

"""MoE blocks that split the tokens by per-expert counts are not compiled: torch compiled their experts again for
almost every text in evaluation. Other MoE and MLP blocks keep their compiled forward."""

import importlib
import inspect
import json
import os
import re
import subprocess
import sys

import pytest

from unsloth_zoo.compiler import splits_tokens_by_expert

GRANITE = [
    ("granitemoe", "GraniteMoe"),
    ("granitemoeshared", "GraniteMoeShared"),
    ("granitemoehybrid", "GraniteMoeHybrid"),
]

_CHILD = r'''
import contextlib, io, json, os, sys
from unsloth_zoo.compiler import unsloth_compile_transformers
out = io.StringIO()
with contextlib.redirect_stdout(out):
    unsloth_compile_transformers(sys.argv[1])
print("RESULT", json.dumps([l for l in out.getvalue().splitlines() if "per-expert counts" in l]))
'''


def _split_blocks(model_type):
    module = importlib.import_module(f"transformers.models.{model_type}.modeling_{model_type}")
    return {
        name for name, cls in vars(module).items()
        if inspect.isclass(cls) and cls.__module__ == module.__name__ and splits_tokens_by_expert(cls)
    }


def test_jetmoe_blocks_are_found():
    assert _split_blocks("jetmoe") == {"JetMoeMoE", "JetMoeMoA"}


@pytest.mark.parametrize("model_type, prefix", GRANITE)
def test_granite_blocks_are_found(model_type, prefix):
    module = importlib.import_module(f"transformers.models.{model_type}.modeling_{model_type}")
    # Later transformers releases route inside an Experts class instead of splitting.
    expected = {f"{prefix}MoE"} if hasattr(module, f"{prefix}ParallelExperts") else set()
    assert _split_blocks(model_type) == expected


@pytest.mark.parametrize("model_type", ["mixtral", "qwen3_moe", "olmoe", "llama"])
def test_other_blocks_are_not(model_type):
    assert _split_blocks(model_type) == set()


@pytest.mark.parametrize("model_type", ["jetmoe"] + [name for name, _ in GRANITE])
def test_generated_code_leaves_the_block_uncompiled(model_type, tmp_path):
    cache = tmp_path / "cache"
    env = dict(os.environ, UNSLOTH_IS_PRESENT = "1", UNSLOTH_COMPILE_LOCATION = str(cache))
    run = subprocess.run([sys.executable, "-c", _CHILD, model_type], cwd = tmp_path, env = env, capture_output = True, text = True)
    lines = [l for l in run.stdout.splitlines() if l.startswith("RESULT")]
    assert lines, run.stderr[-2000:]
    named = json.loads(lines[-1][len("RESULT"):])
    blocks = _split_blocks(model_type)
    assert {line.split("Will not compile ")[1].split()[0] for line in named} == blocks
    generated = (cache / f"unsloth_compiled_module_{model_type}.py").read_text(encoding = "utf-8")
    for block in blocks:
        assert not re.search(rf"@torch[._]compile(_with_fallback)?\([^\n]*\n(@[^\n]*\n)*def {block}_forward\(", generated)
