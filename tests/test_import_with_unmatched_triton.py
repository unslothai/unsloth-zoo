# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth team. All rights reserved.
"""torch._inductor.async_compile imports Triton, which fails when the installed Triton does not match torch (an older
torch with the newest triton-windows). The compile options must still be built, or the error names torch, not Triton."""

import os
import pathlib
import subprocess
import sys

import pytest

pytest.importorskip("torch")

_ROOT = pathlib.Path(__file__).resolve().parents[1]

_CODE = """
import sys
import unsloth_zoo.temporary_patches.common as common

class NoAsyncCompile:
    def find_spec(self, name, path = None, target = None):
        if name == "torch._inductor.async_compile":
            raise ImportError("cannot import name 'AttrsDescriptor' from 'triton.compiler.compiler'")

import torch._inductor
sys.modules.pop("torch._inductor.async_compile", None)
vars(torch._inductor).pop("async_compile", None)
sys.meta_path.insert(0, NoAsyncCompile())
options = common.get_torch_compile_options()
assert options["max_autotune"] is False, options
print("BUILT", common.__file__)
"""


def test_compile_options_without_async_compile():
    env = {k: v for k, v in os.environ.items() if k != "UNSLOTH_ZOO_DISABLE_GPU_INIT"}
    path = [str(_ROOT)] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])
    env.update(PYTHONPATH = os.pathsep.join(path), CUDA_VISIBLE_DEVICES = "", UNSLOTH_IS_PRESENT = "1")
    out = subprocess.run([sys.executable, "-c", _CODE], capture_output = True, text = True, env = env, timeout = 900)
    assert out.returncode == 0, out.stderr[-3000:]
    assert f"BUILT {_ROOT}" in out.stdout, out.stdout
    assert "Failed editing tqdm" in out.stdout, out.stdout
