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

# Triton 3.6 miscompiles the split one-row GGUF GEMV on CUDA (T4): it must go flat there (the grouped decode GEMV with
# it), the multi-row GEMV stays split.

import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("triton")

_PROBE = r"""
import json, sys, types
import triton
triton.__version__ = sys.argv[1]
import torch
from unsloth_zoo import rocm_build
rocm_build.is_rocm_torch = lambda torch_mod = None: False
from unsloth_zoo.gguf_kernels import ops as O
from unsloth_zoo.gguf_kernels import GGMLType as T

FLAT = ("Q4_0", "Q4_1", "Q8_0", "Q2_K", "Q3_K", "TQ2_0")
SPLIT = ("Q4_K", "Q5_K", "Q6_K", "IQ1_S", "IQ4_XS")
seen = {}
def kernel(name):
    class K:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                seen[name] = kwargs["SPLIT"]
            return launch
    return K()
O._tk = types.SimpleNamespace(gemv_kernel = kernel("gemv"), gemv_rows_kernel = kernel("rows"), gemv_grouped_kernel = kernel("grouped"))
O._table = lambda device: torch.zeros(1, dtype = torch.int8)
out = {}
for name in FLAT + SPLIT:
    t = getattr(T, name)
    seen.clear()
    x = torch.zeros(1, 256, dtype = torch.float16)
    y = torch.zeros(1, 8, dtype = torch.float16)
    O._gemv_launch(x, None, t, y, None, 8, 256)
    O._gemv_rows_launch(torch.zeros(3, 256, dtype = torch.float16), None, t, torch.zeros(3, 8, dtype = torch.float16), None, 3, 8, 256)
    O._gemv_grouped_launch(torch.zeros(2, 256, dtype = torch.float16), None, t, torch.zeros(2, 8, dtype = torch.float16),
                           torch.tensor([1, 0, 1, 0], dtype = torch.int32), 2, 8, 256, 4)
    out[name] = dict(seen)
print(json.dumps(out))
"""


_FLAT = ("Q4_0", "Q4_1", "Q8_0", "Q2_K", "Q3_K", "TQ2_0")


def _layouts(triton_version):
    env = dict(os.environ, UNSLOTH_IS_PRESENT = "1", CUDA_VISIBLE_DEVICES = "")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    result = subprocess.run(
        [sys.executable, "-c", _PROBE, triton_version],
        capture_output = True, text = True, env = env, cwd = root, timeout = 600,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_triton_36_one_row_gemv_is_flat():
    for name, seen in _layouts("3.6.0").items():
        if name in _FLAT:
            assert seen == {"gemv": False, "rows": True, "grouped": False}, (name, seen)


def test_triton_36_keeps_split_for_formats_it_compiles_right():
    for name, seen in _layouts("3.6.0").items():
        if name not in _FLAT:
            assert seen == {"gemv": True, "rows": True, "grouped": True}, (name, seen)


def test_newer_triton_keeps_split_gemv():
    for version in ("3.7.0", "3.8.0"):
        for name, seen in _layouts(version).items():
            assert seen == {"gemv": True, "rows": True, "grouped": True}, (version, name, seen)
