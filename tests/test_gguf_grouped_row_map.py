# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import subprocess
import sys

import pytest


def test_grouped_rows_once_per_row_tile(tmp_path):
    pytest.importorskip("triton", minversion = "3.8")
    script = tmp_path / "rows.py"
    script.write_text(_RUN)
    env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    done = subprocess.run([sys.executable, str(script)], env = env, capture_output = True, text = True, timeout = 300)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]


_RUN = """
import torch
from unsloth_zoo.gguf_kernels import GGMLType as T, ops
from unsloth_zoo.gguf_kernels.testing import random_packed

torch.manual_seed(7)
torch.cuda.get_device_capability = lambda *a: (8, 6)
ops._TILES_ON = False
ops._ROW_MAP_MIN = 0
calls = []
original = ops._tk.mm_kernel

class Record:
    def __getitem__(self, grid):
        def run(*args, **kw):
            calls.append((grid, kw.get("ROW_MAP", False)))
            return original[grid](*args, **kw)
        return run

ops._tk.mm_kernel = Record()
E = 33
# Non-power-of-two E, empty experts, a partial last column and multiple rows per expert.
counts = torch.tensor([0, 17, 2, 132, 0, 96] + [0] * 27, dtype = torch.int32)
M = int(counts.sum())
both = (T.Q4_K, T.IQ2_XXS, T.MXFP4)
for tag, back in [(t, False) for t in ops._ROW_MAP_TYPES] + [(t, True) for t in both]:
    # Forward x @ W^T, backward x @ W. A weight is (rows, cols) and packed along cols.
    rows, cols = (32, 512) if back else (40, 256)
    x = torch.randn(M, rows if back else cols, dtype = torch.float16) * 0.1
    packed = random_packed(tag, E * rows, cols, seed = 11, special = False)
    wide = cols if back else rows
    results = []
    for enabled in (False, True):
        ops._ROW_MAP = enabled
        out = torch.full((M, wide), 4242.0, dtype = x.dtype)
        ops._mm_launch(x, packed, tag, out, None, counts, M, wide, x.shape[1], E, rows, not back, True)
        results.append(out)
    (plain, a), (row_map, b) = calls[-2:]
    assert not a and row_map == (plain[::-1] if b else plain), (tag, back, calls[-2:])
    assert b or any(lost[:2] == (tag, not back) for lost in ops._ROW_MAP_LOSES), (tag, back)
    # Random MXFP4 blocks hold exponents that overflow, so compare those too. 4242 = never written.
    assert not (results[0] == 4242).any() and torch.allclose(*results, rtol = 0, atol = 0, equal_nan = True), (tag, back)
"""
