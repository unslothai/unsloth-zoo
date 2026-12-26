# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""NVFP4 experts inside the matrix product: the fp16 bit decode gives exactly the weights of the dequantizer."""
import os
import pathlib
import subprocess
import sys

import pytest

pytest.importorskip("triton")

ROOT = pathlib.Path(__file__).resolve().parents[1]

_CHECK = r"""
import contextlib, pathlib, sys, types
import torch, triton
import triton.language as tl

package = types.ModuleType("unsloth_zoo")
package.__path__ = [str(pathlib.Path(sys.argv[1]) / "unsloth_zoo")]
sys.modules["unsloth_zoo"] = package
from unsloth_zoo import mxfp4_gemm as mg

@triton.jit
def tiles(C, S, G, Y, MUL: tl.constexpr, HALF: tl.constexpr):
    i = tl.program_id(0)
    rows = tl.arange(0, 16)
    v = mg._decode_packed_tile(C, S, G, i.to(tl.int64), rows, 0, 16, 64, 8, 2, 16, 64, 0, MUL, HALF)
    tl.store(Y + i * 1024 + rows[:, None] * 64 + tl.arange(0, 64)[None, :], v)

# Every scale byte with every 4-bit code, both signs.
codes = torch.arange(0, 16, 2, dtype = torch.uint8)
codes = (codes | ((codes + 1) << 4)).repeat(4, 16, 4)
scales = torch.arange(256, dtype = torch.uint8).reshape(4, 16, 4)
glob = torch.tensor([[1.0, 3.0], [0.625, 15.0], [2.5, 0.5], [0.125, 1.75]])
book = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
book = torch.cat((book, -book))
values = book[torch.stack((codes & 15, codes >> 4), -1).long()].flatten(-2)
fp8 = scales.view(torch.float8_e4m3fn).float()
part = glob.repeat_interleave(8, 1)[:, :, None]
for mul in (False, True):
    want = values * (fp8 * part if mul else fp8 / part).repeat_interleave(16, 2)
    for half in (False, True):
        got = torch.full((4, 16, 64), 7.0)
        tiles[(4,)](codes, scales, glob, got, mul, half)
        ok = ~want.isnan()
        assert torch.equal(got.isnan(), ~ok)
        assert torch.equal(got[ok].view(torch.int32), want[ok].view(torch.int32)), (mul, half)

torch.cuda.device = lambda *_: contextlib.nullcontext()
torch.manual_seed(3407)
counts = torch.tensor([5, 0, 19], dtype = torch.int32)
codes = torch.randint(256, (3, 34, 40), dtype = torch.uint8)
scales = torch.randint(33, 62, (3, 34, 5), dtype = torch.uint8)
glob = 0.5 + torch.rand(3, 2)
for transpose_b in (True, False):
    x = (torch.randint(-8, 9, (24, 80 if transpose_b else 34)) / 16).half()
    mg._HALF_DECODE = False
    old = mg.packed_grouped_mm(x, codes, scales, glob, counts, "nvfp4", transpose_b)
    mg._HALF_DECODE = True
    new = mg.packed_grouped_mm(x, codes, scales, glob, counts, "nvfp4", transpose_b)
    assert old.abs().sum() > 0 and torch.equal(old.view(torch.int16), new.view(torch.int16))
print("CHECKED")
"""


def _run(code, **env):
    return subprocess.run(
        [sys.executable, "-c", code, str(ROOT)],
        env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": "", **env},
        capture_output = True, text = True, timeout = 600,
    )


def test_half_decode_is_exact():
    out = _run(_CHECK)
    assert out.returncode == 0 and "CHECKED" in out.stdout, out.stdout[-1000:] + out.stderr[-3000:]


@pytest.mark.parametrize("value, on", [("0", False), ("1", True)])
def test_switch(value, on):
    code = _CHECK.split("@triton.jit")[0] + "print('HALF', mg._HALF_DECODE)"
    out = _run(code, UNSLOTH_NVFP4_GROUPED_HALF_DECODE = value)
    assert f"HALF {on}" in out.stdout, out.stdout[-500:] + out.stderr[-2000:]


@pytest.mark.parametrize("card,forward,tile,rows,cols,want", [
    ((8, 6), True, 16, 1024, 2048, True),
    ((8, 6), False, 16, 1024, 2048, False),
    ((12, 0), False, 32, 1024, 2048, True),
    ((8, 9), True, 32, 2048, 512, True),
    ((8, 9), True, 32, 1024, 2048, False),
    ((8, 9), False, 32, 2048, 512, False),
    ((8, 0), True, 32, 2048, 512, False),
    ((9, 0), True, 32, 2048, 512, False),
])
def test_half_decode_only_where_it_measured_faster(monkeypatch, card, forward, tile, rows, cols, want):
    import torch

    from unsloth_zoo import mxfp4_gemm as mg
    if not hasattr(mg, "_half_decode_pays"):
        pytest.skip("Triton kernels are not available here")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: card)
    monkeypatch.setattr(mg, "_HALF_DECODE", True)
    assert mg._half_decode_pays(torch.device("cuda", 0), forward, tile, rows, cols) is want
    monkeypatch.setattr(mg, "_HALF_DECODE", False)
    assert mg._half_decode_pays(torch.device("cuda", 0), forward, tile, rows, cols) is False
