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

"""Merged rollouts with chance rounding: the folded bf16 / fp16 weights carry the whole LoRA update on average, where
rounding to nearest drops what is below half a step, and the unfold still returns the original bits.

On CUDA the kernel runs in this process, without CUDA under TRITON_INTERPRET=1 in a subprocess."""

import os
import subprocess
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_merged_rollout_exact_edges as edges

from unsloth_zoo import merged_rollout_exact as ex

DTYPES = (torch.bfloat16, torch.float16)


def _case(device, dtype, steps, rows = 256, cols = 2048, seed = 0):
    """W as in a real layer and a rank 16 update of about `steps` units in the last place of a typical weight."""
    g = torch.Generator(device = device).manual_seed(seed)
    W = (torch.randn(rows, cols, device = device, generator = g) * 0.03).to(dtype)
    A = torch.randn(16, cols, device = device, generator = g).to(dtype)
    B = torch.randn(rows, 16, device = device, generator = g).to(dtype)
    unit = 2.0 ** (-6 - (7 if dtype == torch.bfloat16 else 10))
    scale = steps * unit / (B.float() @ A.float()).abs().mean().item()
    return W, A, B, scale, (B.float() @ A.float()) * scale


def _fold(W, A, B, scale, key):
    """(folded copy, stats); W is back to its original bits afterwards."""
    before = W.clone()
    t = ex.ExactFoldTarget(W.unsqueeze(0), A.unsqueeze(0), B.unsqueeze(0), scale, key = key)
    stats = ex.exact_fold([t])
    folded = W.clone()
    ex.exact_unfold([t])
    assert torch.equal(W.view(torch.int16), before.view(torch.int16)), "unfold is not bit exact"
    return folded, stats


def _kept(W, folded, d):
    return ((folded.float() - W.float()) * d).sum().item() / d.square().sum().item()


def check_small_updates_survive(device):
    for dtype in DTYPES:
        for steps in (0.01, 0.1, 1.0):
            W, A, B, scale, d = _case(device, dtype, steps)
            chance, stats = _fold(W, A, B, scale, key = 5)
            assert abs(_kept(W, chance, d) - 1) < 0.08, (dtype, steps, _kept(W, chance, d))
            # Each output row sums thousands of rounding errors: they must not lean to one side.
            error = chance.float() - W.float() - d
            assert abs(error.mean().item()) < 4 * error.std().item() / error.numel() ** 0.5
            if steps < 1 and (dtype == torch.float16 or device != "cpu"):
                nearest, _ = _fold(W, A, B, scale, key = None)
                assert _kept(W, nearest, d) < 0.6, (dtype, steps, _kept(W, nearest, d))
            assert stats["store_bytes"] < 0.05 * W.numel() * 2, stats


def check_draw(device):
    """The same key folds to the same bits, another key to others, and tiles do not repeat each other's draws."""
    W, A, B, scale, d = _case(device, torch.float16, 0.2)
    one, two, other = (_fold(W, A, B, scale, key = k)[0] for k in (1, 1, 2))
    assert torch.equal(one, two) and not torch.equal(one, other)
    # One weight and one update everywhere: the pattern of the elements that moved is the draw itself.
    W = torch.full((128, 1024), 0.03, dtype = torch.float16, device = device)
    A, B = torch.ones(1, 1024, dtype = W.dtype, device = device), torch.ones(128, 1, dtype = W.dtype, device = device)
    moved = (_fold(W, A, B, 0.3 * 2.0 ** -16, key = 3)[0] != W).float()
    share = moved.mean().item()
    assert abs(share - 0.3) < 0.01, share
    assert (moved.mean(0) - share).abs().max() < 0.25 and (moved.mean(1) - share).abs().max() < 0.09
    centred = moved - share
    for shift in ((1, 0), (0, 1), (32, 0), (0, 128), (1, 1)):
        same = (centred * torch.roll(centred, shift, (0, 1))).mean().item() / (share * (1 - share))
        assert abs(same) < 0.02, (shift, same)


def check_every_bit_pattern(device, multipliers = edges.MULTIPLIERS):
    """Every weight against every edge delta (ties, crossings, overflow, inf, NaN) restores exactly in both formats."""
    for fmt in (edges.STREAM, edges.INDEXED):
        with edges.store_format(fmt):
            for dtype in DTYPES:
                for s in edges.SCALES[dtype]:
                    W = edges._all_patterns(dtype, len(multipliers), device)
                    A = torch.ones(1, W.shape[1], dtype = dtype, device = device)
                    B = torch.tensor(multipliers, dtype = dtype, device = device).view(-1, 1)
                    _fold(W, A, B, s, key = 11)


def _cuda():
    return torch.cuda.is_available() and ex.triton is not None


@pytest.mark.skipif(not _cuda(), reason = "needs CUDA + Triton")
@pytest.mark.parametrize("check", [check_small_updates_survive, check_draw, check_every_bit_pattern])
def test_on_cuda(check):
    check("cuda")


@pytest.mark.timeout(900)
@pytest.mark.skipif(_cuda() or ex.triton is None, reason = "CUDA runs the checks directly; this is the CPU interpreter")
def test_cpu_interpreter():
    root = os.path.dirname(os.path.dirname(os.path.abspath(ex.__file__)))
    path = os.pathsep.join(p for p in (root, os.environ.get("PYTHONPATH", "")) if p)
    env = dict(os.environ, TRITON_INTERPRET = "1", CUDA_VISIBLE_DEVICES = "", PYTHONPATH = path)
    result = subprocess.run([sys.executable, __file__], env = env, capture_output = True, text = True, timeout = 840)
    assert result.returncode == 0 and "CHANCE OK" in result.stdout, result.stdout[-4000:] + result.stderr[-4000:]


if __name__ == "__main__":
    assert os.environ.get("TRITON_INTERPRET") == "1", "run under TRITON_INTERPRET=1"
    check_draw("cpu")
    check_small_updates_survive("cpu")
    ex._BLOCK_N, ex._BLOCK_K = 8, 8192
    check_every_bit_pattern("cpu", multipliers = (1.0, -1.5, 2.0**-3))
    print("CHANCE OK")
