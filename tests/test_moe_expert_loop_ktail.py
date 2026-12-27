# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""ROCm gfx12: the expert loop's weight gradients must not read rows past the end of their tensors (unsloth#22051)."""

import os
import subprocess
import sys

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from unsloth_zoo import rocm_gemm_ktail as kt
from unsloth_zoo.temporary_patches import moe_utils as mu

ENDS = [40, 110, 110, 149]


class _RowSums(TorchDispatchMode):
    """For each [IN, rows] @ [rows, OUT] product: rows of memory behind the end of each operand."""

    def __init__(self, wide_in, wide_out):
        super().__init__()
        self.wide, self.behind = (wide_in, wide_out), []

    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        out = func(*args, **(kwargs or {}))
        if func.overloadpacket.__name__ in ("mm", "matmul") and (args[0].shape[0], args[1].shape[1]) == self.wide:
            rows = args[0].shape[1]
            self.behind.append(tuple(
                t.untyped_storage().nbytes() // (t.itemsize * wide) - t.storage_offset() // wide - rows
                for t, wide in zip(args, self.wide)
            ))
        return out


@pytest.fixture(params = [True, False], ids = ["padded", "off"])
def padded(request, monkeypatch):
    monkeypatch.setattr(kt, "KTAIL_FORCE", request.param)
    monkeypatch.setattr(kt, "KTAIL_OFF", not request.param)
    return request.param


# A width that is a multiple of 64 is never copied.
WIDTHS = [(24, 20), (128, 20), (24, 128), (128, 64)]


def _case(wide_in, wide_out, dtype = torch.float32):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(ENDS[-1], wide_in, generator = g).to(dtype)
    w = torch.randn(len(ENDS), wide_in, wide_out, generator = g).to(dtype)
    grad = torch.randn(ENDS[-1], wide_out, generator = g).to(dtype)
    starts = [0] + ENDS[:-1]
    dw = torch.stack([x[a:b].double().T @ grad[a:b].double() for a, b in zip(starts, ENDS)])
    return x, w, grad, torch.tensor(ENDS), dw


def _check(behind, padded, widths, products, dw, want):
    assert len(behind) == products
    for side, wide in enumerate(widths):
        least = min(rows[side] for rows in behind)
        assert least == (64 if padded and wide % 64 else 0), (side, wide)
    torch.testing.assert_close(dw.double(), want, rtol = 1e-5, atol = 1e-5)


@pytest.mark.parametrize("widths", WIDTHS)
@pytest.mark.parametrize("graph", [False, True], ids = ["out", "grad mode"])
def test_expert_loop(padded, graph, widths):
    x, w, grad, offsets, want = _case(*widths)
    x, w = x.requires_grad_(), w.requires_grad_()
    out = mu._manual_grouped_mm_eager(x, w, offsets)
    with _RowSums(*widths) as seen:  # create_graph takes the branch without out =
        dx, dw = torch.autograd.grad(out, (x, w), grad, create_graph = graph)
    _check(seen.behind, padded, widths, 3, dw, want)
    assert dx.shape == x.shape


@pytest.mark.parametrize("widths", WIDTHS)
def test_weight_gradient_loop(padded, widths, monkeypatch):
    monkeypatch.setattr(mu, "_grouped_mm_supported_on", lambda device: False)
    x, _, grad, offsets, want = _case(*widths)
    with _RowSums(*widths) as seen:
        dw = mu._grouped_mm_fp16_wgrad_eager(x, grad, offsets)
    _check(seen.behind, padded, widths, 3, dw, want)


@pytest.mark.parametrize("widths", WIDTHS)
def test_torch_grouped_mm_gets_spare_rows(padded, widths, monkeypatch):
    # On ROCm torch._grouped_mm is a loop over the same BLAS product.
    given = []
    monkeypatch.setattr(mu, "_grouped_mm_supported_on", lambda device: True)
    monkeypatch.setattr(mu, "_count_grouped_mm_sync", lambda *args: None)
    monkeypatch.setattr(torch, "_grouped_mm", lambda a, b, offs: given.append((a, b)) or a.new_zeros(len(offs), *widths))
    x, _, grad, offsets, _ = _case(*widths)
    mu._grouped_mm_fp16_wgrad_eager(x, grad, offsets)
    for t, wide in zip(given[0], widths):
        rows = t.untyped_storage().nbytes() // (t.itemsize * wide)
        assert rows == ENDS[-1] + (64 if padded and wide % 64 else 0)


@pytest.mark.parametrize("widths", WIDTHS)
def test_traced_loops(padded, widths):
    x, w, grad, offsets, want = _case(*widths)
    with _RowSums(*widths) as seen:
        dw = mu._grouped_wgrad_traced(x, grad, offsets)
    _check(seen.behind, padded, widths, len(ENDS), dw, want)
    x, w = x.requires_grad_(), w.requires_grad_()
    out = mu._grouped_mm_traced(x, w, offsets)
    with _RowSums(*widths) as seen:
        out.backward(grad)
    _check(seen.behind, padded, widths, len(ENDS), w.grad, want)


_GUARDED = """
import torch
from unsloth_zoo.temporary_patches import moe_utils as mu

def at_end(rows, wide):
    # The last value ends a 10 MB block of its own, which ends its allocation.
    block = torch.empty(5 << 20, dtype = torch.bfloat16, device = "cuda")
    KEEP.append(block)
    return block[block.numel() - rows * wide:].view(rows, wide).normal_()

KEEP = []
offsets = torch.tensor([300, 500, 877], device = "cuda", dtype = torch.int32)
for wide, out in ((12, 5760), (40, 5760), (96, 5760), (300, 5760), (5760, 40)):
    x, grad = at_end(877, wide), at_end(877, out)
    dw = mu._grouped_mm_fp16_wgrad_eager(x, grad, offsets)
    want = x[500:].double().T @ grad[500:].double()
    assert (dw[2].double() - want).norm() < 0.01 * want.norm()
    torch.cuda.synchronize()
print("no fault")
"""


@pytest.mark.skipif(not kt.KTAIL_DEVICES, reason = "needs a Radeon RX 9000 (gfx12)")
def test_the_kernel_stays_inside_the_tensors(tmp_path):
    script = tmp_path / "guarded.py"
    script.write_text(_GUARDED)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    done = subprocess.run([sys.executable, str(script)], env = env, capture_output = True, text = True, timeout = 300)
    assert done.returncode == 0 and "no fault" in done.stdout, done.stdout[-1000:] + done.stderr[-2000:]
