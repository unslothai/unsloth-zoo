# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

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
    def __init__(self, wide_in, wide_out):
        super().__init__()
        self.wide, self.behind = (wide_in, wide_out), []

    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        out = func(*args, **(kwargs or {}))
        if func.overloadpacket.__name__ in ("mm", "matmul") and (args[0].shape[0], args[1].shape[1]) == self.wide:
            self.behind.append(tuple(
                t.untyped_storage().nbytes() - t.itemsize * (t.storage_offset() + t.numel()) for t in args
            ))
        return out


@pytest.fixture(params = [True, False], ids = ["padded", "off"])
def padded(request, monkeypatch):
    monkeypatch.setattr(kt, "KTAIL_FORCE", request.param)
    monkeypatch.setattr(kt, "KTAIL_OFF", not request.param)
    return request.param


WIDTHS = [(24, 20), (512, 20), (24, 512), (512, 256), (512, 1024)]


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
        assert least >= kt._SPARE if padded and wide % 512 else least == 0, (side, wide)
    torch.testing.assert_close(dw.double(), want, rtol = 1e-5, atol = 1e-5)


@pytest.mark.parametrize("widths", WIDTHS)
@pytest.mark.parametrize("graph", [False, True], ids = ["out", "grad mode"])
def test_expert_loop(padded, graph, widths):
    x, w, grad, offsets, want = _case(*widths)
    x, w = x.requires_grad_(), w.requires_grad_()
    out = mu._manual_grouped_mm_eager(x, w, offsets)
    with _RowSums(*widths) as seen:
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
    given = []
    monkeypatch.setattr(mu, "_grouped_mm_supported_on", lambda device: True)
    monkeypatch.setattr(mu, "_count_grouped_mm_sync", lambda *args: None)
    monkeypatch.setattr(torch, "_grouped_mm", lambda a, b, offs: given.append((a, b)) or a.new_zeros(len(offs), *widths))
    x, _, grad, offsets, _ = _case(*widths)
    mu._grouped_mm_fp16_wgrad_eager(x, grad, offsets)
    for t, wide in zip(given[0], widths):
        behind = t.untyped_storage().nbytes() - t.nbytes
        assert behind == (kt._SPARE if padded and wide % 512 else 0)


class _GroupedOperands(TorchDispatchMode):

    def __init__(self):
        super().__init__()
        self.given = []

    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        if func.overloadpacket.__name__ == "_grouped_mm":
            self.given.append(args[:2])
        return func(*args, **(kwargs or {}))


def test_lora_chain_on_torch_grouped_mm(padded, monkeypatch):
    # torch's own backward computes these weight gradients, and every layer must stay on it.
    offsets = torch.tensor(ENDS, dtype = torch.int32)
    try:
        torch._grouped_mm(torch.ones(ENDS[-1], 8), torch.ones(4, 8, 8), offs = offsets)
    except (AttributeError, NotImplementedError, RuntimeError):
        pytest.skip("this torch has no _grouped_mm on the CPU")
    wide, rank, layers = 128, 40, 3
    g = torch.Generator().manual_seed(0)
    x = torch.randn(ENDS[-1], wide, generator = g)
    loras = [(torch.randn(4, wide, rank, generator = g) * 0.05, torch.randn(4, rank, wide, generator = g) * 0.05, 1.0)
             for _ in range(layers)]

    def grads(supported, see):
        monkeypatch.setattr(mu, "_grouped_mm_supported_on", lambda device: supported)
        leaves = [t.clone().requires_grad_() for lora in loras for t in lora[:2]]
        h = x.clone().requires_grad_()
        for first, second in zip(leaves[::2], leaves[1::2]):
            h = h + mu._separated_lora_delta(h, (first, second, 1.0), offsets)
        with see:
            h.square().sum().backward()
        return [t.grad for t in leaves]

    seen = _GroupedOperands()
    got = grads(True, seen)
    products = [(a, b) for a, b in seen.given if b.dim() == 2]
    assert len(products) == 2 * layers
    for a, b in products:
        operand = a if a.shape[0] == rank else b
        behind = operand.untyped_storage().nbytes() - operand.itemsize * ENDS[-1] * rank
        assert behind == (kt._SPARE if padded else 0)
    for ours, loop in zip(got, grads(False, _GroupedOperands())):
        torch.testing.assert_close(ours, loop, rtol = 1e-4, atol = 1e-5)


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


@pytest.mark.parametrize("dtypes", [(torch.float32, torch.float32), (torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16)])
@pytest.mark.parametrize("path", ["loop", "traced", "backward"])
def test_backward_inside_autocast(padded, monkeypatch, path, dtypes):
    monkeypatch.setattr(mu, "_grouped_mm_supported_on", lambda device: False)
    x, w, grad, offsets, want = _case(24, 20)
    x, grad = x.to(dtypes[0]), grad.to(dtypes[1])
    if path == "backward":
        x, w = x.requires_grad_(), w.to(dtypes[0]).requires_grad_()
        out = mu._manual_grouped_mm_eager(x, w, offsets)
    with torch.autocast("cpu", dtype = torch.bfloat16), _RowSums(24, 20) as seen:
        if path == "backward":
            dw, = torch.autograd.grad(out, w, grad.to(out.dtype), create_graph = True)
        else:
            dw = (mu._grouped_mm_fp16_wgrad_eager if path == "loop" else mu._grouped_wgrad_traced)(x, grad, offsets)
    assert len(seen.behind) == (len(ENDS) if path == "traced" else 3)
    if padded:
        assert min(min(pair) for pair in seen.behind) >= kt._SPARE, seen.behind
    assert dw.dtype == dtypes[0]
    torch.testing.assert_close(dw.double(), want, rtol = 0.03, atol = 0.05)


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
    if wide % 8 == 0 and mu._grouped_mm_supported_on(x.device):
        w = torch.zeros(3, wide, out, dtype = x.dtype, device = x.device).requires_grad_()
        mu._torch_grouped_mm(x.requires_grad_(), w, offsets).backward(grad)
        assert (w.grad[2].double() - want).norm() < 0.01 * want.norm()
        print("torch._grouped_mm backward", wide, out)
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
