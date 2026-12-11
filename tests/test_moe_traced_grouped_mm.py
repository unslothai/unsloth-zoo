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

"""The traced grouped GEMM fallback runs on ATen alone: no Triton or custom-op gate."""
import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from unsloth_zoo.temporary_patches import moe_utils as MU


def _reference(inputs, weight, offsets):
    out = torch.zeros(inputs.shape[0], weight.shape[-1], dtype = inputs.dtype)
    start = 0
    for e, end in enumerate(offsets.tolist()):
        out[start:end] = (inputs[start:end].float() @ weight[e].float()).to(inputs.dtype)
        start = end
    return out



def _saved_bytes(fn):
    seen = {}

    def pack(t):
        storage = t.untyped_storage()
        seen[storage.data_ptr()] = storage.nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = fn()
    return out, sum(seen.values())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_traced_grouped_mm_saves_its_input_once_not_per_expert(dtype):
    gen = torch.Generator().manual_seed(0)
    experts, rows, k, n = 16, 64, 32, 8
    x = torch.randn(rows, k, generator = gen).to(dtype).requires_grad_()
    w = torch.randn(experts, k, n, generator = gen).to(dtype).requires_grad_()
    offsets = torch.arange(1, experts + 1, dtype = torch.int32) * (rows // experts)
    out, saved = _saved_bytes(lambda: MU._grouped_mm_traced(x, w, offsets))
    budget = x.numel() * x.element_size() + w.numel() * w.element_size() + rows * 8 + 4 * experts
    assert saved <= budget, (saved, budget)
    g = torch.randn(out.shape, generator = gen).to(dtype)
    dx, dw = torch.autograd.grad(out, (x, w), g)
    x64, w64 = x.detach().double().requires_grad_(), w.detach().double().requires_grad_()
    want = _reference(x64, w64, offsets)
    want_dx, want_dw = torch.autograd.grad(want, (x64, w64), g.double())
    tol = dict(rtol = 1e-5, atol = 1e-5) if dtype == torch.float32 else dict(rtol = 2e-2, atol = 2e-2)
    torch.testing.assert_close(out.double(), want, **tol)
    torch.testing.assert_close(dx.double(), want_dx, **tol)
    torch.testing.assert_close(dw.double(), want_dw, **tol)


def test_traced_grouped_mm_training_trace_replays_new_offsets():
    gen = torch.Generator().manual_seed(0)
    x = torch.randint(-2, 3, (6, 8), generator = gen).float()
    w = torch.randint(-2, 3, (2, 8, 4), generator = gen).float()
    g = torch.randint(-2, 3, (6, 4), generator = gen).float()

    def step(x, w, offsets, g):
        x, w = x.requires_grad_(), w.requires_grad_()
        out = MU._grouped_mm_traced(x, w, offsets)
        return (out, *torch.autograd.grad(out, (x, w), g))

    gm = make_fx(step)(x.clone(), w.clone(), torch.tensor([2, 4], dtype = torch.int32), g)
    for offsets in ([1, 4], [3, 6]):
        offsets = torch.tensor(offsets, dtype = torch.int32)
        x64, w64 = x.double().requires_grad_(), w.double().requires_grad_()
        want = _reference(x64, w64, offsets)
        want = (want, *torch.autograd.grad(want, (x64, w64), g.double()))
        for got, ref in zip(gm(x.clone(), w.clone(), offsets, g), want):
            torch.testing.assert_close(got.double(), ref)


@pytest.mark.parametrize("pair", [(torch.float16, torch.bfloat16), (torch.bfloat16, torch.float16)])
def test_traced_wgrad_under_the_other_16bit_autocast(pair):
    operand, autocast = pair
    x, g = torch.randn(4, 2).to(operand), torch.randn(4, 3).to(operand)
    offsets = torch.tensor([2, 4], dtype = torch.int32)
    with torch.autocast("cpu", dtype = autocast):
        dw = MU._grouped_wgrad_traced(x, g, offsets)
    assert dw.dtype == operand



def _problem(rows = 8, experts = 3, k = 7, n = 5):
    gen = torch.Generator().manual_seed(0)
    x = torch.randint(-2, 3, (rows, k), generator = gen).float()
    w = torch.randint(-2, 3, (experts, k, n), generator = gen).float()
    g = torch.randint(-2, 3, (rows, n), generator = gen).float()
    return x, w, torch.tensor([2, 5, rows], dtype = torch.int32), g


def _dw_oracle(x, w, offsets, g):
    w64 = w.double().requires_grad_()
    return torch.autograd.grad(_reference(x.double(), w64, offsets), w64, g.double())[0]


def test_traced_grouped_mm_under_func_grad_trace():
    x, w, offsets, g = _problem()
    step = lambda x, w, o, g: torch.func.grad(lambda wi: (MU._grouped_mm_traced(x, wi, o) * g).sum())(w)
    gm = make_fx(step)(x, w, offsets, g)
    for o in (offsets, torch.tensor([1, 6, 8], dtype = torch.int32)):
        torch.testing.assert_close(gm(x, w, o, g).double(), _dw_oracle(x, w, o, g))


def test_traced_grouped_mm_under_func_jvp_trace():
    x, w, offsets, _ = _problem()
    t = torch.ones_like(x)
    step = lambda x, w, o: torch.func.jvp(lambda a: MU._grouped_mm_traced(a, w, o), (x,), (t,))
    gm = make_fx(step)(x, w, offsets)
    out, tangent = gm(x, w, offsets)
    torch.testing.assert_close(out, _reference(x, w, offsets))
    torch.testing.assert_close(tangent, _reference(t, w, offsets))


def test_traced_grouped_mm_weight_grad_of_inference_mode_features():
    x, w, offsets, g = _problem()

    def step(w, o, g):
        with torch.inference_mode():
            features = x.clone()
        return torch.autograd.grad(MU._grouped_mm_traced(features, w, o), w, g)[0]

    w = w.requires_grad_()
    gm = make_fx(step)(w, offsets, g)
    torch.testing.assert_close(gm(w, offsets, g).double(), _dw_oracle(x, w.detach(), offsets, g))


def test_traced_grouped_mm_meta_joint_trace():
    a = torch.empty((8, 7), device = "meta", requires_grad = True)
    b = torch.empty((3, 7, 5), device = "meta", requires_grad = True)
    o = torch.empty((3,), device = "meta", dtype = torch.int32)
    gm = make_fx(lambda a, b, o: torch.autograd.grad(MU._grouped_mm_traced(a, b, o).sum(), (a, b)))(a, b, o)
    assert [list(t.shape) for t in gm(a, b, o)] == [[8, 7], [3, 7, 5]]


def test_traced_grouped_mm_frozen_weight_saves_no_input():
    x, w, offsets, g = _problem(rows = 64, experts = 16, k = 32, n = 8)
    offsets = torch.arange(1, 17, dtype = torch.int32) * 4
    x = x.requires_grad_()
    out, saved = _saved_bytes(lambda: MU._grouped_mm_traced(x, w, offsets))
    assert saved <= w.numel() * w.element_size() + 64 * 8, saved
    (dx,) = torch.autograd.grad(out, x, g)
    x64 = x.detach().double().requires_grad_()
    torch.testing.assert_close(dx.double(), torch.autograd.grad(_reference(x64, w.double(), offsets), x64, g.double())[0])


def test_traced_grouped_mm_weight_only_grad_under_autocast_saves_no_weight():
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(4, 256, generator = gen)
    w = torch.randn(16, 256, 256, generator = gen).requires_grad_()
    offsets = torch.tensor([1, 2, 3] + [4] * 13, dtype = torch.int32)
    with torch.autocast("cpu", dtype = torch.bfloat16):
        out, saved = _saved_bytes(lambda: MU._grouped_mm_traced(x, w, offsets))
    assert saved <= x.numel() * x.element_size() + 4 * 8, saved
    (dw,) = torch.autograd.grad(out, w, torch.ones_like(out))
    want = _dw_oracle(x.bfloat16().float(), w.detach(), offsets, torch.ones(4, 256))
    torch.testing.assert_close(dw.double(), want, rtol = 2e-2, atol = 2e-2)
