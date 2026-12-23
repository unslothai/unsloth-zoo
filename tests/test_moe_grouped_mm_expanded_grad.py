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

"""torch._grouped_mm's backward rejects an expanded output gradient (what y.sum(1) sends back); ours must not."""

import pytest
import torch

from unsloth_zoo.temporary_patches import moe_grouped_modulelist as GM
from unsloth_zoo.temporary_patches import moe_utils as MU

E, ROWS, K, N = 4, 16, 64, 32


def _native_works(dtype):
    try:
        torch._grouped_mm(torch.randn(8, 16, dtype = dtype), torch.randn(1, 16, 16, dtype = dtype),
                          offs = torch.tensor([8], dtype = torch.int32))
        return True
    except (AttributeError, RuntimeError, NotImplementedError):
        return False


@pytest.fixture(autouse = True)
def _native_route(monkeypatch):
    monkeypatch.setattr(MU, "_grouped_mm_supported_on", lambda device: True)   # the route a GPU takes


def _grads(fn, dtype, reduce, N = N):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(E * ROWS, K, generator = g).to(dtype).requires_grad_()
    w = torch.randn(E, N, K, generator = g).to(dtype).requires_grad_()
    y = fn(x, w.transpose(-2, -1), torch.arange(1, E + 1, dtype = torch.int32) * ROWS)
    reduce(y).backward()
    return x.grad.float(), w.grad.float()


def _loop(x, w, ends):
    return torch.cat([x[e * ROWS:(e + 1) * ROWS] @ w[e] for e in range(E)])


REDUCE = {
    "row_sum": lambda y: y.sum(1).float().square().mean(),       # gradient strides [1, 0]
    "column_sum": lambda y: y.sum(0).float().square().mean(),    # [0, 1]
    "sum": lambda y: y.sum(),                                     # [0, 0]
}


@pytest.mark.parametrize("reduce", REDUCE)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("fn", [MU._grouped_mm_with_backward_fix, GM._grouped_mm_fix])
def test_eager_backward_takes_an_expanded_gradient(fn, dtype, reduce):
    if not _native_works(dtype):
        pytest.skip("reason: torch._grouped_mm has no CPU kernel for this dtype in this torch")
    for got, want in zip(_grads(fn, dtype, REDUCE[reduce]), _grads(_loop, dtype, REDUCE[reduce])):
        assert torch.allclose(got, want, rtol = 3e-2, atol = 3e-2 * want.abs().max().item())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_compiled_backward_takes_an_expanded_gradient(dtype):
    if not _native_works(dtype):
        pytest.skip("reason: torch._grouped_mm has no CPU kernel for this dtype in this torch")
    fn = torch.compile(lambda x, w, ends: MU._grouped_mm_with_backward_fix(x, w, ends).sum(1), backend = "aot_eager",
                       fullgraph = True)
    reduce = lambda y: y.float().square().mean()
    for got, want in zip(_grads(fn, dtype, reduce), _grads(lambda *a: _loop(*a).sum(1), dtype, reduce)):
        assert torch.allclose(got, want, rtol = 3e-2, atol = 3e-2 * want.abs().max().item())


IN_PLACE = {
    "add_": lambda y: y.add_(1),
    "silu": lambda y: torch.nn.functional.silu(y, inplace = True),
    "slice_mul_": lambda y: (y[:3].mul_(2), y)[1],
}


@pytest.mark.parametrize("op", IN_PLACE)
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("out", [N, N - 1])   # N - 1: the padded route, a slice of the wider product
def test_output_can_be_changed_in_place(op, compiled, out):
    if not _native_works(torch.bfloat16):
        pytest.skip("reason: torch._grouped_mm has no CPU kernel for bf16 in this torch")
    fn = lambda x, w, ends: IN_PLACE[op](MU._grouped_mm_with_backward_fix(x, w, ends))
    if compiled:
        fn = torch.compile(fn, backend = "aot_eager", fullgraph = True)
    reduce = lambda y: y.float().square().mean()
    for got, want in zip(_grads(fn, torch.bfloat16, reduce, out),
                         _grads(lambda *a: IN_PLACE[op](_loop(*a)), torch.bfloat16, reduce, out)):
        assert torch.allclose(got, want, rtol = 3e-2, atol = 3e-2 * want.abs().max().item())


def test_contiguous_gradient_is_not_copied():
    if not _native_works(torch.bfloat16):
        pytest.skip("reason: torch._grouped_mm has no CPU kernel for bf16 in this torch")
    x, w = torch.randn(8, 16, dtype = torch.bfloat16, requires_grad = True), torch.randn(1, 16, 16, dtype = torch.bfloat16)
    y = MU._torch_grouped_mm(x, w, torch.tensor([8], dtype = torch.int32))
    seen = []
    y.register_hook(lambda grad: seen.append(grad.data_ptr()))   # runs after the hook that hands on a contiguous gradient
    g = torch.randn(8, 16, dtype = torch.bfloat16)
    y.backward(g)
    assert seen == [g.data_ptr()]
