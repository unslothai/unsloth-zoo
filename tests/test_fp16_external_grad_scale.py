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

"""float16 loss scaled by a GradScaler the loss function was not told about (scaling = None): backward sees
grad_output = 65536 and scale 1. The factor 65536 is past float16's 65504, so it must not be cast to float16 before
the multiply (that gave inf / nan gradients); the gradients must equal 65536 x the unscaled ones."""

import pytest
import torch

from unsloth_zoo.fused_losses import cross_entropy_loss as ce
from unsloth_zoo.fused_losses import packed_head

V, H, SCALE = 64, 16, 65536.0


class PackedHead(torch.nn.Module):
    _unsloth_packed_lm_head = True

    def __init__(self, table):
        super().__init__()
        self.register_buffer("table", table)
        self.out_features, self.in_features = table.shape

    def unsloth_decode_rows(self, start, stop, dtype = None):
        return self.table[start:stop].to(dtype or self.table.dtype)

    def unsloth_gather_rows(self, index, dtype = None):
        return self.table.index_select(0, index).to(dtype or self.table.dtype)

    def unsloth_weight_meta(self):
        return torch.empty((0,), dtype = self.table.dtype)


def _data(dtype):
    g = torch.Generator().manual_seed(0)
    hidden = torch.randn(2, 9, H, generator = g).to(dtype)
    labels = torch.randint(0, V, (2, 9), generator = g)
    labels[0, :3] = -100
    return hidden, labels


def _grads(loss_fn, hidden, scale):
    x = hidden.clone().requires_grad_()
    (loss_fn(x) * scale).backward()
    return x.grad


def test_packed_head_ce_float16_external_scale(monkeypatch):
    monkeypatch.setattr(packed_head._chunked_logprob, "_COMPILE", False)
    hidden, labels = _data(torch.float16)
    head = PackedHead((torch.randn(V, H, generator = torch.Generator().manual_seed(1)) * 0.2).half())
    loss_fn = lambda x: packed_head.packed_head_ce_loss(head, x, labels)
    scaled, plain = _grads(loss_fn, hidden, SCALE), _grads(loss_fn, hidden, 1.0)
    assert torch.isfinite(scaled).all()
    torch.testing.assert_close(scaled.float() / SCALE, plain.float(), rtol = 2e-3, atol = 1e-6)


@pytest.mark.parametrize("train_head", [False, True])
def test_module_head_chunked_ce_float16_external_scale(monkeypatch, train_head):
    monkeypatch.setattr(ce, "_FUSED_CE_COMPILE_DISABLED", True)
    hidden, labels = _data(torch.float16)
    torch.manual_seed(1)
    head = torch.nn.Linear(H, V, bias = False).half()
    head.weight.data.mul_(0.2)
    head.weight.requires_grad_(train_head)
    targets = torch.cat((labels[:, 1:], torch.full_like(labels[:, :1], -100)), 1).reshape(-1)

    def loss_fn(x):
        return ce._module_head_chunked_ce(head, V, x, targets, None, None, {})

    plain = _grads(loss_fn, hidden, 1.0)
    plain_w = head.weight.grad.clone() if train_head else None
    head.weight.grad = None
    scaled = _grads(loss_fn, hidden, SCALE)
    assert torch.isfinite(scaled).all()
    torch.testing.assert_close(scaled.float() / SCALE, plain.float(), rtol = 2e-3, atol = 1e-6)
    if train_head:
        assert torch.isfinite(head.weight.grad).all()
        torch.testing.assert_close(head.weight.grad.float() / SCALE, plain_w.float(), rtol = 2e-3, atol = 1e-6)


@pytest.mark.parametrize("shape", [(), (7,), (5, 33), (2, 3, 9)])
@pytest.mark.parametrize("grad_dtype,dtype", [
    (torch.float16, torch.float16), (torch.float32, torch.float16), (torch.bfloat16, torch.bfloat16),
    (torch.float32, torch.float32), (torch.float32, torch.bfloat16),
])
def test_scale_grad_matches_float32_multiply(shape, grad_dtype, dtype):
    g = torch.Generator().manual_seed(0)
    grad = (torch.randn(shape, generator = g) * 1e-3).to(grad_dtype)
    for factor in (65536.0, 1.0, 1.0 / 3):
        factor = torch.tensor(factor)
        got = packed_head._scale_grad(grad, factor, dtype)
        if torch.float16 in (grad_dtype, dtype):
            want = (grad.float() * factor).to(dtype)
        else:  # bfloat16 / float32 keep the previous arithmetic
            want = (grad * factor.to(grad_dtype)).to(dtype)
        assert got.dtype == dtype and got.shape == grad.shape
        assert torch.equal(got, want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA for the allocator peak")
def test_scale_grad_float16_no_float32_copy():
    grad = torch.randn(4096, 1024, device = "cuda").half()
    factor = torch.tensor(65536.0, device = "cuda")
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = packed_head._scale_grad(grad, factor, torch.float16)
    torch.cuda.synchronize()
    # Only the float16 result is allocated (grad.float() * factor kept two float32 copies, 4x the output on top of it).
    assert torch.cuda.max_memory_allocated() - base <= out.numel() * out.element_size() + (1 << 20)
    assert torch.equal(out, (grad.float() * factor).half())
