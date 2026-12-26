# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch
import torch.utils.checkpoint as tuc

import unsloth_zoo.temporary_patches.moe_utils_fp8 as M

E, N, K = 2, 8, 4


@pytest.fixture
def bank(monkeypatch):
    refills = []

    def fake_dequant(base, quant, dtype, quant_kind = None):
        refills.append(base.shape[0])
        return base.to(dtype) * quant
    monkeypatch.setattr(M, "_dequantize_full_expert_weights", fake_dequant)
    torch.manual_seed(0)
    base = torch.randn(E, N, K).to(torch.float8_e4m3fn)
    quant = torch.tensor(0.5)
    return base, quant, refills


def _layer(x, base, quant, nbytes_after_release):
    dequantized = (base.to(torch.bfloat16) * quant).contiguous()
    out = torch.einsum("tk,enk->tn", x, dequantized)
    M._release_dequantized_banks_until_backward(out, x, ((dequantized, base, quant, None),))
    nbytes_after_release.append(dequantized.untyped_storage().nbytes())
    return out


def test_plain_forward_releases_and_refills_for_backward(bank):
    base, quant, refills = bank
    x = torch.randn(3, K, dtype = torch.bfloat16, requires_grad = True)
    seen = []
    out = _layer(x, base, quant, seen)
    assert seen == [0]
    out.float().square().sum().backward()
    assert sum(refills) == E
    ref_x = x.detach().clone().requires_grad_(True)
    torch.einsum("tk,enk->tn", ref_x, (base.to(torch.bfloat16) * quant)).float().square().sum().backward()
    assert torch.equal(x.grad, ref_x.grad)


def test_reentrant_checkpoint_recompute_keeps_the_bank(bank):
    base, quant, refills = bank
    x = torch.randn(3, K, dtype = torch.bfloat16, requires_grad = True)
    seen = []
    out = tuc.checkpoint(lambda h: _layer(h, base, quant, seen), x, use_reentrant = True)
    out.float().square().sum().backward()
    assert len(seen) == 2 and all(nbytes > 0 for nbytes in seen), seen
    assert refills == []
    ref_x = x.detach().clone().requires_grad_(True)
    torch.einsum("tk,enk->tn", ref_x, (base.to(torch.bfloat16) * quant)).float().square().sum().backward()
    assert torch.equal(x.grad, ref_x.grad)


def test_a_recompute_measured_as_a_kept_layer_releases_the_bank(bank):
    # Unsloth's planner measures one recompute as if the layer had no checkpoint; the gradient stays the same.
    from unsloth_zoo.gradient_checkpointing import _GC_RECOMPUTE_TLS, _gradient_checkpoint_recompute_marker, measured_as_kept_layer

    base, quant, refills = bank
    x = torch.randn(3, K, dtype = torch.bfloat16, requires_grad = True)
    seen = []

    def layer(h):
        if not torch.is_grad_enabled():
            return _layer(h, base, quant, seen)
        with _gradient_checkpoint_recompute_marker():
            _GC_RECOMPUTE_TLS.as_kept = True
            return _layer(h, base, quant, seen)

    out = tuc.checkpoint(layer, x, use_reentrant = True)
    out.float().square().sum().backward()
    assert len(seen) == 2 and seen[1] == 0 and sum(refills) == E
    assert not measured_as_kept_layer()
    ref_x = x.detach().clone().requires_grad_(True)
    torch.einsum("tk,enk->tn", ref_x, (base.to(torch.bfloat16) * quant)).float().square().sum().backward()
    assert torch.equal(x.grad, ref_x.grad)


def test_refill_keeps_the_block_size_of_a_non_aligned_bank():
    torch.manual_seed(0)
    experts, rows, hidden = 2, 256, 192
    base = torch.randn(experts, rows, hidden).to(torch.float8_e4m3fn)
    scale = torch.rand(experts, 2, 2) + 0.5
    base.block_size = scale.block_size = (128, 128)
    dequantized = M._dequantize_full_expert_weights(base, scale, torch.float32, quant_kind = "weight_scale_inv")
    reference = dequantized.clone()
    x = torch.randn(3, hidden, requires_grad = True)
    out = torch.nn.functional.linear(x, dequantized.view(-1, hidden))
    M._release_dequantized_banks_until_backward(out, x, ((dequantized, base, scale, "weight_scale_inv"),))
    out.square().sum().backward()
    ref_x = x.detach().clone().requires_grad_(True)
    torch.nn.functional.linear(ref_x, reference.view(-1, hidden)).square().sum().backward()
    assert torch.equal(x.grad, ref_x.grad)


def test_refilled_bank_is_released_when_the_expert_inputs_are_frozen(bank):
    base, quant, refills = bank
    x = torch.randn(3, K, dtype = torch.bfloat16)  # frozen inputs: no input hook to release on
    scale = torch.ones((), dtype = torch.bfloat16, requires_grad = True)
    dequantized = (base.to(torch.bfloat16) * quant).contiguous()
    out = torch.nn.functional.linear(x * scale, dequantized.view(-1, K))
    M._release_dequantized_banks_until_backward(out, x, ((dequantized, base, quant, None),))
    out.float().square().sum().backward()
    assert sum(refills) == E and scale.grad is not None
    assert dequantized.untyped_storage().nbytes() == 0


def test_non_reentrant_checkpoint_does_not_refill_the_discarded_bank(bank):
    base, quant, refills = bank
    x = torch.randn(3, K, dtype = torch.bfloat16, requires_grad = True)
    seen = []
    out = tuc.checkpoint(lambda h: _layer(h, base, quant, seen), x, use_reentrant = False)
    out.float().square().sum().backward()
    assert seen and all(nbytes > 0 for nbytes in seen), seen
    assert refills == []
    ref_x = x.detach().clone().requires_grad_(True)
    torch.einsum("tk,enk->tn", ref_x, (base.to(torch.bfloat16) * quant)).float().square().sum().backward()
    assert torch.equal(x.grad, ref_x.grad)


def test_bank_is_kept_when_checkpoint_hooks_cannot_be_inspected(bank, monkeypatch):
    # torch 2.6 cannot see a non-reentrant checkpoint, so the bank must stay.
    base, quant, refills = bank
    monkeypatch.delattr(torch._C._autograd, "_top_saved_tensors_default_hooks", raising = False)
    x = torch.randn(3, K, dtype = torch.bfloat16, requires_grad = True)
    seen = []
    out = _layer(x, base, quant, seen)
    assert seen == [E * N * K * 2]
    out.float().square().sum().backward()
    assert refills == []


@pytest.mark.parametrize("scale_shape", [(16, 1), (16, N)])
def test_refill_slices_per_expert_2d_scales(scale_shape):
    torch.manual_seed(0)
    base = torch.randn(16, N, K).to(torch.float8_e4m3fn)
    scale = torch.rand(*scale_shape) + 0.5
    want = M._dequantize_full_expert_weights(base, scale, torch.bfloat16)
    assert want is not None
    dequantized = want.clone().contiguous()
    x = torch.randn(3, K, dtype = torch.bfloat16, requires_grad = True)
    out = torch.einsum("tk,enk->tn", x, dequantized)
    M._release_dequantized_banks_until_backward(out, x, ((dequantized, base, scale, None),))
    assert dequantized.untyped_storage().nbytes() == 0
    out.float().square().sum().backward()
    ref_x = x.detach().clone().requires_grad_(True)
    torch.einsum("tk,enk->tn", ref_x, want).float().square().sum().backward()
    assert torch.equal(x.grad, ref_x.grad)


def test_refilled_bank_is_released_when_autograd_prunes_the_input_gradient(bank):
    # Asking only for r's gradient refills the bank but prunes x, so x's release hook never fires.
    base, quant, refills = bank
    x = torch.randn(3, K, dtype = torch.bfloat16, requires_grad = True)
    r = torch.rand(3, N, dtype = torch.bfloat16, requires_grad = True)
    dequantized = (base.to(torch.bfloat16) * quant).contiguous()
    out = torch.einsum("tk,enk->tn", x, dequantized) * r
    M._release_dequantized_banks_until_backward(out, x, ((dequantized, base, quant, None),))
    (gr,) = torch.autograd.grad(out.float().square().sum(), [r])
    assert sum(refills) == E and gr is not None
    assert dequantized.untyped_storage().nbytes() == 0


def test_create_graph_backward_keeps_the_bank_for_the_second_derivative(bank):
    base, quant, refills = bank
    x = torch.randn(3, K, dtype = torch.float32, requires_grad = True)
    dequantized = (base.to(torch.float32) * quant).contiguous()
    out = x @ dequantized.view(E * N, K).t()
    M._release_dequantized_banks_until_backward(out, x, ((dequantized, base, quant, None),))
    (g,) = torch.autograd.grad(out.square().sum(), x, create_graph = True)
    (h,) = torch.autograd.grad(g.square().sum(), x)  # needs the banks the first backward saved
    ref_x = x.detach().clone().requires_grad_(True)
    ref = ref_x @ (base.to(torch.float32) * quant).view(E * N, K).t()
    (rg,) = torch.autograd.grad(ref.square().sum(), ref_x, create_graph = True)
    (rh,) = torch.autograd.grad(rg.square().sum(), ref_x)
    assert torch.equal(g, rg) and torch.equal(h, rh)
