# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""Packed LM head cross entropy (fused_losses.packed_head): a head that decodes vocabulary rows on request is scored
one chunk at a time, never through its whole `weight`, and matches the dense loss and hidden-state gradient."""

import pytest
import torch

import unsloth_zoo.fused_losses.packed_head as packed_head
from unsloth_zoo.fused_losses.cross_entropy_loss import unsloth_fused_ce_loss
from unsloth_zoo.fused_losses.forward_adapter import lm_head_fake_quantize, unsloth_fused_lm_head_loss


class PackedHead(torch.nn.Module):
    """Protocol stand-in: rows come from a stored table, and reading `weight` fails the test."""

    _unsloth_packed_lm_head = True

    def __init__(self, table):
        super().__init__()
        self.register_buffer("table", table)
        self.out_features, self.in_features = table.shape
        self.decoded_rows = 0

    @property
    def weight(self):
        raise AssertionError("the packed head's whole weight was read")

    def unsloth_decode_rows(self, start, stop, dtype = None):
        self.decoded_rows += stop - start
        return self.table[start:stop].to(dtype or self.table.dtype)

    def unsloth_gather_rows(self, index, dtype = None):
        return self.table.index_select(0, index).to(dtype or self.table.dtype)

    def unsloth_weight_meta(self):
        return torch.empty((0,), dtype = self.table.dtype, device = self.table.device)

    def forward(self, x):
        return x.to(self.table.dtype) @ self.table.t()


def _reference(hidden, table, labels, n_items = None, multiply = 0.0, divide = 0.0, softcap = 0.0):
    z = hidden.double() @ table.double().t()
    if multiply:
        z = z * multiply
    if divide:
        z = z / divide
    if softcap:
        z = torch.tanh(z / softcap) * softcap
    shifted = torch.cat((labels[:, 1:], torch.full_like(labels[:, :1], -100)), 1).reshape(-1)
    nll = torch.nn.functional.cross_entropy(z.reshape(-1, z.shape[-1]), shifted, ignore_index = -100, reduction = "sum")
    count = (shifted != -100).sum() if n_items is None else n_items
    return nll / max(int(count), 1)


@pytest.mark.parametrize("chunk", [7, 64, 0])
@pytest.mark.parametrize("transform", [{}, {"logit_softcapping": 3.0}, {"logit_scale_multiply": 0.6},
                                       {"logit_scale_divide": 1.7}])
def test_packed_head_loss_and_grad_match_float64(monkeypatch, chunk, transform):
    monkeypatch.setattr(packed_head, "_VOCAB_CHUNK", chunk)
    torch.manual_seed(0)
    V, H = 100, 32
    table = torch.randn(V, H) * 0.3
    hidden = (torch.randn(2, 11, H) * 2).requires_grad_()
    labels = torch.randint(0, V, (2, 11))
    labels[0, :4] = -100
    head = PackedHead(table)
    calls = packed_head._PACKED_HEAD_CE_CALLS
    loss = unsloth_fused_ce_loss(None, hidden, None, None, labels, lm_head_module = head, **transform)
    loss.backward()
    assert packed_head._PACKED_HEAD_CE_CALLS == calls + 1
    # Every vocabulary row decoded exactly once per step.
    assert head.decoded_rows == V
    h64 = hidden.detach().double().requires_grad_()
    ref = _reference(h64, table, labels,
                     multiply = transform.get("logit_scale_multiply", 0.0),
                     divide = transform.get("logit_scale_divide", 0.0),
                     softcap = transform.get("logit_softcapping", 0.0))
    ref.backward()
    torch.testing.assert_close(loss.double(), ref, rtol = 1e-6, atol = 1e-6)
    torch.testing.assert_close(hidden.grad.double(), h64.grad, rtol = 1e-5, atol = 1e-7)


def test_packed_head_n_items_scaler_and_eval():
    torch.manual_seed(1)
    V, H = 50, 16
    table = torch.randn(V, H)
    head = PackedHead(table)
    hidden = torch.randn(1, 9, H, requires_grad = True)
    labels = torch.randint(0, V, (1, 9))
    loss = unsloth_fused_ce_loss(None, hidden, None, None, labels, n_items = torch.tensor(5), scaling = 64.0,
                                 lm_head_module = head)
    (loss * 64.0).backward()
    h64 = hidden.detach().double().requires_grad_()
    ref = _reference(h64, table, labels, n_items = 5)
    (ref * 64.0).backward()
    torch.testing.assert_close(loss.double(), ref, rtol = 1e-6, atol = 1e-6)
    torch.testing.assert_close(hidden.grad.double(), h64.grad, rtol = 1e-5, atol = 1e-6)
    with torch.no_grad():
        evaluated = unsloth_fused_ce_loss(None, hidden, None, None, labels, lm_head_module = head)
    torch.testing.assert_close(evaluated.double(), _reference(hidden.detach(), table, labels), rtol = 1e-6,
                               atol = 1e-6)


def test_packed_head_no_labelled_rows_gives_zero_loss_and_grad():
    head = PackedHead(torch.randn(20, 8))
    hidden = torch.randn(1, 5, 8, requires_grad = True)
    labels = torch.full((1, 5), -100)
    loss = unsloth_fused_ce_loss(None, hidden, None, None, labels, lm_head_module = head)
    loss.backward()
    assert loss.item() == 0.0 and torch.count_nonzero(hidden.grad) == 0


def test_label_smoothing_scores_the_head_forward():
    torch.manual_seed(2)
    table = torch.randn(30, 8)
    head = PackedHead(table)
    hidden = torch.randn(1, 6, 8)
    labels = torch.randint(0, 30, (1, 6))
    calls = packed_head._PACKED_HEAD_CE_CALLS
    loss = unsloth_fused_ce_loss(None, hidden, None, None, labels, lm_head_module = head, label_smoothing = 0.1)
    assert packed_head._PACKED_HEAD_CE_CALLS == calls
    z = hidden.reshape(-1, 8) @ table.t()
    shifted = torch.cat((labels[:, 1:], torch.full_like(labels[:, :1], -100)), 1).reshape(-1)
    ref = torch.nn.functional.cross_entropy(z, shifted, ignore_index = -100, label_smoothing = 0.1)
    torch.testing.assert_close(loss, ref, rtol = 1e-5, atol = 1e-6)


def test_forward_adapter_never_reads_the_packed_weight():
    torch.manual_seed(3)
    table = torch.randn(40, 8)
    head = PackedHead(table)
    hidden = torch.randn(1, 7, 8)
    assert lm_head_fake_quantize(head, hidden)[1] is None
    assert packed_head.lm_head_weight_meta(head).dtype == table.dtype
    labels = torch.randint(0, 40, (1, 7))
    loss = unsloth_fused_lm_head_loss(hidden, head, labels, vocab_size = 40)
    torch.testing.assert_close(loss.double(), _reference(hidden, table, labels), rtol = 1e-6, atol = 1e-6)
    dense = torch.nn.Linear(8, 40, bias = False)
    assert packed_head.lm_head_weight_meta(dense) is dense.weight


def test_compiled_forward_templates_read_head_metadata_without_weight():
    from unsloth_zoo import compiler
    import inspect

    source = inspect.getsource(compiler)
    # The generated CausalLM forwards read dtype / device / requires_grad through lm_head_weight_meta.
    assert "self.lm_head.weight.requires_grad" not in source
    assert "lm_head_on_old_cuda_arch(self.lm_head.weight)" not in source
    assert "lm_head_weight_meta(self.lm_head).requires_grad" in source
