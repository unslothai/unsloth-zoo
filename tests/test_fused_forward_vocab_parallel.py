# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The fused lm_head + CE forward hands a tensor parallel lm_head sharded by vocab rows (unsloth tp_native,
UNSLOTH_TP_VOCAB_PARALLEL=1) to its vocab-parallel CE: the fused kernel would read one DTensor shard as the whole
head and fail with "mixed torch.Tensor and DTensor"."""

import sys
import types

import pytest

torch = pytest.importorskip("torch")

from unsloth_zoo.fused_losses import forward_adapter


def _stub_tp_native(monkeypatch, active = True):
    calls = []

    def vocab_parallel_cross_entropy(head, hidden_states, labels, n_items = None, logit_softcapping = 0,
                                     logit_scale_multiply = 0, logit_scale_divide = 0, shift = True):
        calls.append(dict(head = head, hidden = hidden_states, labels = labels, n_items = n_items,
                          softcap = logit_softcapping, multiply = logit_scale_multiply,
                          divide = logit_scale_divide, shift = shift))
        return hidden_states.float().sum() * 0 + 1.5

    stub = types.ModuleType("unsloth.models.tp_native")
    stub.vocab_parallel_cross_entropy = vocab_parallel_cross_entropy
    stub.vocab_parallel_active = lambda head: active and bool(getattr(head, "_unsloth_vocab_parallel", False))
    monkeypatch.setitem(sys.modules, "unsloth.models.tp_native", stub)
    return calls


def _fused_stub(monkeypatch):
    calls = []

    def fused(**kwargs):
        calls.append(kwargs)
        return kwargs["hidden_states"].float().sum() * 0 + 2.5

    monkeypatch.setattr(forward_adapter, "unsloth_fused_ce_loss", fused)
    return calls


def _inputs():
    torch.manual_seed(0)
    head = torch.nn.Linear(8, 32, bias = False)
    hidden = torch.randn(2, 5, 8, requires_grad = True)
    labels = torch.randint(0, 32, (2, 5))
    return head, hidden, labels


def test_vocab_parallel_head_takes_the_vocab_parallel_loss(monkeypatch):
    vp = _stub_tp_native(monkeypatch)
    fused = _fused_stub(monkeypatch)
    head, hidden, labels = _inputs()
    head._unsloth_vocab_parallel = True
    n = torch.tensor(7)
    loss = forward_adapter.unsloth_fused_lm_head_loss(
        hidden, head, labels, vocab_size = 32, num_items_in_batch = n, logit_softcapping = 30.0,
        logit_scale_multiply = 0.5, logit_scale_divide = None,
    )
    assert not fused, "the fused CE kernel ran on a vocab-parallel head"
    assert len(vp) == 1
    c = vp[0]
    assert c["head"] is head and c["hidden"] is hidden and c["labels"] is labels and c["n_items"] is n
    assert (c["softcap"], c["multiply"], c["divide"], c["shift"]) == (30.0, 0.5, 0, True)
    assert float(loss) == 1.5
    loss.backward()  # a non-view tensor connected to the hidden states


def test_vocab_parallel_head_with_pre_shifted_labels(monkeypatch):
    vp = _stub_tp_native(monkeypatch)
    _fused_stub(monkeypatch)
    head, hidden, labels = _inputs()
    head._unsloth_vocab_parallel = True
    shifted = labels.roll(-1, dims = 1)
    forward_adapter.unsloth_fused_lm_head_loss(hidden, head, labels, shift_labels = shifted)
    assert vp[0]["labels"] is shifted and vp[0]["shift"] is False


def test_replicated_head_keeps_the_fused_kernel(monkeypatch):
    vp = _stub_tp_native(monkeypatch)
    fused = _fused_stub(monkeypatch)
    head, hidden, labels = _inputs()
    assert float(forward_adapter.unsloth_fused_lm_head_loss(hidden, head, labels)) == 2.5
    assert len(fused) == 1 and not vp


def test_flag_without_a_sharded_weight_keeps_the_fused_kernel(monkeypatch):
    vp = _stub_tp_native(monkeypatch, active = False)
    fused = _fused_stub(monkeypatch)
    head, hidden, labels = _inputs()
    head._unsloth_vocab_parallel = True
    forward_adapter.unsloth_fused_lm_head_loss(hidden, head, labels)
    assert len(fused) == 1 and not vp


def test_without_unsloth_loaded_keeps_the_fused_kernel(monkeypatch):
    monkeypatch.delitem(sys.modules, "unsloth.models.tp_native", raising = False)
    fused = _fused_stub(monkeypatch)
    head, hidden, labels = _inputs()
    head._unsloth_vocab_parallel = True
    forward_adapter.unsloth_fused_lm_head_loss(hidden, head, labels)
    assert len(fused) == 1
