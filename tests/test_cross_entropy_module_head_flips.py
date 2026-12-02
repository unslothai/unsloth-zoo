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

"""Live PEFT LM head cross entropy against an independent oracle (the head's own forward on every row plus
torch cross entropy, float64): VeLoRA's batch projection, gradient hooks on head tensors, an unused trainable
adapter, and the all-rows fallback's saved tensor bytes. CPU only."""

import copy

import pytest
import torch
import torch.nn.functional as F

peft = pytest.importorskip("peft")
from unsloth_zoo.fused_losses import cross_entropy_loss as ce  # noqa: E402
from unsloth_zoo.fused_losses import unsloth_fused_ce_loss  # noqa: E402

V, H, B, T = 50, 16, 2, 11


@pytest.fixture(autouse = True)
def _fresh_state(monkeypatch):
    monkeypatch.setattr(ce, "_FUSED_CE_COMPILE_DISABLED", True)
    monkeypatch.setattr(ce, "_WARNED_MODULE_HEADS", set())
    monkeypatch.setattr(ce, "_CHUNKED_MODULE_HEAD", True, raising = False)
    monkeypatch.setattr(ce, "_MODULE_HEAD_ROWS", 4, raising = False)


class _Toy(torch.nn.Module):
    def __init__(self, vocab = V):
        super().__init__()
        self.proj = torch.nn.Linear(H, H)
        self.lm_head = torch.nn.Linear(H, vocab, bias = False)


def _peft_head(dtype = torch.float64, vocab = V, **cfg):
    torch.manual_seed(0)
    cfg.setdefault("init_lora_weights", False)
    config = peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["lm_head"], **cfg)
    return peft.get_peft_model(_Toy(vocab).to(dtype), config).train().base_model.model.lm_head


def _labels(all_ignored = False):
    labels = torch.randint(0, V, (B, T), generator = torch.Generator().manual_seed(1))
    labels[0, :5] = -100  # prompt rows
    labels[1, 7] = -100
    if all_ignored:
        labels.fill_(-100)
    return labels


def _hidden(dtype = torch.float64):
    return torch.randn(B, T, H, dtype = dtype, generator = torch.Generator().manual_seed(2))


def _trainable(head):
    return [p for p in head.parameters() if p.requires_grad]


def _zoo(head, hidden, labels, **kw):
    """unsloth_fused_ce_loss through the live head; returns (loss, [param grads], hidden grad, chunked calls)."""
    for p in head.parameters():
        p.grad = None
    h = hidden.detach().requires_grad_(True)
    before = ce._MODULE_HEAD_CHUNKED_CALLS
    loss = unsloth_fused_ce_loss(trainer = None, hidden_states = h, lm_head_weight = head.base_layer.weight,
                                 lm_head_bias = None, labels = labels, torch_compile = False, shift_labels = False,
                                 lm_head_module = head, **kw)
    (loss * 3.0).backward()
    grads = [None if p.grad is None else p.grad.clone() for p in _trainable(head)]
    return loss.detach(), grads, h.grad, ce._MODULE_HEAD_CHUNKED_CALLS - before


def _oracle(head, hidden, labels):
    """The head's own forward on every row and torch cross entropy (sum / labelled tokens)."""
    for p in head.parameters():
        p.grad = None
    h = hidden.detach().requires_grad_(True)
    logits = head(h).reshape(-1, V)
    target = labels.reshape(-1)
    loss = F.cross_entropy(logits, target, ignore_index = -100, reduction = "sum") / (target != -100).sum()
    (loss * 3.0).backward()
    grads = [None if p.grad is None else p.grad.clone() for p in _trainable(head)]
    return loss.detach(), grads, h.grad


def _assert_matches(got, want):
    torch.testing.assert_close(got[0].double(), want[0].double(), rtol = 1e-6, atol = 1e-7)
    assert len(got[1]) == len(want[1])
    for g, w in zip(got[1], want[1]):
        assert (g is None) == (w is None)
        if w is not None:
            torch.testing.assert_close(g, w, rtol = 1e-5, atol = 1e-7)
    torch.testing.assert_close(got[2], want[2], rtol = 1e-5, atol = 1e-7)


# A-12: VeLoRA batch_average projects onto the normalized mean of every input row of the call; zeroing the
# ignored rows' inputs first changed that mean (25% lora_A gradient error) while the loss stayed the same.
@pytest.mark.skipif(not hasattr(peft, "VeloraConfig"), reason = "VeLoRA needs PEFT >= 0.20")
@pytest.mark.parametrize("init_type", ["batch_average", "batch_average_once"])
def test_velora_head_matches_direct_peft_forward(init_type):
    head = _peft_head(velora_config = peft.VeloraConfig(num_groups = 4, init_type = init_type))
    ref = copy.deepcopy(head)
    hidden, labels = _hidden(), _labels()
    got = _zoo(head, hidden, labels)
    want = _oracle(ref, hidden, labels)
    assert got[3] == 0  # VeLoRA keeps the single all-rows head call
    _assert_matches(got[:3], want)


# A-12 counterpart: a row-wise head still zeroes the ignored rows' inputs (half precision overflow guard).
def test_rowwise_head_still_zeroes_ignored_inputs(monkeypatch):
    monkeypatch.setattr(ce, "_CHUNKED_MODULE_HEAD", False, raising = False)
    head = _peft_head()
    seen = []
    head.register_forward_pre_hook(lambda m, args: seen.append(args[0].detach().clone()))
    labels = _labels()
    _zoo(head, _hidden(), labels)
    assert len(seen) == 1
    ignored = labels == -100
    assert (seen[0][ignored] == 0).all() and (seen[0][~ignored] != 0).any()


@pytest.mark.skipif(not hasattr(peft, "MontecloraConfig"), reason = "MonteCLoRA needs PEFT >= 0.20")
def test_row_independent_variant_still_zeroes_ignored_inputs():
    # MonteCLoRA keeps the all-rows call (one sample per loss) and is row-independent: inputs still zeroed.
    head = _peft_head(lora_dropout = 0.25, monteclora_config = peft.MontecloraConfig(num_samples = 2))
    seen = []
    head.register_forward_pre_hook(lambda m, args: seen.append(args[0].detach().clone()))
    labels = _labels()
    _zoo(head, _hidden(), labels)
    assert len(seen) == 1
    assert (seen[0][labels == -100] == 0).all()


# A-13: the chunked route passed the live parameters to autograd.grad once per chunk and returned their gradient
# again from the outer Function, so a tensor hook ran once per chunk and once more (gradient 2x wrong).
@pytest.mark.parametrize("chunked", [True, False])
def test_head_parameter_hook_runs_once(chunked, monkeypatch):
    monkeypatch.setattr(ce, "_CHUNKED_MODULE_HEAD", chunked, raising = False)
    head = _peft_head()
    ref = copy.deepcopy(head)
    calls = []

    def hook(g):
        calls.append(1)
        return 2 * g

    head.lora_B["default"].weight.register_hook(hook)
    ref.lora_B["default"].weight.register_hook(lambda g: 2 * g)
    hidden, labels = _hidden(), _labels()
    got = _zoo(head, hidden, labels)
    want = _oracle(ref, hidden, labels)
    assert len(calls) == 1, calls
    _assert_matches(got[:3], want)


def test_hook_free_head_stays_chunked():
    head = _peft_head()
    ref = copy.deepcopy(head)
    hidden, labels = _hidden(), _labels()
    got = _zoo(head, hidden, labels)
    assert got[3] == 1
    _assert_matches(got[:3], _oracle(ref, hidden, labels))


def _two_adapter_head():
    torch.manual_seed(0)
    cfg = dict(r = 4, lora_alpha = 8, target_modules = ["lm_head"], init_lora_weights = False)
    model = peft.get_peft_model(_Toy().to(torch.float64), peft.LoraConfig(**cfg)).train()
    model.add_adapter("parked", peft.LoraConfig(**cfg))
    model.set_adapter("default")
    model.to(torch.float64)
    head = model.base_model.model.lm_head
    parked = head.lora_A["parked"].weight
    parked.requires_grad_(True)  # left optimizer eligible though its adapter is not active
    return head, parked


# A-14: the chunked route turned the parked adapter's absent gradient into zeros, so AdamW weight decay moved it
# (1.0 -> 0.99) while the all-rows route left it untouched.
@pytest.mark.parametrize("chunked", [True, False])
def test_unused_adapter_keeps_no_gradient(chunked, monkeypatch):
    monkeypatch.setattr(ce, "_CHUNKED_MODULE_HEAD", chunked, raising = False)
    head, parked = _two_adapter_head()
    ref = copy.deepcopy(head)
    with torch.no_grad():
        parked.fill_(1.0)
    hidden, labels = _hidden(), _labels()
    got = _zoo(head, hidden, labels)
    assert got[3] == int(chunked)
    assert parked.grad is None
    want = _oracle(ref, hidden, labels)
    _assert_matches(got[:3], want)
    opt = torch.optim.AdamW([p for p in head.parameters() if p.requires_grad], lr = 0.1, weight_decay = 0.1)
    opt.step()
    assert (parked == 1.0).all()


def test_used_parameter_with_zero_gradient_keeps_a_zero_tensor():
    # lora_B = 0 (the default init) makes lora_A's gradient exactly zero, but lora_A is used: zeros, not None.
    head = _peft_head(init_lora_weights = True)
    ref = copy.deepcopy(head)
    hidden, labels = _hidden(), _labels()
    got = _zoo(head, hidden, labels)
    assert got[3] == 1
    lora_a = got[1][[id(p) for p in _trainable(head)].index(id(head.lora_A["default"].weight))]
    assert lora_a is not None and (lora_a == 0).all()
    _assert_matches(got[:3], _oracle(ref, hidden, labels))


@pytest.mark.parametrize("chunked", [True, False])
def test_all_ignored_batch_gives_zero_gradients(chunked, monkeypatch):
    monkeypatch.setattr(ce, "_CHUNKED_MODULE_HEAD", chunked, raising = False)
    head = _peft_head()
    loss, grads, h_grad, _ = _zoo(head, _hidden(), _labels(all_ignored = True))
    assert float(loss) == 0.0
    assert all(g is not None and (g == 0).all() for g in grads)
    assert (h_grad == 0).all()


# A-6: after the all-rows head call, plain cross entropy used to upcast the whole vocabulary tensor to float32 and
# keep float32 copies for backward; the row-bounded cross_entropy_rows keeps only the logits and row statistics.
def _saved_bytes(fn, params):
    """Bytes of the floating storages autograd saves for backward, parameters excluded (activation memory)."""
    storages = {}
    skip = {p.untyped_storage().data_ptr() for p in params}

    def pack(t):
        ptr = t.untyped_storage().data_ptr()
        if t.is_floating_point() and ptr not in skip:
            storages[ptr] = t.untyped_storage().nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = fn()
    return out, sum(storages.values())


def test_all_rows_plain_ce_saves_no_float32_vocabulary_copy(monkeypatch):
    vocab = 4096
    monkeypatch.setattr(ce, "_CHUNKED_MODULE_HEAD", False, raising = False)
    head = _peft_head(torch.bfloat16, vocab = vocab)
    hidden = torch.randn(B, T, H, dtype = torch.bfloat16, requires_grad = True)
    labels = torch.randint(0, vocab, (B, T), generator = torch.Generator().manual_seed(1))
    labels[0, :5] = -100
    loss, saved = _saved_bytes(lambda: unsloth_fused_ce_loss(
        trainer = None, hidden_states = hidden, lm_head_weight = head.base_layer.weight, lm_head_bias = None,
        labels = labels, torch_compile = False, shift_labels = False, lm_head_module = head), head.parameters())
    loss.backward()
    # The bfloat16 logits themselves (2 bytes per element) plus row vectors; float32 vocabulary copies add 4+ each.
    bf16_logits = B * T * vocab * 2
    assert saved < 1.5 * bf16_logits, (saved, bf16_logits)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
def test_all_rows_plain_ce_matches_logits_ce_loss(dtype, monkeypatch):
    # Parity with the previous reduction (_logits_ce_loss on the same masked head logits): loss, dtype, gradients.
    monkeypatch.setattr(ce, "_CHUNKED_MODULE_HEAD", False, raising = False)
    head = _peft_head(dtype)
    ref = copy.deepcopy(head)
    hidden, labels = _hidden(dtype), _labels()
    got = _zoo(head, hidden, labels, n_items = torch.tensor(7))
    for p in ref.parameters():
        p.grad = None
    h = hidden.detach().requires_grad_(True)
    target = labels.reshape(-1)
    logits = ref(h.masked_fill((labels == -100).unsqueeze(-1), 0)).reshape(-1, V)
    logits = logits.masked_fill((target == -100).unsqueeze(-1), 0)
    want = ce._logits_ce_loss(logits, target, torch.tensor(7), {})
    (want * 3.0).backward()
    assert got[0].dtype == want.dtype == torch.float32
    tol = dict(rtol = 1e-2, atol = 1e-2) if dtype == torch.bfloat16 else dict(rtol = 1e-5, atol = 1e-6)
    torch.testing.assert_close(got[0], want.detach(), **tol)
    for g, p in zip(got[1], _trainable(ref)):
        torch.testing.assert_close(g, p.grad, **tol)
    torch.testing.assert_close(got[2], h.grad, **tol)


@pytest.mark.parametrize("kw", [dict(label_smoothing = 0.1), dict(logit_softcapping = 3.0),
                                dict(logit_scale_multiply = 1.5), dict(logits_bias = torch.randn(V, dtype = torch.float64))])
def test_all_rows_transformed_ce_matches_oracle(kw, monkeypatch):
    # Transforms and smoothing keep the previous reduction; checked against torch on the head's own logits.
    monkeypatch.setattr(ce, "_CHUNKED_MODULE_HEAD", False, raising = False)
    head = _peft_head()
    ref = copy.deepcopy(head)
    hidden, labels = _hidden(), _labels()
    got = _zoo(head, hidden, labels, **kw)
    h = hidden.detach().requires_grad_(True)
    logits = ref(h).reshape(-1, V)
    if "logits_bias" in kw:
        logits = logits + kw["logits_bias"]
    if "logit_scale_multiply" in kw:
        logits = logits * kw["logit_scale_multiply"]
    if "logit_softcapping" in kw:
        logits = torch.tanh(logits / 3.0) * 3.0
    target = labels.reshape(-1)
    want = F.cross_entropy(logits, target, ignore_index = -100, reduction = "sum",
                           label_smoothing = kw.get("label_smoothing", 0.0)) / (target != -100).sum()
    (want * 3.0).backward()
    torch.testing.assert_close(got[0].double(), want.detach(), rtol = 1e-6, atol = 1e-7)
    for g, p in zip(got[1], _trainable(ref)):
        torch.testing.assert_close(g, p.grad, rtol = 1e-5, atol = 1e-7)
