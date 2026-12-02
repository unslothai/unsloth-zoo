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
    labels[0, :5] = -100
    labels[1, 7] = -100
    if all_ignored:
        labels.fill_(-100)
    return labels


def _hidden(dtype = torch.float64):
    return torch.randn(B, T, H, dtype = dtype, generator = torch.Generator().manual_seed(2))


def _trainable(head):
    return [p for p in head.parameters() if p.requires_grad]


def _zoo(head, hidden, labels, **kw):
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


# A-12: VeLoRA's batch mean spans all input rows, so zeroing ignored inputs gave a 25% lora_A gradient error.
@pytest.mark.skipif(not hasattr(peft, "VeloraConfig"), reason = "VeLoRA needs PEFT >= 0.20")
@pytest.mark.parametrize("init_type", ["batch_average", "batch_average_once"])
def test_velora_head_matches_direct_peft_forward(init_type):
    head = _peft_head(velora_config = peft.VeloraConfig(num_groups = 4, init_type = init_type))
    ref = copy.deepcopy(head)
    hidden, labels = _hidden(), _labels()
    got = _zoo(head, hidden, labels)
    want = _oracle(ref, hidden, labels)
    assert got[3] == 0
    _assert_matches(got[:3], want)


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
    head = _peft_head(lora_dropout = 0.25, monteclora_config = peft.MontecloraConfig(num_samples = 2))
    seen = []
    head.register_forward_pre_hook(lambda m, args: seen.append(args[0].detach().clone()))
    labels = _labels()
    _zoo(head, _hidden(), labels)
    assert len(seen) == 1
    assert (seen[0][labels == -100] == 0).all()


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


def _saved_bytes(fn, params):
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
    # 1.5x the bf16 logits: row vectors fit, a float32 vocabulary copy (2x) would not.
    bf16_logits = B * T * vocab * 2
    assert saved < 1.5 * bf16_logits, (saved, bf16_logits)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
def test_all_rows_plain_ce_matches_logits_ce_loss(dtype, monkeypatch):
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


# Unsloth's EP (expert params, g / world) and TP (decoder norms, all_reduce) hooks sit outside the LM head: chunked.
def test_hook_outside_the_head_stays_chunked():
    head = _peft_head()
    ref = copy.deepcopy(head)
    outside = torch.nn.Parameter(torch.ones(3, dtype = torch.float64))
    outside.register_hook(lambda g: g / 2)
    hidden, labels = _hidden(), _labels()
    got = _zoo(head, hidden, labels)
    assert got[3] == 1
    _assert_matches(got[:3], _oracle(ref, hidden, labels))


# Unsloth TP's vocab-parallel head makes lora_A a hooked Replicate DTensor: the DTensor rule declined it already.
def test_tp_replicated_dtensor_head_parameter_is_not_chunked(tmp_path):
    dist = pytest.importorskip("torch.distributed")
    tensor_api = pytest.importorskip("torch.distributed.tensor")
    if not dist.is_available():
        pytest.skip("torch.distributed unavailable")
    head = _peft_head()
    base, hidden, labels = head.base_layer, _hidden(), _labels()
    assert ce._module_head_chunkable(head, base, hidden, labels.numel(), None)
    owns = not dist.is_initialized()
    if owns:
        dist.init_process_group("gloo", init_method = f"file://{tmp_path / 'store'}", rank = 0, world_size = 1)
    try:
        mesh = dist.device_mesh.init_device_mesh("cpu", (1,))
        lora_a = head.lora_A["default"]
        weight = tensor_api.DTensor.from_local(lora_a.weight.detach(), mesh, [tensor_api.Replicate()],
                                               run_check = False)
        lora_a._parameters["weight"] = torch.nn.Parameter(weight)
        lora_a.weight.register_hook(lambda g: g)
        assert not ce._module_head_chunkable(head, base, hidden, labels.numel(), None)
        lora_a._parameters["weight"] = torch.nn.Parameter(weight.to_local())
        lora_a.weight.register_hook(lambda g: g)
        assert not ce._module_head_chunkable(head, base, hidden, labels.numel(), None)
    finally:
        if owns:
            dist.destroy_process_group()
