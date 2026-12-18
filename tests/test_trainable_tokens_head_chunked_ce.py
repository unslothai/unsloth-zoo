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

"""A trainable_token_indices lm_head scored chunk by chunk from its frozen base weight and delta rows: no merged
[V, H] weight, and loss / hidden / delta gradients equal to the head's own forward (UNSLOTH_TT_HEAD_CHUNKED_CE=0)."""

import contextlib

import pytest
import torch

peft = pytest.importorskip("peft")
gemma3 = pytest.importorskip("transformers.models.gemma3.modeling_gemma3")
pytest.importorskip("peft.tuners.trainable_tokens.layer")
from peft.tuners.trainable_tokens.layer import TrainableTokensLayer  # noqa: E402
from unsloth_zoo.fused_losses import cross_entropy_loss as ce  # noqa: E402
from unsloth_zoo.fused_losses import unsloth_fused_ce_loss  # noqa: E402

V, H, B, T = 96, 32, 2, 13
TOKENS = [3, 7, 11, 95]


@pytest.fixture(autouse = True)
def _fresh_state(monkeypatch):
    monkeypatch.setattr(ce, "_FUSED_CE_COMPILE_DISABLED", True)
    monkeypatch.setattr(ce, "_WARNED_MODULE_HEADS", set())
    monkeypatch.setattr(ce, "_CHUNKED_MODULE_HEAD", True, raising = False)
    monkeypatch.setattr(ce, "_MODULE_HEAD_ROWS", 0, raising = False)
    monkeypatch.setattr(ce._chunked_logprob, "_COMPILE", False)


@pytest.fixture
def merges(monkeypatch):
    """Merged [V, H] head weights built (a tied embedding's lookup merge is not a head read)."""
    count = [0]
    real = TrainableTokensLayer.get_merged_weights

    def spy(self, *args, **kwargs):
        count[0] += isinstance(self.base_layer, torch.nn.Linear)
        return real(self, *args, **kwargs)
    monkeypatch.setattr(TrainableTokensLayer, "get_merged_weights", spy)
    return count


def _model(tied, dtype = torch.float64, tokens = TOKENS):
    config = gemma3.Gemma3TextConfig(
        vocab_size = V, hidden_size = H, intermediate_size = 64, num_hidden_layers = 1, num_attention_heads = 2,
        num_key_value_heads = 1, head_dim = 16, attn_implementation = "eager", tie_word_embeddings = tied,
    )
    torch.manual_seed(0)
    indices = tokens if tied else {"lm_head": tokens}
    try:
        model = peft.get_peft_model(
            gemma3.Gemma3ForCausalLM(config).to(dtype),
            peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj"], trainable_token_indices = indices),
        ).train()
    except (TypeError, ValueError) as error:
        pytest.skip(f"PEFT cannot put trainable tokens here: {error}")
    head = model.base_model.model.lm_head
    if type(head).__name__ != "TrainableTokensWrapper":
        pytest.skip("PEFT did not wrap lm_head in a TrainableTokensWrapper")
    with torch.no_grad():  # trained rows differ from the base rows, so a path that ignores them changes the loss
        for delta in head.token_adapter.trainable_tokens_delta.values():
            delta.add_(torch.randn(delta.shape, generator = torch.Generator().manual_seed(5)).to(delta.dtype))
    return model, head


def _inputs(dtype = torch.float64):
    g = torch.Generator().manual_seed(1)
    hidden = torch.randn(B, T, H, generator = g).to(dtype)
    labels = torch.randint(0, V, (B, T), generator = g)
    labels[:, 2] = TOKENS[1]  # targets on trainable rows
    labels[1, 5] = TOKENS[3]
    labels[0, :4] = -100
    return hidden, labels


def _delta(head):
    return head.token_adapter.trainable_tokens_delta["default"]


def _loss(head, hidden, labels, chunked, monkeypatch, rows = 0, **kwargs):
    monkeypatch.setattr(ce, "_TT_HEAD_CHUNKED", chunked)
    monkeypatch.setattr(ce, "_MODULE_HEAD_ROWS", rows)
    delta = _delta(head)
    delta.grad = None
    h = hidden.detach().clone().requires_grad_(True)
    before = ce._TT_HEAD_CHUNKED_CALLS
    loss = unsloth_fused_ce_loss(trainer = None, hidden_states = h, lm_head_weight = None, lm_head_bias = None,
                                 labels = labels, torch_compile = False, lm_head_module = head, **kwargs)
    engaged = ce._TT_HEAD_CHUNKED_CALLS - before
    if not torch.is_grad_enabled() or not loss.requires_grad:
        return loss.detach(), None, None, engaged
    g_h, g_d = torch.autograd.grad(loss, (h, delta))
    return loss.detach(), g_h, g_d, engaged


def _close(got, want):
    # Both reduce in float32 (the logits are upcast), in a different order: last float32 bits only.
    for g, w in zip(got[:3], want[:3]):
        if w is None:
            assert g is None
            continue
        torch.testing.assert_close(g, w, rtol = 1e-5, atol = 1e-7)


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("rows", [0, 3, 1000])
@pytest.mark.parametrize("kwargs", [{}, {"logit_softcapping": 5.0}, {"logit_scale_multiply": 0.5,
                                                                    "logit_scale_divide": 2.0},
                                    {"n_items": torch.tensor(7)}, {"ignore_index": -1}])
def test_chunked_tt_head_matches_its_forward_without_merging(tied, rows, kwargs, merges, monkeypatch):
    model, head = _model(tied)
    hidden, labels = _inputs()
    if kwargs.get("ignore_index") == -1:
        labels = labels.masked_fill(labels == -100, -1)
    want = _loss(head, hidden, labels, False, monkeypatch, **kwargs)
    assert want[3] == 0 and merges[0] >= 1
    merges[0] = 0
    got = _loss(head, hidden, labels, True, monkeypatch, rows = rows, **kwargs)
    assert got[3] == 1, "the chunked trainable tokens path did not run"
    assert merges[0] == 0, "a merged [V, H] head weight was built"
    _close(got, want)
    # The delta gradient is nonzero only where a trainable row is a target or carries softmax mass.
    assert got[2].abs().sum() > 0


@pytest.mark.parametrize("tied", [False, True])
def test_no_grad_scoring_matches(tied, merges, monkeypatch):
    _, head = _model(tied)
    hidden, labels = _inputs()
    with torch.no_grad():
        want = _loss(head, hidden, labels, False, monkeypatch)
        merges[0] = 0
        got = _loss(head, hidden, labels, True, monkeypatch, rows = 5)
    assert got[3] == 1 and merges[0] == 0
    torch.testing.assert_close(got[0], want[0], rtol = 1e-6, atol = 1e-7)


def test_frozen_delta_gives_hidden_grad_only(merges, monkeypatch):
    _, head = _model(False)
    _delta(head).requires_grad_(False)
    hidden, labels = _inputs()
    h = hidden.clone().requires_grad_(True)
    monkeypatch.setattr(ce, "_TT_HEAD_CHUNKED", True)
    loss = unsloth_fused_ce_loss(trainer = None, hidden_states = h, lm_head_weight = None, lm_head_bias = None,
                                 labels = labels, torch_compile = False, lm_head_module = head)
    (g_h,) = torch.autograd.grad(loss, (h,))
    monkeypatch.setattr(ce, "_TT_HEAD_CHUNKED", False)
    h2 = hidden.clone().requires_grad_(True)
    want = unsloth_fused_ce_loss(trainer = None, hidden_states = h2, lm_head_weight = None, lm_head_bias = None,
                                 labels = labels, torch_compile = False, lm_head_module = head)
    (w_h,) = torch.autograd.grad(want, (h2,))
    torch.testing.assert_close(loss, want, rtol = 1e-6, atol = 1e-7)
    torch.testing.assert_close(g_h, w_h, rtol = 1e-5, atol = 1e-7)


def _second_adapter(model):
    model.add_adapter("other", peft.LoraConfig(r = 4, target_modules = ["q_proj"],
                                               trainable_token_indices = {"lm_head": [20, 21]}))


@pytest.mark.parametrize("case", ["disabled", "two_active", "repeated_rows", "bias", "hook", "merged",
                                  "label_smoothing"])
def test_heads_it_cannot_score_exactly_keep_their_forward(case, monkeypatch):
    tokens = [3, 7, 3] if case == "repeated_rows" else TOKENS
    model, head = _model(False, tokens = tokens)
    ctx = contextlib.nullcontext()
    if case == "disabled":
        ctx = model.disable_adapter()
    elif case == "two_active":
        try:
            _second_adapter(model)
            model.base_model.set_adapter(["default", "other"])
        except Exception as error:  # older PEFT: one active adapter per model
            pytest.skip(f"PEFT cannot activate two trainable tokens adapters: {error}")
        if len([n for n in head.token_adapter.active_adapters if n in head.token_adapter.trainable_tokens_delta]) < 2:
            pytest.skip("PEFT kept one adapter active")
    elif case == "bias":
        head.token_adapter.base_layer.bias = torch.nn.Parameter(torch.zeros(V, dtype = torch.float64),
                                                                requires_grad = False)
    elif case == "hook":
        head.register_forward_hook(lambda module, args, out: out)
    elif case == "merged":
        head.token_adapter.merge()
    hidden, labels = _inputs()
    with ctx:
        if case != "label_smoothing":
            assert ce.trainable_tokens_head_parts(head) is None
        before = ce._TT_HEAD_CHUNKED_CALLS
        h = hidden.clone().requires_grad_(True)
        # Callers pass a disabled or merged head's weight (no merge to build); the others go through their forward.
        weight = head.weight if case in ("disabled", "merged") else None
        smoothing = 0.1 if case == "label_smoothing" else 0.0
        extra = {"label_smoothing": smoothing} if smoothing else {}
        loss = unsloth_fused_ce_loss(trainer = None, hidden_states = h, lm_head_weight = weight, lm_head_bias = None,
                                     labels = labels, torch_compile = False, lm_head_module = head, **extra)
        assert ce._TT_HEAD_CHUNKED_CALLS == before
        logits = head(hidden).reshape(-1, V)
        flat = labels.clone()
        flat[:, :-1] = labels[:, 1:]
        flat[:, -1] = -100
        want = torch.nn.functional.cross_entropy(logits.float(), flat.reshape(-1), ignore_index = -100,
                                                 label_smoothing = smoothing)
    torch.testing.assert_close(loss.float(), want, rtol = 1e-5, atol = 1e-6)


def test_opt_out_and_plain_heads(monkeypatch):
    _, head = _model(False)
    assert ce.trainable_tokens_head_parts(head) is not None
    monkeypatch.setattr(ce, "_TT_HEAD_CHUNKED", False)
    assert ce.trainable_tokens_head_parts(head) is None
    monkeypatch.setattr(ce, "_TT_HEAD_CHUNKED", True)
    assert ce.trainable_tokens_head_parts(torch.nn.Linear(H, V, bias = False)) is None
    assert ce.trainable_tokens_head_parts(None) is None


def test_fp16_without_a_loss_scale_keeps_the_forward(monkeypatch):
    _, head = _model(False, dtype = torch.float16)
    hidden, labels = _inputs(torch.float16)
    monkeypatch.setattr(ce, "_TT_HEAD_CHUNKED", True)
    before = ce._TT_HEAD_CHUNKED_CALLS
    h = hidden.clone().requires_grad_(True)
    unsloth_fused_ce_loss(trainer = None, hidden_states = h, lm_head_weight = None, lm_head_bias = None,
                          labels = labels, torch_compile = False, lm_head_module = head)
    assert ce._TT_HEAD_CHUNKED_CALLS == before
