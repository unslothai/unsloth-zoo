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

"""A PEFT TrainableTokensWrapper builds a merged [V, H] copy of the head on every .weight read. The generated
forwards read lm_head_weight_meta(self.lm_head) for dtype / device / requires_grad only, so those reads must not
merge, and must answer exactly what the merged weight would (the requires_grad answer picks the loss path)."""

import contextlib

import pytest
import torch

peft = pytest.importorskip("peft")
gemma3 = pytest.importorskip("transformers.models.gemma3.modeling_gemma3")
pytest.importorskip("peft.tuners.trainable_tokens.layer")
from peft.tuners.trainable_tokens.layer import TrainableTokensLayer  # noqa: E402
from transformers.loss.loss_utils import ForCausalLMLoss  # noqa: E402
from unsloth_zoo.fused_losses import cross_entropy_loss as ce  # noqa: E402
from unsloth_zoo.fused_losses.packed_head import lm_head_weight_meta, trainable_tokens_weight_meta  # noqa: E402

import test_fused_lm_head_peft_adapter as peft_head_tests  # noqa: E402

V, H = peft_head_tests.V, peft_head_tests.H
TOKENS = [3, 7, 11]


@pytest.fixture(autouse = True)
def _fresh_state(monkeypatch):
    monkeypatch.setattr(ce, "_FUSED_CE_COMPILE_DISABLED", True)
    monkeypatch.setattr(ce, "_WARNED_MODULE_HEADS", set())


@pytest.fixture
def merges(monkeypatch):
    """Counts TrainableTokensLayer.get_merged_weights calls on a Linear head (each one a full [V, H] copy);
    a tied embedding's own merge in its lookup is not a head read."""
    count = [0]
    real = TrainableTokensLayer.get_merged_weights

    def spy(self, *args, **kwargs):
        count[0] += isinstance(self.base_layer, torch.nn.Linear)
        return real(self, *args, **kwargs)
    monkeypatch.setattr(TrainableTokensLayer, "get_merged_weights", spy)
    return count


def _gemma3(tied, dtype = torch.float32):
    config = gemma3.Gemma3TextConfig(
        vocab_size = V, hidden_size = H, intermediate_size = 64, num_hidden_layers = 1, num_attention_heads = 2,
        num_key_value_heads = 1, head_dim = 16, attn_implementation = "eager", tie_word_embeddings = tied,
    )
    torch.manual_seed(0)
    indices = TOKENS if tied else {"lm_head": TOKENS}
    try:
        model = peft.get_peft_model(
            gemma3.Gemma3ForCausalLM(config).to(dtype),
            peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj"], trainable_token_indices = indices),
        ).train()
    except (TypeError, ValueError) as error:  # a PEFT without trainable tokens on this layer
        pytest.skip(f"PEFT cannot put trainable tokens here: {error}")
    inner = model.base_model.model
    head = inner.lm_head
    if type(head).__name__ != "TrainableTokensWrapper":
        pytest.skip("PEFT did not wrap lm_head in a TrainableTokensWrapper")
    with torch.no_grad():  # move the trainable rows off the base rows, so the merge shows in the loss
        for delta in head.token_adapter.trainable_tokens_delta.values():
            delta.add_(torch.randn(delta.shape, generator = torch.Generator().manual_seed(5)).to(delta.dtype))
    inner.loss_function = ForCausalLMLoss
    return model, inner


def _same_meta(meta, weight):
    assert (meta.dtype, meta.device, meta.requires_grad, meta.shape) == (
        weight.dtype, weight.device, weight.requires_grad, weight.shape)


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("mode", ["grad", "no_grad", "inference_mode", "frozen_delta", "disabled"])
def test_meta_answers_like_the_merged_weight_without_merging(tied, mode, merges):
    model, inner = _gemma3(tied)
    head = inner.lm_head
    if mode == "frozen_delta":
        for delta in head.token_adapter.trainable_tokens_delta.values():
            delta.requires_grad_(False)
    adapters = model.disable_adapter() if mode == "disabled" else contextlib.nullcontext()
    grad_mode = {"no_grad": torch.no_grad, "inference_mode": torch.inference_mode}.get(mode, contextlib.nullcontext)
    with adapters, grad_mode():
        merges[0] = 0
        meta = lm_head_weight_meta(head)
        assert merges[0] == 0
        weight = head.weight
        _same_meta(meta, weight)
        if mode == "disabled":
            assert trainable_tokens_weight_meta(head) is None and meta is weight
        else:
            assert merges[0] == 1  # the reference read above really merges
    if mode == "grad":
        assert meta.requires_grad  # frozen base, trainable rows: the merged weight needs a gradient


def test_plain_and_lora_heads_are_untouched():
    plain = torch.nn.Linear(H, V, bias = False)
    assert trainable_tokens_weight_meta(plain) is None and lm_head_weight_meta(plain) is plain.weight
    _, inner = peft_head_tests._wrap()
    assert trainable_tokens_weight_meta(inner.lm_head) is None


@pytest.mark.parametrize("tied", [False, True])
def test_generated_forward_merges_once_and_matches_stock(tied, merges, monkeypatch):
    """cross_entropy_replacement_2 read lm_head_weight_meta twice before the loss: two extra [V, H] merges per
    step. Only the head's own forward (the loss) merges now, and loss and gradients still match the stock forward."""
    monkeypatch.setenv("UNSLOTH_RETURN_LOGITS", "0")
    model, inner = _gemma3(tied)
    ids = peft_head_tests._ids()
    params = [p for p in model.parameters() if p.requires_grad]
    assert any(p is d for d in inner.lm_head.token_adapter.trainable_tokens_delta.values() for p in params)
    want = model(input_ids = ids, labels = ids).loss
    want_grads = torch.autograd.grad(want, params)
    forward = peft_head_tests._fused_gemma3_forward()
    merges[0] = 0
    out = forward(inner, input_ids = ids, labels = ids)
    assert merges[0] == 1
    got_grads = torch.autograd.grad(out.loss, params)
    torch.testing.assert_close(out.loss, want)
    for got, expected in zip(got_grads, want_grads):
        torch.testing.assert_close(got, expected, rtol = 1e-4, atol = 1e-6)
