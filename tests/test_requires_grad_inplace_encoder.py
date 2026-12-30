# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""wav2vec2-style encoders zero the padded frames of their input in place; the gradient hook must allow that."""

import copy

import pytest
import torch

from unsloth_zoo.peft_utils import requires_grad_for_gradient_checkpointing

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

# Families with the option do_stable_layer_norm.
FAMILIES = {"Wav2Vec2": True, "Hubert": True, "WavLM": True, "Data2VecAudio": False, "UniSpeech": True}


def _model(family, stable):
    config = getattr(transformers, family + "Config")(
        vocab_size = 16, hidden_size = 16, num_hidden_layers = 2, num_attention_heads = 2, intermediate_size = 32,
        conv_dim = (8, 8), conv_stride = (5, 4), conv_kernel = (10, 8), num_feat_extract_layers = 2,
        num_conv_pos_embeddings = 8, num_conv_pos_embedding_groups = 2, hidden_dropout = 0.0, attention_dropout = 0.0,
        activation_dropout = 0.0, feat_proj_dropout = 0.0, final_dropout = 0.0, layerdrop = 0.0, mask_time_prob = 0.0,
        mask_feature_prob = 0.0, ctc_loss_reduction = "mean", ctc_zero_infinity = True, pad_token_id = 0,
        **({"do_stable_layer_norm": stable, "feat_extract_norm": "layer" if stable else "group"} if FAMILIES[family] else {}),
    )
    torch.manual_seed(0)
    model = getattr(transformers, family + "ForCTC")(config)
    lora = peft.LoraConfig(r = 2, target_modules = ["q_proj", "v_proj", "output_dense"], init_lora_weights = "gaussian")
    return peft.get_peft_model(model, lora).train()


def _step(model):
    torch.manual_seed(1)
    audio, mask = torch.randn(2, 1200), torch.ones(2, 1200, dtype = torch.long)
    mask[1, 700:] = 0
    loss = model(input_values = audio * mask, attention_mask = mask, labels = torch.tensor([[3, 4], [5, 6]])).loss
    loss.backward()
    # WavLM's attention reads the q_proj / v_proj weights itself, so its LoRA layers get no gradient, with PEFT alone too.
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()
    return loss.detach(), grads


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("stable", [False, True])
@pytest.mark.parametrize("reentrant", [None, False, True])
def test_lora_step_equals_plain_peft(family, stable, reentrant):
    model = _model(family, stable)
    want_loss, want = _step(copy.deepcopy(model))
    for _ in range(2):  # a second call must not stack hooks
        requires_grad_for_gradient_checkpointing(model)
    if reentrant is not None:
        model.base_model.model.gradient_checkpointing_enable({"use_reentrant": reentrant})
    loss, grads = _step(model)
    torch.testing.assert_close(loss, want_loss)
    assert any(g.abs().sum() > 0 for g in grads.values())
    assert grads.keys() == want.keys()
    for name in want:
        torch.testing.assert_close(grads[name], want[name], msg = name)


class _Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4, bias = False)])

    def forward(self, hidden_states):
        self.seen = hidden_states
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return hidden_states


class _WritingEncoder(_Encoder):
    def forward(self, hidden_states):
        self.seen = hidden_states
        hidden_states[:, 1:] = 0
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return hidden_states


def test_only_an_encoder_that_writes_gets_a_copy():
    for kind, copies in ((_Encoder, False), (_WritingEncoder, True)):
        model = torch.nn.Module()
        model.encoder = kind()
        requires_grad_for_gradient_checkpointing(model)
        assert len(model.encoder._forward_pre_hooks) == 1 + copies
        given = torch.randn(1, 3, 4)
        model.encoder(given).sum().backward()
        assert (model.encoder.seen is given) is not copies
        with torch.no_grad():
            model.encoder(torch.randn(1, 3, 4))
