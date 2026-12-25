# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The untrained token fix reads the real weights of an embedding / lm_head that accelerate keeps in RAM."""

import pytest
import torch

transformers = pytest.importorskip("transformers")
hooks = pytest.importorskip("accelerate.hooks")

from unsloth_zoo.tokenizer_utils import fix_untrained_tokens

UNTRAINED = 7


class _Tokenizer:
    chat_template = None

    def decode(self, ids):
        return str(ids)

    def convert_ids_to_tokens(self, ids):
        return [f"t{i}" for i in ids]


def _model():
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size = 32, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 2, tie_word_embeddings = False,
    )).requires_grad_(False)
    model.model.embed_tokens.weight[UNTRAINED] = 0
    model.lm_head.weight[UNTRAINED] = 0
    return model


def _outcome(model, ids):
    try: fix_untrained_tokens(model, _Tokenizer(), [{"input_ids": ids}] * 4)
    except ValueError as error: return str(error)
    return None


@pytest.mark.parametrize("names", [("lm_head",), ("model.embed_tokens", "lm_head")])
@pytest.mark.parametrize("ids", [[1, 2, 3], [1, UNTRAINED, 3]])
def test_offloaded_weights_are_checked(names, ids):
    expected = _outcome(_model(), ids)
    assert (expected is not None) == (UNTRAINED in ids)  # frozen untrained rows in the data are refused
    model = _model()
    before = model(torch.tensor([ids])).logits
    for name in names:
        module = model.get_submodule(name)
        weights = {key: value.clone() for key, value in module.state_dict().items()}
        hooks.attach_align_device_hook(module, execution_device = "cpu", offload = True, weights_map = weights)
        assert module.weight.device.type == "meta"
    assert _outcome(model, ids) == expected
    for name in names:
        weight = model.get_submodule(name).weight
        assert weight.device.type == "meta" and not weight.is_inference()
    assert torch.equal(model(torch.tensor([ids])).logits, before)
