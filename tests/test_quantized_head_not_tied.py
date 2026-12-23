# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""patch_model_and_tokenizer keeps an untied lm_head whose weight and embedding are torchao tensors, which is what an
int8-int4 QAT export loads as. Every such tensor reports address 0, so the head was taken for a tied one and replaced by
the embedding, without an error."""

import pytest
import torch

pytest.importorskip("bitsandbytes")
pytest.importorskip("torchao.quantization")
transformers = pytest.importorskip("transformers")


def _model(tied):
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size = 128, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 2, tie_word_embeddings = tied,
    )
    return transformers.LlamaForCausalLM(config).eval()


def _patched(model):
    from unsloth_zoo.patching_utils import patch_model_and_tokenizer
    return patch_model_and_tokenizer(model, None)[0]


def test_untied_quantized_head_is_kept():
    from torchao.quantization import IntxWeightOnlyConfig, quantize_
    from torchao.quantization.granularity import PerAxis

    model = _model(tied = False)
    quantize_(
        model,
        IntxWeightOnlyConfig(weight_dtype = torch.int8, granularity = PerAxis(0)),
        filter_fn = lambda m, _: isinstance(m, (torch.nn.Linear, torch.nn.Embedding)),
    )
    head = model.lm_head.weight
    assert head.data_ptr() == model.get_input_embeddings().weight.data_ptr() == 0
    ids = torch.arange(12)[None]
    with torch.no_grad():
        before = model(input_ids = ids).logits
        model = _patched(model)
        after = model(input_ids = ids).logits
    assert model.lm_head.weight is head
    assert torch.equal(before, after)


@pytest.mark.parametrize("tied", [True, False])
def test_plain_heads_as_before(tied):
    model = _patched(_model(tied))
    assert (model.lm_head.weight is model.get_input_embeddings().weight) is tied
