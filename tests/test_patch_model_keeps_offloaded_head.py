# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""An embedding or lm_head that accelerate keeps in RAM still runs after patch_model_and_tokenizer."""

import pytest
import torch

pytest.importorskip("bitsandbytes")
pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
hooks = pytest.importorskip("accelerate.hooks")

from unsloth_zoo.patching_utils import patch_model_and_tokenizer

IDS = torch.arange(3, 12)[None]


@pytest.mark.parametrize("names", [("lm_head",), ("model.embed_tokens",), ("model.embed_tokens", "lm_head")])
def test_offloaded_endpoints_keep_their_hook(names):
    config = transformers.LlamaConfig(
        vocab_size = 64, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 2, tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(config).eval()
    with torch.no_grad(): expected = model(IDS).logits
    for name in names:
        module = model.get_submodule(name)
        weights = {key: value.clone() for key, value in module.state_dict().items()}
        hooks.attach_align_device_hook(module, execution_device = "cpu", offload = True, weights_map = weights)
        assert module.weight.device.type == "meta"
    model, _ = patch_model_and_tokenizer(model, None, do_forced_float32 = False)
    with torch.no_grad(): assert torch.equal(model(IDS).logits, expected)
