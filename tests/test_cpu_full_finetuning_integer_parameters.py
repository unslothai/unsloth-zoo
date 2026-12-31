# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Full finetuning on the CPU loads a model that keeps integer parameters (NemoChonk's packed expert tables)."""

import pytest
import torch

pytest.importorskip("transformers")
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast  # noqa: E402

from unsloth_zoo.cpu import loader  # noqa: E402


def test_only_floating_parameters_are_trained(tmp_path, monkeypatch):
    from tokenizers import Tokenizer, models

    config = LlamaConfig(vocab_size = 32, hidden_size = 16, intermediate_size = 16, num_hidden_layers = 1,
                         num_attention_heads = 2, num_key_value_heads = 2)
    LlamaForCausalLM(config).save_pretrained(tmp_path)
    PreTrainedTokenizerFast(tokenizer_object = Tokenizer(models.WordLevel({f"t{i}": i for i in range(32)}, "t0")),
                            unk_token = "t0", pad_token = "t1", eos_token = "t2").save_pretrained(tmp_path)

    def load(name, load_kwargs, kwargs):
        model = AutoModelForCausalLM.from_pretrained(name)
        model.model.layers[0].mlp.table = torch.nn.Parameter(torch.arange(4, dtype = torch.int32), requires_grad = False)
        return model

    monkeypatch.setattr(loader, "_causal_lm_from_pretrained", load)
    model = loader.FastCPUModel.from_pretrained(str(tmp_path), dtype = torch.float32, load_in_4bit = False,
                                                full_finetuning = True)[0]
    assert {name for name, param in model.named_parameters() if not param.requires_grad} == {"model.layers.0.mlp.table"}
