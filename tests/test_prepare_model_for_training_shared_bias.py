# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""named_parameters() dedups tied owners, but each owner needs the master cast."""
import pytest
import torch


@pytest.mark.parametrize("kind", ["bert", "roberta"])
def test_float16_shared_bias_owners(kind):
    from peft import LoraConfig, get_peft_model
    from transformers import BertConfig, BertForMaskedLM, RobertaConfig, RobertaForMaskedLM
    from unsloth_zoo.training_utils import prepare_model_for_training

    config_cls, model_cls = {
        "bert": (BertConfig, BertForMaskedLM),
        "roberta": (RobertaConfig, RobertaForMaskedLM),
    }[kind]
    torch.manual_seed(42)
    model = model_cls(config_cls(
        vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=32,
        hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )).to(torch.float16)
    model.config.torch_dtype = torch.float16
    model = get_peft_model(model, LoraConfig(
        r=2, lora_alpha=2, bias="all", target_modules=["query", "value"],
    ))
    model.eval()
    base = model.get_base_model()
    head = base.cls.predictions if kind == "bert" else base.lm_head
    master = head._parameters["bias"]
    assert master is head.decoder._parameters["bias"]
    keys = set(model.state_dict())
    input_ids = torch.tensor([[1, 7, 9, 11]])
    with torch.no_grad():
        expected = model(input_ids=input_ids).logits

    prepare_model_for_training(
        model, use_gradient_checkpointing=False, use_reentrant=False,
        full_finetuning=False,
    )
    logits = model(input_ids=input_ids).logits
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)
    assert master is head._parameters["bias"] is head.decoder._parameters["bias"]
    assert master.dtype == torch.float32
    assert sum(p is master for p in model.parameters()) == 1
    assert set(model.state_dict()) == keys

    torch.nn.functional.cross_entropy(
        logits.float().flatten(0, 1), input_ids.flatten(),
    ).backward()
    assert master.grad.dtype == torch.float32
    assert torch.isfinite(master.grad).all() and master.grad.abs().sum() > 0
