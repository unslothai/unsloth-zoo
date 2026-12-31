# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import copy

import pytest
import torch

import _merge_e2e_helpers as H


def _model(tmp_path, bias = "none", classifier = False):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, LlamaConfig

    H.set_offline_cpu_env()
    config = LlamaConfig(
        vocab_size=96, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, tie_word_embeddings=False, mlp_bias=True, num_labels=3, pad_token_id=0,
    )
    base = str(tmp_path / "base")
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(config).float().save_pretrained(base)
    auto = AutoModelForSequenceClassification if classifier else AutoModelForCausalLM
    model = auto.from_pretrained(base, dtype=torch.float32)
    model = get_peft_model(model, LoraConfig(r=2, target_modules=["q_proj", "up_proj"], bias=bias))
    H.seed_lora(model)
    return model, base


def _train(model, name):
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith(name): p.requires_grad_(True).add_(torch.randn_like(p))


@pytest.mark.parametrize("bias", ["none", "lora_only"])
@pytest.mark.parametrize("trained", [
    "norm.weight", "down_proj.weight", "down_proj.bias", "up_proj.base_layer.bias", "lm_head.weight", "embed_tokens.weight"])
def test_layers_trained_beside_the_lora_are_written(tmp_path, trained, bias):
    model, base = _model(tmp_path, bias)
    _train(model, trained)
    want = {k: v.clone() for k, v in copy.deepcopy(model).merge_and_unload().state_dict().items()}
    H.run_merge(model, base, str(tmp_path / "out"), save_dtype=torch.float32)
    got = H.read_safetensors_dir(str(tmp_path / "out"))
    assert got.keys() == want.keys()
    for name, weight in want.items():
        torch.testing.assert_close(got[name], weight, rtol=1e-5, atol=1e-5, msg=name)


def test_a_new_head_trained_without_a_copy_is_written(tmp_path):
    model, base = _model(tmp_path, classifier=True)
    head = next(p for n, p in model.named_parameters() if n.endswith("score.weight"))
    _train(model, "score.weight")
    H.run_merge(model, base, str(tmp_path / "out"), save_dtype=torch.float32)
    assert torch.equal(H.read_safetensors_dir(str(tmp_path / "out"))["score.weight"], head)


def test_a_trained_weight_the_merge_reads_from_the_checkpoint_stops_it(tmp_path):
    model, base = _model(tmp_path)
    _train(model, "q_proj.base_layer.weight")
    with pytest.raises(RuntimeError, match="2 weights of the base model were trained beside the LoRA"):
        H.run_merge(model, base, str(tmp_path / "out"), save_dtype=torch.float32)
    assert not (tmp_path / "out").exists()


def test_an_offloaded_layer_is_not_taken_for_a_trained_one(tmp_path):
    from unsloth_zoo.saving_utils import trained_base_weights

    model, _ = _model(tmp_path)
    _train(model, "down_proj.weight")
    names = sorted(trained_base_weights(model)[0])
    assert [name.rpartition(".")[2] for name in names] == ["down_proj"] * 2
    layer = model.get_base_model().get_submodule(names[0])
    layer.weight = torch.nn.Parameter(layer.weight.to("meta"))
    assert sorted(trained_base_weights(model)[0]) == names[1:]
