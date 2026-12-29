# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Merged 4-bit models saved without `bnb_4bit_quant_storage` must load with fast_inference = True."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

BNB = {"quant_method": "bitsandbytes", "load_in_4bit": True, "load_in_8bit": False}


def _tiny():
    config = transformers.LlamaConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
        num_attention_heads = 4, num_key_value_heads = 2, tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    return config, transformers.LlamaForCausalLM(config).to(torch.float16)


@pytest.mark.parametrize("fields", [
    {"bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True},
    {"bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True, "bnb_4bit_quant_storage": None},
    {},
])
def test_rebuild_reads_a_config_without_every_field(monkeypatch, fields):
    vllm_utils = pytest.importorskip("unsloth_zoo.vllm_utils")
    monkeypatch.setattr(vllm_utils, "get_target_device", lambda *a, **k: torch.device("cpu"))
    config, model = _tiny()
    config.quantization_config = {**BNB, **fields}
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    rebuilt = vllm_utils.convert_vllm_to_huggingface(state, config, torch.float16).state_dict()
    key = "model.layers.0.mlp.down_proj.weight"
    assert torch.equal(rebuilt[key].cpu(), state[key])


def test_merged_4bit_save_of_a_model_that_kept_its_config_object(tmp_path):
    pytest.importorskip("bitsandbytes")
    peft = pytest.importorskip("peft")
    import json

    from unsloth_zoo.saving_utils import merge_and_overwrite_lora

    _, model = _tiny()
    model.save_pretrained(tmp_path / "base")
    bnb = transformers.BitsAndBytesConfig(
        load_in_4bit = True, bnb_4bit_quant_type = "nf4", bnb_4bit_compute_dtype = torch.float32,
        llm_int8_skip_modules = ["lm_head", "o_proj"],
    )
    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            tmp_path / "base", quantization_config = bnb, device_map = {"": "cpu"},
        )
    except Exception as e:
        pytest.skip(f"no 4-bit load on this CPU: {e}")
    assert not isinstance(model.config.quantization_config, dict)
    model = peft.get_peft_model(model, peft.LoraConfig(r = 2, target_modules = ["q_proj"], task_type = "CAUSAL_LM"))
    merge_and_overwrite_lora(
        lambda name, *a, **k: str(tmp_path / "base"), model, None,
        save_directory = str(tmp_path / "out"), save_method = "merged_4bit", output_dtype = None,
    )
    saved = json.loads((tmp_path / "out" / "config.json").read_text())["quantization_config"]
    assert saved["load_in_4bit"] and saved["bnb_4bit_quant_type"] == "nf4"
    assert "lm_head" in saved["llm_int8_skip_modules"]
