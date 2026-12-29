# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Merged 4-bit models saved without `bnb_4bit_quant_storage` must load with fast_inference = True."""

import json

import pytest
import torch

transformers = pytest.importorskip("transformers")

KEY = "model.layers.0.mlp.down_proj.weight"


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
    {"bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True, "bnb_4bit_quant_storage": "bfloat16"},
    {},
])
def test_rebuild_reads_a_config_without_every_field(monkeypatch, fields):
    vllm_utils = pytest.importorskip("unsloth_zoo.vllm_utils")
    bnb_modules = pytest.importorskip("bitsandbytes.nn.modules")
    monkeypatch.setattr(vllm_utils, "get_target_device", lambda *a, **k: torch.device("cpu"))
    want = transformers.BitsAndBytesConfig(load_in_4bit = True, **fields)
    settings = {
        "quant_type": want.bnb_4bit_quant_type,
        "compress_statistics": want.bnb_4bit_use_double_quant,
        "quant_storage": want.bnb_4bit_quant_storage,
    }
    config, model = _tiny()
    config.quantization_config = {"quant_method": "bitsandbytes", "load_in_4bit": True, **fields}
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    packed = bnb_modules.Params4bit(state[KEY], requires_grad = False, **settings).to("cpu")
    state[KEY], state[f"{KEY}.quant_state"] = packed.data, packed.quant_state

    rebuilt = vllm_utils.convert_vllm_to_huggingface(state, config, torch.float16)
    weight = rebuilt.model.layers[0].mlp.down_proj.weight
    assert {name: getattr(weight, name) for name in settings} == settings
    assert torch.equal(weight.data.view(torch.uint8), packed.data.view(torch.uint8))


@pytest.fixture
def lora_on_a_config_object(tmp_path):
    pytest.importorskip("bitsandbytes")
    peft = pytest.importorskip("peft")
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
    except (ImportError, RuntimeError) as e:
        pytest.skip(reason = f"this bitsandbytes cannot load 4-bit on a CPU: {e}")
    return peft.get_peft_model(model, peft.LoraConfig(r = 2, target_modules = ["q_proj"], task_type = "CAUSAL_LM"))


def _save(model, tmp_path):
    from unsloth_zoo.saving_utils import merge_and_overwrite_lora

    merge_and_overwrite_lora(
        lambda name, *a, **k: str(tmp_path / "base"), model, None,
        save_directory = str(tmp_path / "out"), save_method = "merged_4bit", output_dtype = None,
    )


def test_merged_4bit_save_keeps_every_field_of_a_config_object(tmp_path, lora_on_a_config_object):
    model = lora_on_a_config_object
    before = model.config.quantization_config.to_dict()
    _save(model, tmp_path)
    saved = json.loads((tmp_path / "out" / "config.json").read_text(encoding = "utf-8"))["quantization_config"]
    skipped = saved.pop("llm_int8_skip_modules")
    before.pop("llm_int8_skip_modules")
    assert saved == json.loads(json.dumps(before))
    assert {"lm_head", "model.layers.0.self_attn.o_proj"} <= set(skipped)


@pytest.mark.parametrize("as_dict", [False, True])
def test_failed_merged_4bit_save_leaves_the_loaded_config_alone(tmp_path, monkeypatch, lora_on_a_config_object, as_dict):
    model = lora_on_a_config_object
    if as_dict:
        model.config.quantization_config = model.config.quantization_config.to_dict()
    loaded = model.config.quantization_config
    before = dict(loaded) if as_dict else loaded.to_dict()

    def disk_full(self, *args, **kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(type(model.get_base_model()), "save_pretrained", disk_full)
    with pytest.raises(RuntimeError, match = "No space left"):
        _save(model, tmp_path)
    assert model.config.quantization_config is loaded
    assert (loaded if as_dict else loaded.to_dict()) == before
