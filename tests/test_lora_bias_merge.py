# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import copy

import pytest
import torch

from _merge_e2e_helpers import read_safetensors_dir, run_merge, set_offline_cpu_env


def _peft(base_dir, targets):
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False,
        attention_bias=True,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg).float()
    model.save_pretrained(base_dir, safe_serialization=True)
    model.config._name_or_path = base_dir
    lora = LoraConfig(r = 4, lora_alpha = 8, lora_dropout = 0.0, target_modules = targets, lora_bias = True)
    peft_model = get_peft_model(model, lora)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for n, p in peft_model.named_parameters():
            if ".lora_" in n:
                p.copy_(torch.randn(p.shape, generator = g) * 0.1)
    return peft_model


def test_lora_bias_merges_into_base_bias(tmp_path):
    set_offline_cpu_env()
    base_dir, out_dir = str(tmp_path / "base"), str(tmp_path / "merged")
    peft_model = _peft(base_dir, ["q_proj", "v_proj"])
    x = torch.randint(0, 64, (1, 7))
    with torch.no_grad():
        live = peft_model(x).logits
    ref = copy.deepcopy(peft_model).merge_and_unload().state_dict()
    run_merge(peft_model, base_dir, out_dir, save_dtype = torch.float32)
    saved = read_safetensors_dir(out_dir)
    for k in saved:
        torch.testing.assert_close(saved[k], ref[k], rtol = 0, atol = 1e-5, msg = k)
    from transformers import LlamaForCausalLM
    with torch.no_grad():
        reloaded = LlamaForCausalLM.from_pretrained(out_dir, dtype = torch.float32)(x).logits
    torch.testing.assert_close(reloaded, live, rtol = 0, atol = 1e-4)


def test_lora_bias_without_base_bias_refused(tmp_path):
    from unsloth_zoo.saving_utils import create_lora_statistics
    # Llama's MLP has no bias, so there is nothing to fold lora_B's bias into.
    peft_model = _peft(str(tmp_path / "base"), ["gate_proj"])
    with pytest.raises(RuntimeError, match = "lora_bias=True"):
        create_lora_statistics(peft_model)


@pytest.mark.parametrize("other_merged", [False, True])
def test_lora_bias_on_a_card_with_the_base_bias_on_the_cpu(tmp_path, other_merged):
    # Block swapping hands out CPU copies of the base bias; the LoRA biases stay on the card.
    from peft import LoraConfig
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
    from unsloth_zoo.saving_utils import create_lora_statistics
    model = _peft(str(tmp_path / "base"), ["q_proj"])
    if other_merged:
        model.add_adapter("other", LoraConfig(r = 4, target_modules = ["q_proj"], lora_bias = True))
        model.base_model.merge_adapter(adapter_names = ["other"])
    mode = FakeTensorMode(allow_non_fake_inputs = True)
    for module in model.modules():
        for lora_B in getattr(module, "lora_B", {}).values():
            del lora_B._parameters["bias"]
            lora_B.bias = FakeTensor(mode, torch.empty(lora_B.weight.shape[0], device = "meta"), torch.device("cuda:0"))
    with mode:
        _, state_dict = create_lora_statistics(model)
    bias = state_dict["model.layers.0.self_attn.q_proj.bias"]
    assert bias.device.type == "cpu" and bias.shape == (32,)


@pytest.mark.parametrize("second_saves_head", [True, False])
def test_saved_head_bias_comes_from_the_active_adapter(tmp_path, second_saves_head):
    from peft import LoraConfig, get_peft_model
    from unsloth_zoo.saving_utils import create_lora_statistics
    model = _peft(str(tmp_path / "base"), ["q_proj"]).unload()
    model.lm_head = torch.nn.Linear(32, 64)
    torch.nn.init.zeros_(model.lm_head.bias)
    config = lambda saved: LoraConfig(r = 4, target_modules = ["q_proj"], modules_to_save = ["lm_head"] if saved else None)
    model = get_peft_model(model, config(True), adapter_name = "a")
    model.add_adapter("b", config(second_saves_head))
    want = {"a": 1.0, "b": 2.0 if second_saves_head else 0.0}
    with torch.no_grad():
        for adapter, head in model.get_base_model().lm_head.modules_to_save.items(): head.bias.fill_(want[adapter])
    for adapter in ("a", "b"):
        model.set_adapter(adapter)
        _, state_dict = create_lora_statistics(model)
        assert torch.all(state_dict["lm_head.bias"] == want[adapter]), adapter
