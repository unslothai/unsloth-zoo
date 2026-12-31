# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import glob
import os

import pytest
import torch

import _merge_e2e_helpers as H
import unsloth_zoo.saving_utils as SU

transformers = pytest.importorskip("transformers")

_TEXT = dict(
    hidden_size = 64, intermediate_size = 96, num_hidden_layers = 2, num_attention_heads = 4,
    num_key_value_heads = 2, head_dim = 16, vocab_size = 64, max_position_embeddings = 64,
)
_VISION = dict(hidden_size = 64, intermediate_size = 96, num_hidden_layers = 2, num_attention_heads = 4, mlp_ratio = 1.5)


def _shrink(config, sizes):
    for key, value in sizes.items():
        if isinstance(getattr(config, key, None), (int, float)): setattr(config, key, value)
    for key in ("layer_types", "mlp_layer_types"):
        if isinstance(getattr(config, key, None), (list, tuple)): setattr(config, key, list(getattr(config, key))[-2:])
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if hasattr(config, key): setattr(config, key, 1)
    return config


def _config(model_type):
    try:
        config = transformers.AutoConfig.for_model(model_type)
    except (ValueError, KeyError):
        pytest.skip(f"no {model_type} in this transformers")
    if model_type == "step3p7":
        _shrink(config.vision_config, _VISION)
        _shrink(config.text_config, dict(
            _TEXT, moe_intermediate_size = 32, n_routed_experts = 4, num_experts = 4, num_local_experts = 4,
            num_experts_per_tok = 2, share_expert_dim = 32,
        ))
    return _shrink(config, _TEXT)


def _read(folder):
    from safetensors.torch import load_file

    return {k: v for f in glob.glob(folder + "/*.safetensors") for k, v in load_file(f).items()}


@pytest.mark.parametrize(
    "model_type, class_name, fused",
    [
        ("nomic_bert", "NomicBertModel", "Wqkv.weight"),
        ("gte", "GteModel", "qkv_proj.weight"),
        ("sarvam_moe", "Glm4MoeForCausalLM", "query_key_value.weight"),
        ("step3p7", "Step3p7ForConditionalGeneration", "in_proj_weight"),
    ],
)
@pytest.mark.parametrize("dora", [False, True])
def test_a_lora_on_a_part_of_a_fused_tensor_is_merged(tmp_path, monkeypatch, model_type, class_name, fused, dora):
    from peft import LoraConfig, get_peft_model

    monkeypatch.delenv("UNSLOTH_ALLOW_PARTIAL_LORA_MERGE", raising = False)
    H.set_offline_cpu_env()
    config = _config(model_type)
    model_class = getattr(transformers, class_name)
    base_dir, out_dir = str(tmp_path / "base"), str(tmp_path / "merged")
    torch.manual_seed(0)
    model = model_class(config).float()
    with torch.no_grad():
        for parameter in model.parameters(): parameter.normal_(std = 0.05)
    model.save_pretrained(base_dir)
    base = _read(base_dir)
    if not any(key.endswith(fused) for key in base): pytest.skip("this transformers writes the parts")
    model = model_class.from_pretrained(base_dir, dtype = torch.float32)
    model.config._name_or_path = base_dir
    # k_proj keeps its weights: its rows of the fused tensor must not move.
    targets = [n for n, m in model.named_modules() if type(m) is torch.nn.Linear and not n.endswith(("k_proj", "lm_head"))]
    peft_model = get_peft_model(model, LoraConfig(r = 4, lora_alpha = 8, target_modules = targets, use_dora = dora))
    H.seed_lora(peft_model)
    want = {
        name : module.base_layer.weight + module.get_delta_weight("default")
        for name, module in peft_model.base_model.model.named_modules() if "default" in getattr(module, "lora_A", {})
    }
    run = lambda: SU.merge_and_overwrite_lora(
        lambda *args, **kwargs: base_dir, model = peft_model, tokenizer = None, save_directory = out_dir,
        output_dtype = torch.float32, push_to_hub = False,
    )
    if dora:  # its rows are scaled one layer at a time, which the fused tensor does not do
        with pytest.raises(SU.PartialLoraMergeError, match = "has no weight in this checkpoint"): run()
        return
    run()
    merged = _read(out_dir)
    assert merged.keys() == base.keys()
    after = dict(model_class.from_pretrained(out_dir, dtype = torch.float32).named_modules())
    before = dict(model_class.from_pretrained(base_dir, dtype = torch.float32).named_modules())
    kept = [n for n in after if n.endswith("k_proj")]
    assert len(want) == len(targets) and kept
    for name, weight in want.items():
        torch.testing.assert_close(after[name].weight.data, weight.data, atol = 1e-5, rtol = 1e-5, msg = name)
    for name in kept: assert torch.equal(after[name].weight, before[name].weight), name


@pytest.mark.parametrize("trained_bias", [{"bias": "lora_only"}, {"lora_bias": True}])
def test_a_trained_bias_of_a_fused_layer_is_merged(tmp_path, monkeypatch, trained_bias):
    from peft import LoraConfig, get_peft_model

    monkeypatch.delenv("UNSLOTH_ALLOW_PARTIAL_LORA_MERGE", raising = False)
    H.set_offline_cpu_env()
    base_dir, out_dir = str(tmp_path / "base"), str(tmp_path / "merged")
    config = _config("gte")
    transformers.GteModel(config).save_pretrained(base_dir)
    if not any(k.endswith("qkv_proj.bias") for k in _read(base_dir)): pytest.skip("this transformers writes the parts")
    model = transformers.GteModel.from_pretrained(base_dir, dtype = torch.float32)
    model.config._name_or_path = base_dir
    targets = [n for n, _ in model.named_modules() if n.endswith("k_proj")]
    peft_model = get_peft_model(model, LoraConfig(r = 4, target_modules = targets, **trained_bias))
    H.seed_lora(peft_model)
    with torch.no_grad():
        for name, parameter in peft_model.named_parameters():
            if name.endswith("bias") and parameter.requires_grad: parameter.add_(1.0)
    before = transformers.GteModel.from_pretrained(base_dir, dtype = torch.float32).state_dict()
    H.run_merge(peft_model, base_dir, out_dir, save_dtype = torch.float32)
    after = transformers.GteModel.from_pretrained(out_dir, dtype = torch.float32).state_dict()
    want = {n : x for n, x in peft_model.merge_and_unload().state_dict().items() if n in after}
    changed = {n for n in after if not torch.equal(after[n], before[n])}
    assert changed == {f"{n}.{x}" for n in targets for x in ("weight", "bias")}
    for name in changed: torch.testing.assert_close(after[name], want[name], atol = 1e-5, rtol = 1e-5, msg = name)


@pytest.mark.parametrize("prefix", ["", "nomic_bert."])
def test_a_file_with_the_prefix_of_the_base_model_is_merged(tmp_path, monkeypatch, prefix):
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import save_file

    monkeypatch.delenv("UNSLOTH_ALLOW_PARTIAL_LORA_MERGE", raising = False)
    H.set_offline_cpu_env()
    base_dir, out_dir = str(tmp_path / "base"), str(tmp_path / "merged")
    config = _config("nomic_bert")
    transformers.NomicBertModel(config).save_pretrained(base_dir)
    base = {f"{prefix}{k}" : v for k, v in _read(base_dir).items()}
    if not any(k.endswith("Wqkv.weight") for k in base): pytest.skip("this transformers writes the parts")
    save_file(base, os.path.join(base_dir, "model.safetensors"), metadata = {"format": "pt"})
    model = transformers.NomicBertModel.from_pretrained(base_dir, dtype = torch.float32)
    model.config._name_or_path = base_dir
    peft_model = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj", "v_proj", "down_proj"]))
    H.seed_lora(peft_model)
    H.run_merge(peft_model, base_dir, out_dir, save_dtype = torch.float32)
    assert _read(out_dir).keys() == base.keys()
    after = transformers.NomicBertModel.from_pretrained(out_dir, dtype = torch.float32).state_dict()
    for name, weight in peft_model.merge_and_unload().state_dict().items():
        torch.testing.assert_close(after[name], weight, atol = 1e-5, rtol = 1e-5, msg = name)
