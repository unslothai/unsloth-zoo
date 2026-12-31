# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import collections
import re

import pytest
import torch

import _merge_e2e_helpers as H
import unsloth_zoo.saving_utils as SU


def _csm_with_lora(base_dir):
    transformers = pytest.importorskip("transformers", minversion = "4.52")
    from peft import LoraConfig, get_peft_model

    small = dict(num_hidden_layers = 1, num_attention_heads = 2, num_key_value_heads = 2, head_dim = 16,
                 hidden_size = 32, intermediate_size = 48)
    config = transformers.CsmConfig(
        vocab_size = 40, text_vocab_size = 64, num_codebooks = 4,
        depth_decoder_config = dict(num_codebooks = 4, backbone_hidden_size = 32, vocab_size = 40, **small),
        codec_config = dict(model_type = "mimi", num_filters = 4, codebook_size = 32, codebook_dim = 16,
                            vector_quantization_hidden_dimension = 16, num_quantizers = 4, upsample_groups = 2, **small),
        **small,
    )
    torch.manual_seed(H.SEED)
    model = transformers.CsmForConditionalGeneration(config).eval()
    model.save_pretrained(base_dir)
    model.config._name_or_path = base_dir
    return get_peft_model(model, LoraConfig(r = 2, lora_alpha = 4, target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))


def _train(peft_model, trained):
    H.seed_lora(peft_model)
    for name, module in peft_model.named_modules():
        if hasattr(module, "lora_B") and not trained(name): torch.nn.init.zeros_(module.lora_B["default"].weight)
    return H.extract_adapted(peft_model)


def test_an_untrained_codec_lora_changes_nothing(tmp_path, monkeypatch):
    H.set_offline_cpu_env()
    monkeypatch.delenv("UNSLOTH_ALLOW_PARTIAL_LORA_MERGE", raising = False)
    base_dir, out_dir = str(tmp_path / "base"), str(tmp_path / "out")
    peft_model = _csm_with_lora(base_dir)
    adapted = _train(peft_model, lambda name: "codec_model" not in name)
    base = H.read_safetensors_dir(base_dir)
    H.run_merge(peft_model, base_dir, out_dir, save_dtype = torch.float32)
    merged = H.read_safetensors_dir(out_dir)
    assert set(merged) == set(base)
    trained = {key : a for key, a in adapted.items() if not key.startswith("codec_model.")}
    assert any(k.startswith("backbone_model.") for k in trained) and any(k.startswith("depth_decoder.") for k in trained)
    for key, a in trained.items():
        assert not torch.equal(merged[key], base[key]), f"{key} kept the base weight"
        torch.testing.assert_close(merged[key], H._ref_dense(base[key], a).to(torch.float32), atol = 1e-5, rtol = 1e-5)
    assert all(torch.equal(merged[k], base[k]) for k in set(base) - set(trained))


def test_trained_codec_lora_is_merged_under_the_names_of_the_checkpoint(tmp_path, monkeypatch):
    """Since Transformers 5.27 the codec's `encoder_transformer` is `encoder.encoder_transformer` in the model only."""
    H.set_offline_cpu_env()
    monkeypatch.delenv("UNSLOTH_ALLOW_PARTIAL_LORA_MERGE", raising = False)
    base_dir, out_dir = str(tmp_path / "base"), str(tmp_path / "out")
    peft_model = _csm_with_lora(base_dir)
    adapted = _train(peft_model, lambda name: True)
    base = H.read_safetensors_dir(base_dir)
    H.run_merge(peft_model, base_dir, out_dir, save_dtype = torch.float32)
    merged = H.read_safetensors_dir(out_dir)
    assert set(merged) == set(base)
    codec = {re.sub(r"\.(encoder|decoder)(?=\.\1_transformer\.)", "", key) : a for key, a in adapted.items()
             if key.startswith("codec_model.")}
    assert len(codec) == 8
    for key, a in codec.items():
        torch.testing.assert_close(merged[key], H._ref_dense(base[key], a).to(torch.float32), atol = 1e-5, rtol = 1e-5)


def _name(mapping, submodel_renames):
    name = str.__new__(SU._MergeModelName, "CompositeForConditionalGeneration")
    name.mapping, name.submodel_renames = mapping, submodel_renames
    return name


def _loras(*names):
    weights = collections.defaultdict(lambda: SU.LoraStats(None, None, None, 0))
    for name in names: weights[name] = _stats(torch.ones(16, 2))
    return weights


def test_renames_of_a_submodel_move_no_lora_that_has_a_place():
    """With more old tower names than new ones in the file, the format check must not call the projector old."""
    projector, tower = "model.projector.q_proj", [f"model.tower.layers.{i}.proj" for i in range(4)]
    disk = [f"{projector}.weight", *(f"model.tower.resblocks.{i}.proj.weight" for i in range(4))]
    name = _name({r"^projector\." : "model.projector."},
                 {"model.tower" : {r"^model\.tower\.layers\." : ["model.tower.resblocks."]}})
    converted = SU._convert_lora_keys_to_safetensor_format(_loras(projector, *tower), disk, name)
    assert {f"{key}.weight" for key in converted} == set(disk)


def test_every_part_of_the_qwen2_5_omni_thinker_has_a_place():
    transformers = pytest.importorskip("transformers", minversion = "5.27")
    with torch.device("meta"):
        config = transformers.Qwen2_5OmniThinkerConfig()
        for part in (config.text_config, config.audio_config): part.num_hidden_layers = 1
        config.vision_config.depth = 1
        thinker = transformers.Qwen2_5OmniThinkerForConditionalGeneration(config)
    composite = transformers.PreTrainedModel.__new__(transformers.Qwen2_5OmniForConditionalGeneration)
    torch.nn.Module.__init__(composite)
    composite.thinker = thinker
    parts = {"model.language_model.layers.0.mlp.up_proj" : "model.layers.0.mlp.up_proj",
             "model.audio_tower.layers.0.fc1" : "audio_tower.layers.0.fc1",
             "model.visual.blocks.0.mlp.up_proj" : "visual.blocks.0.mlp.up_proj"}
    disk = [f"thinker.{name}.weight" for name in parts.values()]
    converted = SU._convert_lora_keys_to_safetensor_format(
        _loras(*(f"thinker.{name}" for name in parts)), disk, SU._MergeModelName(composite))
    assert {f"{key}.weight" for key in converted} == set(disk)


@pytest.mark.parametrize("other, refused", [("proj", False), ("renamed", True)])
def test_renames_that_place_only_a_part_keep_the_refusal(monkeypatch, other, refused):
    """Base refuses because of `down`; placing it alone would hide that `attn.proj` is not in the file."""
    monkeypatch.delenv("UNSLOTH_ALLOW_PARTIAL_LORA_MERGE", raising = False)
    disk = {"tower.layers.0.down" : (16, 16), f"tower.layers.0.attn.{other}" : (16, 16)}
    name = _name({}, {"tower" : {r"^tower\.encoder\.layers\." : ["tower.layers."]}})
    lora = _loras("tower.encoder.layers.0.down", "tower.encoder.layers.0.attn.proj")
    check = lambda: SU._check_lora_merge_is_complete(None, [], lora, name, disk = ({f"{k}.weight" for k in disk}, disk))
    if refused:
        with pytest.raises(SU.PartialLoraMergeError): check()
    else:
        assert check() == {}


def _stats(lora_B, **kwargs):
    return SU.LoraStats(torch.nn.Linear(16, 16, bias = False), torch.ones(2, 16), lora_B, 1.0, **kwargs)


@pytest.mark.parametrize("stats, reported", [
    (lambda: _stats(torch.zeros(16, 2)), False),
    (lambda: _stats(torch.ones(16, 2)), True),
    (lambda: _stats(torch.zeros(16, 2), magnitude = torch.ones(16)), True),
    (lambda: _stats(torch.zeros(16, 2), lora_B_bias = torch.ones(16)), True),
    (lambda: _stats(torch.zeros(16, 2, device = "meta")), True),                    # unknown values are not zero
])
def test_only_an_untrained_adapter_is_left_out(monkeypatch, stats, reported):
    monkeypatch.setattr(SU, "_get_checkpoint_conversion_mapping", lambda name: {})
    weights = collections.defaultdict(lambda: SU.LoraStats(None, None, None, 0))
    weights["model.language_model.layers.0.self_attn.q_proj"] = stats()
    disk = {"model.layers.0.self_attn.q_proj" : (16, 16)}
    found = SU._unresolved_lora_targets(weights, {f"{k}.weight" for k in disk}, disk, "LlamaForCausalLM")
    assert bool(found) == reported
