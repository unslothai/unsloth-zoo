# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A composite VLM merge must merge every tower or refuse (issue 5290)."""

from __future__ import annotations

import os
import collections
import importlib.metadata

import pytest
import torch
from packaging.version import Version

import _merge_e2e_helpers as H

from unsloth_zoo.saving_utils import (
    LoraStats,
    PartialLoraMergeError,
    _unresolved_lora_targets,
    _get_checkpoint_conversion_mapping,
)
import unsloth_zoo.saving_utils as SU


_VL_FAMILY = "qwen2_5_vl"
_VL_CLASS = "Qwen2_5_VLForConditionalGeneration"

_H = 32
_I = 64


def _skip_unless_vl_available():
    if not H.family_available(_VL_FAMILY):
        pytest.skip(f"{_VL_FAMILY} unavailable in this transformers")


def _build_tiny_vl(base_dir, dtype=torch.float32):
    import transformers as T

    cfg = T.AutoConfig.for_model(_VL_FAMILY)
    text_cfg = cfg.text_config
    vision_cfg = cfg.vision_config
    for obj, values in (
        (text_cfg, dict(hidden_size = _H, intermediate_size = _I, num_hidden_layers = 2,
                        num_attention_heads = 4, num_key_value_heads = 2, vocab_size = 64,
                        max_position_embeddings = 64, head_dim = 8,
                        tie_word_embeddings = False)),
        (vision_cfg, dict(hidden_size = _H, intermediate_size = _I, depth = 2,
                          num_heads = 4, out_hidden_size = _H)),
    ):
        for key, value in values.items():
            if hasattr(obj, key): setattr(obj, key, value)
    cfg.tie_word_embeddings = False

    torch.manual_seed(H.SEED)
    model = getattr(T, _VL_CLASS)._from_config(cfg).to(dtype)
    model.save_pretrained(base_dir, safe_serialization = True)
    model.config._name_or_path = base_dir
    return model


def _attach_vl_lora(model):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(H.SEED)
    peft_model = get_peft_model(model, LoraConfig(
        r = 8, lora_alpha = 16, lora_dropout = 0.0, bias = "none",
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj"],
    ))
    H.seed_lora(peft_model)
    return peft_model


def _stage_tiny_vl(work_dir):
    H.set_offline_cpu_env()
    base_dir = os.path.join(work_dir, "base")
    out_dir  = os.path.join(work_dir, "merged")
    model = _build_tiny_vl(base_dir)
    base_tensors = H.read_safetensors_dir(base_dir)
    peft_model = _attach_vl_lora(model)
    adapted = H.extract_adapted(peft_model)
    return base_dir, out_dir, base_tensors, peft_model, adapted


# Spelled out to stay independent of the code under test; identity is tried first.
_EXPECTED_DISK_RENAMES = (
    ("model.language_model.", "model."),
    ("model.visual.",        "visual."),
)


def _resolve_composite_key(adapted_key, base_keys):
    if adapted_key in base_keys: return adapted_key
    for lora_prefix, disk_prefix in _EXPECTED_DISK_RENAMES:
        if not adapted_key.startswith(lora_prefix): continue
        candidate = disk_prefix + adapted_key[len(lora_prefix) :]
        if candidate in base_keys: return candidate
    return None


def _assert_merge_values(base_tensors, merged, adapted):
    """An independent float64 reference, not the merge's own arithmetic."""
    base_keys = set(base_tensors)
    resolved = {}
    for adapted_key, record in adapted.items():
        disk_key = _resolve_composite_key(adapted_key, base_keys)
        assert disk_key is not None, (
            f"adapted key {adapted_key!r} does not resolve to one base key"
        )
        resolved[disk_key] = record

    n_adapted = n_passthrough = 0
    for key, tensor in merged.items():
        assert key in base_tensors, f"merged has unexpected key {key!r}"
        if key in resolved:
            record = resolved[key]
            reference = (
                base_tensors[key].to(torch.float64)
                + record.alpha * (record.lora_B.to(torch.float64) @ record.lora_A.to(torch.float64))
            )
            torch.testing.assert_close(
                tensor.to(torch.float64), reference, atol = 1e-5, rtol = 1e-5,
                msg = lambda built, key = key: f"{key} is not base + scale * (B @ A)\n{built}",
            )
            n_adapted += 1
        else:
            assert torch.equal(tensor, base_tensors[key]), (
                f"{key} carries no adapter and must be byte-identical to the base"
            )
            n_passthrough += 1
    return n_adapted, n_passthrough


def _language_weight_keys(base_tensors):
    return sorted(
        key for key in base_tensors
        if ".layers." in key and not key.startswith("visual.") and ".visual." not in key
        and key.endswith(".weight")
    )


def test_conversion_mapping_available_for_composite_vl():
    """An empty mapping caused issue 5290; only the language rename is needed."""
    _skip_unless_vl_available()
    mapping = _get_checkpoint_conversion_mapping(_VL_CLASS)
    assert mapping, (
        f"no checkpoint conversion mapping for {_VL_CLASS}: the language tower cannot "
        f"be bridged to the flat on-disk layout"
    )
    targets = set(mapping.values())
    assert any(t.startswith("model.language_model") for t in targets), mapping


def test_partial_mapping_does_not_shadow_prefix_inference():
    if not H.family_available("gemma3"):
        pytest.skip("gemma3 unavailable in this transformers")
    lora_keys = [f"model.language_model.layers.{i}.self_attn.q_proj" for i in range(2)]
    disk_keys = [f"language_model.model.layers.{i}.self_attn.q_proj.weight" for i in range(2)]
    disk_keys += [f"language_model.model.layers.{i}.mlp.down_proj.weight" for i in range(2)]

    converted = SU._convert_lora_keys_to_safetensor_format(
        _fake_lora_weights(lora_keys, (32, 32)), disk_keys,
        model_class_name = "Gemma3ForConditionalGeneration",
    )
    for disk_key in disk_keys[:2]:
        module_key = disk_key[: -len(".weight")]
        assert module_key in converted, (
            f"{module_key} is on disk but no adapter resolved onto it: {sorted(converted)}"
        )


@pytest.mark.parametrize("pattern, literal", [
    (r"^visual",                                        "visual"),
    (r"^model(?!\.(language_model|visual))",            "model"),
    (r"(?<!_)model(?!\.(language_model|visual))",       "model"),
    # Losing the escaped separator rewrites `model.encoder...` to `backboneencoder...`.
    (r"^backbone\.",                                    "backbone."),
    (r"^language_model\.model\.",                       "language_model.model."),
    (r"^embed_out\.",                                   "embed_out."),
    (r"\.ln1\.",                                        ".ln1."),
    (r"blocks\.(\d+)\.",                               "blocks."),
    (r"^model\.(?:(?!language_model\.))(.+)$",           "model."),
    (r"(?!x)",                                          ""),
    (r"(?<!_)",                                         ""),
    ("",                                                ""),
])
def test_pattern_literal_prefix(pattern, literal):
    assert SU._pattern_literal_prefix(pattern) == literal


def test_escaped_separator_in_a_rename_still_resolves(monkeypatch):
    monkeypatch.setattr(SU, "_get_checkpoint_conversion_mapping",
                        lambda name: {r"^backbone\.": "model."})
    disk_keys = [f"backbone.encoder.layer.{i}.attention.query.weight" for i in range(2)]
    lora_keys = [f"model.encoder.layer.{i}.attention.query" for i in range(2)]
    converted = SU._convert_lora_keys_to_safetensor_format(
        _fake_lora_weights(lora_keys, (32, 32)), disk_keys,
        model_class_name = "Sapiens2ForSemanticSegmentation",
    )
    for disk_key in disk_keys:
        assert disk_key[: -len(".weight")] in converted, sorted(
            key for key in converted if isinstance(key, str)
        )


def test_two_renames_onto_one_target_pick_the_one_with_backing(monkeypatch):
    r"""`hunyuan_vl` maps both `^model\.vit` and `^vit` onto `model.vision_tower`."""
    monkeypatch.setattr(SU, "_get_checkpoint_conversion_mapping", lambda name: {
        r"^model(?!\.(language_model|vit|vision_tower))" : "model.language_model",
        r"^model\.vit"                                    : "model.vision_tower",
        r"^vit"                                           : "model.vision_tower",
    })
    disk_keys = ([f"model.vit.blocks.{i}.attn.qkv.weight" for i in range(2)]
                 + [f"model.layers.{i}.self_attn.q_proj.weight" for i in range(2)])
    lora_keys = ([f"model.vision_tower.blocks.{i}.attn.qkv" for i in range(2)]
                 + [f"model.language_model.layers.{i}.self_attn.q_proj" for i in range(2)])
    converted = SU._convert_lora_keys_to_safetensor_format(
        _fake_lora_weights(lora_keys, (32, 32)), disk_keys,
        model_class_name = "HunyuanVLForConditionalGeneration",
    )
    for disk_key in disk_keys:
        assert disk_key[: -len(".weight")] in converted, sorted(
            key for key in converted if isinstance(key, str)
        )


def test_vl_merge_covers_language_and_vision_towers(tmp_path):
    _skip_unless_vl_available()
    base_dir, out_dir, base_tensors, peft_model, adapted = _stage_tiny_vl(str(tmp_path))

    # The bug only exists when the checkpoint layout differs from the module paths.
    assert any(k.startswith("model.layers.") for k in base_tensors), sorted(base_tensors)[:5]
    assert any(k.startswith("model.language_model.") for k in adapted), sorted(adapted)[:5]

    H.run_merge(peft_model, base_dir, out_dir, save_dtype = torch.float32)
    merged = H.read_safetensors_dir(out_dir)

    language_keys = _language_weight_keys(base_tensors)
    assert language_keys, sorted(base_tensors)[:5]
    changed = [k for k in language_keys if not torch.equal(merged[k], base_tensors[k])]
    assert len(changed) >= len(language_keys) // 2, (
        f"language tower left at base weights: {len(changed)} of {len(language_keys)} "
        f"tensors changed. The adapters resolved to nothing and the merge said nothing."
    )

    vision_keys = sorted(k for k in base_tensors if k.startswith("visual.") and k.endswith(".weight"))
    if vision_keys:
        assert any(not torch.equal(merged[k], base_tensors[k]) for k in vision_keys)

    n_adapted, n_passthrough = _assert_merge_values(base_tensors, merged, adapted)
    assert n_adapted >= len(language_keys) // 2 and n_passthrough >= 1


def test_vl_merge_refuses_when_the_bridge_is_unavailable(tmp_path, monkeypatch):
    """A Transformers release can leave Unsloth without the mapping."""
    _skip_unless_vl_available()
    base_dir, out_dir, base_tensors, peft_model, _ = _stage_tiny_vl(str(tmp_path))
    monkeypatch.setattr(SU, "_get_checkpoint_conversion_mapping", lambda name: {})
    monkeypatch.setattr(SU, "_LoaderNames", lambda model: None)
    monkeypatch.delenv("UNSLOTH_ALLOW_PARTIAL_LORA_MERGE", raising = False)

    with pytest.raises(PartialLoraMergeError) as excinfo:
        H.run_merge(peft_model, base_dir, out_dir, save_dtype = torch.float32)

    message = str(excinfo.value)
    assert "model.language_model." in message, message
    assert "Refusing to write a partially merged model" in message, message
    assert "UNSLOTH_ALLOW_PARTIAL_LORA_MERGE" in message, message

    # A refusal after the shard loop would leave a half-merged export.
    if os.path.isdir(out_dir):
        staged = H.read_safetensors_dir(out_dir)
        for key, tensor in staged.items():
            assert key in base_tensors, key
            assert torch.equal(tensor, base_tensors[key]), (
                f"{key} was rewritten before the refusal"
            )


def test_partial_merge_escape_hatch_downgrades_the_refusal(tmp_path, monkeypatch):
    _skip_unless_vl_available()
    base_dir, out_dir, base_tensors, peft_model, _ = _stage_tiny_vl(str(tmp_path))
    monkeypatch.setattr(SU, "_get_checkpoint_conversion_mapping", lambda name: {})
    monkeypatch.setattr(SU, "_LoaderNames", lambda model: None)
    monkeypatch.setenv("UNSLOTH_ALLOW_PARTIAL_LORA_MERGE", "1")

    H.run_merge(peft_model, base_dir, out_dir, save_dtype = torch.float32)
    merged = H.read_safetensors_dir(out_dir)
    assert merged
    language_keys = _language_weight_keys(base_tensors)
    assert all(torch.equal(merged[k], base_tensors[k]) for k in language_keys)


class _FakeLinear(torch.nn.Module):
    def __init__(self, out_features, in_features):
        super().__init__()
        self.out_features = out_features
        self.in_features = in_features


def _fake_lora_weights(keys, shape):
    weights = collections.defaultdict(lambda: LoraStats(None, None, None, 0))
    for key in keys:
        weights[key] = LoraStats(
            module = _FakeLinear(*shape),
            lora_A = torch.zeros(8, shape[1]),
            lora_B = torch.ones(shape[0], 8),
            alpha  = 1.0,
        )
    return weights


_DISK_SHAPES = {f"model.layers.{i}.self_attn.q_proj": (2048, 2048) for i in range(4)}
_DISK_KEYS = {f"{module}.weight" for module in _DISK_SHAPES}


def _unresolved(lora_weights, model_class_name):
    return _unresolved_lora_targets(
        lora_weights, _DISK_KEYS, _DISK_SHAPES, model_class_name,
    )


def test_accounting_reports_a_missed_prefix_bridge(monkeypatch):
    monkeypatch.setattr(SU, "_get_checkpoint_conversion_mapping", lambda name: {})
    keys = [f"model.language_model.layers.{i}.self_attn.q_proj" for i in range(4)]
    unresolved = _unresolved(_fake_lora_weights(keys, (2048, 2048)), _VL_CLASS)
    assert list(unresolved) == [("model.language_model.", "model.")]
    assert len(unresolved[("model.language_model.", "model.")]) == 4


def test_accounting_ignores_a_tower_absent_from_the_export(monkeypatch):
    monkeypatch.setattr(SU, "_get_checkpoint_conversion_mapping", lambda name: {})
    keys = [f"model.vision_tower.vision_model.encoder.layers.{i}.self_attn.q_proj"
            for i in range(4)]
    unresolved = _unresolved(
        _fake_lora_weights(keys, (1152, 1152)), "Gemma3ForConditionalGeneration",
    )
    assert unresolved == {}


def test_accounting_ignores_a_shape_coincidence_on_a_merged_tensor(monkeypatch):
    monkeypatch.setattr(SU, "_get_checkpoint_conversion_mapping", lambda name: {})
    vision_keys = [f"model.vision_tower.vision_model.encoder.layers.{i}.self_attn.q_proj"
                   for i in range(4)]
    text_keys = [f"model.layers.{i}.self_attn.q_proj" for i in range(4)]
    weights = _fake_lora_weights(vision_keys + text_keys, (2048, 2048))
    unresolved = _unresolved(weights, "Gemma3ForConditionalGeneration")
    assert unresolved == {}


def test_accounting_ignores_modules_to_save_without_an_adapter(monkeypatch):
    monkeypatch.setattr(SU, "_get_checkpoint_conversion_mapping", lambda name: {})
    weights = collections.defaultdict(lambda: LoraStats(None, None, None, 0))
    weights["model.language_model.layers.0.self_attn.q_proj"] = LoraStats(
        module = _FakeLinear(2048, 2048), lora_A = None, lora_B = None, alpha = 1.0,
    )
    assert _unresolved(weights, _VL_CLASS) == {}


def test_accounting_reports_a_prefix_one_component_short(monkeypatch):
    monkeypatch.setattr(SU, "_get_checkpoint_conversion_mapping", lambda name: {
        r"^language_model": "model.language_model",
        r"^vision_tower": "model.vision_tower",
    })
    monkeypatch.delenv("UNSLOTH_ALLOW_PARTIAL_LORA_MERGE", raising = False)
    weights = _fake_lora_weights(
        [f"model.vision_tower.encoder.layers.{i}.self_attn.q_proj" for i in range(2)], (32, 32),
    )
    weights.update(_fake_lora_weights(
        [f"model.language_model.layers.{i}.self_attn.q_proj" for i in range(2)], (64, 64),
    ))
    shapes = {f"vision_tower.vision_model.encoder.layers.{i}.self_attn.q_proj": (32, 32) for i in range(2)}
    shapes.update({f"language_model.layers.{i}.self_attn.q_proj": (64, 64) for i in range(2)})

    with pytest.raises(PartialLoraMergeError,
                       match = r"`vision_tower\.` in the adapter is `vision_tower\.vision_model\.` on disk"):
        SU._check_lora_merge_is_complete(
            None, [], weights, "Gemma3ForConditionalGeneration",
            disk = ({f"{module}.weight" for module in shapes}, shapes),
        )


def _tiny_vlm_in_hub_layout(family, base_dir):
    """Saves a tiny VLM with Hub-style keys (`[model.]vision_tower.vision_model.`), which Transformers 5.6+ no longer writes."""
    import transformers as T
    from safetensors.torch import load_file, save_file

    text = dict(hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 4,
                num_key_value_heads = 2, vocab_size = 64, max_position_embeddings = 64, head_dim = 8)
    vision = dict(hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 4,
                  image_size = 16, patch_size = 8, num_channels = 3)
    flat = "vision_tower."
    if family == "gemma3":
        config = T.Gemma3Config(text_config = text, vision_config = vision)
    elif family == "llava":
        config = T.LlavaConfig(text_config = T.LlamaConfig(**text), vision_config = T.CLIPVisionConfig(**vision))
    else:
        flat = "model.vision_tower."
        config = T.AutoConfig.for_model("lfm2_vl")
        for key, value in dict(hidden_size = 32, intermediate_size = 64, block_ff_dim = 64, num_hidden_layers = 2,
                               num_attention_heads = 4, num_key_value_heads = 2, vocab_size = 64,
                               layer_types = ["conv", "full_attention"], full_attn_idxs = [1]).items():
            setattr(config.text_config, key, value)
        for key, value in dict(hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2,
                               num_attention_heads = 4).items():
            setattr(config.vision_config, key, value)
        config.projector_hidden_size, config.image_token_id = 32, 60
    hub = flat + "vision_model."
    torch.manual_seed(H.SEED)
    model = T.AutoModelForImageTextToText.from_config(config).to(torch.float32)
    model.save_pretrained(base_dir, safe_serialization = True)
    for name in os.listdir(base_dir):
        if not name.endswith(".safetensors"): continue
        path = os.path.join(base_dir, name)
        save_file({
            (hub + key[len(flat):] if key.startswith(flat) and not key.startswith(hub) else key)
            : tensor for key, tensor in load_file(path).items()
        }, path, metadata = {"format": "pt"})
    reloaded = T.AutoModelForImageTextToText.from_pretrained(base_dir).state_dict()
    assert all(torch.equal(reloaded[key], value) for key, value in model.state_dict().items())
    model.config._name_or_path = base_dir
    return model


@pytest.mark.parametrize("family", ["gemma3", "llava", "lfm2_vl"])
def test_vision_tower_lora_merges_from_a_hub_layout_checkpoint(tmp_path, family):
    import transformers as T
    from peft import LoraConfig, get_peft_model

    if family == "lfm2_vl" and int(T.__version__.split(".")[0]) < 5:
        pytest.skip(reason = "Transformers 4 lacks LFM2-VL or cannot reload its saved model type")
    H.set_offline_cpu_env()
    base_dir, out_dir = os.path.join(str(tmp_path), "base"), os.path.join(str(tmp_path), "merged")
    model = _tiny_vlm_in_hub_layout(family, base_dir)
    expected = {key : value.clone() for key, value in model.state_dict().items()}
    peft_model = get_peft_model(model, LoraConfig(
        r = 8, lora_alpha = 16, lora_dropout = 0.0, bias = "none",
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "fc1", "fc2",
                          "gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"],
    ))
    H.seed_lora(peft_model)
    adapted = H.extract_adapted(peft_model)
    assert any(".vision_tower." in key for key in adapted), sorted(adapted)[:5]
    assert any(".language_model." in key for key in adapted)
    for key, lora in adapted.items():
        expected[key] = H._ref_dense(expected[key], lora).to(torch.float32)

    H.run_merge(peft_model, base_dir, out_dir, save_dtype = torch.float32)
    merged = T.AutoModelForImageTextToText.from_pretrained(out_dir).state_dict()

    assert merged.keys() == expected.keys()
    wrong = sorted(key for key, value in expected.items()
                   if not (torch.allclose(merged[key], value, atol = 1e-5, rtol = 1e-5)
                           if key in adapted else torch.equal(merged[key], value)))
    assert not wrong, f"{len(wrong)} of {len(adapted)} adapted weights not merged, e.g. {wrong[:3]}"


def test_even_one_unplaced_module_refuses_and_states_its_share(tmp_path, monkeypatch):
    """A size threshold would downgrade a genuine text-encoder under-merge to a notice."""
    if not H.family_available("llama"):
        pytest.skip("llama unavailable in this transformers")
    H.set_offline_cpu_env()
    monkeypatch.delenv("UNSLOTH_ALLOW_PARTIAL_LORA_MERGE", raising = False)
    spec = H.make_spec("llama")
    base_dir = os.path.join(str(tmp_path), "base")
    model = H.build_and_save_base(spec, base_dir)
    peft_model = H.attach_lora(model, spec, "full")

    # Deleting `extra.` must land on a real same-shape tensor nothing else claims.
    lora_weights, _ = SU.create_lora_statistics(peft_model, merge_into_original = True)
    placed = sum(1 for key, stats in lora_weights.items()
                 if isinstance(key, str) and stats.lora_A is not None)
    assert placed >= 3, placed
    target = "model.layers.0.self_attn.k_proj"
    hidden = spec.config.num_key_value_heads * (spec.config.hidden_size
                                                // spec.config.num_attention_heads)
    lora_weights["model.extra." + target] = LoraStats(
        module = _FakeLinear(hidden, spec.config.hidden_size),
        lora_A = torch.zeros(8, spec.config.hidden_size),
        lora_B = torch.ones(hidden, 8),
        alpha  = 1.0,
    )
    lora_weights.pop(target, None)

    with pytest.raises(PartialLoraMergeError) as excinfo:
        SU._check_lora_merge_is_complete(
            base_dir,
            sorted(name for name in os.listdir(base_dir) if name.endswith(".safetensors")),
            lora_weights, "LlamaForCausalLM",
        )
    message = str(excinfo.value)
    assert "model.extra." in message, message
    assert f"1 of {placed}" in message, message


def test_a_convolution_target_is_named_instead_of_crashing_the_matmul():
    stats = LoraStats(
        module = _FakeLinear(32, 3), lora_A = torch.zeros(8, 3),
        lora_B = torch.zeros(32, 8), alpha = 1.0,
    )
    with pytest.raises(ValueError, match = "patch_embed.proj"):
        SU._merge_lora(torch.zeros(32, 3, 8, 8), stats, "vision_tower.patch_embed.proj.weight")

    weight = torch.arange(6, dtype = torch.float32).reshape(3, 2)
    stats_2d = LoraStats(
        module = _FakeLinear(3, 2), lora_A = torch.ones(1, 2),
        lora_B = torch.ones(3, 1), alpha = 2.0,
    )
    merged = SU._merge_lora(weight.clone(), stats_2d, "layers.0.self_attn.q_proj.weight")
    torch.testing.assert_close(merged.cpu().float(), weight + 2.0, atol = 0, rtol = 0)


def test_save_method_lora_warns_that_it_is_not_an_adapter_save(tmp_path):
    """save_method "lora" only warns, since raising would break existing calls."""
    if not H.family_available("llama"):
        pytest.skip("llama unavailable in this transformers")
    H.set_offline_cpu_env()
    spec = H.make_spec("llama")
    base_dir = os.path.join(str(tmp_path), "base")
    out_dir  = os.path.join(str(tmp_path), "merged")
    model = H.build_and_save_base(spec, base_dir)
    base_tensors = H.read_safetensors_dir(base_dir)
    peft_model = H.attach_lora(model, spec, "full")
    adapted = H.extract_adapted(peft_model)

    with pytest.warns(UserWarning, match = "adapter_config.json"):
        SU.merge_and_overwrite_lora(
            get_model_name = lambda *args, **kwargs: base_dir,
            model = peft_model,
            tokenizer = None,
            save_directory = out_dir,
            save_method = "lora",
            output_dtype = torch.float32,
            push_to_hub = False,
        )
    merged = H.read_safetensors_dir(out_dir)
    assert merged
    n_adapted, n_passthrough = _assert_merge_values(base_tensors, merged, adapted)
    assert n_adapted >= 1 and n_passthrough >= 1


@pytest.mark.parametrize("family", ["llama", "qwen3"])
def test_exact_merge_is_unchanged_by_the_accounting(family, tmp_path):
    if not H.family_available(family):
        pytest.skip(f"{family} unavailable in this transformers")
    n_adapted, n_passthrough = H.run_case(family, "full", str(tmp_path))
    assert n_adapted >= 1 and n_passthrough >= 1


def _tiny_llama(base_dir, *, tie_word_embeddings = False):
    import transformers as T

    cfg = T.AutoConfig.for_model(
        "llama", hidden_size = _H, intermediate_size = _I, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, vocab_size = 64,
        max_position_embeddings = 64, tie_word_embeddings = tie_word_embeddings,
    )
    torch.manual_seed(H.SEED)
    model = T.AutoModelForCausalLM.from_config(cfg).to(torch.float32)
    model.save_pretrained(base_dir, safe_serialization = True)
    model.config._name_or_path = base_dir
    return model


def _attach_text_lora(model, targets, **kwargs):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(H.SEED)
    peft_model = get_peft_model(model, LoraConfig(
        r = 8, lora_alpha = 16, lora_dropout = 0.0, bias = "none",
        target_modules = list(targets), **kwargs,
    ))
    H.seed_lora(peft_model)
    return peft_model


_ATTENTION_AND_MLP = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@pytest.mark.parametrize(
    "tie, targets, kwargs",
    [
        (False, _ATTENTION_AND_MLP, {}),
        (True,  _ATTENTION_AND_MLP, {}),
        (True,  _ATTENTION_AND_MLP, {"modules_to_save": ["lm_head"]}),
        (False, ("q_proj", "lm_head", "embed_tokens"), {}),
    ],
    ids = ["text_only", "tied_embeddings", "tied_plus_modules_to_save", "embedding_and_head"],
)
def test_a_text_only_merge_is_never_refused(tmp_path, tie, targets, kwargs):
    H.set_offline_cpu_env()
    base_dir = str(tmp_path / "base")
    out_dir  = str(tmp_path / "merged")
    model = _tiny_llama(base_dir, tie_word_embeddings = tie)
    base_tensors = H.read_safetensors_dir(base_dir)
    if tie:
        assert "lm_head.weight" not in base_tensors, sorted(base_tensors)

    peft_model = _attach_text_lora(model, targets, **kwargs)
    H.run_merge(peft_model, base_dir, out_dir, save_dtype = torch.float32)

    merged = H.read_safetensors_dir(out_dir)
    assert merged
    if tie:
        assert "lm_head.weight" not in merged, sorted(merged)


@pytest.mark.parametrize("one_lora_for_both", [True, False])
def test_the_lora_of_a_tied_head_is_no_reason_to_stop(tmp_path, monkeypatch, capsys, one_lora_for_both):
    monkeypatch.delenv("UNSLOTH_ALLOW_PARTIAL_LORA_MERGE", raising = False)
    H.set_offline_cpu_env()
    base_dir, out_dir = str(tmp_path / "base"), str(tmp_path / "merged")
    model = _tiny_llama(base_dir, tie_word_embeddings = True)
    try: peft_model = _attach_text_lora(model, ("q_proj", "embed_tokens", "lm_head"), ensure_weight_tying = one_lora_for_both)
    except TypeError: pytest.skip("this PEFT ties no LoRA")
    table, head = peft_model.base_model.model.model.embed_tokens, peft_model.base_model.model.lm_head
    if not hasattr(table, "lora_embedding_B"): pytest.skip("this PEFT ties no LoRA of an embedding")
    with torch.no_grad():
        lora_A = table.lora_embedding_A["default"]
        lora_A.copy_(torch.linspace(0.01, 0.1, lora_A.numel()).reshape(lora_A.shape))  # A starts at zero; without this fill, both deltas are 0 and the check below proves nothing.
        table.lora_embedding_B["default"].fill_(0.1)
    # PEFT 0.18 ties only modules_to_save: the merge must then say which of the two LoRAs it drops.
    shared = torch.allclose(head.get_delta_weight("default"), table.get_delta_weight("default"))
    assert shared is (one_lora_for_both and Version(importlib.metadata.version("peft")) >= Version("0.19.0"))
    want = table.base_layer.weight + table.get_delta_weight("default")
    H.run_merge(peft_model, base_dir, out_dir, save_dtype = torch.float32)
    torch.testing.assert_close(H.read_safetensors_dir(out_dir)["model.embed_tokens.weight"], want.data)
    printed = capsys.readouterr().out
    said = "`lm_head` is not merged, as the layer shares its weight with `model.embed_tokens`" in printed
    assert said is not shared
    assert ("PEFT 0.19 or newer trains one LoRA for both" in printed) is said


def _one_unplaced_lora(hidden = _H):
    lora_weights = collections.defaultdict(lambda: LoraStats(None, None, None, 0))
    lora_weights["model.language_model.layers.0.self_attn.q_proj"] = LoraStats(
        module = torch.nn.Linear(hidden, hidden, bias = False),
        lora_A = torch.zeros(8, hidden), lora_B = torch.ones(hidden, 8), alpha = 1.0,
    )
    return lora_weights


@pytest.mark.parametrize(
    "value, refuses",
    [("1", False), ("0", True), ("", True), ("true", True), ("yes", True)],
)
def test_only_an_exact_1_opens_the_escape_hatch(tmp_path, monkeypatch, value, refuses):
    from safetensors.torch import save_file

    shard = tmp_path / "model.safetensors"
    save_file({"model.layers.0.self_attn.q_proj.weight": torch.zeros(_H, _H)}, str(shard))

    monkeypatch.setenv("UNSLOTH_ALLOW_PARTIAL_LORA_MERGE", value)
    call = lambda: SU._check_lora_merge_is_complete(
        str(tmp_path), ["model.safetensors"], _one_unplaced_lora(), "LlamaForCausalLM",
    )
    if refuses:
        with pytest.raises(PartialLoraMergeError):
            call()
    else:
        assert call()


def test_the_guard_is_a_noop_when_no_shard_is_staged_yet(tmp_path):
    assert SU._check_lora_merge_is_complete(
        str(tmp_path), ["absent.safetensors"], _one_unplaced_lora(), "LlamaForCausalLM",
    ) == {}


def test_a_quantized_module_is_measured_by_its_feature_counts():
    class _Packed(torch.nn.Module):
        in_features, out_features = _H, 2 * _H
        def __init__(self):
            super().__init__()
            # bitsandbytes stores a flat uint8 buffer, not (out, in).
            self.weight = torch.nn.Parameter(
                torch.zeros(_H * 2 * _H // 2, 1, dtype = torch.uint8), requires_grad = False,
            )

    stats = LoraStats(module = _Packed(), lora_A = torch.zeros(8, _H),
                      lora_B = torch.ones(2 * _H, 8), alpha = 1.0)
    assert SU._lora_target_logical_shape(stats) == (2 * _H, _H)

    lora_weights = collections.defaultdict(lambda: LoraStats(None, None, None, 0))
    lora_weights["model.language_model.layers.0.self_attn.q_proj"] = stats
    assert _unresolved_lora_targets(
        lora_weights, {"model.layers.0.self_attn.q_proj.weight"},
        {"model.layers.0.self_attn.q_proj": (2 * _H, _H)}, "LlamaForCausalLM",
    )
    assert _unresolved_lora_targets(
        lora_weights, {"model.layers.0.self_attn.q_proj.weight"},
        {"model.layers.0.self_attn.q_proj": (_H * 2 * _H // 2, 1)}, "LlamaForCausalLM",
    ) == {}


def test_the_guard_stays_cheap_on_a_large_adapter():
    import time

    lora_weights = collections.defaultdict(lambda: LoraStats(None, None, None, 0))
    disk_keys, disk_shapes = set(), {}
    for layer in range(125):
        for projection in ("q_proj", "k_proj", "v_proj", "o_proj",
                           "gate_proj", "up_proj", "down_proj", "extra_proj"):
            lora_weights[f"model.mystery_tower.layers.{layer}.self_attn.{projection}"] = LoraStats(
                module = torch.nn.Linear(_H, _H, bias = False),
                lora_A = torch.zeros(8, _H), lora_B = torch.ones(_H, 8), alpha = 1.0,
            )
            key = f"model.layers.{layer}.self_attn.{projection}"
            disk_keys.add(key + ".weight")
            disk_shapes[key] = (_H, _H)
    for filler in range(6000):
        disk_keys.add(f"model.layers.{filler // 60}.mlp.filler{filler}.weight")

    started = time.time()
    unresolved = _unresolved_lora_targets(lora_weights, disk_keys, disk_shapes, "LlamaForCausalLM")
    elapsed = time.time() - started

    assert unresolved, "a wholly unplaced adapter must be reported"
    assert elapsed < 60, f"the guard took {elapsed:.1f}s on 1000 modules"


def test_a_packed_target_gets_a_logical_shape_so_the_bridge_is_still_reported(tmp_path, monkeypatch):
    """mxfp4 <module>_blocks has no .weight and needs a logical disk shape (issue 5290)."""
    from safetensors.torch import save_file

    monkeypatch.setattr(SU, "_get_checkpoint_conversion_mapping", lambda name: {})

    shard = "model-00001-of-00001.safetensors"
    tensors = {}
    for i in range(4):
        module = f"model.layers.{i}.self_attn.q_proj"
        tensors[f"{module}_blocks"] = torch.zeros(2048, 32, 32, dtype = torch.uint8)
        tensors[f"{module}_scales"] = torch.zeros(2048, 32, dtype = torch.uint8)
    save_file(tensors, os.path.join(str(tmp_path), shard))

    disk_keys, disk_shapes = SU._disk_module_shapes(str(tmp_path), [shard])

    assert "model.layers.0.self_attn.q_proj_blocks" in disk_keys
    assert "model.layers.0.self_attn.q_proj_scales" in disk_keys
    assert disk_shapes.get("model.layers.0.self_attn.q_proj") == (2048, 2048)

    keys = [f"model.language_model.layers.{i}.self_attn.q_proj" for i in range(4)]
    unresolved = _unresolved_lora_targets(
        _fake_lora_weights(keys, (2048, 2048)), disk_keys, disk_shapes, _VL_CLASS,
    )
    assert list(unresolved) == [("model.language_model.", "model.")]
    assert len(unresolved[("model.language_model.", "model.")]) == 4


def test_a_packed_moe_stack_is_not_given_a_two_dimensional_shape(tmp_path):
    """`_lora_target_logical_shape` is always 2-D, so a 3D expert stack never matches."""
    from safetensors.torch import save_file

    shard = "model-00001-of-00001.safetensors"
    save_file(
        {
            "model.layers.0.mlp.experts.gate_up_proj_blocks":
                torch.zeros(4, 512, 16, 16, dtype = torch.uint8),
            "model.layers.0.mlp.experts.gate_up_proj_scales":
                torch.zeros(4, 512, 16, dtype = torch.uint8),
        },
        os.path.join(str(tmp_path), shard),
    )

    _, disk_shapes = SU._disk_module_shapes(str(tmp_path), [shard])
    assert "model.layers.0.mlp.experts.gate_up_proj" not in disk_shapes


def test_a_blocks_tensor_with_no_scales_partner_is_not_given_a_shape(tmp_path):
    from safetensors.torch import save_file

    shard = "model-00001-of-00001.safetensors"
    save_file(
        {"model.layers.0.self_attn.q_proj_blocks": torch.zeros(2048, 32, 32, dtype = torch.uint8)},
        os.path.join(str(tmp_path), shard),
    )

    _, disk_shapes = SU._disk_module_shapes(str(tmp_path), [shard])
    assert "model.layers.0.self_attn.q_proj" not in disk_shapes


def _fuse_mlp_inputs(folder):
    from safetensors.torch import load_file, save_file

    path = os.path.join(folder, "model.safetensors")
    tensors = load_file(path)
    for layer in range(2):
        mlp = f"model.layers.{layer}.mlp."
        parts = [tensors.pop(f"{mlp}{name}.weight") for name in ("up_proj", "gate_proj")]
        tensors[f"{mlp}ff_proj.weight"] = torch.cat(parts)
    save_file(tensors, path, metadata = {"format": "pt"})


@pytest.mark.parametrize("trained", [True, False])
def test_a_trained_lora_without_a_tensor_to_change_is_refused_by_name(tmp_path, monkeypatch, trained):
    monkeypatch.delenv("UNSLOTH_ALLOW_PARTIAL_LORA_MERGE", raising = False)
    H.set_offline_cpu_env()
    base_dir, out_dir = str(tmp_path / "base"), str(tmp_path / "merged")
    peft_model = _attach_text_lora(_tiny_llama(base_dir), ("q_proj", "gate_proj", "up_proj"))
    _fuse_mlp_inputs(base_dir)
    if not trained:
        for name, module in peft_model.named_modules():
            if name.endswith(("gate_proj", "up_proj")): torch.nn.init.zeros_(module.lora_B["default"].weight)
        H.run_merge(peft_model, base_dir, out_dir, save_dtype = torch.float32)
        return
    with pytest.raises(PartialLoraMergeError, match = "4 of 6 trained LoRA module.*model.layers.0.mlp.gate_proj"):
        H.run_merge(peft_model, base_dir, out_dir, save_dtype = torch.float32)
    assert not os.path.isdir(out_dir) or not os.listdir(out_dir)
    created = []
    monkeypatch.setattr(SU, "create_huggingface_repo", lambda **kwargs: created.append(kwargs) or 1 / 0)
    push = lambda: SU.merge_and_overwrite_lora(
        lambda *args, **kwargs: base_dir, model = peft_model, save_directory = "someone/merged", push_to_hub = True, token = "hf_fake")
    with pytest.raises(PartialLoraMergeError): push()
    assert not created
    monkeypatch.setenv("UNSLOTH_ALLOW_PARTIAL_LORA_MERGE", "1")
    with pytest.raises(ZeroDivisionError): push()
    H.run_merge(peft_model, base_dir, out_dir, save_dtype = torch.float32)


def test_an_index_that_misses_a_name_is_checked_against_the_files(tmp_path, monkeypatch):
    monkeypatch.delenv("UNSLOTH_ALLOW_PARTIAL_LORA_MERGE", raising = False)
    H.set_offline_cpu_env()
    peft_model = _attach_text_lora(_tiny_llama(str(tmp_path / "base")), ("q_proj", "gate_proj"))
    base = SU.find_lora_base_model(peft_model)
    lora_weights, _ = SU.create_lora_statistics(peft_model, merge_into_original = True)
    names = {f"{name}.weight": {} for name, module in base.named_modules() if name.endswith(("q_proj", "gate_proj"))}
    index = dict.fromkeys([name for name in names if "layers.1" not in name], "model.safetensors")
    read = []
    def headers(found):
        return lambda: read.append(1) or found

    check = lambda index, found: SU._refuse_lost_loras_before_download(lora_weights, index, headers(found), base, True)
    check(names, None)
    assert not read
    check(index, [names])
    check(index, None)
    assert len(read) == 2
    with pytest.raises(PartialLoraMergeError, match = "2 of 4 trained .*layers.1.*Nothing was written"):
        check(index, [index])
