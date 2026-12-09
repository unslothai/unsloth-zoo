# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""MLX -> PEFT export of mlx-vlm adapters: the text decoder maps to the transformers module path, towers refuse."""

from __future__ import annotations

import json
import os

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
safetensors_torch = pytest.importorskip("safetensors.torch")

from unsloth_zoo.mlx import peft_interop
from unsloth_zoo.mlx.peft_interop import convert_mlx_dir_to_peft, export_peft_adapter

RANK = 4
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PARENT = {"q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn",
          "o_proj": "self_attn", "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp"}


def _meta_model(model_type, arch, num_layers=2):
    from transformers import CONFIG_MAPPING
    if not hasattr(transformers, arch) or model_type not in CONFIG_MAPPING:
        pytest.skip(reason=f"{arch} is not in this transformers version, so there is no reference layout to compare against")
    cfg = CONFIG_MAPPING[model_type]()
    text = getattr(cfg, "text_config", None) or cfg
    text.num_hidden_layers = num_layers
    for attr in ("layer_types",):
        if isinstance(getattr(text, attr, None), list):
            setattr(text, attr, list(getattr(text, attr))[:num_layers])
    if hasattr(text, "num_kv_shared_layers"):
        text.num_kv_shared_layers = 0
    # transformers 4.57 Qwen3-VL rotary reads rope_scaling["mrope_section"] but its default config leaves it None.
    if model_type.startswith("qwen3_vl") and getattr(text, "rope_scaling", {}) is None:
        text.rope_scaling = {"rope_type": "default", "mrope_section": [24, 20, 20]}
    try:
        with torch.device("meta"):
            return getattr(transformers, arch)._from_config(cfg)
    except ImportError as exc:  # e.g. Gemma 3n's default vision tower needs timm
        pytest.skip(reason=f"{arch} cannot be built here (optional dependency missing): {exc}".strip())


def _write_mlx_adapter(path, tensors, scale=2.0):
    os.makedirs(path)
    safetensors_torch.save_file(tensors, os.path.join(path, "adapters.safetensors"))
    with open(os.path.join(path, "adapter_config.json"), "w") as f:
        json.dump({
            "fine_tune_type": "lora",
            "num_layers": 2,
            "lora_parameters": {"rank": RANK, "scale": scale, "dropout": 0.0},
            "base_model_name_or_path": "test/base",
        }, f)


def _fake_mlx_tensors(model, hf_text_prefix, mlx_text_prefix, num_layers=2):
    """lora_a (in, r) / lora_b (r, out) per targeted text-decoder linear, named the mlx-lm / mlx-vlm way."""
    by_name = dict(model.named_modules())
    tensors, expected = {}, {}
    for i in range(num_layers):
        for leaf in TARGETS:
            sub = f"layers.{i}.{PARENT[leaf]}.{leaf}"
            mod = by_name.get(hf_text_prefix + sub)
            if mod is None:
                continue
            gen = torch.Generator().manual_seed(len(tensors))
            a = torch.randn(mod.in_features, RANK, generator=gen)
            b = torch.randn(RANK, mod.out_features, generator=gen)
            tensors[f"{mlx_text_prefix}{sub}.lora_a"] = a
            tensors[f"{mlx_text_prefix}{sub}.lora_b"] = b
            expected[hf_text_prefix + sub] = (a, b)
    assert expected
    return tensors, expected


def _peft_lora_keys(model, module_paths):
    """Keys get_peft_model would save for exactly these modules (adapter name stripped, as saved files are)."""
    pattern = "^(" + "|".join(p.replace(".", "\\.") for p in module_paths) + ")$"
    cfg = peft.LoraConfig(r=RANK, lora_alpha=2 * RANK, target_modules=pattern)
    wrapped = peft.get_peft_model(model, cfg)
    state = peft.get_peft_model_state_dict(wrapped)
    return {k: tuple(v.shape) for k, v in state.items()}


VLM_CASES = [
    ("gemma4", "Gemma4ForConditionalGeneration"),
    ("gemma3", "Gemma3ForConditionalGeneration"),
    ("gemma3n", "Gemma3nForConditionalGeneration"),
    ("qwen2_vl", "Qwen2VLForConditionalGeneration"),
    ("qwen2_5_vl", "Qwen2_5_VLForConditionalGeneration"),
    ("qwen3_vl", "Qwen3VLForConditionalGeneration"),
    ("qwen3_5", "Qwen3_5ForConditionalGeneration"),
    ("mistral3", "Mistral3ForConditionalGeneration"),
    ("llava", "LlavaForConditionalGeneration"),
    ("paligemma", "PaliGemmaForConditionalGeneration"),
]


@pytest.mark.parametrize("model_type,arch", VLM_CASES)
def test_vlm_text_decoder_maps_to_transformers_paths(tmp_path, model_type, arch):
    model = _meta_model(model_type, arch)
    hf_prefix = peft_interop._VLM_TEXT_DECODER_PEFT_PREFIX[model_type]
    tensors, expected = _fake_mlx_tensors(model, hf_prefix, "language_model.model.")
    src, dst = str(tmp_path / "mlx"), str(tmp_path / "peft")
    _write_mlx_adapter(src, tensors)
    convert_mlx_dir_to_peft(src, dst, model_type=model_type)

    out = safetensors_torch.load_file(os.path.join(dst, "adapter_model.safetensors"))
    got = {k: tuple(v.shape) for k, v in out.items()}
    assert got == _peft_lora_keys(model, sorted(expected))
    for path, (a, b) in expected.items():
        assert torch.equal(out[f"base_model.model.{path}.lora_A.weight"], a.T)
        assert torch.equal(out[f"base_model.model.{path}.lora_B.weight"], b.T)
    with open(os.path.join(dst, "adapter_config.json")) as f:
        cfg = json.load(f)
    assert cfg["target_modules"] == sorted(expected)
    assert (cfg["r"], cfg["lora_alpha"]) == (RANK, 2.0 * RANK)


def test_gemma4_e2b_layout_loads_into_peft_with_no_missing_keys(tmp_path):
    model = _meta_model("gemma4", "Gemma4ForConditionalGeneration")
    tensors, expected = _fake_mlx_tensors(model, "model.language_model.", "language_model.model.")
    src, dst = str(tmp_path / "mlx"), str(tmp_path / "peft")
    _write_mlx_adapter(src, tensors)
    export_peft_adapter(src, dst, base_config={"model_type": "gemma4", "text_config": {"tie_word_embeddings": True}})
    with open(os.path.join(dst, "adapter_config.json")) as f:
        cfg = json.load(f)
    lcfg = peft.LoraConfig(r=cfg["r"], lora_alpha=cfg["lora_alpha"], target_modules=cfg["target_modules"])
    wrapped = peft.get_peft_model(model, lcfg)
    state = safetensors_torch.load_file(os.path.join(dst, "adapter_model.safetensors"))
    wanted = set(peft.get_peft_model_state_dict(wrapped))
    assert set(state) == wanted
    wrapped_modules = {n for n, m in wrapped.named_modules() if hasattr(m, "lora_A") and "default" in m.lora_A}
    assert {n.removeprefix("base_model.model.") for n in wrapped_modules} == set(expected)


def _text_only_case(tmp_path, model_type=None):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    cfg = Qwen3Config(num_hidden_layers=2, hidden_size=64, intermediate_size=128,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=128)
    with torch.device("meta"):
        model = Qwen3ForCausalLM(cfg)
    tensors, expected = _fake_mlx_tensors(model, "model.", "model.")
    src = str(tmp_path / f"mlx_{model_type}")
    _write_mlx_adapter(src, tensors)
    dst = str(tmp_path / f"peft_{model_type}")
    convert_mlx_dir_to_peft(src, dst, model_type=model_type)
    return model, expected, dst


def test_text_only_model_paths_unchanged(tmp_path):
    model, expected, dst = _text_only_case(tmp_path)
    out = safetensors_torch.load_file(os.path.join(dst, "adapter_model.safetensors"))
    assert {k: tuple(v.shape) for k, v in out.items()} == _peft_lora_keys(model, sorted(expected))
    # model_type only renames an mlx-vlm text decoder; a text-only artifact is byte-identical with or without it.
    _, _, dst_typed = _text_only_case(tmp_path, model_type="qwen3")
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        with open(os.path.join(dst, name), "rb") as f1, open(os.path.join(dst_typed, name), "rb") as f2:
            assert f1.read() == f2.read()


@pytest.mark.parametrize("prefix", ["vision_tower.encoder.layers.0.self_attn.q_proj",
                                    "multi_modal_projector.linear_1", "audio_tower.layers.0.q_proj"])
def test_tower_lora_refuses_with_tower_message(tmp_path, prefix):
    tensors = {
        "language_model.model.layers.0.self_attn.q_proj.lora_a": torch.zeros(8, RANK),
        "language_model.model.layers.0.self_attn.q_proj.lora_b": torch.zeros(RANK, 8),
        f"{prefix}.lora_a": torch.zeros(8, RANK),
        f"{prefix}.lora_b": torch.zeros(RANK, 8),
    }
    src = str(tmp_path / "mlx")
    _write_mlx_adapter(src, tensors)
    with pytest.raises(ValueError, match="vision/audio tower or projector") as err:
        convert_mlx_dir_to_peft(src, str(tmp_path / "peft"), model_type="gemma4")
    assert "language_model.model.layers.0" not in str(err.value)
    assert not os.path.exists(tmp_path / "peft")


def test_unmapped_vlm_family_refuses_with_model_type(tmp_path):
    tensors = {
        "language_model.model.layers.0.self_attn.q_proj.lora_a": torch.zeros(8, RANK),
        "language_model.model.layers.0.self_attn.q_proj.lora_b": torch.zeros(RANK, 8),
    }
    src = str(tmp_path / "mlx")
    _write_mlx_adapter(src, tensors)
    for model_type in (None, "some_unmapped_vlm"):
        with pytest.raises(ValueError, match=f"model_type={model_type!r}"):
            convert_mlx_dir_to_peft(src, str(tmp_path / f"peft_{model_type}"), model_type=model_type)


@pytest.mark.parametrize("model_type,head", [("gemma4", "lm_head"), ("llama4", "language_model.lm_head")])
def test_vlm_modules_to_save_follow_transformers_paths(tmp_path, model_type, head):
    tensors = {
        "language_model.model.layers.0.self_attn.q_proj.lora_a": torch.zeros(8, RANK),
        "language_model.model.layers.0.self_attn.q_proj.lora_b": torch.zeros(RANK, 8),
        "language_model.model.embed_tokens.weight": torch.ones(16, 8),
        "language_model.lm_head.weight": torch.ones(16, 8),
    }
    src = str(tmp_path / "mlx")
    _write_mlx_adapter(src, tensors)
    with open(os.path.join(src, "adapter_config.json")) as f:
        cfg = json.load(f)
    cfg["full_state_modules"] = {
        "language_model.model.embed_tokens": "modules_to_save",
        "language_model.lm_head": "modules_to_save",
    }
    with open(os.path.join(src, "adapter_config.json"), "w") as f:
        json.dump(cfg, f)
    dst = str(tmp_path / "peft")
    convert_mlx_dir_to_peft(src, dst, model_type=model_type)
    text = peft_interop._VLM_TEXT_DECODER_PEFT_PREFIX[model_type]
    with open(os.path.join(dst, "adapter_config.json")) as f:
        peft_cfg = json.load(f)
    assert sorted(peft_cfg["modules_to_save"]) == sorted([head, f"{text}embed_tokens"])
    out = safetensors_torch.load_file(os.path.join(dst, "adapter_model.safetensors"))
    assert f"base_model.model.{head}.weight" in out
    assert f"base_model.model.{text}embed_tokens.weight" in out
