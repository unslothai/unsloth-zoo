# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""A merged config.json saved by transformers 5 spells RoPE only as `rope_parameters`, which transformers 4 ignores:
it then runs the model with rope_theta = 10000 and no scaling. The merge writes the released keys as well."""

from __future__ import annotations

import json

import pytest

from unsloth_zoo.saving_utils import add_transformers_4_config_keys

_LLAMA3 = {
    "rope_type": "llama3",
    "factor": 32.0,
    "low_freq_factor": 1.0,
    "high_freq_factor": 4.0,
    "original_max_position_embeddings": 8192,
}
_MROPE = {"rope_type": "default", "mrope_interleaved": True, "mrope_section": [24, 20, 20]}


def _add(tmp_path, config):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding = "utf-8")
    changed = add_transformers_4_config_keys(path)
    got = json.loads(path.read_text(encoding = "utf-8"))
    # Only adds: what transformers 5 reads stays.
    def subset(old, new):
        for key, value in old.items():
            if isinstance(value, dict) and "model_type" in value: subset(value, new[key])
            else: assert new[key] == value, key
    subset(config, got)
    return changed, got


@pytest.mark.parametrize("rope, want", [
    ({"rope_type": "default", "rope_theta": 1e6}, {"rope_theta": 1e6}),
    ({"rope_theta": 5e5, **_LLAMA3}, {"rope_theta": 5e5, "rope_scaling": _LLAMA3}),
    ({"rope_theta": 5e6, **_MROPE}, {"rope_theta": 5e6, "rope_scaling": _MROPE}),
    (
        {"rope_type": "default", "rope_theta": 1e4, "partial_rotary_factor": 0.5},
        {"rope_theta": 1e4, "partial_rotary_factor": 0.5},
    ),
])
def test_rope_keys(tmp_path, rope, want):
    changed, got = _add(tmp_path, {"model_type": "llama", "rope_parameters": rope})
    assert changed
    assert {k: v for k, v in got.items() if k not in ("model_type", "rope_parameters")} == want
    # Nested, as in a vision model.
    _, got = _add(tmp_path, {"model_type": "qwen3_vl", "text_config": {"model_type": "qwen3_vl_text", "rope_parameters": rope}})
    assert {k: got["text_config"][k] for k in want} == want
    assert "rope_theta" not in got


def test_gemma3_layer_types(tmp_path):
    rope = {
        "full_attention": {"rope_type": "linear", "factor": 8.0, "rope_theta": 1e6},
        "sliding_attention": {"rope_type": "default", "rope_theta": 1e4},
    }
    _, got = _add(tmp_path, {"model_type": "gemma3_text", "rope_parameters": rope})
    assert got["rope_theta"] == 1e6 and got["rope_local_base_freq"] == 1e4
    assert got["rope_scaling"] == {"rope_type": "linear", "factor": 8.0}


def test_phi3_longrope_has_the_three_keys_transformers_4_accepts(tmp_path):
    rope = {
        "rope_type": "longrope", "rope_theta": 1e4, "partial_rotary_factor": 0.75,
        "short_factor": [1.0, 1.1], "long_factor": [1.0, 1.4], "original_max_position_embeddings": 4096,
    }
    _, got = _add(tmp_path, {"model_type": "phi3", "rope_parameters": rope})
    assert got["rope_scaling"] == {"type": "longrope", "short_factor": [1.0, 1.1], "long_factor": [1.0, 1.4]}
    assert got["partial_rotary_factor"] == 0.75


def test_qwen3_moe_expert_count(tmp_path):
    _, got = _add(tmp_path, {"model_type": "qwen3_moe", "num_local_experts": 4})
    assert got["num_experts"] == 4
    changed, got = _add(tmp_path, {"model_type": "mixtral", "num_local_experts": 8})
    assert not changed and "num_experts" not in got


_YARN = {"rope_type": "yarn", "factor": 8.0, "original_max_position_embeddings": 8192}


@pytest.mark.parametrize("rope", [
    {"full_attention": {"rope_theta": 5e5, **_YARN}, "sliding_attention": {"rope_type": "default", "rope_theta": 5e5}},
    {"rope_theta": 5e5, **_YARN},
])
def test_olmo3(tmp_path, rope):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"model_type": "olmo3", "rope_parameters": rope}), encoding = "utf-8")
    assert add_transformers_4_config_keys(path)
    got = json.loads(path.read_text(encoding = "utf-8"))
    assert got["rope_theta"] == 5e5 and got["rope_scaling"] == _YARN
    # transformers 5.15 raises KeyError on flat rope_parameters beside rope_scaling.
    assert got.get("rope_parameters") == (rope if "full_attention" in rope else None)


def test_renamed_rope_keys(tmp_path):
    rope = {"full_attention": {"rope_theta": 1.7e5}, "sliding_attention": {"rope_theta": 1.6e5}}
    _, got = _add(tmp_path, {"model_type": "modernbert", "rope_parameters": rope})
    assert got["global_rope_theta"] == 1.7e5 and got["local_rope_theta"] == 1.6e5
    _, got = _add(tmp_path, {"model_type": "gpt_neox", "rope_parameters": {"rope_theta": 5e4, "partial_rotary_factor": 1.0}})
    assert got["rotary_emb_base"] == 5e4 and got["rotary_pct"] == 1.0


def test_phi3_scaling_transformers_4_rejects_is_not_written(tmp_path):
    rope = {"rope_type": "linear", "factor": 2.0, "rope_theta": 1e4}
    _, got = _add(tmp_path, {"model_type": "phi3", "rope_parameters": rope})
    assert got["rope_theta"] == 1e4 and "rope_scaling" not in got


def test_deeply_nested(tmp_path):
    text = {"model_type": "qwen3_omni_moe_text", "num_local_experts": 4, "rope_parameters": {"rope_theta": 1e6, **_MROPE}}
    _, got = _add(tmp_path, {"model_type": "a", "thinker_config": {"model_type": "b", "text_config": text}})
    got = got["thinker_config"]["text_config"]
    assert got["rope_theta"] == 1e6 and got["rope_scaling"] == _MROPE and got["num_experts"] == 4


@pytest.mark.parametrize("config", [
    {"model_type": "llama", "rope_theta": 5e5, "rope_scaling": None},  # saved by transformers 4
    {"model_type": "gpt2"},
    {"model_type": "qwen3_vl_vision", "rope_parameters": {"rope_type": "axial", "rope_theta": 1e4}},
    {"model_type": "x", "rope_parameters": {"full_attention": {"rope_theta": 1e6}}},
])
def test_other_configs_are_left_alone(tmp_path, config):
    changed, got = _add(tmp_path, config)
    assert not changed and got == config


def test_missing_or_broken_config(tmp_path):
    assert not add_transformers_4_config_keys(tmp_path / "config.json")
    (tmp_path / "config.json").write_text("{", encoding = "utf-8")
    assert not add_transformers_4_config_keys(tmp_path / "config.json")


def test_a_merge_writes_them(tmp_path):
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    torch = pytest.importorskip("torch")
    from unsloth_zoo.saving_utils import merge_and_overwrite_lora

    config = transformers.LlamaConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
        num_attention_heads = 4, num_key_value_heads = 2, rope_theta = 500000.0,
    )
    base = tmp_path / "base"
    transformers.LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(base)
    model = transformers.AutoModelForCausalLM.from_pretrained(base, dtype = torch.bfloat16)
    model = peft.get_peft_model(model, peft.LoraConfig(r = 2, target_modules = ["q_proj"]))
    out = tmp_path / "out"
    merge_and_overwrite_lora(lambda name, *args, **kwargs: name, model = model, save_directory = str(out))
    assert json.loads((out / "config.json").read_text())["rope_theta"] == 500000.0
