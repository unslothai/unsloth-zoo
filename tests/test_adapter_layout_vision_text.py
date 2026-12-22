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
"""A LoRA trained on a vision model must work in its text decoder and the other way round: a GPU load trains the full
Qwen3.5, a CPU load (or text_only = True) its text decoder, and their layer names differ by `language_model.`."""

import os
import sys

import pytest

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
    pytest.skip("needs a transformers with Qwen3.5", allow_module_level = True)

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file
from unsloth_zoo.peft_utils import adapter_layout_kwargs, report_unplaced_adapter_tensors

IDS = torch.arange(5, 25)[None]
NAMES = ["q_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
TEXT = dict(
    vocab_size = 99, hidden_size = 32, intermediate_size = 48, num_hidden_layers = 2, num_attention_heads = 4,
    num_key_value_heads = 2, head_dim = 8, layer_types = ["full_attention"] * 2,
    rope_parameters = {
        "rope_type": "default", "rope_theta": 10000, "mrope_section": [2, 1, 1], "mrope_interleaved": True,
    },
)
BOTH_WAYS = pytest.mark.parametrize("trained, loaded", [("full", "text"), ("text", "full")])


@pytest.fixture(scope = "module")
def build():
    config = transformers.Qwen3_5Config(
        text_config = TEXT,
        tie_word_embeddings = False,
        vision_config = dict(depth = 1, hidden_size = 16, intermediate_size = 24, num_heads = 2, out_hidden_size = 32),
    )
    torch.manual_seed(0)
    weights = transformers.Qwen3_5ForConditionalGeneration(config).float().state_dict()

    def build(kind):
        if kind == "full":
            model, own = transformers.Qwen3_5ForConditionalGeneration(config), weights
        else:
            model = transformers.Qwen3_5ForCausalLM(config.text_config)
            own = {k.replace("model.language_model.", "model."): v for k, v in weights.items() if "visual" not in k}
        model.float().load_state_dict(own)
        return model.eval()

    return build


def logits(model):
    with torch.no_grad():
        return model.eval()(input_ids = IDS).logits


def train(model, path, targets = NAMES, **kwargs):
    torch.manual_seed(1)
    config = LoraConfig(
        r = 4, lora_alpha = 8, target_modules = targets, init_lora_weights = False, task_type = "CAUSAL_LM", **kwargs
    )
    peft = get_peft_model(model, config)
    with torch.no_grad():
        for name, param in peft.named_parameters():
            if param.requires_grad and "lora_" not in name:
                param.add_(0.1)  # modules_to_save and token rows learned something too
    want = logits(peft)
    peft.save_pretrained(path)
    return want


def load(base, path):
    with report_unplaced_adapter_tensors():
        return PeftModel.from_pretrained(base, str(path), is_trainable = True, **adapter_layout_kwargs(base, str(path)))


@BOTH_WAYS
@pytest.mark.parametrize("what", ["names", "regex", "with_head", "saved_table", "token_rows"])
def test_adapter_of_the_other_class_keeps_its_effect(build, tmp_path, capsys, trained, loaded, what):
    prefix = r"model\.language_model\." if trained == "full" else r"model\."
    table = "model.language_model.embed_tokens" if trained == "full" else "model.embed_tokens"
    kwargs = {
        "names": {},
        "regex": dict(targets = prefix + r"layers.*\.(q_proj|down_proj)"),
        "with_head": dict(targets = NAMES + ["lm_head"]),  # the head has one name in both classes
        "saved_table": dict(modules_to_save = [table]),
        "token_rows": dict(trainable_token_indices = {table: [6, 7]}),
    }[what]
    want = train(build(trained), tmp_path, **kwargs)
    assert float((want - logits(build(loaded))).abs().max()) > 0.01
    model = load(build(loaded), tmp_path)
    torch.testing.assert_close(logits(model), want, atol = 1e-5, rtol = 0)
    assert not any("visual" in name for name, param in model.named_parameters() if param.requires_grad)
    model.save_pretrained(tmp_path / "again")  # now in the names of the class it is in
    torch.testing.assert_close(logits(load(build(loaded), tmp_path / "again")), want, atol = 1e-5, rtol = 0)
    assert "Warning" not in capsys.readouterr().out


@BOTH_WAYS
def test_rank_and_alpha_patterns_follow_the_layers(build, tmp_path, trained, loaded):
    path = "model.language_model.layers.0.self_attn.q_proj" if trained == "full" else "model.layers.0.self_attn.q_proj"
    want = train(
        build(trained), tmp_path, rank_pattern = {path: 2, "o_proj": 3}, alpha_pattern = {"layers.1.mlp.down_proj": 16}
    )
    torch.testing.assert_close(logits(load(build(loaded), tmp_path)), want, atol = 1e-5, rtol = 0)


@pytest.mark.parametrize("kind", ["full", "text"])
def test_matching_adapter_is_left_alone(build, tmp_path, kind):
    train(build(kind), tmp_path, NAMES + ["lm_head"])
    assert adapter_layout_kwargs(build(kind), str(tmp_path)) == {}


def test_bin_adapter(build, tmp_path):
    want = train(build("full"), tmp_path)
    file = tmp_path / "adapter_model.safetensors"
    torch.save(load_file(file), tmp_path / "adapter_model.bin")
    file.unlink()
    torch.testing.assert_close(logits(load(build("text"), tmp_path)), want, atol = 1e-5, rtol = 0)


def test_tensors_without_a_place_are_reported(build, tmp_path, capsys):
    train(build("full"), tmp_path, NAMES + ["linear_fc1"])  # linear_fc1 is only in the vision tower
    load(build("text"), tmp_path)
    out = capsys.readouterr().out
    assert "saved adapter tensors of its vision or audio part are NOT used" in out and "Warning" not in out


def test_unknown_names_are_reported(build, tmp_path, capsys):
    train(build("text"), tmp_path)
    file = tmp_path / "adapter_model.safetensors"
    save_file({k.replace("layers", "blocks"): v for k, v in load_file(file).items()}, file)
    load(build("text"), tmp_path)
    assert "Warning: 24 saved adapter tensors have no place" in capsys.readouterr().out


@pytest.mark.parametrize("kind", ["full", "text"])
def test_adapter_with_the_names_of_transformers_before_4_52(tmp_path, kind):
    """They were language_model.model.layers and language_model.lm_head, beside vision_tower, in the full model."""
    text = dict(TEXT, layer_types = None, rope_parameters = None)
    config = transformers.LlavaConfig(
        text_config = transformers.LlamaConfig(**{k: v for k, v in text.items() if v is not None}),
        vision_config = transformers.CLIPVisionConfig(
            hidden_size = 16, intermediate_size = 24, num_hidden_layers = 2, num_attention_heads = 2, image_size = 28,
            patch_size = 14,
        ),
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    full = transformers.LlavaForConditionalGeneration(config).float().eval()
    weights = {k: v.clone() for k, v in full.state_dict().items()}
    want = train(full, tmp_path, NAMES + ["lm_head"])
    file = tmp_path / "adapter_model.safetensors"
    old = {}
    for key, value in load_file(file).items():
        key = key.replace("model.model.language_model.", "model.language_model.model.")
        key = key.replace("model.model.vision_tower.", "model.vision_tower.")
        old[key.replace("model.lm_head", "model.language_model.lm_head")] = value
    save_file(old, file)
    if kind == "full":
        base = transformers.LlavaForConditionalGeneration(config).float()
        base.load_state_dict(weights)
    else:
        base = transformers.LlamaForCausalLM(config.text_config).float()
        text = {k.replace("model.language_model.", "model."): v for k, v in weights.items()}
        base.load_state_dict({k: v for k, v in text.items() if "vision" not in k and "projector" not in k})
    model = load(base.eval(), tmp_path)
    torch.testing.assert_close(logits(model), want, atol = 1e-5, rtol = 0)
    if kind == "full":
        lora = {k: v for k, v in model.state_dict().items() if "vision_tower" in k and "lora_B" in k}
        assert lora and all(float(v.abs().max()) > 0 for v in lora.values())


def test_old_qwen2_5_vl_names_keep_the_vision_lora(tmp_path):
    """Before transformers 4.52: model.layers beside visual.blocks, in the full model."""
    text = dict(TEXT, rope_parameters = None, rope_scaling = {"type": "mrope", "mrope_section": [1, 1, 2]})
    config = transformers.Qwen2_5_VLConfig(
        text_config = {k: v for k, v in text.items() if v is not None and k != "head_dim"},
        vision_config = dict(depth = 1, hidden_size = 16, intermediate_size = 24, num_heads = 2, out_hidden_size = 32),
    )
    model = transformers.Qwen2_5_VLForConditionalGeneration(config).float()
    weights = {k: v.clone() for k, v in model.state_dict().items()}
    train(model, tmp_path, NAMES + ["qkv"])
    file = tmp_path / "adapter_model.safetensors"
    saved = load_file(file)
    assert any("visual" in key for key in saved)
    save_file({k.replace("model.language_model.", "model.").replace("model.visual.", "visual."): v
               for k, v in saved.items()}, file)
    base = transformers.Qwen2_5_VLForConditionalGeneration(config).float()
    base.load_state_dict(weights)
    loaded = load(base, tmp_path).state_dict()
    for key, value in saved.items():
        torch.testing.assert_close(loaded[key.replace(".weight", ".default.weight")], value, atol = 0, rtol = 0)


def test_missing_adapter_is_left_to_peft(build, tmp_path):
    assert adapter_layout_kwargs(build("text"), str(tmp_path / "nothing")) == {}


@pytest.mark.parametrize("prefix", ["model.text_model.", "language_model.model."])
def test_other_names_of_the_text_decoder(tmp_path, prefix):
    """SmolVLM and Idefics 3 hold it under model.text_model, Llama 4 under language_model.model."""
    def tree(path):
        root = torch.nn.Module()
        for name in (f"{path}layers.0.q_proj", "model.vision_model.layers.0.q_proj"):
            parent = root
            for part in name.split(".")[:-1]:
                if not hasattr(parent, part):
                    parent.add_module(part, torch.nn.Module())
                parent = getattr(parent, part)
            parent.add_module("q_proj", torch.nn.Linear(4, 4))
        return root

    for saved, loaded in ((prefix, "model."), ("model.", prefix)):
        keys = {f"base_model.model.{saved}layers.0.q_proj.lora_{x}.weight": torch.zeros(1) for x in "AB"}
        save_file(keys, tmp_path / "adapter_model.safetensors")
        LoraConfig(target_modules = ["q_proj"]).save_pretrained(tmp_path)
        config = adapter_layout_kwargs(tree(loaded), str(tmp_path))["config"]
        assert config.target_modules == {f"{loaded}layers.0.q_proj"}
