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


"""A Llava-style checkpoint whose tensor names show nested text weights is loaded once, with the names mapped."""

import pytest
import torch


def _checkpoint(name, path, **save):
    import transformers
    text = dict(model_type = "llama", vocab_size = 128, hidden_size = 32, intermediate_size = 48, num_hidden_layers = 2,
                num_attention_heads = 4, num_key_value_heads = 2, pad_token_id = 0)
    vision = dict(hidden_size = 32, intermediate_size = 48, num_hidden_layers = 1, num_attention_heads = 2,
                  image_size = 28, patch_size = 14)
    if name == "Llava":
        vision["model_type"] = "clip_vision_model"
    config = getattr(transformers, name + "Config")(text_config = text, vision_config = vision, tie_word_embeddings = False)
    torch.manual_seed(0)
    full = getattr(transformers, name + "ForConditionalGeneration")(config).float().eval()
    full.save_pretrained(path, **save)
    return full


def _load(monkeypatch, path):
    import transformers
    from unsloth_zoo.cpu import loader
    auto, loads = transformers.AutoModelForCausalLM, []
    original = auto.from_pretrained.__func__

    def counting(cls, *args, **kwargs):
        loads.append("key_mapping" in kwargs)
        return original(cls, *args, **kwargs)

    monkeypatch.setattr(auto, "from_pretrained", classmethod(counting))
    load = {loader._DTYPE_KWARG: torch.float32, "device_map": "cpu", "token": None, "revision": None,
            "trust_remote_code": False}
    model = loader._causal_lm_from_pretrained(str(path), load, {})
    return model.eval(), loads[1:]  # the first call only finds that the config has no causal LM class


def _same_logits(model, full):
    ids = torch.tensor([[1, 5, 9, 13, 17, 21]])
    with torch.no_grad():
        torch.testing.assert_close(model(input_ids = ids).logits, full(input_ids = ids).logits, rtol = 0, atol = 1e-4)


@pytest.mark.parametrize("save", [{}, {"max_shard_size": "20KB"}], ids = ["one_file", "sharded"])
@pytest.mark.parametrize("name", ["Llava", "Idefics3"])
def test_nested_text_weights_load_once(monkeypatch, tmp_path, name, save):
    full = _checkpoint(name, tmp_path, **save)
    assert (tmp_path / "model.safetensors.index.json").exists() == bool(save)
    model, loads = _load(monkeypatch, tmp_path)
    assert type(model).__name__ == "LlamaForCausalLM"
    assert loads == [True], loads
    _same_logits(model, full)


def test_unreadable_names_keep_the_two_step_load(monkeypatch, tmp_path):
    import safetensors
    full = _checkpoint("Idefics3", tmp_path)
    from unsloth_zoo.cpu import loader

    def broken(*args, **kwargs):
        raise OSError("no header")
    real, helper = safetensors.safe_open, loader._nested_text_names

    def unreadable(*args):
        safetensors.safe_open = broken
        try:
            return helper(*args)
        finally:
            safetensors.safe_open = real
    monkeypatch.setattr(loader, "_nested_text_names", unreadable)
    model, loads = _load(monkeypatch, tmp_path)
    assert loads == [False, True], loads
    _same_logits(model, full)


def test_plain_text_names_are_not_called_nested(tmp_path):
    from safetensors.torch import load_file, save_file
    from unsloth_zoo.cpu.loader import _nested_text_names
    text = _checkpoint("Idefics3", tmp_path).config.get_text_config()
    load = {"token": None, "revision": None}
    assert _nested_text_names(str(tmp_path), text, load, {})
    assert _nested_text_names(str(tmp_path), text, load, {"variant": "fp16"}) is None
    path = tmp_path / "model.safetensors"
    state = load_file(path)
    embed = next(v for k, v in state.items() if k.endswith("text_model.embed_tokens.weight"))
    save_file({**state, "model.embed_tokens.weight": embed.clone()}, path, metadata = {"format": "pt"})
    assert _nested_text_names(str(tmp_path), text, load, {}) is None
