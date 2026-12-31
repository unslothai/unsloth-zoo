# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""LFM3-Omni's vision tower is an LFM2 stack: its ShortConv layers follow the vision flag, not the language flag."""

import re

import pytest
import torch

from unsloth_zoo.peft_utils import get_peft_regex

CONV = {f"layers.0.conv.{leaf}" for leaf in ("in_proj", "out_proj")}


def _model():
    from transformers import Lfm2Config, Lfm2Model
    make = lambda: Lfm2Config(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2,
                              num_attention_heads = 4, num_key_value_heads = 2,
                              layer_types = ["conv", "full_attention"])
    model = torch.nn.Module()
    model.config = make()
    model.config.vision_config = make()
    model.model = torch.nn.Module()
    model.model.vision_tower = Lfm2Model(make())
    model.model.language_model = Lfm2Model(make())
    return model


def _saved(tmp_path, **flags):
    """Layers with a tensor in the saved adapter, by part."""
    from peft import LoraConfig, get_peft_model
    from safetensors import safe_open
    model = _model()
    get_peft_model(model, LoraConfig(r = 4, target_modules = get_peft_regex(model, **flags))).save_pretrained(tmp_path)
    with safe_open(tmp_path / "adapter_model.safetensors", "pt") as f:
        names = {key.split(".lora_")[0].removeprefix("base_model.model.model.") for key in f.keys()}
    parts = {}
    for name in names:
        part, _, layer = name.partition(".")
        parts.setdefault(part, set()).add(layer)
    return parts


def test_saved_adapter_leaves_out_the_part_that_is_off(tmp_path):
    everything = _saved(tmp_path / "all")
    assert set(everything) == {"vision_tower", "language_model"}
    assert CONV < everything["vision_tower"] and CONV < everything["language_model"]
    for flag, part in (("finetune_vision_layers", "vision_tower"), ("finetune_language_layers", "language_model")):
        rest = {k: v for k, v in everything.items() if k != part}
        assert _saved(tmp_path / part, **{flag: False}) == rest


def _shortconvs(**flags):
    model = _model()
    regex = get_peft_regex(model, **flags)
    return {name for name, _ in model.named_modules() if ".conv." in name and re.fullmatch(regex, name)}


@pytest.mark.parametrize("off, kept", [
    ("finetune_vision_layers", "language_model"), ("finetune_language_layers", "vision_tower"),
])
def test_named_shortconv_targets_follow_their_part(off, kept):
    assert _shortconvs(target_modules = ["in_proj", "out_proj"], **{off: False}) == {f"model.{kept}.{x}" for x in CONV}


def test_attention_off_leaves_out_every_shortconv():
    assert _shortconvs(finetune_attention_modules = False) == set()
