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

"""LFM2 / LFM2-MoE ShortConv projections (layers.N.conv.in_proj / out_proj) are LoRA targets, and requested
target_modules that select nothing are reported instead of silently dropped."""
import logging
import re
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from unsloth_zoo.peft_utils import get_peft_regex

transformers = pytest.importorskip("transformers")
Lfm2Config = getattr(transformers, "Lfm2Config", None)
Lfm2MoeConfig = getattr(transformers, "Lfm2MoeConfig", None)

NOTEBOOK_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"]
LAYER_TYPES = ["conv", "full_attention", "conv", "full_attention"]
CONV_LAYERS = (0, 2)
ATTN_LAYERS = (1, 3)


def _common():
    return dict(
        vocab_size = 128, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 4,
        num_attention_heads = 4, num_key_value_heads = 2, layer_types = LAYER_TYPES,
        max_position_embeddings = 64,
    )


def _lfm2():
    if Lfm2Config is None:
        pytest.skip(reason = "transformers < 4.54 has no LFM2")
    torch.manual_seed(0)
    return transformers.Lfm2ForCausalLM(Lfm2Config(**_common()))


def _lfm2_moe():
    if Lfm2MoeConfig is None:
        pytest.skip(reason = "transformers < 5 has no LFM2-MoE")
    torch.manual_seed(0)
    config = Lfm2MoeConfig(
        **_common(), moe_intermediate_size = 16, num_experts = 4, num_experts_per_tok = 2, num_dense_layers = 1,
    )
    return transformers.Lfm2MoeForCausalLM(config)


BUILDERS = pytest.mark.parametrize("build", [_lfm2, _lfm2_moe], ids = ["lfm2", "lfm2_moe"])


def _linears(model):
    return [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]


def _matched(model, regex):
    return {n for n in _linears(model) if re.fullmatch(regex, n, flags = re.DOTALL)}


def _shortconv(layer, leaf):
    return f"model.layers.{layer}.conv.{leaf}"


@BUILDERS
def test_listed_in_proj_and_out_proj_reach_shortconv(build):
    model = build()
    matched = _matched(model, get_peft_regex(model, target_modules = list(NOTEBOOK_TARGETS)))
    for layer in CONV_LAYERS:
        assert _shortconv(layer, "in_proj") in matched
        assert _shortconv(layer, "out_proj") in matched
    for layer in ATTN_LAYERS:
        # out_proj also names the attention output projection: both get LoRA.
        assert f"model.layers.{layer}.self_attn.out_proj" in matched
        assert f"model.layers.{layer}.self_attn.q_proj" in matched
    assert "lm_head" not in matched


@BUILDERS
def test_auto_targets_include_shortconv(build):
    model = build()
    matched = _matched(model, get_peft_regex(model))
    for layer in CONV_LAYERS:
        assert _shortconv(layer, "in_proj") in matched
        assert _shortconv(layer, "out_proj") in matched
    assert "lm_head" not in matched


@BUILDERS
def test_shortconv_follows_attention_and_language_flags(build):
    model = build()
    regex = get_peft_regex(
        model, finetune_attention_modules = False, target_modules = ["in_proj", "out_proj", "w1"],
    )
    matched = _matched(model, regex)
    assert not any(".conv." in n or ".self_attn." in n for n in matched)
    assert "model.layers.0.feed_forward.w1" in matched


@BUILDERS
def test_peft_puts_lora_on_shortconv(build):
    peft = pytest.importorskip("peft")
    model = build()
    regex = get_peft_regex(model, target_modules = list(NOTEBOOK_TARGETS))
    model = peft.get_peft_model(model, peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = regex))
    lora = {n.split("model.layers.", 1)[-1] for n, _ in model.named_modules() if n.endswith(".lora_A.default")}
    for layer in CONV_LAYERS:
        assert f"{layer}.conv.in_proj.lora_A.default" in lora
        assert f"{layer}.conv.out_proj.lora_A.default" in lora
    if build is _lfm2_moe:
        return  # the MoE forward is slow on CPU; the dense model covers the gradient check
    ids = torch.randint(0, 128, (1, 8))
    loss = model(input_ids = ids, labels = ids).loss
    loss.backward()
    grad = model.base_model.model.model.layers[0].conv.in_proj.lora_B.default.weight.grad
    assert grad is not None and torch.isfinite(grad).all()


def test_bogus_target_warns_and_valid_ones_stay(caplog):
    model = _lfm2()
    with caplog.at_level(logging.WARNING, logger = "unsloth_zoo.log"):
        regex = get_peft_regex(model, target_modules = ["q_proj", "in_proj", "not_a_layer"])
    text = caplog.text
    assert "not_a_layer" in text and "lfm2" in text
    assert "in_proj" not in text  # matched on the fix, so not reported
    matched = _matched(model, regex)
    assert _shortconv(0, "in_proj") in matched and "model.layers.1.self_attn.q_proj" in matched


def test_filtered_out_target_warns(caplog):
    model = _lfm2()
    with caplog.at_level(logging.WARNING, logger = "unsloth_zoo.log"):
        get_peft_regex(model, finetune_mlp_modules = False, target_modules = ["q_proj", "w1"])
    assert "['w1']" in caplog.text and "finetune_" in caplog.text


def test_all_unmatched_still_raises():
    model = _lfm2()
    with pytest.raises(RuntimeError, match = "No layers to finetune"):
        get_peft_regex(model, target_modules = ["not_a_layer"])


def test_no_warning_when_everything_matches(caplog):
    model = _lfm2()
    with caplog.at_level(logging.WARNING, logger = "unsloth_zoo.log"):
        get_peft_regex(model, target_modules = list(NOTEBOOK_TARGETS))
    assert "target_modules" not in caplog.text


def test_fused_expert_names_do_not_warn(caplog):
    model = _lfm2_moe()
    # gate_proj / up_proj are mapped onto fused expert parameters by the caller, not Linear modules.
    with caplog.at_level(logging.WARNING, logger = "unsloth_zoo.log"):
        get_peft_regex(model, target_modules = ["q_proj", "gate_proj", "up_proj", "down_proj"])
    assert "target_modules" not in caplog.text


class _ConvBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.in_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)


class _Layer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = _ConvBlock(dim)
        self.self_attn = nn.Module()
        self.self_attn.out_proj = nn.Linear(dim, dim)


class _Fake(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(_Layer(8) for _ in range(2))
        self.config = config


def test_other_architectures_unchanged():
    # Same module layout, not an LFM2 model type: the conv block stays out exactly as before.
    model = _Fake(SimpleNamespace(model_type = "llama", _name_or_path = "test/not-lfm2"))
    matched = _matched(model, get_peft_regex(model, target_modules = ["out_proj"]))
    assert matched == {"model.layers.0.self_attn.out_proj", "model.layers.1.self_attn.out_proj"}


def test_nested_lfm2_text_config():
    # LFM2-VL keeps model_type lfm2 on its text_config.
    config = SimpleNamespace(
        model_type = "lfm2_vl", _name_or_path = "test/lfm2-vl",
        text_config = SimpleNamespace(model_type = "lfm2"),
    )
    model = _Fake(config)
    matched = _matched(model, get_peft_regex(model, target_modules = ["in_proj", "out_proj"]))
    assert "model.layers.0.conv.in_proj" in matched and "model.layers.1.conv.out_proj" in matched


class _NativeMoeLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(dim, dim)
        self.mlp = nn.Module()
        self.mlp.experts = nn.ModuleList(nn.Module() for _ in range(2))
        for expert in self.mlp.experts:
            expert.w1 = nn.Linear(dim, dim)


def test_native_expert_linears_do_not_warn(caplog):
    # Per-expert Linears are skipped by the regex and widened by the caller (Mixtral, Qwen3-MoE on transformers 4.x).
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList(_NativeMoeLayer(8) for _ in range(2))
    model.config = SimpleNamespace(model_type = "mixtral", _name_or_path = "test/moe")
    with caplog.at_level(logging.WARNING, logger = "unsloth_zoo.log"):
        get_peft_regex(model, target_modules = ["q_proj", "w1"])
    assert "target_modules" not in caplog.text
