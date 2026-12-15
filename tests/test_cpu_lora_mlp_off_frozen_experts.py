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

"""finetune_mlp_modules = False keeps the stacked MoE expert weights frozen on CPU, as on GPU.

Failing before: PEFT turned the bare MLP names left in target_modules (gate_proj / w1 / ...) into LoRA on the
stacked expert weights, so an attention-only run trained the experts too."""

import pytest
import torch

ALL = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _common(layers):
    return dict(vocab_size = 128, hidden_size = 32, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8,
                num_hidden_layers = layers, max_position_embeddings = 64, tie_word_embeddings = False)


_GDN = dict(linear_conv_kernel_dim = 4, linear_key_head_dim = 8, linear_value_head_dim = 8,
            linear_num_key_heads = 2, linear_num_value_heads = 4,
            layer_types = ["linear_attention"] * 3 + ["full_attention"])


def _model(arch):
    import transformers
    from transformers import AutoModelForCausalLM
    if arch == "qwen3_5":
        if not hasattr(transformers, "Qwen3_5TextConfig"):
            pytest.skip(reason = "this transformers has no Qwen3.5")
        config = transformers.Qwen3_5TextConfig(**_common(4), **_GDN, intermediate_size = 64)
    elif arch == "qwen3_next":
        if not hasattr(transformers, "Qwen3NextConfig"):
            pytest.skip(reason = "this transformers has no Qwen3-Next")
        config = transformers.Qwen3NextConfig(**_common(4), **_GDN, intermediate_size = 64, moe_intermediate_size = 16,
                                              shared_expert_intermediate_size = 16, num_experts = 4,
                                              num_experts_per_tok = 2)
    elif arch == "qwen3_moe":
        config = transformers.Qwen3MoeConfig(**_common(2), intermediate_size = 64, moe_intermediate_size = 16,
                                             num_experts = 4, num_experts_per_tok = 2)
    else:
        config = transformers.MixtralConfig(**_common(2), intermediate_size = 16, num_local_experts = 4,
                                            num_experts_per_tok = 2)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config, dtype = torch.float32)
    if arch in ("qwen3_next", "qwen3_moe", "mixtral") and \
            not any(p.dim() == 3 for n, p in model.named_parameters() if "experts" in n):
        pytest.skip(reason = "transformers keeps per-expert Linears here, which PEFT reaches by module name")
    return model


def _peft(model, **kwargs):
    from unsloth_zoo.cpu.loader import FastCPUModel
    return FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 8, use_gradient_checkpointing = False, **kwargs)


def _lora_linears(model):
    return sorted(name.replace("base_model.model.", "", 1) for name, module in model.named_modules()
                  if isinstance(module, torch.nn.Module) and hasattr(module, "lora_A") and len(module.lora_A)
                  and isinstance(getattr(module, "base_layer", None), torch.nn.Linear))


def _expert_wrappers(model):
    from peft.tuners.lora.layer import ParamWrapper
    return sorted(name for name, module in model.named_modules() if isinstance(module, ParamWrapper))


@pytest.mark.parametrize("arch, targets", [
    ("qwen3_moe", ALL),
    ("mixtral", ["q_proj", "k_proj", "v_proj", "o_proj", "w1", "w2", "w3"]),
    ("qwen3_next", ALL),
])
def test_mlp_off_keeps_stacked_experts_frozen(arch, targets):
    requested = list(targets)
    model = _peft(_model(arch), target_modules = requested, finetune_mlp_modules = False)
    assert requested == list(targets)  # the caller's list is not edited
    assert _expert_wrappers(model) == []
    assert _lora_linears(model)
    assert all(".self_attn." in name for name in _lora_linears(model))
    model(input_ids = torch.randint(0, 128, (1, 8)), labels = torch.randint(0, 128, (1, 8))).loss.backward()
    assert not [n for n, p in model.named_parameters() if p.requires_grad and ".experts" in n]


@pytest.mark.parametrize("arch, targets", [
    ("qwen3_moe", ALL),
    ("mixtral", ["q_proj", "k_proj", "v_proj", "o_proj", "w1", "w2", "w3"]),
])
def test_mlp_on_still_trains_stacked_experts(arch, targets):
    assert len(_expert_wrappers(_peft(_model(arch), target_modules = list(targets)))) > 0


def test_mlp_off_keeps_a_dotted_mlp_pin():
    import transformers
    from transformers import AutoModelForCausalLM
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(transformers.LlamaConfig(**_common(2), intermediate_size = 64))
    model = _peft(model, target_modules = ["q_proj", "model.layers.0.mlp.down_proj"], finetune_mlp_modules = False)
    assert _lora_linears(model) == ["model.layers.0.mlp.down_proj", "model.layers.0.self_attn.q_proj",
                                    "model.layers.1.self_attn.q_proj"]


def test_qwen3_next_mlp_off_default_targets_keep_experts_frozen():
    model = _peft(_model("qwen3_next"), finetune_mlp_modules = False)
    assert _expert_wrappers(model) == []
    assert not [n for n, p in model.named_parameters() if p.requires_grad and ".experts" in n]


def test_mlp_off_error_names_the_requested_targets():
    with pytest.raises(RuntimeError, match = r"target_modules = \['gate_proj', 'up_proj', 'down_proj'\]"):
        _peft(_model("qwen3_moe"), target_modules = ["gate_proj", "up_proj", "down_proj"], finetune_mlp_modules = False)


@pytest.mark.parametrize("kwargs", [dict(layers_to_transform = [1]), dict(exclude_modules = ["k_proj"])])
def test_mlp_off_with_layer_filter_or_exclude(kwargs):
    model = _peft(_model("qwen3_moe"), target_modules = ["q_proj", "k_proj", "gate_proj", "down_proj"],
                  finetune_mlp_modules = False, **kwargs)
    assert _expert_wrappers(model) == []
    assert _lora_linears(model) and all(".self_attn." in name for name in _lora_linears(model))
