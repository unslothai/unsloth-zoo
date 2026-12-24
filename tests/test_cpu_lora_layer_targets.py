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


import pytest

ATTENTION = {"q_proj", "k_proj", "v_proj", "o_proj"}
MLP = {"gate_proj", "up_proj", "down_proj"}


def _qwen3(layers = 3):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    config = Qwen3Config(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = layers,
                         num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8,
                         max_position_embeddings = 32, pad_token_id = 0)
    return Qwen3ForCausalLM(config)


def _lora_modules(peft_model):
    return {name.split(".lora_A")[0].removeprefix("base_model.model.")
            for name, _ in peft_model.named_parameters() if ".lora_A" in name}


def _layer(i, leaves):
    return {f"model.layers.{i}.{'self_attn' if m in ATTENTION else 'mlp'}.{m}" for m in leaves}


@pytest.mark.parametrize("layers", [[1], [0, 2]])
def test_all_linear_with_layers_to_transform(layers):
    from unsloth_zoo.cpu.loader import FastCPUModel
    peft_model = FastCPUModel.get_peft_model(_qwen3(), r = 4, target_modules = "all-linear",
                                             layers_to_transform = layers, use_gradient_checkpointing = False)
    assert _lora_modules(peft_model) == set().union(*(_layer(i, ATTENTION | MLP) for i in layers))


def test_regex_with_layers_to_transform():
    from unsloth_zoo.cpu.loader import FastCPUModel
    peft_model = FastCPUModel.get_peft_model(_qwen3(), r = 4, target_modules = r".*\.(q_proj|v_proj)",
                                             layers_to_transform = [0], use_gradient_checkpointing = False)
    assert _lora_modules(peft_model) == _layer(0, {"q_proj", "v_proj"})


def test_scalar_layer_zero_with_layers_pattern():
    from unsloth_zoo.cpu.loader import FastCPUModel
    peft_model = FastCPUModel.get_peft_model(_qwen3(), r = 4, target_modules = "all-linear", layers_to_transform = 0,
                                             layers_pattern = "layers", use_gradient_checkpointing = False)
    assert _lora_modules(peft_model) == _layer(0, ATTENTION | MLP)


@pytest.mark.parametrize("pattern", ["(layers)", "blocks|layers", "(?P<n>layers)"])
def test_grouped_or_alternated_layers_pattern_with_string_targets(pattern):
    from unsloth_zoo.cpu.loader import FastCPUModel
    peft_model = FastCPUModel.get_peft_model(_qwen3(), r = 4, target_modules = "all-linear", layers_to_transform = [1],
                                             layers_pattern = pattern, use_gradient_checkpointing = False)
    assert _lora_modules(peft_model) == _layer(1, ATTENTION | MLP)


def test_string_targets_without_layers_are_unchanged():
    from unsloth_zoo.cpu.loader import FastCPUModel
    peft_model = FastCPUModel.get_peft_model(_qwen3(), r = 4, target_modules = "all-linear",
                                             use_gradient_checkpointing = False)
    assert _lora_modules(peft_model) == set().union(*(_layer(i, ATTENTION | MLP) for i in range(3)))


def test_layers_outside_the_model_are_an_error():
    from unsloth_zoo.cpu.loader import FastCPUModel
    with pytest.raises(ValueError):
        FastCPUModel.get_peft_model(_qwen3(), r = 4, target_modules = "all-linear", layers_to_transform = [7],
                                    use_gradient_checkpointing = False)


@pytest.mark.parametrize("n, layers", [(1, [2]), (2, [1, 2]), (0, [2]), (9, [0, 1, 2])])
def test_finetune_last_n_layers_selects_the_last_layers_as_on_gpu(n, layers):
    from unsloth_zoo.cpu.loader import FastCPUModel
    peft_model = FastCPUModel.get_peft_model(_qwen3(), r = 4, target_modules = sorted(ATTENTION | MLP),
                                             finetune_last_n_layers = n, use_gradient_checkpointing = False)
    assert _lora_modules(peft_model) == set().union(*(_layer(i, ATTENTION | MLP) for i in layers))


def test_layers_to_transform_wins_over_finetune_last_n_layers():
    from unsloth_zoo.cpu.loader import FastCPUModel
    peft_model = FastCPUModel.get_peft_model(_qwen3(), r = 4, target_modules = "all-linear", layers_to_transform = [0],
                                             finetune_last_n_layers = 1, use_gradient_checkpointing = False)
    assert _lora_modules(peft_model) == _layer(0, ATTENTION | MLP)


def _with_numbered_experts(model):
    import torch
    for layer in model.model.layers:
        layer.mlp.experts = torch.nn.ModuleList(
            torch.nn.ModuleDict({"up_proj": torch.nn.Linear(32, 32)}) for _ in range(3))
    return model


@pytest.mark.parametrize("request_, layers", [
    ({"layers_to_transform": [1]}, [1]),
    ({"layers_to_transform": 0}, [0]),
    ({"layers_to_transform": []}, [0, 1, 2]),
    ({"finetune_last_n_layers": 2}, [1, 2]),
])
def test_layer_filter_is_not_read_as_the_expert_index(request_, layers):
    """transformers 4 has one module per expert, and PEFT < 0.20 trained expert 1 of every layer instead of layer 1."""
    from unsloth_zoo.cpu.loader import FastCPUModel
    peft_model = FastCPUModel.get_peft_model(_with_numbered_experts(_qwen3()), r = 4,
                                             target_modules = ["q_proj", "up_proj"],
                                             use_gradient_checkpointing = False, **request_)
    assert _lora_modules(peft_model) == set().union(*(
        _layer(i, {"q_proj", "up_proj"}) | {f"model.layers.{i}.mlp.experts.{e}.up_proj" for e in range(3)}
        for i in layers))
