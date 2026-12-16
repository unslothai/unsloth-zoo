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
import torch


def _tiny_llama():
    from transformers import AutoModelForCausalLM, LlamaConfig
    config = LlamaConfig(vocab_size = 128, hidden_size = 32, intermediate_size = 64, num_attention_heads = 4,
                         num_key_value_heads = 2, num_hidden_layers = 2, max_position_embeddings = 64)
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(config, dtype = torch.float32)


def _lora_a(caller_seed, **kwargs):
    from unsloth_zoo.cpu.loader import FastCPUModel
    model = _tiny_llama()
    torch.manual_seed(caller_seed)
    model = FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"],
                                        use_gradient_checkpointing = False, **kwargs)
    return torch.cat([p.detach().flatten() for n, p in model.named_parameters() if "lora_A" in n])


def _lora_a_explicit(seed):
    return _lora_a(0, random_state = seed)


def _lora_a_keep_seed(**kwargs):
    # Same as _lora_a, but without reseeding, so the caller's torch stream is observed across the call.
    from unsloth_zoo.cpu.loader import FastCPUModel
    model = _tiny_llama_noseed()
    FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"],
                                use_gradient_checkpointing = False, **kwargs)


def _tiny_llama_noseed():
    from transformers import AutoModelForCausalLM, LlamaConfig
    config = LlamaConfig(vocab_size = 128, hidden_size = 32, intermediate_size = 64, num_attention_heads = 4,
                         num_key_value_heads = 2, num_hidden_layers = 2, max_position_embeddings = 64)
    with torch.random.fork_rng():
        torch.manual_seed(0)
        return AutoModelForCausalLM.from_config(config, dtype = torch.float32)


@pytest.mark.parametrize("kwargs", [{}, {"random_state": None}])
def test_omitted_seed_is_reproducible_and_leaves_the_caller_rng_alone(kwargs):
    # An omitted seed draws from 3407 plus a per-process call count, whatever the caller seeded,
    # so a fresh process reproduces the same adapter and the caller's RNG stream is not consumed.
    from unsloth_zoo.lora_init_seed import reset_default_lora_seed_counter
    reset_default_lora_seed_counter()
    first = _lora_a(17, **kwargs)
    reset_default_lora_seed_counter()
    other_caller_seed = _lora_a(73, **kwargs)
    assert torch.equal(first, other_caller_seed)
    assert torch.equal(first, _lora_a_explicit(3407))
    second_call = _lora_a(17, **kwargs)
    assert not torch.equal(first, second_call)
    torch.manual_seed(17)
    expected = torch.rand(4)
    torch.manual_seed(17)
    _lora_a_keep_seed(**kwargs)
    assert torch.equal(torch.rand(4), expected)


@pytest.mark.parametrize("seed", [0, 3407])
def test_explicit_seed_still_fixes_the_adapter(seed):
    assert torch.equal(_lora_a(17, random_state = seed), _lora_a(73, random_state = seed))


@pytest.mark.parametrize("first, second", [(False, True), (True, False)])
def test_wrapped_model_takes_the_explicit_checkpointing_choice(tmp_path, first, second):
    from peft import PeftModel
    from unsloth_zoo.cpu.loader import FastCPUModel
    model = FastCPUModel.get_peft_model(_tiny_llama(), r = 4, target_modules = ["q_proj"], random_state = 0,
                                        use_gradient_checkpointing = first)
    assert isinstance(model, PeftModel)
    assert model.is_gradient_checkpointing == first
    before = {n: p.detach().clone() for n, p in model.named_parameters() if "lora_" in n}
    again = FastCPUModel.get_peft_model(model, use_gradient_checkpointing = second)
    assert again is model
    assert model._unsloth_cpu_gradient_checkpointing == second
    assert model.is_gradient_checkpointing == second
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters() if "lora_" in n)
    FastCPUModel.get_peft_model(model)
    assert model.is_gradient_checkpointing == second
