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

"""CPU from_pretrained(<saved NF4 causal checkpoint>, num_labels = 1): the checkpoint's own bitsandbytes config wins
over the loader's, and its stored llm_int8_skip_modules never names the new `score` head. Before, transformers built
that head as a packed uint8 Linear4bit and failed to initialise it ("normal_kernel_cpu" not implemented for 'Byte').
The GPU route merges its skip list into a pre-quantized checkpoint's config for the same reason."""

import copy
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tiny_qwen3 import tiny_snapshot  # noqa: E402


@pytest.fixture
def nf4_checkpoint(tmp_path_factory, monkeypatch):
    from unsloth_zoo.cpu import runtime
    from unsloth_zoo.cpu.loader import FastCPUModel

    monkeypatch.setenv("UNSLOTH_CPU_LOAD_IN_4BIT", "1")  # keep NF4 even though the tiny model fits in RAM
    runtime.cpu_bnb_4bit_supported.cache_clear()
    if not runtime.cpu_bnb_4bit_supported():
        pytest.skip("bitsandbytes NF4 has no CPU kernel on this machine (cpu_bnb_4bit_supported)")
    model, tokenizer = FastCPUModel.from_pretrained(tiny_snapshot(), load_in_4bit = True, dtype = torch.float32)
    assert _nf4_count(model) > 0, "the causal fixture did not load in NF4"
    path = str(tmp_path_factory.mktemp("ckpt") / "tiny-qwen3-bnb-4bit")
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    # Most pre-quantized checkpoints (older Unsloth uploads, other quantizers) store a skip list that predates task
    # heads: keep only lm_head, as theirs do.
    import json
    with open(os.path.join(path, "config.json"), encoding = "utf-8") as f:
        config = json.load(f)
    assert "score" in config["quantization_config"]["llm_int8_skip_modules"], config["quantization_config"]
    config["quantization_config"]["llm_int8_skip_modules"] = ["lm_head"]
    with open(os.path.join(path, "config.json"), "w", encoding = "utf-8") as f:
        json.dump(config, f)
    return path


def _nf4_count(model):
    import bitsandbytes as bnb
    return sum(isinstance(m, bnb.nn.Linear4bit) for m in model.modules())


def _check_reward_head(model, expected_nf4):
    from unsloth_zoo.cpu.loader import FastCPUModel

    assert type(model).__name__.endswith("ForSequenceClassification"), f"loaded {type(model).__name__}"
    nf4 = _nf4_count(model)
    assert nf4 == expected_nf4, f"{nf4} NF4 layers, the causal checkpoint has {expected_nf4}"
    score = model.score.weight
    assert score.is_floating_point(), f"score head dtype {score.dtype}, expected a dense trainable head"
    model.config.pad_token_id = 0
    model = FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"])
    torch.manual_seed(0)
    ids = torch.randint(1, model.config.vocab_size, (4, 9))
    rewards = model(input_ids = ids, attention_mask = torch.ones_like(ids)).logits
    assert tuple(rewards.shape) == (4, 1), f"reward shape {tuple(rewards.shape)}"
    (-torch.nn.functional.logsigmoid(rewards[:2] - rewards[2:]).mean()).backward()
    grads = {n: float(p.grad.abs().sum()) for n, p in model.named_parameters()
             if "score" in n and p.requires_grad and p.grad is not None}
    assert grads and all(g > 0 for g in grads.values()), f"score head gradients {grads}"


@pytest.mark.parametrize("rename", [False, True], ids = ["bnb-4bit-name", "local-name"])
def test_reward_head_on_a_saved_nf4_causal_checkpoint(nf4_checkpoint, rename, tmp_path):
    from unsloth_zoo.cpu.loader import FastCPUModel

    path = nf4_checkpoint
    if rename:  # no -bnb-4bit suffix: the checkpoint's quant_method says it is pre-quantized
        path = str(tmp_path / "reward-base")
        os.rename(nf4_checkpoint, path)
    causal, _ = FastCPUModel.from_pretrained(path, load_in_4bit = True)
    expected = _nf4_count(causal)
    assert expected > 0 and type(causal).__name__.endswith("ForCausalLM"), (type(causal).__name__, expected)
    del causal
    model, _ = FastCPUModel.from_pretrained(path, load_in_4bit = True, num_labels = 1)
    _check_reward_head(model, expected)


def test_reward_head_with_the_callers_config_left_unchanged(nf4_checkpoint):
    from transformers import AutoConfig
    from unsloth_zoo.cpu.loader import FastCPUModel

    config = AutoConfig.from_pretrained(nf4_checkpoint)
    quant = config.quantization_config
    before = copy.deepcopy(quant if isinstance(quant, dict) else quant.to_dict())
    expected = _nf4_count(FastCPUModel.from_pretrained(nf4_checkpoint, load_in_4bit = True)[0])
    model, _ = FastCPUModel.from_pretrained(nf4_checkpoint, load_in_4bit = True, num_labels = 1, config = config)
    _check_reward_head(model, expected)
    quant = config.quantization_config
    after = quant if isinstance(quant, dict) else quant.to_dict()
    assert after.get("llm_int8_skip_modules") == before.get("llm_int8_skip_modules"), (
        f"caller config skip list changed: {before.get('llm_int8_skip_modules')} -> "
        f"{after.get('llm_int8_skip_modules')}")


def test_reward_head_keeps_config_kwargs(nf4_checkpoint):
    """Config fields passed as kwargs still reach the config the loader builds (beside config= transformers would hand
    them to the model constructor: unexpected keyword argument 'use_cache'), and id2label survives num_labels."""
    from unsloth_zoo.cpu.loader import FastCPUModel

    expected = _nf4_count(FastCPUModel.from_pretrained(nf4_checkpoint, load_in_4bit = True)[0])
    model, _ = FastCPUModel.from_pretrained(
        nf4_checkpoint, load_in_4bit = True, num_labels = 1, id2label = {0: "reward"},
        use_cache = False, attention_dropout = 0.0,
    )
    assert model.config.use_cache is False and model.config.id2label == {0: "reward"}, (
        model.config.use_cache, model.config.id2label)
    _check_reward_head(model, expected)


@pytest.mark.skipif(int(__import__("transformers").__version__.split(".")[0]) >= 5,
                    reason = "transformers 5 rejects a bare rope_scaling kwarg on every load (dense too), base and head alike")
@pytest.mark.parametrize("resolver", [None, lambda config, rope_scaling, max_seq_length: {}], ids = ["none", "empty"])
def test_reward_head_keeps_rope_scaling_kwarg(nf4_checkpoint, resolver):
    """rope_scaling left in kwargs reaches the built config, not the model constructor."""
    from unsloth_zoo.cpu.loader import FastCPUModel

    scaling = {"rope_type": "linear", "factor": 2.0}
    model, _ = FastCPUModel.from_pretrained(nf4_checkpoint, load_in_4bit = True, num_labels = 1,
                                            rope_scaling = scaling, rope_scaling_resolver = resolver)
    assert model.config.rope_scaling == scaling, model.config.rope_scaling
