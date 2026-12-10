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

"""The CPU NF4 load applies the architecture skip list the GPU loaders use (Qwen4 hyper-connections stay 16-bit),
on its default config and on a caller's BitsAndBytesConfig, whose own llm_int8_skip_modules is kept."""

import json
import os

import pytest
import torch

HYPER = ("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight")


def _arch_skip(model_types):
    # The GPU list's Qwen4 entry; Unsloth passes its full function.
    return list(HYPER) if any(mt.startswith("qwen4") for mt in model_types) else []


class _Captured(Exception):
    pass


def _write(path, model_type):
    os.makedirs(path, exist_ok = True)
    with open(os.path.join(path, "config.json"), "w", encoding = "utf-8") as f:
        json.dump({"model_type": model_type, "text_config": {"model_type": model_type + "_text"}}, f)
    return str(path)


def _captured_config(monkeypatch, path, **load):
    import transformers
    from unsloth_zoo.cpu import loader

    seen = {}

    def capture(name, *args, **kwargs):
        seen.update(kwargs)
        raise _Captured

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", capture)
    monkeypatch.setattr(loader, "cpu_bnb_4bit_supported", lambda: True)
    monkeypatch.setattr(loader, "available_ram", lambda: 0)
    monkeypatch.setattr(loader, "_print", lambda *a, **k: None)
    with pytest.raises(_Captured):
        loader.FastCPUModel.from_pretrained(path, load_in_4bit = True, architecture_skip_modules = _arch_skip, **load)
    assert "architecture_skip_modules" not in seen
    return seen["quantization_config"]


def test_default_nf4_config_gets_the_architecture_skip_list(tmp_path, monkeypatch):
    from unsloth_zoo.peft_utils import SKIP_QUANTIZATION_MODULES

    qc = _captured_config(monkeypatch, _write(tmp_path / "q", "qwen4_exp"))
    assert qc.llm_int8_skip_modules == list(SKIP_QUANTIZATION_MODULES) + list(HYPER)
    qc = _captured_config(monkeypatch, _write(tmp_path / "l", "llama"))
    assert qc.llm_int8_skip_modules == list(SKIP_QUANTIZATION_MODULES)


def test_caller_bnb_config_keeps_its_skip_list_and_gets_the_architecture_one(tmp_path, monkeypatch):
    from transformers import BitsAndBytesConfig
    from unsloth_zoo.peft_utils import SKIP_QUANTIZATION_MODULES

    path = _write(tmp_path / "q", "qwen4_exp")
    user = BitsAndBytesConfig(load_in_4bit = True, bnb_4bit_quant_type = "nf4", llm_int8_skip_modules = ["lm_head", "down_proj"])
    qc = _captured_config(monkeypatch, path, quantization_config = user)
    assert qc.llm_int8_skip_modules == ["lm_head", "down_proj", *HYPER]
    assert user.llm_int8_skip_modules == ["lm_head", "down_proj"], "the caller's object must not be mutated"
    # As a dict, and with no list of its own (transformers' default): Unsloth's list plus the architecture's.
    qc = _captured_config(monkeypatch, path, quantization_config = {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4"})
    assert qc.llm_int8_skip_modules == list(SKIP_QUANTIZATION_MODULES) + list(HYPER)


def _tiny_qwen4(path):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen4ExpForCausalLM"):
        pytest.skip("transformers without Qwen4-Exp")
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.for_model(
        "qwen4_exp_text", vocab_size = 256, hidden_size = 128, num_hidden_layers = 1, num_attention_heads = 4,
        num_key_value_heads = 2, head_dim = 32, linear_key_head_dim = 32, linear_value_head_dim = 32,
        linear_num_key_heads = 2, linear_num_value_heads = 4, moe_intermediate_size = 64,
        shared_expert_intermediate_size = 64, num_experts = 4, num_experts_per_tok = 2, hc_count = 2,
        hc_lowrank = 16, layer_types = ["linear_attention"], max_position_embeddings = 128, indexer_n_heads = 2,
        indexer_kv_heads = 1, indexer_head_dim = 32, indexer_budget = 64, indexer_compress_ratio = 4,
    )
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16).save_pretrained(path)
    tokenizers = pytest.importorskip("tokenizers")
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel({f"t{i}": i for i in range(256)}, unk_token = "t0"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object = tok, unk_token = "t0", pad_token = "t1", eos_token = "t2",
    ).save_pretrained(path)
    return str(path)


def test_real_cpu_nf4_load_keeps_hyper_connections_bf16(tmp_path, monkeypatch):
    from unsloth_zoo.cpu import loader

    if not loader.cpu_bnb_4bit_supported():
        pytest.skip("bitsandbytes 4-bit does not run on this CPU")
    path = _tiny_qwen4(tmp_path / "qwen4")
    monkeypatch.setenv("UNSLOTH_CPU_LOAD_IN_4BIT", "1")
    model, _ = loader.FastCPUModel.from_pretrained(
        path, load_in_4bit = True, dtype = torch.bfloat16, architecture_skip_modules = _arch_skip,
    )
    nf4 = {n for n, m in model.named_modules() if type(m).__name__ == "Linear4bit"}
    dense = {n: m.weight.dtype for n, m in model.named_modules() if type(m) is torch.nn.Linear}
    hyper = [n for n in dense if n.rsplit(".", 1)[-1] in HYPER]
    assert hyper and all(dense[n] == torch.bfloat16 for n in hyper), dense
    assert not any(n.rsplit(".", 1)[-1] in HYPER for n in nf4), nf4
    # Every other projection is still NF4.
    assert {"model.layers.0.linear_attn.in_proj_qkv", "model.layers.0.mlp.shared_expert.down_proj"} <= nf4, nf4
