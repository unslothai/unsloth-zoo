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
"""An embed_tokens LoRA (PEFT's lora_embedding_A / lora_embedding_B) reaches vLLM through save_lora and
load_lora(load_tensors = True). CPU, tiny random Llama, vLLM's LoRARequest stubbed."""
import os
import sys
import types

import pytest
import torch

import unsloth_zoo.vllm_utils as vu

EMBED = "base_model.model.model.embed_tokens"
Q = "base_model.model.model.layers.0.self_attn.q_proj"


def _peft_model(*names):
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size = 64, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 2,
    )
    torch.manual_seed(0)
    lora = lambda: LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "embed_tokens"])
    model = get_peft_model(LlamaForCausalLM(config), lora(), adapter_name = names[0])
    for name in names[1:]:
        model.add_adapter(name, lora())
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.normal_()  # a trained adapter: PEFT zero-inits one factor of each pair
    model.set_adapter(names[0])
    return model


@pytest.fixture
def lora_request(monkeypatch):
    class LoRARequest:
        def __init__(self, name, lora_int_id, lora_tensors = None, lora_config = None, lora_path = None):
            self.lora_tensors, self.lora_config = lora_tensors, lora_config

    for mod, attrs in (("vllm", {}), ("vllm.lora", {}), ("vllm.lora.request", {"LoRARequest": LoRARequest})):
        monkeypatch.setitem(sys.modules, mod, types.SimpleNamespace(__name__ = mod, **attrs))
    monkeypatch.setattr(vu, "LORA_REQUEST_ID", 1, raising = False)
    monkeypatch.setattr(vu, "_check_lora_is_servable", lambda m, keys, src, cfg: None)
    vu._LIVE_LORA_CONFIGS.clear()
    yield
    vu._LIVE_LORA_CONFIGS.clear()


@pytest.mark.parametrize("names", [("default",), ("a1", "other")], ids = ["default", "renamed_two_adapters"])
def test_load_tensors_sends_the_embedding_lora(lora_request, tmp_path, names):
    model = _peft_model(*names)
    request = vu._build_lora_request(model, str(tmp_path), True, 1)
    embed = model.base_model.model.model.embed_tokens
    assert sorted(request.lora_tensors) == [
        f"{EMBED}.lora_embedding_A", f"{EMBED}.lora_embedding_B", f"{Q}.lora_A.weight", f"{Q}.lora_B.weight",
    ]
    assert torch.equal(request.lora_tensors[f"{EMBED}.lora_embedding_A"], embed.lora_embedding_A[names[0]])
    assert torch.equal(request.lora_tensors[f"{EMBED}.lora_embedding_B"], embed.lora_embedding_B[names[0]])
    # A module folded into the base already is left out, embedding included.
    request = vu._build_lora_request(model, str(tmp_path), True, 2, exclude = {EMBED})
    assert sorted(request.lora_tensors) == [f"{Q}.lora_A.weight", f"{Q}.lora_B.weight"]


def test_save_lora_writes_the_embedding_lora(tmp_path):
    from safetensors.torch import load_file
    model = _peft_model("default")
    vu.save_lora(model, str(tmp_path))
    saved = load_file(os.path.join(tmp_path, "adapter_model.safetensors"))
    embed = model.base_model.model.model.embed_tokens
    assert f"{EMBED}.lora_embedding_A" in saved and f"{EMBED}.lora_embedding_B" in saved, sorted(saved)
    assert torch.equal(saved[f"{EMBED}.lora_embedding_A"], embed.lora_embedding_A["default"].to(saved[f"{EMBED}.lora_embedding_A"].dtype))
    assert set(vu._saved_adapter_lora_keys(str(tmp_path))) == set(saved)


def test_an_in_place_embedding_lora_update_is_seen():
    model = _peft_model("default")
    before = vu._live_lora_versions(model)
    with torch.no_grad():
        model.base_model.model.model.embed_tokens.lora_embedding_B["default"].add_(1.0)
    assert vu._live_lora_versions(model) != before


@pytest.mark.parametrize("disabled", [set(), {"embed_tokens", "lm_head"}], ids = ["served", "vllm_skips_embeddings"])
def test_servable_check_refuses_embedding_lora_vllm_skips(monkeypatch, disabled):
    """vLLM >= 0.35 leaves embed_tokens unwrapped unless enable_lora_embedding_modules is set, and only warns."""
    model = _peft_model("default")
    keys = [f"{EMBED}.lora_embedding_A", f"{EMBED}.lora_embedding_B", f"{Q}.lora_A.weight", f"{Q}.lora_B.weight"]
    manager = types.SimpleNamespace(modules = {}, disabled_embedding_modules = disabled)
    monkeypatch.setattr(vu, "_get_vllm_lora_manager", lambda m, runner = None: manager)
    monkeypatch.setattr(vu, "_unmatched_lora_keys", lambda m, k: [])
    monkeypatch.delenv("UNSLOTH_DISABLE_LORA_NAME_CHECK", raising = False)
    if not disabled:
        vu._check_lora_is_servable(model, keys, "the training model", None)
        return
    with pytest.raises(NotImplementedError, match = "enable_lora_embedding_modules"):
        vu._check_lora_is_servable(model, keys, "the training model", None)
    vu._check_lora_is_servable(model, keys[2:], "the training model", None)
    monkeypatch.setenv("UNSLOTH_DISABLE_LORA_NAME_CHECK", "1")
    vu._check_lora_is_servable(model, keys, "the training model", None)
