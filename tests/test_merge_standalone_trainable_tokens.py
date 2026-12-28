# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _merge_e2e_helpers import read_safetensors_dir, run_merge, set_offline_cpu_env  # noqa: E402

ROWS = [10, 11]


def _base(tmp_path, tie):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
                         num_attention_heads = 4, num_key_value_heads = 2, tie_word_embeddings = tie)
    base_dir = str(tmp_path / "base")
    LlamaForCausalLM(config).save_pretrained(base_dir)
    return base_dir


@pytest.mark.parametrize("targets", [["lm_head"], ["embed_tokens"], ["embed_tokens", "lm_head"]])
@pytest.mark.parametrize("active", [True, False])
@pytest.mark.parametrize("tie", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_standalone_trainable_tokens_merge_writes_the_trained_rows(tmp_path, targets, active, tie, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip(reason = "cuda parametrization needs a CUDA device; the cpu cases cover the same merge path")
    peft = pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM
    set_offline_cpu_env()
    base_dir = _base(tmp_path, tie = tie)
    model = AutoModelForCausalLM.from_pretrained(base_dir, dtype = torch.float32).to(device)
    model = peft.get_peft_model(model, peft.TrainableTokensConfig(target_modules = targets, token_indices = ROWS))
    with torch.no_grad():
        for module in model.modules():
            delta = getattr(module, "trainable_tokens_delta", None)
            if delta is not None and "default" in delta:
                delta["default"].fill_(0.5)
    if not active:
        # Disabled adapters are not merged.
        model.base_model.disable_adapter_layers()
    out = str(tmp_path / "merged")
    run_merge(model, base_dir, out, save_dtype = torch.float32)
    saved = read_safetensors_dir(out)
    base = read_safetensors_dir(base_dir)
    for target in targets:
        # A tied checkpoint stores the one table as embed_tokens.
        key = "lm_head.weight" if target == "lm_head" and not tie else "model.embed_tokens.weight"
        want = torch.full_like(base[key][ROWS], 0.5) if active else base[key][ROWS]
        torch.testing.assert_close(saved[key][ROWS], want)
        torch.testing.assert_close(saved[key][:10], base[key][:10])


@pytest.mark.parametrize("tie", [True, False])
@pytest.mark.parametrize("state", ["active", "disabled", "second"])
def test_lora_with_trained_tokens_merges_each_table_once(tmp_path, tie, state):
    # PEFT's get_merged_weights copies the whole vocabulary table, so each extra call costs that much memory.
    peft = pytest.importorskip("peft")
    from peft.tuners.trainable_tokens.layer import TrainableTokensLayer
    from transformers import AutoModelForCausalLM
    set_offline_cpu_env()
    base_dir = _base(tmp_path, tie = tie)
    model = AutoModelForCausalLM.from_pretrained(base_dir, dtype = torch.float32)
    indices = ROWS if tie else {"embed_tokens": ROWS, "lm_head": ROWS}
    config = lambda: peft.LoraConfig(r = 4, target_modules = ["q_proj"], trainable_token_indices = indices)
    model = peft.get_peft_model(model, config())
    model.add_adapter("second", config())
    fills = {"default": 0.5, "second": 0.25}
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, TrainableTokensLayer):
                for name, value in fills.items(): module.trainable_tokens_delta[name].fill_(value)
    if state == "second": model.set_adapter("second")
    if state == "disabled": model.base_model.disable_adapter_layers()
    calls, original = [], TrainableTokensLayer.get_merged_weights
    def counted(self, active): calls.append(self); return original(self, active)
    out = str(tmp_path / "merged")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(TrainableTokensLayer, "get_merged_weights", counted)
        run_merge(model, base_dir, out, save_dtype = torch.float32)
    saved, base = read_safetensors_dir(out), read_safetensors_dir(base_dir)
    for key in ["model.embed_tokens.weight"] + ([] if tie else ["lm_head.weight"]):
        value = {"active": 0.5, "second": 0.25}.get(state)
        want = base[key].clone()
        if value is not None: want[ROWS] = value
        torch.testing.assert_close(saved[key], want)
    if state != "disabled": assert len(calls) == (1 if tie else 2)
