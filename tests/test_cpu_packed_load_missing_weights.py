# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU loads of FP8 / NVFP4 checkpoints that lack weights of the model: they went on with random ones."""
import json
import os

import pytest
import torch

transformers = pytest.importorskip("transformers")
pytest.importorskip("compressed_tensors")
if int(transformers.__version__.split(".")[0]) < 5:
    pytest.skip("transformers 4 reports packed tensors by other names", allow_module_level = True)

from safetensors.torch import load_file, save_file

from unsloth_zoo.cpu import loader

WEIGHTS = dict(num_bits = 8, type = "float", symmetric = True, strategy = "channel", dynamic = False)


def _checkpoint(path, drop = None):
    config = transformers.Qwen3MoeConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 32, moe_intermediate_size = 16, num_experts = 2,
        num_experts_per_tok = 1, num_hidden_layers = 1, num_attention_heads = 2, num_key_value_heads = 2, head_dim = 16,
        tie_word_embeddings = False,
    )
    transformers.Qwen3MoeForCausalLM(config).to(torch.bfloat16).save_pretrained(path)
    file, state = os.path.join(path, "model.safetensors"), {}
    for name, w in load_file(os.path.join(path, "model.safetensors")).items():
        if drop is not None and drop in name:
            continue
        if ".self_attn." in name and name.endswith("_proj.weight"):
            scale = (w.float().abs().amax(1, keepdim = True) / 448).clamp(min = 1e-12)
            state[name[: -len("weight")] + "weight_scale"] = scale.to(torch.bfloat16)
            w = (w.float() / scale).to(torch.float8_e4m3fn)
        state[name] = w.contiguous()
    save_file(state, file, metadata = {"format": "pt"})
    config = json.load(open(os.path.join(path, "config.json")))
    config["quantization_config"] = {
        "quant_method": "compressed-tensors", "format": "float-quantized", "quantization_status": "compressed",
        "config_groups": {"group_0": {"targets": ["re:.*self_attn.*_proj$"], "weights": WEIGHTS,
                                      "format": "float-quantized"}},
        "ignore": ["lm_head"],
    }
    json.dump(config, open(os.path.join(path, "config.json"), "w"))
    return str(path)


def _load(path):
    return loader._load_with_its_weights(transformers.AutoModelForCausalLM, path, dtype = torch.bfloat16)


def test_a_complete_fp8_checkpoint_loads(tmp_path):
    model = _load(_checkpoint(tmp_path))
    assert torch.isfinite(model(input_ids = torch.tensor([[1, 2, 3]])).logits).all()


@pytest.mark.parametrize("drop", ["experts", "layernorm"])
def test_missing_weights_stop_a_packed_load(tmp_path, drop):
    with pytest.raises(ValueError, match = "would be random"):
        _load(_checkpoint(tmp_path, drop))
