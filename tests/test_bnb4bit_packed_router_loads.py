# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""transformers 4 packed the router of a mixture-of-experts model with the other Linear layers; on 5 it is a plain weight."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("bitsandbytes", reason = "requires bitsandbytes")
_core_model_loading = pytest.importorskip(
    "transformers.core_model_loading",
    reason = "requires transformers v5 core_model_loading",
)
if not hasattr(_core_model_loading.WeightConverter, "target_patterns"):
    pytest.skip("transformers.core_model_loading is a transformers<5 compat stub", allow_module_level = True)

import bitsandbytes as bnb
from safetensors.torch import load_file, save_file
from transformers import BitsAndBytesConfig, Qwen3MoeConfig, Qwen3MoeForCausalLM

from unsloth_zoo.temporary_patches import moe_utils_bnb4bit as mb


@pytest.fixture(scope = "module", autouse = True)
def _patched():
    mb.patch_bnb4bit_quantizer_weight_conversions()
    mb.patch_bnb4bit_dequantize_plain_params()
    mb.patch_bnb4bit_prequantized_plain_weight_dtype()
    mb.patch_bnb8bit_prequantized_plain_weight_dtype()


def _pack(value, kind):
    """The tensors a transformers 4 save holds for one Linear, and the float weight they stand for."""
    if kind == "8bit":
        scale = value.abs().amax(1)
        packed = (value / scale[:, None] * 127).round().to(torch.int8)
        return packed, {"SCB": scale, "weight_format": torch.tensor(0, dtype = torch.uint8)}, packed * scale[:, None] / 127
    packed, state = bnb.functional.quantize_4bit(
        value.contiguous(), blocksize = 64, quant_type = "nf4", compress_statistics = kind == "4bit_double",
    )
    dense = bnb.functional.dequantize_4bit(packed, state).reshape(value.shape)
    return packed, {f"weight.{k}": v for k, v in state.as_dict(packed = True).items()}, dense


def _checkpoint(root, kind):
    cfg = Qwen3MoeConfig(
        vocab_size = 128, hidden_size = 64, intermediate_size = 128, moe_intermediate_size = 32,
        num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16, num_experts = 8,
        num_experts_per_tok = 2, max_position_embeddings = 64, tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    model = Qwen3MoeForCausalLM(cfg).float()
    dense = root / "dense"
    model.save_pretrained(dense)
    out, want = {}, {}
    for key, value in load_file(str(dense / "model.safetensors")).items():
        if not key.endswith(("mlp.gate.weight", "q_proj.weight")):
            out[key] = value.contiguous()
            continue
        out[key], rest, want[key] = _pack(value, kind)
        out.update({f"{key.removesuffix('weight')}{k}": v for k, v in rest.items()})
    skip = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and not n.endswith("q_proj")]
    qdir = root / "q"
    qdir.mkdir()
    save_file(out, str(qdir / "model.safetensors"), metadata = {"format": "pt"})
    bits = dict(load_in_8bit = True) if kind == "8bit" else dict(
        load_in_4bit = True, bnb_4bit_quant_type = "nf4", bnb_4bit_use_double_quant = kind == "4bit_double",
        bnb_4bit_compute_dtype = torch.bfloat16,
    )
    cfg.quantization_config = BitsAndBytesConfig(llm_int8_skip_modules = skip + ["mlp.experts"], **bits).to_dict()
    cfg.save_pretrained(qdir)
    return qdir, out, want


@pytest.mark.parametrize("kind", ["4bit_double", "4bit", "8bit"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids = ["bf16", "fp32"])
def test_a_packed_router_is_decoded_while_loading(tmp_path, dtype, kind):
    qdir, raw, want = _checkpoint(tmp_path, kind)
    model = Qwen3MoeForCausalLM.from_pretrained(qdir, dtype = dtype, device_map = "cpu")
    with torch.no_grad():
        logits = model(input_ids = torch.arange(8).view(1, 8)).logits
    assert torch.isfinite(logits).all()
    for i, layer in enumerate(model.model.layers):
        gate, name = layer.mlp.gate.weight, f"model.layers.{i}.mlp.gate.weight"
        assert type(gate) is torch.nn.Parameter and gate.dtype == dtype
        torch.testing.assert_close(gate.detach(), want[name].to(dtype), rtol = 1e-6 if dtype == torch.float32 else 0.008, atol = 0)
        linear = layer.self_attn.q_proj.weight  # a real Linear stays packed
        assert isinstance(linear, bnb.nn.Int8Params if kind == "8bit" else bnb.nn.Params4bit)
        assert torch.equal(linear.data, raw[f"model.layers.{i}.self_attn.q_proj.weight"])
