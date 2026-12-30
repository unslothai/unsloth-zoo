# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""transformers 4 packed the router and every expert of a mixture-of-experts model; on 5 they are plain weights."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("bitsandbytes", reason = "requires bitsandbytes")
_core_model_loading = pytest.importorskip(
    "transformers.core_model_loading",
    reason = "requires transformers v5 core_model_loading",
)
if not hasattr(_core_model_loading.WeightConverter, "target_patterns"):
    pytest.skip("transformers < 5 keeps the router and the experts as Linear layers", allow_module_level = True)

import bitsandbytes as bnb
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, PhimoeConfig, Qwen3MoeConfig

from unsloth_zoo.temporary_patches import moe_utils_bnb4bit as mb


@pytest.fixture(scope = "module", autouse = True)
def _patched():
    mb.patch_bnb4bit_quantizer_process_model()
    mb.patch_bnb4bit_quantizer_weight_conversions()
    mb.patch_bnb4bit_model_conversion_mapping()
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


def _checkpoint(root, family, kind, dense_expert = None):
    """The folder transformers 4 writes: every Linear packed, routers and experts included."""
    shape = dict(
        vocab_size = 128, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2, num_attention_heads = 4,
        num_key_value_heads = 2, num_experts_per_tok = 2, max_position_embeddings = 64, tie_word_embeddings = False,
    )
    if family == "qwen3_moe":
        cfg = Qwen3MoeConfig(moe_intermediate_size = 32, head_dim = 16, num_experts = 8, **shape)
    else:
        cfg = PhimoeConfig(num_local_experts = 8, bos_token_id = 1, eos_token_id = 2, **shape)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg).float()
    model.save_pretrained(root / "dense")
    raw, want = {}, {}
    for key, value in load_file(str(root / "dense" / "model.safetensors")).items():
        packs = key.endswith(("_proj.weight", ".gate.weight", ".w1.weight", ".w2.weight", ".w3.weight"))
        want[key] = raw[key] = value.contiguous()
        if packs and f"experts.{dense_expert}." not in key:
            raw[key], rest, want[key] = _pack(value, kind)
            raw.update({f"{key.removesuffix('weight')}{k}": v for k, v in rest.items()})
    qdir = root / "q"
    qdir.mkdir()
    save_file(raw, str(qdir / "model.safetensors"), metadata = {"format": "pt"})
    bits = dict(load_in_8bit = True) if kind == "8bit" else dict(
        load_in_4bit = True, bnb_4bit_quant_type = "nf4", bnb_4bit_use_double_quant = kind == "4bit_double",
        bnb_4bit_compute_dtype = torch.bfloat16,
    )
    cfg.quantization_config = BitsAndBytesConfig(**bits).to_dict()
    cfg.save_pretrained(qdir)
    return qdir, raw, want


def _assert_loaded(model, raw, want, family, kind, dtype):
    moe, router, up, down = (
        ("mlp", "gate", ("gate_proj", "up_proj"), "down_proj") if family == "qwen3_moe"
        else ("block_sparse_moe", "router", ("w1", "w3"), "w2")
    )
    rtol = 1e-6 if dtype == torch.float32 else 0.008
    for i, layer in enumerate(model.model.layers):
        name = f"model.layers.{i}"
        gate = getattr(layer.mlp, router).weight
        assert type(gate) is torch.nn.Parameter and gate.dtype == dtype
        torch.testing.assert_close(gate.detach(), want[f"{name}.{moe}.gate.weight"].to(dtype), rtol = rtol, atol = 0)
        for stack, parts in (("gate_up_proj", up), ("down_proj", (down,))):
            got = getattr(layer.mlp.experts, stack)
            assert isinstance(got, bnb.nn.Params4bit) == (kind != "8bit")
            got = got.detach() if kind == "8bit" else bnb.functional.dequantize_4bit(got.data, got.quant_state)
            dense = torch.stack([
                torch.cat([want[f"{name}.{moe}.experts.{e}.{part}.weight"] for part in parts]) for e in range(8)
            ])
            torch.testing.assert_close(got.reshape(dense.shape).float(), dense, rtol = rtol, atol = 1e-7)
        linear = layer.self_attn.q_proj.weight  # a real Linear stays packed
        assert isinstance(linear, bnb.nn.Int8Params if kind == "8bit" else bnb.nn.Params4bit)
        assert torch.equal(linear.data, raw[f"{name}.self_attn.q_proj.weight"])


@pytest.mark.parametrize("family", ["qwen3_moe", "phimoe"])  # phimoe renames the router and keeps it a Linear subclass
@pytest.mark.parametrize("kind", ["4bit_double", "4bit", "8bit"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids = ["bf16", "fp32"])
def test_a_transformers_4_save_loads(tmp_path, dtype, kind, family):
    qdir, raw, want = _checkpoint(tmp_path, family, kind)
    model = AutoModelForCausalLM.from_pretrained(qdir, dtype = dtype, device_map = "cpu")
    _assert_loaded(model, raw, want, family, kind, dtype)
    with torch.no_grad():
        assert torch.isfinite(model(input_ids = torch.arange(8).view(1, 8)).logits).all()


def test_an_expert_left_dense_does_not_shift_the_int8_scales(tmp_path):
    qdir, raw, want = _checkpoint(tmp_path, "qwen3_moe", "8bit", dense_expert = 3)
    model = AutoModelForCausalLM.from_pretrained(qdir, dtype = torch.float32, device_map = "cpu")
    _assert_loaded(model, raw, want, "qwen3_moe", "8bit", torch.float32)
