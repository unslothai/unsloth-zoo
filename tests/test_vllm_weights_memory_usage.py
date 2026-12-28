# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""load_vllm sizes the KV cache from a weight estimate; the dense per-layer formula ignores MoE experts, putting Qwen3-30B-A3B at 5 GiB instead of 57 GiB."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch
from transformers import Gemma3Config, GptOssConfig, Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, AutoModelForCausalLM

from unsloth_zoo import vllm_utils


def _tiny_moe(**kwargs):
    return Qwen3MoeConfig(
        vocab_size = 512, hidden_size = 64, intermediate_size = 128,
        moe_intermediate_size = 32, num_experts = 16, num_experts_per_tok = 2,
        num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2,
        head_dim = 16, **kwargs,
    )


def _real_bytes(config):
    model = AutoModelForCausalLM.from_config(config)
    return sum(p.numel() for p in model.parameters()) * 2


@pytest.mark.parametrize("tie", [True, False])
def test_counts_every_parameter_once(tie):
    config = _tiny_moe(tie_word_embeddings = tie)
    assert vllm_utils.vllm_weights_memory_usage(config) == _real_bytes(config)


def test_moe_experts_change_the_kv_estimate(monkeypatch):
    config = _tiny_moe()
    monkeypatch.setattr(vllm_utils, "get_mem_info", lambda: (2**20, 2**20))
    kwargs = dict(max_seq_length = 64, gpu_memory_utilization = 1.0,
                  enable_lora = False, account_for_gradients = False,
                  cuda_graph_overhead = False)
    dense = vllm_utils.approximate_vllm_memory_usage(config, **kwargs)
    counted = vllm_utils.approximate_vllm_memory_usage(
        config, weight_bytes = vllm_utils.vllm_weights_memory_usage(config), **kwargs,
    )
    assert counted[3] < dense[3]
    free = 2**20 - _real_bytes(config)
    assert counted[3] == pytest.approx(free / 2**30)


def _tiny_gemma3():
    return Gemma3Config(
        text_config = dict(
            vocab_size = 512, hidden_size = 64, intermediate_size = 128,
            num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2,
            head_dim = 16,
        ),
        vision_config = dict(
            hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
            num_attention_heads = 2, image_size = 28, patch_size = 14,
        ),
        mm_tokens_per_image = 4,
    )


def test_skip_modules_match_checkpoint_key_spelling():
    config = _tiny_gemma3()
    quantized = vllm_utils.vllm_weights_memory_usage(config, load_in_4bit = True)
    config.quantization_config = {"llm_int8_skip_modules": ["language_model.model.layers.0.mlp"]}
    skipped = vllm_utils.vllm_weights_memory_usage(config, load_in_4bit = True)
    mlp_elements = 3 * 64 * 128
    assert skipped - quantized == pytest.approx(mlp_elements * (2 - 2 / (16/5)))


def test_unbuildable_config_falls_back(monkeypatch):
    config = _tiny_moe()
    import transformers
    def boom(*args, **kwargs): raise ValueError("unknown architecture")
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_config", boom)
    monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_config", boom)
    assert vllm_utils.vllm_weights_memory_usage(config) is None


def _tiny_dense(**kwargs):
    return Qwen3Config(
        vocab_size = 512, hidden_size = 64, intermediate_size = 128,
        num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2,
        head_dim = 16, tie_word_embeddings = False, **kwargs,
    )


def test_mxfp4_experts_are_sized_packed_and_globs_excluded():
    config = GptOssConfig(
        vocab_size = 512, hidden_size = 64, intermediate_size = 32,
        num_local_experts = 8, num_experts_per_tok = 2, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16,
    )
    bf16 = vllm_utils.vllm_weights_memory_usage(config)
    config.quantization_config = {
        "quant_method": "mxfp4",
        "modules_to_not_convert": ["model.layers.*.self_attn", "model.layers.*.mlp.router", "model.embed_tokens", "lm_head"],
    }
    model = AutoModelForCausalLM.from_config(config)
    experts = sum(p.numel() for n, p in model.named_parameters() if ".experts." in n and p.ndim == 3)
    assert bf16 - vllm_utils.vllm_weights_memory_usage(config) == pytest.approx(experts * (2 - 17 / 32))


def test_fp8_modules_to_not_convert_stay_16bit():
    config = _tiny_dense(quantization_config = {"quant_method": "fp8"})
    quantized = vllm_utils.vllm_weights_memory_usage(config)
    config.quantization_config = {"quant_method": "fp8", "modules_to_not_convert": ["model.layers.0.mlp"]}
    skipped = vllm_utils.vllm_weights_memory_usage(config)
    assert skipped - quantized == pytest.approx(3 * 64 * 128 * (2 - 2 / (8/5)))


@pytest.mark.parametrize("quant_config", [
    {"quant_method": "compressed-tensors"},
    {"quant_method": "gptq", "bits": 4, "modules_in_block_to_quantize": [["self_attn.q_proj"]]},
])
def test_unsized_quant_formats_fall_back(quant_config):
    config = _tiny_dense(quantization_config = quant_config)
    assert vllm_utils.vllm_weights_memory_usage(config) is None


def test_text_layer_alias_does_not_skip_vision_layer():
    config = _tiny_gemma3()
    quantized = vllm_utils.vllm_weights_memory_usage(config, load_in_4bit = True)
    config.quantization_config = {"llm_int8_skip_modules": ["model.layers.0.mlp"]}
    skipped = vllm_utils.vllm_weights_memory_usage(config, load_in_4bit = True)
    assert skipped - quantized == pytest.approx(3 * 64 * 128 * (2 - 2 / (16/5)))


def test_no_placement_params_are_not_charged(monkeypatch):
    config = _tiny_dense()
    full = vllm_utils.vllm_weights_memory_usage(config)
    monkeypatch.setattr(
        Qwen3ForCausalLM, "_no_placement_params", ["model.layers.0.mlp.down_proj.weight"], raising = False,
    )
    assert full - vllm_utils.vllm_weights_memory_usage(config) == 64 * 128 * 2
    monkeypatch.setenv("VLLM_PLE_CPU_OFFLOAD", "0")
    assert vllm_utils.vllm_weights_memory_usage(config) == full


def test_embeddings_stay_16bit_whatever_their_name(monkeypatch):
    config = _tiny_dense()
    quantized = vllm_utils.vllm_weights_memory_usage(config, load_in_4bit = True)
    # MPT / DBRX name the token embedding transformer.wte
    real_named_modules = torch.nn.Module.named_modules
    def renamed(self, *args, **kwargs):
        for name, module in real_named_modules(self, *args, **kwargs):
            yield name.replace("embed_tokens", "wte"), module
    monkeypatch.setattr(torch.nn.Module, "named_modules", renamed)
    assert vllm_utils.vllm_weights_memory_usage(config, load_in_4bit = True) == quantized
    assert quantized > 512 * 64 * 2


def test_keep_in_fp32_modules_stay_unpacked(monkeypatch):
    config = _tiny_dense(quantization_config = {"quant_method": "fp8"})
    quantized = vllm_utils.vllm_weights_memory_usage(config)
    monkeypatch.setattr(Qwen3ForCausalLM, "_keep_in_fp32_modules", ["down_proj"], raising = False)
    kept = vllm_utils.vllm_weights_memory_usage(config)
    assert kept - quantized == pytest.approx(2 * 64 * 128 * (2 - 2 / (8/5)))


def test_gpt2_conv1d_projections_are_packed():
    from transformers import GPT2Config
    config = GPT2Config(n_embd = 64, n_layer = 2, n_head = 4, vocab_size = 512, n_positions = 64)
    full = vllm_utils.vllm_weights_memory_usage(config)
    packed = vllm_utils.vllm_weights_memory_usage(config, load_in_4bit = True)
    projections = 2 * (64 * 192 + 64 * 64 + 64 * 256 + 256 * 64)
    assert full - packed == pytest.approx(projections * (2 - 2 / (16/5)))


def test_nested_quantization_config_falls_back():
    config = _tiny_gemma3()
    config.text_config.quantization_config = {"quant_method": "bitsandbytes", "load_in_4bit": True}
    assert vllm_utils.vllm_weights_memory_usage(config, load_in_4bit = True) is None


def _bytes(config, kept, scale = 1.0):
    """Quantized layers at 1.25 bytes, embeddings, lm_head and everything `kept` names at 2."""
    total = 0
    for name, p in AutoModelForCausalLM.from_config(config).named_parameters():
        full = p.ndim == 1 or "embed_tokens" in name or "lm_head" in name or any(k in name for k in kept)
        total += p.numel() * (2 if full else 1.25)
    return int(total)


@pytest.mark.parametrize("tail, kept", [
    ("0", (".experts.", ".gate.")),
    ("0.5", (".experts.", ".gate.", "layers.1.")),
])
def test_online_fp8_keeps_what_vllm_keeps_in_16_bit(monkeypatch, tail, kept):
    monkeypatch.setenv("UNSLOTH_FP8_BF16_TAIL", tail)
    config = _tiny_moe(tie_word_embeddings = False)
    ignore = [*vllm_utils._vllm_online_fp8_moe_ignore(config), *vllm_utils._vllm_online_fp8_bf16_tail_ignore(config)]
    assert vllm_utils.vllm_weights_memory_usage(config, load_in_8bit = True, keep_16bit = ignore) == _bytes(config, kept)
    dense = Qwen3Config(
        vocab_size = 512, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16, tie_word_embeddings = False,
    )
    ignore = vllm_utils._vllm_online_fp8_bf16_tail_ignore(dense)
    assert vllm_utils.vllm_weights_memory_usage(dense, load_in_8bit = True, keep_16bit = ignore) == _bytes(dense, kept[2:])


@pytest.mark.parametrize("name, fp8_mode, version, bits8", [
    ("unsloth/Qwen3.5-9B", "row", "0.12.0", True),
    ("unsloth/Qwen3.5-9B", "block", "0.31.0", True),
    ("unsloth/Qwen3.5-9B", "row", "0.11.2", False), # vLLM does not convert
    ("unsloth/Qwen3.5-9B", None, "0.31.0", False),
    ("unsloth/Qwen3-8B-FP8", None, "0.31.0", True),
])
def test_load_vllm_prices_online_fp8_as_fp8(monkeypatch, name, fp8_mode, version, bits8):
    class Stop(Exception):
        pass

    seen = {}
    def stop(*args, **kwargs):
        seen.update(kwargs)
        raise Stop
    monkeypatch.setattr(vllm_utils, "vllm_version", version, raising = False)
    monkeypatch.setattr(vllm_utils, "DEVICE_TYPE", "cuda")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 9))
    monkeypatch.setattr(vllm_utils, "get_target_device", lambda *a, **k: 0, raising = False)
    monkeypatch.setattr(vllm_utils, "get_mem_info", lambda: (16 * 1024**3, 16 * 1024**3))
    monkeypatch.setattr(vllm_utils, "approximate_vllm_memory_usage", stop)
    config = _tiny_moe()
    with pytest.raises(Stop):
        vllm_utils.load_vllm(
            model_name = name, config = config, use_bitsandbytes = False, enable_lora = False, fp8_mode = fp8_mode,
        )
    assert seen["load_in_8bit"] is bits8
    full = vllm_utils.vllm_weights_memory_usage(config)
    assert (seen["weight_bytes"] < full) is bits8
