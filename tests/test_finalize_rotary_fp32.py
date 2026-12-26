# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""transformers 5.20 rotary classes take no device; inv_freq must stay exact fp32."""
import sys, os, types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch


def _rotary_buffers(model):
    out = {}
    for name, buffer in model.named_buffers():
        if "inv_freq" in name and "rotary" in name:
            out[name] = buffer.detach().clone()
    return out


def _assert_fp32_exact(reference, model):
    after = _rotary_buffers(model)
    assert set(after) == set(reference), (set(after), set(reference))
    for name, ref in reference.items():
        got = after[name]
        assert got.dtype == torch.float32, (name, got.dtype)
        torch.testing.assert_close(got, ref, rtol = 0, atol = 0, msg = name)


def _finalize(model, config, dtype = torch.bfloat16):
    from unsloth_zoo.empty_model import finalize_huggingface_model
    return finalize_huggingface_model(model, None, config, dtype)


def test_finalize_keeps_llama_inv_freq_fp32():
    from transformers import LlamaConfig, LlamaForCausalLM
    config = LlamaConfig(
        hidden_size = 128, intermediate_size = 256, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, vocab_size = 256,
        rope_theta = 500000.0,
    )
    model = LlamaForCausalLM(config)
    reference = _rotary_buffers(model)
    assert reference
    model = _finalize(model, config)
    assert model.model.embed_tokens.weight.dtype == torch.bfloat16
    _assert_fp32_exact(reference, model)


class _ConfigOnlyRotary(torch.nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
        dim = config.head_dim
        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, dim, 2, dtype = torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent = False)


def test_finalize_rebuilds_config_only_rotary_emb_local():
    config = types.SimpleNamespace(
        model_type = "gemma3_text", head_dim = 32,
        rope_theta = 1000000.0, rope_local_base_freq = 10000.0,
    )
    config.text_config = config

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
            self.model.rotary_emb = _ConfigOnlyRotary(config)
            self.model.rotary_emb_local = _ConfigOnlyRotary(config)

    model = _finalize(_Model(), config)
    local_config = types.SimpleNamespace(head_dim = 32, rope_theta = 10000.0)
    torch.testing.assert_close(
        model.model.rotary_emb_local.inv_freq, _ConfigOnlyRotary(local_config).inv_freq,
        rtol = 0, atol = 0,
    )
    torch.testing.assert_close(
        model.model.rotary_emb.inv_freq, _ConfigOnlyRotary(config).inv_freq,
        rtol = 0, atol = 0,
    )
    assert model.model.layers[0].weight.dtype == torch.bfloat16


def test_finalize_keeps_qwen2_5_vl_inv_freq_fp32():
    # The vision rotary is rotary_pos_emb before transformers 5.26, rotary_emb from 5.26.
    transformers = pytest.importorskip("transformers")
    try:
        from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    except ImportError:
        pytest.skip(reason = "Qwen2.5-VL is not in this transformers version")
    config = Qwen2_5_VLConfig(
        text_config = dict(
            hidden_size = 64, intermediate_size = 128, num_hidden_layers = 1,
            num_attention_heads = 4, num_key_value_heads = 2, vocab_size = 256,
            rope_theta = 1000000.0,
            rope_scaling = {"type": "mrope", "mrope_section": [2, 3, 3]},
        ),
        vision_config = dict(
            depth = 1, hidden_size = 32, intermediate_size = 64, num_heads = 2,
            out_hidden_size = 64, fullatt_block_indexes = [0],
        ),
    )
    model = Qwen2_5_VLForConditionalGeneration(config)
    reference = _rotary_buffers(model)
    assert any("visual" in name for name in reference), list(reference)
    assert any("visual" not in name for name in reference), list(reference)
    model = _finalize(model, config)
    _assert_fp32_exact(reference, model)


class _DimFirstRotary(torch.nn.Module):

    def __init__(self, dim = None, max_position_embeddings = 2048, base = 10000, device = None, config = None):
        super().__init__()
        if config is not None:
            dim, base = config.head_dim, config.rope_theta
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype = torch.float, device = device) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent = False)


def test_finalize_passes_config_by_keyword_to_dim_first_rotary():
    # The config must not land in dim: Unsloth patches its own rotary class in.
    config = types.SimpleNamespace(model_type = "qwen3", head_dim = 64, rope_theta = 1000000.0)
    config.text_config = config

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
            self.model.rotary_emb = _DimFirstRotary(config = config)

    reference = _DimFirstRotary(config = config).inv_freq
    model = _finalize(_Model(), config)
    assert model.model.rotary_emb.inv_freq.dtype == torch.float32
    torch.testing.assert_close(model.model.rotary_emb.inv_freq, reference, rtol = 0, atol = 0)


class Granite4VisionTextRotaryEmbedding(_ConfigOnlyRotary):
    pass


class _VisionConfig:
    hidden_size = 32


def test_finalize_keeps_text_rotary_with_vision_in_class_name():
    # Granite4VisionTextRotaryEmbedding is a text rotary despite "Vision" in its name.
    text_config = types.SimpleNamespace(model_type = "granite", head_dim = 16, rope_theta = 10000.0)
    config = types.SimpleNamespace(text_config = text_config, vision_config = _VisionConfig())

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.language_model = torch.nn.Module()
            self.model.language_model.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
            self.model.language_model.rotary_emb = Granite4VisionTextRotaryEmbedding(text_config)

    reference = Granite4VisionTextRotaryEmbedding(text_config).inv_freq
    model = _finalize(_Model(), config)
    torch.testing.assert_close(model.model.language_model.rotary_emb.inv_freq, reference, rtol = 0, atol = 0)
