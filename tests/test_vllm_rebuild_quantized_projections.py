# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""A quantized Linear outside the decoder layers becomes a quantized layer in the training model, not a Linear around packed codes."""

import re
from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch

transformers = pytest.importorskip("transformers")
from unsloth_zoo import empty_model, vllm_utils

NAME = "model.per_layer_model_projection"
needs_gemma4 = pytest.mark.skipif(not hasattr(transformers, "Gemma4ForCausalLM"), reason = "Transformers below 5.5 has no Gemma 4")


def _weights():
    torch.manual_seed(0)
    config = transformers.Gemma4TextConfig(
        vocab_size = 64, vocab_size_per_layer_input = 64, hidden_size = 32, hidden_size_per_layer_input = 8,
        intermediate_size = 32, num_hidden_layers = 2, num_attention_heads = 2, num_key_value_heads = 1, head_dim = 16,
        layer_types = ["sliding_attention", "full_attention"], num_kv_shared_layers = 0, dtype = torch.bfloat16,
    )
    config.architectures = ["Gemma4ForCausalLM"]
    model = transformers.Gemma4ForCausalLM(config).to(torch.bfloat16)
    return config, OrderedDict((k, v.detach().clone()) for k, v in model.state_dict().items())


def _no_avx512(layer):
    """In eval mode bitsandbytes repacks for AVX512 on a CPU that has it, which needs wider layers than these."""
    layer.support_avx512bf16_for_cpu = layer.enable_optimized_cpu = False


def _rebuilt(monkeypatch, config, weights, bnb_config = None):
    monkeypatch.setattr(vllm_utils, "get_target_device", lambda *a, **k: "cpu", raising = False)
    model = vllm_utils.convert_vllm_to_huggingface(weights, config, dtype = torch.bfloat16, bnb_config = bnb_config)
    return model, model.get_submodule(NAME)


@needs_gemma4
def test_a_16_bit_projection_stays_a_plain_linear(monkeypatch):
    config, weights = _weights()
    _, layer = _rebuilt(monkeypatch, config, weights)
    assert type(layer) is torch.nn.Linear and torch.equal(layer.weight, weights[f"{NAME}.weight"])


@needs_gemma4
def test_a_4bit_projection(monkeypatch):
    bnb = pytest.importorskip("bitsandbytes")
    config, weights = _weights()
    dense = weights[f"{NAME}.weight"]
    packed = bnb.nn.Params4bit(dense.clone(), requires_grad = False, quant_type = "nf4")
    try:
        packed = packed.to("cpu")
        assert packed.quant_state is not None
    except (AssertionError, RuntimeError, AttributeError) as error:
        pytest.skip(f"bitsandbytes does not quantize on the CPU here: {error}")
    expected = bnb.functional.dequantize_4bit(packed.data, packed.quant_state)
    weights[f"{NAME}.weight"] = packed.data
    weights[f"{NAME}.weight.quant_state"] = packed.quant_state
    bnb_config = transformers.BitsAndBytesConfig(load_in_4bit = True, bnb_4bit_quant_type = "nf4")
    model, layer = _rebuilt(monkeypatch, config, weights, bnb_config)
    assert isinstance(layer, bnb.nn.Linear4bit)
    assert (layer.in_features, layer.out_features) == (dense.shape[1], dense.shape[0])
    decoded = bnb.functional.dequantize_4bit(layer.weight.data, layer.weight.quant_state)
    assert torch.equal(decoded, expected)
    _no_avx512(layer)
    with torch.no_grad():
        assert torch.isfinite(model(input_ids = torch.arange(3, 11)[None]).logits).all()


@needs_gemma4
def test_an_fp8_projection_keeps_its_scale(monkeypatch):
    config, weights = _weights()
    dense = weights[f"{NAME}.weight"].float()
    scale = dense.abs().amax(1, keepdim = True) / 448
    weights[f"{NAME}.weight"] = (dense / scale).to(torch.float8_e4m3fn)
    weights[f"{NAME}.weight_scale"] = scale
    _, layer = _rebuilt(monkeypatch, config, weights)
    assert type(layer) is not torch.nn.Linear
    assert torch.allclose(layer.weight.data.float() * layer.weight_scale.data.float(), dense, rtol = 0.1, atol = 1e-3)


def test_an_fp8_picture_merger_keeps_its_scale(monkeypatch):
    """Qwen3-VL / Qwen3.5: the decoder and the vision blocks are found by layer, the merger is not."""
    if not hasattr(transformers, "Qwen3VLForConditionalGeneration"): pytest.skip("needs Qwen3-VL")
    config = transformers.Qwen3VLConfig(
        text_config = dict(
            vocab_size = 64, hidden_size = 32, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2,
            num_key_value_heads = 1, head_dim = 16, rope_scaling = {"rope_type": "default", "mrope_section": [2, 3, 3]},
        ),
        vision_config = dict(
            depth = 1, hidden_size = 32, intermediate_size = 32, num_heads = 2, out_hidden_size = 32,
            num_position_embeddings = 16, deepstack_visual_indexes = [],
        ),
        image_token_id = 1, video_token_id = 2, vision_start_token_id = 3, vision_end_token_id = 4,
    )
    config.architectures = ["Qwen3VLForConditionalGeneration"]
    model = transformers.Qwen3VLForConditionalGeneration(config).to(torch.bfloat16)
    weights = OrderedDict((k, v.detach().clone()) for k, v in model.state_dict().items())
    names = ["model.visual.merger.linear_fc1", "model.visual.merger.linear_fc2"]
    dense = {name: weights[f"{name}.weight"].float() for name in names}
    for name, weight in dense.items():
        scale = weight.abs().amax(1, keepdim = True) / 448
        weights[f"{name}.weight"], weights[f"{name}.weight_scale"] = (weight / scale).to(torch.float8_e4m3fn), scale
    monkeypatch.setattr(vllm_utils, "get_target_device", lambda *a, **k: "cpu", raising = False)
    rebuilt = vllm_utils.convert_vllm_to_huggingface(weights, config, dtype = torch.bfloat16, is_vision_model = True)
    for name, weight in dense.items():
        layer = rebuilt.get_submodule(name)
        assert type(layer) is not torch.nn.Linear, name
        assert torch.allclose(layer.weight.data.float() * layer.weight_scale.data.float(), weight, rtol = 0.1, atol = 1e-3)
        assert torch.equal(layer.bias.data, weights[f"{name}.bias"])


def test_a_4bit_projector_keeps_its_quant_state(monkeypatch):
    """Mistral 3: set_additional_modules set the projector's tensors a second time, in an order that changes per run."""
    bnb = pytest.importorskip("bitsandbytes")
    config = transformers.Mistral3Config(
        text_config = dict(
            model_type = "mistral", vocab_size = 64, hidden_size = 32, intermediate_size = 32, num_hidden_layers = 2,
            num_attention_heads = 2, num_key_value_heads = 2, head_dim = 16,
        ),
        vision_config = dict(
            model_type = "pixtral", hidden_size = 32, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2,
            image_size = 56, patch_size = 14,
        ),
    )
    config.architectures = ["Mistral3ForConditionalGeneration"]
    model = transformers.Mistral3ForConditionalGeneration(config).to(torch.bfloat16)
    weights = OrderedDict((k, v.detach().clone()) for k, v in model.state_dict().items())
    projector = "model.multi_modal_projector"
    names = [f"{projector}.{x}" for x in ("linear_1", "linear_2", "patch_merger.merging_layer")]
    for name in names:
        packed = bnb.nn.Params4bit(weights[f"{name}.weight"], requires_grad = False, quant_type = "nf4")
        try:
            packed = packed.to("cpu")
            assert packed.quant_state is not None
        except (AssertionError, RuntimeError, AttributeError) as error:
            pytest.skip(f"bitsandbytes does not quantize on the CPU here: {error}")
        weights[f"{name}.weight"], weights[f"{name}.weight.quant_state"] = packed.data, packed.quant_state
    monkeypatch.setattr(vllm_utils, "get_target_device", lambda *a, **k: "cpu", raising = False)
    rebuilt = vllm_utils.convert_vllm_to_huggingface(
        weights, config, dtype = torch.bfloat16, is_vision_model = True,
        bnb_config = transformers.BitsAndBytesConfig(load_in_4bit = True, bnb_4bit_quant_type = "nf4"),
    )
    for name in names:
        layer = rebuilt.get_submodule(name)
        assert isinstance(layer, bnb.nn.Linear4bit) and isinstance(layer.weight, bnb.nn.Params4bit), name
        assert layer.weight.quant_state is weights[f"{name}.weight.quant_state"], name


@needs_gemma4
@pytest.mark.parametrize("size", ["E2B", "31B"])
def test_gemma4_reads_pictures_with_every_layer_in_4_bit(monkeypatch, capsys, size):
    """#4892: vLLM packs input_proj and embedding_projection of a 16-bit checkpoint too. Loading stopped, or the first picture did."""
    bnb = pytest.importorskip("bitsandbytes")
    small = size == "E2B"
    shape = dict(hidden_size = 32, intermediate_size = 32, num_hidden_layers = 2, num_attention_heads = 2, head_dim = 16)
    config = transformers.Gemma4Config(
        text_config = transformers.Gemma4TextConfig(
            **shape, vocab_size = 64, vocab_size_per_layer_input = 64, hidden_size_per_layer_input = 8 if small else 0,
            num_key_value_heads = 1, layer_types = ["sliding_attention", "full_attention"], num_kv_shared_layers = 0,
        ),
        vision_config = transformers.Gemma4VisionConfig(
            **shape, num_key_value_heads = 2, patch_size = 4, position_embedding_size = 16, pooling_kernel_size = 2,
            standardize = not small, use_clipped_linears = small,
        ),
        audio_config = None, image_token_id = 5,
    )
    config.architectures = ["Gemma4ForConditionalGeneration"]
    torch.manual_seed(0)
    dense = transformers.Gemma4ForConditionalGeneration(config).eval()
    frequencies = {k: v.clone() for k, v in dense.named_buffers() if k.endswith("inv_freq")}
    dense.to(torch.bfloat16)
    for name, value in frequencies.items():  # float32 in every loaded model
        empty_model._set_module_attribute(dense, name, value)
    weights = OrderedDict((k, v.detach().clone()) for k, v in dense.state_dict().items())
    names = [k for k, m in dense.named_modules() if isinstance(m, torch.nn.Linear) and k != "lm_head"]
    for name in names:
        weight = dense.get_submodule(name).weight
        packed = bnb.nn.Params4bit(weight.detach().clone(), requires_grad = False, quant_type = "nf4")
        try:
            packed = packed.to("cpu")
            assert packed.quant_state is not None
        except (AssertionError, RuntimeError, AttributeError) as error:
            pytest.skip(f"bitsandbytes does not quantize on the CPU here: {error}")
        weights[f"{name}.weight"], weights[f"{name}.weight.quant_state"] = packed.data, packed.quant_state
        with torch.no_grad(): weight.copy_(bnb.functional.dequantize_4bit(packed.data, packed.quant_state))
    monkeypatch.setattr(vllm_utils, "get_target_device", lambda *a, **k: "cpu", raising = False)
    rebuilt = vllm_utils.convert_vllm_to_huggingface(
        weights, config, dtype = torch.bfloat16, is_vision_model = True,
        bnb_config = transformers.BitsAndBytesConfig(load_in_4bit = True, bnb_4bit_quant_type = "nf4"),
    )
    # The set printed here has another order in every process: no packed weight may be in it.
    assert ".quant_state" not in capsys.readouterr().out
    assert {"model.vision_tower.patch_embedder.input_proj", "model.embed_vision.embedding_projection"} < set(names)
    for name in names:
        layer = rebuilt.get_submodule(name)
        assert isinstance(layer, bnb.nn.Linear4bit) and layer.weight.quant_state is weights[f"{name}.weight.quant_state"], name
        assert layer.weight.data_ptr() == weights[f"{name}.weight"].data_ptr(), name  # vLLM's memory, no copy
        _no_avx512(layer)
    ids = torch.tensor([[2, 9, 5, 5, 5, 5, 8, 11]])
    grid = torch.stack(torch.meshgrid(torch.arange(4), torch.arange(4), indexing = "xy"), -1).reshape(1, 16, 2)
    inputs = dict(
        input_ids = ids, attention_mask = torch.ones_like(ids), mm_token_type_ids = (ids == 5).long(),
        pixel_values = torch.rand(1, 16, 48, dtype = torch.bfloat16), image_position_ids = grid,
    )
    with torch.no_grad():
        assert torch.allclose(rebuilt(**inputs).logits.float(), dense(**inputs).logits.float(), atol = 0.02)


@needs_gemma4
@pytest.mark.parametrize("packed", [torch.uint8, torch.float8_e4m3fn, torch.bfloat16])
def test_picture_features_are_not_cast_to_a_packed_weight(packed):
    from transformers.models.gemma4.modeling_gemma4 import Gemma4MultimodalEmbedder

    class Projection(torch.nn.Module):
        weight = torch.zeros(1, dtype = packed)
        def forward(self, x):
            self.seen = x
            return x

    embedder = Gemma4MultimodalEmbedder(transformers.Gemma4VisionConfig(hidden_size = 32), transformers.Gemma4TextConfig(hidden_size = 32))
    embedder.embedding_projection = projection = Projection()
    x = torch.randn(2, 4, 32, dtype = torch.bfloat16)
    embedder(x)
    assert projection.seen.dtype == torch.bfloat16
    assert torch.allclose(projection.seen.float().pow(2).mean(-1), torch.ones(2, 4), atol = 0.05)


@needs_gemma4
def test_pixels_are_not_cast_to_a_packed_patch_layer():
    from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionPatchEmbedder

    class Packed(torch.nn.Module):
        weight = torch.zeros(1, dtype = torch.uint8)
        def forward(self, x):
            return x.to(torch.bfloat16) @ dense.T

    config = transformers.Gemma4VisionConfig(hidden_size = 32, patch_size = 4, position_embedding_size = 16)
    embedder = Gemma4VisionPatchEmbedder(config).to(torch.bfloat16)
    dense = embedder.input_proj.weight.detach()
    inputs = torch.rand(1, 4, 48), torch.zeros(1, 4, 2, dtype = torch.long), torch.zeros(1, 4, dtype = torch.bool)
    with torch.no_grad():
        expected = embedder(*inputs)
        embedder.input_proj = Packed()
        assert torch.allclose(embedder(*inputs).float(), expected.float(), atol = 1e-2)


def test_fp8_linear_attention_of_qwen3_5_is_split_by_rows():
    """vLLM keeps row FP8 weights as (in, out), here two fused layers that training holds apart."""
    def fused(*sizes):
        dense = torch.randn(sum(sizes), 16)
        scale = dense.abs().amax(1, keepdim = True) / 448
        weight = (dense / scale).to(torch.float8_e4m3fn).T.contiguous()
        return dense, SimpleNamespace(weight = weight, weight_scale = scale, output_sizes = list(sizes))
    qkvz, in_proj_qkvz = fused(4, 4, 16, 16)
    ba, in_proj_ba = fused(2, 2)
    gdn = SimpleNamespace(
        in_proj_qkvz = in_proj_qkvz, in_proj_ba = in_proj_ba, out_proj = None, conv1d = SimpleNamespace(weight = torch.zeros(1)),
        dt_bias = torch.zeros(1), A_log = torch.zeros(1),
    )
    state = {}
    empty_model.extract_gdn_layers(gdn, "gdn", {}, state, lambda *a, **k: None)
    for name, dense in (("qkv", qkvz[:24]), ("z", qkvz[24:]), ("b", ba[:2]), ("a", ba[2:])):
        weight, scale = state[f"gdn.in_proj_{name}.weight"], state[f"gdn.in_proj_{name}.weight_scale"]
        assert weight.shape == dense.shape, name
        assert torch.allclose(weight.float() * scale, dense, rtol = 0.1, atol = 1e-2), name


def test_packed_layers_outside_the_decoder_are_found():
    model = torch.nn.Module()
    model.merger, model.norm, model.head = torch.nn.Linear(4, 4), torch.nn.LayerNorm(4), torch.nn.Linear(4, 4)
    state = dict.fromkeys(("merger.weight_packed", "merger.weight_scale", "norm.weight", "head.weight"))
    assert vllm_utils._quantized_linears_outside_layers(model, state, set()) == ["merger"]
    assert vllm_utils._quantized_linears_outside_layers(model, state, {"merger"}) == []


@needs_gemma4
def test_fp8_on_the_fly_leaves_gemma4_projections_in_16_bit():
    config, _ = _weights()
    ignored = [x[3:] for x in vllm_utils._vllm_online_fp8_gemma4_ignore(config)]
    for name, kept in (
        ("language_model.model.per_layer_model_projection", True),
        ("embed_vision.embedding_projection", True),
        ("vision_tower.patch_embedder.input_proj", True),
        ("vision_embedder.patch_dense", True),
        ("language_model.model.layers.0.per_layer_projection", False),
        ("language_model.model.layers.0.self_attn.o_proj", False),
    ):
        assert any(re.match(x, name) for x in ignored) == kept, name
    assert vllm_utils._vllm_online_fp8_gemma4_ignore(transformers.Qwen3Config()) == []
