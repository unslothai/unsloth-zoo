# SPDX-License-Identifier: AGPL-3.0-only
"""Real MLX LoRA training smoke tests on Apple Silicon with a tiny 4-bit model."""

import contextlib
import contextvars
import dataclasses
import glob
import importlib
import json
import os
import types
import warnings

import numpy as np
import pytest

try:
    import mlx.core as mx
    _METAL = mx.metal.is_available()
except Exception:
    _METAL = False

metal_only = pytest.mark.skipif(not _METAL, reason="requires Apple Silicon Metal")

if _METAL:
    # Module scope: leaked mlx-simulation shims must not hijack test-time imports.
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map, tree_unflatten
    from mlx_lm.models.switch_layers import SwitchLinear
    from mlx_lm.tuner.lora import LoRALinear, LoRASwitchLinear
    from unsloth_zoo.mlx import inference, matmul
    from unsloth_zoo.mlx.loader import FastMLXModel
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig
    from unsloth_zoo.mlx import nax, utils as mlx_utils
    from unsloth_zoo.mlx.utils import (
        FiniteTextBatchPlan, _FiniteTextRow, collect_mlx_lora_adapter_tensors,
        make_baseline_loss_fn,
    )

MODEL = "mlx-community/SmolLM-135M-Instruct-4bit"


@metal_only
def test_gemma3_image_features_leave_the_decoder_scale_at_their_own_value():
    from mlx_vlm.models.gemma3 import gemma3, language
    from unsloth_zoo.mlx.loader import _fix_gemma3_multimodal_image_feature_scale

    if not hasattr(language, "embedding_scale"):
        pytest.skip("mlx-vlm < 0.8.5 has no bfloat16-rounded decoder scale")
    assert _fix_gemma3_multimodal_image_feature_scale()
    width = 10
    embeds, _ = gemma3.Model.prepare_inputs_for_multimodal(
        9, 0, 99, mx.ones((1, 2, width)), mx.ones((1, 3, width)), mx.array([[1, 99, 99]]), mx.ones((1, 3)))
    assert mx.array_equal(embeds[0, 1:] * language.embedding_scale(width, mx.float32), mx.ones((2, width)))


@metal_only
def test_gemma3_left_padding_reaches_the_cce_stack_as_it_reaches_the_model_call():
    from mlx_vlm.models.gemma3 import config, gemma3

    text = dict(model_type="gemma3_text", hidden_size=64, num_hidden_layers=2, intermediate_size=128,
                num_attention_heads=2, num_key_value_heads=1, head_dim=32, vocab_size=300, sliding_window=8,
                rope_scaling=None, mm_tokens_per_image=4, sliding_window_pattern=2)
    vision = dict(model_type="siglip_vision_model", hidden_size=32, num_hidden_layers=1, intermediate_size=64,
                  num_attention_heads=2, patch_size=14, image_size=56)
    cfg = config.ModelConfig.from_dict(dict(model_type="gemma3", text_config=text, vision_config=vision,
                                            image_token_index=299, pad_token_id=0))
    cfg.text_config, cfg.vision_config = config.TextConfig.from_dict(text), config.VisionConfig.from_dict(vision)
    mx.random.seed(0)
    model = gemma3.Model(cfg)
    mx.eval(model.parameters())
    ids, mask = mx.array([[0, 0, 0, 5, 6, 7, 8, 9], [1, 2, 3, 4, 5, 6, 7, 8]]), mx.array([[0] * 3 + [1] * 5, [1] * 8])

    def both(batch):
        logits = mlx_utils._vlm_forward_logits(model, batch)
        return getattr(logits, "logits", logits), mlx_utils._vlm_hidden_states(model, batch)

    padded = both(dict(input_ids=ids, attention_mask=mask))
    alone = both(dict(input_ids=ids[:1, 3:], attention_mask=mask[:1, 3:]))
    matches = [mx.abs(padded[path][0, 3:] - alone[path][0]).max().item() < 1e-3 for path in range(2)]
    import mlx_vlm
    from packaging.version import Version
    assert matches == [Version(mlx_vlm.__version__) >= Version("0.8.5")] * 2
    first = [mlx_utils._vlm_hidden_states(model, dict(input_ids=mx.array([[5, 299, after, 7]]), attention_mask=mx.ones((1, 4))))[0, 1]
             for after in (299, 6)]
    assert mx.abs(first[0] - first[1]).max().item() < 1e-5


@metal_only
@pytest.mark.parametrize("compiled", [False, True])
def test_muon_steps_every_moe_expert_as_its_own_matrix(compiled):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = LoRASwitchLinear(6, 32, 4, r=1)
            self.dense = nn.Linear(6, 32)
            self.conv = nn.Conv1d(6, 32, 4)
            self.depthwise_conv = nn.Conv1d(32, 32, 4, groups=32)

    mx.random.seed(0)
    model = Model()
    start = dict(tree_flatten(model.parameters()))
    grads = [{name: mx.random.normal(value.shape) for name, value in start.items()} for _ in range(2)]
    trainer = MLXTrainer.__new__(MLXTrainer)
    trainer.model = model
    trainer.args = MLXTrainingConfig(optim="muon", learning_rate=0.1, weight_decay=0.0,
                                     lr_scheduler_type="constant", warmup_steps=0)
    optimizer = trainer._build_optimizer(total_steps=2)
    optimizer.init(model.trainable_parameters())
    state = [model.state, optimizer.state]

    def step(grad):
        optimizer.update(model, tree_unflatten(list(grad.items())))

    if compiled:
        step = mx.compile(step, inputs=state, outputs=state)
    for grad in grads:
        step(grad)
        mx.eval(state)

    def alone(value, value_grads):
        muon = optim.Muon(learning_rate=0.1, weight_decay=0.0)
        for grad in value_grads:
            value = muon.apply_gradients({"w": grad}, {"w": value})["w"]
        return value

    for name, trained in tree_flatten(model.parameters()):
        value, value_grads = start[name], [grad[name] for grad in grads]
        if name.startswith("experts."):
            expected = mx.stack([alone(value[i], [grad[i] for grad in value_grads]) for i in range(4)])
        else:
            expected = alone(value, value_grads)
        assert mx.allclose(trained, expected, atol=1e-5), name


@metal_only
def test_muon_steps_a_float16_weight_with_a_small_gradient():
    model = nn.Sequential(SwitchLinear(6, 32, 4, bias=False), nn.Linear(6, 32, bias=False))
    model.set_dtype(mx.float16)
    start = [layer.weight.astype(mx.float32) for layer in model.layers]
    trainer = MLXTrainer.__new__(MLXTrainer)
    trainer.model = model
    trainer.args = MLXTrainingConfig(optim="muon", learning_rate=0.1, weight_decay=0.0,
                                     lr_scheduler_type="constant", warmup_steps=0)
    small = mx.array([1e-4, 1, 1, 1])[:, None, None]  # its squares underflow in float16
    grads = [small * mx.random.normal((4, 32, 6)), 1e-4 * mx.random.normal((32, 6))]
    grads = {"layers": [{"weight": grad.astype(mx.float16)} for grad in grads]}
    trainer._build_optimizer(total_steps=1).update(model, grads)
    assert all(layer.weight.dtype == mx.float16 for layer in model.layers)
    steps = [layer.weight.astype(mx.float32) - before for layer, before in zip(model.layers, start)]
    steps = mx.linalg.norm(mx.concatenate([steps[0], steps[1][None]]).reshape(5, -1), axis=-1)
    assert mx.allclose(steps, steps[1], rtol=0.2), steps


@metal_only
@pytest.mark.parametrize("family", ["qwen2_vl", "glm4v"])
def test_cacheless_text_positions_match_language_wrapper(family):
    import importlib
    from types import SimpleNamespace

    configs = importlib.import_module(f"mlx_vlm.models.{family}.config")
    language = importlib.import_module(f"mlx_vlm.models.{family}.language")
    args = configs.TextConfig.from_dict(dict(
        model_type=family, hidden_size=512, num_hidden_layers=2,
        intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
        rms_norm_eps=1e-5, vocab_size=32, max_position_embeddings=128,
        rope_scaling={"type": "default", "rope_type": "default",
                      "mrope_section": [8, 12, 12] if family == "glm4v" else [16, 24, 24]},
    ))
    config = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2),
                             image_token_id=40, video_token_id=41, vision_start_token_id=42)
    lm = language.LanguageModel(args, config)
    for rows in ([[2, 3, 4], [5, 6, 7]], [[7, 6], [4, 3]], [[2, 3, 4], [5, 6, 8]]):
        inputs = mx.array(rows)
        positions, _ = lm.get_rope_index(inputs)
        expected = mlx_utils._model_logits(lm(inputs, position_ids=positions))
        lm._position_ids = mx.full((3, 1, 1), 97)
        hidden = mlx_utils._forward_text_hidden_states(lm, inputs)
        actual = lm.lm_head(hidden)
        mx.eval(actual, expected)
        assert mx.allclose(actual, expected, atol=1e-5).item()
        assert lm._position_ids.shape == (3, 1, 1)
        explicit = positions + mx.array([0, 1, 2])[:, None, None]
        expected_hidden = lm.model(inputs, position_ids=explicit)
        actual_hidden = mlx_utils._forward_text_hidden_states(lm, inputs, position_ids=explicit)
        assert mx.array_equal(actual_hidden, expected_hidden).item()


@metal_only
def test_cached_position_attribute_does_not_imply_multiaxis_rope():
    from mlx_vlm.models.minimax_m3_vl.config import TextConfig
    from mlx_vlm.models.minimax_m3_vl.language import LanguageModel

    args = TextConfig(hidden_size=64, intermediate_size=64, dense_intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                      head_dim=32, vocab_size=32, num_local_experts=2, num_experts_per_tok=1,
                      shared_intermediate_size=64, moe_layer_freq=[0, 0])
    lm = LanguageModel(args)
    inputs = mx.array([[2, 3, 4], [5, 6, 7]])
    expected = lm(inputs).logits
    actual = lm.lm_head(mlx_utils._forward_text_hidden_states(lm, inputs))
    assert mx.allclose(actual, expected, atol=1e-5).item()


@metal_only
def test_minicpmv4_7_text_batch_matches_upstream_and_compiles(monkeypatch):
    import importlib
    from unsloth_zoo.mlx import loader

    try:
        module = importlib.import_module("mlx_vlm.models.minicpmv4_7.minicpmv4_7")
    except ImportError:
        pytest.skip("mlx-vlm has no MiniCPM-V 4.7")
    text = dict(model_type="qwen3_5_text", hidden_size=64, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=1, head_dim=32, rms_norm_eps=1e-6,
                vocab_size=64, full_attention_interval=2, linear_num_key_heads=1,
                linear_num_value_heads=1, linear_key_head_dim=32, linear_value_head_dim=32,
                rope_parameters={"mrope_interleaved": True, "mrope_section": [2, 1, 1],
                                 "rope_theta": 1e7, "partial_rotary_factor": 0.25})
    vision = dict(hidden_size=32, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2)
    config = module.ModelConfig.from_dict(dict(
        model_type="minicpmv4_7", text_config=text, vision_config=vision, insert_layer_id=0,
        image_token_id=56, video_token_id=57, image_start_id=58, image_end_id=59,
        slice_start_id=60, slice_end_id=61, newline_id=62))
    installed = module.Model.get_input_embeddings
    upstream = getattr(installed, "__wrapped__", installed)
    monkeypatch.setattr(module.Model, "get_input_embeddings", upstream)
    with monkeypatch.context() as changed:
        changed.setattr(loader, "_MINICPMV4_7_EMBEDDINGS_TOKEN_SHA256", ("0" * 64,))
        assert loader._minicpmv4_7_text_positions_adapter(module.Model) is upstream
    loader._ensure_minicpmv4_7_text_positions("minicpmv4_7")
    patched = module.Model.get_input_embeddings
    mx.random.seed(0)
    model = module.Model(config)
    model.train()
    lm, ids = model.language_model, mx.array([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]])
    for kwargs in ({}, {"mask": mx.array([[1, 1, 1, 1, 0, 0], [0, 0, 1, 1, 1, 1]])},
                   {"attention_mask": mx.array([[0] * 6, [1, 0, 1, 0, 1, 1]], dtype=mx.bool_)}):
        expected = upstream(model, ids, **kwargs)
        expected = (expected.inputs_embeds, expected.position_ids, expected.rope_deltas,
                    lm._position_ids, lm._rope_deltas)
        lm._position_ids = lm._rope_deltas = mx.full((3, 1, 1), 97)
        actual = patched(model, ids, **kwargs)
        actual = (actual.inputs_embeds, actual.position_ids, actual.rope_deltas,
                  lm._position_ids, lm._rope_deltas)
        for a, e in zip(actual, expected):
            assert a.dtype == e.dtype and mx.array_equal(a, e).item()
    model.eval()
    with pytest.raises(ValueError, match="placeholder"):
        patched(model, mx.array([[config.image_token_id, 1]]))
    model.train()

    def loss(model, ids):
        return nn.losses.cross_entropy(model(ids[:, :-1]).logits, ids[:, 1:]).mean()

    step = nn.value_and_grad(model, loss)
    eager, eager_grad = step(model, ids)
    compiled, compiled_grad = mx.compile(lambda x: step(model, x), inputs=[model.state], outputs=[model.state])(ids)
    assert compiled.item() == eager.item()
    eager_grad, compiled_grad = dict(tree_flatten(eager_grad)), dict(tree_flatten(compiled_grad))
    assert compiled_grad.keys() == eager_grad.keys()
    assert float(mx.abs(eager_grad["language_model.model.embed_tokens.weight"]).max()) > 0
    for name, grad in eager_grad.items():
        assert mx.allclose(compiled_grad[name], grad, atol=1e-5, rtol=1e-3).item(), name


@metal_only
def test_qwen3_vl_pos_embed_interpolation_with_quantized_table():
    from types import SimpleNamespace
    from mlx_vlm.models.qwen3_vl.vision import VisionModel
    from unsloth_zoo.mlx import compile as mc

    mc._install_qwen3_family_compile_patches()
    assert VisionModel.fast_pos_embed_interpolate.__module__ == mc.__name__
    table = nn.QuantizedEmbedding.from_embedding(nn.Embedding(16, 64))

    class Dense:  # the same rows behind a float weight
        weight = mx.zeros((1,))
        __call__ = staticmethod(table)

    out = [VisionModel.fast_pos_embed_interpolate(
        SimpleNamespace(num_grid_per_side=4, pos_embed=embed, config=SimpleNamespace(spatial_merge_size=2)),
        [(1, 6, 8)]) for embed in (table, Dense())]
    assert table.weight.dtype == mx.uint32
    assert mx.array_equal(out[0], out[1]).item()


@metal_only
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_qwen3_vl_vision_attention_trains_on_fp32_fused_attention(monkeypatch, dtype):
    import numpy as np
    from mlx_vlm.models.qwen3_vl.vision import Attention
    from unsloth_zoo.mlx import compile as mc

    mc._install_qwen3_family_compile_patches()
    lengths, heads, dim = [200, 8, 9, 176], 4, 72   # 8 patches is the largest chunk mlx would not fuse
    mx.random.seed(0)
    layer = Attention(heads * dim, num_heads=heads)
    layer.qkv.weight = layer.qkv.weight * 4   # peaked scores
    dt = getattr(mx, dtype)
    layer.set_dtype(dt)   # the float32 reference starts from the same rounded weights and inputs
    x, cot = (mx.random.normal((sum(lengths), heads * dim)).astype(dt) for _ in range(2))
    cu_seqlens, freqs = mx.array(np.cumsum([0, *lengths])), mx.zeros((sum(lengths), dim // 2))

    def dx(dt, training=False):
        layer.set_dtype(dt)
        if training:
            mlx_utils.acquire_mlx_training_patches()
        try:
            grad = mx.grad(lambda x: (layer(x, cu_seqlens, freqs) * cot.astype(dt)).astype(mx.float32).sum())(
                x.astype(dt))
            mx.eval(grad)
        finally:
            if training:
                mlx_utils.release_mlx_training_patches()
        return _f64(grad)

    def explicit(q, k, v, *, scale, mask=None, **kwargs):
        return _explicit_fp32_softmax(q, k, v, scale, mask)

    monkeypatch.delenv("UNSLOTH_MLX_FP32_TRAIN_ATTENTION", raising=False)
    stock, seen = mx.fast.scaled_dot_product_attention, []
    ref = dx(mx.float32)
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", explicit)
    old = dx(dt)
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention",
                        lambda q, *a, **kw: seen.append(q.dtype) or stock(q, *a, **kw))
    new = dx(dt, training=True)
    assert seen == [mx.float32] * 3   # the 8-patch chunk stays explicit
    assert _rel(new, ref) <= 1.1 * _rel(old, ref)
    monkeypatch.setenv("UNSLOTH_MLX_FP32_TRAIN_ATTENTION", "0")
    killed = dx(dt, training=True)
    assert seen == [mx.float32] * 3
    assert _rel(killed, ref) <= 1.1 * _rel(old, ref)


@metal_only
def test_qwen3_vl_vision_forward_does_not_depend_on_freeze_state(monkeypatch):
    # A separately loaded reference is frozen while the policy trains; equal weights must score equally.
    from mlx.utils import tree_flatten
    from mlx_vlm.models.qwen3_vl.config import VisionConfig
    from mlx_vlm.models.qwen3_vl.vision import VisionModel
    from unsloth_zoo.mlx import compile as mc

    mc._install_qwen3_family_compile_patches()
    mx.random.seed(0)
    config = VisionConfig(depth=2, hidden_size=288, intermediate_size=576, out_hidden_size=64, num_heads=4,
                          num_position_embeddings=64)
    policy, reference = VisionModel(config), VisionModel(config)
    reference.update(policy.parameters())
    for tower in (policy, reference):
        tower.set_dtype(mx.bfloat16)
        tower.freeze()
    policy.blocks[0].attn.qkv.unfreeze()
    assert tree_flatten(policy.trainable_parameters()) and not tree_flatten(reference.trainable_parameters())
    pixels, grid = mx.random.normal((256, 3 * 2 * 14 * 14)).astype(mx.bfloat16), mx.array([[1, 16, 16]])
    stock, seen = mx.fast.scaled_dot_product_attention, []
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention",
                        lambda q, *a, **kw: seen[-1].append(q.dtype) or stock(q, *a, **kw))
    out = []
    mlx_utils.acquire_mlx_training_patches()
    try:
        for tower in (policy, reference):
            seen.append([])
            out.append(tower(pixels, grid)[0])
        mx.eval(out)
    finally:
        mlx_utils.release_mlx_training_patches()
    # Check kernel dtypes too: stock and fp32-input forwards can round alike on one GPU, not another.
    assert seen[0] == seen[1] == [mx.float32] * 2
    assert mx.array_equal(out[0], out[1]).item()


@metal_only
@pytest.mark.parametrize("static", [False, True])
def test_native_vlm_names_preserve_source_remaps_and_transforms(monkeypatch, static):
    import inspect
    from unsloth_zoo.mlx import loader

    class RenamingModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = nn.Linear(3, 3)
            self.other = nn.Linear(3, 3)

    def sanitize(weights):
        return {
            ("decoder." + k if k.startswith("decoder.") else k.replace("source.", "other.")):
            (v.T if k == "decoder.bias" else v)
            for k, v in weights.items()
        }

    RenamingModel.sanitize = staticmethod(sanitize) if static else lambda self, weights: sanitize(weights)

    original_class_call = RenamingModel.sanitize
    original_signature = inspect.signature(RenamingModel().sanitize)
    monkeypatch.setattr(loader, "_resolve_mlx_vlm_model_class", lambda _: RenamingModel)
    loader._ensure_native_vlm_weight_names("arbitrary")
    loader._ensure_native_vlm_weight_names("arbitrary")
    model = RenamingModel()
    assert RenamingModel.sanitize is original_class_call
    assert inspect.signature(model.sanitize) == original_signature
    weights = {"decoder.weight": mx.ones((3, 3)), "source.weight": mx.zeros((3, 3)),
               "decoder.scales": mx.ones((3, 1)), "decoder.biases": mx.zeros((3, 1)),
               "unknown.weight": mx.ones((2, 2)), "decoder.bias": mx.ones((3,))}
    result = model.sanitize(weights)
    assert result["decoder.weight"] is weights["decoder.weight"]
    for key in ("decoder.scales", "decoder.biases"):
        assert result[key] is weights[key]
    assert result["other.weight"] is weights["source.weight"]
    assert result["unknown.weight"] is weights["unknown.weight"]
    assert "decoder.decoder.bias" in result
    assert "decoder.bias" not in result
    if static:
        assert RenamingModel.sanitize(weights).keys() == sanitize(weights).keys()
        assert mlx_utils._call_mlx_vlm_sanitize(RenamingModel, {}, weights).keys() == sanitize(weights).keys()


@metal_only
@pytest.mark.parametrize("per_layer", [False, True])
def test_recurrent_language_layers_receive_one_adapter_each(per_layer):
    from unsloth_zoo.mlx.loader import linear_to_lora_layers
    from mlx_lm.tuner.lora import LoRALinear

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(4, 4, bias=False)
            self.v_proj = nn.Linear(4, 4, bias=False)

    class RecurrentModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.low, self.high = Layer(), Layer()

        @property
        def layers(self):
            return [self.low, self.low, self.high, self.low, self.high]

    model = RecurrentModel()
    config = dict(keys=["q_proj"], rank=2, scale=2, dropout=0)
    if per_layer:
        config.update(keys=["q_proj", "v_proj"],
                      layer_keys=[["q_proj"], ["q_proj"], ["v_proj"], ["q_proj"], ["v_proj"]])
    assert linear_to_lora_layers(model, 5, config) == 2
    assert isinstance(model.low.q_proj, LoRALinear)
    if per_layer:
        assert isinstance(model.high.v_proj, LoRALinear)
        assert not isinstance(model.high.q_proj, LoRALinear)
        assert not isinstance(model.low.v_proj, LoRALinear)
    else:
        assert isinstance(model.high.q_proj, LoRALinear)
        assert model.low.q_proj is not model.high.q_proj


@metal_only
@pytest.mark.parametrize("window, T, windowed", [
    (256, 1600, True), (640, 2000, True), (640, 1280, False), (None, 4100, False)])
def test_training_attention_visits_only_the_window(monkeypatch, window, T, windowed):
    from mlx_vlm.models import base as vlm_base

    mx.random.seed(0)
    B, heads, dim = 2, 4, 32

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(dim, 2 * dim)

        def __call__(self, x, mask=None):
            q, kv = mx.split(self.qkv(x), [dim], axis=-1)
            q = q.reshape(B, T, heads, -1).transpose(0, 2, 1, 3)
            k, v = (t.reshape(B, T, heads // 2, -1).transpose(0, 2, 1, 3)
                    for t in mx.split(kv, 2, axis=-1))
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.3, mask=mask)
            return out.transpose(0, 2, 1, 3).reshape(B, T, dim)

    mlx_utils._patch_layer_class_for_gc(Attention)
    layer, x = Attention(), mx.random.normal((B, T, dim))
    windows = []
    original = mlx_utils._windowed_attention
    monkeypatch.setattr(mlx_utils, "_windowed_attention",
                        lambda *a: windows.append(a[-2]) or original(*a))

    def step():
        def loss(params, x):
            layer.update(params)
            mask = "causal" if window is None else vlm_base.create_attention_mask(x, None, window_size=window)
            return (layer(x, mask=mask) ** 2).sum()

        params = layer.trainable_parameters()
        out = mx.compile(mx.value_and_grad(loss, argnums=(0, 1)))(params, x)
        mx.eval(out)
        layer.update(params)
        return out

    try:
        dense = step()
        # A second run keeps the wrapper installed while this one evaluates.
        mlx_utils.acquire_mlx_training_patches()
        mlx_utils.acquire_mlx_training_patches()
        try:
            trained = step()
            calls = len(windows)
            paused = mlx_utils.pause_mlx_training_patches()
            try:
                step()
            finally:
                mlx_utils.resume_mlx_training_patches(paused)
        finally:
            mlx_utils.release_mlx_training_patches()
            mlx_utils.release_mlx_training_patches()
    finally:
        mlx_utils._unpatch_layer_class_gc(Attention)
    assert len(windows) == calls
    assert set(windows) == ({window} if windowed else set())
    assert not hasattr(mx.fast.scaled_dot_product_attention, "_unsloth_original")
    assert not hasattr(vlm_base.create_causal_mask, "_unsloth_original")
    (loss, (grads, dx)), (ref_loss, (ref_grads, ref_dx)) = trained, dense
    assert mx.allclose(loss, ref_loss, rtol=1e-5)
    assert mx.allclose(dx, ref_dx, atol=1e-4)
    for key in ("weight", "bias"):
        assert mx.allclose(grads["qkv"][key], ref_grads["qkv"][key], rtol=1e-4, atol=1e-4)


@metal_only
def test_a_checkpointed_layer_hands_its_shared_dict_writes_to_later_layers():
    # Mistral Large 4 layers pass K/V through a dict the first owner writes and later layers read.
    class Layer(nn.Module):
        def __init__(self, idx):
            super().__init__()
            self.idx, self.proj = idx, nn.Linear(8, 8)

        def __call__(self, x, shared, scale):
            if self.idx == 0:
                shared[0] = (self.proj(x),)
            # The top-k indices are an output with no gradient.
            topk = mx.stop_gradient(mx.argpartition(-x, 2, axis=-1)[..., :2])
            return x + scale * self.proj(x) * shared[0][0], topk

    mx.random.seed(0)
    layers, x = [Layer(0), Layer(1)], mx.random.normal((2, 3, 8))

    def loss(params, x):
        for layer, p in zip(layers, params):
            layer.update(p)
        shared = {}
        for layer in layers:
            x, _ = layer(x, shared, 0.5)
        return (x ** 2).sum()

    params = [layer.trainable_parameters() for layer in layers]
    expected = mx.value_and_grad(loss, argnums=(0, 1))(params, x)
    mlx_utils._patch_layer_class_for_gc(Layer)
    try:
        got = mx.value_and_grad(loss, argnums=(0, 1))(params, x)
    finally:
        mlx_utils._unpatch_layer_class_gc(Layer)
    (loss_got, (grads, dx)), (loss_ref, (ref_grads, ref_dx)) = got, expected
    assert mx.allclose(loss_got, loss_ref).item() and mx.allclose(dx, ref_dx, atol=1e-5).item()
    for layer_grads, layer_ref in zip(grads, ref_grads):
        for key in ("weight", "bias"):
            assert mx.allclose(layer_grads["proj"][key], layer_ref["proj"][key], atol=1e-5).item()


@metal_only
@pytest.mark.parametrize("compiled", [False, True])
def test_a_checkpointed_layer_repeats_its_dropout_masks_in_the_backward(compiled):
    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = LoRALinear.from_base(nn.Linear(8, 8), r=4, dropout=0.5)
            self.proj.lora_b = mx.random.normal(self.proj.lora_b.shape)

        def __call__(self, x):
            own = mx.random.bernoulli(0.9, x.shape, mx.random.key(7))  # a key of the layer's own is left alone
            return x + self.proj(x * own)

    class Outer(nn.Module):
        def __init__(self):
            super().__init__()
            self.first, self.second = Layer(), Layer()

        def __call__(self, x):
            return self.second(self.first(x))

    mx.random.seed(0)
    model, x = nn.Sequential(Outer(), Layer()), mx.random.normal((4, 8))

    def run():
        step = nn.value_and_grad(model, lambda x: (model(x) ** 2).mean())
        if compiled:
            state = [model.state, mx.random.state]
            step = mx.compile(step, inputs=state, outputs=state)
        mx.random.seed(1)
        return [step(x) for _ in range(2)]  # the second step sees where the first left the global key

    expected = run()
    for classes in ([Layer], [Layer, Outer]):
        for cls in classes:
            mlx_utils._patch_layer_class_for_gc(cls)
        try:
            got = run()
        finally:
            for cls in classes:
                mlx_utils._unpatch_layer_class_gc(cls)
        for (_, value), (key, ref) in zip(tree_flatten(got), tree_flatten(expected)):
            assert mx.allclose(value, ref, atol=1e-5), key


@metal_only
@pytest.mark.parametrize("appends", ["input", "output"])
@pytest.mark.parametrize("keyword", [False, True])
def test_a_checkpointed_layer_hands_its_list_appends_to_later_layers(appends, keyword):
    # Inkling 2 layers append to `blocks`, the residual history every later layer mixes.
    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(8, 8)

        def __call__(self, x, blocks):
            if blocks:
                blocks[-1] = blocks[-1] * 0.5
            blocks.append(mx.stop_gradient(x * 2))  # a write with no gradient must not shift the others' cotangents
            if appends == "input":
                blocks.append(x)
            out = self.proj(mx.stack([*blocks, x]).sum(0))
            if appends == "output":
                blocks.append(out)  # also an output: its cotangent must not be dropped
            return out

    mx.random.seed(0)
    layers, x = [Layer() for _ in range(3)], mx.random.normal((2, 3, 8))

    def loss(params, x):
        for layer, p in zip(layers, params):
            layer.update(p)
        blocks = []
        for layer in layers:
            x = layer(x, blocks=blocks) if keyword else layer(x, blocks)
        return (x ** 2).sum() + mx.stack(blocks).sum()

    params = [layer.trainable_parameters() for layer in layers]
    expected = mx.value_and_grad(loss, argnums=(0, 1))(params, x)
    mlx_utils._patch_layer_class_for_gc(Layer)
    try:
        got = mx.value_and_grad(loss, argnums=(0, 1))(params, x)
    finally:
        mlx_utils._unpatch_layer_class_gc(Layer)
    (loss_got, (grads, dx)), (loss_ref, (ref_grads, ref_dx)) = got, expected
    assert mx.allclose(loss_got, loss_ref).item() and mx.allclose(dx, ref_dx, atol=1e-4).item()
    for layer_grads, layer_ref in zip(grads, ref_grads):
        for key in ("weight", "bias"):
            assert mx.allclose(layer_grads["proj"][key], layer_ref["proj"][key], atol=1e-4).item()


@metal_only
@pytest.mark.parametrize("shared", [list, dict])
def test_a_compiled_step_with_checkpointed_shared_writes_frees_its_layers(shared):
    import gc
    import weakref

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(8, 8)

        def __call__(self, x, state):
            if isinstance(state, list):
                state.append(x)
            else:
                state[len(state)] = x
            return self.proj(mx.stack(list(state.values()) if isinstance(state, dict) else state).sum(0))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [Layer() for _ in range(2)]

        def __call__(self, x):
            state = shared()
            for layer in self.layers:
                x = layer(x, state)
            return (x ** 2).sum()

    def run():
        model = Model()
        step = mx.compile(nn.value_and_grad(model, model), inputs=model.state, outputs=model.state)
        mx.eval(step(mx.random.normal((2, 3, 8))))
        return weakref.ref(model.layers[0])

    mlx_utils._patch_layer_class_for_gc(Layer)
    try:
        ref = run()
    finally:
        mlx_utils._unpatch_layer_class_gc(Layer)
    gc.collect()
    assert ref() is None


@metal_only
@pytest.mark.parametrize("heads, T, dim, pays", [
    (8, 1536, 256, False), (8, 2048, 256, True), (8, 2048, 512, False), (8, 4096, 512, True)])
def test_windowing_pays_only_past_the_break_even(heads, T, dim, pays):
    q, k = mx.zeros((1, heads, T, dim)), mx.zeros((1, 1, T, dim))
    assert mlx_utils._windowing_pays(q, k, 512) is pays


def _wide_attention_inputs(T, S, dtype=None):
    mx.random.seed(0)
    q = mx.random.normal((1, 4, T, 512))
    k, v = (mx.random.normal((1, 2, S, 512)) for _ in range(2))
    return tuple(t.astype(dtype) for t in (q, k, v)) if dtype else (q, k, v)


def _unfused_attention(q, k, v, *, scale, mask=None):
    # mlx's fallback math, causal aligned lower right; device-independent (no TF32, no NAX).
    T, S = q.shape[-2], k.shape[-2]
    k, v = (mx.repeat(t, q.shape[1] // t.shape[1], axis=1) for t in (k, v))
    scores = (q * scale) @ k.swapaxes(-1, -2)
    if isinstance(mask, str):
        mask = mx.arange(S)[None] <= mx.arange(S - T, S)[:, None]
    if mask is not None:
        scores = mx.where(mask, scores, -mx.inf) if mask.dtype == mx.bool_ else scores + mask
    return mx.softmax(scores, axis=-1, precise=True) @ v


@metal_only
@pytest.mark.parametrize("T, S, mask, keys", [
    (200, 200, "causal", [50, 100, 150, 200]), (200, 224, "causal", [74, 124, 174, 224]),
    (200, 200, None, [200] * 4), (200, 200, "bool", [200] * 4), (200, 200, "additive", [200] * 4)])
def test_query_chunked_attention_matches_unfused(T, S, mask, keys):
    q, k, v = _wide_attention_inputs(T, S)
    if mask in ("bool", "additive"):
        keep = (mx.random.uniform(shape=(1, 1, T, S)) > 0.3) | (mx.eye(T, S) > 0)
        mask = keep if mask == "bool" else mx.where(keep, 0.0, -mx.inf)
    calls, cot = [], mx.random.normal(q.shape)
    counted = lambda *a, **kw: calls.append(a[1].shape[-2]) or _unfused_attention(*a, **kw)
    ref = mx.vjp(lambda q, k, v: _unfused_attention(q, k, v, scale=0.05, mask=mask), [q, k, v], [cot])
    got = mx.vjp(lambda q, k, v: mlx_utils._query_chunked_attention(counted, q, k, v, 0.05, mask, 64),
                 [q, k, v], [cot])
    mx.eval(ref, got)
    assert calls == keys
    for a, b in zip((*got[0], *got[1]), (*ref[0], *ref[1])):
        assert mx.allclose(a, b, atol=2e-5, rtol=1e-4)


@metal_only
@pytest.mark.parametrize("dim, T, S, mask, nax, chunked", [
    (512, 1024, 1024, "causal", False, True), (512, 1024, 1024, None, False, True),
    (512, 512, 512, "causal", False, False), (256, 4096, 4096, "causal", False, False),
    (512, 1024, 1024, "causal", True, False), (512, 1024, 768, "causal", False, False)])
def test_training_attention_chunks_only_wide_heads_without_nax(monkeypatch, dim, T, S, mask, nax, chunked):
    from unsloth_zoo.mlx import attention

    monkeypatch.setattr(attention, "_stock_runs_nax", lambda: nax)
    seen = []
    sdpa = mlx_utils._wrap_training_sdpa(lambda q, k, v, *, scale, mask=None, **kwargs: seen.append(q.shape[-2]) or q)
    q, k = mx.zeros((1, 2, T, dim)), mx.zeros((1, 2, S, dim))
    sdpa(q, k, k, scale=1.0, mask=mask)
    token = mlx_utils._MLX_TRAINING_ACTIVE_DEPTH.set(1)
    try:
        sdpa(q, k, k, scale=1.0, mask=mask)
    finally:
        mlx_utils._MLX_TRAINING_ACTIVE_DEPTH.reset(token)
    assert seen[0] == T and (seen[1:] == [T // 2, T // 2] if chunked else seen[1:] == [T])


@metal_only
def test_query_chunked_attention_bounds_training_memory():
    from unsloth_zoo.mlx import nax

    if nax.nax_available():
        pytest.skip("NAX trains head dim 512 fused; the unfused baseline does not exist here")
    # Long sequences are needed so the T^2 scores dominate the O(T) terms.
    q, k, v = _wide_attention_inputs(8192, 8192, mx.bfloat16)
    mx.eval(q, k, v)

    def run():
        mx.synchronize()
        mx.reset_peak_memory()
        base = mx.get_active_memory()
        g = mx.grad(lambda q, k, v: mx.fast.scaled_dot_product_attention(
            q, k, v, scale=0.05, mask="causal").astype(mx.float32).sum(), argnums=(0, 1, 2))(q, k, v)
        mx.eval(g)
        return mx.get_peak_memory() - base, g

    unfused, ref = run()
    mlx_utils.acquire_mlx_training_patches()
    try:
        chunked, got = run()
    finally:
        mlx_utils.release_mlx_training_patches()
    assert chunked < 0.65 * unfused, (chunked, unfused)
    for a, b in zip(got, ref):
        a, b = a.astype(mx.float32), b.astype(mx.float32)
        assert (mx.linalg.norm(a - b) / mx.linalg.norm(b)).item() < 1e-2


@metal_only
def test_training_attention_keeps_the_fused_mask_outside_a_training_context():
    seen = []
    sdpa = mlx_utils._wrap_training_sdpa(lambda q, k, v, *, scale, mask=None, **kwargs: seen.append(mask))
    q = mx.zeros((1, 1, 4, 8))
    sdpa(q, q, q, scale=1.0, mask="causal")
    token = mlx_utils._MLX_TRAINING_ACTIVE_DEPTH.set(1)
    try:
        sdpa(q, q, q, scale=1.0, mask="causal")
    finally:
        mlx_utils._MLX_TRAINING_ACTIVE_DEPTH.reset(token)
    assert seen[0] == "causal" and isinstance(seen[1], mx.array)


@metal_only
@pytest.mark.parametrize("T, mask, sinks", [
    (1, None, False), (4, "causal", False), (8, "causal", False), (16, "causal", True), (16, None, True)])
def test_training_attention_differentiates_short_queries_and_sinks(T, mask, sinks):
    mx.random.seed(0)
    q, k, v = (mx.random.normal((1, 4, T, 64)) for _ in range(3))
    sink = mx.random.normal((4,)) if sinks else None

    def reference(q):
        scores = (q * 0.125) @ k.swapaxes(-1, -2)
        if mask == "causal":
            scores = mx.where(mx.arange(T)[None] <= mx.arange(T)[:, None], scores, -mx.inf)
        if sink is not None:
            scores = mx.concatenate([mx.broadcast_to(sink[None, :, None, None], (1, 4, T, 1)), scores], axis=-1)
        probs = mx.softmax(scores, axis=-1)
        return ((probs[..., 1:] if sink is not None else probs) @ v).sum()

    def fused(q):
        extra = {} if sink is None else {"sinks": sink}
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask=mask, **extra).sum()

    mlx_utils.acquire_mlx_training_patches()
    try:
        got = mx.grad(fused)(q)
        mx.eval(got)
    finally:
        mlx_utils.release_mlx_training_patches()
    assert mx.allclose(got, mx.grad(reference)(q), atol=1e-4)


@metal_only
@pytest.mark.parametrize("case,shape,N,bits,route,value", [
    ("8bit_batched", (2, 768, 256), 1024, 8, "dense", 1), ("bias", (1, 1536, 256), 1024, 4, "dense", 3),
    ("below_floor", (1, 1535, 256), 1024, 4, None, 0), ("thin", (1, 1536, 256), 1016, 4, None, 0),
    ("2bit", (1, 1536, 256), 1024, 2, None, 0), ("eval_policy", (1, 1536, 256), 1024, 4, "dense", 1),
    ("eval_reference", (1, 1536, 256), 1024, 4, "dense", 1), ("trainable_scales", (1, 1536, 256), 1024, 4, None, 0),
    ("at_cap", (1, 1536, 256), 1024, 4, "dense", 1), ("over_cap", (1, 1536, 256), 1024, 4, None, 0),
    ("other_context", (1, 1536, 256), 1024, 4, None, 0), ("dense_off", (1, 1536, 2048), 2048, 4, None, 0)])
def test_training_route_takes_large_frozen_projections(monkeypatch, case, shape, N, bits, route, value):
    (*rows, K), calls, native, x = shape, [], nn.QuantizedLinear.__call__, mx.zeros(shape, mx.bfloat16)
    for target, name in ((matmul, "simd_qmm_available"), (matmul, "_train_dequantize_kernel"),
                         (matmul.nax, "kernel_probe_passed")):
        monkeypatch.setattr(target, name, lambda *args: True)
    monkeypatch.delenv("UNSLOTH_MLX_DENSE_TRAIN_QMM", raising = False)   # the default must route
    if case == "dense_off":
        monkeypatch.setenv("UNSLOTH_MLX_DENSE_TRAIN_QMM", "0")
    monkeypatch.setattr(matmul, "_DENSE_TRAIN_QMM_MAX_WEIGHTS", K * N + {"at_cap": 0, "over_cap": -1}.get(case, 1))
    monkeypatch.setattr(matmul, "_dense_train_qmm", lambda group_size, bits: lambda x, w, s, b: (
        calls.append(("dense", x.shape, bits)) or mx.ones((x.shape[0], w.shape[0]), x.dtype)))
    base = nn.QuantizedLinear(K, N, bias = case == "bias", bits = bits)
    base.set_dtype(mx.bfloat16)
    base.update({"bias": mx.full((N,), 2, mx.bfloat16)} if case == "bias" else {})
    base.unfreeze(keys = ["scales"] if case == "trainable_scales" else [])
    layer = base if case == "eval_reference" else LoRALinear.from_base(base, r = 8)
    layer.train(case not in ("eval_policy", "eval_reference"))
    mlx_utils.acquire_mlx_training_patches()
    try:
        assert inference._resolved_bindings(inference._DENSE_QMM_CONTRACT) is not None
        y = contextvars.Context().run(layer, x) if case == "other_context" else layer(x)
    finally:
        mlx_utils.release_mlx_training_patches()
    assert calls == ([(route, (rows[0] * rows[1], K), bits)] if route else [])
    assert mx.array_equal(y, mx.full((*rows, N), value, mx.bfloat16)).item()
    assert nn.QuantizedLinear.__call__ is native


@metal_only
def test_training_route_keeps_a_rebound_quantized_linear_call(monkeypatch):
    monkeypatch.setattr(matmul, "dense_train_qmm_available", lambda: True)
    native, custom = nn.QuantizedLinear.__call__, lambda self, x: native(self, x) * 2
    for call, routed in ((custom, False), (native, True)):
        monkeypatch.setattr(nn.QuantizedLinear, "__call__", call)
        mlx_utils.acquire_mlx_training_patches()
        try:
            assert (nn.QuantizedLinear.__call__ is not call) is routed
        finally:
            mlx_utils.release_mlx_training_patches()
        assert nn.QuantizedLinear.__call__ is call


@metal_only
@pytest.mark.parametrize("bits", [4, 8])
def test_output_and_input_gradient_are_no_further_from_fp32_than_stock(bits):
    matmul.probe_dense_train_qmm()
    w, scales, biases = mx.quantize((mx.random.normal((1536, 1024), key = mx.random.key(bits)) * 0.02).astype(
        mx.bfloat16), group_size = 64, bits = bits)
    x, r = (mx.random.normal((640, n), key = mx.random.key(k)).astype(mx.bfloat16) for k, n in ((1, 1024), (2, 1536)))
    exact = mx.dequantize(w, scales.astype(mx.float32), biases.astype(mx.float32), group_size = 64, bits = bits)
    want = mx.vjp(lambda x: x @ exact.T, [x.astype(mx.float32)], [r.astype(mx.float32)])
    errors = {}
    for name, f in (("stock", lambda x: mx.quantized_matmul(x, w, scales, biases, group_size = 64, bits = bits)),
                    ("dense", lambda x: matmul._dense_train_qmm(64, bits)(x, w, scales, biases))):
        (y,), (dx,) = mx.vjp(f, [x], [r])
        gaps = [mx.abs(got.astype(mx.float32) - ref) for got, ref in zip((y, dx), (want[0][0], want[1][0]))]
        errors[name] = [value.item() for gap in gaps for value in (gap.max(), gap.mean())]
    assert all(d <= 1.1 * s for d, s in zip(errors["dense"], errors["stock"])), errors


def _causal(T, S):
    return mx.arange(S)[None] <= mx.arange(S - T, S)[:, None]


def _attention_f64(q, k, v, do, scale, causal):
    """float64 attention and analytic backward from rounded inputs; kv heads serve their query group."""
    import numpy as np
    G = q.shape[1] // k.shape[1]
    k, v = np.repeat(k, G, axis=1), np.repeat(v, G, axis=1)
    s = scale * q @ k.swapaxes(-1, -2)
    if causal:
        s = np.where(np.array(_causal(*s.shape[-2:])), s, -np.inf)
    p = np.exp(s - s.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    dp = do @ v.swapaxes(-1, -2)
    ds = p * (dp - (dp * p).sum(-1, keepdims=True))
    fold = lambda g: g.reshape(g.shape[0], -1, G, *g.shape[2:]).sum(2)
    return [p @ v, scale * ds @ k, fold(scale * ds.swapaxes(-1, -2) @ q), fold(p.swapaxes(-1, -2) @ do)]


def _explicit_fp32_softmax(q, k, v, scale, mask):
    G = q.shape[1] // k.shape[1]
    k, v = mx.repeat(k, G, axis=1), mx.repeat(v, G, axis=1)
    scores = (q.astype(mx.float32) @ k.astype(mx.float32).swapaxes(-1, -2)) * scale
    if mask == "causal":
        scores = mx.where(_causal(*scores.shape[-2:]), scores, -mx.inf)
    return mx.softmax(scores, axis=-1).astype(q.dtype) @ v


def _f64(t):
    import numpy as np
    return np.array(t.astype(mx.float32)).astype(np.float64)


def _attention_vjp(attend, q, k, v, do, training=False):
    if training:
        mlx_utils.acquire_mlx_training_patches()
    try:
        (out,), grads = mx.vjp(attend, [q, k, v], [do])
        mx.eval(out, grads)
    finally:
        if training:
            mlx_utils.release_mlx_training_patches()
    return [_f64(t) for t in (out, *grads)]


def _rel(x, ref):
    import numpy as np
    return np.linalg.norm(x - ref) / np.linalg.norm(ref)


def _attention_inputs(dtype, T, S, dim, heads, peak, seed):
    import numpy as np
    rng, dt = np.random.default_rng(seed), getattr(mx, dtype)
    shapes = (((1, heads, T, dim), peak), ((1, heads // 2, S, dim), peak), ((1, heads // 2, S, dim), 1.0),
              ((1, heads, T, dim), 1.0))
    return [mx.array(rng.standard_normal(shape) * spread, mx.float32).astype(dt) for shape, spread in shapes]


@metal_only
@pytest.mark.parametrize("peak", [1.0, 4.0])
@pytest.mark.parametrize("dim, mask", [(64, "causal"), (128, "causal"), (72, None)])   # 72: a vision chunk
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_fp32_training_attention_matches_explicit_softmax_against_float64(dtype, dim, mask, peak):
    from unsloth_zoo.mlx import attention

    # Under TF32, NAX GEMMs truncate fp32 operands to 10 mantissa bits, doubling explicit's error.
    bound = 1.5 if dtype == "float16" and attention._stock_runs_nax() and attention._tf32_enabled() else 1.1
    scale = dim ** -0.5
    q, k, v, do = _attention_inputs(dtype, 160, 160, dim, 4, peak, dim)
    ref = _attention_f64(*map(_f64, (q, k, v, do)), scale, mask == "causal")
    explicit = _attention_vjp(lambda *a: _explicit_fp32_softmax(*a, scale, mask), q, k, v, do)
    attend = lambda *a: mlx_utils._fp32_attention(mx.fast.scaled_dot_product_attention, *a, scale, mask)
    routed = _attention_vjp(attend, q, k, v, do, training=True)
    for name, got, want, base in zip(("out", "dq", "dk", "dv"), routed, ref, explicit):
        assert _rel(got, want) <= bound * _rel(base, want), name


@metal_only
@pytest.mark.parametrize("prefix", [0, 40])
def test_fp32_training_attention_matches_float64_past_the_first_vjp_tile(prefix):
    # mlx's blocked VJP tiles by 1024; a key prefix moves the causal diagonal off tile corners.
    T, S, scale, mask = 2100, 2100 + prefix, 0.125, "causal"
    q, k, v, do = _attention_inputs("bfloat16", T, S, 64, 2, 4.0, prefix)
    ref = _attention_f64(*map(_f64, (q, k, v, do)), scale, mask == "causal")
    explicit = _attention_vjp(lambda *a: _explicit_fp32_softmax(*a, scale, mask), q, k, v, do)
    attend = lambda *a: mlx_utils._fp32_attention(mx.fast.scaled_dot_product_attention, *a, scale, mask)
    routed = _attention_vjp(attend, q, k, v, do, training=True)
    for name, got, want, base in zip(("out", "dq", "dk", "dv"), routed, ref, explicit):
        for rows in (slice(0, 1024), slice(1024, 2048), slice(2048, None)):
            assert _rel(got[..., rows, :], want[..., rows, :]) <= 1.1 * _rel(base[..., rows, :], want[..., rows, :]), (
                name, rows)


@metal_only
@pytest.mark.parametrize("peak", [1.0, 8.0])
@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_fp32_training_attention_forward_is_bitwise_stock(monkeypatch, dtype, dim, peak):
    # References pack to any width, so only the backward may change across the 2047-query floor. bf16 stays stock.
    from unsloth_zoo.mlx import attention

    monkeypatch.delenv("UNSLOTH_MLX_FP32_TRAIN_ATTENTION", raising=False)
    sdpa = mx.fast.scaled_dot_product_attention
    sdpa = getattr(sdpa, "_unsloth_original", sdpa)
    seen = []

    def original(q, k, v, **kwargs):
        seen.append(q.dtype)
        return sdpa(q, k, v, **kwargs)

    q, k, v, _ = _attention_inputs(dtype, 2047, 2047, dim, 4, peak, dim)
    token = mlx_utils._MLX_TRAINING_ACTIVE_DEPTH.set(1)
    try:
        routed = mlx_utils._wrap_training_sdpa(original)(q, k, v, scale=dim ** -0.5, mask="causal")
    finally:
        mlx_utils._MLX_TRAINING_ACTIVE_DEPTH.reset(token)
    stock = sdpa(q, k, v, scale=dim ** -0.5, mask="causal")
    routes = (dtype == "float16" and mlx_utils._fp16_causal_route_needed()
              and (attention._tf32_enabled() or not attention._stock_runs_nax()))
    assert seen == [mx.float32 if routes else q.dtype]
    assert routed.dtype == stock.dtype and mx.array_equal(routed, stock).item()


@metal_only
@pytest.mark.parametrize("case, routed", [
    ({}, True), ({"dim": 64, "T": 2047, "S": 2047}, True), ({"T": 2046, "S": 2046}, False),
    ({"dtype": "bfloat16"}, False), ({"dtype": "bfloat16", "dim": 64, "S": 8192, "T": 8192}, False),
    ({"dim": 256}, False),
    ({"mask": None}, False), ({"value_dim": 64}, False),
    ({"dtype": "float32"}, False), ({"S": 2000}, False), ({"S": 2100}, True), ({"mask": "array"}, False),
    ({"sinks": True}, False), ({"training": False}, False), ({"env": "0"}, False),
    ({"nax": True}, True), ({"tf32": False}, True), ({"nax": True, "tf32": False}, False),
    ({"loss_scaled": True}, False), ({"dtype": "bfloat16", "loss_scaled": True}, False),
    ({"mlx": "0.33.0"}, False), ({"mlx": "0.33.0.dev20261129", "dim": 64}, False), ({"mlx": "0.34.1"}, False),
    ({"mlx": "0.33.0", "dtype": "bfloat16"}, False)])
def test_fp32_training_attention_routes_only_fused_training_calls(monkeypatch, case, routed):
    from unsloth_zoo.mlx import attention

    spec = {"T": 2048, "S": 2048, "dim": 128, "value_dim": None, "dtype": "float16", "mask": "causal",
            "sinks": False, "training": True, "env": None, "nax": False, "tf32": True, "loss_scaled": False,
            "mlx": "0.32.5", **case}
    monkeypatch.setattr(mx, "__version__", spec["mlx"])
    monkeypatch.setattr(attention, "_stock_runs_nax", lambda: spec["nax"])
    monkeypatch.setattr(attention, "_tf32_enabled", lambda: spec["tf32"])
    if spec["env"] is None:
        monkeypatch.delenv("UNSLOTH_MLX_FP32_TRAIN_ATTENTION", raising=False)
    else:
        monkeypatch.setenv("UNSLOTH_MLX_FP32_TRAIN_ATTENTION", spec["env"])
    seen = []

    def original(q, k, v, *, scale, mask=None, **kwargs):
        seen.append((q.dtype, k.dtype, v.dtype))
        return mx.zeros((*q.shape[:-1], v.shape[-1]), q.dtype)

    dt, T, S = getattr(mx, spec["dtype"]), spec["T"], spec["S"]
    q, k = mx.zeros((1, 4, T, spec["dim"]), dt), mx.zeros((1, 2, S, spec["dim"]), dt)
    v = mx.zeros((1, 2, S, spec["value_dim"] or spec["dim"]), dt)
    mask = mx.ones((T, S), mx.bool_) if spec["mask"] == "array" else spec["mask"]
    extra = {"sinks": mx.zeros((4,), dt)} if spec["sinks"] else {}
    attend = mlx_utils._wrap_training_sdpa(original)
    token = mlx_utils._MLX_TRAINING_ACTIVE_DEPTH.set(int(spec["training"]))
    scaled = mlx_utils._MLX_LOSS_SCALED_TRAINING.set(spec["loss_scaled"])
    try:
        out = attend(q, k, v, scale=0.1, mask=mask, **extra)
    finally:
        mlx_utils._MLX_LOSS_SCALED_TRAINING.reset(scaled)
        mlx_utils._MLX_TRAINING_ACTIVE_DEPTH.reset(token)
    assert out.dtype == dt
    assert seen == [(mx.float32 if routed else dt,) * 3]


@metal_only
@pytest.mark.parametrize("case, route", [
    ({}, "fp32"), ({"dim": 64}, "fp32"), ({"dim": 80, "dtype": "float16"}, "fp32"), ({"T": 9}, "fp32"),
    ({"T": 8}, None), ({"dim": 128}, None), ({"dtype": "float32"}, None), ({"env": "0"}, None),
    ({"device": "cpu"}, None), ({"training": False}, "stock")])
def test_fused_vision_attention_falls_back_to_explicit_when_mlx_would_not_fuse(monkeypatch, case, route):
    spec = {"T": 128, "dim": 72, "dtype": "bfloat16", "env": None, "device": "gpu", "training": True, **case}
    if spec["env"] is None:
        monkeypatch.delenv("UNSLOTH_MLX_FP32_TRAIN_ATTENTION", raising=False)
    else:
        monkeypatch.setenv("UNSLOTH_MLX_FP32_TRAIN_ATTENTION", spec["env"])
    seen = []

    def original(q, k, v, *, scale, mask=None, **kwargs):
        seen.append(q.dtype)
        return mx.zeros(q.shape, q.dtype)

    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", original)
    dt = getattr(mx, spec["dtype"])
    q = mx.zeros((4, spec["T"], spec["dim"]), dt)[None]
    token = mlx_utils._MLX_TRAINING_ACTIVE_DEPTH.set(int(spec["training"]))
    device = mx.default_device()
    mx.set_default_device(getattr(mx, spec["device"]))
    try:
        out = mlx_utils.fused_vision_attention(q, q, q, scale=0.1)
    finally:
        mx.set_default_device(device)
        mlx_utils._MLX_TRAINING_ACTIVE_DEPTH.reset(token)
    assert seen == {"fp32": [mx.float32], "stock": [dt], None: []}[route]
    assert out is None if route is None else out.dtype == dt


@metal_only
@pytest.mark.parametrize("dim, T, calls", [
    (128, 2047, [(2047, "float32")]), (128, 2046, [(2046, "float16")]), (64, 2047, [(2047, "float32")]),
    (256, 2047, [(2047, "float16")]), (512, 2047, [(511, "float16")] + [(512, "float16")] * 3)])
def test_training_attention_takes_exactly_one_route(monkeypatch, dim, T, calls):
    from unsloth_zoo.mlx import attention

    monkeypatch.delenv("UNSLOTH_MLX_FP32_TRAIN_ATTENTION", raising=False)
    monkeypatch.setattr(attention, "_stock_runs_nax", lambda: False)
    monkeypatch.setattr(mx, "__version__", "0.32.5")  # The fp32 route only exists before mlx 0.33.
    seen = []

    def original(q, k, v, *, scale, mask=None, **kwargs):
        seen.append((q.shape[-2], q.dtype))
        return mx.zeros((*q.shape[:-1], v.shape[-1]), q.dtype)

    q, k = mx.zeros((1, 4, T, dim), mx.float16), mx.zeros((1, 2, T, dim), mx.float16)
    token = mlx_utils._MLX_TRAINING_ACTIVE_DEPTH.set(1)
    try:
        out = mlx_utils._wrap_training_sdpa(original)(q, k, k, scale=0.1, mask="causal")
    finally:
        mlx_utils._MLX_TRAINING_ACTIVE_DEPTH.reset(token)
    assert out.shape == q.shape and out.dtype == mx.float16
    assert seen == [(rows, getattr(mx, dtype)) for rows, dtype in calls]


@metal_only
@pytest.mark.parametrize("family", ["gemma4", "gemma3n"])
@pytest.mark.parametrize("T", [2048, 5200])
def test_windowed_attention_trains_kv_shared_gemma(monkeypatch, family, T):
    # gemma3n shares K/V through the zoo's slots, gemma4 through mlx-vlm itself.
    import importlib
    from mlx.utils import tree_flatten

    config_module = importlib.import_module(f"mlx_vlm.models.{family}.config")
    language = importlib.import_module(f"mlx_vlm.models.{family}.language")
    mx.random.seed(0)
    layers, types = 15, (["sliding_attention"] * 4 + ["full_attention"]) * 3
    shape = dict(
        num_hidden_layers=layers, num_kv_shared_layers=10, sliding_window=512, layer_types=types,
        hidden_size=64, head_dim=32, num_attention_heads=2, num_key_value_heads=1,
        hidden_size_per_layer_input=16, vocab_size=512, vocab_size_per_layer_input=512)
    if family == "gemma4":
        shape.update(intermediate_size=128, global_head_dim=64)
    else:
        shape.update(model_type="gemma3n_text", intermediate_size=[128] * layers, laurel_rank=8,
                     activation_sparsity_pattern=[0.0] * layers)
    model = language.LanguageModel(config_module.TextConfig(**shape))
    ids = mx.random.randint(0, 512, (1, T))
    windows = []
    original = mlx_utils._windowed_attention
    monkeypatch.setattr(mlx_utils, "_windowed_attention",
                        lambda *a: windows.append(a[-2]) or original(*a))

    def step():
        def loss(params):
            model.update(params)
            caches = mlx_utils._build_shared_kv_caches(model)
            return model(ids, cache=caches).logits.astype(mx.float32).mean()

        params = model.trainable_parameters()
        out = mx.compile(mx.value_and_grad(loss))(params)
        mx.eval(out)
        model.update(params)
        return out

    layer_class = type(model.model.layers[0])
    mlx_utils._patch_layer_class_for_gc(layer_class)
    try:
        dense = step()
        mlx_utils.acquire_mlx_training_patches()
        try:
            trained = step()
        finally:
            mlx_utils.release_mlx_training_patches()
    finally:
        mlx_utils._unpatch_layer_class_gc(layer_class)
    # Every sliding layer, in the forward and in its checkpoint recompute.
    assert windows == [512] * 2 * types.count("sliding_attention")
    (loss, grads), (ref_loss, ref_grads) = trained, dense
    assert mx.allclose(loss, ref_loss, rtol=1e-5)
    ref = dict(tree_flatten(ref_grads))
    for name, grad in tree_flatten(grads):
        assert (grad - ref[name]).abs().max() <= 1e-2 * ref[name].abs().max() + 1e-8, name


@metal_only
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_gelu_approx_keeps_stock_forward_with_finite_half_gradient(dtype):
    import math

    stock = mx.compile(lambda x: 0.5 * x * (1 + mx.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3))),
                       shapeless=True)
    mlx_utils.apply_gelu_approx_finite_grad()
    dt = getattr(mx, dtype)
    x = mx.concatenate([mx.linspace(-60000, 60000, 20001), mx.linspace(-12, 12, 200001)]).astype(dt)
    assert mx.array_equal(nn.gelu_approx(x), stock(x))
    assert mx.array_equal(nn.GELU(approx="precise")(x), stock(x))
    inside = mx.linspace(-9.9, 9.9, 20001).astype(dt)
    grad = lambda f, v, c=1.0: mx.grad(lambda a: (f(a).astype(mx.float32) * c).sum())(v)
    assert mx.array_equal(grad(nn.gelu_approx, inside), grad(stock, inside))
    for gelu in (nn.gelu_approx, nn.GELU(approx="precise")):
        for c in (1.0, 1000.0):
            g = grad(gelu, mx.array([1.0, 150.0, -150.0, 300.0, -60000.0], dtype=dt), c)
            assert g.tolist() == [grad(stock, mx.array([1.0], dtype=dt), c).item(), c, 0.0, c, 0.0]


@metal_only
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_gelu_approx_keeps_shapes_when_first_traced_inside_a_gradient(dtype):
    mlx_utils.apply_gelu_approx_finite_grad()
    dt = getattr(mx, dtype)
    geglu = mx.compile(lambda gate, x: nn.gelu_approx(gate) * x, shapeless=True)
    for ndim, f in ((5, nn.gelu_approx), (3, lambda x: geglu(x, x))):
        big, small = mx.ones((4,) + (2,) * (ndim - 1), dt), mx.ones((2,) * ndim, dt)
        # A constant input has no tracer; float16 keeps mlx's clipped body and so this failure.
        mx.grad(lambda w: (w * f(big).astype(mx.float32)).sum())(mx.array(1.0))
        assert f(small).shape == small.shape


@metal_only
def test_trainer_installs_gelu_approx_for_a_caller_built_model(monkeypatch, tmp_path):
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig

    activations = importlib.import_module("mlx.nn.layers.activations")
    other = mx.compile(lambda x: x, shapeless=True)
    monkeypatch.setattr(nn, "gelu_approx", other)
    monkeypatch.setattr(activations, "gelu_approx", other)
    MLXTrainer(nn.Linear(4, 4), None, [{"text": "a"}],
               args=MLXTrainingConfig(output_dir=str(tmp_path), report_to="none", max_steps=1))
    assert nn.gelu_approx is activations.gelu_approx is mlx_utils._MLX_GELU_APPROX_FINITE_GRAD


@metal_only
def test_gemma4_per_layer_input_gate_trains_finite_in_float16():
    import importlib
    import math

    config_module = importlib.import_module("mlx_vlm.models.gemma4.config")
    language = importlib.import_module("mlx_vlm.models.gemma4.language")
    mlx_utils.apply_gelu_approx_finite_grad()
    mx.random.seed(0)
    model = language.LanguageModel(config_module.TextConfig(
        num_hidden_layers=2, num_kv_shared_layers=0, sliding_window=64,
        layer_types=["sliding_attention", "full_attention"], hidden_size=64, head_dim=32, global_head_dim=64,
        num_attention_heads=2, num_key_value_heads=1, intermediate_size=128,
        hidden_size_per_layer_input=16, vocab_size=512, vocab_size_per_layer_input=512))
    model.set_dtype(mx.float16)
    gate = model.model.layers[1].per_layer_input_gate
    # Real Gemma 4 E4B gate inputs reach |x| ~150 in float16.
    gate.weight = (gate.weight * 400).astype(mx.float16)
    ids = mx.random.randint(0, 512, (1, 32))

    def loss(params):
        model.update(params)
        return model(ids).logits.astype(mx.float32).mean()

    value, grads = mx.value_and_grad(loss)(model.trainable_parameters())
    mx.eval(value, grads)
    assert math.isfinite(value.item())
    assert all(mx.all(mx.isfinite(g)).item() for _, g in tree_flatten(grads))


def _dataset(n=24):
    return [
        {"text": f"### Question: what is {i} plus {i}?\n### Answer: {2 * i}."}
        for i in range(n)
    ]


def _train(tmp_path, **config_overrides):
    model, tokenizer = FastMLXModel.from_pretrained(MODEL, max_seq_length=256)
    model = FastMLXModel.get_peft_model(model, random_state=3407, r=8, lora_alpha=16, lora_dropout=0)
    config = dict(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        max_steps=8,
        warmup_steps=2,
        learning_rate=5e-4,
        logging_steps=1,
        output_dir=str(tmp_path),
        seed=3407,
        report_to="none",
    )
    config.update(config_overrides)
    trainer = MLXTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=_dataset(),
        args=MLXTrainingConfig(**config),
    )
    trainer.train()
    return trainer


def _assert_history(trainer, min_steps):
    hist = trainer._train_loss_history
    assert len(hist) >= min_steps, f"only {len(hist)} logged losses"
    assert all(
        isinstance(l, float) and l == l and abs(l) != float("inf") for l in hist
    ), f"non-finite losses: {hist}"
    return hist


def _callback_batch():
    tokens = mx.array([[0, 1, 2, 3]], dtype=mx.int32)
    return tokens, mx.array([[0, 4]], dtype=mx.int32), tokens


def _callback_trainer(
    tmp_path,
    callbacks,
    max_steps=3,
    eval_steps=1,
    logging_steps=1,
    save_steps=0,
    with_eval=False,
):
    import mlx.nn as nn
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig

    class TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(8, 4)
            self.lm_head = nn.Linear(4, 8, bias=False)

        def __call__(self, input_ids):
            return self.lm_head(self.embed(input_ids))

    trainer = MLXTrainer(
        model=TinyLM(),
        tokenizer=None,
        train_dataset=[],
        eval_dataset=[{}] if (eval_steps or with_eval) else None,
        args=MLXTrainingConfig(
            max_steps=max_steps,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=1,
            learning_rate=1e-4,
            logging_steps=logging_steps,
            eval_steps=eval_steps,
            save_steps=save_steps,
            output_dir=str(tmp_path),
            use_cce=False,
            compile=False,
            gradient_checkpointing=False,
            report_to="none",
        ),
        callbacks=callbacks,
    )
    trainer._batches = [_callback_batch()]
    if eval_steps or with_eval:
        trainer._eval_batches_labeled = [_callback_batch()]
    trainer._saved = []
    trainer.save_model = lambda output_dir=None: trainer._saved.append(
        output_dir or trainer.args.output_dir
    )
    return trainer


@metal_only
def test_hf_callbacks_receive_mlx_trainer_lifecycle(tmp_path):
    from transformers import TrainerCallback

    class Recorder(TrainerCallback):
        def __init__(self):
            self.events, self.eval_metrics = [], None

        def on_init_end(self, args, state, control, **_kwargs):
            self.events.append(("init", state.global_step, args.eval_strategy))

        def on_train_begin(self, args, state, control, **kwargs):
            config = args.to_dict()
            assert config["output_dir"] == str(tmp_path)
            assert args.logging_dir == os.path.join(str(tmp_path), "runs")
            assert args.run_name == str(tmp_path)
            assert '"output_dir"' in args.to_json_string()
            self.events.append((
                "train_begin",
                state.global_step,
                kwargs["train_dataloader"] is not None,
            ))

        def on_step_begin(self, args, state, control, **_kwargs):
            self.events.append(("step_begin", state.global_step))

        def on_optimizer_step(self, args, state, control, **_kwargs):
            self.events.append(("optimizer", state.global_step))

        def on_step_end(self, args, state, control, **_kwargs):
            self.events.append(("step_end", state.global_step))

        def on_log(self, args, state, control, logs, **_kwargs):
            self.events.append(("log", state.global_step, "loss" in logs))

        def on_save(self, args, state, control, **_kwargs):
            self.events.append(("save", state.global_step))

        def on_train_end(self, args, state, control, **_kwargs):
            self.events.append(("train_end", state.global_step))

        def on_epoch_begin(self, args, state, control, **_kwargs):
            self.events.append(("epoch_begin", state.epoch))

        def on_epoch_end(self, args, state, control, **_kwargs):
            self.events.append(("epoch_end", state.epoch))

        def on_evaluate(self, args, state, control, metrics, **_kwargs):
            self.eval_metrics = dict(metrics)
            self.events.append(("eval", state.global_step))

    class ClassCallback(TrainerCallback):
        calls = []

        def on_train_begin(self, args, state, control, **_kwargs):
            type(self).calls.append(state.global_step)

    recorder = Recorder()
    ClassCallback.calls = []
    trainer = _callback_trainer(tmp_path, [recorder, ClassCallback])
    output = trainer.train()
    names = {event[0] for event in recorder.events}
    assert {
        "init", "train_begin", "optimizer", "step_end", "log", "eval",
        "train_end", "epoch_begin", "epoch_end",
    } <= names
    assert recorder.events[0] == ("init", 0, "steps")
    assert ("train_begin", 0, True) in recorder.events
    assert recorder.eval_metrics["eval_loss"] >= 0
    assert ClassCallback.calls == [0]
    assert trainer._saved == [str(tmp_path)]
    assert output.global_step == 3


@metal_only
def test_eval_reports_mean_token_accuracy_on_metal(tmp_path):
    from transformers import TrainerCallback
    from unsloth_zoo.mlx.utils import make_baseline_loss_fn

    class Recorder(TrainerCallback):
        metrics = None

        def on_evaluate(self, args, state, control, metrics, **_kwargs):
            self.metrics = dict(metrics)

    recorder = Recorder()
    trainer = _callback_trainer(tmp_path, [recorder], max_steps=1)
    trainer.train()
    _, ntoks, correct = make_baseline_loss_fn()(
        trainer.model, *_callback_batch(), return_correct=True,
    )
    expected = correct.item() / ntoks.item()
    assert 0.0 <= expected <= 1.0
    assert recorder.metrics["eval_mean_token_accuracy"] == pytest.approx(expected)


@metal_only
def test_hf_callback_on_save_only_fires_for_checkpoints(tmp_path, monkeypatch):
    from pathlib import Path
    from transformers import TrainerCallback
    import unsloth_zoo.mlx.trainer as mlx_trainer

    class SaveRecorder(TrainerCallback):
        def __init__(self):
            self.saves = []

        def on_save(self, args, state, control, **_kwargs):
            self.saves.append((state.global_step, Path(args.output_dir)))

    def fake_save_trainable_adapters(_model, output_dir):
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(
        mlx_trainer, "save_trainable_adapters", fake_save_trainable_adapters,
    )
    monkeypatch.setattr(mlx_trainer, "save_optimizer_state", lambda *_args: None)
    monkeypatch.setattr(mlx_trainer, "save_trainer_state", lambda *_args: None)

    callback = SaveRecorder()
    trainer = _callback_trainer(
        tmp_path, [callback], max_steps=1, eval_steps=0, save_steps=1,
    )
    trainer.train()

    assert callback.saves == [(1, tmp_path)]
    assert trainer._saved == [str(tmp_path)]


@metal_only
def test_hf_callback_control_can_stop_mlx_training(tmp_path):
    from transformers import TrainerCallback

    class StopAfterFirstStep(TrainerCallback):
        def __init__(self):
            self.events = []

        def on_step_end(self, args, state, control, **_kwargs):
            self.events.append(("step_end", state.global_step))
            control.should_training_stop = state.global_step == 1
            return control

        def on_epoch_end(self, args, state, control, **_kwargs):
            self.events.append(("epoch_end", state.global_step, state.epoch))

    callback = StopAfterFirstStep()
    output = _callback_trainer(tmp_path, [callback], max_steps=5, eval_steps=0).train()
    assert output.global_step == 1
    assert ("step_end", 1) in callback.events


@metal_only
def test_hf_callback_stop_allows_same_step_eval(tmp_path):
    from transformers import TrainerCallback

    class StopAndEval(TrainerCallback):
        def __init__(self):
            self.evals = []

        def on_step_end(self, args, state, control, **_kwargs):
            control.should_evaluate = True
            control.should_training_stop = True
            return control

        def on_evaluate(self, args, state, control, metrics, **_kwargs):
            self.evals.append((state.global_step, metrics["eval_loss"]))

    callback = StopAndEval()
    output = _callback_trainer(
        tmp_path,
        [callback],
        max_steps=1,
        eval_steps=0,
        with_eval=True,
    ).train()

    assert output.global_step == 1
    assert len(callback.evals) == 1
    assert callback.evals[0][0] == 1


@metal_only
def test_hf_callback_add_remove_pop_support_class_and_instance(tmp_path):
    from transformers import TrainerCallback

    class ClassCallback(TrainerCallback):
        pass

    class InstanceCallback(TrainerCallback):
        pass

    trainer = _callback_trainer(tmp_path, [])
    instance = InstanceCallback()

    trainer.add_callback(ClassCallback)
    trainer.add_callback(instance)
    assert any(isinstance(cb, ClassCallback) for cb in trainer.callback_handler.callbacks)
    assert instance in trainer.callback_handler.callbacks

    removed_class = trainer.pop_callback(ClassCallback)
    assert isinstance(removed_class, ClassCallback)
    assert not any(isinstance(cb, ClassCallback) for cb in trainer.callback_handler.callbacks)

    trainer.remove_callback(instance)
    assert instance not in trainer.callback_handler.callbacks

    assert trainer.pop_callback(ClassCallback) is None
    trainer.remove_callback(instance)


@metal_only
def test_hf_callback_control_can_force_log_and_eval(tmp_path):
    from transformers import TrainerCallback

    class RequestLogAndEval(TrainerCallback):
        def __init__(self):
            self.logs, self.evals = [], []

        def on_step_end(self, args, state, control, **_kwargs):
            if state.global_step == 1:
                control.should_log = True
                control.should_evaluate = True
            return control

        def on_log(self, args, state, control, logs, **_kwargs):
            self.logs.append((state.global_step, dict(logs)))

        def on_evaluate(self, args, state, control, metrics, **_kwargs):
            self.evals.append((state.global_step, dict(metrics)))

    callback = RequestLogAndEval()
    _callback_trainer(
        tmp_path,
        [callback],
        max_steps=2,
        eval_steps=0,
        logging_steps=0,
        with_eval=True,
    ).train()

    assert any(step == 1 and "loss" in logs for step, logs in callback.logs)
    assert callback.evals and callback.evals[0][0] == 1
    assert "eval_loss" in callback.evals[0][1]


@metal_only
def test_hf_eval_callbacks_see_prior_best_metric(tmp_path):
    from transformers import TrainerCallback

    class BestMetricRecorder(TrainerCallback):
        def __init__(self):
            self.best_before_eval = []

        def on_evaluate(self, args, state, control, metrics, **_kwargs):
            self.best_before_eval.append(state.best_metric)

    callback = BestMetricRecorder()
    trainer = _callback_trainer(tmp_path, [callback], max_steps=2, eval_steps=1)
    eval_losses = iter((2.0, 3.0))

    def fake_evaluate(_eval_batches, _loss_fn, is_vlm=False):
        loss = next(eval_losses)
        trainer._last_eval_metrics = {
            "eval_loss": loss,
            "eval_perplexity": 1.0,
        }
        return loss, 1.0

    trainer._evaluate = fake_evaluate
    trainer.train()

    assert callback.best_before_eval == [None, 2.0]
    assert trainer.state.best_metric == 2.0
    assert trainer.state.best_global_step == 1


@metal_only
def test_mlx_trainer_import_keeps_torch_unloaded():
    import subprocess
    import sys
    from pathlib import Path

    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    env.pop("UNSLOTH_FORCE_GPU_PATH", None)  # it switches MLX mode off, and only MLX mode does without torch
    code = (
        "import sys; "
        "import unsloth_zoo.mlx.trainer; "
        "raise SystemExit(1 if 'torch' in sys.modules else 0)"
    )
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


@metal_only
def test_lora_sft_cce_default_clip(tmp_path):
    trainer = _train(tmp_path, use_cce=True)
    hist = _assert_history(trainer, min_steps=8)
    assert hist[-1] < hist[0], f"loss did not improve: {hist}"
    saved = glob.glob(os.path.join(str(tmp_path), "**", "*.safetensors"), recursive=True)
    assert saved, "no adapter safetensors saved at end of training"


@metal_only
def test_lora_sft_baseline_loss_value_clip(tmp_path):
    trainer = _train(
        tmp_path,
        use_cce=False,
        max_grad_value=0.5,
        max_steps=4,
    )
    _assert_history(trainer, min_steps=4)


_NormTok = type("Tok", (), {"pad_token_id": 0, "eos_token_id": 0})


def _cce_text_model(rows, dim, *, quantized, lora=False, calls=None, softcap=0.0, kept=None):
    from types import SimpleNamespace
    from mlx_lm.tuner.lora import LoRALinear
    from unsloth_zoo.mlx.cce.runtime_cce import _apply_softcap

    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(rows, dim)

        def __call__(self, ids):
            if calls is not None:
                calls.append("backbone")
            return self.embed_tokens(ids)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Backbone()
            self.lm_head = LoRALinear(dim, 8192, r=8, scale=2.0) if lora else nn.Linear(dim, 8192, bias=False)
            base = self.lm_head.linear if lora else self.lm_head
            if lora and (softcap or dim > 1024):
                dtype = mx.float16 if softcap and not quantized else mx.bfloat16
                self.model.set_dtype(dtype)
                base.set_dtype(dtype)
                self.model.embed_tokens.weight *= 50 if softcap else 1
                if softcap and not quantized:
                    self.model.embed_tokens.weight = mx.full((rows, dim), 200, dtype=dtype)
                    base.weight = mx.full((8192, dim), 200, dtype=dtype)
                    base.bias = mx.full((8192,), -40000 * dim, dtype=mx.float32)
            if quantized:
                base = nn.QuantizedLinear.from_linear(base)
            if lora or quantized:
                base.freeze()
            if lora:
                self.lm_head.linear = base
                self.lm_head.lora_b = mx.random.normal((8, 8192)) * 0.02
            else:
                self.lm_head = base
            self.args = SimpleNamespace(tie_word_embeddings=False, final_logit_softcapping=softcap)
            self.config = SimpleNamespace(unpadded_vocab_size=kept)

        def __call__(self, ids):
            if calls is not None:
                calls.append("model")
            return _apply_softcap(self.lm_head(self.model(ids)), softcap)[..., :kept]

    return Model()


@metal_only
@pytest.mark.parametrize("quantized", [False, True])
def test_cce_compacts_finite_supervision_with_one_trace(monkeypatch, quantized):
    import numpy as np
    from types import SimpleNamespace
    from mlx.utils import tree_flatten

    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(2053, 64)

        def __call__(self, ids):
            return self.embed_tokens(ids)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Backbone()
            self.lm_head = nn.Linear(64, 8192, bias=False)
            self.args = SimpleNamespace(tie_word_embeddings=False)
            if quantized:
                self.lm_head = nn.QuantizedLinear.from_linear(self.lm_head)
                self.lm_head.freeze()

    rows = []
    for row in range(4):
        labels = np.full(513, -100, dtype=np.int64)
        positions = np.arange(20 + row, 513, 11 + row)
        labels[positions] = (positions * 17 + row) % 2048
        labels[1] = 7
        rows.append(_FiniteTextRow(
            tuple(range(row * 513, (row + 1) * 513)), offset=10, labels=tuple(labels),
        ))
    plan = FiniteTextBatchPlan(rows, [(0, 1), (2, 3)], max_seq_length=513, pad_id=0)
    plan.configure_cce_compaction()
    kernel_rows = []
    original = mlx_utils._get_runtime_cce

    def factory(**kwargs):
        runtime = original(**kwargs)

        def record(hidden, *args):
            kernel_rows.append(hidden.shape[0])
            return runtime(hidden, *args)

        return record

    monkeypatch.setattr(mlx_utils, "_get_runtime_cce", factory)
    mx.random.seed(853)
    model = Model()
    loss_fn = mlx_utils.make_cce_loss_fn(model)
    assert loss_fn._unsloth_cce_compaction
    grad = nn.value_and_grad(model, loss_fn)
    compiled = mx.compile(lambda *batch: grad(model, *batch), inputs=model.state, outputs=model.state)
    for index in range(2):
        batch = plan[index]
        prepared = plan.prepare_cce_batch(index, batch)
        assert prepared[3].shape == (256,)
        assert mx.any(prepared[3] >= 512).item()
        reference = grad(model, *batch)
        kernel_rows.clear()
        actual = compiled(*prepared)
        mx.eval(reference, actual)
        assert kernel_rows == ([256] if index == 0 else [])
        assert actual[0][0].item() == pytest.approx(reference[0][0].item(), abs=3e-5)
        assert actual[0][1].item() == reference[0][1].item()
        for (_, expected), (_, got) in zip(tree_flatten(reference[1]), tree_flatten(actual[1])):
            assert mx.allclose(expected, got, atol=2e-5, rtol=2e-4).item()
    plan.configure_cce_compaction(False)
    assert plan.prepare_cce_batch(1, batch) is batch


@metal_only
@pytest.mark.parametrize("quantized", [False, True])
def test_dft_cce_loss_matches_trl_and_leaves_nll_alone(quantized):
    def trl_dft(model, ids, lengths):
        steps = mx.arange(1, ids.shape[1])
        mask = (steps >= lengths[:, 0:1]) & (steps < lengths[:, 1:])
        logps = -nn.losses.cross_entropy(model(ids[:, :-1]).astype(mx.float32), ids[:, 1:], reduction="none")
        return (-mx.stop_gradient(mx.exp(logps)) * logps * mask).sum() / mask.sum(), mask.sum()

    mx.random.seed(331)
    model = _cce_text_model(2053, 64, quantized=quantized)
    ids, lengths = mx.random.randint(0, 2053, (2, 65)), mx.array([[0, 65], [3, 40]], dtype=mx.int32)
    dft = mlx_utils.make_cce_loss_fn(model, loss_type="dft")
    results = [nn.value_and_grad(model, fn)(model, ids, lengths) for fn in (
        trl_dft, dft, mlx_utils.make_cce_loss_fn(model), make_baseline_loss_fn(),
    )]
    mx.eval(results)
    (want, want_grad), (got, got_grad), (nll, nll_grad), (dense, dense_grad) = results
    assert dft._unsloth_cce_backend == "runtime-cce" and got[1].item() == want[1].item()
    assert got[0].item() == pytest.approx(want[0].item(), rel=1e-4)
    assert nll[0].item() == pytest.approx(dense[0].item(), rel=1e-4)
    assert abs(nll[0].item() - got[0].item()) > 1e-3
    for expected, actual in ((want_grad, got_grad), (dense_grad, nll_grad)):
        for (name, a), (_, b) in zip(tree_flatten(expected), tree_flatten(actual)):
            # dft gradients are ~1/V of nll's, so the absolute tolerance must scale with them.
            scale = mx.abs(a).max().item()
            assert scale > 0 and mx.allclose(a, b, atol=1e-3 * scale, rtol=1e-3).item(), name


# Ternary Bonsai 2 packs, from mlx-vlm and (0.32+) mlx-lm.
_HADAMARD_PACKS = pytest.mark.parametrize("pack_module", [
    "mlx_vlm.models.prism_hadamard_qwen35.prism_hadamard_qwen35", "mlx_lm.models.prism_hadamard_qwen35",
], ids=["mlx_vlm", "mlx_lm"])


@metal_only
@_HADAMARD_PACKS
def test_cce_rotates_hidden_states_into_a_hadamard_packed_head(monkeypatch, pack_module):
    pack = pytest.importorskip(pack_module)
    rotate = getattr(pack, "hadamard_transform", None) or pack.hadamard_rotate
    from unsloth_zoo.mlx import preference
    mx.random.seed(611)
    model = _cce_text_model(2053, 1024, quantized=True)
    head = pack.HadamardQuantizedLinear(1024, 8192, 512)
    head.signs = mx.where(mx.random.uniform(shape=(1024,)) < 0.5, -1.0, 1.0)
    rotated = rotate(mx.random.normal((8192, 1024)) * 0.05, 512, head.signs)
    head.weight, scales, biases = mx.quantize(rotated, group_size=128, bits=2)
    head.scales, head.biases = scales.astype(mx.float16), biases.astype(mx.float16)
    model.lm_head = head
    ids = mx.random.randint(0, 2053, (2, 65))
    lengths = mx.array([[0, 65], [0, 40]], dtype=mx.int32)
    want = nn.value_and_grad(model, make_baseline_loss_fn())(model, ids, lengths)
    loss_fn = mlx_utils.make_cce_loss_fn(model)
    assert loss_fn._unsloth_cce_backend == "runtime-cce"
    got = nn.value_and_grad(model, loss_fn)(model, ids, lengths)
    mx.eval(want, got)
    assert got[0][0].item() == pytest.approx(want[0][0].item(), rel=1e-4)
    for (_, expected), (_, actual) in zip(tree_flatten(want[1]), tree_flatten(got[1])):
        assert mx.allclose(expected, actual, atol=1e-5, rtol=1e-3).item()
    score = preference._make_preference_cce_scorer(model)
    supervised = mx.arange(64)[None] < lengths[:, 1:] - 1
    ce, _ = score(model, ids, supervised, differentiated=False)
    logits = model(ids[:, :-1]).astype(mx.float32)
    dense = nn.losses.cross_entropy(logits, ids[:, 1:], reduction="none")
    assert mx.allclose(ce, dense * supervised, atol=1e-4, rtol=1e-4).item()
    model.get_input_embeddings = lambda *args, **kwargs: None
    monkeypatch.setattr(mlx_utils, "_vlm_cce_forward", lambda m, b, **kwargs: (
        m.model(b["input_ids"][:, :-1]), b["input_ids"][:, 1:], mx.array(b["input_ids"][:, 1:].size)))
    vlm_loss = mlx_utils.make_vlm_cce_loss_fn(model)
    assert vlm_loss._unsloth_cce_backend == "runtime-cce"
    assert vlm_loss(model, {"input_ids": ids})[0].item() == pytest.approx(dense.mean().item(), rel=1e-4)


@metal_only
@pytest.mark.parametrize("vlm", [False, True])
@pytest.mark.parametrize("own_knob", [False, True])
def test_cce_reads_the_logit_softcap_from_the_text_config(monkeypatch, vlm, own_knob):
    # Inkling 2 caps only in text config; Gemma 4 disables via a None model knob despite config.
    from types import SimpleNamespace

    mx.random.seed(0)
    calls = []
    model = _cce_text_model(2053, 64, quantized=False, softcap=0.0 if own_knob else 2.0, calls=calls)
    model.args = SimpleNamespace(tie_word_embeddings=False)
    model.config = SimpleNamespace(final_logit_softcapping=2.0)
    if own_knob:
        model.final_logit_softcapping = None
    model.model.embed_tokens.weight *= 20  # logits well past the cap
    ids = mx.random.randint(0, 2053, (1, 65))
    logits = model(ids[:, :-1]).astype(mx.float32)
    dense = nn.losses.cross_entropy(logits, ids[:, 1:], reduction="mean").item()
    if vlm:
        model.get_input_embeddings = lambda *args, **kwargs: None
        monkeypatch.setattr(mlx_utils, "_vlm_cce_forward", lambda m, b, **kwargs: (
            m.model(b["input_ids"][:, :-1]), b["input_ids"][:, 1:], mx.array(b["input_ids"][:, 1:].size)))
        loss_fn = mlx_utils.make_vlm_cce_loss_fn(model)
        run = lambda: loss_fn(model, {"input_ids": ids})[0]
    else:
        loss_fn = mlx_utils.make_cce_loss_fn(model)
        run = lambda: loss_fn(model, ids, mx.array([[0, 65]], dtype=mx.int32))[0]
    assert loss_fn._unsloth_cce_backend == "runtime-cce"
    calls.clear()
    assert run().item() == pytest.approx(dense, rel=1e-4)
    assert "model" not in calls


def _tiny_language_model(family):
    if family == "inkling":
        config = dict(
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=32, swa_num_attention_heads=2,
            swa_num_key_value_heads=1, swa_head_dim=32, dense_mlp_idx=1, dense_intermediate_size=64, intermediate_size=32,
            n_routed_experts=4, num_experts_per_tok=2, unpadded_vocab_size=500, logits_mup_width_multiplier=16.0,
        )
    else:
        config = dict(
            num_hidden_layers=2, compress_ratios=[128, -2], intermediate_size=64, num_attention_heads=2, head_dim=64,
            q_lora_rank=16, kv_lora_rank=16, qk_rope_head_dim=32, o_groups=2, o_lora_rank=16, index_n_heads=2,
            hybrid_mla_num_attention_heads=2, hybrid_mla_q_lora_rank=16, hybrid_mla_kv_lora_rank=16,
            hybrid_mla_qk_nope_head_dim=16, hybrid_mla_qk_rope_head_dim=16, hybrid_mla_v_head_dim=16, index_head_dim=16,
            moe_intermediate_size=32, moe_latent_size=32, n_routed_experts=4, num_experts_per_tok=2,
        )
    module = pytest.importorskip(f"mlx_vlm.models.{family}.language")
    model = module.LanguageModel(module.ModelConfig(hidden_size=64, vocab_size=512, **config))
    if family != "inkling":
        model.multimax.multimax_ranges = mx.array([15.625, 15.9375, 8.75, 0.3671875])
        model.multimax.multimax_ts = mx.array([-0.1337890625, 0.279296875, -0.09765625, -0.0301513671875])
    return model


@pytest.mark.parametrize("family", ["inkling", "ernie5_5_moe"])
def test_the_fast_losses_apply_what_the_model_does_after_its_head(family):
    nn = pytest.importorskip("mlx.nn")
    from mlx_simulation import mlx_is_simulated

    if mlx_is_simulated():
        pytest.skip("needs real MLX")
    from unsloth_zoo.mlx import distill, preference, utils as mlx_utils

    mx.random.seed(0)
    model = _tiny_language_model(family)
    ids = mx.random.randint(0, 500, (1, 33))
    model.lm_head.weight *= 3 / mx.sqrt(mx.var(model(ids).logits))  # logits spread as a trained model's
    logits = model(ids[:, :-1]).logits.astype(mx.float32)
    dense = nn.losses.cross_entropy(logits, ids[:, 1:], reduction="none")
    text_loss = mlx_utils.make_cce_loss_fn(model)
    loss = text_loss(model, ids, mx.array([[0, 33]], dtype=mx.int32))[0]
    assert loss.item() == pytest.approx(dense.mean().item(), rel=1e-4)
    assert (text_loss._unsloth_cce_backend == "baseline-fallback") is (family != "inkling")
    model.get_input_embeddings = lambda input_ids, *args, **kwargs: model.model.embed(input_ids)
    vlm_loss = mlx_utils.make_vlm_cce_loss_fn(model)
    score, spec = preference._make_preference_cce_scorer(model), distill._gkd_head_spec(model)
    if family != "inkling":
        assert vlm_loss._unsloth_cce_backend == "baseline-fallback" and score is None and spec is None
        return
    loss = vlm_loss(model, {"input_ids": ids, "attention_mask": mx.ones_like(ids)})[0]
    assert vlm_loss._unsloth_cce_backend != "baseline-fallback" and loss.item() == pytest.approx(dense.mean().item(), rel=1e-4)
    scored = score(model, ids, mx.ones(dense.shape, dtype=mx.bool_), differentiated=False)[0]
    assert mx.allclose(scored, dense, rtol=1e-4, atol=1e-4).item()
    rows, head = distill._head_inputs(model, spec, ids[:, :-1])
    assert mx.allclose(distill._project(rows, head, spec)[0], logits, rtol=1e-4, atol=1e-4).item()


@metal_only
@pytest.mark.parametrize("head", ["dense", "quantized", "lora"])
def test_cce_scores_only_the_head_rows_the_forward_keeps(monkeypatch, head):
    # Inkling 2 pads its head past the vocabulary and slices logits to unpadded_vocab_size.
    from unsloth_zoo.mlx import preference

    mx.random.seed(0)
    lora = head == "lora"
    calls = []
    model = _cce_text_model(2049, 1024 if lora else 64, quantized=head == "quantized", lora=lora, calls=calls,
                            kept=2049)
    tokens = 2048 if lora else 64
    # The last kept row is a target: scoring one row too few drops it.
    ids = mx.concatenate([mx.random.randint(0, 2049, (1, tokens)), mx.array([[2048]])], axis=1)
    lengths = mx.array([[0, tokens + 1]], dtype=mx.int32)
    want = nn.value_and_grad(model, make_baseline_loss_fn())(model, ids, lengths)
    loss_fn = mlx_utils.make_cce_loss_fn(model)
    loss_fn = getattr(loss_fn, "_unsloth_compiled_loss_fn", loss_fn)
    assert loss_fn._unsloth_cce_backend == ("runtime-cce-lora-head" if lora else "runtime-cce")
    calls.clear()
    got = nn.value_and_grad(model, loss_fn)(model, ids, lengths)
    mx.eval(want, got)
    assert "model" not in calls
    assert got[0][0].item() == pytest.approx(want[0][0].item(), rel=1e-4)
    for (_, expected), (_, actual) in zip(tree_flatten(want[1]), tree_flatten(got[1])):
        assert mx.allclose(expected, actual, atol=1e-5, rtol=1e-3).item()
    if lora:
        return
    logits = model(ids[:, :-1]).astype(mx.float32)
    dense = nn.losses.cross_entropy(logits, ids[:, 1:], reduction="none")
    score = preference._make_preference_cce_scorer(model)
    ce, sums = score(model, ids, mx.ones(dense.shape, dtype=mx.bool_), differentiated=False)
    assert score.vocab == 2049
    assert mx.allclose(ce, dense, atol=1e-4, rtol=1e-4).item()
    assert mx.allclose(sums, logits.sum(-1), atol=1e-2, rtol=1e-4).item()
    model.get_input_embeddings = lambda *args, **kwargs: None
    monkeypatch.setattr(mlx_utils, "_vlm_cce_forward", lambda m, b, **kwargs: (
        m.model(b["input_ids"][:, :-1]), b["input_ids"][:, 1:], mx.array(b["input_ids"][:, 1:].size)))
    vlm_loss = mlx_utils.make_vlm_cce_loss_fn(model)
    assert vlm_loss._unsloth_cce_backend == "runtime-cce"
    assert vlm_loss(model, {"input_ids": ids})[0].item() == pytest.approx(dense.mean().item(), rel=1e-4)


@metal_only
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("softcap", [0.0, 7.0])
def test_frozen_dense_cce_preserves_gradients_with_lower_peak(monkeypatch, compiled, softcap):
    import gc
    from unsloth_zoo.mlx.cce import runtime_cce
    from unsloth_zoo.mlx.cce.runtime_cce import make_chunked_cross_entropy_loss

    stored, forward = [], runtime_cce._forward_with_hidden_gradient
    monkeypatch.setattr(runtime_cce, "_forward_with_hidden_gradient",
                        lambda *args, **kwargs: (out := forward(*args, **kwargs), stored.append(out[1].dtype))[0])

    mx.random.seed(719)
    hidden = (mx.random.normal((256, 128)) * 0.2).astype(mx.bfloat16)
    weight = (mx.random.normal((8192, 128)) * 0.1).astype(mx.bfloat16)
    targets = mx.where(mx.arange(256) % 5 == 0, -100, mx.arange(256) * 29)
    cotangent = mx.where(mx.arange(256) % 2 == 0, 1.0, -0.5)
    mx.eval(hidden, weight, targets, cotangent)
    functions = []
    for frozen, precompute in ((False, False), (True, False), (True, True)):
        runtime, _ = make_chunked_cross_entropy_loss(
            chunk_size=2048, weight_is_frozen=frozen, logit_softcap=softcap,
            precompute_hidden_gradient=precompute,
        )
        def loss(h, runtime=runtime):
            return (runtime(h, weight, targets) * cotangent).sum()
        grad = mx.value_and_grad(loss)
        functions.append(mx.compile(grad) if compiled else grad)
    expected, actual, precomputed = [fn(hidden) for fn in functions]
    reference, _ = make_chunked_cross_entropy_loss(chunk_size=2048, logit_softcap=softcap)
    exact = mx.grad(lambda h: (reference(h, weight.astype(mx.float32), targets) * cotangent).sum())(
        hidden.astype(mx.float32)
    )
    mx.eval(expected, actual, precomputed, exact)
    for left, right in zip(expected, actual):
        assert mx.array_equal(left, right).item()
    assert mx.array_equal(precomputed[0], expected[0]).item()
    assert mx.allclose(precomputed[1].astype(mx.float32), exact, atol=2e-3, rtol=0).item()
    # Held until the backward, the gradient is stored at the hidden dtype.
    assert stored == [mx.bfloat16]
    assert mx.all(actual[1][::5] == 0).item()
    assert mx.any(actual[1][1:] > 0).item() and mx.any(actual[1][1:] < 0).item()
    del expected, actual, precomputed, exact, left, right
    # Head-only peaks cover the release; precompute saves memory only across a compiled model step.
    peaks = []
    for fn in functions[:2]:
        gc.collect()
        mx.synchronize()
        mx.clear_cache()
        resident = mx.get_active_memory()
        mx.reset_peak_memory()
        result = fn(hidden)
        mx.eval(result)
        peaks.append(mx.get_peak_memory() - resident)
        del result
    assert peaks[1] < peaks[0]


@metal_only
@pytest.mark.parametrize("quantized", [False, True])
def test_compiled_update_reuses_parameter_and_moment_buffers(quantized):
    import gc
    import weakref
    from unsloth_zoo.mlx.optimizers_quantized import QuantizedMomentAdamW

    shape = (2048, 8192)
    leaf = shape[0] * shape[1] * 2
    results, peaks = [], []
    for trainer_built in (False, True):
        mx.random.seed(3)
        params = {"w": (mx.random.normal(shape) * 0.02).astype(mx.bfloat16)}
        grads = [(mx.random.normal(shape) * 1e-3).astype(mx.bfloat16) for _ in range(3)]
        if trainer_built:
            trainer = MLXTrainer.__new__(MLXTrainer)
            trainer.args = MLXTrainingConfig(
                optim="adamw_8bit" if quantized else "adamw", learning_rate=1e-3,
                lr_scheduler_type="constant", warmup_steps=0, weight_decay=0.0,
            )
            opt = trainer._build_optimizer(total_steps=3)
        else:
            cls = QuantizedMomentAdamW if quantized else optim.AdamW
            opt = cls(learning_rate=1e-3, weight_decay=0.0, bias_correction=True)
        opt.init(params)
        state = [params, opt.state]
        step = mx.compile(lambda g: params.update(opt.apply_gradients({"w": g}, params)),
                          inputs=state, outputs=state)
        mx.eval(state, grads)
        for g in grads:
            gc.collect()
            mx.synchronize()
            resident = mx.get_active_memory()
            mx.reset_peak_memory()
            step(g)
            mx.eval(state)
            mx.synchronize()
        peaks.append(mx.get_peak_memory() - resident)
        results.append(tree_flatten(state))
    for (name, left), (_, right) in zip(*results):
        assert mx.array_equal(left, right).item(), name
    assert peaks[0] >= 3 * leaf
    if quantized:
        # 8-bit m is repacked either way; only the parameter is donated.
        assert peaks[1] <= peaks[0] - leaf
    else:
        assert peaks[1] < leaf / 8
    released = weakref.ref(trainer._build_optimizer(total_steps=3))
    assert released() is None


@metal_only
def test_layer_ordered_update_frees_gradients_during_backward():
    import gc
    from unsloth_zoo.mlx.trainer import _async_eval_by_layer, _donate_optimizer_state

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Linear(2048, 2048, bias=False)
            self.layers = [nn.Linear(2048, 2048, bias=False) for _ in range(16)]

        def __call__(self, x):
            x = self.embed(x)
            for layer in self.layers:
                def block(params, x, layer=layer):
                    layer.update(params)
                    return x + nn.gelu(layer(x))
                x = mx.checkpoint(block)(layer.trainable_parameters(), x)
            return x

    results, peaks = [], []
    for ordered in (False, True):
        mx.random.seed(5)
        model = Net()
        model.set_dtype(mx.bfloat16)
        opt = _donate_optimizer_state(optim.AdamW(learning_rate=1e-3, weight_decay=0.0))
        opt.init(model.trainable_parameters())
        grad_fn = nn.value_and_grad(model, lambda m, x: m(x).astype(mx.float32).square().mean())
        state = [model.state, opt.state]

        def step(x):
            loss, grads = grad_fn(model, x)
            opt.update(model, grads)
            return loss

        step = mx.compile(step, inputs=state, outputs=state)
        xs = [mx.random.normal((4096, 2048)).astype(mx.bfloat16) for _ in range(3)]
        mx.eval(state, xs)
        for x in xs:
            gc.collect()
            mx.synchronize()
            resident = mx.get_active_memory()
            mx.reset_peak_memory()
            loss = step(x)
            if ordered:
                _async_eval_by_layer(model.trainable_parameters(), "layers.")
            mx.eval(loss, state)
            mx.synchronize()
        peaks.append(mx.get_peak_memory() - resident)
        results.append(tree_flatten(state))
    for (name, left), (_, right) in zip(*results):
        assert mx.array_equal(left, right).item(), name
    layer_grads = 16 * 2048 * 2048 * 2
    # The 1.5-layer margin fails if only half the layers are freed in order.
    assert peaks[1] <= peaks[0] - 1.5 * layer_grads


@metal_only
def test_trainer_schedules_the_update_layer_by_layer(monkeypatch, tmp_path):
    from unsloth_zoo.mlx import trainer as trainer_module

    calls, schedule = [], trainer_module._async_eval_by_layer

    def spy(tree, prefix):
        if created:  # the first step's state must already be allocated
            before = mx.get_active_memory()
            mx.eval(created)
            unallocated.append(mx.get_active_memory() - before)
            created.clear()
        params = tree_flatten(model.trainable_parameters())
        is_params = all(a is b for (_, a), (_, b) in zip(tree_flatten(tree), params))
        calls.append((tree, prefix, is_params))
        schedule(tree, prefix)

    monkeypatch.setattr(trainer_module, "_async_eval_by_layer", spy)
    in_trace, created, unallocated, build = [], [], [], MLXTrainer._build_optimizer

    def build_spy(self, total_steps):
        optimizer = build(self, total_steps)
        init = optimizer.init

        def init_spy(parameters):
            try:
                mx.eval(tree_flatten(parameters)[0][1])
                in_trace.append(False)
            except ValueError:
                in_trace.append(True)
            init(parameters)
            created.extend(a for _, a in tree_flatten(optimizer.state) if a.size > 1)

        optimizer.init = init_spy
        return optimizer

    monkeypatch.setattr(MLXTrainer, "_build_optimizer", build_spy)
    model, tokenizer = FastMLXModel.from_pretrained(
        str(_tiny_base(tmp_path / "base")), load_in_4bit=False, max_seq_length=64,
        full_finetuning=True,
    )
    MLXTrainer(model=model, tokenizer=tokenizer, train_dataset=_dataset(8), args=MLXTrainingConfig(
        per_device_train_batch_size=2, gradient_accumulation_steps=2, max_steps=2,
        output_dir=str(tmp_path / "out"), report_to="none",
    )).train()
    # Optimizer state is created before, not inside, the first compiled step.
    assert in_trace == [False] and unallocated == [0]
    assert {prefix for _, prefix, _ in calls} == {"model.layers."}
    # Accumulation substeps schedule the accumulated gradient, update steps the parameters.
    assert [is_params for _, _, is_params in calls] == [False, True, False, True]
    trainable = {name for name, _ in tree_flatten(model.trainable_parameters())}
    for tree, _, _ in calls:
        assert {name for name, _ in tree_flatten(tree)} == trainable


@metal_only
def test_trainer_compiled_step_uses_lora_head_cce(monkeypatch, tmp_path):
    calls = []
    factory = mlx_utils._make_text_lora_cce_loss_fn

    def recording(*args, **kwargs):
        loss = factory(*args, **kwargs)

        def record(model, *batch):
            calls.append(len(batch))
            return loss(model, *batch)

        return record

    monkeypatch.setattr(mlx_utils, "_make_text_lora_cce_loss_fn", recording)
    mx.random.seed(919)
    model = _cce_text_model(2049, 1024, quantized=False, lora=True)
    ids = tuple(range(2049))
    labels = tuple(i if i % 10 == 0 else -100 for i in ids)
    trainer = MLXTrainer(model=model, tokenizer=None, train_dataset=[], args=MLXTrainingConfig(
        max_steps=1, per_device_train_batch_size=1, gradient_accumulation_steps=1,
        learning_rate=1e-4, logging_steps=1, save_steps=0, output_dir=str(tmp_path),
        compile=True, gradient_checkpointing=False, report_to="none",
    ))
    trainer._batches = FiniteTextBatchPlan(
        [_FiniteTextRow(ids, offset=0, labels=labels)], [(0,)], max_seq_length=2049, pad_id=0,
    )
    trainer.save_model = lambda output_dir=None: None
    trainer.train()
    assert calls == [3]


@metal_only
def test_lora_head_cce_without_metal_keeps_baseline(monkeypatch):
    model = _cce_text_model(2049, 1024, quantized=False, lora=True)
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    loss = mlx_utils.make_cce_loss_fn(model)
    assert not hasattr(loss, "_unsloth_compiled_loss_fn")


@metal_only
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("tokens, softcap, dim, promoted", [(128, 0.0, 1024, False), (2048, 0.0, 1024, False), (2048, 5.0, 1024, False), (2048, 0.0, 4096, False), (2048, 0.0, 4096, True)])
def test_lora_head_cce_live_gradients_and_early_fallback(quantized, tokens, softcap, dim, promoted):
    calls = []
    low_precision = softcap > 0 or (dim > 1024 and not promoted)
    mx.random.seed(917)
    model = _cce_text_model(2049, dim, quantized=quantized, lora=True, calls=calls, softcap=softcap)
    if promoted:
        model.model.embed_tokens.weight = model.model.embed_tokens.weight.astype(mx.float32)
    ids = mx.arange(tokens + 1, dtype=mx.int32)[None, :]
    labels = mx.where(ids % 5 == 0, -100, ids)
    batch = (ids, mx.array([[0, tokens + 1]], dtype=mx.int32), labels)
    loss = mlx_utils.make_cce_loss_fn(model)
    grad = nn.value_and_grad(model, getattr(loss, "_unsloth_compiled_loss_fn", loss))
    compiled = mx.compile(lambda *b: grad(model, *b), inputs=model.state, outputs=model.state)
    native_loss = make_baseline_loss_fn()
    reference = nn.value_and_grad(model, lambda m, *b: native_loss(lambda ids: m(ids).astype(mx.float32), *b))
    first_loss = None
    for iteration in range(2):
        calls.clear()
        actual = compiled(*batch)
        mx.eval(actual)
        assert calls == ([] if iteration else (["model", "backbone"] if tokens == 128 else ["backbone"]))
        expected = reference(model, *batch)
        mx.eval(expected)
        assert actual[0][1].item() == expected[0][1].item()
        assert actual[0][0].item() == pytest.approx(expected[0][0].item(), abs=(0.005 if low_precision else 1e-5) if tokens > 128 else 0, rel=0)
        for (_, want), (_, got) in zip(tree_flatten(expected[1]), tree_flatten(actual[1])):
            assert (mx.allclose(want, got, atol=2e-5 if low_precision else 2e-6, rtol=0.02 if low_precision else 2e-4) if tokens > 128 else mx.array_equal(want, got)).item()
        for key in ("lora_a", "lora_b"):
            assert mx.any(actual[1]["lm_head"][key] != 0).item()
        if iteration:
            assert actual[0][0].item() != first_loss
        first_loss = actual[0][0].item()
        model.lm_head.lora_a = model.lm_head.lora_a * 2.0
        model.lm_head.lora_b = model.lm_head.lora_b * 3.0


def _norm_model(seed=77, dtype=None):
    class _TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(32, 4)
            self.proj = nn.Linear(4, 32, bias=False)
            self._config = {"model_type": "tiny"}

        def __call__(self, input_ids):
            return self.proj(self.embed(input_ids))

    mx.random.seed(seed)
    model = _TinyLM()
    if dtype is not None:
        model.set_dtype(dtype)
    mx.eval(model.parameters())
    return model


def _norm_batches(count):
    # A CPU batch plan (not a raw list) keeps compiled runs compile-eligible.
    rows = ([1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 11, 12, 13, 14, 15])
    return FiniteTextBatchPlan(
        [_FiniteTextRow(input_ids=tuple(row)) for row in rows],
        [(i % 3,) for i in range(count)],
        max_seq_length=8, pad_id=0,
    )


def _norm_dtype_trainer(tmp_path, cast_output=True):
    class TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(32, 4)
            self.pre_norm = nn.RMSNorm(4)
            self.post_norm = nn.RMSNorm(4)
            self.fp32_norm = nn.RMSNorm(4)
            self.proj = nn.Linear(4, 32, bias=False)
            self._config = {"model_type": "tiny"}
            self.set_dtype(mx.bfloat16)
            self.pre_norm.weight = mx.array([0.75, 1.25, -0.0, 1.5], mx.bfloat16)
            self.post_norm.weight = mx.array([1.125, 0.875, 1.5, 0.625], mx.float16)
            self.fp32_norm.weight = mx.array([1.0, 1.5, 2.0, 0.75], mx.float32)
            self.tied_norm = self.pre_norm
            self.freeze()
            self.proj = LoRALinear.from_base(self.proj, r=2, scale=1)

        def __call__(self, ids):
            return self.proj(self.post_norm(self.pre_norm(self.embed(ids))))

    class Tokenizer(_NormTok):
        def save_pretrained(self, path):
            pass

    mx.random.seed(7)
    args = MLXTrainingConfig(
        per_device_train_batch_size=1, gradient_accumulation_steps=1,
        max_steps=1, max_seq_length=8, warmup_steps=0, learning_rate=1e-3, compile=True,
        use_cce=False, gradient_checkpointing=False, disable_memory_limits=True,
        cast_norm_output_to_input_dtype=cast_output, output_dir=str(tmp_path),
    )
    trainer = MLXTrainer(TinyLM(), Tokenizer(), [], args=args)
    trainer._batches = _norm_batches(1)
    return trainer


def _assert_norm_bits(actual, original):
    assert actual.dtype == original.dtype
    bits = mx.uint32 if original.dtype == mx.float32 else mx.uint16
    assert mx.array_equal(actual.view(bits), original.view(bits)).item()


@metal_only
@pytest.mark.parametrize("cast_output", [False, True])
def test_train_restores_frozen_norm_bits_on_each_run(tmp_path, cast_output):
    from transformers import TrainerCallback

    trainer = _norm_dtype_trainer(tmp_path, cast_output)
    model = trainer.model
    reference = type(model)()
    reference.pre_norm = reference.tied_norm = model.pre_norm
    reference.post_norm.weight = reference.post_norm.weight + 1
    trainer.ref_model = reference

    class CheckUpcast(TrainerCallback):
        def on_train_begin(self, *args, **kwargs):
            for target in (model, reference):
                assert target.pre_norm.weight.dtype == target.post_norm.weight.dtype == mx.float32

    trainer.add_callback(CheckUpcast())
    for _ in range(2):
        norms = (model.pre_norm, model.post_norm, model.fp32_norm, reference.post_norm)
        originals = [mx.array(norm.weight) for norm in norms]
        result = trainer.train()
        assert result["train_steps"] == 1 and result["compile_enabled"]
        assert model.proj.lora_b.any().item()
        for norm, original in zip(norms, originals):
            _assert_norm_bits(norm.weight, original)
        assert model.tied_norm is reference.pre_norm is model.pre_norm
        saved = mx.load(str(tmp_path / "adapters.safetensors"))
        assert set(saved) == {"proj.lora_a", "proj.lora_b"}
        model.post_norm.weight = model.post_norm.weight + 1


@metal_only
@pytest.mark.parametrize("name", ["pre_norm", "post_norm"])
def test_train_keeps_exact_trained_norm(tmp_path, name):
    from transformers import TrainerCallback

    trainer = _norm_dtype_trainer(tmp_path)
    model = trainer.model
    norm = getattr(model, name)
    frozen_name = "post_norm" if name == "pre_norm" else "pre_norm"
    frozen = getattr(model, frozen_name).weight
    original = norm.weight
    norm.unfreeze()
    model._unsloth_full_state_modules = {name: "modules_to_save"}
    trained = []

    class CaptureTrainedNorm(TrainerCallback):
        def on_train_end(self, *args, **kwargs):
            trained.append(mx.array(norm.weight))

    trainer.add_callback(CaptureTrainedNorm())
    trainer.train()
    assert trained[0].dtype == mx.float32
    assert not mx.array_equal(trained[0], original.astype(mx.float32)).item()
    assert not mx.array_equal(trained[0], trained[0].astype(original.dtype).astype(mx.float32)).item()
    _assert_norm_bits(norm.weight, trained[0])
    trainer.save_model(str(tmp_path / "adapter"))
    saved = mx.load(str(tmp_path / "adapter" / "adapters.safetensors"))
    _assert_norm_bits(saved[f"{name}.weight"], trained[0])
    mlx_utils.save_pretrained_merged(model, trainer.tokenizer, str(tmp_path / "merged"), save_method="merged_16bit")
    merged = mx.load(str(tmp_path / "merged" / "model.safetensors"))
    _assert_norm_bits(merged[f"{name}.weight"], trained[0])
    _assert_norm_bits(merged[f"{frozen_name}.weight"], frozen)


@metal_only
def test_train_keeps_a_norm_changed_in_one_element(tmp_path):
    from transformers import TrainerCallback

    trainer = _norm_dtype_trainer(tmp_path)
    model = trainer.model
    # Rounding to float16 hides the first change (one bit of the last element), numeric equality the second (a zero's sign).
    nudged = model.post_norm.weight.astype(mx.float32).view(mx.uint32) + mx.array([0, 0, 0, 1], mx.uint32)
    changed = (nudged.view(mx.float32), mx.abs(model.pre_norm.weight.astype(mx.float32)))

    class ChangeOneElement(TrainerCallback):
        def on_train_end(self, *args, **kwargs):
            model.post_norm.weight, model.pre_norm.weight = changed

    trainer.add_callback(ChangeOneElement())
    trainer.train()
    _assert_norm_bits(model.post_norm.weight, changed[0])
    _assert_norm_bits(model.pre_norm.weight, changed[1])


@metal_only
def test_train_restores_norms_after_a_step_raises(tmp_path):
    from transformers import TrainerCallback

    trainer = _norm_dtype_trainer(tmp_path)
    model = trainer.model
    original = model.pre_norm.weight

    class FailAfterStep(TrainerCallback):
        def on_step_end(self, *args, **kwargs):
            assert model.pre_norm.weight.dtype == mx.float32
            del model["tied_norm"]
            model.post_norm.weight = model.post_norm.weight[:2]
            raise RuntimeError("step failed")

    trainer.add_callback(FailAfterStep())
    with pytest.raises(RuntimeError, match="step failed"):
        trainer.train()
    _assert_norm_bits(model.pre_norm.weight, original)
    assert "tied_norm" not in model
    assert model.post_norm.weight.shape == (2,)
    assert model.post_norm.weight.dtype == mx.float32


@metal_only
def test_train_restores_norms_after_an_interrupted_upcast(tmp_path, monkeypatch):
    from unsloth_zoo.mlx import loader

    trainer = _norm_dtype_trainer(tmp_path)
    model = trainer.model
    originals = (model.pre_norm.weight, model.post_norm.weight)

    def interrupt(target):
        target.pre_norm.weight = target.pre_norm.weight.astype(mx.float32)
        raise KeyboardInterrupt("upcast interrupted")

    monkeypatch.setattr(loader, "_keep_norm_parameters_float32", interrupt)
    with pytest.raises(KeyboardInterrupt, match="upcast interrupted"):
        trainer.train()
    for norm, original in zip((model.pre_norm, model.post_norm), originals):
        _assert_norm_bits(norm.weight, original)


_CLIP = {
    "none": dict(max_grad_norm=0.0, max_grad_value=0.0, max_grad_leaf_norm=0.0),
    "leaf": dict(max_grad_norm=0.0, max_grad_value=None, max_grad_leaf_norm=0.01),
    "global": dict(max_grad_norm=0.01, max_grad_value=None, max_grad_leaf_norm=None),
}


def _norm_train(tmp_path, mode, *, report=False, compiled=False, accum=1,
                optim="adamw", weight_decay=0.0, dtype=None, max_steps=1,
                batches=None, overrides=None, model_fn=_norm_model):
    import numpy as np

    model = model_fn(dtype=dtype)
    config = dict(
        per_device_train_batch_size=1, gradient_accumulation_steps=accum,
        max_steps=max_steps, warmup_steps=0, learning_rate=1e-3,
        weight_decay=weight_decay, optim=optim, logging_steps=1, eval_steps=0,
        save_steps=0, max_seq_length=8, output_dir=str(tmp_path),
        compile=compiled, compile_mode="strict" if compiled else "eager",
        gradient_checkpointing=False, cast_norm_output_to_input_dtype=False,
        dataset_order="sequential", disable_memory_limits=True,
        use_cce=False, report_grad_norm=report, **_CLIP[mode],
    )
    config.update(overrides or {})
    args = MLXTrainingConfig(**config)

    class _Capturing(MLXTrainer):
        def _build_optimizer(self, total_steps):
            optimizer = super()._build_optimizer(total_steps)
            self.captured_optimizer = optimizer
            return optimizer

    trainer = _Capturing(model, _NormTok(), [], args=args)
    trainer._batches = batches if batches is not None else _norm_batches(max_steps * accum)
    trainer.save_model = lambda *_a, **_k: None
    callbacks = []
    trainer.add_step_callback(lambda *v: callbacks.append(v))
    result = trainer.train()
    snap = {
        f"param.{name}": (str(v.dtype), np.asarray(v.tolist()))
        for name, v in tree_flatten(trainer.model.trainable_parameters())
    }
    snap.update({
        f"opt.{name}": (str(v.dtype), np.asarray(v.tolist()))
        for name, v in tree_flatten(trainer.captured_optimizer.state)
        if hasattr(v, "dtype")
    })
    return trainer, result, callbacks, snap


def _oracle_norm(batches, seed=77):
    batches = batches.materialize_all()
    model = _norm_model(seed)
    acc, toks = None, mx.array(0.0, dtype=mx.float32)
    for batch in batches:
        (_l, n), grad = nn.value_and_grad(model, make_baseline_loss_fn())(model, *batch)
        weighted = tree_map(lambda g: g * n.astype(g.dtype), grad)
        acc = weighted if acc is None else tree_map(lambda a, b: a + b, acc, weighted)
        toks = toks + n.astype(mx.float32)
    sq = mx.array(0.0, dtype=mx.float32)
    for _n, v in tree_flatten(acc):
        sq = sq + mx.sum((v.astype(mx.float32) / toks) ** 2)
    return float(mx.sqrt(sq).item())


@metal_only
@pytest.mark.parametrize("mode,report,compiled,accum,optim,wd,expect", [
    ("global", False, True, 2, "adamw", 0.0, "oracle"),
    ("none", True, False, 3, "sgd", 0.5, "oracle"),  # decay excluded from norm
    ("none", True, True, 1, "lion", 0.0, "reported"),  # no Adam second moment
    ("leaf", False, False, 1, "adamw", 0.0, "absent"),
])
def test_grad_norm_reporting_matrix(tmp_path, mode, report, compiled, accum, optim, wd, expect):
    batches = _norm_batches(accum)
    trainer, _result, callbacks, _snap = _norm_train(
        tmp_path, mode, report=report, compiled=compiled, accum=accum,
        optim=optim, weight_decay=wd, batches=batches,
    )
    history = trainer._grad_norm_history
    if expect == "absent":
        assert history == [] and callbacks[0][8] is None
    else:
        assert len(history) == 1 and callbacks[0][8] == history[0]
        if expect == "oracle":
            assert history[0] == pytest.approx(_oracle_norm(batches), abs=1e-6)


@metal_only
def test_report_to_sends_every_logged_metric(tmp_path, monkeypatch):
    import sys
    import types

    logged = []
    run = types.SimpleNamespace(log=lambda data, step: logged.append(data), finish=lambda: None)
    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(init=lambda **kwargs: run))
    _norm_train(tmp_path, "none", overrides={"report_to": "wandb"})
    assert any("train/loss" in entry for entry in logged) and any("train/epoch" in entry for entry in logged)
    assert not any("train/loss" in entry and "train/epoch" in entry for entry in logged)


@metal_only
@pytest.mark.parametrize("compiled", [False, True])
def test_fp16_accumulation_holds_grads_past_fp16_range(tmp_path, compiled):
    def model_fn(dtype=None):
        model = _norm_model(dtype=mx.float16)
        model.embed.weight = mx.full(model.embed.weight.shape, 20000.0, dtype=mx.float16)
        model.proj.weight = mx.full(model.proj.weight.shape, 1e-4, dtype=mx.float16)
        return model

    # SGD: fp16 Adam's v underflows.
    def run(accum):
        batches = FiniteTextBatchPlan([_FiniteTextRow(input_ids=(3,) * 6)], [(0,)] * accum, max_seq_length=8, pad_id=0)
        return _norm_train(tmp_path, "none", compiled=compiled, accum=accum, optim="sgd", batches=batches, model_fn=model_fn,
                           overrides={"fp16_loss_scaling": False})

    (*_, snap), (*_, once) = run(2), run(1)
    assert not [name for name, (_d, v) in snap.items() if not np.isfinite(v).all()], snap
    assert {dtype for name, (dtype, _v) in snap.items() if name.startswith("param.")} == {"mlx.core.float16"}
    for name, (_d, value) in once.items():
        if name.startswith("param."):
            np.testing.assert_allclose(snap[name][1], value, rtol=2e-3)


@metal_only
def test_reporting_flag_never_changes_update_numerics(tmp_path):
    import numpy as np

    runs = {
        r: _norm_train(tmp_path / str(r), "none", report=r, compiled=True,
                       accum=1, max_steps=2, dtype=mx.bfloat16,
                       batches=_norm_batches(2))
        for r in (False, True)
    }
    (off_t, _res, _cb, off_snap), (on_t, _res2, _cb2, on_snap) = runs[False], runs[True]
    assert off_t._train_loss_history == on_t._train_loss_history
    for key in off_snap:
        if key.startswith("param."):
            assert off_snap[key][0] == on_snap[key][0] == "mlx.core.bfloat16"
        assert off_snap[key][0] == on_snap[key][0], key
        assert np.array_equal(off_snap[key][1], on_snap[key][1]), key
    assert on_t._grad_norm_history and not off_t._grad_norm_history


@metal_only
def test_uncheckpointed_compiled_step_traces_with_recompute(tmp_path, monkeypatch):
    import unsloth_zoo.mlx.trainer as trainer_module
    compile_, traced = mx.compile, []
    def recording(fn, **kwargs):
        return compile_(lambda *a: traced.append(mx.config.get("MLX_COMPILE_RECOMPUTE", 0)) or fn(*a), **kwargs)
    monkeypatch.setattr(trainer_module.mx, "compile", recording)
    monkeypatch.delenv("MLX_COMPILE_RECOMPUTE", raising=False)

    class KeepsActivation(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner, self.drop, self._last = inner, nn.Dropout(0.2), mx.zeros((1,))

        def __call__(self, x):
            hidden = mx.tanh(self.inner(self.drop(x)))
            self._last = mx.stop_gradient(hidden)
            return hidden * hidden

    def run(name, loader_gc, trainer_gc, env = None, keeps_activation = False):
        traced.clear()
        with monkeypatch.context() as patch:
            if env is not None:
                patch.setenv("MLX_COMPILE_RECOMPUTE", env)
            model, tokenizer = FastMLXModel.from_pretrained(MODEL, max_seq_length=256)
            model = FastMLXModel.get_peft_model(model, random_state=3407, r=8, lora_alpha=16, lora_dropout=0,
                                                use_gradient_checkpointing="mlx" if loader_gc else False)
            if keeps_activation:
                for layer in model.layers:
                    layer.mlp = KeepsActivation(layer.mlp)
            trainer = MLXTrainer(model=model, tokenizer=tokenizer, train_dataset=_dataset(), args=MLXTrainingConfig(
                per_device_train_batch_size=2, max_steps=4, learning_rate=5e-4, logging_steps=1, seed=3407,
                output_dir=str(tmp_path / name), report_to="none", gradient_checkpointing=trainer_gc))
            try:
                trainer.train()
            finally:
                mlx_utils.remove_gradient_checkpointing(model)   # the loader's class patch outlives the run
        return set(traced), list(trainer._train_loss_history)

    recompute = tuple(map(int, mx.__version__.split(".")[:2])) >= (0, 33)
    plain_setting, plain_losses = run("off", False, False)
    kept_setting, kept_losses = run("kept", False, False, env="0")
    # Either side alone checkpoints: the loader's patch outlives a trainer flag of False.
    checkpointed = {sides: run("gc%d%d" % sides, *sides)[0] for sides in ((True, True), (True, False), (False, True))}
    assert plain_setting == {int(recompute)}
    assert kept_setting == {0} and all(setting == {0} for setting in checkpointed.values()), checkpointed
    assert plain_losses == kept_losses
    # ml-explore/mlx#5186: the pass raises here on mlx 0.33.0, and the step recompiles without it.
    retried_setting, retried_losses = run("retried", False, False, keeps_activation=True)
    if mx.__version__ == "0.33.0":
        assert retried_setting == {0, 1}
    assert retried_losses == run("retried_off", False, False, env="0", keeps_activation=True)[1]


@metal_only
def test_compiled_clip_accum_matches_eager_bitwise(tmp_path, capsys):
    import numpy as np

    runs = {
        c: _norm_train(tmp_path / str(c), "global", compiled=c, accum=3,
                       max_steps=2, dtype=mx.bfloat16, batches=_norm_batches(6))
        for c in (False, True)
    }
    assert "mx.compile disabled because MLX global norm" not in capsys.readouterr().out
    (eager_t, _r, _cb, eager_snap), (comp_t, comp_res, _cb2, comp_snap) = runs[False], runs[True]
    assert comp_res["compile_enabled"] is True
    assert comp_res["compile_scope"] == "full_step"
    assert eager_t._train_loss_history == comp_t._train_loss_history
    assert eager_t._grad_norm_history == comp_t._grad_norm_history
    for key in eager_snap:
        assert eager_snap[key][0] == comp_snap[key][0], key
        assert np.array_equal(eager_snap[key][1], comp_snap[key][1]), key


def _fp32_writeback_model(seed=77, dtype=None):
    class _TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(32, 4)
            self.mix = nn.Linear(4, 4, bias=False)
            self.proj = nn.Linear(4, 32, bias=False)
            self._config = {"model_type": "tiny"}

        def __call__(self, input_ids):
            # Mimics mlx-vlm's Gemma 3n AltUp.correct() with correction_coefs.
            self.mix.weight = self.mix.weight.astype(mx.float32)
            h = self.embed(input_ids)
            return self.proj(self.mix(h.astype(mx.float32)).astype(h.dtype))

    mx.random.seed(seed)
    model = _TinyLM()
    if dtype is not None:
        model.set_dtype(dtype)
    mx.eval(model.parameters())
    return model


@metal_only
@pytest.mark.parametrize("max_steps", [1, 4])
@pytest.mark.parametrize("compiled", [False, True])
def test_norm_clip_keeps_a_leaf_the_forward_stores_in_fp32(tmp_path, monkeypatch, compiled, max_steps):
    import numpy as np

    real_decay = MLXTrainer._apply_manual_weight_decay

    def promoting_decay(self, model, optimizer, grad):
        real_decay(self, model, optimizer, grad)
        model.update({"proj": {"weight": model.proj.weight.astype(mx.float32)}})

    monkeypatch.setattr(MLXTrainer, "_apply_manual_weight_decay", promoting_decay)
    before = np.asarray(_fp32_writeback_model(dtype=mx.bfloat16).mix.weight.astype(mx.float32).tolist())
    # One width lets compiled runs reuse the step after weight and Adam state widen.
    batches = FiniteTextBatchPlan(
        [_FiniteTextRow(input_ids=(1, 2, 3, 4, 5))], [(0,)] * max_steps, max_seq_length=8, pad_id=0,
    )
    _trainer, result, _cb, snap = _norm_train(
        tmp_path, "global", compiled=compiled, max_steps=max_steps, dtype=mx.bfloat16, batches=batches,
        model_fn=_fp32_writeback_model, overrides={"learning_rate": 1e-5},
    )
    assert result["compile_enabled"] is compiled
    dtype, after = snap["param.mix.weight"]
    assert dtype == "mlx.core.float32"
    assert np.all(after != before)
    assert snap["param.proj.weight"][0] == snap["param.embed.weight"][0] == "mlx.core.bfloat16"


@metal_only
def test_evaluation_failure_propagates_without_eager_retry(tmp_path, monkeypatch, capsys):
    import functools

    real_eval, real_compile = mx.eval, mx.compile
    state = {"armed": False, "raised": False, "step_ran": False}

    def failing_eval(*a, **k):
        if state["armed"] and not state["raised"]:
            state["raised"] = True
            raise RuntimeError("injected compile evaluation failure")
        return real_eval(*a, **k)

    def arming_compile(fn, *ca, **ck):
        compiled = real_compile(fn, *ca, **ck)

        @functools.wraps(fn)
        def wrapper(*fa, **fk):
            # Arm after the step returns; an eval inside the fallback try would retry eagerly and fail.
            result = compiled(*fa, **fk)
            state["step_ran"] = True
            state["armed"] = True
            return result
        return wrapper

    monkeypatch.setattr(mx, "eval", failing_eval)
    monkeypatch.setattr(mx, "compile", arming_compile)
    with pytest.raises(RuntimeError, match="injected compile evaluation failure"):
        _norm_train(tmp_path, "global", compiled=True, accum=2,
                    batches=_norm_batches(2),
                    overrides={"compile_mode": "best_effort"})
    assert state["step_ran"] and state["raised"]
    assert "falling back to eager" not in capsys.readouterr().out


@metal_only
def test_lora_plus_ratio_scales_the_lora_b_step(tmp_path):
    """lora_b starts at zero, so its final L2 norm is its total movement."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    def _lora_b_norm(trainer):
        total = 0.0
        for k, v in tree_flatten(trainer.model.trainable_parameters()):
            if k == "lora_b" or k.endswith(".lora_b"):
                total += float(mx.sqrt(mx.sum(v.astype(mx.float32) ** 2)).item())
        return total

    base = _lora_b_norm(_train(tmp_path / "r1", lora_plus_ratio=1.0, max_steps=6))
    boosted = _lora_b_norm(_train(tmp_path / "r8", lora_plus_ratio=8.0, max_steps=6))
    assert base > 0.0, "lora_b never moved at ratio=1"
    # Under the old gradient-scale no-op, boosted/base would be ~1.0.
    assert boosted > 3.0 * base, (
        f"LoRA+ ratio did not scale the step (fix regressed): "
        f"base={base:.4f} boosted={boosted:.4f} ratio={boosted / base:.2f}"
    )


@metal_only
@pytest.mark.parametrize("nested", [True, False])
def test_lora_plus_scales_layer_wrapped_lora_b_weight(tmp_path, nested):
    """mlx-lm may wrap LoRA halves in nn.Linear, giving lora_b.weight keys, nested or at root."""
    key = "proj.lora_b.weight" if nested else "lora_b.weight"

    def _b_weight_norm(ratio):
        class _WrappedLoRA(nn.Module):
            def __init__(s):
                super().__init__()
                s.embed = nn.Embedding(32, 4)
                host = nn.Module() if nested else s
                host.lora_a = mx.random.normal((4, 8)) * 0.2
                host.lora_b = nn.Linear(8, 32, bias=False)
                host.lora_b.weight = mx.zeros((32, 8))
                if nested:
                    s.proj = host
                s._config = {"model_type": "tiny"}

            def __call__(s, input_ids):
                host = s.proj if nested else s
                return host.lora_b(s.embed(input_ids) @ host.lora_a)

        mx.random.seed(77)
        m = _WrappedLoRA()
        mx.eval(m.parameters())
        m.freeze()
        (m.proj.lora_b if nested else m.lora_b).unfreeze(recurse=True)
        args = MLXTrainingConfig(
            per_device_train_batch_size=1, gradient_accumulation_steps=1,
            max_steps=6, warmup_steps=0, learning_rate=1e-3, optim="adamw",
            logging_steps=1, eval_steps=0, save_steps=0, max_seq_length=8,
            output_dir=str(tmp_path / str(ratio)), compile=False,
            compile_mode="eager", gradient_checkpointing=False,
            cast_norm_output_to_input_dtype=False, dataset_order="sequential",
            disable_memory_limits=True, use_cce=False, lora_plus_ratio=ratio,
            max_grad_norm=0.0, max_grad_value=0.0, max_grad_leaf_norm=0.0,
        )
        t = MLXTrainer(m, _NormTok(), [], args=args)
        t._batches = _norm_batches(6)
        t.save_model = lambda *_a, **_k: None
        t.train()
        w = dict(tree_flatten(t.model.trainable_parameters()))[key]
        return float(mx.sqrt(mx.sum(w.astype(mx.float32) ** 2)).item())

    base = _b_weight_norm(1.0)
    boosted = _b_weight_norm(8.0)
    assert base > 0.0, f"wrapped {key} never moved at ratio=1"
    assert boosted > 3.0 * base, (
        f"LoRA+ did not scale the wrapped {key} step: "
        f"base={base:.4f} boosted={boosted:.4f}"
    )


# Reloading a LoRA/DoRA adapter freezes the base, keeping adapters and saved trainables trainable.


def _trainable_names(model):
    return {name for name, _ in tree_flatten(model.trainable_parameters())}


def _adapter_keys(model):
    # lora_a/lora_b for every LoRA module, plus m for DoRA modules only.
    return set(collect_mlx_lora_adapter_tensors(model).keys())


def _tiny_base(path):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, AutoTokenizer
    # vocab_size matches the llama tokenizer so ids stay in range; Metal indexing is unchecked.
    cfg = LlamaConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=32000,
        max_position_embeddings=128, tie_word_embeddings=False,
    )
    LlamaForCausalLM(cfg).save_pretrained(path, safe_serialization=True)
    AutoTokenizer.from_pretrained(
        "hf-internal-testing/llama-tokenizer"
    ).save_pretrained(path)
    return path


def _save_lora_adapter(base_path, adapter_path):
    from unsloth_zoo.mlx.utils import save_lora_adapters
    model, _ = FastMLXModel.from_pretrained(
        str(base_path), load_in_4bit=False, max_seq_length=64,
    )
    model = FastMLXModel.get_peft_model(
        model, random_state=3407, r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
    )
    save_lora_adapters(model, str(adapter_path))
    return adapter_path


def _save_dora_adapter(base_path, adapter_path):
    from mlx_lm.tuner.utils import linear_to_lora_layers
    model, _ = FastMLXModel.from_pretrained(
        str(base_path), load_in_4bit=False, max_seq_length=64,
    )
    num_layers = 2
    lora_params = {"rank": 8, "scale": 16.0, "dropout": 0.0,
                   "keys": ["self_attn.q_proj", "self_attn.v_proj"]}
    model.freeze()
    linear_to_lora_layers(model, num_layers, lora_params, use_dora=True)
    os.makedirs(adapter_path, exist_ok=True)
    mx.save_safetensors(
        os.path.join(str(adapter_path), "adapters.safetensors"),
        dict(tree_flatten(model.trainable_parameters())),
    )
    with open(os.path.join(str(adapter_path), "adapter_config.json"), "w") as f:
        json.dump({"fine_tune_type": "dora", "num_layers": num_layers,
                   "lora_parameters": lora_params,
                   "base_model_name_or_path": str(base_path)}, f)
    return adapter_path


@metal_only
def test_adapter_reload_freezes_base(tmp_path):
    base = _tiny_base(tmp_path / "base")
    adapter = _save_lora_adapter(base, tmp_path / "adapter")

    model, _ = FastMLXModel.from_pretrained(
        str(adapter), load_in_4bit=False, max_seq_length=64,
    )
    adapter_keys = _adapter_keys(model)
    assert any(n.endswith("lora_a") for n in adapter_keys)
    assert _trainable_names(model) == adapter_keys


@metal_only
def test_warm_start_trains_only_adapter(tmp_path):
    base = _tiny_base(tmp_path / "base")
    adapter = _save_lora_adapter(base, tmp_path / "adapter")

    model, tok = FastMLXModel.from_pretrained(
        str(adapter), load_in_4bit=False, max_seq_length=64,
    )
    # Check base unchanged and adapter changed, else a no-op training run would pass.
    probe_key = "model.layers.0.mlp.down_proj.weight"
    lora_key = next(n for n in _trainable_names(model) if n.endswith("lora_b"))
    params_before = dict(tree_flatten(model.parameters()))
    base_before = params_before[probe_key]
    lora_before = params_before[lora_key]
    cfg = MLXTrainingConfig(
        output_dir=str(tmp_path / "out"), per_device_train_batch_size=2,
        max_steps=2, learning_rate=1e-3, compile=False, use_cce=False,
        report_to="none",
    )
    MLXTrainer(
        model=model, tokenizer=tok,
        train_dataset=[{"text": f"warm start {i}"} for i in range(6)],
        args=cfg,
    ).train()
    params_after = dict(tree_flatten(model.parameters()))
    assert mx.array_equal(base_before, params_after[probe_key])
    assert not mx.array_equal(lora_before, params_after[lora_key])
    assert _trainable_names(model) == _adapter_keys(model)


@metal_only
def test_dora_reload_keeps_magnitude_trainable(tmp_path):
    base = _tiny_base(tmp_path / "base")
    adapter = _save_dora_adapter(base, tmp_path / "dora")

    from unsloth_zoo.mlx.utils import iter_mlx_lora_modules
    model, _ = FastMLXModel.from_pretrained(
        str(adapter), load_in_4bit=False, max_seq_length=64,
    )
    trainable = _trainable_names(model)
    dora_modules = [n for n, m in iter_mlx_lora_modules(model)
                    if type(m).__name__.startswith("DoRA")]
    assert len(dora_modules) > 0
    assert len([n for n in trainable if n.endswith(".m")]) == len(dora_modules)
    # No base parameter named `m` exists in this fixture, so that leak case is untested.
    assert trainable == _adapter_keys(model)


@metal_only
def test_full_finetuning_reload_keeps_base_trainable(tmp_path):
    base = _tiny_base(tmp_path / "base")
    adapter = _save_lora_adapter(base, tmp_path / "adapter")

    model, _ = FastMLXModel.from_pretrained(
        str(adapter), load_in_4bit=False, max_seq_length=64,
        full_finetuning=True,
    )
    assert _trainable_names(model) > _adapter_keys(model)


@metal_only
@pytest.mark.parametrize("prefetch", [False, True])
def test_resume_from_adapter_dir_names_warm_start(tmp_path, prefetch):
    base = _tiny_base(tmp_path / "base")
    adapter = _save_lora_adapter(base, tmp_path / "adapter")

    model, tok = FastMLXModel.from_pretrained(
        str(adapter), load_in_4bit=False, max_seq_length=64,
    )
    # Prefetch reads resume state early; it must not raise a raw FileNotFoundError first.
    extra = (
        dict(streaming=True, streaming_prefetch_batches=2) if prefetch else {}
    )
    cfg = MLXTrainingConfig(
        output_dir=str(tmp_path / "out"), per_device_train_batch_size=2,
        max_steps=2, learning_rate=1e-3, compile=False, use_cce=False,
        report_to="none", **extra,
    )
    trainer = MLXTrainer(
        model=model, tokenizer=tok,
        train_dataset=[{"text": f"row {i}"} for i in range(6)], args=cfg,
    )
    # Resume without optimizer state must fail and name from_pretrained, not silently restart.
    with pytest.raises(RuntimeError, match="from_pretrained"):
        trainer.train(resume_from_checkpoint=str(adapter))


@metal_only
def test_reload_keeps_saved_non_adapter_trainables(tmp_path):
    from unsloth_zoo.mlx.utils import save_trainable_adapters

    base = _tiny_base(tmp_path / "base")
    model, _ = FastMLXModel.from_pretrained(
        str(base), load_in_4bit=False, max_seq_length=64,
    )
    model = FastMLXModel.get_peft_model(
        model, random_state=3407, r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
    )
    # Non-adapter tensors a user legitimately trains alongside LoRA.
    aux = set()
    modules = dict(model.named_modules())
    for path in ("model.embed_tokens", "lm_head", "model.norm"):
        modules[path].unfreeze(recurse=True)
        aux.update(
            f"{path}.{name}" for name, _ in tree_flatten(modules[path].parameters())
        )
    assert aux <= _trainable_names(model)

    adapter = tmp_path / "adapter"
    save_trainable_adapters(model, str(adapter))
    saved = set(mx.load(str(adapter / "adapters.safetensors")).keys())
    assert aux <= saved

    reloaded, _ = FastMLXModel.from_pretrained(
        str(adapter), load_in_4bit=False, max_seq_length=64,
    )
    trainable = _trainable_names(reloaded)
    assert aux <= trainable, sorted(aux - trainable)
    assert _adapter_keys(reloaded) <= trainable
    assert trainable == _adapter_keys(reloaded) | aux
    assert reloaded._unsloth_reloaded_parameter_keys == aux


def _record_cce_rows(monkeypatch, flags=None):
    """`flags` records whether each kernel builds the hidden gradient in its forward."""
    rows, original = [], mlx_utils._get_runtime_cce

    def factory(**kwargs):
        runtime, precomputes = original(**kwargs), kwargs.get("precompute_hidden_gradient", False)

        def recorded(hidden, *args):
            rows.append(hidden.shape[0])
            if flags is not None:
                flags.append(precomputes)
            return runtime(hidden, *args)
        return recorded

    monkeypatch.setattr(mlx_utils, "_get_runtime_cce", factory)
    return rows


@metal_only
@pytest.mark.parametrize("head", ["dense", "quantized", "softcap"])
@pytest.mark.parametrize("reference", [False, True])
@pytest.mark.parametrize("prompt_share", ["low", "high"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("kind", ["dpo", "orpo", "cpo"])
def test_preference_cce_scores_hidden_states_like_the_logits(monkeypatch, head, reference, prompt_share, dtype, kind):
    from unsloth_zoo.mlx import preference as p
    from mlx_lm.tuner.lora import LoRAEmbedding
    mx.random.seed(937)
    flags = []
    kernel_rows, calls = _record_cce_rows(monkeypatch, flags), []
    model = _cce_text_model(2053, 64, quantized=head == "quantized", calls=calls,
                            softcap=0.5 if head == "softcap" else 0.0)
    policy = None
    if reference:
        adapter = LoRAEmbedding.from_base(model.model.embed_tokens, r=4, scale=2.0)
        adapter.lora_b = mx.random.normal(adapter.lora_b.shape) * 0.02
        model.model.embed_tokens = adapter
        model.freeze()
        adapter.unfreeze(keys=["lora_a", "lora_b"])
        policy = p.ReferencePolicy(scales=[(adapter, 0.0)])
    model.set_dtype(getattr(mx, dtype))
    rows = []
    for i in range(8):
        chosen = tuple((j * 7 + i) % 2053 for j in range(513 if i % 4 == 0 else 45 + i))
        rejected = tuple((j * 11 + i) % 2053 for j in range(507 if i % 4 == 0 else 43 + i))
        cut, other = (-13 - i, -14 + i) if prompt_share == "high" else (13 + i, 14 - i)
        rows.append(p.TokenizedPreferenceRow(chosen[:cut], chosen[cut:], rejected[:other], rejected[other:]))
    normalizers = [(sum(len(row.chosen) - 1 for row in rows), 8, 2)] * 2
    plan = p.FinitePreferenceBatchPlan(rows, [(0, 1, 2, 3), (4, 5, 6, 7)], normalizers=normalizers,
                                     cycle_length=2, max_seq_length=513, pad_id=0)
    plan.configure_cce_compaction(kind=kind)
    if kind == "dpo":
        objective = p.resolve_preference_objective("dpo", beta=0.2, reference_free=not reference,
            loss_type=["sigmoid", "ipo"] if reference else ["robust", "hinge"])
        dense = p.make_dpo_loss_fn(objective, reference_policy=policy)
        loss = p.make_dpo_cce_loss_fn(model, objective, reference_policy=policy)
    else:
        objective = p.resolve_preference_objective(kind, beta=0.2,
            **({"loss_type": "simpo", "alpha": 0.1} if kind == "cpo" else {}))
        dense, loss = (getattr(p, f"make_{kind}{cce}_loss_fn")(*args) for cce, args in (("", (objective,)), ("_cce", (model, objective))))
    grad = nn.value_and_grad(model, loss)
    run = mx.compile(lambda *b: grad(model, *b), inputs=model.state, outputs=model.state)
    for index in range(2):
        batch = plan[index]
        compact = plan.prepare_cce_batch(index, batch)
        # bfloat16 logits lose the logit sums to rounding, so the uncompacted kernel is the reference.
        eager_rows = len(kernel_rows)
        expected = nn.value_and_grad(model, dense if dtype == "float32" else loss)(model, *batch)
        mx.eval(expected)
        calls.clear()
        del kernel_rows[eager_rows:], flags[eager_rows:]
        actual = run(*compact)
        mx.eval(actual)
        assert "model" not in calls
        capacity = compact[3].shape[0]
        assert capacity < batch[0].shape[0] * (batch[0].shape[1] - 1)
        assert kernel_rows == [capacity] * (2 if reference and kind == "dpo" else 1)
        # Only the policy pass builds the hidden gradient in the forward, and only for a frozen head.
        assert flags == [reference or head == "quantized"] + [False] * (len(flags) - 1)
        for want, got in zip(expected[0], actual[0]):
            atol = 1e-4
            if dtype == "float32" and want.ndim:
                # rewards/margins subtracts two reward sums, keeping a few float32 ulps of their rounding.
                atol += 4 * mx.finfo(mx.float32).eps * mx.abs(want[:2]).max().item()
            assert mx.allclose(want, got, atol=atol, rtol=1e-5).item()
        # bfloat16 accumulates chunks in a different order; the softcap derivative amplifies that.
        rtol = 2e-4 if dtype == "float32" else 2e-2 if head == "softcap" else 5e-3
        for (_, want), (_, got) in zip(tree_flatten(expected[1]), tree_flatten(actual[1])):
            assert mx.allclose(want, got, atol=2e-5, rtol=rtol).item()
        if reference:
            assert adapter.scale == 2.0
    # Evaluation in training mode keeps every pass on the loss-only kernel.
    del flags[:]
    mx.eval(p.make_preference_eval_fn(objective, reference_policy=policy, model=model)(
        model, *plan.prepare_cce_batch(0, plan[0])))
    assert flags and not any(flags)


@metal_only
@pytest.mark.parametrize("family,tied", [("nemotron_h", False), ("mamba2", False), ("mamba2", True)])
def test_backbone_stack_hidden_states_and_cce_match_the_logits(family, tied):
    import importlib

    mod = importlib.import_module(f"mlx_lm.models.{family}")
    common = dict(model_type=family, vocab_size=128, hidden_size=64, intermediate_size=128,
                  layer_norm_epsilon=1e-5, conv_kernel=4, n_groups=1, use_bias=False,
                  use_conv_bias=True)
    if family == "nemotron_h":
        args = mod.ModelArgs(
            **common, max_position_embeddings=256, num_attention_heads=4,
            num_key_value_heads=2, attention_bias=False, mamba_num_heads=4, mamba_head_dim=16,
            mamba_proj_bias=False, ssm_state_size=16, mlp_bias=False, head_dim=16,
            hybrid_override_pattern=["M", "*", "-", "M"], num_hidden_layers=4,
        )
    else:
        args = mod.ModelArgs(
            **common, num_heads=4, head_dim=16, state_size=16, num_hidden_layers=2,
            tie_word_embeddings=tied, time_step_limit=(0.0, float("inf")), time_step_rank="auto",
        )
    mx.random.seed(0)
    model = mod.Model(args)
    mx.eval(model.parameters())
    ids = mx.random.randint(0, 128, (2, 24))
    lengths = mx.array([[0, 24], [0, 20]])
    loss_fn = mlx_utils.make_cce_loss_fn(model)
    if tied:
        # No lm_head to split from: the full forward stays the loss.
        assert mlx_utils._get_text_backbone(model) is None
        assert loss_fn._unsloth_cce_backend == "baseline-fallback"
        return
    hidden = mlx_utils._forward_text_hidden_states(model, ids)
    assert mx.array_equal(model.lm_head(hidden), model(ids))
    assert loss_fn._unsloth_cce_backend != "baseline-fallback"
    def first(r):
        return r[0] if isinstance(r, tuple) else r

    cce = nn.value_and_grad(model, lambda m: first(loss_fn(m, ids, lengths)))(model)
    ce = nn.value_and_grad(model, lambda m: first(make_baseline_loss_fn()(m, ids, lengths)))(model)
    assert abs(cce[0].item() - ce[0].item()) <= 1e-5
    for (key, got), (_, ref) in zip(tree_flatten(cce[1]), tree_flatten(ce[1])):
        assert mx.allclose(got, ref, rtol=1e-4, atol=1e-6), key


@metal_only
@pytest.mark.parametrize("frozen", [False, True])
def test_preference_cce_declares_a_frozen_head(monkeypatch, frozen):
    """A trainable-declared head may compute its weight gradient despite stop_gradient."""
    from unsloth_zoo.mlx import preference as p, utils

    model = _cce_text_model(2053, 64, quantized=False)
    if frozen:
        model.freeze()
        model.model.unfreeze()
    seen, build = [], utils._get_runtime_cce
    monkeypatch.setattr(utils, "_get_runtime_cce", lambda **kw: seen.append(kw) or build(**kw))
    assert p._make_preference_cce_scorer(model) is not None
    assert {kw["weight_is_frozen"] for kw in seen} == {frozen}
    assert sum(kw.get("precompute_hidden_gradient", False) for kw in seen) == frozen


@metal_only
@pytest.mark.parametrize("head", ["dense", "quantized", "softcap"])
@pytest.mark.parametrize("loss_type", ["kto", "apo_zero_unpaired"])
def test_kto_cce_scores_hidden_states_like_the_logits(monkeypatch, head, loss_type):
    from unsloth_zoo.mlx import preference as p
    from mlx_lm.tuner.lora import LoRAEmbedding
    mx.random.seed(941)
    calls, flags = [], []
    kernel_rows = _record_cce_rows(monkeypatch, flags)
    model = _cce_text_model(2053, 64, quantized=head == "quantized", calls=calls,
                            softcap=0.5 if head == "softcap" else 0.0)
    adapter = LoRAEmbedding.from_base(model.model.embed_tokens, r=4, scale=2.0)
    adapter.lora_b = mx.random.normal(adapter.lora_b.shape) * 0.02
    model.model.embed_tokens = adapter
    model.freeze()
    adapter.unfreeze(keys=["lora_a", "lora_b"])
    reference = p.ReferencePolicy(scales=[(adapter, 0.0)])
    seq = lambda step, i, size: tuple((j * step + i) % 2053 for j in range(size))
    rows = [p.TokenizedKTORow(
        seq(7, i, 13 + i), seq(11, i, 40 + 3 * i), label=i % 3 != 0,
        kl_prompt_ids=seq(7, i, 13 + i), kl_completion_ids=seq(5, i, 30 + i)) for i in range(4)]
    objective = p.resolve_preference_objective("kto", beta=0.2, loss_type=loss_type)
    plan = p.FiniteKTOBatchPlan(rows, [(0, 1, 2, 3)], with_kl=objective.with_kl,
                                normalizers=[(0, 4, 1)], cycle_length=1, max_seq_length=128, pad_id=0)
    plan.configure_cce_compaction()
    compact = plan.prepare_cce_batch(0, plan[0])
    dense = nn.value_and_grad(model, p.make_kto_loss_fn(objective, reference_policy=reference))
    grad = nn.value_and_grad(model, p.make_kto_cce_loss_fn(model, objective, reference_policy=reference))
    mx.eval(expected := dense(model, *plan[0]))
    calls.clear()
    run = mx.compile(lambda *b: grad(model, *b), inputs=model.state, outputs=model.state)
    mx.eval(actual := run(*compact))
    # KL rows and reference score through the kernel, not logits, each on compacted rows.
    assert "model" not in calls and adapter.scale == 2.0
    assert compact[0].shape == (4 * (1 + objective.with_kl), 97)
    assert kernel_rows == [256, 256 * (1 + objective.with_kl)] + [256] * objective.with_kl
    # The reference and KL passes after the policy pass take no gradient.
    assert flags == [True, False, False][:2 + objective.with_kl]
    for want, got in zip(expected[0], actual[0]):
        assert mx.allclose(want, got, atol=1e-4, rtol=1e-5).item()
    for (_, want), (_, got) in zip(tree_flatten(expected[1]), tree_flatten(actual[1])):
        assert mx.allclose(want, got, atol=2e-5, rtol=2e-4).item()
    scorer = p.make_kto_cce_loss_fn(model, objective, reference_policy=reference)._unsloth_cce_scorer
    want = p.precompute_reference_logps(plan, model, reference, batch_size=4)
    calls.clear()
    flags.clear()
    got = p.precompute_reference_logps(plan, model, reference, batch_size=4, scorer=scorer)
    assert "model" not in calls and abs(want - got).max() < 2e-3 and want.any()
    evaluate = p.make_preference_eval_fn(objective, reference_policy=reference, model=model)
    assert evaluate._unsloth_cce_compaction and evaluate._unsloth_cce_kind == "kto"
    dense_eval = p.make_preference_eval_fn(objective, reference_policy=reference)(model, *plan[0])
    assert all(mx.allclose(w, g, atol=1e-4, rtol=1e-5).item() for w, g in zip(dense_eval, evaluate(model, *compact)))
    assert flags and not any(flags)


@metal_only
@pytest.mark.parametrize("kind", ["dpo", "kto"])
def test_a_reference_model_scores_through_its_own_cce_kernel(kind):
    from unsloth_zoo.mlx import preference as p
    mx.random.seed(953)
    calls = []
    # A dense reference head the policy's quantized kernel could not read.
    model = _cce_text_model(2053, 64, quantized=True, calls=calls)
    reference = p.ReferencePolicy(model=_cce_text_model(2053, 64, quantized=False, calls=calls))
    rows = []
    for i in range(4):
        chosen = tuple((j * 7 + i) % 2053 for j in range(301 + i))
        rejected = tuple((j * 11 + i) % 2053 for j in range(287 + i))
        rows.append(p.TokenizedPreferenceRow(chosen[:250 + i], chosen[250 + i:], rejected[:251 - i], rejected[251 - i:]))
    options = dict(normalizers=[(0, 4, 1)], cycle_length=1, max_seq_length=320, pad_id=0)
    plan = p.FinitePreferenceBatchPlan(rows, [(0, 1, 2, 3)], **options) if kind == "dpo" else p.FiniteKTOBatchPlan([
        p.TokenizedKTORow(r.chosen_prompt_ids, r.chosen_ids, i % 2 == 0, r.rejected_prompt_ids, r.rejected_ids)
        for i, r in enumerate(rows)], [(0, 1, 2, 3)], with_kl=True, **options)
    plan.configure_cce_compaction(kind=kind)
    objective = p.resolve_preference_objective(kind, beta=0.2, loss_type="sigmoid" if kind == "dpo" else "kto")
    loss = getattr(p, f"make_{kind}_cce_loss_fn")(model, objective, reference_policy=reference)
    assert loss._unsloth_cce_reference_scorer not in (None, loss._unsloth_cce_scorer)
    dense = getattr(p, f"make_{kind}_loss_fn")(objective, reference_policy=reference)
    expected = nn.value_and_grad(model, dense)(model, *plan[0])
    mx.eval(expected)
    calls.clear()
    actual = nn.value_and_grad(model, loss)(model, *plan.prepare_cce_batch(0, plan[0]))
    mx.eval(actual)
    assert "model" not in calls
    flat = lambda out: [out[0][0], *(value for _, value in tree_flatten(out[1]))]
    assert all(mx.allclose(want, got, atol=2e-5, rtol=2e-4).item() for want, got in zip(flat(expected), flat(actual)))
    want = p.precompute_reference_logps(plan, model, reference, batch_size=4)
    calls.clear()
    got = p.precompute_reference_logps(plan, model, reference, batch_size=4, scorer=loss._unsloth_cce_reference_scorer)
    assert "model" not in calls and abs(want - got).max() < 2e-3 and want.any()


# Gemma 4's 24-token window bites both sides of the prompt; layers 2, 3 read layers 0, 1's K/V.
_SHRUNK_VLM_REPOS = {
    "qwen3_5": "mlx-community/Qwen3.5-0.8B-4bit",
    "gemma4": "mlx-community/gemma-4-e2b-it-4bit",
}


def _shrunk_vlm(path, family, train_tower):
    import importlib, shutil, mlx_vlm.utils
    from huggingface_hub import snapshot_download
    repo, (text, vision) = _SHRUNK_VLM_REPOS[family], _SHRUNK_VLM_STACKS[family]
    try:
        shutil.copytree(snapshot_download(repo, allow_patterns=["*.json", "*.jinja", "*.txt"], local_files_only=True), path, ignore=shutil.ignore_patterns("*.index.json", "README.md"))  # noqa: E501
    except Exception:
        pytest.skip(f"{repo}'s processor files are not cached")
    config = {key: {**value, **text} if key == "text_config" else {**value, **vision} if key == "vision_config" else value for key, value in json.loads((path / "config.json").read_text()).items() if key not in ("quantization", "quantization_config", "audio_config")}  # noqa: E501
    (path / "config.json").write_text(json.dumps(config))
    module = importlib.import_module(f"mlx_vlm.models.{family}")
    tiny = module.Model(mlx_vlm.utils.update_module_configs(module.ModelConfig.from_dict(params := dict(config)), module, params, ["text", "vision"]))  # noqa: E501
    # A zero-initialized gate or norm would cut the path under test.
    mx.save_safetensors(str(path / "model.safetensors"), {name: mx.random.normal(value.shape) * 0.02 if mx.issubdtype(value.dtype, mx.floating) and not value.any().item() else value for name, value in tree_flatten(tiny.parameters())}, {"format": "mlx"})  # noqa: E501
    model, processor = FastMLXModel.from_pretrained(str(path), load_in_4bit=False, max_seq_length=512)
    model = FastMLXModel.get_peft_model(model, random_state=3407, r=4, lora_alpha=8, max_seq_length=512, finetune_vision_layers=train_tower, use_gradient_checkpointing=False)  # noqa: E501
    model.set_dtype(mx.float32)
    return model.train(), processor


@metal_only
@pytest.mark.parametrize("kind,family,checkpointed,compiled", [(kind, *case) for kind in ("dpo", "orpo", "cpo") for case in (("llama", False, True), ("llama", True, False), ("qwen2", True, True), ("qwen3", False, False), ("qwen3_5", True, False), ("gemma4", False, True))] + [("dpo", "qwen3_5:image:trained", False, True), ("dpo", "gemma4:image:trained", True, False), ("dpo", "qwen3_5:image:frozen", True, False), ("dpo", "gemma4:image:frozen", False, True), ("dpo", "gemma4:image:unfrozen", False, True), ("dpo", "qwen3_5:image:held", False, False), ("dpo", "qwen3_5:image:trained", False, False), ("dpo", "gemma4:image:ref-model", True, False)])  # noqa: E501
def test_preference_shared_prompt_matches_each_row_alone(tmp_path, monkeypatch, kind, family, checkpointed, compiled):
    import importlib
    import numpy as np
    import PIL.Image
    from mlx_lm.tuner.lora import LoRALinear
    from unsloth_zoo.mlx import preference as p
    (family, image, tower), rng = (family.partition(":")[0], ":image" in family, family.rpartition(":")[2]), np.random.default_rng(11)  # noqa: E501
    mx.random.seed(11)
    if family == "qwen3_5" and nax.nax_available():
        pytest.skip("Qwen3.5's split term is capped at a fixed 3e-4 of each value, not measured on this device")
    if family in _SHRUNK_VLM_REPOS:
        model, processor = _shrunk_vlm(tmp_path / "tiny", family, train_tower=tower in ("trained", "held"))
        # Each tower except "frozen" trips exactly one rule against sharing its run, "trained" both.
        if tower == "unfrozen":
            model.vision_tower.unfreeze(keys=["weight"])
        elif tower == "held":
            [getattr(model, name).freeze() for name in ("vision_tower", "embed_vision") if hasattr(model, name)]
        words = "the quick brown fox jumps over a lazy dog by the river bank".split()
        rows = [{"prompt": [{"role": "user", "content": [{"type": "image"}] * image + [{"type": "text", "text": " ".join(words * k)}]}], "chosen": [{"role": "assistant", "content": " ".join(words[k:])}], "rejected": [{"role": "assistant", "content": " ".join(words[:k])}], "images": [PIL.Image.new("RGB", (64, 64), (k * 30, 90, 160))] * image} for k in (3, 4, 6)]  # noqa: E501
        plans = [p.create_preference_batch_plan(rows[::order], None, batch_size=3, length_policy=p.PreferenceLengthPolicy(kind, 512, None, None, "keep_end", 512), num_batches=1, grad_accum=1, dataset_order="sequential", processor=processor, model_config=model._config, shared_prompt_ratio=ratio) for order, ratio in ((1, None), (1, 1.0), (1, 1.0), (-1, None))]  # noqa: E501
    else:
        mod = importlib.import_module(f"mlx_lm.models.{family}")
        model = mod.Model(mod.ModelArgs.from_dict(dict(model_type=family, hidden_size=64, num_hidden_layers=2, intermediate_size=96, num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=301, rope_theta=10000.0, max_position_embeddings=512, head_dim=16, tie_word_embeddings=family == "qwen2")))  # noqa: E501
        model.freeze()
        for layer in model.model.layers:
            for name in ("q_proj", "k_proj", "v_proj"):
                setattr(layer.self_attn, name, adapter := LoRALinear.from_base(getattr(layer.self_attn, name), r=4, scale=2.0))  # noqa: E501
        rows = [p.TokenizedPreferenceRow(q := tuple(rng.integers(3, 301, size).tolist()), (1, *rng.integers(3, 301, rng.integers(5, 40)).tolist()), q, (2, *rng.integers(3, 301, rng.integers(5, 40)).tolist())) for size in (70, 75, 81)]  # noqa: E501
        plans = [p.FinitePreferenceBatchPlan(rows[::order], [(0, 1, 2)], normalizers=[(sum(len(r.chosen) - 1 for r in rows), 3, 1)], cycle_length=1, max_seq_length=128, pad_id=0, shared_prompt_ratio=ratio) for order, ratio in ((1, None), (1, 1.0), (1, 1.0), (-1, None))]  # noqa: E501
    adapters = [module for _, module in mlx_utils.iter_mlx_lora_modules(model)]
    for adapter in adapters:
        adapter.lora_b = mx.random.normal(adapter.lora_b.shape) * 0.05
    assert p.shared_prompt_problem(model, 128) is None
    split = plans[1].shared_prompt_length(0)
    length = type(plans[2]).shared_prompt_length
    monkeypatch.setattr(type(plans[2]), "shared_prompt_length", lambda self, index: split - 16 if self is plans[2] else length(self, index))  # noqa: E501
    for plan in plans:
        plan.configure_cce_compaction(kind=kind)
    reference = {"model": _shrunk_vlm(tmp_path / "ref", family, train_tower=False)[0]} if tower == "ref-model" else {"scales": [(adapter, 0.0) for adapter in adapters]}  # noqa: E501
    policy = p.ReferencePolicy(**reference) if kind == "dpo" else None
    objective = p.resolve_preference_objective(kind, beta=0.2, **{"dpo": {"loss_type": ["sigmoid", "ipo"]}, "cpo": {"loss_type": "simpo", "alpha": 0.1}}.get(kind, {}))  # noqa: E501
    loss = getattr(p, f"make_{kind}_cce_loss_fn")(model, objective, **({"reference_policy": policy} if policy else {}))
    shared, run_shared = [], p._shared_prompt_hidden
    monkeypatch.setattr(p, "_shared_prompt_hidden", lambda m, b, prefix: (shared.append(prefix is not None), run_shared(m, b, prefix))[1])  # noqa: E501
    grad = nn.value_and_grad(model, loss)
    mx.eval(alone := grad(model, *plans[0].prepare_cce_batch(0, plans[0][0])))
    if checkpointed:
        mlx_utils.apply_gradient_checkpointing(model)
    try:
        run = mx.compile(lambda *b: grad(model, *b), inputs=model.state, outputs=model.state) if compiled else (lambda *b: grad(model, *b))  # noqa: E501
        towers, vision = [], type(getattr(model, "vision_tower", None))
        if image:
            monkeypatch.setattr(vision, "__call__", lambda self, *a, call=vision.__call__, **k: towers.append(1) or call(self, *a, **k))  # noqa: E501
        mx.eval(together := run(*plans[1].prepare_cce_batch(0, plans[1][0])))
        assert len(towers) == image * (1 if tower == "frozen" else 2)
        mx.eval(moved := run(*plans[0].prepare_cce_batch(0, plans[0][0])))  # the per-row path in this run's mode
    finally:
        mlx_utils.remove_gradient_checkpointing(model)
    passes = 1 + (kind == "dpo")
    assert shared == [False] * passes + [True] * passes + [False] * passes
    # Bounds are each element's fp32 noise across per-row runs; Qwen3.5 adds a capped split term.
    mx.eval(at_split := grad(model, *plans[1].prepare_cce_batch(0, plans[1][0])), nearby := grad(model, *plans[2].prepare_cce_batch(0, plans[2][0])))  # noqa: E501
    mx.eval(reordered := grad(model, *plans[3].prepare_cce_batch(0, plans[3][0])))
    laid = []
    for compacted in (False, True) if kind != "dpo" else ():  # fixed-shape regression: repeats summed once match
        plans[1].configure_cce_compaction(compacted, kind=kind)
        with monkeypatch.context() as patched:
            patched.setattr(p, "_repeated_prompt_layout", lambda *a, layout=p._repeated_prompt_layout: laid.append(1) or layout(*a))  # noqa: E501
            mx.eval(once := grad(model, *plans[1].prepare_cce_batch(0, plans[1][0])))
            engaged, laid[:] = bool(laid), []
            patched.setattr(p, "_repeated_prompt_span", lambda *_: None)
            mx.eval(each := grad(model, *plans[1].prepare_cce_batch(0, plans[1][0])))
        differing = [n for (n, a), (_, b) in zip(tree_flatten(once), tree_flatten(each)) if not mx.array_equal(a, b).item()]  # noqa: E501
        assert engaged == (family == "gemma4") and not laid and differing == []  # only Gemma 4's head is softcapped
    mx.eval(regrouped := moved if compiled else mx.compile(lambda *b: grad(model, *b), inputs=model.state, outputs=model.state)(*plans[0].prepare_cce_batch(0, plans[0][0])))  # noqa: E501
    for (name, want), (_, got), (_, a), (_, b), (_, c), (_, r), (_, g) in zip(*map(tree_flatten, (alone, together, at_split, nearby, moved, reordered, regrouped))):  # noqa: E501
        noise = mx.maximum(mx.maximum(mx.abs(c - want), mx.abs(r - want)), mx.abs(g - want))
        bound = 1e-5 + 1e-5 * mx.abs(want) + 16 * noise + noise.max()
        if family == "qwen3_5":  # The GDN backward sums rows' prompt cotangents first, which no per-row path does.
            bound = bound + 4 * mx.minimum(mx.abs(a - b), 3e-4 * mx.abs(want))
        if name == "0.2" and family == "qwen3_5" and kind != "dpo":
            # ORPO/CPO logit means include padding; only the per-row path masks it out of the GDN scan.
            padded = [p.PREFERENCE_EVAL_METRICS[kind].index(metric) for metric in ("logits/chosen", "logits/rejected")]
            bound = mx.where(mx.array([index in padded for index in range(want.size)]), mx.inf, bound)
        assert mx.abs(want).max().item() > 0 and (mx.abs(got - want) <= bound).all().item(), name


@metal_only
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_grpo_skipped_micro_step_opens_a_window_as_a_zero_gradient(tmp_path, monkeypatch, compiled):
    """Skipped micro-steps must update the model exactly as their real zero gradients do."""
    import types
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    from unsloth_zoo.mlx import generate as generate_module, grpo
    from unsloth_zoo.mlx.trainer import MLXGRPOConfig, MLXGRPOTrainer
    try:
        tokenizer = AutoTokenizer.from_pretrained(snapshot_download("Qwen/Qwen3-0.6B", allow_patterns=["*.json", "*.txt"], local_files_only=True))  # noqa: E501
    except Exception:
        pytest.skip("Qwen/Qwen3-0.6B's tokenizer is not cached")
    Qwen3ForCausalLM(Qwen3Config(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=len(tokenizer), tie_word_embeddings=True)).save_pretrained(tmp_path / "tiny")  # noqa: E501
    tokenizer.save_pretrained(tmp_path / "tiny")
    monkeypatch.setattr(generate_module, "generate_batch", lambda model, tokenizer, requests, defaults=None: [
        types.SimpleNamespace(token_ids=[100 + row % 3, 7], finish_reason="stop") for row in range(len(requests))])
    skips, skipped_stats = [], grpo.GRPOBatchPlan.skipped_stats
    def train(skip):
        rewarded = []  # only the second generation has unequal rewards: the second window is skipped whole
        reward = lambda completion_ids, **_: rewarded.append(1) or [float(c[0]) * (len(rewarded) == 2) for c in completion_ids]  # noqa: E731
        monkeypatch.setattr(grpo.GRPOBatchPlan, "skipped_stats", skip)
        model, tok = FastMLXModel.from_pretrained(str(tmp_path / "tiny"), load_in_4bit=False, max_seq_length=64)
        model = FastMLXModel.get_peft_model(model, random_state=3407, r=4, lora_alpha=8, lora_dropout=0, max_seq_length=64)
        trainer = MLXGRPOTrainer(model, tok, [{"prompt": f"Count apples {i}."} for i in range(4)], reward_funcs=reward, args=MLXGRPOConfig(  # noqa: E501
            output_dir=str(tmp_path / f"run{len(skips)}"), max_steps=2, per_device_train_batch_size=2, num_generations=2, steps_per_generation=2, gradient_accumulation_steps=4,  # noqa: E501
            max_completion_length=2, max_seq_length=64, loss_type="dapo", beta=0.0, learning_rate=1e-3, lr_scheduler_type="constant", warmup_steps=0,  # noqa: E501
            logging_steps=1, seed=0, compile=compiled, shuffle_dataset=False))
        trainer.train()
        assert trainer._global_step == 2
        return trainer, dict(tree_flatten(model.parameters()))
    skipped = train(lambda self, index: skips.append(skipped_stats(self, index)) or skips[-1])
    trained = train(lambda self, index: None)
    assert [stats is not None for stats in skips] == [True, True, False, False, True, True, True, True]
    assert any(mx.any(value != 0).item() for key, value in trained[1].items() if "lora_b" in key)
    assert all(mx.array_equal(value, trained[1][key]).item() for key, value in skipped[1].items())


def _tower_class(model):
    """Until its weights are read the vision tower has another class, dropped at the first run."""
    loaded = type(model.vision_tower)
    return getattr(loaded, "_unsloth_reads_when_called", loaded)


# Pin random_state in get_peft_model: omitted, each call draws a new adapter (#3872).
def _kept_old_logps_match_scored(monkeypatch, train, rtol=0.0, atol=0.0):
    import numpy as np
    from unsloth_zoo.mlx import grpo
    olds, runs, materialize = [], [], grpo.GRPOBatchPlan.materialize
    monkeypatch.setattr(grpo.GRPOBatchPlan, "materialize", lambda self, index, **kw: (
        lambda out: olds[-1].append(out[5]) or out)(materialize(self, index, **kw)))
    for scored in ("1", "0"):
        monkeypatch.setenv("UNSLOTH_GRPO_SCORE_OLD_LOGPS", scored)
        olds.append([])
        trainer = train()
        runs.append((trainer._train_loss_history, dict(tree_flatten(trainer.model.parameters()))))
    (scored, kept), ((losses, params), (again, retrained)) = olds, runs
    known = [flag.item() for _, flag in kept]
    assert len(scored) == len(kept) and not any(isinstance(old, tuple) for old in scored)
    assert all(np.array_equal(table, old) for (table, _), flag, old in zip(kept, known, scored) if flag)
    assert np.allclose(losses, again, rtol=rtol, atol=0) and all(mx.allclose(value, retrained[key], rtol=rtol, atol=atol).item() for key, value in params.items())  # noqa: E501
    return [not flag for flag in known]


@metal_only
@pytest.mark.parametrize("iterations,spg,accum,beta,compiled,prefix,dead,deferred", [
    (2, 2, 2, 0.0, False, False, False, [1, 1, 0, 0]), (2, 2, 2, 0.04, True, False, False, [1, 1, 0, 0]),
    (3, 4, 2, 0.0, True, False, False, [1, 1] + [0] * 10), (1, 2, 1, 0.0, True, False, False, [1, 0]),
    (2, 2, 2, 0.0, True, True, False, [1, 1, 0, 0]),
    (2, 2, 2, 0.0, True, False, True, [1, 0, 0, 0]),  # each generation's second group has no advantage: skipped
])
def test_grpo_first_passes_keep_the_old_log_probs_a_forward_scores(tmp_path, monkeypatch, iterations, spg, accum, beta, compiled, prefix, dead, deferred):  # noqa: E501
    import types
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    from unsloth_zoo.mlx import generate as generate_module, grpo
    from unsloth_zoo.mlx.trainer import MLXGRPOConfig, MLXGRPOTrainer
    try:
        tokenizer = AutoTokenizer.from_pretrained(snapshot_download("Qwen/Qwen3-0.6B", allow_patterns=["*.json", "*.txt"], local_files_only=True))  # noqa: E501
    except Exception:
        pytest.skip("Qwen/Qwen3-0.6B's tokenizer is not cached")
    Qwen3ForCausalLM(Qwen3Config(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=len(tokenizer), tie_word_embeddings=True)).save_pretrained(tmp_path / "tiny")  # noqa: E501
    tokenizer.save_pretrained(tmp_path / "tiny")
    monkeypatch.setattr(generate_module, "generate_batch", lambda model, tokenizer, requests, defaults=None: [
        types.SimpleNamespace(token_ids=[100 + row % 3] * (1 + row % 4) + [7], finish_reason="stop") for row in range(len(requests))])  # noqa: E501

    def train():
        model, tok = FastMLXModel.from_pretrained(str(tmp_path / "tiny"), load_in_4bit=False, max_seq_length=128)
        model = FastMLXModel.get_peft_model(model, random_state=3407, r=4, lora_alpha=8, lora_dropout=0, max_seq_length=128)
        trainer = MLXGRPOTrainer(model, tok, [{"prompt": "apples " * 40 * prefix + f"Count apples {i}."} for i in range(8)], reward_funcs=lambda prompts, completion_ids, **_: [0.0 if dead and p.endswith(("1.", "3.", "5.", "7.")) else float(len(c) + c[0]) for p, c in zip(prompts, completion_ids)], args=MLXGRPOConfig(  # noqa: E501
            output_dir=str(tmp_path / "run"), max_steps=2 * spg * iterations // accum, per_device_train_batch_size=2, num_generations=2, steps_per_generation=spg, gradient_accumulation_steps=accum, num_iterations=iterations,  # noqa: E501
            max_completion_length=6, max_seq_length=128, prefix_grouper=None if prefix else False, loss_type="dapo", beta=beta, learning_rate=1e-3, lr_scheduler_type="constant", warmup_steps=0,  # noqa: E501
            logging_steps=1, seed=0, compile=compiled, shuffle_dataset=False))
        trainer.train()
        return trainer
    shared, prefix_ids = [], grpo.GRPOBatchPlan._prefix_ids
    monkeypatch.setattr(grpo.GRPOBatchPlan, "_prefix_ids", lambda *a: shared.append(prefix_ids(*a)) or shared[-1])
    assert _kept_old_logps_match_scored(monkeypatch, train) == [bool(d) for d in deferred] * 2
    assert {ids is not None for ids in shared} == {prefix}


@metal_only
@pytest.mark.parametrize("head", ["dense", "quantized", "softcap"])
def test_grpo_cce_scores_like_the_logits(monkeypatch, head):
    from unsloth_zoo.mlx import grpo as g
    mx.random.seed(947)
    _record_cce_rows(monkeypatch, flags := [])
    calls, objective = [], g.GRPOObjective(beta=0.04, temperature=0.7, max_completion_length=40)
    model = _cce_text_model(2053, 64, quantized=head == "quantized", calls=calls, softcap=0.5 if head == "softcap" else 0.0)
    tokens = (mx.arange(4 * 48).reshape(4, 48) * 7 + 3) % 2053
    old = g.completion_logps(model, tokens, 0.7) + 0.05
    batch = (tokens, mx.array([[5, 48], [9, 40], [13, 33], [3, 48]]), mx.array([2.0, 100.0]), mx.array([1.0, -1.0, 0.5, -0.5]), mx.array([1, 1, 0, 1]), old, old - 0.1)  # noqa: E501
    mx.eval(expected := nn.value_and_grad(model, g.make_grpo_loss_fn(objective))(model, *batch))
    calls.clear()
    cce = g.make_grpo_cce_loss_fn(model, objective)
    mx.eval(actual := mx.compile(lambda *b: nn.value_and_grad(model, cce)(model, *b), inputs=model.state, outputs=model.state)(*batch))
    assert ("model" in calls) is (head == "softcap") is (cce._unsloth_grpo_scorer is None)  # a softcap keeps the logits
    flat = lambda out: [*out[0], *(value for _, value in tree_flatten(out[1]))]
    assert all(mx.allclose(want, got, atol=1e-4, rtol=2e-4).item() for want, got in zip(flat(expected), flat(actual)))
    assert flags == [head == "quantized"] * (head != "softcap")
    plan = object.__new__(g.GRPOBatchPlan)
    vars(plan).update(with_reference=False, score_temperature=0.7, _prefix=False, truncated_support=None,
                      token_advantages=False, stop_ids_for=lambda _: ())
    plan.bind(model, [], trainer_state=None, scorer=cce._unsloth_grpo_scorer)
    # Old-policy and eval scores, taken while training, keep the loss-only kernel.
    mx.eval(plan._logps(model, tokens, batch[1]), g.make_grpo_eval_fn(objective, scorer=cce._unsloth_grpo_scorer)(model, *batch))
    assert not any(flags[1:])
    # Must equal the step's log-probs bitwise so a first iteration's ratio is exactly 1.
    step = g.grpo_logps(0.7, cce._unsloth_grpo_scorer, differentiated=True)(model, tokens, batch[1])
    assert mx.array_equal(step, plan._logps(model, tokens, batch[1])).item()


@metal_only
@pytest.mark.parametrize("tower,beta,prefix,scored_runs,kept_runs", [
    ("frozen", 0.0, False, 1, 1), ("frozen", 0.04, False, 1, 1), ("frozen", 0.0, True, 1, 1),
    # Per generation: two old scorings (none if kept), two reference ones, their rollouts, four steps.
    ("trained", 0.0, False, 8, 4), ("frozen-lora", 0.04, False, 12, 8),
])
def test_grpo_first_pass_ratio_is_one_for_image_prompts(tmp_path, monkeypatch, tower, beta, prefix, scored_runs, kept_runs):  # noqa: E501
    """Gemma 4's compiled vision helper is bypassed by traced inputs: scorer and step must trace alike."""
    import shutil, types, PIL.Image, mlx_vlm.utils, mlx_vlm.models.gemma4 as gemma4
    from huggingface_hub import snapshot_download
    from unsloth_zoo.mlx import generate as generate_module, grpo, trainer as mlx_trainer
    try:  # A tiny random Gemma 4 from the real config and processor; weights are never fetched.
        source = snapshot_download("mlx-community/gemma-4-e2b-it-4bit", allow_patterns=["*.json", "*.jinja"], local_files_only=True)
    except Exception:
        pytest.skip("mlx-community/gemma-4-e2b-it-4bit's processor files are not cached")
    shutil.copytree(source, checkpoint := tmp_path / "tiny", ignore=shutil.ignore_patterns("*.index.json", "*.safetensors", "*.bin"))  # noqa: E501
    config = {k: v for k, v in json.loads((checkpoint / "config.json").read_text()).items() if not k.startswith("quantization")}
    config["text_config"].update(hidden_size=64, num_hidden_layers=2, layer_types=["sliding_attention", "full_attention"], intermediate_size=128, num_attention_heads=2, head_dim=32, global_head_dim=32, hidden_size_per_layer_input=8, num_kv_shared_layers=0)  # noqa: E501
    config.update(audio_config=None)
    config["vision_config"].update(hidden_size=64, num_hidden_layers=1, intermediate_size=128, num_attention_heads=1, num_key_value_heads=1)  # noqa: E501
    (checkpoint / "config.json").write_text(json.dumps(config))
    mx.random.seed(5)
    tiny = gemma4.Model(mlx_vlm.utils.update_module_configs(gemma4.ModelConfig.from_dict(params := dict(config)), gemma4, params, ["text", "vision"]))  # noqa: E501
    tiny.set_dtype(mx.bfloat16)
    mx.save_safetensors(str(checkpoint / "model.safetensors"), dict(tree_flatten(tiny.parameters())), {"format": "mlx"})
    monkeypatch.setattr(generate_module, "generate_batch", lambda model, processor, requests, defaults=None: [
        types.SimpleNamespace(token_ids=[100 + row % 7] * (2 + row % 5), finish_reason="stop") for row in range(len(requests))])
    scored, terms, pairs, gaps, calls, own, shared = grpo._scored_as_step, grpo.grpo_terms, [], [], [], [], grpo._shared_prefix_hidden

    def rolled_out(logps, step_compiled):
        score = scored(logps, step_compiled)

        def run(model, batch, lengths, indices, prefix):
            mx.eval(grpo.completion_logps(model, batch, 1.0))
            plain = lambda inputs: inputs and {k: v for k, v in inputs.items() if k != "cached_image_features"}  # noqa: E731
            own.append(1)  # `own` leaves these comparison tower runs uncounted.
            gaps.append(mx.abs(logps(model, batch, lengths, indices, prefix) - logps(model, plain(batch), lengths, indices, plain(prefix))).max().item())  # noqa: E501
            own.clear()
            return score(model, batch, lengths, indices, prefix)
        return run
    monkeypatch.setattr(grpo, "_scored_as_step", rolled_out)
    monkeypatch.setattr(grpo, "grpo_terms", lambda objective, new, advantages, mask, *, old=None, ref=None, **rest: pairs.append(
        (mx.stop_gradient(new), old, mask)) or terms(objective, new, advantages, mask, old=old, ref=ref, **rest))
    monkeypatch.setattr(grpo, "_shared_prefix_hidden", lambda *args: calls.append("prefix") or shared(*args))
    monkeypatch.setenv("UNSLOTH_GRPO_PREFIX_GROUPER_TOKR", "0")
    runs = []
    data = [{"prompt": [{"role": "user", "content": f"Describe picture {i}." + " Look closely." * 16}], "image": PIL.Image.new("RGB", (64, 64), (60 * i, 90, 160))} for i in range(2)]  # noqa: E501

    def train():
        model, processor = FastMLXModel.from_pretrained(str(checkpoint), load_in_4bit=False, max_seq_length=1024)
        if not runs:  # the tower as loading leaves it
            tower_class = _tower_class(model)
            run_tower = tower_class.__call__
            monkeypatch.setattr(tower_class, "__call__", lambda *args, **kw: not own and calls.append("tower") or (
                mx.concatenate([out := run_tower(*args, **kw), mx.zeros_like(out)], axis=-2)))
        model = FastMLXModel.get_peft_model(model, random_state=3407, r=4, lora_alpha=8, max_seq_length=1024, finetune_vision_layers=tower != "frozen")
        if tower == "frozen-lora":
            model.vision_tower.freeze()
        assert any(key.startswith("vision_tower") for key, _ in tree_flatten(model.trainable_parameters())) is (tower == "trained")
        trainer = mlx_trainer.MLXGRPOTrainer(model, processor, data, processor=processor, args=mlx_trainer.MLXGRPOConfig(  # noqa: E501
            output_dir=str(tmp_path / "out"), max_steps=2, per_device_train_batch_size=2, num_generations=2, num_iterations=2, gradient_accumulation_steps=2, max_completion_length=8,  # noqa: E501
            max_seq_length=1024, logging_steps=1, loss_type="dapo", beta=beta, compile=False, shuffle_dataset=False, prefix_grouper=prefix), reward_funcs=lambda completion_ids, **_: [float(len(c)) for c in completion_ids])  # noqa: E501
        calls.clear()
        trainer.train()
        runs.append((calls.count("tower"), "prefix" in calls))
        return trainer
    assert _kept_old_logps_match_scored(monkeypatch, train) == [True, True, False, False]
    assert runs == [(scored_runs, prefix), (kept_runs, prefix)]
    # The scored run's first pass: its own forward's log-probs.
    assert len(pairs) == 8 and all(old is not None for _, old, _ in pairs)
    for new, old, mask in pairs[:2]:
        assert mx.array_equal(mx.where(mask > 0, new, 0), mx.where(mask > 0, old, 0)).item()
    assert max(gaps) <= 1e-4


@metal_only
@pytest.mark.parametrize("refused", [False, True])
def test_compiled_vision_grpo_first_pass_ratio_is_one(tmp_path, monkeypatch, recwarn, refused):
    """The frozen tower runs once per generation, ahead of every trace."""
    import random, shutil, types, PIL.Image, mlx_vlm.utils, mlx_vlm.models.qwen3_5 as qwen3_5
    from huggingface_hub import snapshot_download
    from unsloth_zoo.mlx import generate as generate_module, trainer as mlx_trainer
    if refused:
        monkeypatch.setattr("unsloth_zoo.mlx.grpo._PREFIX_VLM_MODEL_TYPES", ())
    try:  # Tiny random Qwen3.5 from the real config and processor; weights are never fetched.
        source = snapshot_download("mlx-community/Qwen3.5-0.8B-4bit", allow_patterns=["*.json", "*.jinja"], local_files_only=True)
    except Exception:
        pytest.skip("mlx-community/Qwen3.5-0.8B-4bit's processor files are not cached")
    shutil.copytree(source, checkpoint := tmp_path / "tiny", ignore=shutil.ignore_patterns("*.index.json", "*.safetensors", "*.bin"))  # noqa: E501
    config = {k: v for k, v in json.loads((checkpoint / "config.json").read_text()).items() if not k.startswith("quantization")}
    config["text_config"].update(hidden_size=256, num_hidden_layers=4, layer_types=["linear_attention"] * 3 + ["full_attention"], intermediate_size=512, num_attention_heads=4, num_key_value_heads=2, head_dim=128, linear_num_key_heads=4, linear_num_value_heads=4, linear_key_head_dim=64, linear_value_head_dim=64)  # noqa: E501
    config["vision_config"].update(depth=2, hidden_size=256, intermediate_size=1024, num_heads=4, out_hidden_size=256)
    (checkpoint / "config.json").write_text(json.dumps(config))
    mx.random.seed(5)
    tiny = qwen3_5.Model(mlx_vlm.utils.update_module_configs(qwen3_5.ModelConfig.from_dict(params := dict(config)), qwen3_5, params, ["text", "vision"]))  # noqa: E501
    tiny.set_dtype(mx.bfloat16)
    mx.save_safetensors(str(checkpoint / "model.safetensors"), dict(tree_flatten(tiny.parameters())), {"format": "mlx"})
    monkeypatch.setattr(generate_module, "generate_batch", lambda model, processor, requests, defaults=None: [
        types.SimpleNamespace(token_ids=[100 + row % 7] * (2 + row % 5), finish_reason="stop") for row in range(len(requests))])
    rng = random.Random(0)
    data = [{"prompt": [{"role": "user", "content": " ".join(rng.choice(("apples", "orchard", "market")) for _ in range(3)) + f" Describe the picture in one sentence. Then say {i}."}], "image": PIL.Image.new("RGB", (224, 224), (rng.randint(0, 255), rng.randint(0, 255), 128))} for i in range(2)]  # noqa: E501
    trainers, calls = [], []

    def train():
        model, processor = FastMLXModel.from_pretrained(str(checkpoint), load_in_4bit=False, max_seq_length=1024)
        if not trainers:  # the tower as loading leaves it
            tower_class = _tower_class(model)
            run_tower = tower_class.__call__
            monkeypatch.setattr(tower_class, "__call__", lambda *args, **kw: calls.append(1) or run_tower(*args, **kw))
        trainers.append(mlx_trainer.MLXGRPOTrainer(FastMLXModel.get_peft_model(model, random_state=3407, r=8, lora_alpha=8, lora_dropout=0, max_seq_length=1024), processor, data, processor=processor, args=mlx_trainer.MLXGRPOConfig(  # noqa: E501
            output_dir=str(tmp_path / "out"), max_steps=2, per_device_train_batch_size=4, gradient_accumulation_steps=2, num_generations=4, num_iterations=2, max_completion_length=8, max_seq_length=1024, loss_type="dapo",  # noqa: E501
            beta=0.0, logging_steps=1, seed=3, compile=True, gradient_checkpointing=False, epsilon=1e-7, epsilon_high=1e-7, prefix_grouper=refused),  # noqa: E501
            reward_funcs=lambda completion_ids, **_: [float(len(c) + sum(c) % 7) for c in completion_ids]))
        calls.clear()
        assert trainers[-1].train()["compile_scope"] == "full_step"
        assert len(calls) == 1, len(calls)
        return trainers[-1]
    # Compiled, two runs scored alike already differ by ~1e-6.
    assert _kept_old_logps_match_scored(monkeypatch, train, rtol=1e-4, atol=1e-6) == [True, True, False, False]
    assert any("prefix_grouper is off, since model_type" in str(w.message) for w in recwarn) == refused
    assert [[entry["clip_ratio/region_mean"] for entry in trainer.state.log_history if "clip_ratio/region_mean" in entry][0] for trainer in trainers] == [0.0, 0.0]  # noqa: E501


@metal_only
def test_compiled_grpo_scorer_draws_fresh_noise_in_step_with_eager():
    from unsloth_zoo.mlx import grpo
    model, batch = nn.Sequential(nn.Linear(8, 8), nn.Dropout(0.5)), mx.ones((2, 8))
    compiled, eager = (grpo._scored_as_step(lambda model, batch, *_: model(batch), lambda c=c: c) for c in (1, 0))
    runs = []
    for score in (compiled, eager):
        mx.random.seed(0)
        runs.append([score(model, batch, None), score(model, batch, None)])
        runs[-1].append(mx.random.state[0])
        mx.eval(runs[-1])
    assert not mx.array_equal(runs[0][0], runs[0][1])
    assert all(mx.array_equal(c, e) for c, e in zip(runs[0][:2], runs[1][:2]))
    assert mx.array_equal(runs[0][2], runs[1][2])


@metal_only
def test_compiled_grpo_scorer_falls_back_to_eager_when_compile_fails(monkeypatch):
    from unsloth_zoo.mlx import grpo
    model, batch = nn.Sequential(nn.Linear(8, 8), nn.Dropout(0.5)), mx.ones((2, 8))
    eager = grpo._scored_as_step(lambda model, batch, *_: model(batch), lambda: False)
    mx.random.seed(0)
    want = eager(model, batch, None)
    mx.eval(want)

    def broken(fn, **_):
        def run(*args):
            mx.random.uniform()  # a trace that drew from the stream before failing
            raise RuntimeError("trace failed")
        return run
    monkeypatch.setattr(mx, "compile", broken)
    scored = grpo._scored_as_step(lambda model, batch, *_: model(batch), lambda: True)
    mx.random.seed(0)
    with pytest.warns(RuntimeWarning, match="scoring eagerly"):
        got = scored(model, batch, None)
    assert mx.array_equal(got, want).item()


@metal_only
@pytest.mark.parametrize("beta,lora,score_old", [(0.0, True, False), (0.04, True, False), (0.04, True, True), (0.04, False, False)])  # full fine-tune: arrays swap  # noqa: E501
def test_compiled_vision_grpo_steps_match_eager(tmp_path, monkeypatch, beta, lora, score_old):
    import shutil, types, numpy as np, PIL.Image, mlx_vlm.utils, mlx_vlm.models.qwen2_5_vl as qwen2_5_vl
    from huggingface_hub import snapshot_download
    from unsloth_zoo.mlx import generate as generate_module, grpo, trainer as mlx_trainer
    try:  # Tiny random Qwen2.5-VL from the real config and processor; weights are never fetched.
        source = snapshot_download("Qwen/Qwen2.5-VL-3B-Instruct", allow_patterns=["*.json", "*.txt"], local_files_only=True)
    except Exception:
        pytest.skip("Qwen/Qwen2.5-VL-3B-Instruct's processor files are not cached")
    shutil.copytree(source, checkpoint := tmp_path / "tiny", ignore=shutil.ignore_patterns("*.index.json", "*.safetensors", "*.bin"))  # noqa: E501
    config = {**json.loads((checkpoint / "config.json").read_text()), **dict(hidden_size=128, num_hidden_layers=2, intermediate_size=256, num_attention_heads=1, num_key_value_heads=1)}  # noqa: E501
    config["vision_config"].update(depth=2, hidden_size=64, intermediate_size=128, num_heads=2, out_hidden_size=128, fullatt_block_indexes=[1])  # noqa: E501
    (checkpoint / "config.json").write_text(json.dumps(config))
    tiny = qwen2_5_vl.Model(mlx_vlm.utils.update_module_configs(qwen2_5_vl.ModelConfig.from_dict(params := dict(config)), qwen2_5_vl, params, ["text", "vision"]))  # noqa: E501
    mx.save_safetensors(str(checkpoint / "model.safetensors"), dict(tree_flatten(tiny.parameters())), {"format": "mlx"})
    monkeypatch.setattr(generate_module, "generate_batch", lambda model, processor, requests, defaults=None: [
        types.SimpleNamespace(token_ids=[100 + row % 7] * (2 + row % 5), finish_reason="stop") for row in range(len(requests))])
    data = [{"prompt": [{"role": "user", "content": f"Describe picture {i}."}], "image": PIL.Image.new("RGB", (56, 56 + 28 * (i % 2)), (40 * i, 90, 160))} for i in range(4)]  # noqa: E501
    gaps, scored_as_step = [], grpo._scored_as_step
    def checked(logps, step_compiled):
        traced, eager = scored_as_step(logps, step_compiled), scored_as_step(logps, lambda: False)
        def score(model, *args):
            out = traced(model, *args)
            if step_compiled():
                gaps.append(float(mx.abs(out - eager(model, *args)).max()))
            return out
        return score
    monkeypatch.setattr(grpo, "_scored_as_step", checked)
    def train(compiled):
        mx.random.seed(11)
        model, processor = FastMLXModel.from_pretrained(str(checkpoint), load_in_4bit=False, max_seq_length=256)
        model = FastMLXModel.get_peft_model(model, random_state=3407, r=4, lora_alpha=8, max_seq_length=256) if lora else model
        trainer = mlx_trainer.MLXGRPOTrainer(model, processor, data, processor=processor, args=mlx_trainer.MLXGRPOConfig(  # noqa: E501
            output_dir=str(tmp_path / str(compiled)), max_steps=2 + (beta > 0), per_device_train_batch_size=2, num_generations=2, steps_per_generation=2, gradient_accumulation_steps=2, max_completion_length=8,  # noqa: E501
            max_seq_length=256, logging_steps=1, loss_type="grpo", beta=beta, num_iterations=1 + (beta > 0), max_grad_norm=1.0, compile=compiled, shuffle_dataset=False), reward_funcs=lambda prompts, completion_ids, **_: [float(len(c)) * (str(p).count("picture 1") + str(p).count("picture 3")) for p, c in zip(prompts, completion_ids)])  # noqa: E501
        return trainer, trainer.train()
    monkeypatch.setenv("UNSLOTH_GRPO_SCORE_OLD_LOGPS", str(int(score_old)))
    (eager, _), (compiled, result) = train(False), train(True)
    # With a KL term, step 3 scores generation 2's reference two updates on.
    assert len(gaps) == ((8 if score_old else 4) if beta else 0) and max(gaps, default=0) <= 1e-5
    assert result["compile_enabled"] and result["compile_scope"] == "full_step" and compiled._compile_shape_guard_report.action in ("exact", "bucket")  # noqa: E501
    eager_generations = [entry["frac_generations_eager"] for entry in compiled.state.log_history if "frac_generations_eager" in entry]  # noqa: E501
    # A KL term keeps zero-advantage rows, so every generation compiles.
    assert {0.0, 1.0} <= set(eager_generations) if not beta else set(eager_generations) == {0.0}
    assert eager._compile_shape_guard_report.reason == "grpo_vision_eager" and min(eager._grad_norm_history) > 0
    assert np.allclose(eager._train_loss_history, compiled._train_loss_history, atol=1e-5) and np.allclose(eager._grad_norm_history, compiled._grad_norm_history, rtol=1e-3)  # noqa: E501


@metal_only
@pytest.mark.parametrize("family,checkpointed,compiled", [("llama", False, True), ("llama", True, False), ("qwen2", True, True), ("qwen3", False, False)])  # noqa: E501
def test_grpo_shared_prefix_matches_each_row_alone(monkeypatch, family, checkpointed, compiled):
    import importlib
    from types import SimpleNamespace
    import numpy as np
    from mlx_lm.tuner.lora import LoRALinear
    from unsloth_zoo.mlx import grpo as g
    from unsloth_zoo.mlx.preference import _make_preference_cce_scorer
    mod, rng, size = importlib.import_module(f"mlx_lm.models.{family}"), np.random.default_rng(5), 3
    monkeypatch.setattr(g, "_shared_prefix_hidden", lambda *a, f=g._shared_prefix_hidden: forwards.append(1) or f(*a))
    forwards = []
    mx.random.seed(3)
    model = mod.Model(mod.ModelArgs.from_dict(dict(model_type=family, hidden_size=64, num_hidden_layers=2, intermediate_size=96, num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=301, rope_theta=10000.0, max_position_embeddings=512, head_dim=16, tie_word_embeddings=family == "qwen2")))  # noqa: E501
    model.freeze()
    for layer in model.model.layers:
        for name in ("q_proj", "k_proj", "v_proj"):
            setattr(layer.self_attn, name, adapter := LoRALinear.from_base(getattr(layer.self_attn, name), r=4, scale=2.0))
            adapter.lora_b = mx.random.normal(adapter.lora_b.shape) * 0.05
    mx.eval(model.parameters())
    # A 64-token prompt shares 32 tokens: its 64th predicts the first completion token.
    rows = [prompt + rng.integers(3, 301, n).tolist() for prompt in (rng.integers(3, 301, p).tolist() for p in (64, 77)) for n in rng.integers(5, 40, size)]  # noqa: E501
    lengths = np.array([[64 if index < size else 77, len(row)] for index, row in enumerate(rows)], dtype=np.int32)
    packed = np.zeros((len(rows), 128), dtype=np.int32)
    for index, row in enumerate(rows):
        packed[index, :len(row)] = row
    prefix = g.GRPOBatchPlan._prefix_ids(SimpleNamespace(_prefix=True, num_generations=size, _prefix_tokr=1.0, _prefix_shapes=set(), _processor=None), packed, lengths)  # noqa: E501
    assert prefix.shape == (2, 32)
    logps, weights = g.grpo_logps(0.7, _make_preference_cce_scorer(model, temperature=0.7), differentiated=True), mx.array(rng.normal(size=(len(rows), 127)).astype(np.float32))  # noqa: E501

    def each_row(model):
        values = [logps(model, mx.array([row]), mx.array(lengths[index:index + 1]))[0] for index, row in enumerate(rows)]
        return sum((value * weights[index, :value.shape[0]]).sum() for index, value in enumerate(values)), values

    def shared(model, batch, lengths, indices, prefix, weights):
        values = logps(model, batch, lengths, indices, prefix)
        return (values * weights).sum(), values

    mx.eval(alone := nn.value_and_grad(model, each_row)(model))
    if checkpointed:
        mlx_utils.apply_gradient_checkpointing(model)
    try:
        run = lambda *b: nn.value_and_grad(model, shared)(model, *b)  # noqa: E731
        run = mx.compile(run, inputs=model.state, outputs=model.state) if compiled else run
        batch = (mx.array(packed), mx.array(lengths), mx.array(g.grpo_cce_indices(lengths.tolist(), 128, 512)), prefix)
        mx.eval(together := run(*batch, weights), scored := g._scored_as_step(logps, lambda: compiled)(model, *batch))
    finally:
        mlx_utils.remove_gradient_checkpointing(model)
    (total, values), grads = together
    # Old log-probs through the step's own (shared) forward, so a first ratio is exactly 1.
    assert len(forwards) == 2 and mx.array_equal(scored, values).item()
    assert abs(total.item() - alone[0][0].item()) < 1e-4
    for index, value in enumerate(alone[0][1]):
        assert mx.allclose(values[index, :value.shape[0]], value, atol=1e-5).item() and not values[index, value.shape[0]:].any().item()  # noqa: E501
    for (name, want), (_, got) in zip(tree_flatten(alone[1]), tree_flatten(grads)):
        assert mx.abs(want).max().item() > 0 and mx.allclose(got, want, atol=1e-5, rtol=1e-4).item(), name


def _undo_gated_delta_patches_after(monkeypatch):
    import importlib, sys
    importlib.import_module("mlx_lm.models.gated_delta")
    for key, module in list(sys.modules.items()):
        if key.startswith(("mlx_lm.models", "mlx_vlm.models")):
            for name in ("gated_delta_update", "_unsloth_gated_delta_original", "_unsloth_gated_delta_patched"):
                absent = name not in vars(module)
                monkeypatch.setattr(module, name, vars(module).get(name), raising=False)
                if absent:  # teardown undoes both in reverse, leaving it absent again
                    monkeypatch.delattr(module, name)


_SHRUNK_VLM_STACKS = {
    "qwen3_5": (dict(hidden_size=64, intermediate_size=128, num_hidden_layers=4, full_attention_interval=2, layer_types=["linear_attention", "full_attention"] * 2, num_attention_heads=2, num_key_value_heads=1, linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=32, linear_value_head_dim=32), dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64)),  # noqa: E501
    # A 24-token window bites on both sides of the prompt; layers 2 and 3 read layers 0 and 1's K/V.
    "gemma4": (dict(hidden_size=64, intermediate_size=128, num_hidden_layers=4, layer_types=["sliding_attention", "full_attention"] * 2, num_kv_shared_layers=2, num_attention_heads=2, head_dim=32, global_head_dim=64, hidden_size_per_layer_input=16, sliding_window=24), dict(num_hidden_layers=1, hidden_size=32, intermediate_size=64, num_attention_heads=2, num_key_value_heads=2, head_dim=16, global_head_dim=16)),  # noqa: E501
}


@metal_only
@pytest.mark.parametrize("repo,image,checkpointed", [("mlx-community/Qwen3.5-0.8B-4bit", False, True), ("mlx-community/Qwen3.5-0.8B-4bit", True, False), ("mlx-community/gemma-4-e2b-it-4bit", False, False), ("mlx-community/gemma-4-e2b-it-4bit", True, True)])  # noqa: E501
def test_vision_grpo_shared_prefix_matches_each_row_alone(monkeypatch, tmp_path, repo, image, checkpointed):
    import importlib, shutil, numpy as np, PIL.Image, mlx_vlm.utils
    from types import SimpleNamespace
    from huggingface_hub import snapshot_download
    from unsloth_zoo.mlx import grpo as g
    from unsloth_zoo.mlx.compile import model_has_gated_delta_layers
    from unsloth_zoo.gated_delta_vjp import patch_gated_delta, patch_gated_delta_vlm, patch_gated_delta_vlm_shared
    from unsloth_zoo.mlx.preference import _make_preference_cce_scorer
    try:  # the real config and processor, shrunk; the weights are never read
        source = snapshot_download(repo, allow_patterns=["*.json", "*.jinja", "*.txt"], local_files_only=True)
    except Exception:
        pytest.skip(f"{repo}'s processor files are not cached")
    shutil.copytree(source, checkpoint := tmp_path / "tiny", ignore=shutil.ignore_patterns("*.index.json", "*.safetensors", "README.md"))  # noqa: E501
    config = {key: value for key, value in json.loads((checkpoint / "config.json").read_text()).items() if key not in ("quantization", "quantization_config", "audio_config")}  # noqa: E501
    for part, shrunk in zip(("text_config", "vision_config"), _SHRUNK_VLM_STACKS[config["model_type"]]):
        config[part].update(shrunk)
    (checkpoint / "config.json").write_text(json.dumps(config))
    module = importlib.import_module(f"mlx_vlm.models.{config['model_type']}")
    mx.random.seed(3)
    tiny = module.Model(mlx_vlm.utils.update_module_configs(module.ModelConfig.from_dict(params := dict(config)), module, params, ["text", "vision"]))  # noqa: E501
    # A zero-initialized gate or norm would cut the path under test.
    weights = {name: mx.random.normal(value.shape) * 0.02 if mx.issubdtype(value.dtype, mx.floating) and not value.any().item() else value for name, value in tree_flatten(tiny.parameters())}  # noqa: E501
    mx.save_safetensors(str(checkpoint / "model.safetensors"), weights, {"format": "mlx"})
    model, processor = FastMLXModel.from_pretrained(str(checkpoint), load_in_4bit=False, max_seq_length=512)
    # The trainer's gated-delta kernels: rows given the prompt's state take the ops VJP.
    _undo_gated_delta_patches_after(monkeypatch)
    patch_gated_delta_vlm(), patch_gated_delta_vlm_shared(), patch_gated_delta()
    model = FastMLXModel.get_peft_model(model, random_state=3407, r=4, lora_alpha=8, max_seq_length=512, finetune_vision_layers=image, use_gradient_checkpointing=False)  # noqa: E501
    for _, adapter in mlx_utils.iter_mlx_lora_modules(model):
        adapter.lora_b = mx.random.normal(adapter.lora_b.shape) * 0.05
    model.set_dtype(mx.float32)
    model.train()
    mx.eval(model.parameters())
    rng, size, words = np.random.default_rng(5), 3, "the quick brown fox jumps over a lazy dog by the river bank".split()
    prompts = [
        (list(encoded[0]), encoded[1:3]) for encoded in (
            g._encode_grpo_prompt(getattr(processor, "tokenizer", processor), {"prompt": [{"role": "user", "content": " ".join(rng.choice(words, count))}], "image": PIL.Image.new("RGB", (64, 64), (count * 3, 90, 160))}, processor, vision=True)  # noqa: E501
            for count in (36, 47))
    ] if image else [(rng.integers(3, 5000, count).tolist(), None) for count in (64, 77)]
    rows = [prompt + rng.integers(3, 5000, n).tolist() for prompt, _ in prompts for n in rng.integers(5, 40, size)]
    lengths = np.array([[len(prompts[index // size][0]), len(row)] for index, row in enumerate(rows)], dtype=np.int32)
    media = [prompts[index // size][1] for index in range(len(rows))] if image else None
    width = -(-max(map(len, rows)) // 32) * 32
    packed = np.zeros((len(rows), width), dtype=np.int32)
    for index, row in enumerate(rows):
        packed[index, :len(row)] = row
    vision = lambda batch, lengths, media, features=None: g._grpo_vision_batch(processor, model._config, batch, lengths, media)  # noqa: E731
    plan = SimpleNamespace(_prefix=True, num_generations=size, _prefix_tokr=1.0, _prefix_shapes=set(), _processor=processor, _model_config=model._config, _inputs=vision)  # noqa: E501
    prefix = g.GRPOBatchPlan._prefix_ids(plan, packed, lengths, media)
    assert prefix is not None and prefix["input_ids"].shape[0] == 2 and ("pixel_values" in prefix) == image
    temperature = 1.0 if config["model_type"] == "gemma4" else 0.7  # a softcapped head scores at temperature 1 only
    scorer = _make_preference_cce_scorer(model, temperature=temperature)
    logps, weights = g.grpo_logps(temperature, scorer, differentiated=True), mx.array(rng.normal(size=(len(rows), width - 1)).astype(np.float32))  # noqa: E501
    assert scorer is not None and g.grpo_prefix_problem(model, scorer, 512) is None

    def each_row(model):
        values = [logps(model, vision(np.array([row], dtype=np.int32), lengths[index:index + 1], media and media[index:index + 1]), mx.array(lengths[index:index + 1]))[0] for index, row in enumerate(rows)]  # noqa: E501
        return sum((value * weights[index, :value.shape[0]]).sum() for index, value in enumerate(values)), values

    def shared(model, batch, lengths, indices, prefix, weights):
        values = logps(model, batch, lengths, indices, prefix)
        return (values * weights).sum(), values

    mx.eval(alone := nn.value_and_grad(model, each_row)(model))
    if checkpointed:
        mlx_utils.apply_gradient_checkpointing(model)
    try:
        batch = (g.GRPOBatchPlan._inputs(plan, packed, lengths, media, ids_only=True), mx.array(lengths), mx.array(g.grpo_cce_indices(lengths.tolist(), width, 1024)), prefix)  # noqa: E501
        mx.eval(together := nn.value_and_grad(model, shared)(model, *batch, weights), scored := g._scored_as_step(logps, lambda: False)(model, *batch))  # noqa: E501
    finally:
        mlx_utils.remove_gradient_checkpointing(model)
    (total, values), grads = together
    assert mx.array_equal(scored, values).item()
    assert abs(total.item() - alone[0][0].item()) < 1e-4
    for index, value in enumerate(alone[0][1]):
        assert mx.allclose(values[index, :value.shape[0]], value, atol=1e-5).item() and not values[index, value.shape[0]:].any().item()  # noqa: E501
    # Bound is relative to the largest entry (fp32 noise); gated-delta kernel vs ops VJPs differ more.
    moved, bound = {}, 5e-4 if model_has_gated_delta_layers(model) else 3e-4
    for (name, want), (_, got) in zip(tree_flatten(alone[1]), tree_flatten(grads)):
        assert mx.abs(got - want).max().item() <= bound * mx.abs(want).max().item() + 1e-5, name
        moved[name] = mx.abs(want).max().item() > 0
    assert all(value for name, value in moved.items() if name.startswith("language_model")) and any(value for name, value in moved.items() if "vision" in name) == image  # noqa: E501


@metal_only
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("labeled", [False, True])
def test_text_eval_compacts_finite_batches(monkeypatch, quantized, labeled):
    from types import SimpleNamespace
    import numpy as np

    rows = []
    for row, width in enumerate((513, 507, 769)):
        ids = (np.arange(width) * (7 + row) + row) % 2053
        offset = width - 55 - row * 3
        labels = None
        if labeled:
            labels = np.full(width, -100, dtype=np.int32)
            positions = np.arange(offset + row, width, row + 2)
            labels[positions] = (positions * 19 + row) % 8192
            labels[1] = 7
            labels = tuple(labels)
        rows.append(_FiniteTextRow(tuple(ids), offset=offset, labels=labels))
    plan = FiniteTextBatchPlan(rows, [(0, None, 1), (2,), (None, None)],
                              max_seq_length=769, pad_id=0, minimum_width=2)
    mx.random.seed(927)
    model = _cce_text_model(2053, 64, quantized=quantized)
    model.set_dtype(mx.bfloat16)
    original, projected = mlx_utils._get_runtime_cce, []
    def factory(**kwargs):
        runtime = original(**kwargs)
        def record(hidden, *args):
            projected.append(hidden.shape[0])
            return runtime(hidden, *args)
        return record
    monkeypatch.setattr(mlx_utils, "_get_runtime_cce", factory)
    candidate = mlx_utils.make_cce_loss_fn(model)
    def baseline(model, *batch):
        return candidate(model, *batch)
    def fail(failed, _context, error):
        if failed:
            raise error
    trainer = SimpleNamespace(model=model, stop_requested=False,
        _distributed_eval_status=lambda failed=False: (False, failed),
        _raise_distributed_failure_from_any=fail, _fire_prediction_step=lambda: None)
    trainer.args = SimpleNamespace(use_cce=True, streaming=False, max_seq_length=769,
                                  seed=42, dataset_text_field="text", append_eos=False)
    trainer.tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=None)
    trainer.formatting_func = None
    trainer.distributed_world = None
    dataset = [{"input_ids": list(row.input_ids), **({"labels": list(row.labels)} if labeled else {})}
               for row in rows]
    prepared = MLXTrainer._create_text_eval_batches(trainer, dataset, 2, False, False)
    assert isinstance(prepared, FiniteTextBatchPlan)
    expected = MLXTrainer._evaluate_batch_totals(trainer, plan, baseline)
    dense_shapes = list(projected)
    projected.clear()
    actual = MLXTrainer._evaluate_batch_totals(trainer, plan, candidate)
    mx.eval(expected[:2], actual[:2])
    assert projected[:2] == [256, 256] and all(n > 256 for n in dense_shapes[:2])
    assert len(projected) == 3 and projected[2] == dense_shapes[2]
    assert expected[2] is None and actual[2] is None
    expected_tokens = sum(
        sum(label != -100 for label in row.labels[row.offset:]) if labeled else
        len(row.input_ids) - row.offset for row in rows
    )
    assert actual[1].item() == expected_tokens
    for want, got in zip(expected[:2], actual[:2]):
        assert mx.allclose(want, got, atol=2e-5, rtol=2e-6).item()


@metal_only
@pytest.mark.parametrize("quantized", [False, True])
def test_preference_logit_sums_keep_float32_precision(quantized):
    from unsloth_zoo.mlx import preference as p

    mx.random.seed(739)
    hidden = mx.random.normal((37, 64)).astype(mx.bfloat16)
    weight = (mx.random.normal((8192, 64)) * 0.5).astype(mx.bfloat16)
    head, quantization = (weight, None, None), {}
    if quantized:
        quantization = dict(group_size=64, bits=4, mode="affine")
        head = mx.quantize(weight, group_size=64, bits=4)
        weight = mx.dequantize(*head, group_size=64, bits=4)
    expected = (hidden.astype(mx.float32) @ weight.astype(mx.float32).T).sum(axis=-1)
    actual = p._head_logit_sums(hidden, *head, quantization, 0.0)
    assert mx.allclose(expected, actual, atol=1e-3, rtol=0).item()


@metal_only
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("reference", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("kind", ["dpo", "orpo", "cpo"])
def test_preference_eval_compacts_unequal_batches(monkeypatch, quantized, reference, dtype, kind):
    from types import SimpleNamespace
    from mlx_lm.tuner.lora import LoRAEmbedding
    from unsloth_zoo.mlx import preference as p

    mx.random.seed(738)
    kernel_rows = _record_cce_rows(monkeypatch)
    model = _cce_text_model(2053, 64, quantized=quantized)
    policy = None
    if reference:
        adapter = LoRAEmbedding.from_base(model.model.embed_tokens, r=4, scale=2.0)
        adapter.lora_b = mx.random.normal(adapter.lora_b.shape) * .02
        model.model.embed_tokens = adapter
        policy = p.ReferencePolicy(scales=[(adapter, 0.0)])
    model.set_dtype(getattr(mx, dtype))
    model.eval()
    rows = []
    for i in range(7):
        chosen = tuple((j * 7 + i) % 2053 for j in range(513 if i % 4 == 0 else 45 + i))
        rejected = tuple((j * 11 + i) % 2053 for j in range(507 if i % 4 == 0 else 43 + i))
        rows.append(p.TokenizedPreferenceRow(chosen[:-13-i], chosen[-13-i:],
                    rejected[:-14+i], rejected[-14+i:]))
    plan = p.FinitePreferenceBatchPlan(rows, [(0, 1, 2, 3), (4, 5, 6)],
        normalizers=[(1234, 37, 9)] * 2, cycle_length=2, max_seq_length=513, pad_id=0)
    objective = p.resolve_preference_objective(kind, beta=.2,
        **({"reference_free": not reference} if kind == "dpo" else {}))
    baseline = p.make_preference_eval_fn(objective, reference_policy=policy)
    candidate = p.make_preference_eval_fn(objective, reference_policy=policy, model=model)
    assert not baseline._unsloth_cce_compaction and candidate._unsloth_cce_compaction
    if dtype == "bfloat16":
        # bfloat16 loses the logit sums to rounding, so the uncompacted kernel is the reference.
        baseline = p.make_preference_eval_fn(objective, reference_policy=policy, model=model)
        baseline._unsloth_cce_compaction = False
    calls = []
    def fail(failed, _context, error):
        if failed:
            raise error
    trainer = SimpleNamespace(model=model, stop_requested=False,
        _distributed_eval_status=lambda failed=False: (False, failed),
        _raise_distributed_failure_from_any=fail, _fire_prediction_step=lambda: calls.append(1))
    expected = MLXTrainer._evaluate_batch_totals(trainer, plan, baseline)
    kernel_rows.clear()
    actual = MLXTrainer._evaluate_batch_totals(trainer, plan, candidate)
    mx.eval(expected, actual)
    capacity = 768 if kind == "orpo" else 256
    assert kernel_rows == [capacity] * (4 if kind == "dpo" and reference else 2)
    assert len(calls) == 4 and actual[1].item() == 7
    for want, got in zip(expected, actual):
        assert mx.allclose(want, got, atol=2e-5, rtol=2e-5).item()
    if reference:
        assert adapter.scale == 2.0


@metal_only
@pytest.mark.parametrize("quantized", [False, True])
def test_vlm_cce_compaction_preserves_aligned_rows(monkeypatch, quantized):
    mx.random.seed(735)
    model = _cce_text_model(2053, 64, quantized=quantized)
    def embed_forward(self, ids, inputs_embeds=None):
        return self.embed_tokens(ids) if inputs_embeds is None else inputs_embeds
    monkeypatch.setattr(type(model.model), "__call__", embed_forward)
    model.get_input_embeddings = lambda *args, **kwargs: None
    ids = mx.arange(1026).reshape(2, 513)
    batch = {"input_ids": ids, "labels": mx.where((ids % 11) == 5, ids, -100)}
    loss = mlx_utils.make_vlm_cce_loss_fn(model)
    small_limit = getattr(loss, "_unsloth_cce_small_capacity_limit", 0)
    assert bool(small_limit) == quantized
    plan = mlx_utils.FiniteVLMBatchPlan([], [], None, processor=None, config={}, max_seq_length=1024, image_size=None)
    plan.configure_cce_compaction(small_capacity_limit=small_limit)
    compact = plan.prepare_cce_batch(0, batch)
    assert compact["_unsloth_cce_indices"].shape == (256 if quantized else 512, 2) and "_unsloth_cce_indices" not in batch
    def forward(m, b, **kwargs):
        target = b["labels"][:, 1:-4]
        return m.model.embed_tokens(b["input_ids"])[:, :-5], target, (target != -100).sum()
    monkeypatch.setattr(mlx_utils, "_vlm_cce_forward", forward)
    loss = mlx_utils.make_vlm_cce_loss_fn(model)
    grad = nn.value_and_grad(model, loss)
    run = mx.compile(lambda b: grad(model, b), inputs=model.state, outputs=model.state)
    expected, actual = grad(model, batch), run(compact)
    mx.eval(expected, actual)
    assert actual[0][1].item() == expected[0][1].item()
    assert actual[0][0].item() == pytest.approx(expected[0][0].item(), abs=2e-5)
    for (_, want), (_, got) in zip(tree_flatten(expected[1]), tree_flatten(actual[1])):
        assert mx.allclose(want, got, atol=2e-5, rtol=2e-4).item()
    hidden, target, n = forward(model, batch)
    token = nn.losses.cross_entropy(model.lm_head(hidden).astype(mx.float32), mx.maximum(target, 0), reduction="none") * (target != -100)
    dft = mlx_utils.make_vlm_cce_loss_fn(model, loss_type="dft")(model, batch)[0]
    assert dft.item() == pytest.approx((token * mx.exp(-token)).sum().item() / n.item(), rel=1e-4)


@metal_only
def test_vlm_cce_small_capacity_admission_and_rebuilds():
    import numpy as np
    from unsloth_zoo.mlx.shape_guard import TextShapeGuardReport, TextShapePlan

    plan = mlx_utils.FiniteVLMBatchPlan([], [], None, processor=None, config={}, max_seq_length=2048, image_size=None)
    catalog = frozenset({("full_step", "update", ("vlm",), 1025)})
    report = TextShapeGuardReport("exact", "test", 3, "full_step", 1, 1, 1)
    plan._shape_plan = TextShapePlan(report, catalog, catalog)
    ids = mx.arange(2050).reshape(2, 1025)
    sparse = {"labels": mx.where(ids % 17 == 5, ids, -100)}
    for cap, count, expected in ((2, 2, 1024), (3, 3, 256), (3, 3, 256)):
        result = plan.configure_cce_compaction(max_variants=cap, small_capacity_limit=1024)
        assert result.planned_signatures == count
        prepared = plan.prepare_cce_batch(0, sparse)["_unsloth_cce_indices"]
        assert prepared.shape == (expected, 2)
        selected = np.argwhere(np.asarray(sparse["labels"])[:, 1:] != -100)
        assert mx.array_equal(prepared[:selected.shape[0]], mx.array(selected)).item()
        assert mx.all(prepared[selected.shape[0]:] == -1).item()
    medium = {"labels": mx.where(ids % 5 == 0, ids, -100)}
    assert plan.prepare_cce_batch(0, medium)["_unsloth_cce_indices"].shape == (1024, 2)
    assert plan.prepare_cce_batch(0, sparse)["_unsloth_cce_indices"].shape == (256, 2)
    dense = {"labels": ids}
    assert plan.prepare_cce_batch(0, dense) is dense
    assert plan.prepare_cce_batch(0, sparse) is sparse
    plan.configure_cce_compaction(max_variants=3, small_capacity_limit=512)
    assert plan.prepare_cce_batch(0, sparse)["_unsloth_cce_indices"].shape == (1024, 2)
    result = plan.configure_cce_compaction(max_variants=3)
    assert result.planned_signatures == 2
    assert plan.prepare_cce_batch(0, sparse)["_unsloth_cce_indices"].shape == (1024, 2)


@metal_only
@pytest.mark.parametrize("quantized", [False, True])
def test_vlm_evaluation_compacts_sparse_batches(monkeypatch, quantized):
    from types import SimpleNamespace
    from unsloth_zoo.mlx.trainer import MLXTrainer
    from unsloth_zoo.mlx.cce import runtime_cce

    # Pin _CHUNK_BUDGET: 256-row admission depends on _get_memory_budget(), which varies by runner.
    monkeypatch.setattr(runtime_cce, "_CHUNK_BUDGET", 128 * 1024 * 1024)

    mx.random.seed(412)
    model = _cce_text_model(2053, 64, quantized=quantized)
    def embed_forward(self, ids, inputs_embeds=None):
        return self.embed_tokens(ids) if inputs_embeds is None else inputs_embeds
    monkeypatch.setattr(type(model.model), "__call__", embed_forward)
    model.get_input_embeddings = lambda *args, **kwargs: None
    ids = mx.arange(2050).reshape(2, 1025)
    batch = {"input_ids": ids, "labels": mx.where(ids % 17 == 5, ids, -100)}

    def forward(m, b, **kwargs):
        target = b["labels"][:, 1:]
        return (m.model.embed_tokens(b["input_ids"])[:, :-1], target,
                (target != -100).sum())

    monkeypatch.setattr(mlx_utils, "_vlm_cce_forward", forward)
    projected = []
    original = mlx_utils._get_runtime_cce

    def factory(**kwargs):
        runtime = original(**kwargs)

        def record(hidden, *args):
            projected.append(hidden.shape[0])
            return runtime(hidden, *args)

        return record

    monkeypatch.setattr(mlx_utils, "_get_runtime_cce", factory)
    loss_fn = mlx_utils.make_vlm_cce_loss_fn(model)
    assert loss_fn._unsloth_cce_compaction
    steps = []
    trainer = SimpleNamespace(
        model=model, stop_requested=False,
        _distributed_eval_status=lambda failed=False: (False, failed),
        _raise_distributed_failure_from_any=lambda failed, _context, error: None,
        _fire_prediction_step=lambda: steps.append(1),
    )

    def dense_fn(model, batch):
        return loss_fn(model, batch)

    def totals(fn):
        projected.clear()
        # Trainer VLM evaluation batches are an eager list, not a plan.
        result = MLXTrainer._evaluate_batch_totals(trainer, [batch, batch], fn, is_vlm=True)
        mx.eval(result[:2])
        return result, list(projected)

    expected, dense_rows = totals(dense_fn)
    actual, compact_rows = totals(loss_fn)
    # A quantized head raises the small-capacity limit, so the plan admits 256 rows.
    assert dense_rows == [2048] * 2
    assert compact_rows == [256 if quantized else 1024] * 2
    assert len(steps) == 4 and actual[1].item() == expected[1].item()
    assert actual[0].item() == pytest.approx(expected[0].item(), rel=2e-5)


@metal_only
@pytest.mark.parametrize("max_steps,grad_accum,max_grad_norm", [(4, 1, 0.0), (2, 2, 1.0)])
def test_vlm_planned_vs_unplanned_training_parity(monkeypatch, tmp_path, max_steps, grad_accum, max_grad_norm):
    import os as _os
    import sys as _sys
    import types

    import mlx.nn as nn
    import unsloth_zoo.mlx.trainer as trainer_mod
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    from test_mlx_batching_and_decay import _WidthOnlyProcessor as _Proc

    class TinyVLM(nn.Module):
        # Keep real train()/state: the compiled step threads model.state, else traced parameters leak.
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(260, 8)
            self.proj = nn.Linear(8, 260, bias=False)
            self._config = {"model_type": "tiny"}

        def __call__(self, inputs, pixel_values=None, mask=None, **_kwargs):
            return self.proj(self.embed(inputs))

    from transformers import TrainerCallback

    seen_widths = []

    class TrainingWidths(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            seen_widths.clear()

    original_call = TinyVLM.__call__

    def recording_call(self, inputs, *args, **kwargs):
        seen_widths.append(int(inputs.shape[1]))
        return original_call(self, inputs, *args, **kwargs)

    compiled_invocations = []
    real_compile = mx.compile

    def counting_compile(fn, **kwargs):
        compiled = real_compile(fn, **kwargs)

        def tracked(*args):
            compiled_invocations.append(1)
            return compiled(*args)

        return tracked

    def run(planned):
        mx.random.seed(7)
        seen_widths.clear()
        compiled_invocations.clear()
        plan = _create_vlm_batch_plan(
            dataset=[{"text": str(i)} for i in range(4)],
            processor=_Proc(),
            config={"image_size": 16, "image_token_id": 200},
            batch_size=1,
            max_seq_length=8,
        )
        args = MLXTrainingConfig(
            max_steps=max_steps,
            gradient_accumulation_steps=grad_accum,
            compile=planned,
            use_cce=False,
            gradient_checkpointing=False,
            cast_norm_output_to_input_dtype=False,
            max_grad_norm=max_grad_norm,
            max_grad_leaf_norm=0.0,
            disable_memory_limits=True,
            logging_steps=1,
            output_dir=str(tmp_path),
        )
        trainer = MLXTrainer(
            TinyVLM(),
            types.SimpleNamespace(pad_token_id=2, eos_token_id=2),
            [],
            args=args,
        )
        trainer._is_vlm = True
        trainer.processor = _Proc()
        trainer._batches = plan
        trainer.add_callback(TrainingWidths())
        if planned:
            enabled_decision = types.SimpleNamespace(
                should_raise=False, enabled=True, arch="tiny",
                reason="mocked", setting_recommendations=(),
                fallback_allowed=True, support_state="supported_verified",
                strict=False, policy_mode="auto",
            )
            monkeypatch.setattr(
                trainer_mod, "resolve_training_compile",
                lambda *_a, **_k: enabled_decision,
            )
            monkeypatch.setattr(
                trainer_mod, "trace_compile_application",
                lambda *_a, **_k: None,
            )
            monkeypatch.setattr(
                trainer_mod, "explain_compile_support", lambda *_a, **_k: "",
            )
            monkeypatch.setattr(
                trainer_mod, "get_compile_qualification",
                lambda *_a, **_k: None,
            )
        trainer.save_model = lambda *_a, **_k: None
        result = trainer.train()
        params = dict(tree_flatten(trainer.model.trainable_parameters()))
        return result, plan, list(seen_widths), (params, list(trainer._grad_norm_history))

    monkeypatch.setattr(TinyVLM, "__call__", recording_call)
    monkeypatch.setattr(mx, "compile", counting_compile)
    unplanned_result, _plan, unplanned_widths, unplanned_state = run(planned=False)
    unplanned_compiled_calls = len(compiled_invocations)
    planned_result, planned_plan, planned_widths, planned_state = run(planned=True)
    planned_compiled_calls = len(compiled_invocations)

    assert unplanned_compiled_calls == 0
    assert planned_compiled_calls == 4
    assert planned_result["compile_enabled"] is True
    assert unplanned_result["compile_enabled"] is False
    assert planned_state[1] == pytest.approx(unplanned_state[1], rel=1e-5)
    assert bool(planned_state[1]) == (max_grad_norm > 0)
    for name, value in unplanned_state[0].items():
        assert mx.allclose(planned_state[0][name], value, atol=1e-6, rtol=1e-5).item(), name
    assert planned_result["trained_tokens"] == (
        unplanned_result["trained_tokens"]
    )
    assert planned_result["train_loss"] == pytest.approx(
        unplanned_result["train_loss"], rel=1e-4,
    )
    endpoints = {
        planned_plan._shape_plan.endpoint_for(
            planned_plan.batch_family(index),
            planned_plan._planned_widths[index],
        )
        for index in range(len(planned_plan))
    }
    assert set(planned_widths) == endpoints
    assert all(
        width >= raw
        for width, raw in zip(
            planned_widths,
            (
                planned_plan.batch_width(
                    planned_plan.batch_index_for_visit(visit)
                )
                for visit in range(len(planned_widths))
            ),
        )
    )
    assert len(set(planned_widths)) <= len(set(unplanned_widths)) + 1


@metal_only
def test_preference_generate_during_eval_samples_through_the_real_engine(tmp_path):
    """Only a real model reaches the backend capability probe and streaming detokenizer, so nothing is mocked."""
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer
    from unsloth_zoo.mlx.utils import iter_mlx_lora_modules

    def pairs(count):
        return [
            {
                "prompt": f"### Question: what is {i} plus {i}?\n### Answer:",
                "chosen": f" {2 * i}.",
                "rejected": f" {2 * i + 3}.",
            }
            for i in range(count)
        ]

    model, tokenizer = FastMLXModel.from_pretrained(MODEL, max_seq_length=256)
    model = FastMLXModel.get_peft_model(model, random_state=3407, r=8, lora_alpha=16, lora_dropout=0)
    trainer = MLXDPOTrainer(
        model=model, tokenizer=tokenizer,
        train_dataset=pairs(8), eval_dataset=pairs(3),
        args=MLXDPOConfig(
            per_device_train_batch_size=1,
            gradient_accumulation_steps=1,
            max_steps=2,
            warmup_steps=0,
            learning_rate=5e-6,
            logging_steps=1,
            output_dir=str(tmp_path),
            report_to="none",
            max_seq_length=256,
            seed=3407,
            beta=0.1,
            eval_steps=1,
            generate_during_eval=True,
            num_generation_prompts=2,
            generation_max_tokens=8,
        ),
    )
    result = trainer.train()

    samples = trainer.last_generation_samples
    assert len(samples) == 2
    for sample in samples:
        assert sample["prompt"].startswith("### Question:")
        # Batched decoding is not batch-invariant, so only presence is asserted.
        assert isinstance(sample["policy"], str) and sample["policy"]
        assert isinstance(sample["reference"], str) and sample["reference"]

    assert result["train_steps"] == 2, "training continues past the sampling pass"
    assert all(
        module.scale != 0.0 for _, module in iter_mlx_lora_modules(model)
    ), "the reference sample restored every adapter scale"


@metal_only
def test_neftune_noise_is_gated_out_of_the_preference_eval_forward(tmp_path):
    """The NEFTune gate is the embedding's training flag, which only a real mlx.nn.Module tree propagates."""
    import mlx.core as mx
    from unsloth_zoo.mlx.trainer import MLXORPOConfig, MLXORPOTrainer

    def pairs(start, stop):
        return [{"prompt": f"### Question: {i} plus {i}?\n### Answer:",
                 "chosen": f" {2 * i}.", "rejected": f" {2 * i + 3}."}
                for i in range(start, stop)]

    model, tokenizer = FastMLXModel.from_pretrained(MODEL, max_seq_length=256)
    model = FastMLXModel.get_peft_model(model, random_state=3407, r=8, lora_alpha=16, lora_dropout=0)
    trainer = MLXORPOTrainer(
        model=model, tokenizer=tokenizer,
        train_dataset=pairs(0, 4), eval_dataset=pairs(4, 6),
        args=MLXORPOConfig(
            per_device_train_batch_size=2, gradient_accumulation_steps=1,
            max_steps=1, learning_rate=1e-5, logging_steps=1,
            output_dir=str(tmp_path), report_to="none", max_seq_length=256,
            seed=3407, eval_steps=1, neftune_noise_alpha=5.0,
        ),
    )

    observed, restored, noised = [], [], []
    evaluating = {"now": False}
    install = trainer._install_neftune

    def install_and_watch():
        install()
        embed = trainer._neftune_emb
        assert embed is not None, "NEFTune never attached to the embedding"
        noisy, base = type(embed), trainer._neftune_base_cls
        # Probe eagerly before any trace; else a working gate looks like an embedding that never noises.
        probe, was_training = mx.array([[1, 2, 3]]), embed.training
        embed.train(True)
        noised.append(
            not mx.allclose(embed(probe), base.__call__(embed, probe)).item())
        embed.train(was_training)

        class _Recorder(noisy):
            def __call__(self, x):
                observed.append((bool(self.training), evaluating["now"]))
                return noisy.__call__(self, x)

        _Recorder.__name__ = noisy.__name__
        embed.__class__ = _Recorder

    trainer._install_neftune = install_and_watch
    evaluate = trainer._evaluate

    def evaluate_and_watch(*args, **kwargs):
        evaluating["now"] = True
        try:
            return evaluate(*args, **kwargs)
        finally:
            evaluating["now"] = False
            restored.append(bool(trainer.model.training))

    trainer._evaluate = evaluate_and_watch
    trainer.train()

    assert noised == [True], "the embedding never noised, so the run proves nothing"
    in_eval = [training for training, evaluated in observed if evaluated]
    assert any(t for t, evaluated in observed if not evaluated), "never trained"
    assert in_eval, "evaluation never reached the embedding"
    assert not any(in_eval), "NEFTune noise leaked into the eval forward"
    assert restored == [True], "_evaluate left the model in eval mode"


@metal_only
def test_every_text_loss_accepts_a_wrapped_model_output():
    """mlx-vlm wraps outputs in LanguageModelOutput where mlx_lm returns the array; losses must accept both."""
    import mlx.core as mx

    from unsloth_zoo.mlx.preference import (
        make_dpo_loss_fn, make_orpo_loss_fn, resolve_preference_objective)
    from unsloth_zoo.mlx.utils import make_baseline_loss_fn

    vocab = 8
    ids = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    lengths = mx.array([[0, ids.shape[1]]], dtype=mx.int32)
    labels = mx.array([[-100, 2, 3, 4]], dtype=mx.int32)
    logits = mx.random.normal((1, ids.shape[1] - 1, vocab))

    class _LanguageModelOutput:
        def __init__(self, logits):
            self.logits = logits

    def bare(_inputs):
        return logits

    def wrapped(_inputs):
        return _LanguageModelOutput(logits)

    baseline = make_baseline_loss_fn()
    orpo = make_orpo_loss_fn(resolve_preference_objective("orpo", beta=0.1))
    dpo = make_dpo_loss_fn(resolve_preference_objective(
        "dpo", beta=0.1, reference_free=True))
    # Rows differ so an unwrap that reorders the batch axis reverses the preference signal.
    rejected_ids = mx.array([[1, 5, 6, 7]], dtype=mx.int32)
    pair = mx.concatenate([ids, rejected_ids], axis=0)
    pair_lengths = mx.concatenate([lengths, lengths], axis=0)
    pair_logits = mx.concatenate([logits, mx.random.normal(logits.shape)], axis=0)
    # (supervised tokens, pairs, microbatches) for the window normalizers.
    norms = (mx.array(3), mx.array(1), mx.array(1))

    def pair_bare(_inputs):
        return pair_logits

    def pair_wrapped(_inputs):
        return _LanguageModelOutput(pair_logits)

    for name, call, models in (
        ("sft", lambda m: baseline(m, ids, lengths), (bare, wrapped)),
        ("sft-labels", lambda m: baseline(m, ids, lengths, labels), (bare, wrapped)),
        ("orpo", lambda m: orpo(m, pair, pair_lengths, norms), (pair_bare, pair_wrapped)),
        ("dpo", lambda m: dpo(m, pair, pair_lengths, norms), (pair_bare, pair_wrapped)),
    ):
        from_bare = call(models[0])[0]
        from_wrapped = call(models[1])[0]
        assert mx.allclose(from_bare, from_wrapped), name

    expected = nn.losses.cross_entropy(logits, ids[:, 1:]).mean()
    assert mx.allclose(baseline(wrapped, ids, lengths)[0], expected)


@metal_only
def test_cce_loss_precomputes_the_hidden_gradient_only_in_training(monkeypatch):
    from unsloth_zoo.mlx.cce import runtime_cce
    from unsloth_zoo.mlx.utils import make_cce_loss_fn

    model, tokenizer = FastMLXModel.from_pretrained(MODEL, max_seq_length=256)
    ids = mx.array([tokenizer.encode("the capital of France is Paris")])
    lengths = mx.array([[0, ids.shape[1]]], dtype=mx.int32)
    calls, forward = [], runtime_cce._forward_with_hidden_gradient
    monkeypatch.setattr(
        runtime_cce, "_forward_with_hidden_gradient",
        lambda *args, **kwargs: (calls.append(model.training), forward(*args, **kwargs))[1],
    )
    loss_fn = make_cce_loss_fn(model)
    losses = []
    for training in (True, False):
        model.train(training)
        losses.append(loss_fn(model, ids, lengths)[0])
    mx.eval(losses)
    assert calls == [True]
    assert mx.array_equal(*losses).item()


@metal_only
@pytest.mark.parametrize("softcap", (0.0, 20.0), ids=("no-softcap", "softcap"))
def test_post_head_multiplier_reaches_the_fused_cce_loss(softcap):
    """Fused CCE rebuilds logits itself, so it must reproduce the post-head logit scale."""
    from unsloth_zoo.mlx.utils import _get_text_model, make_cce_loss_fn

    model, tokenizer = FastMLXModel.from_pretrained(MODEL, max_seq_length=256)
    ids = mx.array([tokenizer.encode("the capital of France is Paris")])
    # (start, end) per row: covers every shifted target position.
    lengths = mx.array([[0, ids.shape[1]]], dtype=mx.int32)

    # The knob is read off the resolved text model, which is not `model.model`.
    text_model = _get_text_model(model)
    multiplier = 0.5
    if softcap:
        text_model.final_logit_softcapping = softcap

    try:
        unscaled, _ = make_cce_loss_fn(model)(model, ids, lengths)
        text_model.output_multiplier = multiplier
        try:
            scaled, _ = make_cce_loss_fn(model)(model, ids, lengths)
        finally:
            del text_model.output_multiplier
    finally:
        if softcap:
            del text_model.final_logit_softcapping

    logits = model(ids[:, :-1]).astype(mx.float32) * multiplier
    if softcap:
        logits = mx.tanh(logits / softcap) * softcap
    reference = float(
        nn.losses.cross_entropy(logits, ids[:, 1:], reduction="mean")
    )

    assert float(scaled) == pytest.approx(reference, rel=2e-2)
    assert abs(float(scaled) - float(unscaled)) > 1e-3


@metal_only
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"], ids=["bf16", "fp16"])
def test_the_logit_sum_holds_the_widest_vocabulary_in_float16(dtype):
    from unsloth_zoo.mlx.preference import _row_logit_sum

    wide = mx.full((1, 2, 262144), 4000.0, dtype=getattr(mx, dtype))
    rows = _row_logit_sum(wide)
    assert bool(mx.all(mx.isfinite(rows))), "the scale does not cover 256K"
    assert float(rows[0, 0]) == pytest.approx(262144 * 4000.0, rel=1e-3)


@metal_only
@pytest.mark.parametrize("targets,attention", [(["lm_head"], True),
                                               (["q_proj", "lm_head"], False)])
def test_bitlinear_can_feed_a_downstream_head_adapter(targets, attention):
    from test_mlx_lora_group_selection import HIDDEN, VOCAB, _adapters, _peft
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.bitnet import Model, ModelArgs
    model = Model(ModelArgs(
        model_type="bitnet", hidden_size=HIDDEN, intermediate_size=HIDDEN * 2,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
        rms_norm_eps=1e-5, vocab_size=VOCAB, tie_word_embeddings=False,
    ))
    _peft(model, target_modules=targets, finetune_attention_modules=attention)
    _, grads = nn.value_and_grad(model, lambda m: m(mx.array([[1, 2]])).sum())(model)
    assert _adapters(model) == ["lm_head"]
    assert mx.abs(grads["lm_head"]["lora_b"]).max().item() > 0


_KV_SHARED_PEAK_SCRIPT = r"""
import json
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_vlm.models.gemma4.config import TextConfig
from mlx_vlm.models.gemma4.language import DecoderLayer, Gemma4TextModel
from unsloth_zoo.mlx import utils as mlx_utils

mlx_utils.apply_gelu_approx_finite_grad()   # as from_pretrained does
seq_len = 512
mx.random.seed(0)
ids = mx.random.randint(0, 64, (1, seq_len))


def build(num_kv_shared_layers):
    mx.random.seed(0)
    model = Gemma4TextModel(TextConfig(
        hidden_size=64, num_hidden_layers=15, intermediate_size=128,
        num_attention_heads=8, head_dim=16, global_head_dim=32,
        vocab_size=64, vocab_size_per_layer_input=64,
        hidden_size_per_layer_input=8, sliding_window=seq_len // 4,
        num_kv_shared_layers=num_kv_shared_layers))
    mx.eval(model.parameters())
    return model


def peak(model, repeats=5):
    loss_and_grad = nn.value_and_grad(model, lambda m: (m(ids) ** 2).sum())
    mx.eval(loss_and_grad(model))
    readings, grads = [], None
    for _ in range(repeats):
        grads = None
        mx.clear_cache()
        resident = mx.get_active_memory()
        mx.reset_peak_memory()
        grads = loss_and_grad(model)[1]
        mx.eval(grads)
        readings.append((mx.get_peak_memory() - resident,
                         sum(g.nbytes for _, g in tree_flatten(grads))))
    return readings


shared, unshared = build(10), build(0)
mlx_utils._patch_layer_class_for_gc(DecoderLayer)
print(json.dumps({"unshared": peak(unshared), "shared": peak(shared)}))
"""


@metal_only
def test_checkpointed_kv_shared_layers_hold_what_unshared_layers_hold():
    """Peaks use fresh interpreters: Metal's peak-minus-active reads low after other tests."""
    import subprocess
    import sys
    from mlx_vlm.models.gemma4.config import TextConfig
    from mlx_vlm.models.gemma4.language import DecoderLayer, Gemma4TextModel

    # Fixed four interpreters, max taken: readings only err low; repeat-until-bound could hide a regression.
    readings = {"shared": [], "unshared": []}
    per_run = []
    for _ in range(4):
        run = subprocess.run(
            [sys.executable, "-c", _KV_SHARED_PEAK_SCRIPT],
            capture_output=True, text=True, timeout=900,
        )
        assert run.returncode == 0, run.stderr[-4000:]
        measured = json.loads(run.stdout.strip().splitlines()[-1])
        per_run.append(measured)
        for side, values in measured.items():
            readings[side] += values

    def ceiling(side):
        kept = [p for p, produced in readings[side] if p >= produced]
        assert kept, f"every {side} repeat read a peak below its gradients: {readings[side]}"
        return max(kept)

    shared_peak, unshared_peak = ceiling("shared"), ceiling("unshared")
    # mlx 0.32.5 cuts the unshared peak more than the shared, hence the loose 1.3 bound.
    assert shared_peak < 1.3 * unshared_peak, (
        f"shared {shared_peak} >= 1.3 x unshared {unshared_peak}; per interpreter: {json.dumps(per_run)}"
    )

    seq_len = 512
    ids = mx.random.randint(0, 64, (1, seq_len))
    mx.random.seed(0)
    shared = Gemma4TextModel(TextConfig(
        hidden_size=64, num_hidden_layers=15, intermediate_size=128,
        num_attention_heads=8, head_dim=16, global_head_dim=32,
        vocab_size=64, vocab_size_per_layer_input=64,
        hidden_size_per_layer_input=8, sliding_window=seq_len // 4,
        num_kv_shared_layers=10))
    mx.eval(shared.parameters())
    loss_and_grad = nn.value_and_grad(shared, lambda m: (m(ids) ** 2).sum())
    reference = loss_and_grad(shared)[1]
    mx.eval(reference)
    mlx_utils._patch_layer_class_for_gc(DecoderLayer)
    try:
        grads = loss_and_grad(shared)[1]
        mx.eval(grads)
    finally:
        mlx_utils._unpatch_layer_class_gc(DecoderLayer)
    for (name, got), (_, want) in zip(tree_flatten(grads), tree_flatten(reference)):
        assert mx.allclose(got, want, rtol=1e-5, atol=1e-7).item(), name

@metal_only
def test_checkpointing_keeps_cacheless_kv_shared_gradients():
    from types import SimpleNamespace
    from mlx_vlm.models.gemma3n.config import TextConfig
    from mlx_vlm.models.gemma3n.language import Gemma3Model, Gemma3nDecoderLayer
    from unsloth_zoo.mlx.loader import _fix_gemma4_kv_sharing

    mx.random.seed(0)
    backbone = Gemma3Model(TextConfig(
        model_type="gemma3n_text", hidden_size=64, num_hidden_layers=6,
        intermediate_size=[128] * 6, activation_sparsity_pattern=[0.0] * 6,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        vocab_size=64, vocab_size_per_layer_input=64,
        hidden_size_per_layer_input=8, laurel_rank=4, sliding_window=16,
        num_kv_shared_layers=2,
        layer_types=["sliding_attention", "full_attention"] * 3))
    mx.eval(backbone.parameters())
    ids = mx.random.randint(0, 64, (1, 32))
    loss_and_grad = nn.value_and_grad(backbone, lambda m: (m(ids) ** 2).sum())

    original_call = Gemma3Model.__call__
    _fix_gemma4_kv_sharing(SimpleNamespace(language_model=SimpleNamespace(model=backbone)))
    # The shim has early returns that leave the class unpatched, making this test pass vacuously.
    assert "_kv_sharing_patched" in Gemma3Model.__dict__, "the shim did not install"
    try:
        reference = loss_and_grad(backbone)[1]
        mlx_utils._patch_layer_class_for_gc(Gemma3nDecoderLayer)
        try:
            grads = loss_and_grad(backbone)[1]
        finally:
            mlx_utils._unpatch_layer_class_gc(Gemma3nDecoderLayer)
    finally:
        Gemma3Model.__call__ = original_call
        # Delete only a flag this test set: an inherited one guards idempotence, and absent ones raise.
        if "_kv_sharing_patched" in Gemma3Model.__dict__:
            del Gemma3Model._kv_sharing_patched
    for (name, got), (_, want) in zip(tree_flatten(grads), tree_flatten(reference)):
        assert mx.allclose(got, want, rtol=1e-5, atol=1e-7).item(), name


def _tiny_fastvlm(monkeypatch, **options):
    from mlx_vlm.models.fastvlm import config, fastvlm
    from unsloth_zoo.mlx.loader import _VLM_MODEL_FIXUPS

    monkeypatch.setattr(config.VisionConfig, "layers", [1, 1, 1, 1, 1])
    monkeypatch.setattr(config.VisionConfig, "embed_dims", [8, 16, 32, 64, 128])
    text = config.TextConfig(model_type="llava_qwen2", hidden_size=32, num_hidden_layers=2, intermediate_size=64,
                             num_attention_heads=2, num_key_value_heads=1, vocab_size=64)
    mx.random.seed(0)
    model = fastvlm.Model(config.ModelConfig(text, config.VisionConfig(), mm_hidden_size=256, **options))
    model.eval()
    for fixup in _VLM_MODEL_FIXUPS:
        fixup(model)
    return model


@metal_only
def test_fastvlm_embeds_whole_rows_with_their_own_pictures(monkeypatch):
    model = _tiny_fastvlm(monkeypatch, tokenizer_model_max_length=3)
    model.language_model.model.embed_tokens.weight = mx.broadcast_to(mx.arange(64.0)[:, None], (64, 32))
    ids = mx.array([[5, 6, 7], [8, -200, 9], [10, -200, 11]])

    def embed(*pictures):
        features = mx.stack([mx.full((2, 32), float(picture)) for picture in pictures])
        return model.prepare_inputs_for_multimodal(features, ids, mx.ones_like(ids))[..., 0].tolist()

    own = [[5, 6, 7, 0], [8, -1, -1, 9], [10, -2, -2, 11]]
    assert embed(-1, -2) == own
    assert embed(-9, -1, -2) == own
    model.config.tokenizer_padding_side = "left"
    batch = {"input_ids": ids, "attention_mask": mx.ones_like(ids), "pixel_values": mx.zeros((2, 3, 64, 128))}
    kept = mlx_utils._one_column_per_id(model, batch, mx.array(embed(-1, -2))[..., None])[..., 0].tolist()
    assert kept == [[5, 6, 7], [8, -1, 9], [10, -2, 11]]
    ids = mx.array([[5, -200, 6, 7, -200, 8]])
    assert embed(-1, -2) == [[5, -1, -1, 6, 7, -2, -2, 8]]


@metal_only
@pytest.mark.parametrize("padding", ["right", "left"])
def test_fastvlm_rows_score_in_a_batch_as_they_do_alone(monkeypatch, padding):
    model = _tiny_fastvlm(monkeypatch)
    rows = [[7, 8, 9, 10, 11], [1, -200, 2, 3, 4, 5, 6], [12, -200, 13, -200, 14, 15]]
    pictures = mx.random.uniform(shape=(3, 3, 128, 100))
    nll = []
    for ids, picture in zip(rows, (None, pictures[:1], pictures[1:])):
        alone, shift = mx.array([ids]), 3 * ids.count(-200)
        logits = model(alone, picture, mask=mx.ones_like(alone)).logits[0]
        nll += [nn.losses.cross_entropy(logits[i + shift - 1], mx.array(ids[i])) for i in range(len(ids) - 2, len(ids))]

    def padded(row, fill):
        pads = [fill] * (7 - len(row))
        return row + pads if padding == "right" else pads + row

    model.freeze()
    model.train()
    batch = {"input_ids": mx.array([padded(ids, 0) for ids in rows]), "pixel_values": pictures,
             "attention_mask": mx.array([padded([1] * len(ids), 0) for ids in rows]),
             "labels": mx.array([padded([-100] * (len(ids) - 2) + ids[-2:], -100) for ids in rows])}
    for make in (mlx_utils.make_vlm_cce_loss_fn, mlx_utils.make_vlm_baseline_loss_fn):
        loss, tokens = make(model)(model, batch)[:2]
        assert tokens.item() == 6
        assert mx.allclose(loss, mx.stack(nll).mean(), rtol=0, atol=1e-4), make.__name__


@metal_only
def test_a_batch_norm_follows_the_batch_only_while_it_trains():
    from unsloth_zoo.mlx.loader import _fix_frozen_batch_norms

    model = nn.Sequential(nn.BatchNorm(4))
    _fix_frozen_batch_norms(model)
    x = mx.random.normal((2, 8, 4)) + 3
    model.freeze()
    model.train()
    assert mx.allclose(model(x), x, atol=1e-3) and mx.allclose(model(x), x, atol=1e-3)
    model.unfreeze()
    assert mx.allclose(model(x).mean(axis=(0, 1)), mx.zeros(4), atol=1e-3)


@metal_only
def test_gemma3n_compile_patches_recognise_the_installed_language_call():
    from mlx_vlm.models.gemma3n.language import Gemma3Model
    import unsloth_zoo.mlx.compile as mc
    # The class's own source: a loaded model's compile patches replace __call__ process-wide.
    assert mc._gemma3n_language_contract(Gemma3Model) == "current"


@metal_only
def test_cce_hidden_forward_preserves_wrapper_embeddings_and_image_mask():
    from types import SimpleNamespace

    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(32, 64)

        def __call__(self, ids, inputs_embeds=None, per_layer_inputs=None, image_mask=None):
            h = self.embed_tokens(ids) * 8 if inputs_embeds is None else inputs_embeds
            if per_layer_inputs is not None:
                h = h + per_layer_inputs
            if image_mask is not None:
                h = h * mx.where(image_mask[..., None], 2, 1)
            return h

    class Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = nn.Module()
            self.language_model.model = Backbone()
            self._unsloth_text_only_vlm = True

        def get_input_embeddings(self, ids, pixels):
            h = self.language_model.model.embed_tokens(ids)
            return SimpleNamespace(inputs_embeds=h, per_layer_inputs=h * 0.3)

    model = Wrapper()
    for rows in ([[2, 3, 4], [5, 6, 7]], [[7, 6, 5], [4, 3, 2]]):
        ids = mx.array(rows)
        features = model.get_input_embeddings(ids, None)
        mask = ids % 2 == 0
        expected = model.language_model.model(ids, inputs_embeds=features.inputs_embeds,
            per_layer_inputs=features.per_layer_inputs, image_mask=mask)
        actual = mlx_utils._forward_text_hidden_states(model, ids, visual_pos_masks=mask)
        assert mx.array_equal(actual, expected).item()
        inverse = mlx_utils._forward_text_hidden_states(model, ids, visual_pos_masks=~mask)
        assert not mx.array_equal(inverse, expected).item()


@metal_only
@pytest.mark.parametrize("media_key", ["pixel_values", "pixel_values_videos"])
def test_cce_embedding_signature_uses_ids_and_preserves_media(capsys, monkeypatch, media_key):
    calls = []
    factory = mlx_utils._get_runtime_cce
    def counted_factory(**kwargs):
        runtime = factory(**kwargs)
        def run(*args):
            calls.append(True)
            return runtime(*args)
        return run
    monkeypatch.setattr(mlx_utils, "_get_runtime_cce", counted_factory)
    base = _cce_text_model(32, 64, quantized=False)
    class Model(type(base)):
        def __init__(self):
            super().__init__()
            self.model.encoder = nn.Identity()
        def __call__(self, ids, pixel_values=None, **kwargs):
            pixel_values = kwargs.get("pixel_values_videos", pixel_values)
            h = self.model(ids)
            return self.lm_head(h if pixel_values is None else h + pixel_values)
        def get_input_embeddings(self, *args, **kwargs):
            pytest.fail("token-ID CCE must not request merged embeddings")
    model = Model()
    assert mlx_utils._get_backbone_embed_kwarg(model.model) is None
    loss = mlx_utils.make_vlm_cce_loss_fn(model)
    assert loss._unsloth_cce_backend == "runtime-cce"
    assert mlx_utils.make_vlm_cce_loss_fn(model, loss_type="dft")._unsloth_cce_backend == "baseline-fallback"
    baseline = mlx_utils.make_vlm_baseline_loss_fn(model)
    for pixels in (None, mx.ones((2, 3, 64)), None):
        batch = dict(input_ids=mx.array([[2, 3, 4], [7, 6, 5]]), **{media_key: pixels})
        before = len(calls)
        actual, ntoks = loss(model, batch)
        expected, expected_ntoks = baseline(model, batch)
        assert mx.allclose(actual, expected, atol=1e-5).item()
        assert ntoks.item() == expected_ntoks.item() == 4
        assert len(calls) - before == int(pixels is None)
    assert capsys.readouterr().out.count("cannot accept multimodal embeddings") == 1

    class Alias:
        def __call__(self, ids, input_embeddings=None):
            pass
    class Unknown:
        def __call__(self, ids, **kwargs):
            pass
    class Positional:
        def __call__(self, ids, inputs_embeds=None, /):
            pass
    class Forwarding(Alias):
        def __call__(self, ids, *args, **kwargs):
            return super().__call__(ids, *args, **kwargs)
    assert mlx_utils._get_backbone_embed_kwarg(Alias()) == "input_embeddings"
    assert mlx_utils._get_backbone_embed_kwarg(Forwarding()) == "input_embeddings"
    assert mlx_utils._get_backbone_embed_kwarg(Unknown()) is None
    assert mlx_utils._get_backbone_embed_kwarg(Positional()) is None


@metal_only
@pytest.mark.parametrize("conditioning", ["self_conditioning_logits", "self_conditioning_embeddings"])
def test_encoder_decoder_cce_matches_full_forward_and_gradients(conditioning, request):
    mlx_utils.acquire_mlx_training_patches()
    request.addfinalizer(mlx_utils.release_mlx_training_patches)
    config = pytest.importorskip("mlx_vlm.models.diffusion_gemma.config")
    module = pytest.importorskip("mlx_vlm.models.diffusion_gemma.diffusion_gemma")
    model = module.Model(config.ModelConfig(canvas_length=4, text_config=config.TextConfig(
        vocab_size=64, hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        num_global_key_value_heads=1, head_dim=32, global_head_dim=32,
        num_experts=2, top_k_experts=1, final_logit_softcapping=0.5,
        layer_types=["sliding_attention", "full_attention"],
    )))
    cce = mlx_utils.make_vlm_cce_loss_fn(model, ignore_token_ids=[])
    assert cce._unsloth_cce_backend == "runtime-cce"
    ce = mlx_utils.make_vlm_baseline_loss_fn(model, ignore_token_ids=[])
    for rows in ([[2, 3, 4, 5], [6, 7, 8, 9]], [[9, 8, 7, 6], [5, 4, 3, 2]]):
        ids = mx.array(rows)
        batch = dict(input_ids=ids, labels=mx.where(ids % 3 == 0, -100, ids),
                     attention_mask=mx.ones_like(ids), canvas_ids=ids[:, ::-1],
                     decoder_attention_mask=mx.ones((2, 8), dtype=mx.bool_))
        batch[conditioning] = mx.random.normal((2, 4, 64)) * 0.1
        (expected, n1), g1 = nn.value_and_grad(model, ce)(model, batch)
        (actual, n2), g2 = nn.value_and_grad(model, cce)(model, batch)
        assert n1.item() == n2.item()
        assert mx.allclose(actual, expected, atol=1e-5).item()
        for (name, a), (_, b) in zip(tree_flatten(g1), tree_flatten(g2)):
            assert mx.allclose(a, b, atol=2e-5, rtol=2e-3).item(), name


@metal_only
@pytest.mark.parametrize("head", ["full", "vocab_sliced"])
@pytest.mark.parametrize("B", [32, 1])
@pytest.mark.parametrize("site", ["vlm_baseline", "preference", "grpo"])
def test_sliced_vlm_logits_differentiate_like_contiguous_ones(site, B, head, monkeypatch):
    """mlx < 0.32.5 raced in the CCE VJP on non-row-contiguous logits (ml-explore/mlx#4686), so loop."""
    from unsloth_zoo.mlx import grpo, preference
    L, V = 129 if B > 1 else 4097, 8192  # as many rows at B=1 as at B=32: a short VJP finishes before the race window
    W = V - 64 if head == "vocab_sliced" else V

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = mx.random.normal((B, L, V))

        def __call__(self, ids, **kwargs):
            return self.logits[..., :W]

    ids = mx.random.randint(0, W, (B, L))
    batch = dict(input_ids=ids, attention_mask=mx.ones_like(ids))
    score = {
        "vlm_baseline": lambda m: mlx_utils.make_vlm_baseline_loss_fn(ignore_token_ids=[])(m, batch)[0],
        "preference": lambda m: preference._response_logps(m, batch, mx.array([[1, L]] * B)).sum(),
        "grpo": lambda m: grpo.completion_logps(m, batch, 1.0).sum(),
    }[site]
    model = Model()
    grad = lambda: nn.value_and_grad(model, score)(model)[1]["logits"]
    stock = nn.losses.cross_entropy
    with monkeypatch.context() as patch:
        patch.setattr(nn.losses, "cross_entropy", lambda x, *a, **kw: stock(mx.contiguous(x), *a, **kw))
        expected = grad()
        mx.eval(expected)
    assert mx.abs(expected).max().item() > 0
    for _ in range(400):
        assert mx.array_equal(grad(), expected).item()


@metal_only
def test_training_refuses_batch_axis_vocabulary_mask():
    class Unsafe(nn.Module):
        def __init__(self):
            super().__init__()
            self._dummy_tokenizer_ids = mx.array([3, 7])

        def __call__(self, logits):
            logits[self._dummy_tokenizer_ids] = -float("inf")
            return logits

    class Corrected(Unsafe):
        def __call__(self, logits):
            logits[..., self._dummy_tokenizer_ids] = -float("inf")
            return logits

    with pytest.raises(ValueError, match="unsafe output token mask.*batch axis"):
        mlx_utils._validate_output_token_mask(Unsafe())
    mlx_utils._validate_output_token_mask(Corrected())
    empty = Unsafe()
    empty._dummy_tokenizer_ids = mx.array([], mx.int32)
    mlx_utils._validate_output_token_mask(empty)
    logits = Corrected()(mx.zeros((2, 3, 8)))
    assert mx.isneginf(logits[..., 3]).all().item()
    assert mx.isneginf(logits[..., 7]).all().item()
    assert (logits[..., 2] == 0).all().item()


def _ragged_compact_prefix_rows(features, valid_mask):
    """mlx-vlm 0.7.1's `_compact_prefix_rows`, verbatim."""
    rows = []
    for batch_idx, row in enumerate(valid_mask.tolist()):
        length = sum(bool(v) for v in row)
        if length:
            rows.append(features[batch_idx, :length])
    if not rows:
        return features.reshape(-1, features.shape[-1])[:0]
    return mx.concatenate(rows, axis=0)


def _padded_features(counts, width=8, dim=6):
    mx.random.seed(0)
    features = mx.random.normal((len(counts), width, dim))
    valid = mx.stack([mx.arange(width) < n for n in counts])
    return features, valid


@metal_only
@pytest.mark.parametrize("counts", [
    (5,), (8,), (0,), (5, 3), (3, 5), (8, 4, 1), (1, 4, 8), (5, 0, 6), (0, 7), (7, 0), (0, 0), (8, 8),
])
def test_gemma4_unified_reorder_matches_the_ragged_prefix(counts):
    from unsloth_zoo.mlx.compile import _static_shape_prefix_rows

    features, valid = _padded_features(counts)
    reference = _ragged_compact_prefix_rows(features, valid)
    reordered = _static_shape_prefix_rows(features, valid)

    n_valid = int(reference.shape[0])
    assert n_valid == sum(counts)
    assert reordered.shape == (features.shape[0] * features.shape[1], features.shape[-1])
    if n_valid:
        assert mx.array_equal(reference, reordered[:n_valid])


@metal_only
def test_gemma4_unified_reorder_carries_every_valid_row():
    from unsloth_zoo.mlx.compile import _static_shape_prefix_rows

    counts = (2, 7, 4)
    features, valid = _padded_features(counts)
    reordered = _static_shape_prefix_rows(features, valid)
    expected = mx.concatenate(
        [features[row, :n] for row, n in enumerate(counts)], axis=0)
    for index in range(sum(counts)):
        assert mx.array_equal(reordered[index], expected[index]), f"row {index}"


@metal_only
def test_gemma4_unified_reorder_moves_padding_past_the_prefix():
    from unsloth_zoo.mlx.compile import _static_shape_prefix_rows

    counts = (2, 7, 4)
    features, valid = _padded_features(counts)
    reordered = _static_shape_prefix_rows(features, valid)
    expected = mx.concatenate(
        [features[row, n:] for row, n in enumerate(counts)], axis=0)
    assert mx.array_equal(reordered[sum(counts):], expected)


@metal_only
def test_gemma4_unified_reorder_scatters_the_same_embeddings():
    from unsloth_zoo.mlx.compile import _static_shape_prefix_rows

    try:
        from mlx_vlm.models.gemma4.gemma4 import masked_scatter
    except ImportError:  # mlx-vlm >= 0.8.6 scatters with the shared helper on a token mask
        from mlx_vlm.models.base import masked_scatter_mlx

        def masked_scatter(embeds, mask, rows):
            return masked_scatter_mlx(embeds, mask[..., 0], rows, cycle_features=True)

    counts = (5, 3)
    features, valid = _padded_features(counts)
    total = sum(counts)
    embeds = mx.zeros((1, total + 4, features.shape[-1]))
    placeholder = mx.arange(total + 4) < total
    mask = mx.broadcast_to(mx.expand_dims(mx.expand_dims(placeholder, 0), -1), embeds.shape)

    reference = masked_scatter(embeds, mask, _ragged_compact_prefix_rows(features, valid))
    reordered = masked_scatter(embeds, mask, _static_shape_prefix_rows(features, valid))
    assert mx.array_equal(reference, reordered)


@metal_only
@pytest.mark.parametrize("counts", [(3, 5), (8, 0, 4), (0, 0), (8, 8)])
def test_gemma4_unified_sort_key_never_ties(counts):
    from unsloth_zoo.mlx.compile import _valid_first_sort_key

    _, valid = _padded_features(counts)
    rows = valid.shape[0] * valid.shape[1]
    keys = sorted(_valid_first_sort_key(valid.reshape(rows), rows).tolist())
    assert len(set(keys)) == rows, f"tied keys: {keys}"


@metal_only
@pytest.mark.parametrize("use_cce", [False, True])
def test_self_routed_vlm_merges_images_inside_loss(use_cce):
    from types import SimpleNamespace

    class GenerationWrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(16, 8)
            self.vision = nn.Linear(3, 8, bias=False)
            self.head = nn.Linear(8, 16, bias=False)

        @property
        def language_model(self):
            return self

        def get_input_embeddings(self, ids, pixels, mask=None, **kwargs):
            h = self.embed(ids)
            if pixels is not None:
                h = h + self.vision(pixels)[:, None] * kwargs["image_scale"]
            return SimpleNamespace(inputs_embeds=h)

        def __call__(self, ids, inputs_embeds=None, **kwargs):
            h = self.embed(ids) if inputs_embeds is None else inputs_embeds
            return self.head(h)

    mx.random.seed(12)
    model = GenerationWrapper()
    factory = mlx_utils.make_vlm_cce_loss_fn if use_cce else mlx_utils.make_vlm_baseline_loss_fn
    loss = factory(model)
    for pixels in ([[1., 2., 3.], [3., -2., 1.]], [[-1., 0., 2.], [2., 1., -3.]]):
        batch = dict(input_ids=mx.array([[1, 2, 3], [4, 5, 6]]),
                     pixel_values=mx.array(pixels), image_scale=mx.array(0.7))
        def reference(m, b):
            embeds = m.get_input_embeddings(b["input_ids"], b["pixel_values"], image_scale=b["image_scale"])
            logits = m(b["input_ids"], inputs_embeds=embeds.inputs_embeds)
            return nn.losses.cross_entropy(logits[:, :-1], b["input_ids"][:, 1:]).mean()
        expected, expected_grad = nn.value_and_grad(model, reference)(model, batch)
        (actual, _), grad = nn.value_and_grad(model, loss)(model, batch)
        assert float(mx.abs(grad["vision"]["weight"]).max()) > 0
        assert mx.array_equal(actual, expected).item()
        assert mx.array_equal(grad["vision"]["weight"], expected_grad["vision"]["weight"]).item()


@metal_only
def test_xing4_0_checkpointed_layers_compile(monkeypatch, request):
    from unsloth_zoo.mlx import loader

    mlx_utils.acquire_mlx_training_patches()
    request.addfinalizer(mlx_utils.release_mlx_training_patches)
    config = pytest.importorskip("mlx_vlm.models.xing4_0.config")
    language = pytest.importorskip("mlx_vlm.models.xing4_0.language")
    upstream = language.HyperConnection.__call__
    upstream = getattr(upstream, "__wrapped__", upstream)
    monkeypatch.setattr(language.HyperConnection, "__call__", upstream)
    loader._ensure_xing4_0_sliced_hyper_connection_base("xing4_0")
    assert language.HyperConnection.__call__ is not upstream

    mx.random.seed(5)
    model = language.LanguageModel(config.ModelConfig(
        vocab_size=64, hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        n_routed_experts=4, num_experts_per_tok=2, n_shared_experts=1, first_k_dense_replace=1,
        kv_lora_rank=16, q_lora_rank=16, qk_rope_head_dim=16, qk_nope_head_dim=32, v_head_dim=32,
        hc_sinkhorn_iters=3, max_position_embeddings=128))
    for layer in model.model.layers:
        for hyper in (layer.attn_hc, layer.ffn_hc):
            hyper.hc_fn = mx.random.normal(hyper.hc_fn.shape) * 0.1
            hyper.hc_base = mx.random.normal(hyper.hc_base.shape)
    model.freeze()
    for layer in model.model.layers:
        layer.self_attn.o_proj.unfreeze()
    mx.eval(model.parameters())
    ids = mx.array([[1, 2, 3, 4, 5]])
    hidden = mx.random.normal((1, 5, 4, 64))
    hyper = model.model.layers[1].ffn_hc
    for actual, expected in zip(hyper(hidden), upstream(hyper, hidden)):
        assert mx.array_equal(actual, expected).item()

    grad = nn.value_and_grad(model, lambda m, i: m(i).logits.sum())
    expected, expected_grad = grad(model, ids)
    mx.eval(expected, expected_grad)
    layer_cls = type(model.model.layers[0])
    mlx_utils._patch_layer_class_for_gc(layer_cls)
    request.addfinalizer(lambda: mlx_utils._unpatch_layer_class_gc(layer_cls))
    step = mx.compile(lambda i: grad(model, i), inputs=model.state, outputs=model.state)
    actual, actual_grad = step(ids)
    assert mx.allclose(actual, expected, rtol=1e-4).item()
    for (name, a), (_, b) in zip(tree_flatten(actual_grad), tree_flatten(expected_grad)):
        assert float(mx.abs(b).max()) > 0, name
        assert mx.allclose(a, b, atol=1e-5, rtol=1e-3).item(), name


_PF_COMMON = dict(  # from_dict keeps each family's own fields
    hidden_size=64, num_hidden_layers=2, intermediate_size=96, num_attention_heads=4, num_key_value_heads=2,
    head_dim=16, rms_norm_eps=1e-5, vocab_size=97, tie_word_embeddings=False, rope_theta=1e4,
    max_position_embeddings=512, sliding_window=8, sliding_window_pattern=2, query_pre_attn_scalar=16,
    linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
    linear_conv_kernel_dim=4, num_experts=0, num_experts_per_tok=1, decoder_sparse_step=1,
    shared_expert_intermediate_size=0, mlp_only_layers=[], moe_intermediate_size=0,
    partial_rotary_factor=0.5, full_attention_interval=2)
_PF_LENGTHS = [40, 9, 23, 3]  # row 0 fills the 39-slot span; 74 real tokens, flat capacity 128 of 156 slots


def _pf_model(family, lora=False):
    from mlx_lm.tuner.utils import linear_to_lora_layers

    module = importlib.import_module(f"mlx_lm.models.{family}")
    mx.random.seed(0)
    model = module.Model(module.ModelArgs.from_dict({**_PF_COMMON, "model_type": family})).train()
    if lora:
        model.freeze()
        linear_to_lora_layers(model, 2, {"rank": 4, "scale": 2.0, "dropout": 0.0})
        model.update(tree_map(lambda p: 0.05 * mx.random.normal(p.shape), model.trainable_parameters()))
    return model


def _pf_batches(lengths, labeled=False, shift=0, shifted_row=0):
    rng, rows = np.random.default_rng(0), []
    for i, n in enumerate(lengths):
        ids = (rng.integers(0, 96, n) + (shift if i == shifted_row else 0)) % 96 + 1
        labels = tuple(np.where(np.arange(n) < 2 * n // 3, -100, ids).tolist()) if labeled else None
        rows.append(mlx_utils._FiniteTextRow(tuple(ids.tolist()), 5 if i == 1 and not labeled else 0, labels))
    plan = mlx_utils.FiniteTextBatchPlan(rows, [tuple(range(len(rows)))], max_seq_length=256, pad_id=0)
    plan.configure_cce_compaction(labeled)
    assert plan.configure_padding_free() == (1, 1)
    return plan[0], plan.prepare_cce_batch(0, plan[0])


@contextlib.contextmanager
def _pf_training(model):
    classes = mlx_utils.install_padding_free(model)
    mlx_utils.acquire_mlx_training_patches()
    mlx_utils.apply_gradient_checkpointing(model)
    try:
        yield
    finally:
        mlx_utils.remove_gradient_checkpointing(model)
        mlx_utils.release_mlx_training_patches()
        mlx_utils.remove_padding_free(classes)


def _pf_flat_logits(model, flat):
    with mlx_utils._padding_free_scope(mlx_utils._padding_free_layout(*flat[-1])):
        return model(flat[0][:, :-1])[0]


@metal_only
@pytest.mark.parametrize("family", ["llama", "qwen3", "gemma3_text", "qwen3_next"])
def test_padding_free_matches_padded_logits_loss_and_lora_grads(family):
    model = _pf_model(family, lora=True)
    padded, flat = _pf_batches(_PF_LENGTHS)
    loss_fn = mlx_utils.make_padding_free_loss_fn(mlx_utils.make_baseline_loss_fn())
    params = model.trainable_parameters()

    def step(batch):  # compiled like training; tracing leaves traced parameters on the model
        out = mx.compile(lambda b: nn.value_and_grad(model, loss_fn)(model, *b))(batch)
        mx.eval(out)
        model.update(params)
        return out

    with _pf_training(model):
        ref, real = model(padded[0][:, :-1]).reshape(-1, 97)[flat[-1][0]], int(flat[1][0, 1].item()) - 1
        assert mx.abs(_pf_flat_logits(model, flat)[:real] - ref[:real]).max().item() < 1e-5
        ((ref_loss, ref_n), ref_grads), ((loss, n), grads) = step(padded), step(flat)
    assert n.item() == ref_n.item() > 0 and abs(loss.item() - ref_loss.item()) < 1e-5
    ref_grads = dict(tree_flatten(ref_grads))
    for name, grad in tree_flatten(grads):
        assert mx.allclose(grad, ref_grads[name], rtol=1e-4, atol=1e-5).item(), name


@metal_only
def test_cce_compaction_indexes_the_flat_stream():
    model = _pf_model("llama")
    padded, flat = _pf_batches([159, 90, 80, 70, 60, 50, 40, 30], labeled=True)
    loss_fn = mlx_utils.make_cce_loss_fn(model)
    assert len(flat) == 5 and loss_fn._unsloth_cce_backend == "runtime-cce"
    with _pf_training(model):
        (ref_loss, ref_n), (loss, n) = (loss_fn(model, *padded),
                                        mlx_utils.make_padding_free_loss_fn(loss_fn)(model, *flat))
    assert n.item() == ref_n.item() > 0 and abs(loss.item() - ref_loss.item()) < 1e-5


@metal_only
@pytest.mark.parametrize("family", ["llama", "qwen3_next"])
def test_rows_stay_independent_in_the_flat_stream(family, monkeypatch):
    model = _pf_model(family)

    def leak(row, kept):  # rows sit at flat 0:39, 39:48, 48:71, 71:74; only `row`'s tokens differ
        a, b = (_pf_flat_logits(model, _pf_batches(_PF_LENGTHS, shift=s, shifted_row=row)[1])[kept] for s in (0, 7))
        return mx.abs(a - b).max().item()

    with _pf_training(model):  # backwards, only a slot collision can leak (row 1 into row 0's last token)
        assert leak(0, slice(39, 74)) < 1e-6 and leak(1, slice(0, 39)) < 1e-6
        monkeypatch.setattr(mlx_utils, "_padding_free_mixer_forward", lambda orig, m, x, _, a, k: orig(m, x, *a, **k))
        assert leak(0, slice(39, 74)) > 1e-3


def _pf_text_plan(lengths, schedule=None):
    rows = [mlx_utils._FiniteTextRow((1,) * n, 0, None) for n in lengths]
    return mlx_utils.FiniteTextBatchPlan(rows, schedule or [tuple(range(len(rows)))], max_seq_length=256, pad_id=0)


def _pf_configure(trainer, model, batches, enabled, loss, teacher=None, world_size=1, vlm=False, main=True, neftune=0.0):
    # Stub rank state as _ensure_distributed caches it, so rank checks see it.
    trainer._distributed_initialized, trainer._distributed_world = True, None
    trainer._distributed_rank, trainer._distributed_world_size = (0 if main else 1), world_size
    trainer._distributed_is_main_process = main
    trainer.args = args = types.SimpleNamespace(padding_free=enabled, teacher_model_name_or_path=teacher, neftune_noise_alpha=neftune)
    trainer.model = model
    return trainer._configure_padding_free(args=args, model=model, batches=batches, loss_fn=loss, is_vlm=vlm,
                                           world_size=world_size, main_print=print if main else lambda *args: None)


@dataclasses.dataclass
class _PFCase:
    enabled: bool | None
    packs: bool = False
    warns: str = None
    prints: str = None
    family: str = "llama"
    lengths: tuple = tuple(_PF_LENGTHS)
    kind: str = None
    teacher: str = None
    world_size: int = 1
    vlm: bool = False
    stream: bool = False
    main: bool = True
    patches: tuple = ()  # (attribute of unsloth_zoo.mlx.utils, value)
    neftune: float = 0.0
    env: str = None


_PF_FILLED = (40,) * 4  # every row fills its span: nothing to pack
_PF_CASES = [
    pytest.param(_PFCase(True, packs=True, prints="padding-free SFT runs 1 of 1"), id="packs"),
    pytest.param(_PFCase(True, lengths=_PF_FILLED, prints="no batch shape would save"), id="nothing-packs"),
    pytest.param(_PFCase(True, family="phi3", warns="model_type='phi3'"), id="refused-model"),
    pytest.param(_PFCase(True, family="gemma4", warns="shared K/V",
                       patches=(("_shared_kv_slot_count", lambda model: 1),)), id="refused-old-mlx-vlm"),
    pytest.param(_PFCase(True, warns="cannot find the token mixer", patches=(("_PADDING_FREE_MIXERS", ()),)),
                 id="refused-no-mixer"),
    pytest.param(_PFCase(True, kind="dpo", warns="implemented for SFT only"), id="refused-preference"),
    pytest.param(_PFCase(True, teacher="t", warns="GKD and distributed"), id="refused-gkd"),
    pytest.param(_PFCase(True, world_size=2, warns="GKD and distributed"), id="refused-distributed"),
    pytest.param(_PFCase(True, world_size=2, main=False, warns="GKD and distributed"),
                 id="refused-distributed-other-rank"),
    pytest.param(_PFCase(True, vlm=True, warns="fused CCE"), id="refused-vlm-without-cce"),
    pytest.param(_PFCase(True, stream=True, warns="sized dataset"), id="refused-stream"),
    pytest.param(_PFCase(False), id="off"),
    pytest.param(_PFCase(None, packs=True, prints="padding-free SFT runs 1 of 1"), id="unset-packs"),
    pytest.param(_PFCase(None, neftune=5.0), id="unset-neftune"),
    pytest.param(_PFCase(None, env="0"), id="unset-switched-off"),
    pytest.param(_PFCase(True, env="0", packs=True, prints="padding-free SFT runs 1 of 1"), id="asked-despite-switch"),
    pytest.param(_PFCase(None, family="phi3"), id="unset-unsupported"),
    pytest.param(_PFCase(None, kind="dpo"), id="unset-preference"),
    pytest.param(_PFCase(None, lengths=_PF_FILLED), id="unset-nothing-packs"),
]


@metal_only
@pytest.mark.parametrize("case", _PF_CASES)
def test_padding_free_applies_or_says_once_why_not(case, capsys, monkeypatch):
    for name, value in case.patches:
        monkeypatch.setattr(mlx_utils, name, value)
    model = _pf_vlm("gemma4") if case.family == "gemma4" else _pf_model(case.family)
    trainer = object.__new__(MLXTrainer)
    trainer.preference_kind = case.kind
    plan = _pf_text_plan(case.lengths)
    plan.configure_padding_free()  # packed, as a plan reused from an earlier run may be
    batches = [plan[0]] if case.stream else plan
    loss = lambda *args: args
    kwargs = dict(teacher=case.teacher, world_size=case.world_size, vlm=case.vlm, main=case.main, neftune=case.neftune)
    monkeypatch.delenv("UNSLOTH_MLX_PADDING_FREE", raising=False)
    if case.env is not None:
        monkeypatch.setenv("UNSLOTH_MLX_PADDING_FREE", case.env)
    with warnings.catch_warnings(record=True) as caught:
        warnings.resetwarnings()  # no filters: Python's default action, once per location and registry
        returned = _pf_configure(trainer, model, batches, case.enabled, loss, **kwargs)
        mlx_utils.remove_padding_free(getattr(trainer, "_padding_free_classes", ()))
        _pf_configure(trainer, model, batches, case.enabled, loss, **kwargs)
        mlx_utils.remove_padding_free(getattr(trainer, "_padding_free_classes", ()))
    refusals = [w for w in caught if w.category is UserWarning]
    mixers = mlx_utils.padding_free_mixer_classes(model)[0] or ()
    assert not any("_unsloth_padding_free_call" in vars(cls) for cls in mixers)
    printed = capsys.readouterr().out
    assert (returned is not loss) == case.packs
    assert bool(getattr(batches, "_padding_free_capacities", None)) == case.packs
    assert len(refusals) == (case.warns is not None)
    if case.warns:
        assert case.warns in str(refusals[0].message)
    if case.prints:
        assert printed.count(case.prints) == (2 if case.packs else 1), printed
    else:
        assert printed == "", printed


@metal_only
def test_padding_free_messages_do_not_hide_each_other(capsys):
    model, plan, loss = _pf_model("llama"), _pf_text_plan(_PF_FILLED), lambda *args: args
    with warnings.catch_warnings(record=True) as caught:
        warnings.resetwarnings()
        first, second = object.__new__(MLXTrainer), object.__new__(MLXTrainer)
        _pf_configure(first, model, plan, True, loss)
        _pf_configure(first, model, plan, True, loss, teacher="t")
        _pf_configure(second, model, plan, True, loss, teacher="t")
        _pf_configure(second, model, plan, True, loss)
    assert capsys.readouterr().out.count("no batch shape would save") == 2
    assert len([w for w in caught if w.category is UserWarning]) == 2


@metal_only
def test_padding_free_refusal_raises_on_every_run_and_rank_under_the_error_filter():
    trainer, model, loss = object.__new__(MLXTrainer), _pf_model("phi3"), lambda *args: args
    with warnings.catch_warnings():
        # Error only UserWarning; a SWIG DeprecationWarning in a lazy import crashes at exit.
        warnings.simplefilter("error", UserWarning)
        for _ in range(2):  # a refusal raised as an error was not delivered, so the next run raises again
            with pytest.raises(UserWarning, match="has no effect"):
                _pf_configure(trainer, model, _pf_text_plan(_PF_LENGTHS), True, loss)
        with pytest.raises(UserWarning, match="has no effect"):  # a non-main rank too, so no rank is left waiting
            _pf_configure(object.__new__(MLXTrainer), model, _pf_text_plan(_PF_LENGTHS), True, loss,
                          world_size=2, main=False)


@metal_only
def test_padding_free_hint_reads_a_bounded_sample(monkeypatch):
    plan, seen = _pf_text_plan(_PF_LENGTHS, [(0, 1, 2, 3)] * 1000), set()
    family = mlx_utils.FiniteTextBatchPlan.batch_family
    monkeypatch.setattr(mlx_utils.FiniteTextBatchPlan, "batch_family", lambda self, i: seen.add(i) or family(self, i))
    assert importlib.import_module("unsloth_zoo.mlx.trainer")._padding_free_sample_packs(plan) and 1 < len(seen) <= 64


# Uses _vision_decoder and _TEXT/_VISION from other tests: editing them changes this coverage.
def _pf_vlm(family, bidirectional=None):
    if family == "qwen3_5":
        from test_mlx_decision_metal import _vision_decoder
        return _vision_decoder()
    mx.random.seed(0)
    from mlx_vlm.models.gemma4 import gemma4
    from mlx_vlm.models.gemma4.config import ModelConfig, TextConfig, VisionConfig
    from test_mlx_gemma4_vision_fp16 import _TEXT, _VISION
    text = {**_TEXT, "num_hidden_layers": 6, "num_kv_shared_layers": 2, "sliding_window": 8,
            "use_bidirectional_attention": bidirectional,
            "layer_types": ["sliding_attention", "sliding_attention", "full_attention"] * 2}
    config = ModelConfig.from_dict({"model_type": "gemma4", "image_token_id": 1000, "audio_token_id": 1001,
        "video_token_id": 1002, "boi_token_id": 1003, "eoi_token_id": 1004, "text_config": text,
        "vision_config": _VISION, "audio_config": None})
    config.text_config, config.vision_config = TextConfig.from_dict(text), VisionConfig.from_dict(_VISION)
    return gemma4.Model(config)


def _pf_vlm_batch(family, case):
    # "compact" needs a 512-token flat stream; "wide" has fewer tokens than its width.
    rng, qwen = np.random.default_rng(0), family == "qwen3_5"
    tails, width, capacity, start = {"compact": ((290, 200, 140), 320, 704, 140), "base": ((10, 7, 8), 24, 64, 6),
                                     "wide": ((10, 7, 8), 96, mlx_utils._padding_free_capacity(41, 3, 96), 6)}[case]
    image = [501, *[500] * 4, 502] if qwen else [1003, *[1000] * 4, 1004]
    rows = [[7, 8, 9, 10, *image, *rng.integers(3, 400, tails[0])], [*rng.integers(3, 400, tails[1])],
            [*image, *rng.integers(3, 400, tails[2])]]
    ids = np.array([row + [0] * (width - len(row)) for row in rows], np.int32)
    mask = (np.arange(width) < np.array([len(row) for row in rows])[:, None]).astype(np.int32)
    labels = np.where(mask.astype(bool) & (np.arange(width) >= start) & ~np.isin(ids, image), ids, -100)
    media = ({"pixel_values": mx.array(rng.standard_normal((32, 1536)), mx.float32),
              "image_grid_thw": mx.array([[1, 4, 4]] * 2)} if qwen else
             {"pixel_values": mx.array(rng.standard_normal((2, 3, 96, 96)), mx.float32),
              "mm_token_type_ids": mx.array(np.isin(ids, 1000).astype(np.int32))})
    batch = {"input_ids": mx.array(ids), "attention_mask": mx.array(mask), "labels": mx.array(labels), **media}
    return batch, mlx_utils._padding_free_vlm_batch(batch, capacity, case == "compact")


@metal_only
@pytest.mark.parametrize("family,bidirectional,case", [("qwen3_5", None, "base"), ("gemma4", None, "base"),
    ("gemma4", "vision", "base"), ("qwen3_5", None, "compact"), ("gemma4", None, "wide"), ("gemma4", "vision", "wide")])
def test_padding_free_vlm_matches_padded_loss_and_grads(family, bidirectional, case):
    model, (padded, flat) = _pf_vlm(family, bidirectional).train(), _pf_vlm_batch(family, case)
    importlib.import_module("unsloth_zoo.mlx.loader")._disable_fused_mrope(model)  # its kernel has no VJP
    loss_fn = mlx_utils.make_vlm_cce_loss_fn(model)
    assert loss_fn._unsloth_cce_backend == "runtime-cce" and ("_unsloth_cce_indices" in flat) == (case == "compact")
    step = nn.value_and_grad(model, mlx_utils.make_padding_free_loss_fn(loss_fn))
    with _pf_training(model):
        ((ref_loss, ref_n), ref_grads), ((loss, n), grads) = step(model, padded), step(model, flat)
    assert n.item() == ref_n.item() > 0 and abs(loss.item() - ref_loss.item()) < 1e-5
    ref_grads = dict(tree_flatten(ref_grads))
    for name, grad in tree_flatten(grads):
        assert mx.allclose(grad, ref_grads[name], rtol=1e-4, atol=1e-5).item(), name


@metal_only
def test_muse_glimmer_compile_patches_merge_images_and_pooled_videos_as_mlx_vlm_does(monkeypatch):
    glimmer = pytest.importorskip("mlx_vlm.models.muse_glimmer.muse_glimmer")
    vision = pytest.importorskip("mlx_vlm.models.muse_glimmer.vision")
    if not hasattr(glimmer.Model, "_encode_vision"):
        pytest.skip("mlx-vlm < 0.8.6 encodes Muse Glimmer images and videos as one stream")
    import unsloth_zoo.mlx.compile as mc

    text = dict(vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=2,
                num_key_value_heads=1, head_dim=32, layer_types=["sliding_attention", "full_attention"],
                layer_rope_theta=[10000.0, 0], sliding_window=16)
    visual = dict(hidden_size=32, intermediate_size=64, num_attention_heads=2, num_hidden_layers=2, patch_size=2,
                  pos_emb_height=4, pos_emb_width=4, layer_types=["window_attention", "full_attention"],
                  use_ij_pos_encoding=True, video_compression_ratio=4)
    config = glimmer.ModelConfig.from_dict(dict(text_config=text, vision_config=visual, image_token_id=5,
                                                video_token_id=6, out_hidden_size=128, projector_hidden_size=64))
    model = glimmer.Model(config)
    patch_dim = 3 * config.vision_config.patch_temporal * 2 * 2
    image, video = mx.random.normal((16, patch_dim)), mx.random.normal((128, patch_dim))
    # 4x4 image grid merges 2x2 into 4 tokens; each 8x8 video group pools then merges into 4.
    ids = mx.array([[1, 5, 5, 5, 5, 2] + [6] * 8 + [3]])
    kwargs = dict(pixel_values_videos=video, image_grid_thw=mx.array([[1, 4, 4]]), video_grid_thw=mx.array([[2, 8, 8]]))
    stock = model.get_input_embeddings(ids, image, **kwargs).inputs_embeds
    for owner, name in ((vision.VisionModel, "__call__"), (glimmer.Model, "get_input_embeddings")):
        monkeypatch.setattr(owner, name, vars(owner)[name])
    monkeypatch.setattr(mc, "_PATCHED_ARCHES", set(mc._PATCHED_ARCHES))
    mc._install_muse_glimmer_compile_patches()
    assert "muse_glimmer" in mc._PATCHED_ARCHES
    patched = model.get_input_embeddings(ids, image, **kwargs).inputs_embeds
    assert mx.array_equal(patched, stock).item()
    def traced():
        return mx.compile(lambda i, p, v: model.get_input_embeddings(
            i, p, pixel_values_videos=v, image_grid_thw=kwargs["image_grid_thw"], video_grid_thw=kwargs["video_grid_thw"],
        ).inputs_embeds)(ids, image, video)

    assert mx.allclose(traced(), stock, atol=1e-5).item()
    monkeypatch.setattr(mc, "_MUSE_GLIMMER_VISION_MAX_PATCHES", 64)
    encoded, encode = [], vision.VisionModel._encode
    monkeypatch.setattr(vision.VisionModel, "_encode", lambda self, pixels, *a: encoded.append(pixels.shape[0]) or encode(self, pixels, *a))
    assert mx.allclose(model.get_input_embeddings(ids, image, **kwargs).inputs_embeds, stock, atol=1e-5).item()
    assert mx.allclose(traced(), stock, atol=1e-5).item()
    assert encoded == [16, 64, 64] * 2
    # A lone video may arrive as pixel_values.
    image_only = model.get_input_embeddings(ids[:, :6], image, image_grid_thw=kwargs["image_grid_thw"]).inputs_embeds
    video_only = model.get_input_embeddings(ids[:, 6:], video, video_grid_thw=kwargs["video_grid_thw"]).inputs_embeds
    assert mx.allclose(mx.concatenate([image_only, video_only], axis=1), stock, atol=1e-5).item()
    with pytest.raises(ValueError, match="do not match"):
        model.get_input_embeddings(ids[:, :4], image, image_grid_thw=kwargs["image_grid_thw"])


@metal_only
def test_mistral5_functions_keep_their_values_and_gain_gradients(monkeypatch):
    attention = pytest.importorskip("mlx_vlm.models.mistral5.attention")
    from mlx_vlm.models.mistral5 import gdp, language
    from unsloth_zoo.mlx.loader import _ensure_mistral5_gradients

    stock = attention.round_fp8, gdp._unit_lower_inverse, language.reduce_experts
    stock_kernel = attention.gated_delta_kernel
    for module, name in ((attention, "round_fp8"), (attention, "gated_delta_kernel"), (gdp, "_unit_lower_inverse"), (language, "reduce_experts")):
        monkeypatch.setattr(module, name, getattr(module, name))
    _ensure_mistral5_gradients("mistral5")
    noise = lambda i, shape, dtype = mx.float32: mx.random.normal(shape, key = mx.random.key(i)).astype(dtype)

    def check(patched, original, reference, primals, cotangent, unused = 0):
        [value], grads = mx.vjp(patched, primals, [cotangent])
        assert mx.array_equal(value, original(*primals)) and value.dtype == cotangent.dtype
        for i, (grad, expected) in enumerate(zip(grads, mx.vjp(reference, primals, [cotangent])[1], strict = True)):
            assert mx.allclose(grad, expected, rtol = 1e-2, atol = 1e-3).item() and (mx.abs(expected).max().item() > 0) == (i >= unused)

    x = noise(0, (2, 3, 128), mx.bfloat16)
    assert not mx.array_equal(attention.round_fp8(x, 128), x)
    check(lambda x: attention.round_fp8(x, 128), lambda x: stock[0](x, 128), lambda x: x, [x], noise(1, x.shape, x.dtype))
    for heads in (24, 2):
        lower = mx.tril(noise(2, (1, heads, 64, 64)) * 0.05, k = -1)
        strict = lambda inverse: lambda x: inverse(mx.tril(x, k = -1))
        check(strict(gdp._unit_lower_inverse), strict(stock[1]), strict(gdp._portable_inverse), [lower], mx.tril(noise(3, lower.shape), k = -1))
    routed, weights = noise(4, (4, 6, 128), mx.bfloat16), mx.abs(noise(5, (1, 3, 2)))
    for order in (None, mx.array([3, 0, 5, 1, 4, 2], dtype = mx.uint32)):
        rows, values = (mx.arange(6), routed.reshape(4, 1, 3, 2, 1, 128)) if order is None else (order, routed)  # an unsorted call keeps its batch axes
        dense = lambda v, w: (v.reshape(4, 6, 128)[:, rows].reshape(4, 1, 3, 2, 128) * w[..., None]).sum(axis = (0, 3)).astype(mx.bfloat16)
        check(lambda v, w: language.reduce_experts(v, w, order), lambda v, w: stock[2](v, w, order), dense, [values, weights], noise(6, (1, 3, 128), mx.bfloat16))
        assert mx.array_equal(language.reduce_experts(values.astype(mx.float16), weights, order), stock[2](values.astype(mx.float16), weights, order))
    shapes = ((2, 6, 2, 32), (2, 6, 2, 32), (2, 6, 2, 8), (2, 6, 2), (2, 6, 2), (2, 2, 8, 32))
    primals = [noise(10 + i, shape) * 0.1 for i, shape in enumerate(shapes)]
    for mask in ((), (mx.array([[True] * 6, [False, False, True, True, True, True]]),)):
        shown = mask[0][..., None, None] if mask else 1  # the kernel writes zeros at a masked step
        for part, (shape, scale) in enumerate((((2, 6, 2, 8), shown), (shapes[-1], 1))):
            output = lambda update, scale = None: lambda *p: update(*p, *mask)[part] * (1 if scale is None else scale)
            check(output(attention.gated_delta_kernel), output(stock_kernel), output(attention.gated_delta_ops, scale), primals, noise(20, shape), unused = part)  # no query reaches the state
