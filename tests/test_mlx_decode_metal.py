# SPDX-License-Identifier: AGPL-3.0-only
import ast
import contextlib
import functools
import gc
import importlib
import inspect
import itertools
import json
import math
import os
import textwrap
from contextvars import ContextVar
from types import FunctionType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from mlx_simulation import mlx_is_simulated

if mlx_is_simulated():
    pytest.skip("Requires native MLX", allow_module_level = True)
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason = "Requires Metal")

import mlx.nn as nn
from mlx_vlm.models.qwen3_5 import language as native
from unsloth_zoo.mlx import inference as decode


def _equal(a, b):
    assert np.array_equal(np.array(a.view(mx.uint8)), np.array(b.view(mx.uint8)))


@pytest.mark.parametrize("mode", ["plain", "off", "absent", "different", "dtype", "shape", "multi", "verify", "verify_no_nax"])
def test_qwen4_pending_tail_submits_each_parent_only_for_a_matching_root(monkeypatch, mode):
    verify = mode.startswith("verify"); rows = 4 if verify else 1
    x, branch, hidden, weights = [mx.zeros((1, rows, width), mx.bfloat16) for width in (8, 4, 8, 2)]
    events = []
    monkeypatch.setattr(decode, "_submit", lambda *roots: events.append(roots))
    if verify:
        monkeypatch.setattr(decode, "_verify_nax_gpu", lambda: mode == "verify")
        monkeypatch.setattr(decode.offload.STAGED_FILLS, "plain_step", False, raising = False)
        for key, value in (("lane", True), ("serving", True), ("plain_decode", False)):
            monkeypatch.setattr(decode._VERIFY_STATE, key, value, raising = False)
    if mode == "absent":
        monkeypatch.delattr(decode.offload.STAGED_FILLS, "submit_after", raising = False)
    else:
        monkeypatch.setattr(decode.offload.STAGED_FILLS, "submit_after", {"off": 0, "verify": 1, "verify_no_nax": 1}.get(mode, 40), raising = False)
    monkeypatch.setattr(decode._QWEN4_LAST_INJECT, "slot", (x, branch.astype(mx.float32) if mode == "dtype" else branch, hidden, weights[..., :1] if mode == "shape" else weights), raising = False)
    roots = (hidden,) if mode == "different" else (x, hidden) if mode == "multi" else (x,); decode._HELD_MX.async_eval(*roots)
    assert events == [(branch, hidden, weights) if mode in ("plain", "verify") else roots]
    if verify:
        folds = [shape for shape in [(1, n, 8) for n in range(1, 10)] + [(2, 4, 8)] if decode._qwen4_fold_verify_tail(mx.zeros(shape))]
        assert folds == ([(1, n, 8) for n in range(3, 9)] if mode == "verify" else [])
        module = nn.Module().eval()
        module.block_inject_weight = weights
        module.input_mix_weight_down = nn.Identity()
        module.input_mix_weight_down._unsloth_lane_verify_scopes = 1
        module._unsloth_qwen4_decode_plan = SimpleNamespace(width = 8, streams = 2, fold = False)
        module._unsloth_qwen4_fast_hc_plan = lambda root, fold: events.append((root, fold)) or root
        forward = SimpleNamespace(_unsloth_qwen4_fast_hc_native = lambda *_: pytest.fail("missed verify read"))
        assert decode._qwen4_fast_hc_read(forward, module, x) is x
        assert events[-1][0] is x and (events[-1][1] == (branch, weights, hidden) if mode == "verify" else events[-1][1] is None)


@pytest.mark.parametrize("after, pending", [(None, True), (0, True), (2, True), (2, False)])
def test_staged_prefix_fills_before_releasing_every_root(monkeypatch, after, pending):
    events = []
    monkeypatch.setattr(decode.offload, "STAGED_FILLS", SimpleNamespace(fills = [lambda: events.append("fill")] if pending else [], held = [], **({"submit_after": after} if after is not None else {})))
    monkeypatch.setattr(mx, "async_eval", lambda *roots: events.append(roots))
    for i in range(3):
        decode._submit(i, i + 10)
        assert events == (["fill", *((j, j + 10) for j in range(i + 1))] if pending and after and i + 1 >= after else [] if pending else [(j, j + 10) for j in range(i + 1)])
    events, flag = [], [0]
    fill = lambda: events.append(("fill", flag[0]))
    fill.early, fill.ready = "lookup", "ple"
    monkeypatch.setattr(decode.offload, "_awake", lambda: events.append("spin") or [None, flag, None, 0.0])
    monkeypatch.setattr(mx, "async_eval", lambda *roots: events.append((roots, flag[0])))
    monkeypatch.setattr(decode.offload, "STAGED_FILLS", SimpleNamespace(fills = [fill], held = [(1, 2)], plain_step = not pending))
    decode.offload.read_staged()
    assert events == [*(["spin"] if pending else []), ("fill", 0), *([(("lookup",), 1)] if pending else []),
                      (("ple",), int(pending)), ((1, 2), int(pending))]


def _model(kernel = 4):
    model = native.Qwen3_5GatedDeltaNet(SimpleNamespace(
        hidden_size = 32, linear_num_value_heads = 2, linear_num_key_heads = 1,
        linear_key_head_dim = 32, linear_value_head_dim = 32,
        linear_conv_kernel_dim = kernel, rms_norm_eps = 1e-6,
    ))
    model.set_dtype(mx.bfloat16)
    model.eval()
    model.freeze()
    return model


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_kernel_preserves_native_window_reduction_rounding_and_split(dtype):
    for width, channels, key_dim, batch in [(2, 3, 1, 1), (4, 96, 32, 3), (4, 8192, 2048, 1), (8, 131, 40, 2)]:
        spread = lambda shape: mx.random.normal(shape) * mx.exp(3 * mx.random.normal(shape))  # reaches exp rounding
        state = spread((batch, width - 1, channels)).astype(dtype)
        x = spread((batch, 1, 2 * channels)).astype(dtype)[..., channels:]  # strided, like a projection slice
        weight = mx.random.normal((channels, width)).T
        window = mx.concatenate([state, x], axis = 1)
        out = nn.silu(native._qwen3_5_decode_depthwise_conv(window, weight))
        for actual, expected in zip(decode._decode_conv(state, x, weight, key_dim),
                                    [window, *mx.split(out, [key_dim, 2 * key_dim], -1)]):
            _equal(actual, expected)


def test_scope_preserves_native_method_weights_and_restores(monkeypatch):
    models = [_model(), _model()]
    root = nn.Sequential(*models)
    root.eval()
    x = mx.random.normal((2, 4, 128)).astype(mx.bfloat16)
    with pytest.raises(RuntimeError, match = "cancel"):
        with decode.fused_decode_conv_silu(root):
            classes = [type(m) for m in models]
            assert all(c is not native.Qwen3_5GatedDeltaNet for c in classes)
            with decode.fused_decode_conv_silu(root):
                assert [type(m) for m in models] == classes
            step = mx.random.normal((2, 1, 32)).astype(mx.bfloat16)
            for model in models:
                for factor in (2, .25):
                    model.conv1d.weight = model.conv1d.weight * factor
                    assert type(model)._causal_conv1d_decode is native.Qwen3_5GatedDeltaNet._causal_conv1d_decode
                    _equal(model(step), native.Qwen3_5GatedDeltaNet.__call__(model, step))
            raise RuntimeError("cancel")
    assert all(type(m) is native.Qwen3_5GatedDeltaNet for m in models)


def test_decode_and_prefill_preserve_outputs_and_cache(monkeypatch):
    model = _model()
    samples = [mx.random.normal((2, n, 32)).astype(mx.bfloat16) for n in (3, 1, 1)]
    cache = native.ArraysCache(size = 2)
    expected = []
    for x in samples:
        out = model(x, cache = cache)
        mx.eval(out, cache.state)
        expected.append((out, list(cache.state)))
    cache = native.ArraysCache(size = 2)
    fused = decode._decode_conv
    calls = []
    def observed(*args):
        calls.append(None)
        return fused(*args)
    monkeypatch.setattr(decode, "_decode_conv", observed)
    with decode.fused_decode_conv_silu(model):
        for x, (out, states) in zip(samples, expected):
            calls.clear()
            _equal(model(x, cache = cache), out)
            for actual, state in zip(cache.state, states):
                _equal(actual, state)
            assert len(calls) == (1 if x.shape[1] == 1 else 0)


def test_reentering_the_scope_does_not_reread_the_bodies(monkeypatch):
    model = _model()
    with decode.fused_decode_conv_silu(model):
        pass
    monkeypatch.setattr(decode, "_source_expression", lambda node: pytest.fail("read again"))
    with decode.fused_decode_conv_silu(model):
        assert type(model) is not native.Qwen3_5GatedDeltaNet


def test_unsupported_geometry_uses_native(monkeypatch):
    monkeypatch.setattr(decode, "_decode_conv", lambda *args: pytest.fail("unsupported window reached Metal fusion"))
    wide, model = _model(9), _model()
    with decode.fused_decode_conv_silu(nn.Sequential(wide, model)):
        state, step = mx.zeros((2, 3, 128), mx.bfloat16), mx.random.normal((2, 1, 128)).astype(mx.bfloat16)
        _equal(wide(step[..., :32]), native.Qwen3_5GatedDeltaNet.__call__(wide, step[..., :32]))
        for args in [(state, step, 1, False), (state, step.astype(mx.float16), 1, True), (state[:, 1:], step, 1, True)]:
            window, qkv = model._unsloth_decode_conv(*args)
            assert qkv is None
            _equal(window, mx.concatenate(args[:2], axis = 1))


def test_training_and_missing_kernel_keep_native(monkeypatch):
    model = _model()
    model.train()
    with decode.fused_decode_conv_silu(model):
        assert type(model) is native.Qwen3_5GatedDeltaNet
    model.eval()
    monkeypatch.setattr(decode, "_decode_conv_kernel", lambda: None)
    with decode.fused_decode_conv_silu(model):
        assert type(model) is native.Qwen3_5GatedDeltaNet


def test_live_globals_and_changed_arithmetic_keep_native(monkeypatch):
    model = _model()
    x = mx.random.normal((2, 1, 32)).astype(mx.bfloat16)
    with decode.fused_decode_conv_silu(model):
        update = native.gated_delta_update
        calls = []
        def observed(*args, **kwargs):
            calls.append(None)
            return update(*args, **kwargs)
        monkeypatch.setattr(native, "gated_delta_update", observed)
        mx.eval(model(x))
        assert calls
        silu = nn.silu
        monkeypatch.setattr(nn, "silu", lambda value: silu(value) * 2)
        _equal(model(x), native.Qwen3_5GatedDeltaNet.__call__(model, x))
        monkeypatch.setattr(nn, "silu", silu)
        conv = native._qwen3_5_decode_depthwise_conv
        monkeypatch.setattr(native, "_qwen3_5_decode_depthwise_conv", lambda *args: conv(*args) * 2)
        _equal(model(x), native.Qwen3_5GatedDeltaNet.__call__(model, x))
    with decode.fused_decode_conv_silu(model):
        assert type(model) is native.Qwen3_5GatedDeltaNet


@pytest.mark.parametrize("drift", ["replaced", "globals"])
def test_silu_drifting_inside_an_open_scope_keeps_native(drift, monkeypatch):
    model = _model(9 if drift == "replaced" else 4)
    x = mx.random.normal((2, 1, 32)).astype(mx.bfloat16)
    plain = getattr(nn.silu, "__wrapped__", nn.silu)
    twin = lambda: FunctionType(plain.__code__, dict(plain.__globals__), plain.__name__)
    captured = twin()
    monkeypatch.setattr(nn, "silu", captured)
    with decode.fused_decode_conv_silu(model):
        if drift == "replaced":
            monkeypatch.setattr(nn, "silu", twin())  # same source, so a later scope entry still finds it held
            with decode.fused_decode_conv_silu(_model(9)):
                pass
        captured.__globals__["mx"] = SimpleNamespace(sigmoid = lambda value: mx.sigmoid(value) * 2)
        _equal(model(x), native.Qwen3_5GatedDeltaNet.__call__(model, x))


@pytest.mark.parametrize("drift", ["hash", "body"])
def test_a_changed_silu_body_keeps_native(drift, monkeypatch):
    if drift == "hash":
        monkeypatch.setitem(decode._CONV_SILU_CONTRACT["mlx.nn"], "silu", "stale")
    else:
        monkeypatch.setattr(nn, "silu", nn.gelu)  # a real function whose body is not the pinned one
    model = _model()
    with decode.fused_decode_conv_silu(model):
        assert type(model) is native.Qwen3_5GatedDeltaNet


def test_inherited_contract_has_no_model_name_restriction():
    class OtherRecurrentBlock(native.Qwen3_5GatedDeltaNet):
        pass
    model = _model()
    model.__class__ = OtherRecurrentBlock
    with decode.fused_decode_conv_silu(model):
        assert type(model) is not OtherRecurrentBlock
    assert type(model) is OtherRecurrentBlock

def test_overlapping_scopes_keep_the_module_fused_until_the_last_exit():
    # Two scopes (generation, Studio) own one module; without a count the first exit loses the kernel.
    model = _model()
    root = nn.Sequential(model)
    root.eval()
    outer = decode.fused_decode_conv_silu(root)
    outer.__enter__()
    fused = type(model)
    assert fused is not native.Qwen3_5GatedDeltaNet
    inner = decode.fused_decode_conv_silu(root)
    inner.__enter__()
    try:
        outer.__exit__(None, None, None)
        assert type(model) is fused
    finally:
        inner.__exit__(None, None, None)
    assert type(model) is native.Qwen3_5GatedDeltaNet
    leftover = [key for key in (*model.__dict__, *dict.keys(model))
                if key.startswith("_unsloth_decode")]
    assert leftover == []


def test_tests_ahead_of_the_decode_branch_still_decide(monkeypatch, tmp_path):
    # mlx-vlm 0.6.0-0.6.15 reach the decode branch through an elif behind a verify sink.
    source = textwrap.dedent(inspect.getsource(native.Qwen3_5GatedDeltaNet.__call__)).replace(
        "cache: Optional[Any] = None,", "cache: Optional[Any] = None, sink = None,", 1)
    keyword = "if" if "    if (\n        S == 1" in source else "elif"  # 0.6.0-0.6.15 already sit behind gdn_sink
    source = source.replace(f"    {keyword} (\n        S == 1", f"    {keyword} sink is not None:\n        conv_out = "
                            "nn.silu(self.conv1d(conv_input))\n    elif (\n        S == 1", 1)
    assert "if sink is not None:" in source
    (tmp_path / "guarded_decode.py").write_text(
        f"import {native.__name__} as base\nglobals().update((k, v) for k, v in vars(base).items() if k[:2] != '__')"
        f"\nclass Guarded(Qwen3_5GatedDeltaNet):\n{textwrap.indent(source, '    ')}")
    monkeypatch.syspath_prepend(str(tmp_path))
    model, calls, fused = _model(), [], decode._decode_conv
    model.__class__ = guarded = importlib.import_module("guarded_decode").Guarded
    monkeypatch.setattr(decode, "_decode_conv", lambda *args: calls.append(None) or fused(*args))
    x = mx.random.normal((2, 1, 32)).astype(mx.bfloat16)
    with decode.fused_decode_conv_silu(model):
        for sink, launches_so_far in ((None, 1), ([], 1)):
            _equal(model(x, sink = sink), guarded.__call__(model, x, sink = sink))
            assert len(calls) == launches_so_far


@pytest.mark.parametrize("anchor, inserted", [
    ("    conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)\n", "    conv_input[:, :, 0] = 0\n"),
    ("    q, k, v = [", "    self.key_dim = 1\n"),
])
def test_statements_the_fused_call_would_skip_keep_native(anchor, inserted):
    source = textwrap.dedent(inspect.getsource(native.Qwen3_5GatedDeltaNet.__call__))
    assert decode._decode_conv_sites(ast.parse(source).body[0]) is not None
    edited = source.replace(anchor, anchor + inserted if anchor.endswith("\n") else inserted + anchor, 1)
    assert edited != source and decode._decode_conv_sites(ast.parse(edited).body[0]) is None


def _text_model(vlm, hidden = 256, head_dim = 32):
    from mlx_lm.models import qwen3_5 as lm35
    from mlx_vlm.models.qwen3_5.config import TextConfig
    config = dict(
        model_type = "qwen3_5", hidden_size = hidden, intermediate_size = 128, num_hidden_layers = 4,
        num_attention_heads = 2, rms_norm_eps = 1e-6, vocab_size = 64, num_key_value_heads = 1,
        max_position_embeddings = 512, linear_num_value_heads = 2, linear_num_key_heads = 1,
        linear_key_head_dim = 32, linear_value_head_dim = 32, linear_conv_kernel_dim = 4, head_dim = head_dim,
        rope_parameters = {"type": "default", "mrope_section": [11, 11, 10], "rope_theta": 100000,
                           "partial_rotary_factor": 0.25},
    )
    outer = native.LanguageModel(TextConfig(**config)) if vlm else lm35.TextModel(lm35.TextModelArgs(**config))
    outer.set_dtype(mx.bfloat16)
    outer.eval()
    for _, module in outer.named_modules():
        if type(module) is nn.RMSNorm:
            module.weight = (1 + mx.random.normal(module.weight.shape) * 0.3).astype(mx.bfloat16)
    return outer


@pytest.mark.parametrize("width", [3, 1030, 8193])
def test_add_rms_norm_partial_rows_bitwise(width):
    x, r = (mx.random.normal((3, width)).astype(mx.bfloat16) for _ in range(2))
    w = mx.random.normal((width,)).astype(mx.bfloat16)
    h, out = decode._fused_add_rms_norm(x[1:], r[1:], w, 1e-6)
    _equal(h, x[1:] + r[1:])
    _equal(out, mx.fast.rms_norm(x[1:] + r[1:], w, 1e-6))


@pytest.mark.parametrize("hidden", [256, 4104])
@pytest.mark.parametrize("vlm", [False, True], ids = ["lm", "vlm"])
def test_prenorm_layers_hand_the_normalized_residual_on_bitwise(vlm, hidden, monkeypatch):
    outer = _text_model(vlm, hidden)
    model = outer.model
    layers, base = model.layers, type(model.layers[0])
    assert decode._add_norm_verified(mx.bfloat16, hidden)
    launches, fused = [], decode._fused_add_rms_norm
    monkeypatch.setattr(decode, "_fused_add_rms_norm", lambda *args: launches.append(None) or fused(*args))

    # mlx-vlm 0.7.4 Qwen3.5 decode reads unwritten memory with 2+ rows; batched output is not bitwise.
    rows = 1 if vlm else 3

    def generate():
        cache = outer.make_cache()
        steps = [mx.random.randint(0, 64, (rows, 5), key = mx.random.key(1)),
                 *(mx.random.randint(0, 64, (rows, 1), key = mx.random.key(i)) for i in range(2, 5))]
        return [model(tokens, cache = cache) for tokens in steps]

    expected = generate()
    # as generation_mode enters them: the existing scope leaves these layers to the handoff
    with decode.fused_residual_norm(model), decode.fused_residual_norm_handoff(model):
        assert all(type(layer).__bases__ == (base,) for layer in layers)
        for actual, native_out in zip(generate(), expected):
            _equal(actual, native_out)
        # Per forward: every layer's residual add and all but the last layer's output handoff.
        assert len(launches) == 4 * (2 * len(layers) - 1)
        assert all(layer._unsloth_handoff_in.value is None for layer in layers[1:])
    assert all(type(layer) is base for layer in layers)
    assert not any(key.startswith("_unsloth_handoff") for layer in layers for key in vars(layer))


@pytest.mark.parametrize("change", ["none", "other_input", "weight", "eps", "rebound"])
def test_prenorm_handoff_is_taken_only_for_the_residual_it_normalized(change, monkeypatch):
    model = _text_model(False).model
    first, second = model.layers[:2]
    base = type(second)
    x = mx.random.normal((1, 2, 256)).astype(mx.bfloat16)
    with decode.fused_residual_norm_handoff(model):
        out = first(x)
        residual, normed, _, _ = second._unsloth_handoff_in.value
        assert residual is out
        if change == "none":
            assert second._unsloth_take_norm(second.input_layernorm, out) is normed
            return
        if change == "other_input":
            out = out + 1
        elif change == "weight":
            second.input_layernorm.weight = second.input_layernorm.weight * 3
        elif change == "eps":
            second.input_layernorm.eps = 0.5
        else:
            original = nn.RMSNorm.__call__
            monkeypatch.setattr(nn.RMSNorm, "__call__", lambda self, value: original(self, value) * 0.5)
        _equal(second(out), base.__call__(second, out))


def test_overlapping_handoff_scopes_keep_the_layers_fused_until_the_last_exit():
    # model.generate enters the scope outside generation_mode's lock, so two calls can exit out of order.
    outer = _text_model(False)
    model = outer.model
    layers, base = model.layers, type(model.layers[0])
    tokens = mx.random.randint(0, 64, (1, 3))
    expected = outer(tokens)
    first, second = decode.fused_residual_norm_handoff(model), decode.fused_residual_norm_handoff(model)
    first.__enter__()
    fused = type(layers[0])
    second.__enter__()
    first.__exit__(None, None, None)
    assert all(type(layer) is fused for layer in layers)
    assert all("_unsloth_handoff_in" in vars(layer) for layer in layers[1:])
    _equal(outer(tokens), expected)
    second.__exit__(None, None, None)
    assert all(type(layer) is base for layer in layers)
    assert not any(key.startswith("_unsloth_handoff") for layer in layers for key in vars(layer))


class _NormLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm, self.post_attention_layernorm = nn.RMSNorm(256), nn.RMSNorm(256)

    def loosen(self, value = None):
        self.post_attention_layernorm.eps = 0.5
        return value


class _RescaledLayer(_NormLayer):
    def __call__(self, x):
        r = self.input_layernorm(x)
        h = x + r
        if x.ndim:
            h = h * 2
        return h + self.post_attention_layernorm(h)


class _InterveningLayer(_NormLayer):
    def __call__(self, x):
        r = self.input_layernorm(x)
        h = x + r
        self.post_attention_layernorm.eps = 0.5
        return h + self.post_attention_layernorm(h)


class _NestedLayer(_NormLayer):
    def __call__(self, x):
        r = self.input_layernorm(x)
        h = x + r
        if x.ndim:
            h = h + 1
            r = self.post_attention_layernorm(h)
        return h + r


class _WalrusLayer(_NormLayer):
    def __call__(self, x):
        r = self.input_layernorm(x)
        h = x + r
        r = mx.add((h := h + 1), self.post_attention_layernorm(h))
        return h + r


class _ShadowingLayer(_NormLayer):
    def __call__(self, x):
        r = self.input_layernorm(x)
        h = x + r
        r = [self.post_attention_layernorm(h) for h in (x, r)][0]
        return h + r


class _EarlierCallLayer(_NormLayer):
    def __call__(self, x):
        r = self.input_layernorm(x)
        h = x + r
        r = mx.add(self.loosen(r), self.post_attention_layernorm(h))
        return h + r


@pytest.mark.parametrize("layer", [_RescaledLayer, _InterveningLayer, _NestedLayer, _WalrusLayer, _ShadowingLayer, _EarlierCallLayer])
def test_a_norm_that_cannot_move_up_to_its_addition_keeps_native(layer):
    root = nn.Sequential(layer(), layer())
    root.eval()
    with decode.fused_residual_norm_handoff(root):
        assert all(type(module) is layer for module in root.layers)


def test_prenorm_layers_keep_native_when_the_kernel_disagrees(monkeypatch):
    model = _text_model(False).model
    fused = decode._fused_add_rms_norm
    monkeypatch.setattr(decode, "_fused_add_rms_norm", lambda *args: (fused(*args)[0], fused(*args)[1] * 2))
    monkeypatch.setattr(decode, "_ADD_NORM_VERDICTS", {})
    tokens = mx.random.randint(0, 64, (1, 3))
    expected = model(tokens)
    with decode.fused_residual_norm_handoff(model):
        _equal(model(tokens), expected)


from mlx_lm.models import cache as lm_cache, gated_delta as lm_gated_delta, qwen3_5 as lm_qwen3_5
try:
    from mlx_vlm.models.qwen3_5 import gated_delta as vlm_gated_delta
except ImportError:  # mlx-vlm < 0.6 layers call mlx-lm's module
    vlm_gated_delta = lm_gated_delta

# Exercise the route on a module that does not pack on its own.
_PACKED_SOURCES = [case for case in [(native, vlm_gated_delta, native.Qwen3_5GatedDeltaNet, native.ArraysCache),
                                     (lm_qwen3_5, lm_gated_delta, lm_qwen3_5.GatedDeltaNet, lm_cache.ArraysCache)]
                   if not hasattr(case[1], "_gated_delta_kernel_packed")]
_, routed_gated_delta, _ROUTED_LAYER, _ = _PACKED_SOURCES[0] if _PACKED_SOURCES else (None,) * 4
_needs_unpacked_source = pytest.mark.skipif(not _PACKED_SOURCES, reason = "every installed gated-delta module packs")


def _packable_model(layer = _ROUTED_LAYER):
    model = layer(SimpleNamespace(
        hidden_size = 64, linear_num_value_heads = 4, linear_num_key_heads = 2,
        linear_key_head_dim = 128, linear_value_head_dim = 24,
        linear_conv_kernel_dim = 4, rms_norm_eps = 1e-6,
    ))
    model.set_dtype(mx.bfloat16)
    model.eval()
    model.freeze()
    return model


def _recurrence(dtype, B = 2, T = 7, Hk = 2, Hv = 4, Dk = 128, Dv = 24, gate = None):
    q, k = (mx.random.normal((B, T, Hk, Dk)).astype(dtype) * Dk ** -0.5 for _ in range(2))
    v = mx.random.normal((B, T, Hv, Dv)).astype(dtype)
    g = mx.random.uniform(0.5, 1.0, gate or (B, T, Hv))
    beta = mx.random.uniform(0.0, 1.0, (B, T, Hv)).astype(dtype)
    return q, k, v, g, beta, mx.random.normal((B, Hv, Dv, Dk))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_packed_gated_delta_kernel_matches_the_generic_kernel_bitwise(dtype):
    for shape in [dict(B = 1, T = 2, Hk = 1, Hv = 1, Dv = 8), dict(), dict(B = 1, T = 300, Hk = 16, Hv = 32, Dv = 128)]:
        args = _recurrence(dtype, **shape)
        for actual, expected in zip(decode._packed_gated_delta(*args), vlm_gated_delta.gated_delta_kernel(*args)):
            _equal(actual, expected)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_pipelined_gated_delta_kernel_matches_generic_and_routes_long_prefill(dtype, monkeypatch):
    tol_y = 2e-2 if dtype == mx.bfloat16 else (5e-3 if dtype == mx.float16 else 1e-4)
    def _close(a, b, tol, atol = 1e-4):
        af, bf = a.astype(mx.float32), b.astype(mx.float32)
        assert mx.abs(af - bf).max().item() <= tol * mx.abs(bf).max().item() + atol

    for shape in (dict(B = 1, T = 64, Hk = 2, Hv = 4, Dk = 64, Dv = 24),
                  dict(B = 1, T = 65, Hk = 2, Hv = 4, Dk = 96, Dv = 32),
                  dict(B = 2, T = 77, Hk = 4, Hv = 8, Dk = 128, Dv = 128),
                  dict(B = 1, T = 66, Hk = 2, Hv = 4, Dk = 256, Dv = 20)):
        args = _recurrence(dtype, **shape)
        got, ref = decode._pipelined_gated_delta(*args), vlm_gated_delta.gated_delta_kernel(*args)
        mx.eval(*got, *ref)
        _close(got[0], ref[0], tol_y); _close(got[1], ref[1], 1e-4, 1e-5)

    if qwen4 is None:
        return
    import threading
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.qwen3_5 import language as vlm_q35
    from mlx_vlm.models.qwen3_next import language as vlm_q3n
    from mlx_lm.models import qwen3_5 as lm_q35, qwen3_next as lm_q3n
    from mlx_lm.models.cache import ArraysCache as LmArraysCache

    monkeypatch.setattr(decode, "_GATED_DELTA_VERDICTS", {})
    pipe_calls, orig_pipe = [], decode._pipelined_gated_delta
    monkeypatch.setattr(decode, "_pipelined_gated_delta", lambda *a: pipe_calls.append(a[1].shape[1]) or orig_pipe(*a))
    cfg = SimpleNamespace(
        hidden_size = 512, linear_num_key_heads = 2, linear_num_value_heads = 4,
        linear_key_head_dim = 128, linear_value_head_dim = 128, linear_conv_kernel_dim = 4,
        rms_norm_eps = 1e-6, output_gate_type = "sigmoid", hidden_act = "silu",
        num_key_value_heads = 2, num_attention_heads = 4,
    )
    def _make(cls):
        m = cls(cfg)
        m.update(nn.utils.tree_map(lambda p: mx.random.normal(p.shape) * 0.1, m.parameters()))
        m.set_dtype(dtype); m.eval()
        return m

    q4_gdn = _make(qwen4.Qwen4ExpGatedDeltaNet)
    short_args, long_args = _recurrence(dtype, B = 1, T = 16, Hk = 2, Hv = 4, Dv = 32), _recurrence(dtype, B = 1, T = 70, Hk = 2, Hv = 4, Dv = 32)
    ref_short, ref_long = vlm_gated_delta.gated_delta_kernel(*short_args), vlm_gated_delta.gated_delta_kernel(*long_args)
    with decode.fused_packed_gated_delta(q4_gdn):
        route = vlm_gated_delta.gated_delta_kernel
        for a, b in zip(route(*long_args), ref_long):
            _equal(a, b)
        assert pipe_calls == []
        tok = decode._PIPELINED_GATED_DELTA_CALLER.set(True)
        try:
            got_short, got_long1, got_long2 = route(*short_args), route(*long_args), route(*long_args)
        finally:
            decode._PIPELINED_GATED_DELTA_CALLER.reset(tok)
    assert pipe_calls == [70, 70]
    for a, b in zip(got_short, ref_short):
        _equal(a, b)
    for got_l in (got_long1, got_long2):
        mx.eval(*got_l, *ref_long)
        _close(got_l[0], ref_long[0], tol_y); _close(got_l[1], ref_long[1], 1e-4, 1e-5)

    x_pre = (mx.random.normal((1, 70, 512), key = mx.random.key(61)) * 0.3).astype(dtype)
    x_dec = (mx.random.normal((1, 1, 512), key = mx.random.key(62)) * 0.3).astype(dtype)
    others = [(_make(c), cc) for c, cc in ((vlm_q35.Qwen3_5GatedDeltaNet, ArraysCache), (lm_q35.GatedDeltaNet, LmArraysCache),
                                           (vlm_q3n.Qwen3NextGatedDeltaNet, ArraysCache), (lm_q3n.Qwen3NextGatedDeltaNet, LmArraysCache))]
    mx.eval(x_pre, x_dec, *[m.parameters() for m, _ in others])
    c_ref, c_got = ArraysCache(2), ArraysCache(2)
    y_pre_ref, y_dec_ref = q4_gdn(x_pre, cache = c_ref), q4_gdn(x_dec, cache = c_ref)
    other_refs = [m(x_pre, cache = cc(2)) for m, cc in others]
    pipe_calls.clear()
    with decode.fused_packed_gated_delta(q4_gdn), decode.fused_qwen4_prefill(q4_gdn):
        y_pre_got, y_dec_got = q4_gdn(x_pre, cache = c_got), q4_gdn(x_dec, cache = c_got)
        assert pipe_calls == [70]
        y_q35_same = others[0][0](x_pre, cache = ArraysCache(2))
        thread_out = []
        tok = decode._PIPELINED_GATED_DELTA_CALLER.set(True)
        try:
            t = threading.Thread(target = lambda: (thread_out.append(others[0][0](x_pre, cache = ArraysCache(2))), mx.eval(thread_out[0])))
            t.start(); t.join()
        finally:
            decode._PIPELINED_GATED_DELTA_CALLER.reset(tok)
        assert pipe_calls == [70]
    other_scoped = []
    for m, cc in others:
        with decode.fused_packed_gated_delta(m), decode.fused_qwen4_prefill(m):
            other_scoped.append(m(x_pre, cache = cc(2)))
    assert pipe_calls == [70]
    mx.eval(y_pre_ref, y_dec_ref, y_pre_got, y_dec_got, c_ref.state, c_got.state, y_q35_same, thread_out[0], *other_refs, *other_scoped)
    _close(y_pre_got, y_pre_ref, tol_y); _close(y_dec_got, y_dec_ref, tol_y)
    _equal(c_got[0], c_ref[0]); _close(c_got[1], c_ref[1], 1e-4, 1e-5)
    _equal(y_q35_same, other_refs[0]); _equal(thread_out[0], other_refs[0])
    for got_o, ref_o in zip(other_scoped, other_refs):
        _equal(got_o, ref_o)


@pytest.mark.parametrize("consumer, source, layer, cache_type", _PACKED_SOURCES)
def test_packed_scope_preserves_prefill_and_decode_and_restores(consumer, source, layer, cache_type, monkeypatch):
    model = _packable_model(layer)
    samples = [mx.random.normal((2, n, 64)).astype(mx.bfloat16) for n in (5, 1, 3)]
    cache, expected = cache_type(size = 2), []
    for x in samples:
        out = model(x, cache = cache)
        mx.eval(out, cache.state)
        expected.append((out, list(cache.state)))
    stock, update, packed, calls = source.gated_delta_kernel, source.gated_delta_update, decode._packed_gated_delta, []
    patched = lambda *args, **kwargs: update(*args, **kwargs)  # the training patches rebind source and consumers alike
    monkeypatch.setattr(source, "gated_delta_update", patched)
    monkeypatch.setattr(consumer, "gated_delta_update", patched)
    monkeypatch.setattr(decode, "_packed_gated_delta", lambda *args: calls.append(None) or packed(*args))
    monkeypatch.setattr(decode, "_GATED_DELTA_VERDICTS", {})
    cache = cache_type(size = 2)
    with pytest.raises(RuntimeError, match = "cancel"):
        with decode.fused_decode_conv_silu(model), decode.fused_packed_gated_delta(model):
            route = source.gated_delta_kernel
            with decode.fused_packed_gated_delta(model):
                assert source.gated_delta_kernel is route is not stock
            assert source.gated_delta_kernel is route
            for x, (out, states) in zip(samples, expected):
                calls.clear()
                _equal(model(x, cache = cache), out)
                for actual, state in zip(cache.state, states):
                    _equal(actual, state)
                assert len(calls) == (x.shape[1] > 1)
            assert all(decode._GATED_DELTA_VERDICTS.values())
            raise RuntimeError("cancel")
    assert source.gated_delta_kernel is stock


@_needs_unpacked_source
def test_packed_route_keeps_other_shapes_and_a_differing_kernel_on_the_generic_kernel(monkeypatch, caplog):
    stock, packed = routed_gated_delta.gated_delta_kernel, decode._packed_gated_delta
    monkeypatch.setattr(decode, "_GATED_DELTA_VERDICTS", {})
    with decode.fused_packed_gated_delta(_packable_model()):
        route = routed_gated_delta.gated_delta_kernel
        args = _recurrence(mx.bfloat16)
        route(*args)
        monkeypatch.setattr(decode, "_packed_gated_delta", lambda *a: ("packed",))
        assert route(*args) == ("packed",)
        monkeypatch.setattr(decode, "_packed_gated_delta", lambda *a: pytest.fail("ineligible call was packed"))
        others = [_recurrence(mx.bfloat16, T = 1), _recurrence(mx.bfloat16, Dk = 64), _recurrence(mx.bfloat16, Dv = 12),
                  _recurrence(mx.bfloat16, gate = (2, 7, 4, 128)), (*args, mx.ones((2, 7), mx.bool_)),
                  (*args[:3], args[3].astype(mx.float16), *args[4:]), (*args[:5], args[5].astype(mx.float16))]
        for other in others:
            for actual, expected in zip(route(*other), stock(*other)):
                _equal(actual, expected)
        for dtype, y, state in [(mx.float16, 0, 1), (mx.float32, 1, 0)]:
            monkeypatch.setattr(decode, "_packed_gated_delta", lambda *a: (packed(*a)[0] + y, packed(*a)[1] + state))
            args = _recurrence(dtype)
            for _ in range(2):
                for actual, expected in zip(route(*args), stock(*args)):
                    _equal(actual, expected)
                monkeypatch.setattr(decode, "_packed_gated_delta", lambda *a: pytest.fail("rejected layout was packed"))
            assert caplog.text.count("packed gated-delta kernel differs") == y + 1
        monkeypatch.setattr(decode, "_packed_gated_delta", lambda *a: pytest.fail("drifted binding was packed"))
        monkeypatch.setattr(routed_gated_delta, "_gated_delta_kernel", routed_gated_delta._make_gated_delta_kernel())
        route(*_recurrence(mx.bfloat16))


@_needs_unpacked_source
@pytest.mark.parametrize("reason", ["switch", "upstream", "body", "kernel", "distributed", "model"])
def test_packed_scope_steps_aside(reason, monkeypatch, caplog):
    stock, model = routed_gated_delta.gated_delta_kernel, _packable_model()
    if reason == "switch":
        monkeypatch.setenv("UNSLOTH_MLX_PACKED_GATED_DELTA", "0")
    elif reason == "upstream":
        monkeypatch.setattr(routed_gated_delta, "_gated_delta_kernel_packed", object(), raising = False)
    elif reason == "body":
        monkeypatch.setattr(routed_gated_delta, "_make_gated_delta_kernel", lambda *args, **kwargs: None)
    elif reason == "kernel":
        monkeypatch.setattr(decode, "_packed_gated_delta_kernel", lambda: None)
    elif reason == "distributed":
        model._unsloth_mlx_distributed_parallel_mode = "tensor"
    else:
        model = _model().in_proj_qkv
    with caplog.at_level("WARNING"), decode.fused_packed_gated_delta(model):
        assert routed_gated_delta.gated_delta_kernel is stock
    assert ("differs from the version" in caplog.text) == (reason == "body")


@_needs_unpacked_source
def test_packed_scope_leaves_a_binding_it_no_longer_owns(monkeypatch):
    stock, model, foreign = routed_gated_delta.gated_delta_kernel, _packable_model(), lambda *args: None
    with decode.fused_packed_gated_delta(model):
        monkeypatch.setattr(routed_gated_delta, "gated_delta_kernel", foreign)
        with decode.fused_packed_gated_delta(model):
            pass
    assert routed_gated_delta.gated_delta_kernel is foreign
    monkeypatch.setattr(routed_gated_delta, "gated_delta_kernel", stock)
    with decode.fused_packed_gated_delta(model):
        assert routed_gated_delta.gated_delta_kernel is not stock
    assert routed_gated_delta.gated_delta_kernel is stock


def _step_model(key_heads = 16, value_heads = 32, dtype = mx.bfloat16, gates = (mx.float32, mx.bfloat16), spread = 1.0):
    model = native.Qwen3_5GatedDeltaNet(SimpleNamespace(
        hidden_size = 64, linear_num_value_heads = value_heads, linear_num_key_heads = key_heads,
        linear_key_head_dim = 128, linear_value_head_dim = 128, linear_conv_kernel_dim = 4, rms_norm_eps = 1e-6,
    ))
    model.set_dtype(dtype)
    model.conv1d.weight = model.conv1d.weight * spread  # wide convolutions reach the SiLU's exp rounding
    model.A_log = (mx.random.normal((value_heads,)) * 1.5).astype(gates[0])
    model.dt_bias = (mx.random.normal((value_heads,)) * 3).astype(gates[1])
    model.norm.weight = (1 + 0.3 * mx.random.normal((128,))).astype(dtype)
    model.eval()
    model.freeze()
    return model


def _steps(model, xs, cache = None, lengths = None):
    cache, out = cache or native.ArraysCache(size = 2), []
    for i, x in enumerate(xs):
        if i == 1 and lengths is not None:  # decode rows of a ragged batch inside a speculative block
            cache.lengths = mx.array(lengths)
            cache.start_speculation(8)
        out.append((model(x, cache = cache), *cache.state))
    if lengths is not None:
        out.append(tuple(a for record in cache._speculation["records"].values() for a in record if isinstance(a, mx.array)))
    return out


@pytest.mark.parametrize("heads, dtype, gates, rows, spread, lengths", [
    ((16, 32), mx.bfloat16, (mx.float32, mx.bfloat16), 1, 1.0, None),  # Qwen3.5-9B
    ((16, 32), mx.bfloat16, (mx.bfloat16, mx.bfloat16), 2, 4.0, [1, 0]),  # Qwen3.6-35B-A3B
    ((2, 6), mx.float16, (mx.float32, mx.float32), 3, 0.3, None),
])
def test_decode_step_matches_the_native_layer_bitwise(heads, dtype, gates, rows, spread, lengths, monkeypatch):
    model = _step_model(*heads, dtype, gates, spread)
    xs = [(mx.random.normal((rows, n, 64)) * 4).astype(dtype) for n in (5, 1, 1, 1, 2, 1)]
    expected = _steps(model, xs, lengths = lengths)
    fused, calls = decode._decode_step, []
    monkeypatch.setattr(decode, "_decode_step", lambda *args: calls.append(None) or fused(*args))
    monkeypatch.setattr(decode, "_DECODE_STEP_VERDICTS", {})
    with decode.fused_decode_conv_silu(model):
        for actual, stock in zip(_steps(model, xs, lengths = lengths), expected, strict = True):
            for x, y in zip(actual, stock):
                _equal(x, y)
    assert list(decode._DECODE_STEP_VERDICTS.values()) == [True] and len(calls) == 4  # one check, three steps


def test_decode_step_keeps_the_native_layer_when_it_differs_or_cannot_serve(monkeypatch, caplog):
    model, cache, stock = _step_model(2, 4), native.ArraysCache(size = 2), native.ArraysCache(size = 2)
    xs = [(mx.random.normal((2, n, 64)) * 4).astype(mx.bfloat16) for n in (3, 1, 1)]
    fused = decode._decode_step
    monkeypatch.setattr(decode, "_decode_step", lambda *args: [t + (i == 1) for i, t in enumerate(fused(*args))])
    monkeypatch.setattr(decode, "_DECODE_STEP_VERDICTS", {})
    with caplog.at_level("WARNING"), decode.fused_decode_conv_silu(model):
        native_steps = [(native.Qwen3_5GatedDeltaNet.__call__(model, x, cache = stock), *stock.state) for x in xs]
        for actual, expected in zip(_steps(model, xs, cache), native_steps):
            for x, y in zip(actual, expected):
                _equal(x, y)
    assert list(decode._DECODE_STEP_VERDICTS.values()) == [False] and "differs from the native layer" in caplog.text
    monkeypatch.setattr(decode, "_decode_step", lambda *args: pytest.fail("the decode step served this call"))
    monkeypatch.setattr(decode, "_DECODE_STEP_VERDICTS", {})
    project, projected = model.in_proj_z, []
    zeroed = lambda c: lambda *args: (lambda out: (out[0] * 0, out[1]))(type(c).update_recurrent(c, *args))
    # Instance attributes the kernel would bypass; set through __dict__ so undoing one leaves nothing behind.
    overrides = [[(model, "in_proj_z", lambda x: projected.append(None) or project(x).astype(mx.float32))],
                 [(c, "update_recurrent", zeroed(c)) for c in (cache, stock)],
                 [(model, "_normalize_qk", lambda q, k: (q * 2, k))]]
    for call, env, override in ((dict(mask = mx.array([[True], [False]])), "1", []), ({}, "0", []),
                                *[({}, "1", o) for o in overrides]):
        with monkeypatch.context() as scoped:
            scoped.setenv("UNSLOTH_MLX_FUSED_GDN_DECODE", env)
            for target, name, value in override:
                scoped.setitem(vars(target), name, value)
            with decode.fused_decode_conv_silu(model):
                _equal(model(xs[1], cache = cache, **call),
                       native.Qwen3_5GatedDeltaNet.__call__(model, xs[1], cache = stock, **call))
                for x, y in zip(cache.state, stock.state):
                    _equal(x, y)
    assert len(projected) == 2  # a projection the kernel cannot take is not run again on the way back


def test_decode_step_reaches_the_update_behind_the_training_wrapper(monkeypatch):
    original = vlm_gated_delta.gated_delta_update
    wrapper = lambda *args, **kwargs: original(*args, **kwargs)
    for module in (vlm_gated_delta, native):
        monkeypatch.setattr(module, "gated_delta_update", wrapper)
    monkeypatch.setattr(vlm_gated_delta, "_unsloth_gated_delta_original", original, raising = False)
    assert decode._decode_step_contract(native.Qwen3_5GatedDeltaNet) is None
    monkeypatch.setattr(vlm_gated_delta, "_unsloth_gated_delta_patched", True, raising = False)
    assert decode._decode_step_contract(native.Qwen3_5GatedDeltaNet)[1:3] == (wrapper, original)


def _attention_block(gqa, rows, keys, dtype = mx.bfloat16, heads = 8):
    # Keys and values as a KVCache returns them: a strided slice of a longer buffer.
    mx.random.seed(gqa * 100 + rows)
    buffer = mx.random.normal((2, 1, heads // gqa, keys + 256, 512)).astype(dtype)
    queries = (mx.random.normal((1, rows, heads, 512)) * 0.05).astype(dtype).transpose(0, 2, 1, 3)
    return queries, buffer[0, ..., :keys, :] * 0.5, buffer[1, ..., :keys, :]


def _mlx_vector_launch_fits(simds):
    # Before M3, MLX's unrolled head-dim-512 vector kernel holds 448 threads per threadgroup.
    return decode._gpu_generation() >= 15 or 32 * simds <= 448


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("gqa", [4, 8])
@pytest.mark.parametrize("rows", [2, 3, 5, 8])
def test_verify_attention_matches_mlx_vector_kernel_and_decode_rows_bitwise(gqa, rows, dtype, monkeypatch):
    queries, keys, values = _attention_block(gqa, rows, 4500, dtype)
    if gqa == 4:   # decode stays unfused there, so the kernel only serves it when asked
        assert decode._verify_attention(queries, keys, values, None, 1.0, "causal", None) is None
    out = decode._verify_attention(queries, keys, values, None, 1.0, "causal", None, gqa == 4)
    _equal(out, decode._decode_attention(queries, keys, values, 1.0))
    if gqa == 8:   # unpaired heads: exactly what each decode step computes
        horizon = lambda i: 4500 - rows + i + 1
        _equal(out, mx.concatenate([mx.fast.scaled_dot_product_attention(
            queries[:, :, i : i + 1], keys[..., : horizon(i), :], values[..., : horizon(i), :], scale = 1.0)
            for i in range(rows)], axis = 2))
    step = decode._launch_simds(dtype) // gqa
    if _mlx_vector_launch_fits(gqa * min(step, rows)):
        with mx.config.scoped_update(MLX_SDPA_D512_MIN_KL = 0):   # MLX's own vector kernel over each launch's rows
            _equal(out, mx.concatenate([mx.fast.scaled_dot_product_attention(
                queries[:, :, i : i + step], keys[..., : 4500 - rows + min(i + step, rows), :],
                values[..., : 4500 - rows + min(i + step, rows), :], scale = 1.0, mask = "causal")
                for i in range(0, rows, step)], axis = 2))
    assert not mx.array_equal(out[:, :, :1], out[:, :, 1:2]).item()


def test_launches_before_m3_fit_their_threadgroup_limit(monkeypatch):
    monkeypatch.setattr(decode, "_gpu_generation", lambda: 13)
    launched, kernel = [], decode._vector_attention
    monkeypatch.setattr(decode, "_vector_attention", lambda *args: launched.append(args[0].shape[2]) or kernel(*args))
    queries, keys, values = _attention_block(8, 8, 4500)
    out = decode._verify_attention(queries, keys, values, None, 1.0, "causal", None)
    _equal(out, decode._decode_attention(queries, keys, values, 1.0))
    assert launched == [3, 3, 2]   # 32 lanes x 8 query heads x 3 rows = the 768 BF16 threads allowed
    launched.clear()
    queries, keys, values = _attention_block(8, 8, 4500, mx.float16)
    out = decode._verify_attention(queries, keys, values, None, 1.0, "causal", None)
    _equal(out, decode._decode_attention(queries, keys, values, 1.0))
    assert launched == [2, 2, 2, 2]


def _gemma4_attention(gqa):
    from mlx_vlm.models.gemma4 import language as gemma4
    from mlx_vlm.models.gemma4.config import TextConfig
    config = TextConfig(hidden_size = 64, num_hidden_layers = 2, num_attention_heads = 8, num_key_value_heads = 8 // gqa,
                        num_kv_shared_layers = 0, layer_types = ["sliding_attention", "full_attention"])
    layers = nn.Sequential(gemma4.Attention(config, 0), gemma4.Attention(config, 1))
    layers.set_dtype(mx.bfloat16)
    layers.eval()
    return gemma4, layers


def _filled(gemma4, keys, kv_heads):
    mx.random.seed(keys)
    cache = gemma4.KVCache()
    for _ in range(2):
        cache.update_and_fetch(*(mx.random.normal((1, kv_heads, keys // 2, 512)).astype(mx.bfloat16) for _ in range(2)))
    return cache


def _attend(gemma4, module, x, keys = 4096, mask = "causal", call = None):
    out = (call or module)(*([module] if call else []), x, mask = mask, cache = _filled(gemma4, keys, module.n_kv_heads))[0]
    mx.eval(out)
    return out


def test_verify_scope_serves_only_marked_global_blocks_and_restores(monkeypatch):
    gemma4, layers = _gemma4_attention(gqa = 8)
    sliding, full = layers.layers
    x = mx.random.normal((1, 3, 64)).astype(mx.bfloat16)   # one launch on every GPU, M1 included
    launched, kernel = [], decode._vector_attention
    monkeypatch.setattr(decode, "_vector_attention", lambda *args: launched.append(args[0].shape[2]) or kernel(*args))
    native = lambda *args: _attend(gemma4, full, *args, call = gemma4.Attention.__call__)
    with mx.config.scoped_update(MLX_SDPA_D512_MIN_KL = 0):   # the native call on MLX's vector kernel
        vector = native(x) if _mlx_vector_launch_fits(8 * 3) else None
    with decode.fused_verify_attention(layers):
        assert type(sliding) is gemma4.Attention and type(full) is not gemma4.Attention
        _equal(_attend(gemma4, full, x), native(x))
        with decode.verify_block_attention():
            served = _attend(gemma4, full, x)
            if vector is not None:
                _equal(served, vector)
            assert launched == [3]
            # A decode step, an unmasked block, and too few keys for MLX's two-pass kernel stay native.
            for args in [(x[:, :1],), (x, 4096, None), (x, 600)]:
                _equal(_attend(gemma4, full, *args), native(*args))
            full.train()
            _equal(_attend(gemma4, full, x), native(x))
            full.eval()
        assert launched == [3]
    assert type(full) is gemma4.Attention
    with pytest.raises(RuntimeError, match = "cancel"):
        with decode.fused_verify_attention(layers):
            with decode.fused_verify_attention(layers):
                pass
            assert type(full) is not gemma4.Attention   # the outer scope still holds it
            with decode.verify_block_attention():
                raise RuntimeError("cancel")
    assert type(full) is gemma4.Attention and not decode._VERIFY_STATE.attention


def test_four_query_heads_serve_only_under_their_models_fast_verify(monkeypatch):
    gemma4, layers = _gemma4_attention(gqa = 4)
    x = mx.random.normal((1, 3, 64)).astype(mx.bfloat16)
    launched, kernel = [], decode._vector_attention
    monkeypatch.setattr(decode, "_vector_attention", lambda *args: launched.append(args) or kernel(*args))
    for fast_verify in (False, True):
        launched.clear()
        decode._hold_fast_verify(layers, fast_verify)
        with decode.fused_verify_attention(layers), decode.verify_block_attention():
            _attend(gemma4, layers.layers[1], x)
        decode._release_fast_verify(layers)
        assert bool(launched) == fast_verify


def test_verify_scope_keeps_native_when_the_first_launch_differs_from_decode(monkeypatch, caplog):
    gemma4, layers = _gemma4_attention(gqa = 8)
    full = layers.layers[1]
    x = mx.random.normal((1, 3, 64)).astype(mx.bfloat16)
    monkeypatch.setattr(decode, "_VERIFY_ATTENTION_VERDICTS", {})
    monkeypatch.setattr(decode, "_decode_attention", lambda queries, *args: queries)
    expected = _attend(gemma4, full, x, call = gemma4.Attention.__call__)
    with decode.fused_verify_attention(layers), decode.verify_block_attention():
        _equal(_attend(gemma4, full, x), expected)
        monkeypatch.setattr(decode, "_vector_attention", lambda *args: pytest.fail("a refused shape launched again"))
        _equal(_attend(gemma4, full, x), expected)
    assert list(decode._VERIFY_ATTENTION_VERDICTS.values()) == [False] and "differs" in caplog.text


def test_a_launch_straddling_a_block_count_boundary_is_not_judged(monkeypatch):
    keys = next((n for n in (8194, 16386, 32770, 65538) if decode._vector_blocks(8, n - 3) != decode._vector_blocks(32, n)), None)
    if keys is None:
        pytest.skip("this GPU class interleaves keys alike on both sides of every boundary")
    for admitted in ({}, {(mx.bfloat16, 8, 4, decode._vector_blocks(32, keys)): True}):
        monkeypatch.setattr(decode, "_VERIFY_ATTENTION_VERDICTS", dict(admitted))
        monkeypatch.setattr(decode, "_vector_attention", lambda *args: pytest.fail("a straddling launch ran"))
        assert decode._verify_attention(*_attention_block(8, 4, keys), None, 1.0, "causal", None) is None
        assert decode._VERIFY_ATTENTION_VERDICTS == admitted


wide_decode_only = pytest.mark.skipif(mx.__version__ != "0.32.5", reason = "MLX 0.32.5 decode dispatch")


@wide_decode_only
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [1, 2])   # 16 simdgroups fit every GPU's F16 limit (576 threads before M3)
@pytest.mark.parametrize("reverse", [False, True])
def test_vector_attention_preserves_bits_when_feature_layouts_change(dtype, rows, reverse, monkeypatch):
    with mx.config.scoped_update(MLX_SDPA_D512_MIN_KL = 0):
        monkeypatch.setattr(decode, "_WIDE_ATTENTION_VERDICTS", {})
        arrays = _attention_block(8, rows, 4500, dtype)
        # Before M3, MLX's own launch for 2 rows exceeds its threadgroup limit, so the contiguous layout is the reference.
        reference = (mx.fast.scaled_dot_product_attention(*arrays, scale = 1.0, mask = "causal")
                     if _mlx_vector_launch_fits(8 * rows) else
                     decode._vector_attention(*arrays, 1.0, decode._vector_blocks(8 * rows, 4500)))
        strided = [mx.stack([x, mx.full(x.shape, -7, dtype)], axis = -1).reshape(
            *x.shape[:-1], 2 * x.shape[-1])[..., ::2] for x in arrays]
        layouts = [(False, False, False), (True, False, False), (False, True, False),
                   (False, False, True), (True, True, True), (False, False, False)]
        for layout in reversed(layouts) if reverse else layouts:
            inputs = [strided[i] if use_stride else arrays[i] for i, use_stride in enumerate(layout)]
            if rows == 1 and dtype == mx.bfloat16:
                out = decode._wide_head_decode_attention(*inputs, 1.0, "causal")
                assert out is not None and all(decode._WIDE_ATTENTION_VERDICTS.values())
            else:
                out = decode._vector_attention(*inputs, 1.0, decode._vector_blocks(8 * rows, 4500))
            _equal(out, reference)


@wide_decode_only
@pytest.mark.parametrize("heads,keys", [(8, 1024), (8, 1025), (16, 4224), (8, 8192), (16, 8193)])
def test_wide_decode_attention_is_native_bitwise_over_strided_caches(heads, keys, monkeypatch):
    monkeypatch.setattr(decode, "_WIDE_ATTENTION_VERDICTS", {})
    mx.random.seed(keys)
    q = mx.random.normal((1, heads, 1, 1024)).astype(mx.bfloat16)[..., ::2]
    k = mx.random.normal((1, heads // 8, keys + 256, 1024)).astype(mx.bfloat16)[:, :, :keys, ::2]
    v = mx.random.normal((1, heads // 8, keys + 128, 1536)).astype(mx.bfloat16)[:, :, :keys, ::3]
    for mask, scale in [(None, 512 ** -.5), ("causal", .125)]:
        out = decode._wide_head_decode_attention(q, k, v, scale, mask)
        if not decode._two_pass_keys(keys):   # below this GPU's two-pass threshold, MLX's single-pass kernel stays
            assert out is None
            continue
        assert out is not None
        _equal(out, mx.fast.scaled_dot_product_attention(q, k, v, scale = scale, mask = mask))
        _equal(out, decode._vector_attention(mx.contiguous(q), mx.contiguous(k), mx.contiguous(v),
                                            scale, decode._vector_blocks(8, keys)))


@wide_decode_only
@pytest.mark.parametrize("extra", [5, 100])
def test_vector_blocks_follow_a_scoped_mlx_setting(extra):
    arrays = _attention_block(8, 1, 4500)
    forced = decode._vector_blocks(8, 4500) + extra
    with mx.config.scoped_update(MLX_SDPA_D512_MIN_KL = 0, MLX_SDPA_BLOCKS = forced):
        blocks = decode._vector_blocks(8, 4500)
        assert blocks == (forced + 31) // 32 * 32
        _equal(decode._vector_attention(*arrays, 1.0, blocks),
               mx.fast.scaled_dot_product_attention(*arrays, scale = 1.0, mask = "causal"))


def test_wide_decode_attention_keeps_unsupported_calls_native(monkeypatch):
    q, k, v = _attention_block(8, 1, 4500)
    calls = [(q, k, v, mx.ones((1, 4500), mx.bool_)), (q, k, v, "invalid"),
             (mx.concatenate([q, q], axis = 2), k, v, None),
             (q.astype(mx.float16), k, v, None), (q[:, :4], k, v, None),
             (q, k[..., None], v[..., None], None),
             (q, k[:, :, :600], v[:, :, :600], None), (q, k, v[..., :256], None),
             (mx.concatenate([q, q]), mx.concatenate([k, k]), mx.concatenate([v, v]), None)]
    monkeypatch.setattr(decode, "_vector_attention", lambda *args: pytest.fail("unsupported attention launched"))
    for a, b, c, mask in calls:
        assert decode._wide_head_decode_attention(a, b, c, 1.0, mask) is None
    with mx.config.scoped_update(MLX_SDPA_D512_MIN_KL = 8192):
        assert decode._wide_head_decode_attention(q, k, v, 1.0, None) is None
    monkeypatch.setattr(mx, "__version__", "0.32.6")
    assert decode._wide_head_decode_attention(q, k, v, 1.0, None) is None


def test_the_wide_decode_route_accepts_each_installed_runtimes_attention():
    for path in decode._WIDE_ATTENTION_CONTRACT:
        base = pytest.importorskip(path)
        accepted = decode._WIDE_ATTENTION_CONTRACT[path]["scaled_dot_product_attention"]
        accepted = (accepted,) if isinstance(accepted, str) else accepted
        assert decode._ast_fingerprint(base.scaled_dot_product_attention) in accepted, path


@wide_decode_only
def test_wide_decode_attention_remembers_mismatch_and_defers_transformed_checks(monkeypatch):
    monkeypatch.setattr(decode, "_WIDE_ATTENTION_VERDICTS", {})
    q, k, v = _attention_block(8, 1, 4500)
    kernel = decode._vector_attention
    monkeypatch.setattr(decode, "_vector_attention", lambda *args: mx.ones_like(q))
    assert decode._wide_head_decode_attention(q, k, v, 1.0, None) is None
    monkeypatch.setattr(decode, "_vector_attention", lambda *args: pytest.fail("repeated a rejected kernel"))
    assert decode._wide_head_decode_attention(q, k, v, 1.0, None) is None
    assert list(decode._WIDE_ATTENTION_VERDICTS.values()) == [False]
    monkeypatch.setattr(decode, "_vector_attention", kernel)
    wide = _attention_block(8, 1, 4500, heads = 16)
    assert decode._wide_head_decode_attention(*wide, 1.0, None) is not None
    assert sorted(decode._WIDE_ATTENTION_VERDICTS.values()) == [False, True]
    monkeypatch.setattr(decode, "_WIDE_ATTENTION_VERDICTS", {})
    monkeypatch.setattr(decode, "_vector_attention", kernel)
    native = mx.fast.scaled_dot_product_attention
    with monkeypatch.context() as patch:
        patch.setattr(mx.fast, "scaled_dot_product_attention", lambda *a, **kw: (_ for _ in ()).throw(
            ValueError("cannot evaluate while tracing")))
        assert decode._wide_head_decode_attention(q, k, v, 1.0, None) is None
    assert decode._WIDE_ATTENTION_VERDICTS == {}
    _equal(decode._wide_head_decode_attention(q, k, v, 1.0, None), native(q, k, v, scale = 1.0))
    monkeypatch.setattr(decode, "_WIDE_ATTENTION_VERDICTS", {})
    def attend(q, k, v):
        out = decode._wide_head_decode_attention(q, k, v, 1.0, None)
        return native(q, k, v, scale = 1.0) if out is None else out
    _equal(mx.compile(attend)(q, k, v), native(q, k, v, scale = 1.0))
    _equal(attend(q, k, v), native(q, k, v, scale = 1.0))


@wide_decode_only
def test_wide_decode_scope_is_generic_live_and_reversible(monkeypatch):
    from mlx_lm.models import base as lm_base
    from mlx_vlm.models import base as vlm_base
    q, k, v = _attention_block(8, 1, 4500)
    layers, namespaces = [], []
    for helper in (lm_base.scaled_dot_product_attention, vlm_base.scaled_dot_product_attention):
        namespace = {"scaled_dot_product_attention": helper, "factor": 1}
        exec("def attend(self, q, k, v, cache=None, **kwargs):\n"
             "    return factor * scaled_dot_product_attention(q, k, v, cache, scale=1.0, mask=None, **kwargs)", namespace)
        layer = type("AttentionClient", (nn.Module,), {"__call__": namespace["attend"]})()
        layer.head_dim = 512
        layer.eval()
        layers.append(layer)
        namespaces.append(namespace)
    root = nn.Sequential(*layers)
    original = [type(layer) for layer in layers]
    with decode.fused_decode_attention(SimpleNamespace(named_modules = lambda: [("plain", object()), ("other", SimpleNamespace())])):
        pass
    for index in (0, 1):
        with monkeypatch.context() as patch:
            package = (lm_base, vlm_base)[index]
            patch.setattr(package, "scaled_dot_product_attention", lambda *a, **kw: q)
            with decode.fused_decode_attention(root):
                assert type(layers[index]) is original[index]
                assert type(layers[1 - index]) is not original[1 - index]
        with monkeypatch.context() as patch:
            patch.setitem(namespaces[index], "scaled_dot_product_attention", lambda *a, **kw: q)
            with decode.fused_decode_attention(root):
                assert type(layers[index]) is original[index]
                _equal(layers[index](q, k, v), q)
    launched, kernel = [], decode._vector_attention
    monkeypatch.setattr(decode, "_vector_attention", lambda *a: launched.append(None) or kernel(*a))
    with pytest.raises(RuntimeError, match = "cancel"):
        with decode.fused_decode_attention(root):
            patched = [type(layer) for layer in layers]
            assert all(a is not b for a, b in zip(original, patched))
            with decode.fused_decode_attention(root):
                assert [type(layer) for layer in layers] == patched
            for index in (1, 0):
                layer, namespace = layers[index], namespaces[index]
                for factor in (.25, 2):
                    namespace["factor"] = factor
                    _equal(layer(q, k, v), original[index].__call__(layer, q, k, v))
                assert len(launched) == (2 if index == 1 else 4)
                layer.train()
                _equal(layer(q, k, v), original[index].__call__(layer, q, k, v))
                layer.eval()
                _equal(layer(q, k, v, cache = object()), original[index].__call__(layer, q, k, v, cache = object()))
                _equal(layer(q, k, v, sinks = mx.zeros((8,), mx.bfloat16)),
                       original[index].__call__(layer, q, k, v, sinks = mx.zeros((8,), mx.bfloat16)))
                assert len(launched) == (2 if index == 1 else 4)
            for index in (0, 1):
                with monkeypatch.context() as patch:
                    patch.setitem(namespaces[index], "scaled_dot_product_attention", lambda *a, **kw: q * 3)
                    _equal(layers[index](q, k, v), q * 3 * namespaces[index]["factor"])
            assert len(launched) == 4
            raise RuntimeError("cancel")
    assert [type(layer) for layer in layers] == original
    root._unsloth_mlx_distributed_parallel_mode = "tensor"
    with decode.fused_decode_attention(root):
        assert [type(layer) for layer in layers] == original


@wide_decode_only
def test_wide_decode_scope_composes_with_speculative_attention(monkeypatch):
    gemma4, layers = _gemma4_attention(8)
    full = layers.layers[1]
    x = mx.random.normal((1, 3, 64)).astype(mx.bfloat16)
    with decode.fused_verify_attention(layers), decode.fused_decode_attention(layers):
        with decode.verify_block_attention():
            launched, kernel = [], decode._vector_attention
            monkeypatch.setattr(decode, "_vector_attention", lambda *a: launched.append(a[0].shape[2]) or kernel(*a))
            _attend(gemma4, full, x)
            assert launched == [3]
        launched.clear()
        _equal(_attend(gemma4, full, x[:, :1], mask = None),
               _attend(gemma4, full, x[:, :1], mask = None, call = gemma4.Attention.__call__))
        assert launched == [1]
    assert type(full) is gemma4.Attention


try:
    from mlx_vlm.models.qwen4_exp import language as qwen4
    from mlx_vlm.models.qwen4_exp.config import TextConfig as Qwen4TextConfig
except ImportError:  # mlx-vlm before qwen4_exp
    qwen4 = None
from unsloth_zoo.mlx import attention as mlx_attention, nax


def _qsa_layer():
    if qwen4 is None:
        pytest.skip("mlx-vlm without qwen4_exp")
    config = Qwen4TextConfig(
        model_type = "qwen4_exp_text", hidden_size = 64, num_hidden_layers = 4, num_attention_heads = 4,
        linear_num_value_heads = 2, linear_num_key_heads = 2, linear_key_head_dim = 16, linear_value_head_dim = 16,
        linear_conv_kernel_dim = 4, num_experts = 4, num_experts_per_tok = 2, shared_expert_intermediate_size = 16,
        moe_intermediate_size = 16, rms_norm_eps = 1e-6, vocab_size = 128, num_key_value_heads = 2,
        max_position_embeddings = 4096, hc_count = 2, hc_lowrank = 8, head_dim = 32, indexer_head_dim = 32,
        indexer_budget = 32, ngram_vocab_size_base = 100,
    )
    mx.random.seed(0)
    attention = qwen4.Qwen4ExpAttention(config)
    attention.set_dtype(mx.bfloat16)
    attention.eval()
    attention.freeze()
    return attention


def _qsa_run(attention):
    # Dense while the prefix fits the eight-block budget, then sparse prefill chunks and decode.
    cache, outs = qwen4.QSAKVCache(), []
    mx.random.seed(1)
    for n in (20, 30, 41, 1, 1, 1, 2):
        out = attention(mx.random.normal((1, n, 64)).astype(mx.bfloat16), cache = cache)
        mx.eval(out, cache.state)
        outs.append(out)
    return outs


@pytest.mark.parametrize("refusal", ["training", "binding"])
def test_qsa_scope_preserves_attention_and_restores(monkeypatch, refusal):
    attention, native = _qsa_layer(), qwen4.Qwen4ExpQSAIndexer.select_from_projected
    expected, select, calls = _qsa_run(attention), mlx_attention.select_blocks, []
    monkeypatch.setattr(decode, "_QSA_VERDICTS", {})
    partitions, partition = [], mx.argpartition
    monkeypatch.setattr(mx, "argpartition", lambda *args, **kwargs: partitions.append(args[0].shape[1]) or partition(*args, **kwargs))
    monkeypatch.setattr(mlx_attention, "select_blocks", lambda *args: calls.append(args[0].shape[2]) or select(*args))
    with pytest.raises(RuntimeError, match = "cancel"):
        with decode.fused_qsa_attention(attention):
            route = qwen4.Qwen4ExpQSAIndexer.select_from_projected
            with decode.fused_qsa_attention(attention):
                assert qwen4.Qwen4ExpQSAIndexer.select_from_projected is route is not native
            for actual, out in zip(_qsa_run(attention), expected):
                _equal(actual, out)
            assert calls == [30, 41, 1, 1, 1, 2] and all(decode._QSA_VERDICTS.values())
            assert partitions == [30, 1]
            if refusal == "training":
                attention.indexer.train()
            else:
                monkeypatch.setitem(native.__globals__, "_qwen3_5_left_padding_info", lambda cache, helper = native.__globals__["_qwen3_5_left_padding_info"]: helper(cache))
            partitions[:], calls[:] = [], []
            for actual, out in zip(_qsa_run(attention), expected):
                _equal(actual, out)
            assert partitions == [20, 30, 41, 1, 1, 1, 2] and calls == []
            raise RuntimeError("cancel")
    assert qwen4.Qwen4ExpQSAIndexer.select_from_projected is native


def test_qsa_scope_keeps_native_picks_when_the_kernel_disagrees(monkeypatch, caplog):
    attention = _qsa_layer()
    expected, select = _qsa_run(attention), mlx_attention.select_blocks
    monkeypatch.setattr(decode, "_QSA_VERDICTS", {})
    monkeypatch.setattr(mlx_attention, "select_blocks", lambda *args: mx.maximum(select(*args) - 1, -1))
    with caplog.at_level("WARNING"), decode.fused_qsa_attention(attention):
        for actual, out in zip(_qsa_run(attention), expected):
            _equal(actual, out)
    assert decode._QSA_VERDICTS and not any(decode._QSA_VERDICTS.values())
    assert caplog.text.count("picked other blocks than argpartition") == len(decode._QSA_VERDICTS)


@pytest.mark.parametrize("where", ["check", "synchronize"])
def test_qsa_selection_check_raises_a_failed_command_buffer(where, monkeypatch):
    attention, failed = _qsa_layer(), RuntimeError("[METAL] Command buffer execution failed: Internal Error")
    monkeypatch.setattr(decode, "_QSA_VERDICTS", {})

    def fail(*_, **__):
        raise failed

    if where == "check":
        monkeypatch.setattr(mx, "array_equal", fail)
    else:
        monkeypatch.setattr(mx, "array_equal", lambda *_, **__: mx.array(False))
        monkeypatch.setattr(mx, "synchronize", fail)
    with decode.fused_qsa_attention(attention), pytest.raises(RuntimeError) as raised:
        _qsa_run(attention)
    assert raised.value is failed and not decode._QSA_VERDICTS


@pytest.mark.parametrize("reason", ["switch", "body", "training", "distributed", "model"])
def test_qsa_scope_steps_aside(reason, monkeypatch, caplog):
    attention, native = _qsa_layer(), qwen4.Qwen4ExpQSAIndexer.select_from_projected
    if reason == "switch":
        monkeypatch.setenv("UNSLOTH_MLX_QSA_SELECT", "0")
    elif reason == "body":
        monkeypatch.setattr(qwen4.Qwen4ExpQSAIndexer, "select_from_projected", lambda *args: native(*args))
        native = qwen4.Qwen4ExpQSAIndexer.select_from_projected
    elif reason == "training":
        attention.train()
    elif reason == "distributed":
        attention._unsloth_mlx_distributed_parallel_mode = "tensor"
    else:
        attention = attention.q_proj
    with caplog.at_level("WARNING"), decode.fused_qsa_attention(attention):
        assert qwen4.Qwen4ExpQSAIndexer.select_from_projected is native
    assert ("differs from the version" in caplog.text) == (reason == "body")


def test_qsa_route_skips_an_indexer_in_training(monkeypatch):
    attention, calls = _qsa_layer(), []
    monkeypatch.setattr(mlx_attention, "select_blocks", lambda *args: calls.append(args) or None)
    with decode.fused_qsa_attention(attention):
        attention.indexer.train()
        _qsa_run(attention)
    assert calls == []


def test_qsa_route_skips_a_zero_block_budget(monkeypatch):
    attention, calls = _qsa_layer(), []
    attention.indexer.block_topk = 0
    expected = _qsa_run(attention)
    monkeypatch.setattr(mlx_attention, "select_blocks", lambda *args: calls.append(args) or None)
    with decode.fused_qsa_attention(attention):
        for actual, out in zip(_qsa_run(attention), expected):
            _equal(actual, out)
    assert calls == []


def test_qsa_scope_leaves_a_binding_it_no_longer_owns(monkeypatch):
    attention, foreign = _qsa_layer(), lambda *args: None
    native = qwen4.Qwen4ExpQSAIndexer.select_from_projected
    # Recorded first so teardown restores the native method, not the route open below.
    monkeypatch.setattr(qwen4.Qwen4ExpQSAIndexer, "select_from_projected", native)
    with decode.fused_qsa_attention(attention):
        monkeypatch.setattr(qwen4.Qwen4ExpQSAIndexer, "select_from_projected", foreign)
    assert qwen4.Qwen4ExpQSAIndexer.select_from_projected is foreign
    monkeypatch.setattr(qwen4.Qwen4ExpQSAIndexer, "select_from_projected", native)
    with decode.fused_qsa_attention(attention):
        assert qwen4.Qwen4ExpQSAIndexer.select_from_projected is not native
    assert qwen4.Qwen4ExpQSAIndexer.select_from_projected is native


def _qsa_prefill_scope(monkeypatch, calls):
    from mlx_vlm.models.qwen4_exp import qsa_kernel
    monkeypatch.delenv("UNSLOTH_MLX_FAST_QSA", raising = False)
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *args: True)
    monkeypatch.setattr(mlx_attention, "fast_prefill_supported", lambda queries, *args: queries.shape[2] >= 20)
    monkeypatch.setattr(mlx_attention, "fast_prefill_attention", lambda q, k, v, blocks, ends, scale, block_size = 4: calls.append(
        q.shape[2]) or qsa_kernel.qsa_sparse_attention(q, k, v, blocks, ends, scale = scale, block_size = block_size))


def test_qsa_prefill_route_takes_indexed_prefill_and_restores(monkeypatch):
    attention, native, calls = _qsa_layer(), qwen4.dispatch_qsa_attention, []
    expected = _qsa_run(attention)
    _qsa_prefill_scope(monkeypatch, calls)
    q, kv = mx.zeros((1, 4, 20, 32), mx.bfloat16), mx.zeros((1, 2, 20, 32), mx.bfloat16)
    picks, ends = mx.zeros((1, 20, 8), mx.int32), mx.arange(1, 21, dtype = mx.int32)[None]
    with decode.inference_scopes(attention):
        assert qwen4.dispatch_qsa_attention is not native
        for actual, out in zip(_qsa_run(attention), expected):
            _equal(actual, out)
        qwen4.dispatch_qsa_attention(q, kv, kv, picks, ends, cache = None, scale = 1.0, block_size = 4, causal = False,
                                     mask = None, mask_factory = lambda: mx.ones((20, 20), mx.bool_))
    assert calls == [20, 30, 41] and qwen4.dispatch_qsa_attention is native


def test_qsa_prefill_route_takes_the_simdgroup_kernel_without_tensor_units(monkeypatch):
    from mlx_vlm.models.qwen4_exp import qsa_kernel
    attention, calls, probe = _qsa_layer(), [], nax.kernel_probe_passed
    _qsa_prefill_scope(monkeypatch, [])
    monkeypatch.setattr(nax, "kernel_probe_passed", probe)
    monkeypatch.setattr(nax, "nax_available", lambda: False)
    monkeypatch.setattr(nax, "_PROBES", {})
    monkeypatch.setattr(nax, "_stored_probes", lambda: {})
    monkeypatch.setattr(nax, "_store_probe", lambda *args: None)
    monkeypatch.setattr(nax, "_run_probe", lambda module, function: "")
    monkeypatch.setattr(mlx_attention, "simd_prefill_supported", lambda queries, *args: queries.shape[2] >= 20)
    monkeypatch.setattr(mlx_attention, "simd_prefill_attention", lambda q, k, v, blocks, ends, scale, block_size = 4: calls.append(
        q.shape[2]) or qsa_kernel.qsa_sparse_attention(q, k, v, blocks, ends, scale = scale, block_size = block_size))
    expected = _qsa_run(attention)
    with decode.inference_scopes(attention):
        for actual, out in zip(_qsa_run(attention), expected):
            _equal(actual, out)
    assert calls == [20, 30, 41]


def test_qsa_prefill_route_takes_the_simdgroup_kernel_for_a_layout_the_tensor_units_skip(monkeypatch):
    from mlx_vlm.models.qwen4_exp import qsa_kernel
    attention, fast, simd = _qsa_layer(), [], []
    _qsa_prefill_scope(monkeypatch, fast)
    monkeypatch.setattr(mlx_attention, "fast_prefill_supported", lambda queries, *args: queries.shape[2] >= 35)
    monkeypatch.setattr(mlx_attention, "simd_prefill_supported", lambda queries, *args: queries.shape[2] >= 25)
    monkeypatch.setattr(mlx_attention, "simd_prefill_attention", lambda q, k, v, blocks, ends, scale, block_size = 4: simd.append(
        q.shape[2]) or qsa_kernel.qsa_sparse_attention(q, k, v, blocks, ends, scale = scale, block_size = block_size))
    expected = _qsa_run(attention)
    with decode.inference_scopes(attention):
        for actual, out in zip(_qsa_run(attention), expected):
            _equal(actual, out)
    assert fast == [41] and simd == [30]  # the 20-row call is covered by neither and stays native
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda key, *args: key != mlx_attention.SIMD_PREFILL_PROBE_KEY)
    with decode.inference_scopes(attention):
        _qsa_run(attention)
    assert fast == [41, 41] and simd == [30]


def test_qsa_prefill_route_keeps_working_after_training(monkeypatch):
    from unsloth_zoo.mlx import utils
    attention, calls = _qsa_layer(), []
    native = getattr(qwen4.dispatch_qsa_attention, "_unsloth_sparse_attention_original", qwen4.dispatch_qsa_attention)
    # What the trainer leaves bound for the rest of the process.
    trained = mlx_attention._training_wrapper(native, mlx_attention._qsa_attention_training_over)
    monkeypatch.setattr(qwen4, "dispatch_qsa_attention", trained)
    _qsa_prefill_scope(monkeypatch, calls)
    expected = _qsa_run(attention)
    with decode.inference_scopes(attention):
        for actual, out in zip(_qsa_run(attention), expected):
            _equal(actual, out)
        assert calls == [20, 30, 41]
        token = utils._MLX_TRAINING_ACTIVE_DEPTH.set(1)
        try:
            _qsa_run(attention)
        finally:
            utils._MLX_TRAINING_ACTIVE_DEPTH.reset(token)
    assert calls == [20, 30, 41] and qwen4.dispatch_qsa_attention is trained


@pytest.mark.parametrize("reason", ["switch", "probe", "body", "wrapped"])
def test_qsa_prefill_route_steps_aside(reason, monkeypatch):
    attention, calls = _qsa_layer(), []
    _qsa_prefill_scope(monkeypatch, calls)
    if reason == "wrapped":  # around the training wrapper, which functools.wraps copies the marker from
        native = getattr(qwen4.dispatch_qsa_attention, "_unsloth_sparse_attention_original", qwen4.dispatch_qsa_attention)
        trained = mlx_attention._training_wrapper(native, mlx_attention._qsa_attention_training_over)
        monkeypatch.setattr(qwen4, "dispatch_qsa_attention", functools.wraps(trained)(lambda *args, **kwargs: None))
    elif reason == "switch":
        monkeypatch.setenv("UNSLOTH_MLX_FAST_QSA", "0")
    elif reason == "probe":
        monkeypatch.setattr(nax, "kernel_probe_passed", lambda *args: False)
    else:
        monkeypatch.setattr(qwen4, "dispatch_qsa_attention", lambda *args, **kwargs: None)
    native = qwen4.dispatch_qsa_attention
    with decode.inference_scopes(attention):
        assert qwen4.dispatch_qsa_attention is native


@pytest.mark.skipif(qwen4 is None, reason = "mlx-vlm without qwen4_exp")
@pytest.mark.parametrize("dtype, stride, rows, block_size",
                         [(mx.bfloat16, 1, 1, 4), (mx.bfloat16, 2, 3, 4), (mx.float16, -2, 4, 4), (mx.bfloat16, -1, 8, 4),
                          (mx.bfloat16, 2, 2, 64)])   # a tail longer than the kernel's 32 SIMD groups
def test_qsa_decode_reads_strided_cache_rows_and_features_bitwise(dtype, stride, rows, block_size, monkeypatch):
    from mlx_vlm.models.qwen4_exp import qsa_kernel
    queries = mx.random.normal((2, 4, rows, 64)).astype(dtype)
    n = 103 * (abs(stride) if block_size == 64 else 1)
    keys, values = [mx.random.normal((2, 2, n, 64 * abs(stride))).astype(dtype)[:, :, ::stride, ::stride] for _ in range(2)]
    blocks, ends = mx.array([[[0, 2, 5]], [[1, 3, 7]]], mx.int32) + mx.arange(rows)[None, :, None], mx.array([[39], [45]], mx.int32) + mx.arange(rows)[None]
    if block_size == 64:
        blocks, ends = mx.zeros((2, rows, 1), mx.int32), mx.array([[97], [100]], mx.int32) + mx.arange(rows)[None]
        assert keys.shape[2] - 1 >= int(ends.max()) and int(ends.min()) - 64 > 32
    args, kwargs = (queries, keys, values, blocks, ends), dict(scale = 0.125, block_size = block_size, allow_sparse_decode = True)
    native, calls, kernel = qsa_kernel.qsa_sparse_attention, [], decode._qsa_decode_kernel(qsa_kernel._QSA_SPARSE_ATTENTION_SOURCE)
    monkeypatch.setattr(decode, "_qsa_decode_kernel", lambda source: lambda **kw: calls.append(kw) or kernel(**kw))
    monkeypatch.setattr(decode, "_QWEN4_PREFILL_VERDICTS", {})
    with decode.fused_qsa_attention(_qsa_layer()):
        _equal(qsa_kernel.qsa_sparse_attention(*args, **kwargs), native(*args, **kwargs))
        assert calls[-1]["inputs"][1] is keys and calls[-1]["inputs"][2] is values
        short = queries, keys[:, :, :-1], values[:, :, :-1], blocks, ends
        _equal(qsa_kernel.qsa_sparse_attention(*short, **kwargs), native(*short, **kwargs))
    assert qsa_kernel.qsa_sparse_attention is native and len(calls) == 2
    assert list(decode._QWEN4_PREFILL_VERDICTS.values()) == [True]


@pytest.mark.skipif(qwen4 is None, reason = "mlx-vlm without qwen4_exp")
def test_qsa_decode_stride_route_leaves_blocks_past_eight_rows_native(monkeypatch):
    from mlx_vlm.models.qwen4_exp import qsa_kernel
    queries, keys, values = (mx.random.normal((1, 4, n, 64)).astype(mx.bfloat16) for n in (9, 103, 103))
    blocks, ends = mx.array([[[0, 2, 5]]], mx.int32) + mx.arange(9)[None, :, None], mx.array([[39]], mx.int32) + mx.arange(9)[None]
    calls = []
    monkeypatch.setattr(decode, "_qsa_decode_kernel", lambda source: lambda **kw: calls.append(kw))
    with decode.fused_qsa_attention(_qsa_layer()):
        qsa_kernel.qsa_sparse_attention(queries, keys[:, :2], values[:, :2], blocks, ends, scale = 0.125, block_size = 4,
                                        allow_sparse_decode = True)
    assert calls == []


@pytest.mark.skipif(qwen4 is None, reason = "mlx-vlm without qwen4_exp")
@pytest.mark.parametrize("reason", ["switch", "source", "runtime"])
def test_qsa_decode_stride_route_keeps_native_when_unsupported(reason, monkeypatch):
    from mlx_vlm.models.qwen4_exp import qsa_kernel
    native = qsa_kernel.qsa_sparse_attention
    monkeypatch.setenv("UNSLOTH_MLX_QSA_DECODE", "0" if reason == "switch" else "1")
    monkeypatch.setattr(qsa_kernel, "_QSA_SPARSE_ATTENTION_SOURCE", qsa_kernel._QSA_SPARSE_ATTENTION_SOURCE + ("\n" if reason == "source" else ""))
    monkeypatch.setattr(mx, "__version__", "0.32.3" if reason == "runtime" else mx.__version__)
    monkeypatch.setattr(decode, "_qsa_decode_kernel", decode._qsa_decode_kernel.__wrapped__)
    assert reason != "runtime" or decode._qwen4_ordered_down_kernel.__wrapped__() is None
    with decode.fused_qsa_attention(_qsa_layer()):
        assert qsa_kernel.qsa_sparse_attention is native


def _qsa_attention():
    if qwen4 is None:
        pytest.skip("mlx-vlm without qwen4_exp")
    mx.random.seed(5)
    attention = qwen4.Qwen4ExpAttention(Qwen4TextConfig(
        model_type = "qwen4_exp", hidden_size = 64, num_hidden_layers = 4, num_attention_heads = 2, num_key_value_heads = 1,
        linear_num_value_heads = 1, linear_num_key_heads = 1, linear_key_head_dim = 16, linear_value_head_dim = 16,
        linear_conv_kernel_dim = 4, num_experts = 2, num_experts_per_tok = 1, shared_expert_intermediate_size = 16,
        moe_intermediate_size = 16, rms_norm_eps = 1e-6, vocab_size = 64, max_position_embeddings = 4096, head_dim = 64,
        indexer_n_heads = 2, indexer_head_dim = 32, indexer_budget = 16, rope_parameters = {
            "type": "default", "mrope_section": [3, 3, 2], "rope_theta": 10000, "partial_rotary_factor": 0.25}))
    attention.set_dtype(mx.bfloat16)
    attention.eval()
    return attention


def _speculative_rounds(attention, cache):
    # Rejections on and off a pooled-block boundary, plus full acceptance; each round brings new rows.
    x = mx.random.normal((1, 81, 64), key = mx.random.key(9)).astype(mx.bfloat16)
    steps = [attention(x[:, :61], cache = cache), cache.index_block_keys]
    for start, reject in zip(range(61, 81, 4), (3, 1, 0, 2, 3)):
        steps += [attention(x[:, start:start + 4], cache = cache), cache.index_block_keys]
        cache.trim(reject)
        steps.append(cache.index_block_keys)
    return steps


@pytest.mark.parametrize("cache, args", [("QSAKVCache", {}), ("QSAQuantizedKVCache", {"group_size": 32, "bits": 8}),
                                         ("BatchQSAKVCache", {"left_padding": [0]})])
@pytest.mark.parametrize("scopes", [("exact_qsa_trim",), ("fused_qsa_attention", "exact_qsa_trim"),
                                    ("exact_qsa_trim", "fused_qsa_attention")])
def test_qsa_trim_keeps_the_blocks_a_repool_rebuilds_bitwise(cache, args, scopes):
    attention, select = _qsa_attention(), qwen4.Qwen4ExpQSAIndexer.select_from_projected
    stock = _speculative_rounds(attention, getattr(qwen4, cache)(**args))
    with contextlib.ExitStack() as stack:
        for scope in scopes:
            stack.enter_context(getattr(decode, scope)(attention))
        assert (qwen4.Qwen4ExpQSAIndexer.select_from_projected is select) == (len(scopes) == 1)
        kept = _speculative_rounds(attention, getattr(qwen4, cache)(**args))
    # With the select route, a trim back to the pre-verify count keeps those blocks, not a slice of the verify's.
    assert (kept[4] is kept[1]) == (len(scopes) > 1)
    for index, (a, b) in enumerate(zip(stock, kept)):
        if index % 3 == 1 and index > 1:  # just after a trim: stock drops every block, the scope keeps a prefix
            assert a is None and b.shape[2] == (15, 16, 17, 17, 18)[index // 3 - 1]  # every complete block kept
        else:
            _equal(a, b)


def _deferred_qsa_lm(seed, hidden_size = 512):
    mx.random.seed(seed)
    cfg = Qwen4TextConfig(
        model_type = "qwen4_exp", hidden_size = hidden_size, num_hidden_layers = 1, num_attention_heads = 2, num_key_value_heads = 1,
        linear_num_value_heads = 1, linear_num_key_heads = 1, linear_key_head_dim = 16, linear_value_head_dim = 16,
        linear_conv_kernel_dim = 4, num_experts = 2, num_experts_per_tok = 1, shared_expert_intermediate_size = 16,
        moe_intermediate_size = 16, rms_norm_eps = 1e-6, vocab_size = 64, max_position_embeddings = 4096, head_dim = 64,
        full_attention_interval = 1, indexer_n_heads = 2, indexer_head_dim = 32, indexer_budget = 16, rope_parameters = {
            "type": "default", "mrope_section": [3, 3, 2], "rope_theta": 10000, "partial_rotary_factor": 0.25})
    lm = qwen4.LanguageModel(cfg)
    lm.set_dtype(mx.bfloat16)
    attn = lm.model.layers[0].self_attn
    attn.indexer.index_qk_proj = nn.QuantizedLinear.from_linear(attn.indexer.index_qk_proj, group_size = 32, bits = 4)
    lm.eval()
    return lm, attn


@pytest.mark.parametrize("cache_cls, args, batch", [("QSAKVCache", {}, 1), ("BatchQSAKVCache", {"left_padding": [0, 0]}, 2)])
def test_deferred_qsa_indexer_matches_stock_bitwise_across_flush_and_boundary(monkeypatch, cache_cls, args, batch):
    lm, attention = _deferred_qsa_lm(19)
    monkeypatch.setattr(cls := getattr(qwen4, cache_cls), "update_indexer", lambda *a, u = cls.update_indexer, d = (devices := []): d.append(mx.default_device()) or u(*a))
    indexer, forward = attention.indexer, qwen4._QWEN4_BATCH_INVARIANT_FORWARD
    steps = indexer.compress_ratio * (indexer.block_topk + 1) + 2
    xs = [mx.random.normal((batch, 1, 512)).astype(mx.bfloat16) for _ in range(steps)]
    pos_list = [mx.arange(batch, dtype = mx.int64)[:, None] * 100 + i if i == 0
                else (mx.arange(4, dtype = mx.int64)[:, None, None] * 1000 + mx.arange(batch, dtype = mx.int64)[None, :, None] * 100 + i)
                for i in range(steps)]
    stock_cache, fast_cache = getattr(qwen4, cache_cls)(**args), getattr(qwen4, cache_cls)(**args)
    stock_outs = [forward._qsa_attention(attention, x, stock_cache, pos, None) for x, pos in zip(xs, pos_list)]
    monkeypatch.setattr(decode._VERIFY_STATE, "serving", True, raising = False)
    with decode.exact_batch_invariant_decode(lm):
        fast_outs = [forward._qsa_attention(attention, x, fast_cache, pos, None) for x, pos in zip(xs[:3], pos_list[:3])]
        with mx.stream(mx.cpu): assert "_unsloth_qsa_pending" in fast_cache.__dict__ and fast_cache.index_position_ids is not None and all(d == mx.gpu for d in devices)
        assert "_unsloth_qsa_pending" not in fast_cache.__dict__ and type(fast_cache) is getattr(qwen4, cache_cls)
        fast_outs += [forward._qsa_attention(attention, x, fast_cache, pos, None) for x, pos in zip(xs[3:], pos_list[3:])]
    for a, b in zip(stock_outs + [stock_cache.index_keys, stock_cache.index_position_ids], fast_outs + [fast_cache.index_keys, fast_cache.index_position_ids]):
        _equal(a, b)
    g0 = mx.default_stream(mx.gpu)
    with decode.exact_batch_invariant_decode(lm):  # each stream's steps flush on that stream, leaving the reader's defaults alone
        with mx.stream(mx.new_stream(mx.gpu)): devices.clear(); forward._qsa_attention(attention, xs[0], c := getattr(qwen4, cache_cls)(**args), pos_list[0], None)
        with mx.stream(mx.cpu):
            assert forward._qsa_attention(attention, xs[1], c, pos_list[1], None) is not None and devices == [mx.gpu] and mx.default_stream(mx.gpu) == g0
            assert c.index_keys is not None and devices == [mx.gpu, mx.cpu]


def test_deferred_qsa_flushes_before_prepare_and_keeps_the_cache_layout(monkeypatch):
    from unsloth_zoo.mlx.generate import _cache_layout
    lm, attention, cache, fwd = *_deferred_qsa_lm(23), qwen4.BatchQSAKVCache([0]), qwen4._QWEN4_BATCH_INVARIANT_FORWARD
    monkeypatch.setattr(decode._VERIFY_STATE, "serving", True, raising = False)
    with decode.exact_batch_invariant_decode(lm):
        fwd._qsa_attention(attention, mx.random.normal((1, 1, 512)).astype(mx.bfloat16), cache, None, None)
        assert "_unsloth_qsa_pending" in cache.__dict__ and _cache_layout([cache]) == _cache_layout([qwen4.BatchQSAKVCache([0])])
        cache.prepare(lengths = [1])
        assert "_unsloth_qsa_pending" not in cache.__dict__
        lm.set_dtype(mx.float32)
        c32_s, c32_f, x32 = qwen4.BatchQSAKVCache([0, 0]), qwen4.BatchQSAKVCache([0, 0]), mx.random.normal((2, 1, 512)).astype(mx.float32)
        fwd._qsa_attention(attention, x32, c32_f, None, None)
        assert "_unsloth_qsa_pending" not in c32_f.__dict__
        monkeypatch.setenv("UNSLOTH_MLX_DEFERRED_QSA_INDEXER", "0")
        fwd._qsa_attention(attention, x32, c32_s, None, None)
    _equal(c32_f.index_keys, c32_s.index_keys)
    lm64, attn64, c64 = *_deferred_qsa_lm(29, hidden_size = 64), qwen4.BatchQSAKVCache([0, 0])
    monkeypatch.delenv("UNSLOTH_MLX_DEFERRED_QSA_INDEXER", raising = False)
    with decode.exact_batch_invariant_decode(lm64):
        fwd._qsa_attention(attn64, mx.random.normal((2, 1, 64)).astype(mx.bfloat16), c64, None, None)
        assert "_unsloth_qsa_pending" not in c64.__dict__
    lm.set_dtype(mx.bfloat16)
    monkeypatch.setattr(nn.QuantizedLinear, "__call__", lambda self, x, stock = nn.QuantizedLinear.__call__: stock(self, x))
    with decode.exact_batch_invariant_decode(lm):  # a rebound QuantizedLinear call keeps the projection eager
        fwd._qsa_attention(attention, mx.random.normal((1, 1, 512)).astype(mx.bfloat16), c := qwen4.BatchQSAKVCache([0]), None, None)
        assert "_unsloth_qsa_pending" not in c.__dict__


def test_qsa_trim_scope_leaves_other_models_drifted_bodies_and_foreign_bindings(monkeypatch):
    attention, stock = _qsa_attention(), qwen4.QSAKVCache.trim
    monkeypatch.setattr(qwen4.QSAKVCache, "trim", stock)
    with decode.exact_qsa_trim(_model()):
        assert qwen4.QSAKVCache.trim is stock
    with decode.exact_qsa_trim(attention):
        assert qwen4.QSAKVCache.trim is not stock
        with decode.exact_qsa_trim(attention):
            pass
        assert qwen4.QSAKVCache.trim is not stock
    assert qwen4.QSAKVCache.trim is stock
    with decode.exact_qsa_trim(attention):
        qwen4.QSAKVCache.trim = foreign = lambda self, n: n
    assert qwen4.QSAKVCache.trim is foreign
    qwen4.QSAKVCache.trim = stock
    indexer = qwen4.Qwen4ExpQSAIndexer
    monkeypatch.setattr(indexer, "select_from_projected", indexer.select_from_projected)  # teardown restores native
    for wrap_first in (True, False):  # functools.wraps carries the fused route's mark onto a foreign wrapper
        with decode.fused_qsa_attention(attention):
            route = indexer.select_from_projected
            wrapper = functools.wraps(route)(lambda *args: route(*args))
            indexer.select_from_projected = wrapper if wrap_first else route
            with decode.exact_qsa_trim(attention):
                indexer.select_from_projected = wrapper
                assert _speculative_rounds(attention, qwen4.QSAKVCache())[4] is None
            indexer.select_from_projected = route
    contract ={name: dict(names) for name, names in decode._QSA_TRIM_CONTRACT.items()}
    contract[decode._QSA_LANGUAGE]["Qwen4ExpQSAIndexer.select_from_projected"] = "0" * 16
    monkeypatch.setattr(decode, "_QSA_TRIM_CONTRACT", contract)
    with decode.exact_qsa_trim(attention):
        assert qwen4.QSAKVCache.trim is stock


def _dilated_conv(dtype = mx.bfloat16, channels = 320, dilation = 3, bias = False, groups = None, out = None):
    mx.random.seed(channels + dilation)
    conv = nn.Conv1d(channels, out or channels, 4, dilation = dilation, groups = groups or channels, bias = bias)
    if bias:
        conv.bias = mx.random.normal(conv.bias.shape)
    conv.set_dtype(dtype)
    conv.eval()
    return conv


@pytest.mark.parametrize("dtype, dilation, bias", [(mx.bfloat16, 3, False), (mx.float16, 2, True),
                                                   (mx.float32, 5, False)])
def test_dilated_depthwise_conv_matches_mx_conv1d_bitwise_and_restores(dtype, dilation, bias):
    conv = _dilated_conv(dtype, dilation = dilation, bias = bias)
    inputs = [(mx.random.normal((batch, rows + 3 * dilation, 320), key = mx.random.key(rows)) * 8).astype(dtype)
              for batch, rows in ((1, 1), (2, 5), (2, 4 * dilation + 1), (1, 300))]
    expected = [conv(x) for x in inputs]
    with decode.exact_dilated_depthwise_conv(conv):
        assert type(conv) is not nn.Conv1d
        for x, reference in zip(inputs, expected):
            _equal(conv(x), reference)
    assert type(conv) is nn.Conv1d


def test_dilated_depthwise_tiles_from_one_full_window_on_newer_gpus(monkeypatch):
    launches = []
    kernel = decode._depthwise_conv_kernel
    monkeypatch.setattr(decode, "_depthwise_conv_kernel", lambda tiled: launches.append(tiled) or kernel(tiled))
    for generation, taps, rows in ((14, 4, 12), (15, 3, 12), (15, 4, 11), (15, 4, 12), (15, 4, 13)):
        monkeypatch.setattr(decode, "_gpu_generation", lambda: generation)
        x = mx.random.normal((2, rows + (taps - 1) * 3, 33))
        w = mx.random.normal((33, taps, 1))
        _equal(decode._depthwise_conv(x, w, 3), mx.conv1d(x, w, dilation = 3, groups = 33))
    assert launches == [False, False, False, True, True]


def test_dilated_depthwise_checks_both_launches(monkeypatch):
    monkeypatch.setattr(decode, "_gpu_generation", lambda: 15)
    kernel = decode._depthwise_conv_kernel
    for broken in (False, True):
        def dispatch(tiled):
            call = kernel(tiled)
            return (lambda **kw: [mx.zeros_like(call(**kw)[0])]) if tiled == broken else call

        monkeypatch.setattr(decode, "_depthwise_conv_kernel", dispatch)
        assert not decode._depthwise_conv_verified.__wrapped__(mx.float16, 32, 4, 17)


def test_dilated_depthwise_conv_scope_leaves_other_convs_and_a_differing_kernel(monkeypatch, caplog):
    # Two output channels per group still has one input channel per weight row.
    for conv in (_dilated_conv(dilation = 1), _dilated_conv(channels = 32, out = 64), _dilated_conv().train()):
        with decode.exact_dilated_depthwise_conv(conv):
            assert type(conv) is nn.Conv1d
    conv = _dilated_conv(channels = 96)
    with decode.exact_dilated_depthwise_conv(conv):
        with decode.exact_dilated_depthwise_conv(conv):
            pass
        assert type(conv) is not nn.Conv1d
    assert type(conv) is nn.Conv1d
    monkeypatch.setattr(decode, "_depthwise_conv", lambda x, weight, dilation: mx.zeros(
        (x.shape[0], x.shape[1] - 3 * dilation, x.shape[2]), x.dtype))
    monkeypatch.setattr(decode, "_depthwise_conv_verified", functools.cache(decode._depthwise_conv_verified.__wrapped__))
    with monkeypatch.context() as failing:  # a failed command buffer reads as a mismatch until the next synchronize
        failing.setattr(mx, "synchronize", lambda: (_ for _ in ()).throw(RuntimeError(decode._FAILED_BUFFER)))
        with pytest.raises(RuntimeError, match = "Command buffer"):
            with decode.exact_dilated_depthwise_conv(_dilated_conv(channels = 64)):
                pytest.fail("the generation ran past a failed command buffer")
    assert decode._depthwise_conv_verified.cache_info().currsize == 0 and "differs" not in caplog.text
    with caplog.at_level("WARNING"), decode.exact_dilated_depthwise_conv(_dilated_conv(channels = 64)) as conv:
        assert type(conv) is nn.Conv1d
    assert "differs from mx.conv1d" in caplog.text


def _ple_table(path, cache_rows = 0, layout = "ranges", bits = 4):
    storage = pytest.importorskip("mlx_vlm.models.qwen4_exp.ple_storage")
    prefix, weights = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards", {}
    rng = np.random.default_rng(0)
    with mx.stream(mx.cpu):
        for shard, rows in enumerate((300, 500)):
            weights[f"{prefix}.{shard}.weight"] = mx.array(rng.integers(0, 1 << 32, (rows, 2 * bits), dtype = np.uint32))
            for name in ("scales", "biases"):
                weights[f"{prefix}.{shard}.{name}"] = mx.array(rng.standard_normal((rows, 2), np.float32)).astype(mx.bfloat16)
        mx.save_safetensors(str(path / "model.safetensors"), weights)
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(weights, "model.safetensors")}))
    (path / "config.json").write_text(json.dumps({"quantization": {"bits": bits, "group_size": 32, "mode": "affine"}}))
    try:
        if layout == "ranges":
            storage.build_quantized_ple_manifest(path, path / "ple.json")
        else:
            storage.materialize_interleaved_ple_store(path, path / "ple.json")
    except ValueError as error:
        if bits == 4 or "unsupported PLE quantization" not in str(error):
            raise
        pytest.skip(f"this mlx-vlm's PLE store does not take {bits}-bit rows: {error}")
    table = storage.QuantizedMMapNGramEmbedding(path / "ple.json", cache_rows = cache_rows)
    return table, SimpleNamespace(named_modules = lambda: [("ple", SimpleNamespace(ngram_embedding = table))])


def _row_bytes(table, rows):
    if table._interleaved is not None:
        return sorted(table._interleaved[row].tobytes() for row in rows)
    return sorted(arrays[name][row - start].tobytes() for row in rows for start, end, arrays in table._shards
                  if start <= row < end for name in ("weight", "scales", "biases"))


def _recorded_reads(monkeypatch):
    read, native = [], os.preadv

    def preadv(descriptor, buffers, offset):
        read.append(bytes(buffers[0][:(count := native(descriptor, buffers, offset))]))
        return count

    monkeypatch.setattr(os, "preadv", preadv)
    return read


def _same_rows(got, expected):
    for a, b in zip(got, expected):
        assert a.dtype == b.dtype and np.array_equal(a, b)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("layout", ["ranges", "interleaved"])
def test_ple_reads_warm_exactly_the_cold_uncached_rows_and_return_stock_bytes(layout, bits, tmp_path, monkeypatch):
    table, model = _ple_table(tmp_path, cache_rows = 4, layout = layout, bits = bits)
    rows = np.array([2, 299, 300, 301, 799])
    table._read_rows(np.array([299, 301]))  # now in the row cache, so not read again
    expected = type(table)(tmp_path / "ple.json")._read_rows(rows)
    read, gathered, native = _recorded_reads(monkeypatch), [], np.memmap.__getitem__
    monkeypatch.setattr(decode, "_ple_resident", lambda parts: 0.0)
    with decode.exact_ple_row_reads(model):
        assert type(table).__name__ != "QuantizedMMapNGramEmbedding"
        # The cold rows come from the reads, not a fault-taking gather over the memory map.
        monkeypatch.setattr(np.memmap, "__getitem__", lambda self, index: gathered.append(index) or native(self, index))
        got = table._read_rows(rows)
        monkeypatch.setattr(np.memmap, "__getitem__", native)
    assert gathered == [] and sorted(read) == _row_bytes(table, (2, 300, 799))
    _same_rows(got, expected)


def test_ple_reads_probe_and_read_only_rows_the_table_has_not_read(tmp_path, monkeypatch):
    table, model = _ple_table(tmp_path)
    expected = type(table)(tmp_path / "ple.json")._read_rows(np.array([2, 3, 300, 799]))
    read, probed = _recorded_reads(monkeypatch), []
    monkeypatch.setattr(decode, "_ple_resident", lambda parts: probed.append([rows.tolist() for _, rows in parts]) or 0.0)
    with decode.exact_ple_row_reads(model):
        table._read_rows(np.array([2, 300]))
        del probed[:], read[:]
        table._read_rows(np.array([300, 2]))
        assert probed == [] and read == []
        got = table._read_rows(np.array([2, 3, 300, 799]))
    assert probed == [[[3], [499]]] and sorted(read) == _row_bytes(table, (3, 799))
    _same_rows(got, expected)


@pytest.mark.parametrize("layout", ["ranges", "interleaved"])
def test_ple_reads_keep_concurrent_gathers_of_one_table_apart(layout, tmp_path, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    table, model = _ple_table(tmp_path, layout = layout)
    reference = type(table)(tmp_path / "ple.json")
    monkeypatch.setattr(decode, "_ple_resident", lambda parts: 0.0)
    barrier, prepare = threading.Barrier(2), decode._ple_pread_rows
    # Both gathers run while the other's reads are pending.
    monkeypatch.setattr(decode, "_ple_pread_rows", lambda *args: (prepare(*args), barrier.wait(5))[0])
    picks = [np.array([1, 302, 650]), np.array([5, 299, 777])]
    with decode.exact_ple_row_reads(model), ThreadPoolExecutor(2) as pool:
        results = list(pool.map(table._read_rows, picks))
    for rows, got in zip(picks, results):
        _same_rows(got, reference._read_rows(rows))


def test_ple_reads_skip_resident_tables_drifted_bodies_and_restore(tmp_path, monkeypatch):
    table, model = _ple_table(tmp_path)
    read, stock = _recorded_reads(monkeypatch), type(table)
    with decode.exact_ple_row_reads(model):
        with decode.exact_ple_row_reads(model):
            pass
        assert type(table) is not stock
        table._read_rows(np.arange(0, 800, 7))  # just written, so every page is in core
    assert type(table) is stock and read == [] and all(
        type(memmap) is np.memmap for _, _, arrays in table._shards for memmap in arrays.values())
    contract = {name: dict.fromkeys(names, "0" * 16) for name, names in decode._PLE_READ_CONTRACT.items()}
    monkeypatch.setattr(decode, "_PLE_READ_CONTRACT", contract)
    with decode.exact_ple_row_reads(model):
        assert type(table) is stock


_needs_qwen4 = pytest.mark.skipif(qwen4 is None, reason = "mlx-vlm without qwen4_exp")


def _engram_table(path, rows = 900):
    engram = pytest.importorskip("mlx_vlm.models.deepseek_v41.engram")
    source = engram.QuantizedEngramEmbedding(rows, 64, group_size = 32, bits = 4)
    rng = np.random.default_rng(1)
    prefix = "language_model.model.layers.1.engram.embed"
    with mx.stream(mx.cpu):
        weights = {f"{prefix}.weight": mx.array(rng.integers(0, 1 << 32, (rows, 8), dtype = np.uint32))}
        for name in ("scales", "biases"):
            weights[f"{prefix}.{name}"] = mx.array(rng.standard_normal((rows, 2), np.float32)).astype(mx.bfloat16)
        mx.save_safetensors(str(path / "model.safetensors"), weights)
    table = engram.OffloadedEngramEmbedding(path, prefix, source)
    return table, SimpleNamespace(named_modules = lambda: [("engram", SimpleNamespace(embed = table))])


def test_engram_reads_read_cold_rows_pages_in_and_gather_stock_bytes(tmp_path, monkeypatch):
    table, model = _engram_table(tmp_path)
    stock = type(table)
    ids = np.array([[[7, 400, 7], [899, 3, 400]], [[3, 3, 11], [12, 7, 650]]])
    expected = table._read_rows(ids)
    read, native, page = [], os.preadv, os.sysconf("SC_PAGESIZE")
    monkeypatch.setattr(os, "preadv", lambda fd, buffers, offset: read.append((offset, len(buffers[0]))) or native(fd, buffers, offset))
    monkeypatch.setattr(decode, "_ple_resident", lambda parts: 0.0)
    with decode.exact_ple_row_reads(model):
        assert type(table) is not stock
        got = table._read_rows(ids)
        assert all(offset % page == 0 for offset, _ in read)
        spans = sorted(read)
        assert all(a + n <= b for (a, n), (b, _) in zip(spans, spans[1:]))
        for memmap in table._arrays.values():
            for row in np.unique(ids).tolist():
                start = memmap.offset + row * memmap.strides[0]
                assert any(a <= start and start + memmap.strides[0] <= a + n for a, n in read)
        del read[:]
        again = table._read_rows(ids[:, :1])
        assert read
        del read[:]
        monkeypatch.setattr(decode, "_ple_resident", lambda parts: 1.0)
        cached = table._read_rows(ids)
        assert read == []
    assert type(table) is stock

    def raw(a):
        return np.array(a.view(mx.uint16) if a.dtype == mx.bfloat16 else a)

    for name in expected:
        assert got[name].dtype == again[name].dtype == expected[name].dtype
        for result in (got, cached):
            np.testing.assert_array_equal(raw(result[name]), raw(expected[name]))
        np.testing.assert_array_equal(raw(again[name]), raw(expected[name])[:, :1])


def _qwen4_hc(combine = True, streams = 4, lowrank = 32, dtype = mx.bfloat16, hidden_size = 1280):
    config = SimpleNamespace(hidden_size = hidden_size, hc_count = streams, hc_lowrank = lowrank, rms_norm_eps = 1e-6)
    module = qwen4.Qwen4ExpGatedResidual(config, use_combine = combine)
    module.update(nn.utils.tree_map(lambda p: mx.random.normal(p.shape) * mx.exp(mx.random.normal(p.shape)) * 0.2,
                                    module.parameters()))
    module.set_dtype(dtype)
    return module.eval()


def _assert_same(actual, expected):
    actual, expected = nn.utils.tree_flatten(actual), nn.utils.tree_flatten(expected)
    assert [key for key, _ in actual] == [key for key, _ in expected]
    for a, b in zip(actual, expected):
        _equal(a[1], b[1])


@_needs_qwen4
@pytest.mark.parametrize("dtype, combine", [(mx.bfloat16, True), (mx.float16, False)])
def test_qwen4_prefill_kernels_match_mlx_vlm_bitwise(dtype, combine, monkeypatch):
    hc = _qwen4_hc(combine, dtype = dtype)
    chunks = [(mx.random.normal((2, n, 4 * 1280)) * mx.exp(2 * mx.random.normal((2, n, 1)))).astype(dtype) for n in (37, 300, 1, 16)]
    expected = [hc(x) for x in chunks]
    calls = {name: [] for name in ("_qwen4_hc_norm", "_qwen4_hc_mix")}
    for name, log in calls.items():
        monkeypatch.setattr(decode, name, lambda *a, f = getattr(decode, name), log = log, **kw: log.append(1) or f(*a, **kw))
    monkeypatch.setattr(decode, "_QWEN4_PREFILL_VERDICTS", {})
    with pytest.raises(RuntimeError, match = "cancel"), decode.fused_qwen4_prefill(hc):
        with decode.fused_qwen4_prefill(hc):
            pass
        for x, reference in zip(chunks, expected):
            _assert_same(hc(x), reference)
        raise RuntimeError("cancel")
    assert [len(log) for log in calls.values()] == [3, 3]   # a first-use comparison and two served calls
    assert list(decode._QWEN4_PREFILL_VERDICTS.values()) == [True]
    assert type(hc) is qwen4.Qwen4ExpGatedResidual


@_needs_qwen4
@pytest.mark.parametrize("dtype, bits, group_size, combine, hidden_size, streams", [
    (mx.bfloat16, 8, 64, True, 1280, 4), (mx.float16, 8, 64, False, 1280, 4),
    (mx.bfloat16, 2, 32, True, 384, 4), (mx.bfloat16, 3, 64, True, 768, 4),
    (mx.bfloat16, 4, 128, True, 1152, 4), (mx.float16, 5, 64, True, 1088, 6),
    (mx.bfloat16, 6, 32, True, 1088, 4), (mx.bfloat16, 4, 64, True, 2176, 8),
    (mx.float16, 5, 128, True, 1280, 8),
])
def test_qwen4_hc_prefill_quantized_matches_mlx_vlm_bitwise(dtype, bits, group_size, combine, hidden_size, streams, monkeypatch):
    mx.random.seed(5)
    hc = _qwen4_hc(combine, streams = streams, lowrank = 256, dtype = dtype, hidden_size = hidden_size)
    nn.quantize(hc, group_size = group_size, bits = bits)
    hc.eval()
    chunks = [
        (mx.random.normal((1, n, streams * hidden_size)) * mx.exp(mx.random.normal((1, n, 1)))).astype(dtype)
        for n in (96, 97, 40)
    ]
    expected = [hc(x) for x in chunks]
    calls, fused = [], []
    orig, up_mix = decode._qwen4_hc_norm_inject, decode._qwen4_hc_up_mix
    monkeypatch.setattr(decode, "_qwen4_hc_norm_inject", lambda *a, **kw: calls.append(1) or orig(*a, **kw))
    monkeypatch.setattr(decode, "_qwen4_hc_up_mix", lambda *a: fused.append(a[1].shape[1]) or up_mix(*a))
    monkeypatch.setattr(decode, "_QWEN4_PREFILL_VERDICTS", {})
    with decode.fused_qwen4_prefill(hc):
        for x, reference in zip(chunks, expected):
            _assert_same(hc(x), reference)
    assert len(calls) == (3 if combine else 0)
    assert all(decode._QWEN4_PREFILL_VERDICTS.values()) and decode._QWEN4_PREFILL_VERDICTS
    # Fused only past MLX's 128-tile split-K grid: 96 or 97 rows (two 64-row tiles) at a width over 4096.
    wide = streams == 4 and streams * hidden_size > 4096 and _hc_up_mix_runs()
    assert fused == ([96, 97] if wide else [])
    assert len(decode._QWEN4_PREFILL_VERDICTS) == (2 if fused else 1)


def _hc_up_mix_runs():
    return nax.nax_available()


def _hc_projections(bits = 8, group_size = 64, group = 2048, lowrank = 256, dtype = mx.bfloat16):
    up = nn.QuantizedLinear(lowrank, 4 * group, bias = False, group_size = group_size, bits = bits)
    down = nn.QuantizedLinear(4 * group, lowrank, bias = False, group_size = 64, bits = 8)
    up.set_dtype(dtype)
    down.set_dtype(dtype)
    return up, down


def test_qwen4_hc_up_mix_admits_only_calls_mlx_runs_unsplit_and_stock(monkeypatch):
    up, down = _hc_projections()
    rows = lambda n, batch = 1: mx.zeros((batch, n // batch, 4 * 2048), mx.bfloat16)
    ok = lambda x, dtype = mx.bfloat16, streams = 4, group = 2048, down = down: decode._qwen4_hc_up_mix_ok(up, down, x, streams, group, dtype)
    spec = (256, 8, 64) if _hc_up_mix_runs() else None
    # 64 rows of an 8192-wide projection fit MLX's 128-tile split-K grid; 65 do not.
    assert [ok(rows(64)), ok(rows(65)), ok(rows(2048))] == [None, spec, spec]
    assert ok(rows(2048), streams = 2, group = 4096) is None
    assert ok(rows(2048), mx.float16, down = _hc_projections(dtype = mx.float16)[1]) is None
    assert ok(rows(65, batch = 65)) is None and ok(rows(130, batch = 65)) is None
    if spec is None:
        return
    monkeypatch.setattr(up, "_unsloth_nax_int8_prefill_rows", 1, raising = False)
    assert decode.prefill_route(up, 2048) == "int8" and ok(rows(2048)) is None
    monkeypatch.delattr(up, "_unsloth_nax_int8_prefill_rows")
    monkeypatch.setenv("UNSLOTH_MLX_NAX", "0")
    assert ok(rows(2048)) is None
    monkeypatch.delenv("UNSLOTH_MLX_NAX")
    assert ok(rows(2048)) == spec
    up.weight = up.weight.view(mx.int32)
    assert ok(rows(2048)) is None
    up.weight = up.weight.view(mx.uint32)
    up.biases = up.biases[:, :-1]
    assert ok(rows(2048)) is None


@_needs_qwen4
@pytest.mark.parametrize("bits, group_size", [(2, 32), (3, 64), (5, 128), (6, 64), (4, 32)])
def test_qwen4_hc_up_mix_kernel_matches_projection_then_mix_bitwise(bits, group_size):
    up, down = _hc_projections(bits, group_size, group = 1280)
    normed = mx.random.normal((1, 97, 4 * 1280), key = mx.random.key(bits + 1)).astype(mx.bfloat16)
    if not _hc_up_mix_runs():
        pytest.skip("needs the NAX matmul")
    assert decode._qwen4_hc_up_mix_ok(up, down, normed, 4, 1280, mx.bfloat16) == (256, bits, group_size)
    x = mx.random.normal((1, 97, 256), key = mx.random.key(bits)).astype(mx.bfloat16)
    fused, split = (decode._qwen4_hc_mix_up(up, x, normed, 4, 1280, None, fuse) for fuse in (True, False))
    _equal(fused, split)


@_needs_qwen4
def test_qwen4_hc_up_mix_verdict_follows_the_up_projection_format(monkeypatch):
    monkeypatch.setattr(decode, "_QWEN4_PREFILL_VERDICTS", {})
    for bits, group_size in ((8, 64), (4, 32)):
        hc = _qwen4_hc(True, streams = 4, lowrank = 256)
        nn.quantize(hc, group_size = group_size, bits = bits, class_predicate = lambda path, m: path == "input_mix_weight_up")
        nn.quantize(hc, group_size = 64, bits = 8, class_predicate = lambda path, m: isinstance(m, nn.Linear))
        hc.eval()
        x = mx.random.normal((1, 96, 4 * 1280), key = mx.random.key(bits)).astype(mx.bfloat16)
        expected = hc(x)
        with decode.fused_qwen4_prefill(hc):
            _assert_same(hc(x), expected)
    fused = {key[-1]: verdict for key, verdict in decode._QWEN4_PREFILL_VERDICTS.items() if key[-1] is not None}
    assert fused == ({(256, 8, 64): True, (256, 4, 32): True} if _hc_up_mix_runs() else {})


@_needs_qwen4
@pytest.mark.parametrize("dtype, rows", [(mx.bfloat16, 260), (mx.float16, 70)])
def test_qwen4_hc_prefill_pending_write_matches_mlx_vlm_bitwise(dtype, rows, monkeypatch):
    hc = _qwen4_hc(True, streams = 4, lowrank = 320, dtype = dtype)
    nn.quantize(hc, group_size = 64, bits = 8)
    hc.eval()
    x = mx.random.normal((1, rows, 4 * 1280), key = mx.random.key(21)).astype(dtype)
    branch = mx.random.normal((1, rows, 1280), key = mx.random.key(22)).astype(dtype)
    gate = mx.random.normal((1, rows, 4), key = mx.random.key(23)).astype(dtype)
    written_ref = x + (branch[..., None, :] * gate[..., None]).reshape(*x.shape)
    _assert_same(decode._qwen4_hc_write(x, branch, gate), written_ref)
    expected = hc(written_ref)
    calls = []
    orig = decode._qwen4_hc_norm_inject
    monkeypatch.setattr(decode, "_qwen4_hc_norm_inject", lambda *a, **kw: calls.append(len(a) > 6 and a[6] is not None) or orig(*a, **kw))
    monkeypatch.setattr(decode, "_QWEN4_PREFILL_VERDICTS", {})
    with decode.fused_qwen4_prefill(hc):
        for _ in range(2):
            _assert_same(hc._unsloth_hc_pending(x, branch, gate), expected)
    assert calls == [True, True] and all(decode._QWEN4_PREFILL_VERDICTS.values())


@_needs_qwen4
def test_qwen4_hc_prefill_admits_scope_wrapped_projections(monkeypatch):
    hc = _qwen4_hc(True, streams = 4, lowrank = 320, dtype = mx.bfloat16)
    nn.quantize(hc, group_size = 64, bits = 8)
    hc.eval()
    x = mx.random.normal((1, 40, 4 * 1280), key = mx.random.key(9)).astype(mx.bfloat16)
    expected = hc(x)
    calls = []
    orig = decode._qwen4_hc_norm_inject
    monkeypatch.setattr(decode, "_qwen4_hc_norm_inject", lambda *a: calls.append(1) or orig(*a))
    monkeypatch.setattr(decode, "_QWEN4_PREFILL_VERDICTS", {})
    with decode.dense_prefill_linear(hc), decode.fused_qwen4_prefill(hc):
        for _ in range(2):
            _assert_same(hc(x), expected)
    assert len(calls) == 2
    assert list(decode._QWEN4_PREFILL_VERDICTS.values()) == [True]


@_needs_qwen4
@pytest.mark.parametrize("reason", [
    "switch", "body", "wrapped", "short", "differs", "wide", "streams", "child", "subclass", "rebound", "sliced"])
def test_qwen4_prefill_scope_steps_aside(reason, monkeypatch, caplog):
    hc = _qwen4_hc(streams = 9 if reason == "streams" else 4)
    x = mx.random.normal((1, 31 if reason == "short" else 40, hc.hc_count * 1280)).astype(mx.bfloat16)
    norm, builder, residual, rms = decode._qwen4_hc_norm, qwen4._qwen4_rms_norm, qwen4.Qwen4ExpGatedResidual, qwen4.Qwen4ExpRMSNorm
    stock, shifted = residual.__call__, lambda base, call: type("Shifted", (base,), {"__call__": call})
    fail = lambda *a: pytest.fail("an ineligible call was fused")
    for name, value in (("_QWEN4_PREFILL_VERDICTS", {}), ("_QWEN4_PREFILL_BINDINGS", [None]), ("_CONTRACT_MISSES", set())):
        monkeypatch.setattr(decode, name, value)
    if reason == "body":
        monkeypatch.setattr(rms, "__call__", lambda self, h: h)
    elif reason == "wrapped":   # a wrapper around the cached norm builder, which unwraps to the stock body
        monkeypatch.setattr(qwen4, "_qwen4_rms_norm", functools.wraps(builder)(lambda *a: lambda *h: builder(*a)(*h) + 1))
    elif reason == "sliced":   # a projection result that the native mix broadcasts
        hc.input_mix_weight_up.__class__ = shifted(nn.Linear, lambda self, h: nn.Linear.__call__(self, h)[:, :1])
    elif reason == "child":   # an overridden norm the fused read would bypass
        hc.hc_norm.__class__ = shifted(rms, lambda self, h: rms.__call__(self, h) + 1)
    elif reason == "subclass":   # a residual whose own call the class swap would replace
        hc.__class__ = shifted(residual, lambda self, h: stock(self, h + 1))
    elif reason == "rebound":   # the exported norm class replaced after an earlier scope resolved the contract
        with decode.fused_qwen4_prefill(_qwen4_hc()):
            pass
        monkeypatch.setattr(qwen4, "Qwen4ExpRMSNorm", shifted(rms, lambda self, h: rms.__call__(self, h) + 1))
        hc.hc_norm.__class__ = qwen4.Qwen4ExpRMSNorm
    cls, expected = type(hc), hc(x)
    monkeypatch.setenv("UNSLOTH_MLX_QWEN4_PREFILL", "0" if reason == "switch" else "1")
    monkeypatch.setattr(decode, "_qwen4_hc_norm", fail if reason in ("short", "streams", "child", "rebound") else
                        (lambda *a: norm(*a) + 1) if reason == "differs" else norm)
    with caplog.at_level("WARNING"), decode.fused_qwen4_prefill(hc):
        patched = type(hc) is not cls
        if reason == "wide":   # widened while the scope is open, after a 16-bit call verified the key
            mx.eval(hc(x))
            hc.input_mix_weight_up.set_dtype(mx.float32)
            expected = cls.__call__(hc, x)
            monkeypatch.setattr(decode, "_qwen4_hc_mix", fail)
        for _ in range(2):
            _assert_same(hc(x), expected)
    assert patched == (reason in ("short", "differs", "wide", "sliced"))
    assert any("differs from the version" in r.getMessage() and not r.getMessage().startswith("mlx_lm.")
               for r in caplog.records) == (reason in ("body", "wrapped", "rebound"))
    assert caplog.text.count("differs from mlx-vlm's") == (reason == "differs")
    assert type(hc) is cls


@_needs_qwen4
@pytest.mark.parametrize("dtype, activation", [(mx.bfloat16, "sigmoid"), (mx.float16, "silu")])
def test_qwen4_gdn_prefill_kernels_match_mlx_vlm_bitwise(dtype, activation, monkeypatch):
    from mlx_vlm.models.cache import ArraysCache

    cfg = SimpleNamespace(
        hidden_size = 512, linear_num_key_heads = 2, linear_num_value_heads = 4,
        linear_key_head_dim = 128, linear_value_head_dim = 128, linear_conv_kernel_dim = 4,
        rms_norm_eps = 1e-6, output_gate_type = activation, hidden_act = "silu",
    )
    gdn = qwen4.Qwen4ExpGatedDeltaNet(cfg)
    gdn.update(nn.utils.tree_map(lambda x: mx.random.normal(x.shape) * 0.1, gdn.parameters()))
    gdn.set_dtype(dtype)
    gdn.eval()

    x0 = (mx.random.normal((1, 40, 512)) * 0.5).astype(dtype)
    x1 = (mx.random.normal((1, 36, 512)) * 0.5).astype(dtype)
    x2 = (mx.random.normal((2, 35, 512)) * 0.5).astype(dtype)
    xs = (mx.random.normal((1, 12, 512)) * 0.5).astype(dtype)
    mask = mx.ones((1, 40), dtype = mx.bool_)

    def run_seq(use_scope):
        c1, c2 = ArraysCache(2), ArraysCache(2)
        c_pad = ArraysCache(2, left_padding = [1])
        with decode.inference_scopes(gdn, ("speculative",)) if use_scope else contextlib.nullcontext():
            if use_scope:
                assert hasattr(type(gdn), "_unsloth_qwen4_prefill_native")
                assert hasattr(type(gdn.norm), "_unsloth_qwen4_prefill_native")
                assert decode._gdn_block_fits(gdn, xs, None, ArraysCache(2))
            y0 = gdn(x0, cache = c1)
            y1 = gdn(x1, cache = c1)
            y2 = gdn(x2, cache = c2)
            ys = gdn(xs, cache = c1)
            ym = gdn(x0, mask = mask)
            ypad = gdn(x0, cache = c_pad)
            mx.eval(y0, y1, y2, ys, ym, ypad, c1.state, c2.state, c_pad.state)
        return y0, y1, y2, ys, ym, ypad, c1.state, c2.state, c_pad.state

    expected = run_seq(False)
    prework_k, norm_k = decode._gdn_prefill_kernels()
    counts = [0, 0]
    def counted(idx, fn):
        def wrap(*a, **kw):
            counts[idx] += 1
            return fn(*a, **kw)
        return wrap
    monkeypatch.setattr(decode, "_gdn_prefill_kernels", lambda: (counted(0, prework_k), counted(1, norm_k)))
    monkeypatch.setattr(decode, "_QWEN4_PREFILL_VERDICTS", {})
    got = run_seq(True)
    for a, b in zip(got, expected):
        _assert_same(a, b)
    assert counts == [3, 5]
    assert decode._QWEN4_PREFILL_VERDICTS[("gdn prework", 2, 4, 128, 128, 4, False, False, dtype)] is True
    assert decode._QWEN4_PREFILL_VERDICTS[("gdn norm gate", 4, 128, dtype, activation == "sigmoid")] is True
    assert type(gdn) is qwen4.Qwen4ExpGatedDeltaNet and type(gdn.norm) is qwen4.Qwen4ExpRMSNormGated

    if dtype == mx.bfloat16:
        from mlx_vlm.models.qwen3_5 import language as q35_vlm
        from mlx_vlm.models.qwen3_next import language as q3n_vlm
        from mlx_lm.models import qwen3_5 as q35_lm, qwen3_next as q3n_lm
        from mlx_lm.models.cache import ArraysCache as LmArraysCache
        family_cases = [
            (qwen4.Qwen4ExpGatedDeltaNet, ArraysCache, 2, 4, 64, 96, 2),
            (qwen4.Qwen4ExpGatedDeltaNet, ArraysCache, 1, 1, 1152, 64, 32),
            (q35_vlm.Qwen3_5GatedDeltaNet, ArraysCache, 2, 4, 192, 256, 32),
            (q3n_vlm.Qwen3NextGatedDeltaNet, ArraysCache, 2, 4, 64, 256, 2),
            (q35_lm.GatedDeltaNet, LmArraysCache, 2, 4, 64, 64, 5),
            (q3n_lm.Qwen3NextGatedDeltaNet, LmArraysCache, 2, 4, 128, 64, 4),
        ]
        for cls, cache_cls, hk, hv, dk, dv, ck in family_cases:
            fcfg = SimpleNamespace(
                hidden_size = 256, linear_num_key_heads = hk, linear_num_value_heads = hv,
                linear_key_head_dim = dk, linear_value_head_dim = dv, linear_conv_kernel_dim = ck,
                rms_norm_eps = 1e-6, output_gate_type = activation, hidden_act = "silu",
                num_key_value_heads = hk, num_attention_heads = hv,
            )
            mod = cls(fcfg)
            mod.update(nn.utils.tree_map(lambda t: mx.random.normal(t.shape) * 0.1, mod.parameters()))
            mod.set_dtype(dtype); mod.eval()
            xf = (mx.random.normal((1, 40, 256)) * 0.4).astype(dtype)
            cf_ref, cf_got = cache_cls(2), cache_cls(2)
            yf_ref = mod(xf, cache = cf_ref)
            before = list(counts)
            contract, = (c for spec, c in decode._GDN_PREFILL_SPECS
                         if (spec.module, spec.cls_name) == (cls.__module__, cls.__name__))
            fused = decode._resolved_bindings(contract, report = False) is not None
            assert fused or cls.__module__.startswith("mlx_lm.")   # mlx-lm 0.31.x bodies predate the contracts
            with decode.fused_qwen4_prefill(mod):
                assert hasattr(type(mod), "_unsloth_qwen4_prefill_native") == fused
                assert hasattr(type(mod.norm), "_unsloth_qwen4_prefill_native") == fused
                yf_got = mod(xf, cache = cf_got)
                yf_got2 = mod(xf, cache = cf_got)
            yf_ref2 = mod(xf, cache = cf_ref)
            mx.eval(yf_ref, yf_ref2, yf_got, yf_got2, cf_ref[0], cf_ref[1], cf_got[0], cf_got[1])
            assert (counts[0] >= before[0] + 2 and counts[1] >= before[1] + 2) == fused
            _assert_same((yf_got, yf_got2, cf_got[0], cf_got[1]), (yf_ref, yf_ref2, cf_ref[0], cf_ref[1]))
            assert type(mod) is cls

    dec_cm, pre_cm = decode.fused_decode_conv_silu(gdn), decode.fused_qwen4_prefill(gdn)
    dec_cm.__enter__()
    pre_cm.__enter__()
    dec_cm.__exit__(None, None, None)
    assert hasattr(type(gdn), "_unsloth_qwen4_prefill_native") and not hasattr(type(gdn), "_unsloth_decode_conv")
    pre_cm.__exit__(None, None, None)
    assert type(gdn) is qwen4.Qwen4ExpGatedDeltaNet and type(gdn.norm) is qwen4.Qwen4ExpRMSNormGated

    if dtype == mx.bfloat16:
        orig_proj = gdn.in_proj_qkv
        gdn.in_proj_qkv = lambda inp: orig_proj(inp).astype(mx.float32)
        try:
            c_ref, c_got = ArraysCache(2), ArraysCache(2)
            y_ref = gdn(x0, cache = c_ref)
            before_pre = counts[0]
            with decode.fused_qwen4_prefill(gdn):
                y_got = gdn(x0, cache = c_got)
            mx.eval(y_ref, y_got, c_ref.state, c_got.state)
            assert counts[0] == before_pre
            assert c_got[0].dtype == mx.float32
            _assert_same((y_got, c_got.state), (y_ref, c_ref.state))
        finally:
            gdn.in_proj_qkv = orig_proj


def _qwen4_read(combine = True, lowrank = 160, bits = 4, group_size = 32, dtype = mx.bfloat16):
    module = _qwen4_hc(combine, lowrank = lowrank, dtype = dtype)
    nn.quantize(module, group_size = group_size, bits = bits)
    module.eval()
    return module


def _qwen4_rows(rows, dtype = mx.bfloat16):
    return (mx.random.normal((1, rows, 4 * 1280)) * mx.exp(2 * mx.random.normal((1, rows, 1)))).astype(dtype)


_needs_stream = pytest.mark.skipif(decode._qwen4_stream_kernels() is None, reason = "requires the pinned stream plan")
_needs_fast_hc = pytest.mark.skipif(decode._qwen4_fast_hc_kernel() is None, reason = "requires Fast Verify's fused read")
_needs_wide_hc = pytest.mark.skipif(decode._qwen4_wide_hc_kernels() is None, reason = "requires wide Fast Verify HC")


def _stream_read(dtype = mx.bfloat16, combine = True, lowrank = 160, hidden_size = 2560, down = (4, 32), up = None, inject = None, quant = None):
    module = qwen4.Qwen4ExpGatedResidual(SimpleNamespace(hidden_size = hidden_size, hc_count = 4, hc_lowrank = lowrank, rms_norm_eps = 1e-6), use_combine = combine)
    module.update(nn.utils.tree_map(lambda x: mx.random.normal(x.shape) * 0.1, module.parameters()))
    module.set_dtype(dtype); down = quant or down; up, inject = up or down, inject or down
    module.input_mix_weight_down = module.input_mix_weight_down.to_quantized(group_size = down[1], bits = down[0])
    module.input_mix_weight_up = module.input_mix_weight_up.to_quantized(group_size = up[1], bits = up[0])
    if combine: module.block_inject_weight = module.block_inject_weight.to_quantized(group_size = inject[1], bits = inject[0])
    return module.eval()


def _rounds_once(actual, exact, scale):
    # Each output is its dtype's nearest value to the exact read, up to fp32 arithmetic on terms of size `scale`.
    got = np.array(actual.astype(mx.float32), np.float64).reshape(exact.shape)
    nearest = np.array(mx.array(exact.astype(np.float32)).astype(actual.dtype).astype(mx.float32), np.float64)
    assert np.all(np.abs(got - exact) <= np.abs(nearest - exact) + 1e-5 * scale + 1e-30)


@_needs_qwen4
@_needs_stream
# (8, 64) with lowrank 256 is a whole qmv_fast block.
@pytest.mark.parametrize("dtype, fold, rows, lowrank, quant, norm32", [
    (mx.bfloat16, False, 3, 160, (4, 32), False), (mx.bfloat16, True, 9, 160, (4, 32), False),
    (mx.float16, False, 9, 160, (4, 32), False), (mx.float16, True, 3, 160, (4, 32), False),
    (mx.bfloat16, False, 9, 256, (8, 64), False), (mx.bfloat16, True, 33, 160, (4, 32), False),
    (mx.bfloat16, False, 33, 160, (4, 32), False), (mx.bfloat16, True, 3, 160, (4, 32), True)])
def test_qwen4_stream_reads_keep_row_and_fold_arithmetic(dtype, fold, rows, lowrank, quant, norm32, monkeypatch):
    mx.random.seed(82)
    module = _stream_read(dtype, lowrank = lowrank, quant = quant); kernels = decode._qwen4_stream_kernels(); seen = []
    if norm32:
        module.hc_norm.weight = mx.random.normal(module.hc_norm.weight.shape) * 0.1
    monkeypatch.setattr(decode, "_QWEN4_STREAM_VERDICTS", {})
    def observed(**kw):
        out = kernels[0](**kw); seen.append(out); return out
    monkeypatch.setattr(decode, "_qwen4_stream_kernels", lambda: (observed, kernels[1]))
    x = mx.random.normal((1, rows, 10240)).astype(dtype)
    if lowrank == 256:
        x = _qwen4_spread_row(27, dtype, 1.5, rows, 10240)
    branch, weights = (mx.random.normal((1, rows, 2560)) * 30).astype(dtype), (mx.random.normal((1, rows, 4)) * 2).astype(dtype)
    plan = decode._qwen4_decode_plan(qwen4, module, fold)
    forward = qwen4._QWEN4_BATCH_INVARIANT_FORWARD
    with decode.fused_qwen4_decode(module, _modules = [("mlp_hyper_connection", module)]):
        injected = forward._inject(branch, x, weights) if fold else x
        actual = forward._hyper_connection(module, injected)
    assert (actual[1] is not injected) == fold
    inv_rms, parts, hidden = seen[0]
    expected_hidden = qwen4.Qwen4ExpBatchInvariantForward._inject(branch, x, weights) if fold else x
    _equal(actual[1], expected_hidden)
    assert inv_rms.shape == (rows, 4) and inv_rms.dtype == mx.float32
    normed = ((expected_hidden.reshape(rows, 4, 2560).astype(mx.float32) * inv_rms[..., None])
              * (1.0 + module.hc_norm.weight.reshape(1, 4, 2560).astype(mx.float32))).reshape(x.shape)
    assert decode._qwen4_stream_matches(module, normed, parts)
    dense = lambda linear: np.array(mx.dequantize(
        linear.weight, linear.scales.astype(mx.float32), linear.biases.astype(mx.float32),
        group_size = linear.group_size, bits = linear.bits), np.float64).T
    h = np.array(expected_hidden.astype(mx.float32), np.float64).reshape(rows, 4, 2560)
    norm_weight = np.array(module.hc_norm.weight.astype(mx.float32), np.float64).reshape(4, 2560)
    expected_inv = 1.0 / np.sqrt((h * h).mean(-1) + module.hc_norm.eps)
    np.testing.assert_allclose(np.array(inv_rms, np.float64), expected_inv, rtol = 1e-5, atol = 1e-30)
    streams = h * expected_inv[..., None] * (1 + norm_weight)
    flat = streams.reshape(rows, -1)
    down = flat @ dense(module.input_mix_weight_down) / 4
    up = (down / (1 + np.exp(-down))) @ dense(module.input_mix_weight_up)
    _rounds_once(actual[0], (streams / (1 + np.exp(-up)).reshape(rows, 4, 2560)).mean(1), np.abs(streams).mean(1))
    _rounds_once(actual[2], 2 / (1 + np.exp(-(flat @ dense(module.block_inject_weight)) / 4)), 2)
    singles = [plan.bounded(module, x[:, i:i + 1], (branch[:, i:i + 1], weights[:, i:i + 1], x[:, i:i + 1]) if fold else None) for i in range(rows)]
    _assert_same(actual, tuple(mx.concatenate([out[j] for out in singles], axis = 1) for j in range(3)))


@_needs_qwen4
@_needs_stream
def test_qwen4_stream_admission_caches_a_failed_bound(monkeypatch):
    module = _stream_read(); calls = []
    monkeypatch.setattr(decode, "_QWEN4_STREAM_VERDICTS", {})
    monkeypatch.setattr(decode, "_qwen4_stream_matches", lambda *a: calls.append(1) or False)
    plan = decode._qwen4_decode_plan(qwen4, module)
    x = mx.zeros((1, 1, 10240), mx.bfloat16)
    assert plan.bounded(module, x, None) is None and plan.bounded(module, x, None) is None
    assert calls == [1]


@_needs_qwen4
def test_qwen4_stream_checks_every_projection(monkeypatch):
    module = _stream_read(); calls = []
    monkeypatch.setattr(decode, "_nax_qmm_matches_native", lambda *a: calls.append(a[1]) or a[1] is module.input_mix_weight_down.weight)
    assert not decode._qwen4_stream_matches(module, mx.zeros((1, 1, 10240), mx.bfloat16), mx.zeros((1, 4, 164)))
    assert calls == [module.input_mix_weight_down.weight, module.block_inject_weight.weight]


@_needs_qwen4
@_needs_stream
def test_qwen4_stream_mixer_admits_exactly_enough_norm_strips(monkeypatch):
    module = _stream_read(combine = False, lowrank = 96, hidden_size = 3072)
    plan = decode._qwen4_decode_plan(qwen4, module)
    monkeypatch.setattr(decode, "_QWEN4_STREAM_VERDICTS", {})
    actual = plan.bounded(module, mx.zeros((1, 1, 12288), mx.bfloat16), None)
    assert actual.shape == (1, 1, 3072) and actual.dtype == mx.bfloat16
    _equal(actual, mx.zeros_like(actual))
    insufficient = _stream_read(combine = False, lowrank = 64, hidden_size = 3072)
    assert decode._qwen4_stream_plan(insufficient, None, False) is None


@_needs_qwen4
@_needs_stream
def test_qwen4_stream_mixer_declines_activations_past_threadgroup_memory(monkeypatch):
    monkeypatch.setattr(decode, "_QWEN4_STREAM_VERDICTS", {})
    fits = _stream_read(combine = False, lowrank = 8128, hidden_size = 1536)
    actual = decode._qwen4_stream_plan(fits, mx.zeros((8,), mx.bfloat16), False)(fits, mx.zeros((1, 1, 6144), mx.bfloat16), None)
    _equal(actual, mx.zeros((1, 1, 1536), mx.bfloat16))
    assert decode._qwen4_stream_plan(_stream_read(combine = False, lowrank = 8160, hidden_size = 1536), None, False) is None


@pytest.mark.skipif(mx.__version__ not in decode.nax.MLX_DISPATCH_VERSIONS or not mx.metal.is_available()
                    or decode.nax._gpu_generation() is None,
                    reason = "requires the pinned MLX on a known GPU")
def test_qwen4_stream_kernels_build_on_tensor_unit_gpus_without_fast_verify_hc(monkeypatch):
    cached = (decode._qwen4_stream_kernels, decode._qwen4_fast_hc_kernel, decode._qwen4_fast_hc_down)
    if decode._simd_matrix_gpu():
        assert decode._qwen4_fast_hc_kernel() is not None and decode._qwen4_fast_hc_down(2) is not None
    monkeypatch.setattr(decode, "_simd_matrix_gpu", lambda: False)
    for fn in cached:
        fn.cache_clear()
    try:
        assert decode._qwen4_stream_kernels() is not None
        assert decode._qwen4_fast_hc_kernel() is None and decode._qwen4_fast_hc_down(2) is None
        monkeypatch.setattr(decode.nax, "_gpu_generation", lambda: None)
        decode._qwen4_stream_kernels.cache_clear()
        assert decode._qwen4_stream_kernels() is None
    finally:
        for fn in cached:
            fn.cache_clear()


@_needs_qwen4
@_needs_stream
def test_qwen4_stream_down_picks_row_count_reuse_and_stays_batch_invariant(monkeypatch):
    mx.random.seed(11)
    module = _stream_read(mx.bfloat16, lowrank = 256, quant = (4, 64))
    kernels = decode._qwen4_stream_kernels()
    seen_rows = []
    def observed(**kw):
        seen_rows.append(dict(kw["template"])["ROWS"])
        return kernels[0](**kw)
    monkeypatch.setattr(decode, "_qwen4_stream_kernels", lambda: (observed, kernels[1]))
    monkeypatch.setattr(decode, "_QWEN4_STREAM_VERDICTS", {})
    plan = decode._qwen4_stream_plan(module, mx.zeros((8,), mx.bfloat16), True)
    x = mx.random.normal((1, 5, 10240)).astype(mx.bfloat16)
    branch = (mx.random.normal((1, 5, 2560)) * 8).astype(mx.bfloat16)
    weights = (mx.random.normal((1, 5, 4)) * 2).astype(mx.bfloat16)
    singles = [plan(module, x[:, i:i + 1], (branch[:, i:i + 1], weights[:, i:i + 1], x[:, i:i + 1])) for i in range(5)]
    for rows, expected_reuse in ((1, 1), (2, 2), (3, 2), (4, 4), (5, 4)):
        seen_rows.clear()
        got = plan(module, x[:, :rows], (branch[:, :rows], weights[:, :rows], x[:, :rows]))
        assert seen_rows == [expected_reuse]
        _assert_same(got, tuple(mx.concatenate([s[j] for s in singles[:rows]], axis = 1) for j in range(3)))


@_needs_qwen4
@_needs_stream
def test_qwen4_stream_scope_uses_admission_and_keeps_native_fallback(monkeypatch):
    module, target = _stream_read(), qwen4._QWEN4_BATCH_INVARIANT_FORWARD
    x = mx.zeros((1, 1, 10240), mx.bfloat16); expected = target._hyper_connection(module, x)
    monkeypatch.setattr(decode, "_QWEN4_PREFILL_VERDICTS", {})
    with decode.fused_qwen4_decode(module):
        plan = vars(module)["_unsloth_qwen4_decode_plan"]
        for admitted in (True, False):
            vars(module)["_unsloth_qwen4_decode_plan"] = plan._replace(bounded = lambda *a: expected if admitted else None)
            actual = target._hyper_connection(module, x)
            _assert_same(actual, expected)
            assert (actual is expected) is admitted


def _qwen4_spread_row(key, dtype, spread, rows = 1, width = 5120):
    # Values over a wide range, so a projection summed in another order rounds differently (keys found by search).
    k1, k2, k3 = mx.random.split(mx.random.key(key), 3)
    scale = mx.exp(2 * mx.random.normal((1, rows, 1), key = k2) + spread * mx.random.normal((1, rows, width), key = k3))
    return (mx.random.normal((1, rows, width), key = k1) * scale).astype(dtype)


def _logged_decode_kernels(monkeypatch, log, shift = 0):
    kernels = decode._qwen4_decode_kernels()
    ordered = decode._qwen4_ordered_down_kernel()

    def logged(kernel):
        return lambda **kw: log.append(kernel) or [out + shift if shift else out for out in kernel(**kw)]
    monkeypatch.setattr(decode, "_qwen4_decode_kernels", lambda: tuple(logged(k) for k in kernels))
    monkeypatch.setattr(decode, "_qwen4_ordered_down_kernel", lambda: logged(ordered) if ordered is not None else None)
    return ordered


@_needs_qwen4
@pytest.mark.parametrize("dtype, bits, group_size, lowrank, combine", [
    (mx.bfloat16, 4, 32, 160, True), (mx.float16, 8, 64, 192, True), (mx.float16, 8, 64, 192, False),
    (mx.bfloat16, 8, 64, 256, True), (mx.bfloat16, 4, 32, 512, True)])   # up projections MLX runs as qmv_fast
def test_qwen4_decode_read_matches_mlx_vlm_bitwise(dtype, bits, group_size, lowrank, combine, monkeypatch):
    mx.random.seed(0)
    module, forward = _qwen4_read(combine, lowrank, bits, group_size, dtype), qwen4._QWEN4_BATCH_INVARIANT_FORWARD
    # A spread row rounds differently across qmv and qmv_fast.
    widths = [1] * 128 + [n for n in (2, 3, 4, 5) for _ in range(4)] + [32]
    inputs = [_qwen4_rows(rows, dtype) for rows in widths]
    spread = _qwen4_spread_row(*{mx.bfloat16: (1235, dtype, 3), mx.float16: (576, dtype, 1.5)}[dtype])
    inputs[2], inputs[128], inputs[130] = spread, mx.concatenate([inputs[0], spread], 1), mx.concatenate([spread, inputs[0]], 1)
    # Odd reads (an MLP read) take the residual inject that produced their input.
    injects = [(mx.random.normal((1, rows, 1280)).astype(dtype), mx.random.normal((1, rows, 4)).astype(dtype))
               if i % 2 else None for i, rows in enumerate(widths)]
    native_inject = type(forward)._inject

    def one_row_reads(x):   # verify rows read as decode steps; a prefill width reads natively
        if x.shape[1] >= 32:
            return forward._hyper_connection(module, x)
        outs = [forward._hyper_connection(module, x[:, i:i + 1]) for i in range(x.shape[1])]
        return tuple(mx.concatenate(o, 1) for o in zip(*outs)) if combine else mx.concatenate(outs, 1)
    expected = [one_row_reads(native_inject(j[0], x, j[1]) if j else x) for x, j in zip(inputs, injects)]
    log = []
    ordered = _logged_decode_kernels(monkeypatch, log)
    monkeypatch.setattr(decode, "_QWEN4_PREFILL_VERDICTS", {})

    folded = []

    def read(x, inject):
        branch, weights = inject or injects[1]
        hidden = forward._inject(branch, x if inject else inputs[0], weights)
        hidden = hidden if inject else x   # an inject the read does not take must not be folded in
        out = forward._hyper_connection(module, hidden)
        folded.append(combine and out[1] is not hidden)   # a folded read returns its own copy of the inject
        return out
    # Generation also holds dense_prefill_linear, opened before or after this scope.
    outer, inner = ((decode.dense_prefill_linear, decode.fused_qwen4_decode) if combine
                    else (decode.fused_qwen4_decode, decode.dense_prefill_linear))
    named = [("layers.0.attn_hyper_connection" if combine else "layers.0.mlp_hyper_connection", module)]
    monkeypatch.setattr(decode.offload.STAGED_FILLS, "submit_after", 40, raising = False)
    with outer(module), decode.fused_qwen4_decode(module, _modules = named):
        with inner(module), decode.fused_qwen4_decode(module, _modules = named):
            assert type(module.input_mix_weight_down) is not nn.QuantizedLinear
            assert vars(module)["_unsloth_qwen4_decode_plan"].key[-1] == combine   # the inject tile
            for x, inject, reference in zip(inputs[:64], injects, expected):
                _assert_same(read(x, inject), reference)
        for x, inject, reference in zip(inputs[64:], injects[64:], expected[64:]):   # the outer scope still routes
            _assert_same(read(x, inject), reference)
    # The projection and up/mix launches, including first-use comparisons; 32 rows stay native.
    assert len(log) == 2 * 144 and list(decode._QWEN4_PREFILL_VERDICTS.values()) == [True] * 5 * (1 + combine)
    assert log.count(ordered) == (140 if ordered is not None else 0)
    # Every odd read below 32 rows but the first-use comparison of its width.
    assert folded == [combine and i % 2 == 1 and i not in (1, 129, 133, 137, 141) and i < 144 for i in range(145)]
    assert not {"_hyper_connection", "_inject"} & set(vars(forward))
    assert decode._QWEN4_LAST_INJECT.slot is None
    assert not {"_unsloth_qwen4_decode_scopes", "_unsloth_qwen4_decode_plan"} & set(vars(module))


@_needs_qwen4
@pytest.mark.skipif(mx.__version__ not in decode.nax.MLX_DISPATCH_VERSIONS, reason = "the ordered route pins MLX")
@pytest.mark.parametrize("dtype, bits, group_size", [(mx.bfloat16, 4, 32), (mx.float16, 8, 64)])
def test_qwen4_ordered_decode_projects_each_row_and_partial_tile_bitwise(dtype, bits, group_size):
    mx.random.seed(0)
    streams, group, lowrank = 6, 1280, 192
    module = _qwen4_hc(streams = streams, lowrank = lowrank, dtype = dtype)
    nn.quantize(module, group_size = group_size, bits = bits)
    normed = module.hc_norm(mx.random.normal((1, 2, streams * group)).astype(dtype))
    down, inject = module.input_mix_weight_down, module.block_inject_weight
    activate, _, gate = qwen4._qwen4_hyper_pointwise(streams, group)
    rowwise = lambda linear: mx.concatenate([linear(mx.contiguous(normed[:, i:i + 1])) for i in range(2)], axis = 1)
    expected = activate(rowwise(down)), gate(rowwise(inject))
    assert (kernel := decode._qwen4_ordered_down_kernel()) is not None and not mx.array_equal(expected[1][:, 0], expected[1][:, 1]).item()
    actual = kernel(
        inputs = [normed, down.weight, down.scales, down.biases, decode._qwen4_table(activate, dtype),
                  inject.weight, inject.scales, inject.biases, decode._qwen4_table(gate, dtype)],
        template = [("T", dtype), ("STREAMS", streams), ("G", group), ("LR", lowrank), ("BITS", bits),
                    ("GS", group_size), ("IBITS", bits), ("IGS", group_size), ("INJECT", True), ("NSG", 16)],
        grid = (32 * 16 * (lowrank // 4 + 2), 2, 1), threadgroup = (32 * 16, 1, 1),
        output_shapes = [(1, 2, lowrank), (1, 2, streams)], output_dtypes = [dtype] * 2)
    _assert_same(tuple(actual), expected)


@_needs_qwen4
@pytest.mark.parametrize("reason", [
    "switch", "body", "patched", "outside", "differs", "quad", "child", "override", "linear",
    "foreign", "late", "rebound", "lora", "dtype", "verified", "relinear", "dense", "ordered"])
def test_qwen4_decode_read_steps_aside(reason, monkeypatch, caplog):
    module = _qwen4_read(lowrank = {"quad": 128}.get(reason, 160))
    other, forward = _qwen4_read(), qwen4._QWEN4_BATCH_INVARIANT_FORWARD
    x = _qwen4_rows(1, mx.float16 if reason == "dtype" else mx.bfloat16)   # "dtype": not the plan's
    if reason == "body":
        monkeypatch.setattr(qwen4.Qwen4ExpRMSNorm, "__call__", lambda self, x: x)
    elif reason == "child":
        module.hc_norm.__class__ = type("Shifted", (qwen4.Qwen4ExpRMSNorm,), {
            "__call__": lambda self, x: qwen4.Qwen4ExpRMSNorm.__call__(self, x) + 1})
    elif reason == "patched":
        stock_linear = nn.QuantizedLinear.__call__
        monkeypatch.setattr(nn.QuantizedLinear, "__call__", lambda self, x: stock_linear(self, x) * 2)
    elif reason == "lora":   # an unfused adapter wraps the projection, which has no weight of its own
        from mlx_lm.tuner.lora import LoRALinear
        module.input_mix_weight_down = LoRALinear.from_base(module.input_mix_weight_down)
        module.input_mix_weight_down.lora_b = mx.random.normal(module.input_mix_weight_down.lora_b.shape) * 0.01
    elif reason == "override":
        module.input_mix_weight_down.__class__ = type("Scaled", (nn.QuantizedLinear,), {
            "__call__": lambda self, x: nn.QuantizedLinear.__call__(self, x) * 2})
    elif reason == "linear":
        monkeypatch.setitem(vars(forward), "_linear", lambda linear, h: linear(h) * 2)
    elif reason == "dense":   # an unquantized inject projection keeps its own launch
        module.block_inject_weight = nn.Linear(4 * 1280, 4, bias = False)
        module.block_inject_weight.set_dtype(mx.bfloat16)
    elif reason == "ordered":
        monkeypatch.setattr(decode, "_qwen4_ordered_down_kernel", lambda: None)
    elif reason in ("verified", "relinear"):   # exact_batch_invariant_decode's class already over the forward
        native = type(forward)
        methods = (getattr(native, name, None) for name in decode._VERIFY_METHODS)
        verified = decode._exact_verify_class(native, "qwen4_exp", *methods)
        if reason == "relinear":   # a class under that one decorating its `_linear`
            sliced = verified._linear
            verified = type("Scaled", (verified,), {
                "_linear": functools.wraps(sliced)(lambda self, linear, h: sliced(self, linear, h) * 2)})
        monkeypatch.setattr(forward, "__class__", verified)
    foreign = lambda m, h: type(forward)._hyper_connection(forward, m, h)
    if reason == "foreign":   # another library's hook on the shared forward object
        monkeypatch.setitem(vars(forward), "_hyper_connection", foreign)
    for name, value in (("_QWEN4_PREFILL_VERDICTS", {}), ("_QWEN4_DECODE_BINDINGS", [None]), ("_CONTRACT_MISSES", set())):
        monkeypatch.setattr(decode, name, value)
    if reason == "rebound":   # the exported norm class replaced after an earlier scope resolved the contract
        with decode.fused_qwen4_decode(other):
            pass
        stock_norm = qwen4.Qwen4ExpRMSNorm
        monkeypatch.setattr(qwen4, "Qwen4ExpRMSNorm", type("Shifted", (stock_norm,), {
            "__call__": lambda self, h: stock_norm.__call__(self, h) + 1}))
        module.hc_norm.__class__ = qwen4.Qwen4ExpRMSNorm
    target = other if reason == "outside" else module
    expected = forward._hyper_connection(target, x)
    log = []
    _logged_decode_kernels(monkeypatch, log, shift = 1 if reason == "differs" else 0)
    monkeypatch.setenv("UNSLOTH_MLX_QWEN4_DECODE", "0" if reason == "switch" else "1")
    with caplog.at_level("WARNING"), decode.fused_qwen4_decode(module):
        hooked = getattr(vars(forward).get("_hyper_connection"), "func", None) is decode._qwen4_decode_read
        if reason == "late":   # replaced while the scope is open
            vars(forward)["_hyper_connection"] = foreign
        for _ in range(2):
            _assert_same(forward._hyper_connection(target, x), expected)
    left = vars(forward).pop("_hyper_connection", None) if reason == "late" else vars(forward).get("_hyper_connection")
    assert left is (foreign if reason in ("foreign", "late") else None)
    assert hooked == (reason in ("outside", "differs", "late", "dtype", "verified", "dense", "ordered"))
    assert len(log) == {"differs": 2, "verified": 4, "dense": 4, "ordered": 4}.get(reason, 0)
    assert ("differs from the version" in caplog.text) == (reason in ("body", "patched", "rebound"))
    assert caplog.text.count("differs from mlx-vlm's") == (reason == "differs")


@_needs_qwen4
@_needs_stream
@pytest.mark.parametrize("bounded", [True, False])
def test_qwen4_stream_read_serves_rows_a_fast_verify_lane_holds(bounded, monkeypatch):
    mx.random.seed(0)
    module, forward, kernels, seen = _stream_read(), qwen4._QWEN4_BATCH_INVARIANT_FORWARD, decode._qwen4_stream_kernels(), []
    x = mx.random.normal((1, 6, 10240)).astype(mx.bfloat16)
    expected = forward._hyper_connection(module, x)
    for name, value in (("_QWEN4_STREAM_VERDICTS", {}), ("_QWEN4_PREFILL_VERDICTS", {}),
                        ("_qwen4_stream_kernels", lambda: (kernels[0], lambda **kw: seen.append(1) or kernels[1](**kw)))):
        monkeypatch.setattr(decode, name, value)
    if not bounded:
        monkeypatch.setattr(decode, "_qwen4_stream_matches", lambda *a: False)
    log = []
    _logged_decode_kernels(monkeypatch, log)
    with decode.fused_qwen4_decode(module, _modules = [("attn_hyper_connection", module)]):
        for key in ("_unsloth_lane_qmm", "_unsloth_lane_verify_scopes"):
            monkeypatch.setitem(vars(module.input_mix_weight_down), key, 1)
        actual = forward._hyper_connection(module, x)
        launched = bool(seen)
        singles = [forward._hyper_connection(module, x[:, i:i + 1]) for i in range(6)] if bounded else None
    _assert_same(actual, tuple(mx.concatenate([o[j] for o in singles], 1) for j in range(3)) if bounded else expected)
    assert launched == bounded and not log


@_needs_qwen4
@pytest.mark.parametrize("removed", ["residual", "linear"])
def test_qwen4_decode_scope_stays_native_when_a_pinned_name_is_gone(removed, monkeypatch):
    # A drifted mlx-vlm without one of these names fails the contract; opening the scope must not raise.
    module, forward = _qwen4_read(), qwen4._QWEN4_BATCH_INVARIANT_FORWARD
    for name, value in (("_QWEN4_PREFILL_VERDICTS", {}), ("_QWEN4_DECODE_BINDINGS", [None]), ("_CONTRACT_MISSES", set())):
        monkeypatch.setattr(decode, name, value)
    if removed == "residual":
        monkeypatch.delattr(qwen4, "Qwen4ExpGatedResidual")
    else:
        monkeypatch.delattr(next(c for c in type(forward).__mro__ if "_linear" in vars(c)), "_linear")
    with decode.fused_qwen4_decode(module):
        assert "_hyper_connection" not in vars(forward)
        assert "_unsloth_qwen4_decode_plan" not in vars(module)


@_needs_qwen4
@_needs_fast_hc
@pytest.mark.parametrize("spec", [
    dict(hidden_size = 2560, lowrank = 320, down = (4, 32), up = (4, 32), inject = (4, 32)),
    dict(hidden_size = 2560, lowrank = 320, down = (8, 64), up = (8, 64), inject = (8, 64)),
    dict(hidden_size = 2048, lowrank = 384, down = (4, 64), up = (8, 128), inject = (8, 64)),
    dict(hidden_size = 2560, lowrank = 320, down = (3, 64), up = (5, 64), inject = (3, 64)),
    dict(hidden_size = 2560, lowrank = 320, down = (2, 32), up = (6, 64), inject = (2, 32)),
])
@pytest.mark.parametrize("combine,fold,rows", [(True, False, 3), (True, True, 4), (True, True, 9), (False, False, 1)])
def test_fast_qwen4_hc_rows_fold_and_final_mix(spec, combine, fold, rows, monkeypatch):
    mx.random.seed(308); module = _stream_read(combine = combine, **spec)
    hidden = spec["hidden_size"]
    x = mx.random.normal((1, rows, 4 * hidden)).astype(mx.bfloat16)
    branch, weights = [mx.random.normal((1, rows, width)).astype(x.dtype) for width in (hidden, 4)]
    monkeypatch.setattr(decode, "_QWEN4_FAST_HC_VERDICTS", {})
    monkeypatch.setattr(decode, "_QWEN4_SG_HC_ROWS", ())  # the per-row reads; the SIMD-group tile has its own test
    with decode.fused_qwen4_decode(module, _modules = [("mlp_hyper_connection", module)]):
        plan = decode._qwen4_fast_hc_plan(module); assert plan is not None
        folded = (branch, weights, x) if fold else None
        got = plan(x, folded)
        expected_hidden = qwen4.Qwen4ExpBatchInvariantForward._inject(branch, x, weights) if fold else x
        singles = [plan(x[:, i:i + 1], tuple(t[:, i:i + 1] for t in folded) if fold else None) for i in range(rows)]
        if combine:
            _equal(got[1], expected_hidden)
            normed = decode._qwen4_hc_norm(expected_hidden, module.hc_norm.weight, hidden, module.hc_norm.eps)
            fp32 = lambda p, t: mx.quantized_matmul(t.astype(mx.float32), p.weight, p.scales.astype(mx.float32), p.biases.astype(mx.float32), transpose = True, group_size = p.group_size, bits = p.bits)
            projected = fp32(module.block_inject_weight, normed)
            activation = nn.silu(fp32(module.input_mix_weight_down, normed) / 4).astype(x.dtype)
            gates = mx.sigmoid(fp32(module.input_mix_weight_up, activation))
            mixed = (gates * normed.astype(mx.float32)).reshape(1, rows, 4, hidden).mean(axis = 2)
            assert bool(mx.allclose(got[0].astype(mx.float32), mixed, atol = 0.01, rtol = 0.02).item())
            assert bool(mx.allclose(got[2].astype(mx.float32), 2 * mx.sigmoid(projected / 4), atol = 0.008, rtol = 0.008).item())
            for part in range(3): _equal(got[part], mx.concatenate([value[part] for value in singles], axis = 1))
            assert bool(mx.all((got[2] >= 0) & (got[2] <= 2)).item())
        else:
            _equal(got, mx.concatenate(singles, axis = 1))
        assert bool(mx.all(mx.isfinite(got[0] if combine else got)).item())
        if rows > 1:
            assert not bool(mx.array_equal(got[0][:, 0], got[0][:, -1]).item())


@_needs_qwen4
@pytest.mark.parametrize("staged", [False, True])
def test_fast_qwen4_hc_attention_tail(monkeypatch, staged):
    if not decode.nax.nax_available():
        pytest.skip("requires Metal tensor units")
    # The verify entry must open a staging window here, or the fold below is unreachable.
    assert decode._staged_submit_window() or decode.mx.__version__ not in decode.nax.MLX_DISPATCH_VERSIONS
    module = _stream_read(hidden_size = 2048, lowrank = 256, quant = (8, 64))
    module.input_mix_weight_down._unsloth_lane_verify_scopes = 1
    modules, events = [("attn_hyper_connection", module)], []
    forward = qwen4._QWEN4_BATCH_INVARIANT_FORWARD
    monkeypatch.setattr(decode, "_fast_verify_held", lambda model: True)
    monkeypatch.setattr(decode, "_VERIFY_STATE", SimpleNamespace(lane = True, serving = True))
    monkeypatch.setattr(decode.offload, "STAGED_FILLS", SimpleNamespace(plain_step = False, submit_after = int(staged)))
    monkeypatch.setattr(decode, "_submit", lambda *args: events.append(args))
    x, branch, weights = [mx.random.normal((1, 4, n)).astype(mx.bfloat16) for n in (8192, 2048, 4)]
    with decode.fused_qwen4_decode(module, _modules = modules), decode.fast_qwen4_hc(module, _modules = modules):
        read = module._unsloth_qwen4_fast_hc_plan
        monkeypatch.setitem(vars(module), "_unsloth_qwen4_fast_hc_plan", lambda v, f: events.append(f) or read(v, f))
        injected = forward._inject(branch, x, weights)
        decode._HELD_MX.async_eval(injected)
        _assert_same(forward._hyper_connection(module, injected), read(injected, None))
        route = lambda root: [(branch, x, weights), (branch, weights, x)] if staged else [(root,), None]
        assert events == route(injected)
        # A declined read still gets the injected stream, though only its parents were submitted.
        monkeypatch.setitem(vars(module), "_unsloth_qwen4_fast_hc_plan", lambda v, f: events.append(f))
        injected = forward._inject(branch, x, weights)
        decode._HELD_MX.async_eval(injected)
        _assert_same(forward._hyper_connection(module, injected), module._unsloth_qwen4_decode_plan.bounded(module, injected, None))
        assert events[2:] == route(injected)


@_needs_qwen4
@_needs_fast_hc
@pytest.mark.parametrize("batch,rows,streams", [(1, 1, 4), (1, 3, 4), (1, 3, 2), (4, 1, 2)])
def test_fast_qwen4_hc_scope_owns_only_lane_calls(monkeypatch, batch, rows, streams):
    module = _stream_read(lowrank = 320); forward = qwen4._QWEN4_BATCH_INVARIANT_FORWARD
    x = mx.random.normal((batch, rows, 10240)).astype(mx.bfloat16)
    monkeypatch.setattr(decode, "_fast_verify_held", lambda model: True)
    monkeypatch.setattr(decode._VERIFY_STATE, "lane", False, raising = False)
    second, outsider = [_stream_read(lowrank = 320) for _ in range(2)]
    for owner in (module, second): owner.input_mix_weight_down._unsloth_lane_verify_scopes = 1
    modules = [("other", nn.Linear(2, 2)), ("mlp_hyper_connection", module), ("second_hc", second), ("duplicate", module)]
    with decode.fused_qwen4_decode(module, _modules = modules):
        held = forward._hyper_connection
        expected = held(module, x)
        monkeypatch.setattr(decode, "_fast_verify_held", lambda model: False)
        with decode.fast_qwen4_hc(module, _modules = modules):
            assert forward._hyper_connection is held
        monkeypatch.setattr(decode, "_fast_verify_held", lambda model: True)
        with decode.fast_qwen4_hc(module, _modules = modules):
            assert forward._hyper_connection.func is decode._qwen4_fast_hc_read
            with decode.fused_qwen4_decode(outsider, _modules = [("other_hc", outsider)]):
                assert "_unsloth_qwen4_decode_plan" in vars(outsider)
                _assert_same(forward._hyper_connection(outsider, x), outsider._unsloth_qwen4_decode_plan.bounded(outsider, x, None))
            for name in ("_inject", "_hyper_connection"):
                with monkeypatch.context() as patch:
                    patch.setattr(forward, name, lambda *args: None)
                    with decode.fused_qwen4_decode(outsider, _modules = [("other_hc", outsider)]):
                        assert "_unsloth_qwen4_decode_plan" not in vars(outsider)
            _assert_same(forward._hyper_connection(module, x), expected)
            monkeypatch.delattr(decode._VERIFY_STATE, "lane")
            _assert_same(forward._hyper_connection(module, x), expected)
            monkeypatch.setattr(decode._VERIFY_STATE, "lane", True, raising = False)
            _assert_same(forward._hyper_connection(module, x), module._unsloth_qwen4_fast_hc_plan(x, None))
            branch, weights = mx.ones((batch, rows, 10240 // streams), x.dtype), mx.full((batch, rows, streams), 0.5, x.dtype)
            injected = forward._inject(branch, x, weights)
            base_plan = module._unsloth_qwen4_fast_hc_plan
            def checked(value, folded):
                assert folded is None or folded[1].shape[-1] == module.hc_count
                return base_plan(value, folded)
            vars(module)["_unsloth_qwen4_fast_hc_plan"] = checked
            _assert_same(forward._hyper_connection(module, injected), base_plan(injected, (branch, weights, x) if streams == 4 else None))
            vars(module)["_unsloth_qwen4_fast_hc_plan"] = base_plan
            with decode.fast_qwen4_hc(module, _modules = modules):
                assert module._unsloth_qwen4_fast_hc_scopes == 2
                actual = forward._hyper_connection(module, x)
                _assert_same(actual, module._unsloth_qwen4_fast_hc_plan(x, None))
            assert module._unsloth_qwen4_fast_hc_scopes == 1
        assert forward._hyper_connection is held
        assert "_unsloth_qwen4_fast_hc_plan" not in vars(module)
        _assert_same(held(module, x), expected)


@_needs_qwen4
@_needs_fast_hc
@pytest.mark.parametrize("bad", [float("nan"), -1.0, 3.0])
def test_fast_qwen4_hc_failed_probe_keeps_fallback(bad, monkeypatch):
    module = _stream_read(lowrank = 320); x = mx.zeros((1, 3, 10240), mx.bfloat16)
    monkeypatch.setattr(decode, "_QWEN4_FAST_HC_VERDICTS", {})
    with decode.fused_qwen4_decode(module, _modules = [("mlp_hyper_connection", module)]):
        failed = lambda **kw: [mx.full(shape, bad, dtype) for shape, dtype in zip(kw["output_shapes"], kw["output_dtypes"])]
        monkeypatch.setattr(decode, "_qwen4_fast_hc_kernel", lambda: failed)
        plan = decode._qwen4_fast_hc_plan(module)
        assert plan(x, None) is None and plan(x, None) is None
        assert list(decode._QWEN4_FAST_HC_VERDICTS.values()) == [False]


@_needs_qwen4
@_needs_fast_hc
@pytest.mark.parametrize("kind", ["training", "dtype", "layout", "g_align", "lr_align", "quant", "scope", "tgp", "tiles"])
def test_fast_qwen4_hc_rejects_unsupported_plans(monkeypatch, kind):
    module = _stream_read(hidden_size = 1280 if kind == "g_align" else 2560, lowrank = {"tgp": 960, "tiles": 192}.get(kind, 320), down = (8, 64) if kind == "tgp" else (4, 32)); modules = [("hc", module)]
    with decode.fused_qwen4_decode(module, _modules = modules):
        if kind == "training": module.train()
        if kind == "dtype": vars(module)["_unsloth_qwen4_decode_plan"] = module._unsloth_qwen4_decode_plan._replace(dtype = mx.float16)
        if kind == "layout": module.hidden_size = 1280
        if kind == "g_align": vars(module)["_unsloth_qwen4_decode_plan"] = module._unsloth_qwen4_decode_plan._replace(bounded = lambda *a: None)
        if kind == "lr_align":
            d = nn.Linear(10240, 328, bias = False); d.set_dtype(mx.bfloat16); module.input_mix_weight_down = d.to_quantized(group_size = 32, bits = 4)
            u = module.input_mix_weight_up; u.weight, u.scales, u.biases = mx.zeros((10240, 41), mx.uint32), mx.zeros((10240, 10), mx.bfloat16), mx.zeros((10240, 10), mx.bfloat16)
        if kind == "quant": module.input_mix_weight_up.group_size = 64
        if kind == "scope": vars(module).pop("_unsloth_qwen4_decode_plan")
        if kind == "tiles":
            assert module._unsloth_qwen4_decode_plan.bounded is not None
            monkeypatch.setattr(decode, "_qwen4_wide_hc_kernels", lambda: None)
        assert decode._qwen4_fast_hc_plan(module) is None


@_needs_qwen4
@_needs_fast_hc
@pytest.mark.parametrize("shape,dtype", [((1, 0, 10240), mx.bfloat16), ((1, 10, 10240), mx.bfloat16), ((1, 1, 5120), mx.bfloat16), ((1, 10240), mx.bfloat16), ((1, 1, 10240), mx.float16)])
def test_fast_qwen4_hc_unexpected_inputs_keep_native(monkeypatch, shape, dtype):
    down = SimpleNamespace(_unsloth_lane_verify_scopes = 1)
    module = SimpleNamespace(training = False, input_mix_weight_down = down, _unsloth_qwen4_fast_hc_plan = lambda *a: pytest.fail("unexpected fast read"))
    forward = SimpleNamespace(_unsloth_qwen4_fast_hc_native = lambda *a: "native")
    monkeypatch.setattr(decode._VERIFY_STATE, "lane", True, raising = False)
    assert decode._qwen4_fast_hc_read(forward, module, mx.zeros(shape, dtype)) == "native"


@_needs_qwen4
@_needs_wide_hc
@pytest.mark.parametrize("spec", [
    dict(hidden_size = 2560, lowrank = 320, down = (4, 32), up = (4, 32), inject = (4, 32)),
    dict(hidden_size = 2560, lowrank = 320, down = (8, 64), up = (8, 64), inject = (8, 64)),
    dict(hidden_size = 2048, lowrank = 384, down = (4, 64), up = (8, 128), inject = (4, 64)),
    dict(hidden_size = 2560, lowrank = 320, down = (3, 64), up = (5, 64), inject = (3, 64)),
    dict(hidden_size = 2560, lowrank = 320, down = (2, 32), up = (6, 64), inject = (2, 32)),
])
@pytest.mark.parametrize("combine,fold,rows", [(True, False, 6), (True, True, 8), (True, True, 10), (True, False, 16), (False, False, 10), (True, True, 21), (True, True, 32)])
def test_fast_qwen4_hc_wide_rows_fold_and_reverse(spec, combine, fold, rows, monkeypatch):
    mx.random.seed(409); module = _stream_read(combine = combine, **spec); hidden = spec["hidden_size"]
    x = mx.random.normal((1, rows, 4 * hidden)).astype(mx.bfloat16)
    branch, weights = [mx.random.normal((1, rows, w)).astype(x.dtype) for w in (hidden, 4)]
    monkeypatch.setattr(decode, "_QWEN4_FAST_HC_VERDICTS", {})
    monkeypatch.setattr(decode.nax, "_nax_gpu", lambda: rows < 10)
    monkeypatch.setattr(decode, "_qwen4_tiled_hc_kernels", lambda: None)  # the stock wide kernel, which tiled rows replace on tensor units
    monkeypatch.setattr(decode, "_QWEN4_SG_HC_ROWS", ())  # and the SIMD-group tile replaces elsewhere
    with decode.fused_qwen4_decode(module, _modules = [("mlp_hyper_connection", module)]):
        plan = decode._qwen4_fast_hc_plan(module); assert plan is not None
        folded = (branch, weights, x) if fold else None
        got, rev = plan(x, folded), plan(x[:, ::-1], tuple(t[:, ::-1] for t in folded) if fold else None)
        expected_hidden = qwen4.Qwen4ExpBatchInvariantForward._inject(branch, x, weights) if fold else x
        normed = decode._qwen4_hc_norm(expected_hidden, module.hc_norm.weight, hidden, module.hc_norm.eps)
        fp32 = lambda p, t: mx.quantized_matmul(t.astype(mx.float32), p.weight, p.scales.astype(mx.float32), p.biases.astype(mx.float32), transpose = True, group_size = p.group_size, bits = p.bits)
        mixed = (mx.sigmoid(fp32(module.input_mix_weight_up, nn.silu(fp32(module.input_mix_weight_down, normed) / 4).astype(x.dtype))) * normed.astype(mx.float32)).reshape(1, rows, 4, hidden).mean(axis = 2)
        gm, rm = (got[0], rev[0]) if combine else (got, rev)
        assert bool(mx.all(mx.isfinite(gm)).item()) and bool(mx.all(mx.isfinite(rm)).item())
        assert bool(mx.allclose(gm.astype(mx.float32), mixed, atol = 0.015, rtol = 0.02).item())
        assert bool(mx.allclose(rm[:, ::-1].astype(mx.float32), gm.astype(mx.float32), atol = 0.015, rtol = 0.02).item())
        assert not bool(mx.array_equal(gm[:, 0], gm[:, -1]).item()) and not bool(mx.array_equal(gm[:, 1], gm[:, -2]).item())
        if combine:
            _equal(got[1], expected_hidden); _equal(rev[1][:, ::-1], got[1]); _equal(rev[2][:, ::-1], got[2])
            assert bool(mx.allclose(got[2].astype(mx.float32), 2 * mx.sigmoid(fp32(module.block_inject_weight, normed) / 4), atol = 0.008, rtol = 0.008).item())
            assert bool(mx.all((got[2] >= 0) & (got[2] <= 2)).item())


@_needs_qwen4
@_needs_wide_hc
@pytest.mark.parametrize("bits", [4, 8])
def test_repacking_a_qwen4_target_keeps_its_fused_hyperconnection(bits, monkeypatch):
    root = nn.Module(); root.first, root.hc = [_stream_read(lowrank = 256, hidden_size = 2048, down = (bits, 64)) for _ in range(2)]
    module = root.hc
    root.out = nn.QuantizedLinear(4096, 2048, bias = False, group_size = 64, bits = bits)
    root.set_dtype(mx.bfloat16); root.eval().freeze(); mx.eval(root.parameters())
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
    monkeypatch.setattr(decode, "_lane_coverage", lambda *a: (None, qwen4.Qwen4ExpBatchInvariantForward, [root], [root.first.input_mix_weight_down, module.input_mix_weight_down, root.out]))
    monkeypatch.setattr(decode, "_fast_verify_held", lambda model: True)
    decode.repack.repack_target(root)
    assert type(root.out) is not nn.QuantizedLinear and type(root.first.input_mix_weight_down) is nn.QuantizedLinear
    module.input_mix_weight_down._unsloth_lane_verify_scopes = 1
    modules = [("mlp_hyper_connection", module)]
    with decode.fused_qwen4_decode(module, _modules = modules), decode.fast_qwen4_hc(module, _modules = modules):
        assert {"_unsloth_qwen4_decode_plan", "_unsloth_qwen4_fast_hc_plan"} <= vars(module).keys()


def test_repack_target_leaves_hyperconnection_down_projections_stock(monkeypatch):
    repack = decode.repack
    root, hyper, planned = nn.Module(), nn.Module(), []
    hyper.input_mix_weight_down, hyper.input_mix_weight_up = nn.Linear(4, 4), nn.Linear(4, 4)
    root.hyper, root.out = hyper, nn.Linear(4, 4)
    covered = [hyper.input_mix_weight_down, root.out]
    for owner, name, value in (
        (decode, "_fast_verify_state", {}), (decode, "invalidate_inference_scopes", None),
        (decode, "_release_kept_moe_plans", None), (decode, "_lane_coverage", (None, None, [root], covered)),
        (decode, "_resolved_bindings", ()), (repack, "_target_repackable", True), (repack, "verify_compatible", True),
        (repack.nax, "nax_available", True), (repack.nax, "kernel_probe_passed", True),
        (repack, "_publication_groups", ()), (repack, "_served_widths", ()), (repack, "_warm_nax_prefill", None),
        (repack, "_plan_batched_member", None),
    ):
        monkeypatch.setattr(owner, name, lambda *args, _value = value, **kwargs: _value)
    monkeypatch.setattr(repack, "_repack_one", lambda projection, *args, **kwargs: planned.append(projection))
    repack.repack_target(root)
    assert len(planned) == 1 and planned[0] is root.out


@_needs_qwen4
@_needs_wide_hc
def test_fast_qwen4_hc_wide_up_keeps_batch_rows(monkeypatch):
    module = _stream_read(hidden_size = 2048, lowrank = 256, down = (8, 64), up = (8, 64), inject = (8, 64))
    norm, up = decode._qwen4_wide_hc_kernels()
    calls = []

    def compare_up(**options):
        simdgroups = dict(options["template"])["NSG"]
        calls.append(simdgroups)
        actual = up(**options)
        template = [(name, 8 if name == "NSG" else value) for name, value in options["template"]]
        baseline = up(**dict(options, template = template, threadgroup = (256, 1, 1)))
        _assert_same(actual, baseline)
        return actual

    monkeypatch.setattr(decode, "_qwen4_wide_hc_kernels", lambda: (norm, compare_up))
    monkeypatch.setattr(decode, "_QWEN4_SG_HC_ROWS", ())
    monkeypatch.setattr(decode, "_QWEN4_FAST_HC_VERDICTS", {})
    with decode.fused_qwen4_decode(module, _modules = [("mlp_hyper_connection", module)]):
        launch = decode._qwen4_fast_hc_plan(module)
        for width in (5, 6, 8):
            x, branch, gates = [mx.random.normal((4, width, size), key = mx.random.key(size + width)).astype(mx.bfloat16)
                                for size in (8192, 2048, 4)]
            got = launch(x, (branch, gates, x))
            reverse = launch(x[::-1, ::-1], (branch[::-1, ::-1], gates[::-1, ::-1], x[::-1, ::-1]))
            _assert_same(got, tuple(value[::-1, ::-1] for value in reverse))
    assert calls == [8, 8, 16, 16, 16, 16]


@_needs_qwen4
# Width 3072 gives each fused tile a 768-wide K slice, two passes of its normalize loop.
@pytest.mark.parametrize("rows,combine,g,bits", [
    (3, True, 2048, 8), (3, False, 2048, 8), (4, True, 2048, 8), (8, True, 2048, 8), (5, False, 2048, 8), (6, True, 3072, 8),
    (5, True, 2048, 5), (6, True, 2048, 5), (7, False, 2048, 3), (8, True, 2048, 3), (8, True, 2048, 2),
    (5, True, 2048, 6), (7, False, 2048, 6), (8, True, 2048, 6)])
def test_fast_qwen4_hc_tiled_rows(rows, combine, g, bits, monkeypatch):
    if not decode.nax.nax_available():
        pytest.skip("requires Metal tensor units")
    assert decode._qwen4_tiled_hc_kernels() is not None
    with monkeypatch.context() as disabled:
        disabled.setenv("UNSLOTH_MLX_NAX", "0")
        assert decode._qwen4_tiled_hc_kernels() is None
    mx.random.seed(811)
    module = _stream_read(combine = combine, hidden_size = g, lowrank = 256, quant = (bits, 64))
    x, branch, weights = [mx.random.normal((1, rows, w)).astype(mx.bfloat16) for w in (4 * g, g, 4)]
    dtype = mx.bfloat16 if bits in (6, 8) else mx.float32
    fired, outs = [], []
    project = decode._qwen4_tiled_hc_fused_project
    def counted_project(x, *args):
        fired.append(x.size // x.shape[-1])
        with monkeypatch.context() as no_fill:
            no_fill.setattr(mx, "zeros", lambda *_, **__: pytest.fail("a fused HC read built its own unused operand"))
            return project(x, *args)

    monkeypatch.setattr(decode, "_qwen4_tiled_hc_fused_project", counted_project)
    kernels, launches = decode._qwen4_tiled_hc_kernels(), []
    def up_kernel(**kw):
        template = dict(kw["template"])
        launches.append((template["COLUMNS"], template["TILE_ROWS"], kw["grid"][0] // 128))
        up_kernel.normed = kw["inputs"][5]
        return kernels[1](**kw)

    monkeypatch.setattr(decode, "_qwen4_tiled_hc_kernels", lambda: (kernels[0], up_kernel, *kernels[2:]))
    monkeypatch.setattr(decode, "_QWEN4_FAST_HC_VERDICTS", {})
    with decode.fused_qwen4_decode(module, _modules = [("mlp_hyper_connection", module)]):
        run = decode._qwen4_fast_hc_plan(module)
        for block, residual, gates in ((x, branch, weights), (x[:, ::-1], branch[:, ::-1], weights[:, ::-1])):
            # The folded residual comes from the tuple, not from the read's own input.
            out = run(mx.zeros_like(block) if combine else block, (residual, gates, block) if combine else None)
            outs.append(out if combine else (out,))
            hidden = qwen4.Qwen4ExpBatchInvariantForward._inject(residual, block, gates) if combine else block
            normed = decode._qwen4_hc_norm(hidden.astype(dtype), module.hc_norm.weight.astype(dtype), g, module.hc_norm.eps).astype(mx.float32)
            assert up_kernel.normed.dtype == dtype and (dtype == mx.bfloat16 or mx.allclose(up_kernel.normed, normed).item())
            def affine(p, value):
                return mx.quantized_matmul(value, p.weight, p.scales.astype(mx.float32), p.biases.astype(mx.float32),
                                           transpose = True, group_size = 64, bits = bits)
            up = affine(module.input_mix_weight_up, nn.silu(affine(module.input_mix_weight_down, normed) / 4))
            expected = (normed * mx.sigmoid(up)).reshape(1, rows, 4, g).mean(axis = 2)
            mixed = out[0] if combine else out
            assert mixed.shape == (1, rows, g)
            assert mx.allclose(mixed.astype(mx.float32), expected, atol = 0.015, rtol = 0.02).item()
            if combine:
                _equal(out[1], hidden)
                inject = 2 * mx.sigmoid(affine(module.block_inject_weight, normed) / 4)
                assert out[2].shape == (1, rows, 4)
                assert mx.allclose(out[2].astype(mx.float32), inject, atol = 0.008, rtol = 0.008).item()
        assert launches == [(16, 8, g // 16)] * 2   # one 8-row tile through eight rows, 16-column up tiles
        with monkeypatch.context() as original:
            original.setattr(decode, "_qwen4_tiled_hc_padded_rows", lambda rows: 16)
            original.setattr(decode, "_qwen4_tiled_hc_fused_project", project)
            baseline = run(x, (branch, weights, x) if combine else None)
        for got, expected in zip(outs[0], baseline if combine else (baseline,), strict = True):
            _equal(got, expected)
        with monkeypatch.context() as wide:   # 16-column up tiles keep each output's dot product: the 32-column bits
            wide.setattr(decode, "_QWEN4_TILED_HC_UP_COLUMNS", 32)
            wide.setattr(decode, "_qwen4_tiled_hc_fused_project", project)
            columns32 = run(x, (branch, weights, x) if combine else None)
        for got, expected in zip(outs[0], columns32 if combine else (columns32,), strict = True):
            _equal(got, expected)
    assert fired == [rows, rows]
    for got, rev in zip(*outs):
        _equal(rev[:, ::-1], got)


@_needs_qwen4
@pytest.mark.parametrize("combine,fold", [(True, True), (True, False), (False, False)])
def test_fast_qwen4_hc_simdgroup_tile_rows(combine, fold, monkeypatch):
    if decode._qwen4_sg_hc_kernels() is None:
        pytest.skip("requires a SIMD-group GPU without tensor units")
    mx.random.seed(911)
    project, fired, tile_rows = decode._qwen4_sg_hc_project, [], decode._QWEN4_SG_HC_ROWS
    monkeypatch.setattr(decode, "_qwen4_sg_hc_project", lambda x, *args: fired.append(x.size // x.shape[-1]) or project(x, *args))
    monkeypatch.setattr(decode, "_QWEN4_FAST_HC_VERDICTS", {})
    module = _stream_read(combine = combine, hidden_size = 2048, lowrank = 256, quant = (8, 64))
    affine = lambda p, v: mx.quantized_matmul(v, p.weight, p.scales.astype(mx.float32), p.biases.astype(mx.float32),
                                              transpose = True, group_size = 64, bits = 8)
    with decode.fused_qwen4_decode(module, _modules = [("mlp_hyper_connection", module)]):
        run = decode._qwen4_fast_hc_plan(module)
        assert run._max_rows == 32
        for shape in ((1, 5), (1, 6), (1, 8), (1, 13), (1, 32), (2, 8), (4, 3)):
            rows = shape[0] * shape[1]
            x, branch, weights = [mx.random.normal((*shape, w)).astype(mx.bfloat16) for w in (8192, 2048, 4)]
            # Rotating the flattened rows by 3 moves them across 8-row blocks and sequences.
            rot = lambda t, n = 3: mx.concatenate([t.reshape(rows, -1)[n:], t.reshape(rows, -1)[:n]])[None]
            folded = lambda f: (f(branch), f(weights), f(x)) if fold else None
            got, moved = run(x, folded(lambda t: t)), run(rot(x), folded(rot))
            hidden = qwen4.Qwen4ExpBatchInvariantForward._inject(branch, x, weights) if fold else x
            normed = decode._qwen4_hc_norm(hidden, module.hc_norm.weight, 2048, module.hc_norm.eps).astype(mx.float32)
            up = affine(module.input_mix_weight_up, nn.silu(affine(module.input_mix_weight_down, normed) / 4))
            expected = (normed * mx.sigmoid(up)).reshape(*shape, 4, 2048).mean(axis = 2)
            mixed = got[0] if combine else got
            assert mixed.shape == (*shape, 2048)
            assert mx.allclose(mixed.astype(mx.float32), expected, atol = 0.015, rtol = 0.02).item()
            for part, back in zip(got if combine else (got,), moved if combine else (moved,)):
                _equal(rot(back, rows - 3), part.reshape(1, rows, -1))
            if combine:
                _equal(got[1], hidden)
                inject = 2 * mx.sigmoid(affine(module.block_inject_weight, normed) / 4)
                assert mx.allclose(got[2].astype(mx.float32), inject, atol = 0.008, rtol = 0.008).item()
        assert fired == [6, 6, 8, 8, 13, 13, 32, 32, 16, 16, 12, 12]
        fired.clear()
        monkeypatch.setattr(decode, "_QWEN4_SG_HC_ROWS", (8,))
        run(mx.random.normal((1, 6, 8192)).astype(mx.bfloat16), None)
        assert fired == []
    # At rank 640 the wide plan stops at 16 rows; the tile still serves the rest.
    monkeypatch.setattr(decode, "_QWEN4_SG_HC_ROWS", tile_rows)
    wide_rank = _stream_read(combine = combine, hidden_size = 2560, lowrank = 640, quant = (8, 64))
    with decode.fused_qwen4_decode(wide_rank, _modules = [("mlp_hyper_connection", wide_rank)]):
        run = decode._qwen4_fast_hc_plan(wide_rank)
        assert run._max_rows == 32 and run(mx.random.normal((1, 24, 10240)).astype(mx.bfloat16), None) is not None
        assert fired == [24]


@_needs_qwen4
@pytest.mark.parametrize("bits", [5, 8])
def test_tiled_hc_down_weights_follow_source_replacement(bits):
    down = nn.QuantizedLinear(256, 32, bias = False, group_size = 64, bits = bits)
    packed = decode._qwen4_tiled_hc_down_operands(down)
    assert decode._qwen4_tiled_hc_down_operands(down) is packed
    _equal(packed[0][1, 3, 3], down.weight[19, 6 * bits:8 * bits])
    down.biases = down.biases + 1
    refreshed = decode._qwen4_tiled_hc_down_operands(down)
    assert refreshed is not packed
    _equal(refreshed[2][1, 3, 3:4], down.biases[19:20, 3])


@_needs_qwen4
def test_fast_qwen4_hc_tiled_route_gates(monkeypatch):
    with pytest.raises(ValueError, match = "at most 8 rows"):
        decode._qwen4_tiled_hc_project(mx.zeros((1, 16, 8192), mx.bfloat16), None, None, None, True, None, 9)
    with pytest.raises(ValueError, match = "at most 8 rows"):
        decode._qwen4_tiled_hc_fused_project(mx.zeros((1, 9, 8192), mx.bfloat16), None, None, None, None, None, None, None)
    if not decode.nax.nax_available():
        pytest.skip("requires Metal tensor units")
    mx.random.seed(812)
    fired, fused, three = [], decode._qwen4_tiled_hc_fused_project, decode._qwen4_tiled_hc_project
    monkeypatch.setattr(decode, "_qwen4_tiled_hc_fused_project", lambda x, *args: fired.append(("fused", x.shape[1])) or fused(x, *args))
    monkeypatch.setattr(decode, "_qwen4_tiled_hc_project", lambda *args: fired.append(("three", args[-1])) or three(*args))
    monkeypatch.setattr(decode, "_QWEN4_FAST_HC_VERDICTS", {})
    cases = (
        (dict(quant = (8, 64)), [(1, n) for n in (2, *range(4, 10))] + [(2, 4)], [("fused", n) for n in range(4, 9)]),
        *((dict(quant = (bits, 64)), [(1, n) for n in range(2, 10)] + [(2, 4)], [("fused", n) for n in range(5, 9)]) for bits in (6, 5, 3, 2)),
        *((dict(quant = quant), [(1, 5), (1, 6)], []) for quant in ((4, 64), (5, 32), (5, 128))),
        (dict(quant = (3, 64), inject = (5, 64)), [(1, 6)], []),
        (dict(down = (5, 64), up = (3, 64), inject = (5, 64)), [(1, 6)], []),
        (dict(quant = (5, 64), lowrank = 384), [(1, 6)], []),
        (dict(quant = (5, 64), hidden_size = 3072), [(1, 6)], []),
        (dict(quant = (5, 64), norm = mx.float32), [(1, 6)], []),
        (dict(down = (8, 64), up = (8, 64), inject = (4, 64)), [(1, 4)], [("three", 4)]),  # fused injection is 8-bit
        (dict(quant = (8, 64), lowrank = 384), [(1, 4)], [("three", 4)]),  # 24 tiles split K across streams
        (dict(quant = (8, 64), norm = mx.float32), [(1, 4)], [("three", 4)]),  # the fused tile reads a bf16 norm
    )
    for spec, shapes, routes in cases:
        module = _stream_read(**{"hidden_size": 2048, "lowrank": 256, **{k: v for k, v in spec.items() if k != "norm"}})
        if "norm" in spec:
            module.hc_norm.weight = module.hc_norm.weight.astype(spec["norm"])
        fired.clear()
        with decode.fused_qwen4_decode(module, _modules = [("mlp_hyper_connection", module)]):
            run = decode._qwen4_fast_hc_plan(module)
            assert not routes or run._min_rows <= routes[0][1]
            for batch, rows in shapes:
                entered = len(fired)
                out = run(mx.random.normal((batch, rows, 4 * module.hidden_size)).astype(mx.bfloat16), None)
                assert len(fired) == entered or out is not None
        assert fired == routes
    # A failed fused probe falls back to the three-launch route, also for the same shape.
    monkeypatch.setattr(decode, "_QWEN4_FAST_HC_VERDICTS", {})
    monkeypatch.setattr(decode, "_qwen4_tiled_hc_fused_project", lambda x, *args: fired.append(("fused", x.shape[1])) or tuple(v if v is None else v * mx.nan for v in fused(x, *args)))
    module = _stream_read(hidden_size = 2048, lowrank = 256, quant = (8, 64))
    with decode.fused_qwen4_decode(module, _modules = [("mlp_hyper_connection", module)]):
        run = decode._qwen4_fast_hc_plan(module)
        for norm in (mx.bfloat16, mx.bfloat16, mx.float32):  # the norm dtype is read at each launch
            module.hc_norm.weight = module.hc_norm.weight.astype(norm)
            fired.clear()
            out = run(mx.random.normal((1, 4, 8192)).astype(mx.bfloat16), None)
            assert out is not None and all(bool(mx.all(mx.isfinite(v)).item()) for v in (out if isinstance(out, tuple) else (out,)))
            assert fired[-1] == ("three", 4)
    # A failed 5-bit tile is tried once. Then five rows are left to the caller, and six take the wide read.
    fired.clear()
    module = _stream_read(hidden_size = 2048, lowrank = 256, quant = (5, 64))
    with decode.fused_qwen4_decode(module, _modules = [("mlp_hyper_connection", module)]):
        run = decode._qwen4_fast_hc_plan(module)
        served = [run(mx.random.normal((1, rows, 8192)).astype(mx.bfloat16), None) is not None for rows in (5, 5, 6, 6)]
    assert served == [False, False, True, True] and fired == [("fused", 5), ("fused", 6)]


@pytest.mark.parametrize("failure", ["wrong_anchor", "launch", "eval", "stale"])
def test_draft_chain_verdict_disables_after_a_failure(monkeypatch, failure):
    monkeypatch.setattr(decode, "_DRAFT_CHAIN_VERDICTS", {})
    monkeypatch.setattr(decode, "_DRAFT_CHAIN_OFF", False)
    draft, target = mx.array([[3, 7, 5]]), mx.array([3, 7, 4, 8], mx.uint32)
    accept = decode._draft_chain_accept
    raw_eval = mx.eval
    calls = []

    def bad(drafts, chosen, length, nonce):
        calls.append(length)
        if failure == "launch":
            raise RuntimeError("Metal library failed to build")
        retained, anchor, echo = accept(drafts, chosen, length, nonce)
        if failure == "eval":
            def reject(*outputs):
                if any(x is retained for x in outputs):
                    raise RuntimeError(decode._FAILED_BUFFER)
                return raw_eval(*outputs)
            monkeypatch.setattr(mx, "eval", reject)
        return retained, anchor + (failure == "wrong_anchor"), echo + (failure == "stale")

    if failure in ("eval", "stale"):
        retained, anchor = decode._checked_draft_chain_accept(draft, target, 3)
        assert (retained.item(), anchor.item()) == (3, 4)
    monkeypatch.setattr(decode, "_draft_chain_accept", bad)
    if failure == "eval":
        with pytest.raises(RuntimeError, match = "Command buffer"):
            decode._checked_draft_chain_accept(draft, target, 3)
        return
    assert decode._checked_draft_chain_accept(draft, target, 3) is decode._checked_draft_chain_accept(draft[:, ::-1], target[::-1], 2) is None and calls == [3]


def test_draft_chain_accept_matches_the_prefix_and_retained_position(monkeypatch):
    monkeypatch.setattr(decode, "_DRAFT_CHAIN_VERDICTS", {})
    draft = mx.array([[83, 19, 24, 24, 37, 5, 6, 7]], mx.int32)
    for proposed, chosen, length, expected in (
        (draft[:, :5], [2, 19, 24, 24, 37, 71], 5, (1, 2)),
        (draft[:, :5], [83, 19, 72, 24, 37, 71], 5, (3, 72)),
        (draft[:, 4::-1], [37, 24, 24, 19, 83, 41], 5, (6, 41)),
        (draft[:, 4::-1], [37, 24, 24], 2, (3, 24)),
        (draft[:, :7], [83, 19, 24, 24, 37, 5, 6, 9], 7, (8, 9)),
        (draft, [83, 19, 24, 24, 37, 5, 6, 7, 9], 8, (9, 9)),
    ):
        retained, anchor = decode._checked_draft_chain_accept(proposed, mx.array(chosen, mx.uint32), length)
        assert (retained.item(), anchor.item(), retained.dtype, anchor.dtype) == (*expected, mx.uint32, mx.uint32)
    assert len(decode._DRAFT_CHAIN_VERDICTS) == 3
    with mx.stream(mx.cpu): assert decode._checked_draft_chain_accept(draft[:, :5], mx.array([2, 19], mx.uint32), 1) is None and not decode._DRAFT_CHAIN_OFF


@_needs_qwen4
@_needs_wide_hc
def test_fast_qwen4_hc_wide_crossover_and_gating(monkeypatch):
    mx.random.seed(410); module = _stream_read(lowrank = 320); forward = qwen4._QWEN4_BATCH_INVARIANT_FORWARD
    module.input_mix_weight_down._unsloth_lane_verify_scopes = 1; modules = [("mlp_hyper_connection", module)]
    monkeypatch.setattr(decode, "_QWEN4_FAST_HC_VERDICTS", {}); monkeypatch.setattr(decode, "_fast_verify_held", lambda m: True)
    real_norm, real_up = decode._qwen4_wide_hc_kernels(); calls = []
    spy_up = lambda **kw: (calls.append(dict(kw["template"])["ROWS_TOTAL"]), real_up(**kw))[1]
    monkeypatch.setattr(decode, "_qwen4_wide_hc_kernels", lambda: (real_norm, spy_up))
    with decode.fused_qwen4_decode(module, _modules = modules):
        with monkeypatch.context() as p:
            p.setattr(decode.nax, "_nax_gpu", lambda: True); p.setattr(decode, "_qwen4_fast_hc_kernel", lambda: None)
            with decode.fast_qwen4_hc(module, _modules = modules):
                orig = module._unsloth_qwen4_fast_hc_plan; assert (orig._min_rows, orig._max_rows) == (6, 32)
                entered = []; spy = lambda x, f: (entered.append(x.size // x.shape[-1]), orig(x, f))[1]
                spy._min_rows, spy._max_rows = orig._min_rows, orig._max_rows; vars(module)["_unsloth_qwen4_fast_hc_plan"] = spy
                p.setattr(decode._VERIFY_STATE, "lane", False, raising = False)
                forward._hyper_connection(module, mx.random.normal((1, 8, 10240)).astype(mx.bfloat16))
                p.setattr(decode._VERIFY_STATE, "lane", True, raising = False)
                for n in (5, 33): forward._hyper_connection(module, mx.random.normal((1, n, 10240)).astype(mx.bfloat16))
                assert entered == [] and calls == []
                for n in (6, 16, 32): forward._hyper_connection(module, mx.random.normal((1, n, 10240)).astype(mx.bfloat16))
                assert entered == [6, 16, 32] and calls == [6, 16, 32]
            p.setattr(decode, "_qwen4_wide_hc_kernels", lambda: None); assert decode._qwen4_fast_hc_plan(module) is None
        calls.clear()
        with monkeypatch.context() as p:
            p.setattr(decode.nax, "_nax_gpu", lambda: False)
            if decode._qwen4_fast_hc_kernel() is not None:
                with decode.fast_qwen4_hc(module, _modules = modules):
                    assert (module._unsloth_qwen4_fast_hc_plan._min_rows, module._unsloth_qwen4_fast_hc_plan._max_rows) == (1, 32)
                    p.setattr(decode._VERIFY_STATE, "lane", True, raising = False)
                    forward._hyper_connection(module, mx.random.normal((1, 9, 10240)).astype(mx.bfloat16))
                    assert calls == []
                    x2 = mx.random.normal((2, 5, 10240)).astype(mx.bfloat16); got2 = forward._hyper_connection(module, x2)
                    assert calls == [10] and got2[0].shape == (2, 5, 2560)
                    _equal(got2[0].reshape(1, 10, 2560), forward._hyper_connection(module, x2.reshape(1, 10, 10240))[0])
        for bad in (float("nan"), -1.0, 3.0):
            with monkeypatch.context() as p:
                p.setattr(decode, "_QWEN4_FAST_HC_VERDICTS", {}); p.setattr(decode.nax, "_nax_gpu", lambda: True)
                p.setattr(decode, "_qwen4_fast_hc_kernel", lambda: None); hits = [0]
                fail_up = lambda **kw: (hits.__setitem__(0, hits[0] + 1), [mx.full(s, bad, d) for s, d in zip(kw["output_shapes"], kw["output_dtypes"])])[1]
                p.setattr(decode, "_qwen4_wide_hc_kernels", lambda: (real_norm, fail_up))
                plan = decode._qwen4_fast_hc_plan(module); x6 = mx.zeros((1, 6, 10240), mx.bfloat16)
                assert plan(x6, None) is None and plan(x6, None) is None and hits[0] == 1 and list(decode._QWEN4_FAST_HC_VERDICTS.values()) == [False]
    for lowrank, ceiling in ((640, 16), (896, None)):
        big = _stream_read(lowrank = lowrank, down = (8, 64), up = (8, 64), inject = (8, 64))
        with decode.fused_qwen4_decode(big, _modules = [("hc", big)]):
            with monkeypatch.context() as p:
                p.setattr(decode.nax, "_nax_gpu", lambda: True); p.setattr(decode, "_qwen4_fast_hc_kernel", lambda: None)
                assert getattr(decode._qwen4_fast_hc_plan(big), "_max_rows", None) == ceiling


@pytest.mark.parametrize("shared", [True, False])
def test_conv_cache_tail_owns_only_selected_rows(shared):
    lfm2 = pytest.importorskip("mlx_vlm.models.lfm2.language")
    language = pytest.importorskip("mlx_vlm.models.inkling2.language", reason = "mlx-vlm < 0.8.1 has no Inkling 2") if shared else None

    args = SimpleNamespace(conv_L_cache = 3, conv_bias = False, hidden_size = 128)
    layer = language.ShortConvolution(128, 4, 1) if shared else lfm2.ShortConv(args, 0)
    if not (shared or hasattr(lfm2.ShortConv, "_convolve_projected")):
        pytest.skip("mlx-vlm < 0.6.16 has no projected LFM2 convolution")
    cache_type, slot = (language.ArraysCache, 1) if shared else (lfm2.ArraysCache, 0)
    layer.set_dtype(mx.bfloat16)
    layer.eval()
    x = mx.random.normal((2, 65, 128), key = mx.random.key(51)).astype(mx.bfloat16)
    stock, compact = cache_type(slot + 1), cache_type(slot + 1)
    expected = layer(x, cache = stock)
    stock_tail = stock[slot]
    continuation = layer(x[:, :1], cache = stock)
    with decode.compact_conv_state(layer):
        _equal(layer(x, cache = compact), expected)
        _equal(compact[slot], stock_tail)
        assert mx.get_array_buffer_size(compact[slot]) < 16384 < mx.get_array_buffer_size(stock_tail)
        _equal(layer(x[:, :1], cache = compact), continuation)
        if not shared:
            project = layer.out_proj
            def replace_slot(y):
                compact[slot] = stock_tail
                return project(y)
            layer.out_proj = replace_slot
            layer(x, cache = compact)
            assert compact[slot] is stock_tail
    assert type(layer) is (language.ShortConvolution if shared else lfm2.ShortConv)


def test_conv_tail_owners_respect_external_restore(monkeypatch):
    inkling = pytest.importorskip("mlx_vlm.models.inkling2.language", reason = "mlx-vlm < 0.8.1 has no Inkling 2")

    layer = inkling.ShortConvolution(128, 4, 0)
    layer.eval()
    before = vars(layer).copy(), dict(layer), decode._CONV_TAIL_OWNERS.copy()
    x = mx.zeros((2, 65, 128), mx.bfloat16)
    monkeypatch.setattr(mx, "take", lambda *a, **kw: pytest.fail("foreign layer compacted its cache"))
    first = decode.compact_conv_state(layer)
    first.__enter__()
    with decode.compact_conv_state(layer):
        installed = type(layer)
        first.__exit__(None, None, None)
        assert type(layer) is installed and installed is not inkling.ShortConvolution
        foreign = type("Foreign", (installed,), {})
        layer.__class__ = foreign
        with decode.compact_conv_state(layer):
            layer(x, cache = inkling.ArraysCache(1))
    assert type(layer) is foreign
    assert (vars(layer), dict(layer), decode._CONV_TAIL_OWNERS) == before
    monkeypatch.setenv("UNSLOTH_MLX_COMPACT_CONV_STATE", "0")
    with decode.compact_conv_state(layer):
        layer(x, cache = inkling.ArraysCache(1))
    monkeypatch.delenv("UNSLOTH_MLX_COMPACT_CONV_STATE")
    layer.__class__ = inkling.ShortConvolution
    with decode.compact_conv_state(layer):
        monkeypatch.setattr(inkling.ShortConvolution, "__call__", lambda self, *, alternate: alternate)
        assert layer(alternate = foreign) is foreign


@pytest.mark.parametrize(("shared", "method"), [(True, "__call__"), (False, "__call__"), (False, "_convolve_projected")])
@pytest.mark.parametrize("rebind_base", [False, True])
def test_conv_tail_owners_saved_delegate(shared, method, rebind_base, monkeypatch):
    from unittest.mock import Mock
    inkling = pytest.importorskip("mlx_vlm.models.inkling2.language", reason = "mlx-vlm < 0.8.1 has no Inkling 2") if shared else None
    lfm2 = pytest.importorskip("mlx_vlm.models.lfm2.language")

    args = SimpleNamespace(conv_L_cache = 3, conv_bias = False, hidden_size = 128)
    layer = inkling.ShortConvolution(128, 4, 0) if shared else lfm2.ShortConv(args, 0)
    if not (shared or hasattr(lfm2.ShortConv, "_convolve_projected")):
        pytest.skip("mlx-vlm < 0.6.16 has no projected LFM2 convolution")
    layer.eval()
    base = type(layer)
    x = mx.ones((2, 65, 128), mx.bfloat16)
    expected = layer(x)
    with decode.compact_conv_state(layer):
        saved = Mock(wraps = getattr(layer, method))
        def delegate(self, *args, **kwargs):
            return saved(*args, **kwargs)
        if rebind_base:
            monkeypatch.setattr(base, method, delegate)
        else:
            layer.__class__ = type("Delegating", (base,), {method: delegate})
        _equal(layer(x), expected)
        saved.assert_called_once()


def _padded_qkv(heads, kv_heads, dim, lengths, dtype = mx.bfloat16):
    # Keys as BatchKVCache hands them over: the live prefix of a larger buffer, each row left-padded to the longest.
    size, keys = max(lengths), mx.random.split(mx.random.key(sum(lengths)), 3)
    buffers = [mx.random.normal((len(lengths), kv_heads, size + 256, dim), key = k).astype(dtype) for k in keys[1:]]
    queries = mx.random.normal((len(lengths), heads, 1, dim), key = keys[0]).astype(dtype)
    cache = SimpleNamespace(_qwen3_5_decode_left_padding = [size - n for n in lengths])
    return queries, buffers[0][..., :size, :], buffers[1][..., :size, :], cache


def _counting(monkeypatch, owner, name):
    calls, original = [], getattr(owner, name)
    monkeypatch.setattr(owner, name, lambda *a, **k: calls.append(1) or original(*a, **k))
    return calls


# A row under 1024 keys next to one past 8192 has two plans on every GPU family.
@pytest.mark.parametrize("heads, kv_heads, dim, lengths", [
    (16, 2, 256, [9000, 700, 5000, 9000]), (24, 4, 256, [700, 40000, 33000, 700]),
    (16, 4, 128, [9000, 900, 9000]), (16, 2, 256, [8500, 800]), (64, 2, 256, [9000, 9000, 700, 9000]),
    (16, 2, 96, [9000, 700, 9000]),
])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_padded_row_decode_matches_the_gather_fallback_bitwise(heads, kv_heads, dim, lengths, dtype, monkeypatch):
    queries, keys, values, cache = _padded_qkv(heads, kv_heads, dim, lengths, dtype)
    plans = {native._qwen3_5_sdpa_vector_plan(n, heads, kv_heads) for n in lengths}
    assert len(plans) > 1
    gathers = _counting(monkeypatch, mx, "take")
    stock = native._qwen3_5_left_padded_attention(queries, keys, values, cache = cache, scale = dim ** -0.5, mask = None)
    assert gathers
    with decode.exact_padded_row_decode(_text_model(True)):
        gathers.clear()
        out = native._qwen3_5_left_padded_attention(queries, keys, values, cache = cache, scale = dim ** -0.5, mask = None)
    assert bool(gathers) == (heads // kv_heads > decode._vector_rows_limit())   # past it, the ragged kernel serves
    _equal(out, stock)


def _long_shared_plan(heads, kv_heads, lengths):
    plans = {native._qwen3_5_sdpa_vector_plan(n, heads, kv_heads) for n in lengths}
    if len(plans) != 1 or next(iter(plans))[1] < 256:
        pytest.skip("this GPU class has no shared vector-attention plan this finely split")


@pytest.mark.parametrize("heads, kv_heads, lengths", [(16, 2, [8000, 6000, 5000]), (16, 2, [900, 600]),
                                                     (16, 4, [65536, 40000, 9000])])
def test_padded_row_decode_leaves_short_plans_to_the_ragged_kernel(heads, kv_heads, lengths, monkeypatch):
    queries, keys, values, cache = _padded_qkv(heads, kv_heads, 256, lengths)
    plan, = {native._qwen3_5_sdpa_vector_plan(n, heads, kv_heads) for n in lengths}
    assert plan[1] < decode._PADDED_ROW_SHARED_BLOCKS
    stock = native._qwen3_5_left_padded_attention(queries, keys, values, cache = cache, scale = 0.0625, mask = None)
    with decode.exact_padded_row_decode(_text_model(True)):
        rows = _counting(monkeypatch, native, "scaled_dot_product_attention")
        out = native._qwen3_5_left_padded_attention(queries, keys, values, cache = cache, scale = 0.0625, mask = None)
    assert not rows
    _equal(out, stock)


# A lone row would get different bits on these attention paths.
@pytest.mark.parametrize("heads, kv_heads, dim", [(80, 2, 128), (66, 2, 128), (16, 2, 192), (16, 2, 160)])
def test_padded_row_decode_leaves_batch_dependent_attention_native(heads, kv_heads, dim, monkeypatch):
    queries, keys, values, cache = _padded_qkv(heads, kv_heads, dim, [9000, 9000, 700, 9000])
    stock = native._qwen3_5_left_padded_attention(queries, keys, values, cache = cache, scale = dim ** -0.5, mask = None)
    gathers = _counting(monkeypatch, mx, "take")
    with decode.exact_padded_row_decode(_text_model(True)):
        out = native._qwen3_5_left_padded_attention(queries, keys, values, cache = cache, scale = dim ** -0.5, mask = None)
    assert gathers
    _equal(out, stock)


def test_padded_row_decode_leaves_cpu_attention_native(monkeypatch):
    queries, keys, values, cache = _padded_qkv(16, 2, 64, [9000, 700, 9000], mx.float32)
    keys, values = (mx.swapaxes(mx.swapaxes(x, 2, 3) * 1, 2, 3) for x in (keys, values))
    with mx.stream(mx.cpu):
        stock = native._qwen3_5_left_padded_attention(queries, keys, values, cache = cache, scale = 0.125, mask = None)
        gathers = _counting(monkeypatch, mx, "take")
        with decode.exact_padded_row_decode(_text_model(True)):
            out = native._qwen3_5_left_padded_attention(queries, keys, values, cache = cache, scale = 0.125, mask = None)
    assert gathers
    _equal(out, stock)


@pytest.mark.parametrize("heads, kv_heads, lengths", [(16, 2, [30000, 20000, 17000]), (24, 4, [70000, 66000])])
def test_padded_row_decode_takes_long_shared_plans_per_row_bitwise(heads, kv_heads, lengths, monkeypatch):
    monkeypatch.setattr(decode, "_PADDED_ROW_VERDICTS", {})
    _long_shared_plan(heads, kv_heads, lengths)
    checks = _counting(monkeypatch, decode, "_settled")
    # The second batch shares the first one's verdict but not its data or lengths.
    for batch in (lengths, [n - 100 for n in lengths]):
        queries, keys, values, cache = _padded_qkv(heads, kv_heads, 256, batch)
        stock = native._qwen3_5_left_padded_attention(queries, keys, values, cache = cache, scale = 0.0625,
                                                      mask = None)
        with decode.exact_padded_row_decode(_text_model(True)):
            rows = _counting(monkeypatch, native, "scaled_dot_product_attention")
            out = native._qwen3_5_left_padded_attention(queries, keys, values, cache = cache, scale = 0.0625,
                                                         mask = None)
        assert len(rows) == len(lengths)
        _equal(out, stock)
    assert list(decode._PADDED_ROW_VERDICTS.values()) == [True] and len(checks) == 1


@pytest.mark.parametrize("off_plan", [lambda: mx.config.scoped_update(MLX_SDPA_BLOCKS = 128),
                                      lambda: mx.stream(mx.cpu)], ids = ["forced_blocks", "cpu_stream"])
def test_padded_row_decode_leaves_shared_plans_to_the_ragged_kernel_off_its_gpu_plan(off_plan, monkeypatch):
    monkeypatch.setattr(decode, "_PADDED_ROW_VERDICTS", {})
    lengths = [30000, 20000, 17000]
    _long_shared_plan(16, 2, lengths)
    queries, keys, values, cache = _padded_qkv(16, 2, 256, lengths)
    with decode.exact_padded_row_decode(_text_model(True)):
        native._qwen3_5_left_padded_attention(queries, keys, values, cache = cache, scale = 0.0625, mask = None)
        assert list(decode._PADDED_ROW_VERDICTS.values()) == [True]
        with off_plan():
            stock = native._qwen3_5_ragged_decode_attention(queries, keys, values, cache._qwen3_5_decode_left_padding,
                                                            0.0625)
            rows = _counting(monkeypatch, native, "scaled_dot_product_attention")
            out = native._qwen3_5_left_padded_attention(queries, keys, values, cache = cache, scale = 0.0625,
                                                         mask = None)
            mx.eval(out, stock)
    assert not rows
    _equal(out, stock)


# Only head dim 256 up to GQA 8 is measured; MLX 0.32.5 runs GQA 8 at head dim 128 in contiguous key chunks.
@pytest.mark.parametrize("heads, kv_heads, dim", [(16, 2, 128), (24, 2, 256)], ids = ["gqa_kernel", "gqa_12"])
def test_padded_row_decode_leaves_unmeasured_shapes_to_the_ragged_kernel(heads, kv_heads, dim, monkeypatch):
    monkeypatch.setattr(decode, "_PADDED_ROW_VERDICTS", {})
    lengths = [30000, 20000, 17000]
    _long_shared_plan(heads, kv_heads, lengths)
    queries, keys, values, cache = _padded_qkv(heads, kv_heads, dim, lengths)
    stock = native._qwen3_5_left_padded_attention(queries, keys, values, cache = cache, scale = 0.0625, mask = None)
    with decode.exact_padded_row_decode(_text_model(True)):
        rows = _counting(monkeypatch, native, "scaled_dot_product_attention")
        out = native._qwen3_5_left_padded_attention(queries, keys, values, cache = cache, scale = 0.0625, mask = None)
    assert not rows and not decode._PADDED_ROW_VERDICTS
    _equal(out, stock)


def test_padded_row_decode_keeps_a_concurrent_mismatch_verdict(monkeypatch):
    lengths = [30000, 20000, 17000]
    _long_shared_plan(16, 2, lengths)
    queries, keys, values, cache = _padded_qkv(16, 2, 256, lengths)
    monkeypatch.setattr(decode, "_PADDED_ROW_VERDICTS", {})
    blocks, settled = native._qwen3_5_sdpa_vector_plan(max(lengths), 16, 2)[1], decode._settled
    key = (mx.bfloat16, mx.bfloat16, mx.bfloat16, 0.0625, 16, 2, 256, 256, blocks)
    # Another thread's first use of the same shape records a mismatch while this one is comparing.
    monkeypatch.setattr(decode, "_settled", lambda verdict: decode._PADDED_ROW_VERDICTS.update({key: False}) or settled(verdict))
    with decode.exact_padded_row_decode(_text_model(True)):
        native._qwen3_5_left_padded_attention(queries, keys, values, cache = cache, scale = 0.0625, mask = None)
    assert decode._PADDED_ROW_VERDICTS == {key: False}


def test_padded_row_decode_leaves_a_deferred_check_unrecorded(monkeypatch):
    # A check that could not evaluate compared nothing, so the next eager call must still run it.
    lengths = [30000, 20000, 17000]
    monkeypatch.setattr(native, "_qwen3_5_sdpa_vector_plan", lambda *_: ("two_pass", 256))
    queries, keys, values, cache = _padded_qkv(16, 2, 256, lengths)
    monkeypatch.setattr(decode, "_PADDED_ROW_VERDICTS", {})
    stock = native._qwen3_5_left_padded_attention(queries, keys, values, cache = cache, scale = 0.0625, mask = None)
    settled = decode._settled

    def deferred(verdict):
        raise ValueError("[eval] Attempting to eval an array during function transformations")

    with decode.exact_padded_row_decode(_text_model(True)):
        monkeypatch.setattr(decode, "_settled", deferred)
        _equal(native._qwen3_5_left_padded_attention(queries, keys, values, cache = cache, scale = 0.0625,
                                                     mask = None), stock)
        assert not decode._PADDED_ROW_VERDICTS
        monkeypatch.setattr(decode, "_settled", settled)
        _equal(native._qwen3_5_left_padded_attention(queries, keys, values, cache = cache, scale = 0.0625,
                                                     mask = None), stock)
    assert len(decode._PADDED_ROW_VERDICTS) == 1


def test_padded_row_decode_checks_each_dtype_mix_and_scale_on_its_own(monkeypatch):
    # Mixed dtypes make the ragged kernel defer to the gather fallback, so their verdict says nothing about it.
    monkeypatch.setattr(decode, "_PADDED_ROW_VERDICTS", {})
    lengths = [30000, 20000, 17000]
    _long_shared_plan(16, 2, lengths)
    queries, keys, values, cache = _padded_qkv(16, 2, 256, lengths)
    checks = _counting(monkeypatch, decode, "_settled")
    with decode.exact_padded_row_decode(_text_model(True)):
        route = native._qwen3_5_left_padded_attention
        stock = decode._exact_route_native(route)
        for k, v, scale in ((keys.astype(mx.float16), values, 0.0625), (keys, values.astype(mx.float16), 0.0625),
                            (keys, values, 0.0625), (keys, values, 0.05)):
            _equal(route(queries, k, v, cache = cache, scale = scale, mask = None),
                   stock(queries, k, v, cache = cache, scale = scale, mask = None))
    assert len(checks) == len(decode._PADDED_ROW_VERDICTS) == 4


def test_padded_row_decode_keeps_the_ragged_kernel_when_per_row_bits_differ(monkeypatch):
    monkeypatch.setattr(decode, "_PADDED_ROW_VERDICTS", {})
    lengths = [30000, 20000, 17000]
    _long_shared_plan(16, 2, lengths)
    queries, keys, values, cache = _padded_qkv(16, 2, 256, lengths)
    stock = native._qwen3_5_left_padded_attention(queries, keys, values, cache = cache, scale = 0.0625, mask = None)
    sdpa = native.scaled_dot_product_attention
    monkeypatch.setattr(native, "scaled_dot_product_attention", lambda *a, **k: sdpa(*a, **k) * 2)
    with decode.exact_padded_row_decode(_text_model(True)):
        for _ in range(2):
            _equal(native._qwen3_5_left_padded_attention(queries, keys, values, cache = cache, scale = 0.0625,
                                                          mask = None), stock)
        rows = _counting(monkeypatch, native, "scaled_dot_product_attention")
        native._qwen3_5_left_padded_attention(queries, keys, values, cache = cache, scale = 0.0625, mask = None)
    assert not rows and list(decode._PADDED_ROW_VERDICTS.values()) == [False]


def _padded_decode_step(model, lengths):
    from mlx_vlm.models.cache import ArraysCache, BatchKVCache
    size, pads, caches = max(lengths), [max(lengths) - n for n in lengths], []
    for index, layer in enumerate(model.model.layers):
        if layer.is_linear:
            caches.append(ArraysCache(size = 2, left_padding = pads))
            continue
        cache, attention = BatchKVCache(pads), layer.self_attn
        k, v = mx.random.split(mx.random.key(index), 2)
        shape = (len(lengths), attention.num_key_value_heads, size + 256, attention.head_dim)
        cache.keys, cache.values = (mx.random.normal(shape, key = key).astype(mx.bfloat16) for key in (k, v))
        cache._idx, cache.offset = size, mx.array(lengths)
        caches.append(cache)
    model._rope_deltas, model._position_ids = mx.zeros((len(lengths), 1), mx.int32), None
    out = model(mx.array([[3]] * len(lengths)), cache = caches)
    return getattr(out, "logits", out)


def test_padded_row_decode_serves_a_left_padded_language_model_step_bitwise(monkeypatch):
    model, lengths = _text_model(True, head_dim = 64), [8500, 600, 5000]
    gathers = _counting(monkeypatch, mx, "take")
    stock = _padded_decode_step(model, lengths)
    assert gathers
    with decode.exact_padded_row_decode(model):
        gathers.clear()
        _equal(_padded_decode_step(model, lengths), stock)
    assert not gathers


def test_padded_row_decode_scope_is_reversible_and_steps_aside(monkeypatch):
    model, stock = _text_model(True), native._qwen3_5_left_padded_attention
    monkeypatch.setattr(native, "_qwen3_5_left_padded_attention", stock)
    with decode.exact_padded_row_decode(_model()):
        assert native._qwen3_5_left_padded_attention is stock
    monkeypatch.setenv("UNSLOTH_MLX_PADDED_ROW_DECODE", "0")
    with decode.exact_padded_row_decode(model):
        assert native._qwen3_5_left_padded_attention is stock
    monkeypatch.delenv("UNSLOTH_MLX_PADDED_ROW_DECODE")
    with decode.exact_padded_row_decode(model):
        route = native._qwen3_5_left_padded_attention
        assert route is not stock and decode._exact_route_native(route) is stock
        with decode.exact_padded_row_decode(model):
            assert native._qwen3_5_left_padded_attention is route
        assert native._qwen3_5_left_padded_attention is route
    assert native._qwen3_5_left_padded_attention is stock
    with decode.exact_padded_row_decode(model):
        native._qwen3_5_left_padded_attention = foreign = lambda *a, **k: None
    assert native._qwen3_5_left_padded_attention is foreign
    native._qwen3_5_left_padded_attention = stock
    monkeypatch.setattr(native, "_qwen3_5_ragged_decode_attention", lambda *a: None)
    with decode.exact_padded_row_decode(model):
        assert native._qwen3_5_left_padded_attention is stock
    monkeypatch.undo()
    monkeypatch.delenv("UNSLOTH_MLX_PADDED_ROW_DECODE", raising = False)
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    with decode.exact_padded_row_decode(model):
        assert native._qwen3_5_left_padded_attention is stock


def test_padded_row_decode_is_a_default_inference_scope():
    scope, = [s for s in decode.INFERENCE_SCOPES if s.enter is decode.exact_padded_row_decode]
    assert all(scope.admits(call) for call in (None, frozenset({"batch"}), frozenset({"batch", "vision"})))
    assert scope.opt_in is None and not scope.fast_verify


def test_padded_row_decode_serves_flash_next_through_its_batch_invariant_forward_bitwise(monkeypatch):
    # Qwen3.8 Flash-Next's attention subclasses Qwen3.5's; past the QSA budget a padded step still attends densely.
    if qwen4 is None:
        pytest.skip("mlx-vlm without qwen4_exp")
    from mlx_vlm.models.cache import ArraysCache
    config = Qwen4TextConfig(
        model_type = "qwen4_exp_text", hidden_size = 128, num_hidden_layers = 4, num_attention_heads = 8,
        linear_num_value_heads = 2, linear_num_key_heads = 2, linear_key_head_dim = 32, linear_value_head_dim = 32,
        linear_conv_kernel_dim = 4, num_experts = 4, num_experts_per_tok = 2, shared_expert_intermediate_size = 16,
        moe_intermediate_size = 16, rms_norm_eps = 1e-6, vocab_size = 128, num_key_value_heads = 1,
        max_position_embeddings = 16384, hc_count = 2, hc_lowrank = 8, head_dim = 64, indexer_head_dim = 32,
        indexer_budget = 32, ngram_vocab_size_base = 100,
    )
    mx.random.seed(0)
    model = qwen4.LanguageModel(config)
    model.set_dtype(mx.bfloat16)
    model.eval()
    lengths = [600, 8500, 900]
    size, pads = max(lengths), [max(lengths) - n for n in lengths]

    def step():
        caches = [ArraysCache(size = 4 if "ple" in layer else 2, left_padding = pads) if layer.is_linear
                  else qwen4.BatchQSAKVCache(pads) for layer in model.model.layers]
        ids = mx.array([[0] * p + list(range(1, n + 1)) for p, n in zip(pads, lengths)]) % 127 + 1
        model(ids, cache = caches, position_ids = mx.broadcast_to(mx.arange(size)[None, None], (3, len(lengths), size)))
        model._rope_deltas, model._position_ids = mx.zeros((len(lengths), 1), mx.int32), None
        mx.eval([cache.state for cache in caches])
        gathers.clear()
        return model(mx.array([[3]] * len(lengths)), cache = caches).logits

    gathers = _counting(monkeypatch, mx, "take")
    stock = step()
    assert gathers
    with decode.exact_batch_invariant_decode(model), decode.exact_padded_row_decode(model):
        _equal(step(), stock)
        assert not gathers


def test_folded_lane_projection_matches_separate_preparation(monkeypatch):
    if not decode.nax.nax_available():
        pytest.skip("requires Metal tensor units")
    m = decode.matmul
    monkeypatch.setattr(m, "_LANE_FOLD_VERDICTS", {})
    launch, calls = m._lane_tensor_launch, []
    bad = (7, 64)

    def corrupt(M, Ns, K, group_size, *args, fold = False, **kwargs):
        kernel = launch(M, Ns, K, group_size, *args, fold = fold, **kwargs)
        def run(**inputs):
            calls.append((M, group_size))
            ys = kernel(**inputs)
            return [y[::-1] for y in ys] if (M, group_size) == bad else ys
        return run if fold else kernel

    monkeypatch.setattr(m, "_lane_tensor_launch", corrupt)
    for rows, group in ((5, 32), (8, 64), (6, 128), bad):
        values = mx.random.normal((rows, 1024), key = mx.random.key(753))
        scale = mx.power(2.0, mx.random.randint(-18, 18, values.shape, key = mx.random.key(754)))
        x = (values * scale).astype(mx.bfloat16)
        weights = [mx.quantize(mx.random.normal((n, 1024), key = mx.random.key(n)).astype(mx.bfloat16), group, 8) for n in (64, 96)]
        stock = m.lane_qmms(x, weights, group, 8)
        with monkeypatch.context() as patch:
            patch.setattr(m, "qwen4_verify_operands", ContextVar("qwen4_operands", default = True))
            for inputs, order in ((x, slice(None)), (x[::-1], slice(None, None, -1))):
                for got, expected in zip(m.lane_qmms(inputs, weights, group, 8), stock, strict = True):
                    _equal(got, expected[order])
            _equal(m.lane_qmm(x, *weights[0], group, 8), stock[0])
        assert m._LANE_FOLD_VERDICTS[(rows, (64, 96), 1024, group, mx.bfloat16, 1024 // group)] is ((rows, group) != bad)
        assert calls.count((rows, group)) == (2 if (rows, group) == bad else 3)


def _inkling2_loop_model(hidden = 128, normalize_values = True):
    ink = pytest.importorskip("mlx_vlm.models.inkling2.language", reason = "mlx-vlm < 0.8.1 has no Inkling 2")
    mx.random.seed(17)
    cfg = ink.TextConfig(
        model_type = "inkling2_loop", vocab_size = 64, unpadded_vocab_size = 64, hidden_size = hidden,
        num_hidden_layers = 6, num_attention_heads = 4, num_key_value_heads = 2, head_dim = hidden // 4,
        swa_num_attention_heads = 4, swa_num_key_value_heads = 2, swa_head_dim = hidden // 4,
        intermediate_size = hidden // 2, n_routed_experts = 4, num_experts_per_tok = 2,
        sliding_window_size = 16, local_layer_ids = [0, 1, 2, 3, 4],
        n_layers_per_attn_res_block = 2, attn_res_normalize_values = normalize_values,
        loop_config = {"core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": 16},
    )
    model = ink.TextModel(cfg)
    model.set_dtype(mx.bfloat16)
    for _, module in model.named_modules():
        if isinstance(module, ink.AttentionResidual):
            module.query = (mx.random.normal(module.query.shape) * 0.5).astype(mx.float32)
        elif isinstance(module, nn.RMSNorm) and isinstance(module.get("weight"), mx.array):
            module.weight = (mx.random.normal(module.weight.shape) * 0.25 + 1.0).astype(mx.bfloat16)
    model.eval()
    mx.eval(model.parameters())
    return ink, cfg, model


@pytest.fixture
def inkling2_quantized_head(monkeypatch):
    ink = pytest.importorskip("mlx_vlm.models.inkling2.language", reason = "mlx-vlm < 0.8.1 has no Inkling 2")

    monkeypatch.setenv("UNSLOTH_MLX_INKLING2_PROMOTED_HEAD", "1")
    model = ink.LanguageModel.__new__(ink.LanguageModel)
    nn.Module.__init__(model)
    model.model = nn.Module()
    model.model.embed_norm = nn.RMSNorm(64)
    model.model.embed_norm.weight = mx.ones((64,), mx.bfloat16)
    model.config = SimpleNamespace(final_logit_softcapping = 12.0, unpadded_vocab_size = 63)
    dense = nn.Linear(64, 64, bias = True)
    dense.weight = dense.weight.astype(mx.bfloat16)
    dense.bias = dense.bias.astype(mx.bfloat16)
    model.lm_head = nn.QuantizedLinear.from_linear(dense, group_size = 32, bits = 4)
    model.eval()
    mx.eval(model.parameters())
    return model, mx.random.normal((1, 3, 64)).astype(mx.bfloat16)


def test_inkling2_promoted_head_reuses_tables_outside_saved_parameters(inkling2_quantized_head, tmp_path, monkeypatch):
    from mlx.utils import tree_flatten
    from mlx_vlm.generate.common import wired_limit

    model, h = inkling2_quantized_head
    head = model.lm_head
    original = dict(tree_flatten(model.parameters()))
    reference = model._logits_from_norm(h)
    last_row = model._logits_from_norm(h[:, -1:])
    mx.eval(reference, last_row)
    qmm, operands = mx.quantized_matmul, []

    def record_qmm(x, weight, scales, biases, **kwargs):
        operands.append((scales, biases))
        return qmm(x, weight, scales, biases, **kwargs)

    @contextlib.contextmanager
    def record_operands():
        with monkeypatch.context() as patch_qmm:
            patch_qmm.setattr(mx, "quantized_matmul", record_qmm)
            patch_qmm.setattr(decode.repack, "_native_qmm", record_qmm)
            yield

    decode.serve_inference_only(model)
    try:
        with decode.inference_scopes(model, ("batch",), fast_verify = False):
            with record_operands():
                got = model._logits_from_norm(h)
                tables = vars(model)[decode._PROMOTED_HEAD].held[-1]
                got_last = model._logits_from_norm(h[:, -1:])
            assert len(operands) == 2
            assert all(scales is tables[0] and biases is tables[1] for scales, biases in operands)
            assert all(a.dtype == mx.float32 for a in tables)
            _equal(got, reference)
            _equal(got_last, last_row)
            assert vars(model)[decode._PROMOTED_HEAD].held[-1] is tables
            current = dict(tree_flatten(model.parameters()))
            assert current.keys() == original.keys()
            assert all(current[key] is value for key, value in original.items())
            monkeypatch.setattr(decode, "_wired_limit_of", lambda size, streams: size)
            assert decode._sized_wired_limit(wired_limit, model, None) == sum(
                a.nbytes for a in (*original.values(), *tables))
            path = str(tmp_path / "model.safetensors")
            mx.save_safetensors(path, current)
            saved = mx.load(path)
            assert saved.keys() == original.keys()
            for name in ("scales", "biases"):
                assert saved[f"lm_head.{name}"].dtype == mx.bfloat16
                _equal(saved[f"lm_head.{name}"], head[name])
        with decode.inference_scopes(model, ("batch",), fast_verify = False):
            assert vars(model)[decode._PROMOTED_HEAD].held[-1] is tables
    finally:
        decode.release_inference_only(model)
    assert decode._PROMOTED_HEAD not in vars(model)
    assert "_logits_from_norm" not in vars(model)

    with contextlib.ExitStack() as first:
        first.enter_context(decode.exact_inkling2_promoted_head(model))
        _equal(model._logits_from_norm(h), reference)
        tables = vars(model)[decode._PROMOTED_HEAD].held[-1]
        with decode.exact_inkling2_promoted_head(model):
            first.close()
            with record_operands():
                _equal(model._logits_from_norm(h[:, -1:]), last_row)
            assert len(operands) == 3
            scales, biases = operands[-1]
            assert scales is tables[0] and biases is tables[1]
            assert vars(model)[decode._PROMOTED_HEAD].held[-1] is tables
    assert decode._PROMOTED_HEAD not in vars(model)
    assert "_logits_from_norm" not in vars(model)


@pytest.mark.parametrize("field", ["scales", "biases"])
def test_inkling2_promoted_head_falls_back_after_in_place_edit(inkling2_quantized_head, field):
    model, h = inkling2_quantized_head
    native = type(model)._logits_from_norm
    head = model.lm_head
    source = head[field]
    with decode.exact_inkling2_promoted_head(model):
        before = model._logits_from_norm(h)
        mx.eval(before)
        state = vars(model)[decode._PROMOTED_HEAD]
        assert state.held is not None
        source[23, 1] = source[23, 1] + 0.5
        assert head[field] is source
        reference = native(model, h)
        got = model._logits_from_norm(h)
        _equal(got, reference)
        assert not bool(mx.array_equal(before[..., 23], reference[..., 23]).item())
        assert state.held is None and state.stale


def test_inkling2_promoted_head_defers_to_training_and_replaced_head(inkling2_quantized_head, monkeypatch):
    from mlx_lm.tuner.lora import LoRALinear
    from mlx_vlm.models.inkling2 import language

    model, h = inkling2_quantized_head
    native = type(model)._logits_from_norm
    head = model.lm_head
    with decode.exact_inkling2_promoted_head(model):
        before = model._logits_from_norm(h)
        mx.eval(before)
        model.train()
        model.lm_head.eval()
        model.lm_head.biases[:, 1] = model.lm_head.biases[:, 1] + 0.5
        _equal(model._logits_from_norm(h), native(model, h))
        assert not vars(model)[decode._PROMOTED_HEAD].stale
        model.lm_head = LoRALinear.from_base(model.lm_head, r = 4)
        model.lm_head.lora_b = mx.ones_like(model.lm_head.lora_b)
        model.eval()
        expected = native(model, h)
        _equal(model._logits_from_norm(h), expected)
        assert not bool(mx.array_equal(expected, before).item())

    monkeypatch.setattr(language, "LanguageModel", type("LanguageModel", (nn.Module,), {}))
    missing_method = language.LanguageModel().eval()
    missing_method.lm_head = head
    for candidate in (model, missing_method):
        with decode.exact_inkling2_promoted_head(candidate):
            assert decode._PROMOTED_HEAD not in vars(candidate)


def test_exact_inkling2_attn_res_matches_stock_and_fuses_via_inference_scopes(monkeypatch):
    ink, cfg, model = _inkling2_loop_model(hidden = 256, normalize_values = True)
    ids_b2 = mx.array([[1, 5], [3, 7]], mx.int32)
    ids_t1, ids_t4 = mx.array([[4]], mx.int32), mx.array([[2, 6, 8, 10]], mx.int32)
    ref_b2, ref_caps = model(ids_b2, capture_layer_ids = [0, 4, len(model.layer_indices)])
    ref_t1, ref_t4 = model(ids_t1), model(ids_t4)
    mx.eval(ref_b2, ref_caps, ref_t1, ref_t4)
    monkeypatch.setattr(decode, "_ATTN_RES_VERIFIED", {})
    seen = []
    orig_launch = decode._attn_res_launch
    monkeypatch.setattr(decode, "_attn_res_launch", lambda *a, **k: seen.append(a[4] is not None) or orig_launch(*a, **k))
    with decode.inference_scopes(model):
        got_b2, got_caps = model(ids_b2, capture_layer_ids = [0, 4, len(model.layer_indices)])
        got_t4 = model(ids_t4)
        mx.eval(got_b2, got_caps, got_t4)
        seen.clear()  # verdicts are cached: count only launches from real calls
        got_t1 = model(ids_t1)
        mx.eval(got_t1)
    _equal(got_b2, ref_b2); _equal(got_t1, ref_t1); _equal(got_t4, ref_t4)
    assert len(got_caps) == len(ref_caps)
    for g, r in zip(got_caps, ref_caps): _equal(g, r)
    assert not bool(mx.array_equal(got_b2[0], got_b2[1]).item())
    assert not bool(mx.array_equal(got_b2[:, 0], got_b2[:, -1]).item())
    assert seen.count(True) > 0 and seen.count(False) > 0
    assert decode._ATTN_RES_VERIFIED and all(decode._ATTN_RES_VERIFIED.values())
    for normalize_values, p_dtype, n_blocks in [(False, mx.float32, 0), (True, mx.float16, 4), (False, mx.bfloat16, 5)]:
        ar = ink.AttentionResidual(cfg, 1)
        ar.normalize_values = normalize_values
        ar.query = mx.random.normal((1, 256)).astype(mx.float32)
        ar.eval()
        blks = [mx.random.normal((1, 2, 512)).astype(mx.bfloat16)[..., ::2] for _ in range(n_blocks)]
        part = mx.random.normal((1, 2, 256)).astype(p_dtype)
        ref = ar(blks, part)
        before = len(decode._ATTN_RES_VERIFIED)
        with decode.exact_inkling2_attn_res(ar):
            got = ar(blks, part)
        mx.eval(ref, got); _equal(got, ref)
        assert len(decode._ATTN_RES_VERIFIED) == before + 1
    assert all(decode._ATTN_RES_VERIFIED.values())
    caches = [ink.LanguageModel.make_cache(SimpleNamespace(config = cfg, model = model)) for _ in range(2)]
    for entry in caches[0] + caches[1]: entry[1].left_padding = mx.array([1])
    run = lambda c: [model(ids_t4, cache = c), model(mx.array([[3, 9]], mx.int32), cache = c, speculative_verify = True)]
    ref_c = run(caches[0])
    with decode.inference_scopes(model):
        got_c = run(caches[1])
    for g, r in zip(got_c, ref_c): _equal(g, r)


def test_exact_inkling2_attn_res_state_limit_and_gemv_boundary(monkeypatch):
    ink = pytest.importorskip("mlx_vlm.models.inkling2.language", reason = "mlx-vlm < 0.8.1 has no Inkling 2")
    limit, H = decode._ATTN_RES_MAX_STATES, 2304
    edge = H // (16 * limit)
    monkeypatch.setattr(decode, "_ATTN_RES_VERIFIED", {})
    launched = []
    orig_launch = decode._attn_res_launch
    monkeypatch.setattr(decode, "_attn_res_launch", lambda *a, **k: launched.append(len(a[0]) + 1) or orig_launch(*a, **k))
    ar = ink.AttentionResidual(SimpleNamespace(hidden_size = H, attn_res_normalize_values = False), 1)
    ar.eval()
    for seed, (count, rows) in enumerate([(limit, edge), (limit, 2), (limit, edge), (limit + 1, 1), (limit, edge + 1)]):
        mx.random.seed(seed)
        ar.query = mx.random.normal((H,))
        blks = [mx.random.normal((1, rows, H)).astype(mx.bfloat16) for _ in range(count - 1)]
        part = mx.random.normal((1, rows, H)) * 4.0
        ref = ar(blks, part)
        with decode.exact_inkling2_attn_res(ar):
            got = ar(blks, part)
        mx.eval(ref, got); _equal(got, ref)
    wide = ink.AttentionResidual(SimpleNamespace(hidden_size = 2 * H, attn_res_normalize_values = False), 1)
    wide.eval()
    with decode.exact_inkling2_attn_res(wide):
        mx.eval(wide([], mx.ones((1, 1, 2 * H))))
    assert launched == [limit] * 4 and list(decode._ATTN_RES_VERIFIED.values()) == [True]


@pytest.mark.parametrize("count, norm_dtype, probe", [
    (4, mx.float32, "real"),
    pytest.param(4, mx.float32, 0, id = "reject-first-row"),
    pytest.param(4, mx.float32, 1, id = "reject-last-row"),
    pytest.param(4, mx.bfloat16, "real", id = "bf16-real"),
    pytest.param(4, mx.bfloat16, "rounding", id = "bf16-rounding"),
    (1, None, "real"), (decode._ATTN_RES_MAX_STATES, None, "real"),
])
def test_inkling2_attn_res_prefill_checks_all_rows_and_caches_verdict(monkeypatch, count, norm_dtype, probe):
    bad_kernel = isinstance(probe, int)
    ink = pytest.importorskip("mlx_vlm.models.inkling2.language")
    hidden, rows = 512, 40
    normalize_values = norm_dtype is not None or count == 1
    ar = ink.AttentionResidual(SimpleNamespace(hidden_size = hidden, attn_res_normalize_values = normalize_values), 1).eval()
    ar.query = mx.random.normal((hidden,), key = mx.random.key(13)) * 0.25
    keys = mx.random.split(mx.random.key(24), count)
    blocks = [mx.random.normal((1, rows, hidden), key = key).astype(mx.bfloat16) for key in keys[:-1]]
    partial = mx.random.normal((1, rows, hidden), key = keys[-1]) * 4
    out_dtype = norm_dtype or mx.float32
    norm, expected = None, ar(blocks, partial)
    if norm_dtype is not None:
        norm = nn.RMSNorm(hidden, eps = 1e-5).eval()
        norm.weight = 0.5 + mx.arange(hidden, dtype = mx.float32) / hidden
        expected = norm(expected[..., 0, :]).astype(out_dtype)
    launch, calls, verdicts = decode._attn_res_parallel_launch, [], {}
    monkeypatch.setattr(decode, "_ATTN_RES_VERIFIED", verdicts)
    native = ink._attention_residual
    low_precision = out_dtype == mx.bfloat16
    if low_precision:
        short_blocks, short_partial = [b[:, :1] for b in blocks], partial[:, :1]
        short = decode._try_fused_attn_res(native, ar, short_blocks, short_partial, norm, out_dtype)
        assert short is not None
        _equal(short, norm(ar(short_blocks, short_partial)[..., 0, :]).astype(out_dtype))

    def instrument(blocks, partial, query, normalize_values, weight, eps, dtype):
        result = launch(blocks, partial, query, normalize_values, weight, eps, dtype)
        flat = result.reshape(-1, hidden)
        calls.append(flat.shape[0])
        if bad_kernel:
            return flat.at[probe, :].add(0.01).reshape(result.shape)
        if probe == "rounding" and flat.shape[0] == 2:
            stock = native(mx.stack([*blocks, partial], axis = -2), query, normalize_values)
            stock = mx.fast.rms_norm(stock[..., 0, :], weight, eps).astype(dtype).reshape(-1, hidden)
            bits = stock.view(mx.uint16).at[1, 0].add(1)
            return bits.view(dtype).reshape(result.shape)
        return result

    monkeypatch.setattr(decode, "_attn_res_parallel_launch", instrument)
    for _ in range(2):
        got = decode._try_fused_attn_res(native, ar, blocks, partial, norm, out_dtype)
        if bad_kernel:
            assert got is None
        else:
            assert got is not None and got.dtype == out_dtype
            np.testing.assert_allclose(np.array(got.astype(mx.float32)), np.array(expected.astype(mx.float32)),
                                       atol = 2e-6, rtol = mx.finfo(out_dtype).eps if low_precision else 2e-6)
    assert calls == ([2] if bad_kernel else [2, rows, rows])
    assert list(verdicts.values()) == ([True] if low_precision else []) + [not bad_kernel]


@pytest.mark.parametrize("transform", ["grad", "query_grad", "block_grad", "vjp", "jvp", "vmap", "compile", "export"])
@pytest.mark.parametrize("route, hidden, rows, queries", [
    ("prefill", 512, 40, 1), (None, 256, 1, 1),
    ("single_query_decode", 1024, 1, 1), ("three_queries", 256, 1, 3),
], ids = ["prefill", "bitwise-decode", "parallel-decode", "three-queries"])
def test_inkling2_attn_res_falls_back_under_transforms(monkeypatch, tmp_path, transform, route, hidden, rows, queries):
    ink = pytest.importorskip("mlx_vlm.models.inkling2.language")
    ar = ink.AttentionResidual(SimpleNamespace(hidden_size = hidden, attn_res_normalize_values = True), queries).eval()
    keys = mx.random.split(mx.random.key(19), 3)
    ar.query = mx.random.normal((queries, hidden) if queries == 3 else (hidden,), key = keys[0])
    blocks = [mx.random.normal((1, rows, hidden), key = keys[1])]
    partial = mx.random.normal((1, rows, hidden), key = keys[2])
    # Compile would fuse a captured lazy array's own graph into the first of the two traces.
    mx.eval(ar.query, blocks, partial)
    fn = lambda x: ar(blocks, x).sum()
    sig = mx.ones_like(partial)
    verdicts = {}
    monkeypatch.setattr(decode, "_ATTN_RES_VERIFIED", verdicts)

    def transformed():
        if transform == "grad":
            return mx.grad(fn)(partial)
        if transform == "query_grad":
            return nn.value_and_grad(ar, lambda: fn(partial))()[1]["query"]
        if transform == "block_grad":
            return mx.grad(lambda b: ar([b], partial).sum())(blocks[0])
        if transform == "vjp":
            return mx.vjp(fn, [partial], [mx.array(1.0)])[1][0]
        if transform == "jvp":
            return mx.jvp(fn, [partial], [sig])[1][0]
        if transform == "vmap":
            return mx.vmap(fn)(mx.stack([partial, -partial]))
        if transform == "compile":
            return mx.compile(lambda x: fn(x))(partial)
        path = str(tmp_path / "attn_res.mlxfn")
        mx.export_function(path, fn, partial)

    expected = transformed()
    with decode.exact_inkling2_attn_res(ar):
        mx.eval(fn(partial))
        assert [(k[8:] or (None,), v) for k, v in verdicts.items()] == [((route,), True)]
        for name in ("_attn_res_launch", "_attn_res_parallel_launch"):
            monkeypatch.setattr(decode, name, lambda *args: pytest.fail("Metal launch while tracing"))
        got = transformed()
        if expected is not None:
            _equal(got.reshape(-1), expected.reshape(-1))


@pytest.mark.parametrize("queries, bad_query", [(1, None), (1, 0), (3, None), (3, 0), (3, 1), (3, 2)])
def test_inkling2_attn_res_single_row(monkeypatch, queries, bad_query):
    ink = pytest.importorskip("mlx_vlm.models.inkling2.language")
    hidden = 1024 if queries == 1 else 256
    ar = ink.AttentionResidual(SimpleNamespace(hidden_size = hidden, attn_res_normalize_values = True), queries)
    ar.eval()
    keys = mx.random.split(mx.random.key(37), 5)
    ar.query = mx.random.normal((queries, hidden), key = keys[0])
    blocks = [mx.random.normal((1, 1, hidden), key = k).astype(mx.bfloat16) for k in keys[1:4]]
    partial = mx.random.normal((1, 1, hidden), key = keys[4])
    expected = ar(blocks, partial)
    launch, verdicts, calls = decode._attn_res_parallel_launch, {}, []
    monkeypatch.setattr(decode, "_ATTN_RES_VERIFIED", verdicts)

    def instrument(*args):
        result = launch(*args)
        calls.append(result.shape)
        if bad_query is not None:
            return result.at[..., bad_query, :].add(0.01)
        return result

    monkeypatch.setattr(decode, "_attn_res_parallel_launch", instrument)
    with decode.exact_inkling2_attn_res(ar):
        for _ in range(2):
            got = ar(blocks, partial)
            if bad_query is not None:
                _equal(got, expected)
            else:
                np.testing.assert_allclose(np.array(got), np.array(expected), atol = 2e-6, rtol = 2e-6)
        rows = [mx.concatenate([state, -state], axis = 1) for state in (*blocks, partial)]
        _equal(ar(rows[:-1], rows[-1]), ink._attention_residual(mx.stack(rows, axis = -2), ar.query, True))
    assert calls == [(1, 1, queries, hidden)] * (3 if bad_query is None else 1)
    key = "single_query_decode" if queries == 1 else "three_queries"
    assert [v for k, v in verdicts.items() if k[-1] == key] == [bad_query is None]


def test_inkling2_attn_res_single_row_with_norm(monkeypatch):
    ink = pytest.importorskip("mlx_vlm.models.inkling2.language")
    hidden = 1024
    ar = ink.AttentionResidual(SimpleNamespace(hidden_size = hidden, attn_res_normalize_values = True), 1).eval()
    keys = mx.random.split(mx.random.key(43), 4)
    ar.query = mx.random.normal((hidden,), key = keys[0])
    blocks = [mx.random.normal((1, 1, hidden), key = keys[1]).astype(mx.bfloat16)]
    partial = mx.random.normal((1, 1, hidden), key = keys[2])
    norm = nn.RMSNorm(hidden, eps = 1e-5).eval()
    norm.weight = 1 + mx.random.normal((hidden,), key = keys[3]).astype(mx.bfloat16) * 0.25
    expected = norm(ar(blocks, partial)[..., 0, :]).astype(mx.bfloat16)
    monkeypatch.setattr(decode, "_ATTN_RES_VERIFIED", {})
    calls = _rec_calls(monkeypatch, "_attn_res_parallel_launch")
    args = ink._attention_residual, ar, blocks, partial, norm, mx.bfloat16
    got = decode._try_fused_attn_res(*args)
    assert len(calls) == 2 and calls[-1] is got
    assert got.shape == partial.shape and got.dtype == mx.bfloat16
    np.testing.assert_allclose(np.array(got.astype(mx.float32)), np.array(expected.astype(mx.float32)),
                               atol = 2e-6, rtol = mx.finfo(mx.bfloat16).eps)
    reference_grad = nn.value_and_grad(norm, lambda: norm(ar(blocks, partial)[..., 0, :]).sum())()[1]["weight"]

    def loss():
        fused = decode._try_fused_attn_res(*args)
        assert fused is None
        return norm(ar(blocks, partial)[..., 0, :]).sum()

    got_grad = nn.value_and_grad(norm, loss)()[1]["weight"]
    _equal(got_grad, reference_grad)
    assert len(calls) == 2


def test_exact_inkling2_attn_res_edge_cases_and_fallbacks(monkeypatch):
    ink, _, model = _inkling2_loop_model(hidden = 256)
    layer = model.layers[1]
    x = mx.random.normal((1, 3, 256)).astype(mx.bfloat16)
    blks = [mx.random.normal((1, 3, 256)).astype(mx.bfloat16)]
    ref = layer(x, list(blks))
    mx.eval(ref)
    half = lambda *a, _f = mx.fast.rms_norm: _f(*a) * 0.5
    with monkeypatch.context() as mp:
        mp.setattr(mx.fast, "rms_norm", half); ref_half = layer(x, list(blks)); mx.eval(ref_half)
    monkeypatch.setenv("UNSLOTH_MLX_INKLING2_ATTN_RES", "0")
    with decode.exact_inkling2_attn_res(layer):
        assert type(layer) is ink.DecoderLayer and type(layer.mlp_input) is ink.AttentionResidual
    monkeypatch.setenv("UNSLOTH_MLX_INKLING2_ATTN_RES", "1")
    with pytest.raises(RuntimeError):
        with decode.exact_inkling2_attn_res(layer):
            with decode.exact_inkling2_attn_res(layer):
                assert layer._unsloth_attn_res_scopes == 2
                raise RuntimeError("boom")
    assert type(layer) is ink.DecoderLayer and "_unsloth_attn_res_scopes" not in vars(layer)
    assert type(layer.mlp_input) is ink.AttentionResidual and "_unsloth_attn_res_scopes" not in vars(layer.mlp_input)
    outer, inner = decode.exact_inkling2_attn_res(layer), decode.exact_inkling2_attn_res(layer)
    outer.__enter__(); inner.__enter__(); inner.__exit__(None, None, None)
    assert type(layer) is not ink.DecoderLayer and layer._unsloth_attn_res_scopes == 1
    outer.__exit__(None, None, None)
    class _Replacement(ink.DecoderLayer): pass
    outer, inner = decode.exact_inkling2_attn_res(layer), decode.exact_inkling2_attn_res(layer)
    outer.__enter__(); layer.__class__ = _Replacement; inner.__enter__()
    outer.__exit__(None, None, None); inner.__exit__(None, None, None)
    assert type(layer) is _Replacement and not any(k.startswith("_unsloth_attn_res") for k in vars(layer))
    layer.__class__ = ink.DecoderLayer
    with monkeypatch.context() as mp:
        mp.setitem(decode._INKLING2_ATTN_RES_CONTRACT[decode._INKLING2_LANGUAGE], "_attention_residual", "0" * 16)
        with decode.exact_inkling2_attn_res(layer):
            assert type(layer) is ink.DecoderLayer and type(layer.mlp_input) is ink.AttentionResidual
    with decode.exact_inkling2_attn_res(layer):
        layer.train()
        called = []
        orig_launch = decode._attn_res_launch
        with monkeypatch.context() as mp:
            mp.setattr(decode, "_attn_res_launch", lambda *a, **k: called.append(a[4] is not None) or orig_launch(*a, **k))
            _equal(layer(x, list(blks)), ref); assert called == []
            for sub in (layer.attention_input, layer.input_layernorm, layer.mlp_input, layer.post_attention_layernorm):
                sub.eval()
            _equal(layer(x, list(blks)), ref); assert not any(called)
        layer.eval()
        for attr in ("input_layernorm", "post_attention_layernorm", "attention_input", "mlp_input"):
            orig_sub = getattr(layer, attr)
            hits = []
            base_sub = ink.AttentionResidual if isinstance(orig_sub, ink.AttentionResidual) else nn.RMSNorm
            class _Wrapped(base_sub):
                def __init__(self, _o = orig_sub):
                    nn.Module.__init__(self)
                    for k, v in _o.items(): self[k] = v
                    for k, v in vars(_o).items():
                        if k not in ("_unsloth_attn_res_scopes",): setattr(self, k, v)
                def __call__(self, *a, _o = orig_sub, _h = hits, **k):
                    _h.append(1); return _o(*a, **k)
            setattr(layer, attr, _Wrapped())
            try:
                _equal(layer(x, list(blks)), ref); assert hits == [1]
            finally:
                setattr(layer, attr, orig_sub)
        for target_mod, name in [(ink, "_attention_residual"), (ink, "_cache_padding_mask"), (nn.RMSNorm, "__call__"),
                                 (ink.AttentionResidual, "__call__"), (ink.DecoderLayer, "__call__"),
                                 (type(layer.mlp_input), "__call__")]:
            orig_fn = getattr(target_mod, name); hits = []
            with monkeypatch.context() as mp:
                mp.setattr(target_mod, name, lambda *a, _f = orig_fn, _h = hits, **k: _h.append(1) or _f(*a, **k))
                _equal(layer(x, list(blks)), ref); assert hits
        with monkeypatch.context() as mp:
            mp.setattr(mx.fast, "rms_norm", half); _equal(layer(x, list(blks)), ref_half)
        with monkeypatch.context() as mp:
            mp.setitem(layer, "input_layernorm", 0)
            with pytest.raises(TypeError, match = "not callable"):
                layer(x, list(blks))
        with monkeypatch.context() as mp:
            mp.setattr(decode, "_ATTN_RES_VERIFIED", {})
            compiled = mx.compile(lambda inp, b0: layer(inp, [b0]))
            _equal(compiled(x, blks[0]), ref)
            _equal(compiled(x, blks[0]), ref)
            assert not decode._ATTN_RES_VERIFIED
        with monkeypatch.context() as mp:
            mp.setattr(decode, "_ATTN_RES_VERIFIED", {})
            mp.setattr(decode, "_attn_res_launch", lambda *a, **k: mx.full((*a[1].shape[:-1], a[1].shape[-1]) if a[4] is not None else (*a[1].shape[:-1], 1, a[1].shape[-1]), float("nan"), a[6]))
            _equal(layer(x, list(blks)), ref)
            assert decode._ATTN_RES_VERIFIED and not any(decode._ATTN_RES_VERIFIED.values())
    with monkeypatch.context() as mp:
        mp.setattr(mx.fast, "rms_norm", half)
        with decode.exact_inkling2_attn_res(layer):
            _equal(layer(x, list(blks)), ref_half)


@pytest.mark.parametrize("rank, hidden, layout", [(16, 256, "column"), (64, 256, "column"), (16, 320, "column"),
                                                  (20, 256, "column"), (64, 1024, "row"), (16, 256, "mixed"), (16, 256, "offset-down"),
                                                  (16, 256, "offset-gates"), (16, 256, "offset-column"), (16, 256, "fp32"),
                                                  (16, 320, "column-8")])
def test_exact_inkling2_message_controller_verify_rows_fuse_bitwise(monkeypatch, rank, hidden, layout):
    language = pytest.importorskip("mlx_vlm.models.inkling2.language", reason = "mlx-vlm < 0.8.1 has no Inkling 2")
    from unsloth_zoo.mlx import attention
    if layout == "column-8":
        monkeypatch.setattr(decode, "_mcv_simds", lambda parts: min(parts, 8))
        layout = "column"
    from mlx_vlm.models.cache import make_prompt_cache
    from mlx_vlm.models.inkling2.config import TextConfig
    from unsloth_zoo.mlx.speculative import DraftController, SpeculativeEngine
    lm = language.LanguageModel(TextConfig.from_dict(dict(
        hidden_size = hidden, num_hidden_layers = 6, vocab_size = 512, unpadded_vocab_size = 512, num_attention_heads = 4,
        num_key_value_heads = 2, head_dim = 64, swa_num_attention_heads = 4, swa_num_key_value_heads = 2, swa_head_dim = 64,
        sliding_window_size = 16, intermediate_size = 128, n_routed_experts = 8, num_experts_per_tok = 2,
        n_layers_per_attn_res_block = 2, d_rel = 16, rel_extent = 64, log_scaling_n_floor = None,
        loop_config = dict(core_start = 2, core_end = 4, num_passes = 3, gate_rank = rank))))
    lm.update(nn.utils.tree_unflatten([(k, mx.random.normal(v.shape, key = mx.random.key(i + 1)) * 0.1)
                                       for i, (k, v) in enumerate(nn.utils.tree_flatten(lm.parameters()))]))
    lm.set_dtype(mx.float32 if layout == "fp32" else mx.bfloat16)
    offset = lambda w: mx.concatenate([w[:1, :1].reshape(1), mx.contiguous(w).reshape(-1)])[1:].reshape(w.shape)
    for path, module in lm.named_modules():
        if not isinstance(module, language.MessageController):
            continue
        if layout in ("column", "fp32", "offset-gates") or layout == "mixed" and path.endswith(".k"):
            module.down_weight = mx.contiguous(module.down_weight.T).T
        if layout == "offset-down":
            module.down_weight = offset(module.down_weight)
        if layout == "offset-gates":
            module.forget_weight, module.gain_weight = offset(module.forget_weight), offset(module.gain_weight)
        if layout == "offset-column":
            module.down_weight = offset(mx.contiguous(module.down_weight.T)).T
    lm.eval()
    mx.eval(lm.parameters())
    prompt = mx.array([[(7 * i + 3) % 500 + 2 for i in range(40)]])

    def verify(width, scope):
        engine = SpeculativeEngine(lm, DraftController(max_depth = 0, max_copy = 16))
        engine.cache = make_prompt_cache(lm)
        mx.eval(lm(prompt, cache = engine.cache).logits)
        with scope:
            logits = engine._verify(mx.array([[(13 * i + 1) % 500 + 2 for i in range(width)]]))[0]
            mx.eval(logits)
        return logits

    monkeypatch.setattr(decode, "_MC_PRE_POST_VERIFIED", {})
    widths = range(2, 9)
    refs = {width: verify(width, contextlib.nullcontext()) for width in widths}
    for width in widths:
        _equal(verify(width, decode.inference_scopes(lm)), refs[width])
    launches, picks = [], []
    for name in ("_mc_pre_kernel", "_mcv_down_kernel", "_mcv_up_kernel", "_mc_t1_fin_kernel", "_mc_post_kernel"):
        build = getattr(decode, name)
        monkeypatch.setattr(decode, name, lambda *a, b = build, n = name: lambda *k, **kw: launches.append(n) or b(*a)(*k, **kw))
    launch = decode._mc_pre_post_launch
    monkeypatch.setattr(decode, "_mc_pre_post_launch", lambda *a: picks.append((len(a[0]), *a[10:])) or launch(*a))
    nax, gen = attention._stock_runs_nax(), decode._gpu_generation()
    column, row = "native" if nax else "splitk", "wide" if gen >= 15 else None
    strict = not nax and gen >= 15 and decode._gpu_class() not in ("g", "p")
    expected = {"column": {3: column, 1: column}, "fp32": {3: column, 1: column}, "offset-column": {3: column, 1: column},
                "row": {3: row, 1: row}, "mixed": {3: None, 1: row}}
    expected = sorted((n, down) for n in (3, 1) for _ in range(4) if (down := expected.get(layout, {}).get(n)))
    verified, legacy, ups = decode._mc_pre_post_verified, [], set()
    monkeypatch.setattr(decode, "_mc_pre_post_verified",
                        lambda *a: (legacy.append(verified(*a)) or legacy[-1]) if len(a) == 8 else verified(*a))
    for width in widths:
        launches.clear(), picks.clear(), legacy.clear()
        _equal(verify(width, decode.inference_scopes(lm)), refs[width])
        fused = sorted((p[0], p[1][0]) for p in picks if len(p) > 1)
        assert (len(picks) == 8 and fused == expected if strict else set(fused) <= set(expected)), (width, picks)
        assert len(picks) + legacy.count(False) == 8, (width, picks, legacy)
        assert all(p[1][1] in ("wide", "mma") for p in picks if len(p) > 1), (width, picks)
        count = [launches.count(name) for name in ("_mc_pre_kernel", "_mcv_down_kernel", "_mcv_up_kernel",
                                                   "_mc_t1_fin_kernel", "_mc_post_kernel")]
        assert count == [len(picks), sum(down != "native" for _, down in fused), len(fused), len(fused),
                         len(picks) - len(fused)], (width, launches)
        ups.update(p[1][1] for p in picks if len(p) > 1)
    assert len(ups) <= 1, ups


def test_exact_inkling2_message_controller_verify_rows_first_use_declines(monkeypatch):
    language = pytest.importorskip("mlx_vlm.models.inkling2.language", reason = "mlx-vlm < 0.8.1 has no Inkling 2")
    from unsloth_zoo.mlx import attention
    args = (language.MessageController.__call__, 256, 16, mx.bfloat16, mx.bfloat16, mx.bfloat16, 1e-6, 1e-6, 4, "splitk")
    weight = lambda *shape: (mx.random.normal(shape) * 0.2).astype(mx.bfloat16)
    ctrl = decode._MCStub(weight(512, 16).T, weight(256, 16), weight(256, 16), 1e-6)
    mx.eval(ctrl[:3])
    monkeypatch.setenv("UNSLOTH_MLX_NAX", "0")
    monkeypatch.setattr(decode.nax, "_nax_gpu", lambda: True)
    monkeypatch.setattr(decode.nax, "_stock_nax_kernels", lambda: True)
    monkeypatch.setattr(decode, "_MC_PRE_POST_VERIFIED", {})
    with monkeypatch.context() as mp:
        mp.setenv("UNSLOTH_MLX_INKLING2_MC_MULTI_ROW", "0")
        assert decode._mcv_down((ctrl,), 256, 16) is None
    assert decode._mcv_down((ctrl,), 256, 16) == "native"
    assert decode._mc_pre_post_verified(*args[:-1], "native") in ("wide", False)
    assert all(v != "mma" for v in decode._MC_PRE_POST_VERIFIED.values())
    monkeypatch.undo()
    monkeypatch.setattr(attention, "_stock_runs_nax", lambda: True)
    monkeypatch.setattr(decode, "_MC_PRE_POST_VERIFIED", {})
    assert decode._mc_pre_post_verified(*args) in ("wide", False)
    built, kernel = [], decode._mcv_down_kernel
    monkeypatch.setattr(decode, "_mcv_down_kernel", lambda *a: built.append(a) or kernel(*a))
    assert decode._mc_pre_post_verified(*args, 3) == decode._mc_pre_post_verified(*args)
    assert built and all(a[0] == 3 for a in built), built
    monkeypatch.undo()
    monkeypatch.setattr(decode, "_MC_PRE_POST_VERIFIED", {})
    shared, seen, launch = decode._mc_pre_post_verified(*args, 3), [], decode._mc_pre_post_launch
    monkeypatch.setattr(decode, "_mc_pre_post_launch", lambda *a: seen.append(a) or launch(*a))
    assert decode._mc_pre_post_verified(*args, 3, False, False) == shared, shared
    assert seen and all(len(a[1]) == 3 and a[8:10] == (False, False) and (a[5] is None or len(a[5]) == 3)
                        for a in seen), seen
    up = decode._mcv_up_kernel
    monkeypatch.setattr(decode, "_mcv_up_kernel", lambda *a: lambda *k, **kw: (
        lambda outs: [*outs[:2], outs[2] + 1, *outs[3:]])(up(*a)(*k, **kw)))
    assert decode._mc_pre_post_verified(*args[:-2], 5, "splitk", 3, False, False) is False
    calls = []
    monkeypatch.setattr(decode, "_mcv_up_kernel", up)
    monkeypatch.setattr(decode, "_mcv_simds", lambda parts: 64)
    monkeypatch.setattr(decode, "_mcv_down_kernel", lambda *a: calls.append(a) or kernel(*a))
    assert decode._mc_pre_post_verified(*args) is False and decode._mc_pre_post_verified(*args) is False
    assert len(calls) == 1, calls


def _inkling2_mc_model(hidden = 256, gate_rank = 16):
    ink = pytest.importorskip("mlx_vlm.models.inkling2.language", reason = "mlx-vlm < 0.8.1 has no Inkling 2")
    mx.random.seed(23)
    cfg = ink.TextConfig(
        model_type = "inkling2_loop", vocab_size = 64, unpadded_vocab_size = 64, hidden_size = hidden,
        num_hidden_layers = 6, num_attention_heads = 4, num_key_value_heads = 2, head_dim = hidden // 4,
        swa_num_attention_heads = 4, swa_num_key_value_heads = 2, swa_head_dim = hidden // 4,
        intermediate_size = hidden // 2, n_routed_experts = 4, num_experts_per_tok = 2,
        sliding_window_size = 16, local_layer_ids = [0, 1, 2, 4],
        n_layers_per_attn_res_block = 2, attn_res_normalize_values = True,
        loop_config = {"core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": gate_rank},
    )
    model = ink.TextModel(cfg)
    model.set_dtype(mx.bfloat16)
    model.message_queries = (mx.random.normal(model.message_queries.shape) * 0.5).astype(mx.float32)
    for path, module in model.named_modules():
        if isinstance(module, ink.AttentionResidual):
            module.query = (mx.random.normal(module.query.shape) * 0.5).astype(mx.float32)
        elif isinstance(module, nn.RMSNorm) and isinstance(module.get("weight"), mx.array):
            module.weight = (mx.random.normal(module.weight.shape) * 0.25 + 1.0).astype(mx.bfloat16)
        elif isinstance(module, ink.MessageController):
            dw = (mx.random.normal((2, hidden, gate_rank)) * 0.2).astype(mx.bfloat16).transpose(2, 0, 1).reshape(gate_rank, -1)
            gates = (mx.random.normal((gate_rank, 2 * hidden)) * 0.2).astype(mx.bfloat16)
            if "layers.2." in path:
                module.down_weight = dw
                module.forget_weight = mx.contiguous(gates[:, hidden:].T)
                module.gain_weight = mx.contiguous(gates[:, :hidden].T)
            else:
                module.down_weight = mx.contiguous(dw)
                module.forget_weight = gates[:, hidden:].T
                module.gain_weight = gates[:, :hidden].T
    model.eval()
    mx.eval(model.parameters())
    return ink, cfg, model


def test_exact_inkling2_message_controller_matches_stock_and_composes(monkeypatch):
    ink, cfg, model = _inkling2_mc_model(hidden = 256, gate_rank = 16)
    ids_t1, ids_t4 = mx.array([[4]], mx.int32), mx.array([[2, 6, 8, 10]], mx.int32)
    ids_b2 = mx.array([[1, 5], [3, 7]], mx.int32)
    ref_t1, ref_t4 = model(ids_t1), model(ids_t4)
    ref_b2, ref_caps = model(ids_b2, capture_layer_ids = [2, 4, len(model.layer_indices)])
    mx.eval(ref_t1, ref_t4, ref_b2, ref_caps)
    monkeypatch.setattr(decode, "_MC_T1_VERIFIED", {})
    monkeypatch.setattr(decode, "_MC_PRE_POST_VERIFIED", {})
    seen_t1, seen_pp, seen_ar = [], [], []
    def count(launch, seen):
        def counted(*args):
            seen.append((len(args[0]), args[5] is not None, args[8]))
            return launch(*args)
        return counted
    monkeypatch.setattr(decode, "_mc_t1_launch", count(decode._mc_t1_launch, seen_t1))
    monkeypatch.setattr(decode, "_mc_pre_post_launch", count(decode._mc_pre_post_launch, seen_pp))
    launch_ar = decode._attn_res_launch
    monkeypatch.setattr(decode, "_attn_res_launch", lambda *a: seen_ar.append(a[4] is not None) or launch_ar(*a))
    with decode.inference_scopes(model):
        mx.eval(model(ids_t1), model(ids_t4))
        for ids, ref, seen in ((ids_t1, ref_t1, seen_t1), (ids_t4, ref_t4, seen_pp), (ids_b2, ref_b2, seen_pp)):
            seen.clear()
            if ids is ids_b2:
                got, caps = model(ids, capture_layer_ids = [2, 4, len(model.layer_indices)])
                for g, r in zip(caps, ref_caps): _equal(g, r)
            else:
                got = model(ids)
            _equal(got, ref)
            assert {(3, True, True), (3, True, False), (1, True, True)} <= set(seen)
    assert not mx.array_equal(ref_b2[0], ref_b2[1]).item()
    assert not mx.array_equal(ref_b2[:, 0], ref_b2[:, -1]).item()
    assert decode._MC_T1_VERIFIED and all(decode._MC_T1_VERIFIED.values())
    assert decode._MC_PRE_POST_VERIFIED and all(decode._MC_PRE_POST_VERIFIED.values())
    layer, held = model.layers[2], ("_unsloth_attn_res", "_unsloth_mc_")
    scopes = (decode.exact_inkling2_attn_res, decode.exact_inkling2_message_controller)
    x, block = (mx.random.normal((1, 1, 256)).astype(mx.bfloat16) for _ in range(2))
    messages = mx.random.normal((1, 1, 4, 256))
    refs = [layer(x, [block], messages=m, speculative_verify=True) for m in (None, messages)]
    verify_args = []
    mlp_call = type(layer.mlp).__call__
    def record_verify(self, *args, **kwargs):
        verify_args.append(kwargs.get("speculative_verify"))
        return mlp_call(self, *args, **kwargs)
    monkeypatch.setattr(type(layer.mlp), "__call__", record_verify)
    for first, second in (scopes, scopes[::-1]):
        a, b, b2 = first(model), second(model), second(model)
        a.__enter__(); b.__enter__(); b.__exit__(None, None, None)
        for scope in (first, second):
            controller = scope is scopes[1]
            m = messages if controller else None
            mx.eval(layer(x, [block], messages=m))
            seen_t1.clear(); seen_ar.clear(); verify_args.clear()
            _equal(layer(x, [block], messages=m, speculative_verify=True), refs[controller])
            assert verify_args == [True]
            assert type(layer) is not ink.DecoderLayer
            assert ((3, True, True) in seen_t1 if scope is scopes[1] else True in seen_ar)
            if scope is first:
                b2.__enter__(); a.__exit__(None, None, None)
        b2.__exit__(None, None, None)
        assert type(layer) is ink.DecoderLayer and not any(k.startswith(held) for k in vars(layer))
        class _Swap(ink.DecoderLayer): pass
        for replacement in (ink.DecoderLayer, _Swap):
            with first(model):
                layer.__class__ = replacement
                with second(model):
                    assert type(layer) is replacement
                    assert ("_unsloth_mc_ctx" if second is scopes[1] else "_unsloth_attn_res_ctx") not in vars(layer)
            assert type(layer) is replacement and not any(k.startswith(held) for k in vars(layer))
            layer.__class__ = ink.DecoderLayer
    with monkeypatch.context() as mp:
        mp.setenv("UNSLOTH_MLX_INKLING2_ATTN_RES", "0")
        seen_t1.clear()
        with decode.inference_scopes(model):
            _equal(model(ids_t1), ref_t1)
        assert seen_t1


def test_exact_inkling2_message_controller_single_row_layouts(monkeypatch):
    ink = pytest.importorskip("mlx_vlm.models.inkling2.language", reason = "mlx-vlm < 0.8.1 has no Inkling 2")
    seen = []
    for name in ("_mc_t1_launch", "_mc_pre_post_launch"):
        launch = getattr(decode, name)
        monkeypatch.setattr(decode, name, lambda *a, n=name, f=launch: seen.append(n) or f(*a))
    for hidden, rank in ((256, 32), (248, 32), (96, 8), (256, 4)):
        cfg = SimpleNamespace(loop_config = SimpleNamespace(gate_rank = rank), hidden_size = hidden, rms_norm_eps = 1e-6)
        mc = ink.MessageController(cfg).eval()
        for dtype in (mx.bfloat16, mx.float16):
            def weight(shape):
                return (mx.random.normal(shape) * 0.2).astype(dtype)
            dw = weight((rank, 2 * hidden))
            wide = weight((hidden, 2 * rank))
            col = weight((rank, 2 * hidden))[:, :hidden].T
            row, padded, strided = mx.contiguous(col), wide[:, :rank], wide[:, ::2]
            mx.eval(dw, col, row, padded, strided)
            x, m = (mx.random.normal((1, 3, 2 * hidden))[..., i::2] for i in (0, 1))
            mc.down_weight = dw
            with decode.exact_inkling2_message_controller(mc):
                for fw, gw, admit in ((row, row, True), (col, col, True), (col, row, False), (row, col, False),
                                      (padded, padded, False), (strided, strided, False)):
                    mc.forget_weight, mc.gain_weight = fw, gw
                    for rows in (1, 3):
                        xx, mm = x[:, :rows], m[:, :rows]
                        ref = ink.MessageController.__call__(mc, xx, mm)
                        mx.eval(mc(xx, mm))
                        seen.clear()
                        _equal(mc(xx, mm), ref)
                        expect_t1 = admit and rows == 1 and (hidden, rank) == (256, 32)
                        assert seen == ["_mc_t1_launch" if expect_t1 else "_mc_pre_post_launch"]
                if (hidden, rank) == (256, 32):
                    other = weight((rank, hidden)).T
                    mx.eval(other)
                    mc.forget_weight, mc.gain_weight = col, other
                    xx, mm = x[:, :1], m[:, :1]
                    mx.eval(mc(xx, mm))
                    other[:] = row
                    mx.eval(other)
                    seen.clear()
                    _equal(mc(xx, mm), ink.MessageController.__call__(mc, xx, mm))
                    assert seen == ["_mc_pre_post_launch"]
            if (hidden, rank) != (256, 32):
                break


def test_exact_inkling2_message_controller_single_row_down_walk(monkeypatch):
    ink = pytest.importorskip("mlx_vlm.models.inkling2.language", reason = "mlx-vlm < 0.8.1 has no Inkling 2")
    seen = []
    launch = decode._mc_t1_launch
    monkeypatch.setattr(decode, "_mc_t1_launch", lambda *a: seen.append(1) or launch(*a))
    monkeypatch.setattr(decode, "_MC_T1_VERIFIED", {})
    for hidden in (320, 258, 257):
        cfg = SimpleNamespace(loop_config = SimpleNamespace(gate_rank = 16), hidden_size = hidden, rms_norm_eps = 1e-6)
        mc = ink.MessageController(cfg).eval()
        ks = mx.random.split(mx.random.key(hidden), 5)
        down = mx.random.normal((2, hidden, 16), key = ks[0]) * 0.2
        x, m = (mx.random.normal((1, 1, hidden), key = k) * 2.0 for k in ks[3:])
        if hidden == 320:
            down, m = mx.stack([down[0], -down[0]]) * 1e4, x
        mc.down_weight = down.astype(mx.bfloat16).transpose(2, 0, 1).reshape(16, -1)
        if hidden == 257:
            mc.down_weight = mx.pad(mx.contiguous(mc.down_weight.T), ((0, 0), (0, 4)))[:, :16].T
        mc.forget_weight, mc.gain_weight = ((mx.random.normal((hidden, 16), key = k) * 0.2).astype(mx.bfloat16) for k in ks[1:3])
        mx.eval(mc.parameters(), x, m)
        assert memoryview(mc.down_weight.T).strides == ((40 if hidden == 257 else 32), 2)
        ref = ink.MessageController.__call__(mc, x, m)
        with decode.exact_inkling2_message_controller(mc):
            mx.eval(mc(x, m))
            seen.clear()
            _equal(mc(x, m), ref)
        assert seen == [1]
    assert len(decode._MC_T1_VERIFIED) == 3 and all(decode._MC_T1_VERIFIED.values())


def test_exact_inkling2_message_controller_first_use_check_sees_summation_order(monkeypatch):
    ink = pytest.importorskip("mlx_vlm.models.inkling2.language", reason = "mlx-vlm < 0.8.1 has no Inkling 2")
    native = ink.MessageController.__call__

    def regrouped(ctrls, xs, msgs, offset, slots, norm_weights, norm_eps, out_dtype, *_):
        c, x, m = ctrls[0], xs[0], msgs[..., offset, :]
        half = x.shape[-1]
        dw = c.down_weight.astype(mx.float32)
        xn, mn = (mx.fast.rms_norm(v, None, c.eps).astype(c.down_weight.dtype).astype(mx.float32) for v in (x, m))
        h = (xn @ dw[:, :half].T + mn @ dw[:, half:].T).astype(c.down_weight.dtype).astype(mx.float32)
        out = (1 - mx.tanh(h @ c.forget_weight.T)) * x + mx.tanh(h @ c.gain_weight.T) * m
        return [mx.fast.rms_norm(out, norm_weights[0], norm_eps).astype(out_dtype)]

    ks = mx.random.split(mx.random.key(5), 5)
    stub = decode._MCStub(*((mx.random.normal(s, key = k) * 0.2).astype(mx.bfloat16)
                            for s, k in zip(((16, 512), (256, 16), (256, 16)), ks)), 1e-6)
    x, m = (mx.random.normal((1, 1, 256), key = k) for k in ks[3:])
    nw = mx.ones((256,), mx.bfloat16)
    _equal(regrouped((stub,), (x,), m[..., None, :], 0, 1, (nw,), 1e-6, mx.bfloat16)[0],
           mx.fast.rms_norm(native(stub, x, m), nw, 1e-6).astype(mx.bfloat16))
    monkeypatch.setattr(decode, "_MC_T1_VERIFIED", {})
    monkeypatch.setattr(decode, "_mc_t1_launch", regrouped)
    assert not decode._mc_t1_verified(native, 256, 16, mx.bfloat16, mx.bfloat16, mx.bfloat16, 1e-6, 1e-6)


def test_exact_inkling2_message_controller_reuses_graph_with_updated_weight(monkeypatch):
    ink, _, model = _inkling2_mc_model()
    mc = model.layers[2].controllers["attn"]
    x, m = mx.random.normal((1, 1, 256)), mx.random.normal((1, 1, 256))
    fields, parameters = set(vars(mc)), set(mc)
    builds, calls = [], []
    kernel, launch = decode._mc_t1_down_kernel, decode._mc_t1_launch
    monkeypatch.setattr(decode, "_mc_t1_down_kernel", lambda *a: builds.append(1) or kernel(*a))
    monkeypatch.setattr(decode, "_mc_t1_launch", lambda *a: calls.append(1) or launch(*a))
    decode._mc_t1_compiled.cache_clear()
    with decode.exact_inkling2_message_controller(mc):
        with decode.exact_inkling2_message_controller(mc):
            before = mc(x, m)
            mx.eval(before)
            assert builds and calls
        gate = mc.gain_weight
        strides = memoryview(gate).strides
        gate[:] = -gate
        mx.eval(gate)
        assert mc.gain_weight is gate and memoryview(gate).strides == strides
        ref = ink.MessageController.__call__(mc, x, m)
        assert not mx.array_equal(before, ref).item()
        calls.clear()
        builds.clear()
        for _ in range(2):
            _equal(mc(x, m), ref)
        assert calls == [1, 1] and builds == []
    assert "_unsloth_mc_layout" not in vars(mc)
    assert set(vars(mc)) == fields and set(mc) == parameters


def test_exact_inkling2_message_controller_compiled_weight_inputs(monkeypatch):
    ink, _, model = _inkling2_mc_model()
    mc = model.layers[2].controllers["attn"]
    x, m = mx.random.normal((1, 1, 256)), mx.random.normal((1, 1, 256))
    weights = mc.down_weight, mc.forget_weight, mc.gain_weight
    def call(x, m, dw, fw, gw):
        with monkeypatch.context() as mp:
            for name, w in zip(("down_weight", "forget_weight", "gain_weight"), (dw, fw, gw)):
                mp.setitem(mc, name, w)
            return mc(x, m)
    ref = mx.compile(call)(x, m, *weights)
    with decode.exact_inkling2_message_controller(mc):
        mx.eval(mc(x, m))
        monkeypatch.setattr(decode, "_mc_matrix_order", lambda *a: pytest.fail("inspected an opaque weight"))
        _equal(mx.compile(lambda *args: call(*args))(x, m, *weights), ref)
        lazy = weights[1] + 1
        _equal(call(x, m, weights[0], lazy, weights[2]),
               ink.MessageController.__call__(SimpleNamespace(down_weight=weights[0], forget_weight=lazy,
                                                             gain_weight=weights[2], eps=mc.eps), x, m))


def test_exact_inkling2_message_controller_edge_cases_and_fallbacks(monkeypatch):
    ink, _, model = _inkling2_mc_model(hidden = 256, gate_rank = 16)
    sl_layer, gl_layer = model.layers[2], model.layers[3]
    x = mx.random.normal((1, 3, 256)).astype(mx.bfloat16)
    x1 = x[:, :1, :]
    blks = [mx.random.normal((1, 3, 256)).astype(mx.bfloat16)]
    blks1 = [b[:, :1, :] for b in blks]
    msgs = mx.random.normal((1, 3, 4, 256)).astype(mx.float32)
    msgs1 = msgs[:, :1, :, :]
    ref_sl, ref_sl1 = sl_layer(x, list(blks), messages = msgs), sl_layer(x1, list(blks1), messages = msgs1)
    ref_gl = gl_layer(x, list(blks), messages = msgs)
    mx.eval(ref_sl, ref_sl1, ref_gl)
    half = lambda *a, _f = mx.fast.rms_norm: _f(*a) * 0.5
    with monkeypatch.context() as mp:
        mp.setattr(mx.fast, "rms_norm", half); ref_half = sl_layer(x, list(blks), messages = msgs); mx.eval(ref_half)
    monkeypatch.setenv("UNSLOTH_MLX_INKLING2_MESSAGE_CTRL", "0")
    with decode.exact_inkling2_message_controller(sl_layer):
        assert type(sl_layer) is ink.DecoderLayer and type(sl_layer.controllers["attn"]) is ink.MessageController
    monkeypatch.setenv("UNSLOTH_MLX_INKLING2_MESSAGE_CTRL", "1")
    with pytest.raises(RuntimeError):
        with decode.exact_inkling2_message_controller(sl_layer):
            with decode.exact_inkling2_message_controller(sl_layer):
                assert sl_layer._unsloth_mc_scopes == 2
                raise RuntimeError("boom")
    assert type(sl_layer) is ink.DecoderLayer and "_unsloth_mc_scopes" not in vars(sl_layer)
    assert type(sl_layer.controllers["mlp"]) is ink.MessageController and "_unsloth_mc_scopes" not in vars(sl_layer.controllers["mlp"])
    with decode.exact_inkling2_message_controller(sl_layer), decode.exact_inkling2_message_controller(gl_layer):
        sl_layer.train()
        called = []
        orig_pp, orig_t1 = decode._mc_pre_post_launch, decode._mc_t1_launch
        with monkeypatch.context() as mp:
            mp.setattr(decode, "_mc_pre_post_launch", lambda *a, **k: called.append(a[5] is not None) or orig_pp(*a, **k))
            mp.setattr(decode, "_mc_t1_launch", lambda *a, **k: called.append(a[5] is not None) or orig_t1(*a, **k))
            _equal(sl_layer(x, list(blks), messages = msgs), ref_sl); assert called == []
            for sub in (*sl_layer.controllers.values(), sl_layer.input_layernorm, sl_layer.post_attention_layernorm):
                sub.eval()
            _equal(sl_layer(x, list(blks), messages = msgs), ref_sl); assert not any(called)
        sl_layer.eval()
        for key in ("k", "mlp"):
            orig_c = sl_layer.controllers[key]; hits = []
            class _WrappedMC(ink.MessageController):
                def __init__(self, _o = orig_c):
                    nn.Module.__init__(self)
                    for k, v in _o.items(): self[k] = v
                    for k, v in vars(_o).items():
                        if not k.startswith("_unsloth_mc_"): setattr(self, k, v)
                def __call__(self, *a, _o = orig_c, _h = hits, **k):
                    _h.append(1); return _o(*a, **k)
            sl_layer.controllers[key] = _WrappedMC()
            try:
                _equal(sl_layer(x, list(blks), messages = msgs), ref_sl); assert hits == [1]
            finally:
                sl_layer.controllers[key] = orig_c
        for lyr, attr, ref_out in [(sl_layer, "input_layernorm", ref_sl), (sl_layer, "post_attention_layernorm", ref_sl), (gl_layer, "q_input_layernorm", ref_gl)]:
            orig_n = getattr(lyr, attr); hits = []
            class _WrappedNorm(nn.RMSNorm):
                def __init__(self, _o = orig_n):
                    nn.Module.__init__(self)
                    for k, v in _o.items(): self[k] = v
                    for k, v in vars(_o).items(): setattr(self, k, v)
                def __call__(self, *a, _o = orig_n, _h = hits, **k):
                    _h.append(1); return _o(*a, **k)
            setattr(lyr, attr, _WrappedNorm())
            try:
                _equal(lyr(x, list(blks), messages = msgs), ref_out); assert hits
            finally:
                setattr(lyr, attr, orig_n)
        for target_mod, name in [(ink.MessageController, "__call__"), (ink, "_cache_padding_mask"), (nn.RMSNorm, "__call__"),
                                 (ink.DecoderLayer, "__call__"), (type(sl_layer.controllers["attn"]), "__call__")]:
            orig_fn = getattr(target_mod, name); hits = []
            with monkeypatch.context() as mp:
                mp.setattr(target_mod, name, lambda *a, _f = orig_fn, _h = hits, **k: _h.append(1) or _f(*a, **k))
                _equal(sl_layer(x, list(blks), messages = msgs), ref_sl); assert hits
        with monkeypatch.context() as mp:
            mp.setattr(mx.fast, "rms_norm", half); _equal(sl_layer(x, list(blks), messages = msgs), ref_half)
        with monkeypatch.context() as mp:
            mp.setitem(sl_layer, "input_layernorm", 0)
            with pytest.raises(TypeError, match = "not callable"):
                sl_layer(x, list(blks), messages = msgs)
        with monkeypatch.context() as mp:
            mp.setattr(decode, "_MC_PRE_POST_VERIFIED", {})
            compiled = mx.compile(lambda inp, b0, ms: sl_layer(inp, [b0], messages = ms))
            _equal(compiled(x, blks[0], msgs), ref_sl)
            assert decode._MC_PRE_POST_VERIFIED and all(decode._MC_PRE_POST_VERIFIED.values())
            _equal(compiled(x, blks[0], msgs), ref_sl)
        with monkeypatch.context() as mp:
            mp.setattr(decode, "_MC_PRE_POST_VERIFIED", {})
            mp.setattr(decode, "_MC_T1_VERIFIED", {})
            mp.setattr(decode, "_mc_pre_post_launch", lambda *a, **k: [mx.full(xi.shape, float("nan"), a[7]) for xi in a[1]])
            mp.setattr(decode, "_mc_t1_launch", lambda *a, **k: [mx.full(xi.shape, float("nan"), a[7]) for xi in a[1]])
            _equal(sl_layer(x, list(blks), messages = msgs), ref_sl)
            _equal(sl_layer(x1, list(blks1), messages = msgs1), ref_sl1)
            assert decode._MC_PRE_POST_VERIFIED and not any(decode._MC_PRE_POST_VERIFIED.values())
            assert decode._MC_T1_VERIFIED and not any(decode._MC_T1_VERIFIED.values())
    with monkeypatch.context() as mp:
        mp.setattr(mx.fast, "rms_norm", half)
        with decode.exact_inkling2_message_controller(sl_layer):
            _equal(sl_layer(x, list(blks), messages = msgs), ref_half)


def test_exact_inkling2_message_controller_fuses_fast_verify_blocks(monkeypatch):
    from unsloth_zoo.mlx import speculative
    ink, cfg, model = _inkling2_mc_model()
    verify_forward = getattr(pytest.importorskip("mlx_vlm.speculative.common"), "verify_forward", None)
    if verify_forward is None:
        pytest.skip(reason = "Installed mlx-vlm lacks chunked verify_forward")
    lm = ink.LanguageModel(cfg)
    lm.model = model
    lm.eval()
    calls = [mx.array([[4]], mx.int32), mx.array([[2, 6, 8, 10]], mx.int32), mx.array([[3, 9, 1, 7, 5, 11, 2, 6]], mx.int32)]
    wide = mx.array([[2, 6, 8, 10, 3, 9, 1, 7, 5, 11, 2, 6]], mx.int32)
    seen, fused = [], {}
    def plain(ids, verify):
        with decode.verify_block_attention() if verify else contextlib.nullcontext():
            return model(ids)
    def engine_verify(ids, marked, target = lm):
        cache = lm.make_cache()
        mx.eval(lm(mx.array([[1, 5, 7]], mx.int32), cache = cache).logits)
        seen.clear()
        with speculative._verify_buffer_budget(), decode.forward_tokens(ids.shape[1]), decode.verify_block_attention():
            if marked:
                out = lm(ids, cache = cache, speculative_verify = True)
                transaction = out.gdn_states
            else:
                out, transaction = verify_forward(target, ids, cache)
            mx.eval(out.logits)
        transaction.abort()
        return out.logits
    shapes = {False: [lambda ids: plain(ids, False)],
              True: [lambda ids: plain(ids, True), lambda ids: engine_verify(ids, True), lambda ids: engine_verify(ids, False)]}
    refs = {verify: [[shape(ids) for shape in fns] for ids in calls] for verify, fns in shapes.items()}
    chunked = lambda inputs, **kwargs: seen.append(("chunk", inputs.shape[1])) or lm(inputs, **kwargs)
    ref_wide = engine_verify(wide, False)
    mc = model.layers[2].controllers["attn"]
    x, m = mx.random.normal((1, 1, 256)), mx.random.normal((1, 1, 256))
    ref_mc = mc(x, m)
    mx.eval(refs, ref_mc, ref_wide)
    with decode.inference_scopes(model):
        mx.eval([shape(ids) for fns in shapes.values() for shape in fns for ids in calls], mc(x, m), engine_verify(wide, False))
    for name in ("_mc_t1_launch", "_mc_pre_post_launch", "_attn_res_launch"):
        launch = getattr(decode, name)
        monkeypatch.setattr(decode, name, lambda *a, f = launch, n = name: seen.append((n, len(a[0]))) or f(*a))
    for resident in (False, True):
        if resident:
            decode.serve_inference_only(model)
        for fast_verify in (True, False, True):
            for verify in (False, True):
                with decode.inference_scopes(model, fast_verify = fast_verify):
                    for i, ids in enumerate(calls):
                        for shape, ref in zip(shapes[verify], refs[verify][i]):
                            seen.clear()
                            _equal(shape(ids), ref)
                            baseline = fused.setdefault(i, list(seen))
                            assert any(n != "_attn_res_launch" for n, _ in baseline)
                            assert seen == baseline
                    if verify:
                        _equal(engine_verify(wide, False, chunked), ref_wide)
                        assert seen == [("chunk", 8), *fused[2], ("chunk", 4), *fused[1]]
                    seen.clear()
                    with decode.verify_block_attention() if verify else contextlib.nullcontext():
                        _equal(mc(x, m), ref_mc)
                    assert seen == [("_mc_t1_launch", 1)]
    decode.release_inference_only(model)
    assert not any(k.startswith("_unsloth_mc_") for _, m in model.named_modules() for k in vars(m))


def test_exact_inkling2_message_controller_fuses_engine_fast_verify_blocks(monkeypatch):
    from contextlib import ExitStack
    from unsloth_zoo.mlx import speculative
    from unsloth_zoo.mlx.generate import generation_mode
    ink, cfg, model = _inkling2_mc_model()
    lm = ink.LanguageModel(cfg)
    lm.model = model
    lm.set_dtype(mx.bfloat16)
    nn.quantize(lm, bits = 4, group_size = 64)
    lm.eval()
    mx.eval(lm.parameters())
    status = decode.fast_verify_available(lm)
    if not status.available:
        pytest.skip(reason = f"Fast Verify lanes unavailable: {status.reason}")
    prompt, draft, seen = [1, 5, 7, 9, 3, 2, 8, 6], [4, 2, 6, 8, 10, 3, 9, 1, 7, 5, 11, 2], []
    def verify(width):
        cache = lm.make_cache()
        mx.eval(lm(mx.array([prompt], mx.int32), cache = cache).logits)
        engine = speculative.SpeculativeEngine(lm, speculative.DraftController(max_depth = 15, max_copy = 16))
        engine.add(speculative.EngineRow(cache, draft[0], prompt))
        seen.clear()
        with mx.stream(engine._stream), ExitStack() as budget:
            engine._round_budget = budget
            engine._size_round_budget(width)
            logits, _, transaction = engine._verify(mx.array([draft[:width]], mx.int32))
            mx.eval(logits)
        transaction.abort()
        return logits, list(seen)
    for name in ("_mc_t1_launch", "_mc_pre_post_launch"):
        launch = getattr(decode, name)
        monkeypatch.setattr(decode, name, lambda *a, f = launch, n = name: seen.append((n, len(a[0]))) or f(*a))
    plain = {}
    with decode.inference_scopes(lm):
        for width in (4, 8):
            ids = mx.array([draft[:width]], mx.int32)
            mx.eval(lm(ids).logits)
            seen.clear()
            mx.eval(lm(ids).logits)
            plain[width] = list(seen)
    assert plain[4] and plain[8]
    with monkeypatch.context() as mp:
        mp.setenv("UNSLOTH_MLX_INKLING2_MESSAGE_CTRL", "0")
        with generation_mode(lm, call = ("batch", "speculative"), fast_verify = True):
            refs = {width: verify(width) for width in (4, 12)}
    assert not any(launches for _, launches in refs.values())
    with generation_mode(lm, call = ("batch", "speculative"), fast_verify = True):
        assert decode._fast_verify_held(lm) and lm._unsloth_lane_verify_scopes
        assert any(vars(m).get("_unsloth_lane_qmm") for _, m in lm.named_modules())
        mx.eval([verify(width)[0] for width in (4, 12)])
        for width, expected in ((4, plain[4]), (12, plain[8] + plain[4])):
            logits, launches = verify(width)
            _equal(logits, refs[width][0])
            assert launches == expected


def _inkling2_submit_lm(looped = True):
    cfg_mod = pytest.importorskip("mlx_vlm.models.inkling2.config")
    lang_mod = pytest.importorskip("mlx_vlm.models.inkling2.language")
    cfg = cfg_mod.TextConfig(
        model_type = "inkling2_loop_text" if looped else "inkling2_text", hidden_size = 32, num_hidden_layers = 6,
        vocab_size = 64, unpadded_vocab_size = 64, num_attention_heads = 2, num_key_value_heads = 1, head_dim = 16,
        swa_num_attention_heads = 2, swa_num_key_value_heads = 1, swa_head_dim = 16, d_rel = 4, rel_extent = 8,
        sliding_window_size = 8, intermediate_size = 32, n_routed_experts = 4, num_experts_per_tok = 2,
        n_layers_per_attn_res_block = 1,
        layer_types = ["hybrid_sliding"] * 3 + ["full_attention", "hybrid_sliding", "full_attention"],
        loop_config = {"core_start": 2, "core_end": 4, "num_passes": 2, "gate_rank": 4} if looped else None)
    lm = lang_mod.LanguageModel(cfg)
    lm.update(nn.utils.tree_unflatten([(k, (mx.random.normal(v.shape, key = mx.random.key(i + 1)) * 0.1).astype(v.dtype))
                                       for i, (k, v) in enumerate(nn.utils.tree_flatten(lm.parameters()))]))
    lm.set_dtype(mx.bfloat16); lm.eval(); mx.eval(lm.parameters()); return lm, lang_mod


def test_inkling2_decode_submit_matches_stock_and_cadence(monkeypatch):
    lm, lang = _inkling2_submit_lm(looped = True); model = lm.model
    t1, t2 = mx.array([[7]], mx.int32), mx.array([[3, 11]], mx.int32)
    ref_cache = lm.make_cache(); ref_pre = model(t2, cache = ref_cache, skip_final_norm = True)
    ref_t1, ref_caps = model(t1, cache = ref_cache, skip_final_norm = False, capture_layer_ids = [1, 5, 8])
    ref_nc, ref_ver = model(t1), model(t2, skip_final_norm = True, speculative_verify = True)
    seen, calls, real_submit = [], [], decode._submit
    monkeypatch.setattr(decode, "_submit", lambda *a: (seen.append(len(calls)), real_submit(*a)))
    for layer in model.layers:
        orig = type(layer).__call__
        layer.__class__ = type("_CountedLayer", (type(layer),), {"__call__": lambda self, *a, _o = orig, **kw: (calls.append(1), _o(self, *a, **kw))[1]})
    with decode.exact_inkling2_decode_submit(lm):
        assert type(model) is not lang.TextModel; cache = lm.make_cache()
        _equal(model(t2, cache = cache, skip_final_norm = True), ref_pre); assert seen == []
        calls.clear(); out_t1, out_caps = model(t1, cache = cache, skip_final_norm = False, capture_layer_ids = [1, 5, 8])
        assert seen == [4, 8] and len(out_caps) == 3; _equal(out_t1, ref_t1); [_equal(g, e) for g, e in zip(out_caps, ref_caps)]
        seen.clear(); calls.clear(); _equal(model(t2, skip_final_norm = True, speculative_verify = True), ref_ver); assert seen == [4, 8]
        seen.clear(); calls.clear()
        with decode.native_lane_projections(): _equal(model(t1), ref_nc)
        assert seen == []; _equal(mx.compile(lambda inp: model(inp))(t1), ref_nc)
        with pytest.raises(ValueError, match = "async_eval"): mx.compile(lambda inp: model(inp, speculative_verify = True))(t2)
        from unsloth_zoo.mlx import generate as engine, speculative
        mb, stock = [], speculative._mlx_buffer_setting("MLX_MAX_MB_PER_BUFFER")
        cap = lambda: speculative._mlx_buffer_setting("MLX_MAX_MB_PER_BUFFER")
        monkeypatch.setattr(decode, "_submit", lambda *a: mb.append(cap()))
        scope = engine._DECODE_BUFFER_FLOOR.set([1000])
        try:
            with mx.config.scoped_update(MLX_MAX_MB_PER_BUFFER = 40):  # a stock cap below the floor
                model(t1); model(t2, skip_final_norm = True, speculative_verify = True)
        finally:
            engine._DECODE_BUFFER_FLOOR.reset(scope)
        assert mb == [1000, 1000, 40, 40] and cap() == stock
    assert type(model) is lang.TextModel and "_unsloth_inkling2_schedule" not in model.__dict__


def test_inkling2_decode_submit_scope_guards_and_restore(monkeypatch):
    looped, lang = _inkling2_submit_lm(looped = True)[0].model, _inkling2_submit_lm(looped = True)[1]
    for target in (_inkling2_submit_lm(looped = False)[0].model, _inkling2_submit_lm(looped = True)[0].model.train()):
        with decode.exact_inkling2_decode_submit(target): assert type(target) is lang.TextModel
    monkeypatch.setenv("UNSLOTH_MLX_INKLING2_DECODE_SUBMIT", "0")
    with decode.exact_inkling2_decode_submit(looped): assert type(looped) is lang.TextModel
    monkeypatch.delenv("UNSLOTH_MLX_INKLING2_DECODE_SUBMIT")
    with decode.exact_inkling2_decode_submit(looped):
        with decode.exact_inkling2_decode_submit(looped): assert looped._unsloth_inkling2_submit_scopes == 2
        assert type(looped) is not lang.TextModel and looped._unsloth_inkling2_submit_scopes == 1
        with pytest.raises(ValueError, match = "capture_layer_ids"): looped(mx.array([[1]], mx.int32), capture_layer_ids = [9])
        with pytest.raises(ValueError, match = "separate cache"): looped(mx.array([[1]], mx.int32), cache = [None])
        monkeypatch.setattr(lang.TextModel, "__call__", lambda *a, **k: "rebound"); assert looped(mx.array([[1]], mx.int32)) == "rebound"
    assert type(looped) is lang.TextModel and decode.exact_inkling2_decode_submit in {s.enter for s in decode.INFERENCE_SCOPES}


def _sc_layer(monkeypatch, channels = 128, conv_idx = 0, seed = 11):
    inkling = pytest.importorskip("mlx_vlm.models.inkling2.language", reason = "mlx-vlm < 0.8.1 has no Inkling 2")
    layer = inkling.ShortConvolution(channels, 4, conv_idx)
    layer.set_dtype(mx.bfloat16)
    layer.conv.weight = (mx.random.normal((channels, 4, 1), key = mx.random.key(seed)) * 0.4).astype(mx.bfloat16)
    layer.eval()
    with decode.fused_short_conv(layer):
        pass
    calls = []
    trapped = tuple(lambda *a, k = k, **kw: calls.append(1) or k(*a, **kw) for k in decode._SHORT_CONV_KERNELS)
    monkeypatch.setattr(decode, "_SHORT_CONV_KERNELS", trapped)
    def _call(fused, *a, want = 1, **kw):
        before = len(calls)
        with monkeypatch.context() as mp:
            mp.setattr(mx, "conv1d", (lambda *x, **y: pytest.fail("mx.conv1d called on fused call")) if fused and want else mx.conv1d)
            try:
                return layer(*a, **kw)
            finally:
                assert len(calls) - before == (want if fused else 0)
    return inkling, layer, calls, _call


@pytest.mark.parametrize("channels", [10, 128])
def test_fused_short_conv_parity_and_compact_state(channels, monkeypatch):
    inkling, layer, _, invoke = _sc_layer(monkeypatch, channels, 1, 11)
    k0, k1 = mx.random.split(mx.random.key(29), 2)
    cases = [(1, mx.bfloat16, mx.bfloat16, None), (4, mx.bfloat16, mx.float32, mx.bfloat16),
             (5, mx.float16, mx.bfloat16, mx.float16), (8, mx.bfloat16, mx.bfloat16, mx.float32),
             (9, mx.bfloat16, mx.float32, mx.float32), (17, mx.float32, mx.float16, mx.float32), (128, mx.bfloat16, mx.bfloat16, None)]
    rk = lambda t, k, dt: (mx.random.normal((2, t * 2, channels), key = k) * 1.5).astype(dt)[:, ::2, :]
    xs = [rk(t, k0, xdt) for t, xdt, _, _ in cases]
    rs = [None if rdt is None else rk(t, k1, rdt) for t, _, _, rdt in cases]
    m_hole = mx.array([[0, 0, 0, 1, 0, 0, 0, 1, 0], [0, 1, 1, 1, 0, 1, 1, 1, 1]], mx.bool_)
    m_int, orig_w = mx.array([[0, 2, 0, 0], [1, 0, 1, 0]], mx.int32), layer.conv.weight
    m_long = mx.array([[False] * 127 + [True], [False] * 40 + [True] * 80 + [False] * 8])
    mcases = [(xs[4][:, :9], m_hole, rs[4][:, :9], mx.bfloat16), (xs[4][:, :9], m_hole[::-1], rs[4][:, :9], mx.float32),
              (xs[1], m_hole[:, :4], rs[1], mx.bfloat16), (xs[6], m_long, None, mx.bfloat16)]
    sz_w = mx.broadcast_to(mx.array([[[-1], [-1], [-1], [1]]], mx.bfloat16), (channels, 4, 1))
    sz_xs = [mx.full((1, t, channels), -0.0, mx.bfloat16) for t in (1, 8, 9, 17)]
    def _run(cache, is_fused = False):
        outs = [invoke(is_fused, x, cache, None, r, odt) for x, (_, _, odt, _), r in zip(xs, cases, rs)]
        if is_fused:
            mx.eval(cache[1])
            assert mx.get_array_buffer_size(cache[1]) <= cache[1].nbytes * 2
        nocache = invoke(is_fused, xs[3], residual = rs[3], output_dtype = mx.float32)
        masks = [invoke(is_fused, xm, cache = cache, mask = m, residual = rm, output_dtype = odt) for xm, m, rm, odt in mcases]
        if is_fused:
            mx.eval(cache[1])
            assert mx.get_array_buffer_size(cache[1]) <= cache[1].nbytes * 2
        layer.conv.weight = sz_w
        sz = [invoke(is_fused, sx, residual = None, output_dtype = mx.float32) for sx in sz_xs]
        layer.conv.weight = orig_w
        int_out = invoke(is_fused, xs[1], cache = cache, mask = m_int, residual = rs[1], output_dtype = mx.bfloat16, want = 0)
        cont = invoke(is_fused, xs[0], cache = cache, residual = rs[0], output_dtype = mx.float32)
        return [*outs, *masks, *sz, nocache, int_out, cont, cache[1]]
    stock_res = _run(inkling.ArraysCache(2))
    with decode.inference_scopes(layer):
        assert type(layer).__name__ == "_FusedShortConv"
        fused_res = _run(inkling.ArraysCache(2), True)
    for ys, yf in zip(stock_res, fused_res):
        _equal(ys, yf)


@pytest.mark.parametrize(("commit", "widths"), [([12, 5], (6, 4, 8)), ([0, 3], (6, 4, 8)), (None, (6, 4, 8)),
                                             ([18, 9], (0, 9, 10)), (None, (0, 17, 0))])
def test_fused_short_conv_speculative_window_and_rollback(commit, widths, monkeypatch):
    inkling, layer, _, invoke = _sc_layer(monkeypatch, 128, 0, 41)
    w0, w1, w2 = widths
    x0, x1, x2, x3 = [(mx.random.normal((2, w, 128), key = mx.random.key(s)) * 1.5).astype(mx.bfloat16) if w else None
                      for w, s in ((w0, 42), (w1, 43), (w2, 44), (2, 45))]
    mc, ms = None, None
    if commit == [12, 5]:
        mc, ms = [4, 3], mx.array([[False, True, False, True], [True, False, True, True]])
    elif commit is None and w1 == 17:
        mc, ms = [12, 12], mx.array([[False] * 5 + [True, False] + [True] * 10, [True, False] * 8 + [True]])
    def _run(cache, is_fused = False):
        if x0 is not None:
            invoke(is_fused, x0, cache = cache)
        cache.start_speculation(w1 + w2)
        o1 = invoke(is_fused, x1, cache = cache, output_dtype = mx.float32)
        o2 = invoke(is_fused, x2, cache = cache, residual = x2) if x2 is not None else o1
        if is_fused:
            with pytest.raises(ValueError, match = "exceeds the cache history capacity"):
                invoke(True, x1[:, :1], cache = cache)
        cache.abort_speculation() if commit is None else cache.commit_speculation(commit)
        cont = invoke(is_fused, x3, cache = cache)
        res = [o1, o2, cont]
        if ms is not None:
            cache.start_speculation(w1)
            res.append(invoke(is_fused, x1, cache = cache, mask = ms))
            cache.commit_speculation(mc)
        return [*res, cache[0]]
    stock_res = _run(inkling.ArraysCache(1))
    with decode.fused_short_conv(layer):
        fused_res = _run(inkling.ArraysCache(1), is_fused = True)
    for a, b in zip(stock_res, fused_res):
        _equal(a, b)


def test_fused_short_conv_guards_fallbacks_and_ownership(monkeypatch):
    import copy, threading
    from unittest.mock import MagicMock
    inkling, layer, calls, _ = _sc_layer(monkeypatch, 128, 0, 71)
    sc, kernels = inkling.ShortConvolution, pytest.importorskip("mlx_vlm.models.inkling2.kernels")
    x = (mx.random.normal((2, 128, 128), key = mx.random.key(72)) * 1.5).astype(mx.bfloat16)
    expected = layer(x)
    def _pop(batch):
        c = inkling.ArraysCache(1)
        c[0] = mx.zeros((batch, 3, 128))
        return c
    def _check_compact():
        c = _pop(2)
        _equal(layer(x, cache = c), expected)
        mx.eval(c[0])
        assert mx.get_array_buffer_size(c[0]) <= c[0].nbytes * 2
    def _rebound_once(fn):
        seen = []
        with monkeypatch.context() as mp:
            mp.setattr(sc, "__call__", lambda self, *a, **kw: seen.append(1) or fn(*a, **kw))
            _equal(layer(x), expected)
        assert seen == [1]
    def _exit_conv(self):
        if decode._CONV_TAIL_OWNERS:
            s1.__exit__(None, None, None)
        return SimpleNamespace(weight = layer["conv"].weight)
    s1 = decode.compact_conv_state(layer)
    s1.__enter__()
    with decode.fused_short_conv(layer):
        saved_fused = layer.__call__
        with monkeypatch.context() as mp:
            mp.setenv("UNSLOTH_MLX_FUSED_SHORT_CONV", "0")
            _check_compact()
        with monkeypatch.context() as mp:
            mp.setattr(sc, "conv", property(_exit_conv), raising = False)
            _equal(layer(x), expected)
        assert type(layer).__name__ == "_FusedShortConv"
    tr = []
    with monkeypatch.context() as mp:
        mp.setattr(layer, "__class__", type("_Tracer", (sc,), {"__call__": lambda self, *a, **kw: tr.append(1) or saved_fused(*a, **kw)}))
        _equal(layer(x), expected)
    assert tr == [1]
    _rebound_once(saved_fused)
    s2, s1 = decode.fused_short_conv(layer), decode.compact_conv_state(layer)
    s2.__enter__()
    s1.__enter__()
    assert type(layer).__name__ == "_FusedShortConv"
    saved_s2 = layer.__call__
    s2.__exit__(None, None, None)
    assert type(layer).__name__ == "_CompactConvState"
    _check_compact()
    _rebound_once(saved_s2)
    s1.__exit__(None, None, None)
    assert type(layer) is sc and not decode._CONV_TAIL_OWNERS
    with decode.fused_short_conv(layer):
        s_comp = decode.compact_conv_state(layer)
        with monkeypatch.context() as mp:
            mp.delattr(kernels, "_divisor")
            s_comp.__enter__()
    _check_compact()
    with decode.fused_short_conv(layer):
        saved_race, bw_cls = layer.__call__, type(type(layer).__base__.__dict__["__call__"])
        orig_get, ready, err = bw_cls.__get__, threading.Event(), []
        def _exit_race():
            try:
                decode._CONV_TAIL_LOCK.release() if decode._CONV_TAIL_LOCK.acquire(blocking = False) else ready.set()
                s_comp.__exit__(None, None, None)
            except BaseException as exc:
                err.append(exc)
            finally:
                ready.set()
        race_t = threading.Thread(target = _exit_race)
        def _race_get(desc, inst, owner):
            race_t.start()
            assert ready.wait(5)
            return orig_get(desc, inst, owner)
        with monkeypatch.context() as mp:
            mp.setattr(bw_cls, "__get__", _race_get)
            _equal(saved_race(x, residual = x[:, :, :1]), sc.__call__(layer, x, residual = x[:, :, :1]))
        race_t.join(5)
        assert not race_t.is_alive()
        assert not err
        assert id(layer) not in decode._CONV_TAIL_OWNERS
    calls.clear()
    alt = sc(128, 4, 0).conv
    alt.weight = layer.conv.weight * 2.0
    with decode.fused_short_conv(layer):
        _equal(layer(x = x[:1]), expected[:1])
        _equal(mx.compile(lambda a: layer(a))(x), expected)
        with monkeypatch.context() as mp:
            mp.setattr(sc, "conv", property(lambda self: alt), raising = False)
            _equal(layer(x), sc.__call__(layer, x))
        assert len(calls) == 3
        calls.clear()
        saved = layer.__call__
        _equal(copy.copy(layer)(x), expected)
        _equal(layer(x, residual = x[:, :, :1]), sc.__call__(layer, x, residual = x[:, :, :1]))
        _equal(layer(x[:, :9], mask = mx.array([[True], [False]])), sc.__call__(layer, x[:, :9], mask = mx.array([[True], [False]])))
        _equal(layer(x, cache = type("ForeignCache", (inkling.ArraysCache,), {})(1)), expected)
        for setup in (lambda mp: mp.setenv("UNSLOTH_MLX_FUSED_SHORT_CONV", "0"), lambda mp: mp.setattr(layer, "_training", True),
                      lambda mp: mp.setitem(layer.__dict__, "conv", SimpleNamespace(weight = alt.weight)),
                      lambda mp: mp.setattr(layer, "kernel_size", 5),
                      lambda mp: mp.setattr(inkling, "math", SimpleNamespace(sqrt = lambda v: 1.0)),
                      lambda mp: mp.setattr(sc.__call__, "__code__", (lambda self, a, **kw: a + 1).__code__)):
            with monkeypatch.context() as mp:
                setup(mp)
                _equal(layer(x[:1, :4], cache = _pop(1)), sc.__call__(layer, x[:1, :4], cache = _pop(1)))
        g0, g1, mm = [], [], MagicMock(return_value = x + 3)
        def _gs(self, log, probe = False):
            log.append(1)
            if probe:
                _equal(saved(x), expected)
            return saved
        for target, out in ((property(functools.partial(_gs, log = g0)), expected), (mm, x + 3), (None, None),
                            (property(functools.partial(_gs, log = g1, probe = True)), expected), (property(lambda self: None), None),
                            (type("_CallableObj", (), {"__call__": lambda self, a: a + 4})(), x + 4),
                            (type("_NoneGet", (), {"__get__": None, "__call__": lambda self, a: a + 5})(), None)):
            with monkeypatch.context() as mp:
                mp.setattr(sc, "__call__", target)
                with pytest.raises(TypeError, match = "'NoneType' object is not callable") if out is None else contextlib.nullcontext():
                    _equal(layer(x), out)
        assert g0 == [1] and g1 == [1] and mm.call_args.args == (x,) and mm.call_count == 1
        mx.set_default_device(mx.cpu)
        try:
            _equal(layer(x), expected)
        finally:
            mx.set_default_device(mx.gpu)
        layer.__class__ = type("ForeignShort", (type(layer),), {})
        _equal(layer(x), expected)
        layer.__class__ = sc
        _equal(saved(x), expected)
        assert not calls
    assert type(layer) is sc and not decode._FUSED_SHORT_CONV_OWNERS
    for mod_obj, attr, val in ((kernels, "_divisor", None), (sc.__call__, "__defaults__", (None, None, None, mx.float32)),
                               (inkling.ArraysCache, "is_speculating", property(lambda self: False))):
        with monkeypatch.context() as mp:
            mp.delattr(mod_obj, attr) if val is None else mp.setattr(mod_obj, attr, val)
            with decode.fused_short_conv(layer):
                assert type(layer) is sc and (attr != "__defaults__" or layer(x).dtype == mx.float32)
    with pytest.raises(RuntimeError), decode.fused_short_conv(layer):
        raise RuntimeError("boom")
    assert type(layer) is sc and not decode._FUSED_SHORT_CONV_OWNERS


def _dc_layer(monkeypatch, channels = 128, num_heads = 4, hidden = 64, conv_idx = 0, seed = 11, quant = False, dt = mx.bfloat16):
    inkling = pytest.importorskip("mlx_vlm.models.inkling2.language", reason = "mlx-vlm < 0.8.1 has no Inkling 2")
    layer = inkling.DynamicShortConvolution(SimpleNamespace(sconv_kernel_size = 4, hidden_size = hidden), channels, num_heads, conv_idx)
    layer.static_weight = (mx.random.normal((4, channels), key = mx.random.key(seed)) * 0.4).astype(dt)
    layer.weight_proj.weight = (mx.random.normal((num_heads * 4, hidden), key = mx.random.key(seed + 1)) * 0.2).astype(dt)
    if quant:
        nn.quantize(layer, group_size = 64, bits = 8)
    layer.eval()
    monkeypatch.setattr(decode, "_DYN_CONV_VERDICTS", {})
    decode._fused_dyn_conv_class(inkling.DynamicShortConvolution, inkling.DynamicShortConvolution)
    events = []
    logged = lambda fn, tag: lambda *a, **kw: events.append(tag) or fn(*a, **kw)
    monkeypatch.setattr(decode, "_DYN_CONV_KERNELS", tuple(logged(k, "cand") for k in decode._DYN_CONV_KERNELS))
    def _call(fused, *a, fn = None, want = 1, max_cat = None, **kw):
        start = len(events)
        with monkeypatch.context() as mp:
            mp.setattr(mx, "concatenate", logged(mx.concatenate, "stock"))
            out = (layer if fn is None else fn)(*a, **kw)
        assert events[start:].count("cand") == (want if fused else 0)
        assert not fused or max_cat is None or events[start:].count("stock") <= max_cat
        return out
    return inkling, layer, events, _call


@pytest.mark.parametrize(("channels", "num_heads", "hidden", "quant"), [(12, 2, 64, False), (128, 4, 64, False), (1024, 8, 128, True)])
def test_fused_dynamic_conv_parity_and_compact_state(channels, num_heads, hidden, quant, monkeypatch):
    inkling, layer, _, invoke = _dc_layer(monkeypatch, channels, num_heads, hidden, 1, 11, quant)
    cases = [(1, mx.bfloat16), (2, mx.bfloat16), (4, mx.bfloat16), (5, mx.float16), (8, mx.bfloat16), (9, mx.bfloat16), (17, mx.float32), (128, mx.bfloat16)]
    rk = lambda t, c, s, dt: (mx.random.normal((2, t * 2, c), key = mx.random.key(s)) * 1.5).astype(dt)[:, ::2, :]
    xs = [rk(t, channels, 29, dt) for t, dt in cases]
    dis = [rk(t, hidden, 30, mx.bfloat16 if quant else dt) for t, dt in cases]
    m_hole = mx.array([[0, 0, 0, 1, 0, 0, 0, 1, 0], [0, 1, 1, 1, 0, 1, 1, 1, 1]], mx.bool_)
    mcases = [(xs[1], dis[1], mx.array([[True, False], [False, True]], mx.bool_), None), (xs[5], dis[5], m_hole, None),
              (xs[5], dis[5], m_hole[::-1], 0), (xs[7], dis[7], mx.array([[False] * 127 + [True], [False] * 40 + [True] * 80 + [False] * 8], mx.bool_), None)]
    def _run(cache, is_fused = False):
        res = [invoke(is_fused, x, di, cache, None, max_cat = 0 if i == 7 else None) for i, (x, di) in enumerate(zip(xs, dis))]
        assert not is_fused or (mx.eval(cache[1]) is None and mx.get_array_buffer_size(cache[1]) <= cache[1].nbytes * 2)
        res.extend([invoke(is_fused, xs[4], dis[4], cache, None, max_cat = 0), invoke(is_fused, xs[2], dis[2]),
                    *[invoke(is_fused, xm, dm, cache = cache, mask = m, max_cat = mc) for xm, dm, m, mc in mcases]])
        assert not is_fused or (mx.eval(cache[1]) is None and mx.get_array_buffer_size(cache[1]) <= cache[1].nbytes * 2)
        with monkeypatch.context() as mp:
            mp.setitem(layer, "static_weight", mx.broadcast_to(mx.array([[0.0], [1.0], [1.0 - 2.0 ** -13], [0.0]], mx.float32), (4, channels)))
            c_cancel = inkling.ArraysCache(2)
            c_cancel[1] = mx.broadcast_to(mx.array([[[0.0], [1.0 + 2.0 ** -13], [-1.0]]], mx.float32), (1, 3, channels))
            res.append(invoke(is_fused, mx.zeros((1, 4, channels), mx.float32), mx.zeros((1, 4, hidden), mx.bfloat16 if quant else mx.float32), c_cancel, None))
            mp.setitem(layer, "static_weight", mx.broadcast_to(mx.array([[1.0], [-1.0], [-1.0], [-1.0]], mx.bfloat16), (4, channels)))
            res.extend(invoke(is_fused, mx.full((1, t, channels), -0.0, mx.bfloat16), mx.zeros((1, t, hidden), mx.bfloat16)) for t in (1, 9))
        return [*res, invoke(is_fused, xs[2], dis[2], cache = cache, mask = mx.array([[0, 2, 0, 0], [1, 0, 1, 0]], mx.int32), want = 0),
                invoke(is_fused, xs[0], dis[0], cache = cache, max_cat = 0), cache[1]]
    stock_res = _run(inkling.ArraysCache(2))
    with decode.inference_scopes(layer):
        fused_res = _run(inkling.ArraysCache(2), True)
    assert decode._DYN_CONV_VERDICTS and all(decode._DYN_CONV_VERDICTS.values())
    for ys, yf in zip(stock_res, fused_res):
        _equal(ys, yf)


@pytest.mark.parametrize(("commit", "widths"), [([12, 5], (6, 4, 8)), ([0, 3], (6, 4, 8)), (None, (6, 4, 8)), ([18, 9], (0, 9, 10)), (None, (0, 17, 0))])
def test_fused_dynamic_conv_speculative_window_and_rollback(commit, widths, monkeypatch):
    inkling, layer, events, invoke = _dc_layer(monkeypatch, 128, 4, 64, 0, 37)
    w0, w1, w2 = widths
    x = (mx.random.normal((2, w0 + w1 + w2 + 2, 128), key = mx.random.key(41)) * 0.9).astype(mx.bfloat16)
    di = (mx.random.normal((2, w0 + w1 + w2 + 2, 64), key = mx.random.key(42)) * 0.5).astype(mx.bfloat16)
    m = mx.array([[True, False, True, True] if w1 == 4 else [False] * 3 + [True, False] + [True] * 12,
                  [True, True, False, True] if w1 == 4 else [True] * 8 + [False] + [True] * 5 + [False] * 3], mx.bool_) if w1 in (4, 17) else None
    def _run(fused = False):
        c = inkling.ArraysCache(1)
        if w0:
            invoke(fused, x[:, :w0], di[:, :w0], c)
        c.start_speculation(w1 + w2)
        o1 = invoke(fused, x[:, w0 : w0 + w1], di[:, w0 : w0 + w1], c, max_cat = 3)
        o2 = invoke(fused, x[:, w0 + w1 : w0 + w1 + w2], di[:, w0 + w1 : w0 + w1 + w2], c, max_cat = 1 if w0 and w1 <= 8 and w2 <= 8 else 4) if w2 else o1
        over_before = len(events)
        with pytest.raises(ValueError, match = "exceeds the cache history capacity"):
            layer(x[:, w0 + w1 + w2 :], di[:, w0 + w1 + w2 :], c)
        assert events[over_before:].count("cand") == (1 if fused else 0)
        if commit is None:
            c.abort_speculation()
        else:
            c.commit_speculation(commit)
        res = [o1, o2, c[0], invoke(fused, x[:, w0 + w1 + w2 : w0 + w1 + w2 + 1], di[:, w0 + w1 + w2 : w0 + w1 + w2 + 1], c), c[0]]
        if m is not None:
            cm = inkling.ArraysCache(1)
            cm.start_speculation(w1)
            res.append(invoke(fused, x[:, w0 : w0 + w1], di[:, w0 : w0 + w1], cm, m, max_cat = 2))
            cm.commit_speculation([3, 4] if w1 == 4 else [12, 11])
            res.append(cm[0])
        return res
    s_res = _run(False)
    with decode.fused_dynamic_conv(layer):
        f_res = _run(True)
    assert decode._DYN_CONV_VERDICTS and all(decode._DYN_CONV_VERDICTS.values())
    for ys, yf in zip(s_res, f_res):
        assert (ys is None) == (yf is None)
        if ys is not None:
            _equal(ys, yf)


def test_fused_dynamic_conv_probe_and_transforms(monkeypatch, tmp_path):
    import contextvars
    inkling, layer, events, invoke = _dc_layer(monkeypatch, 16, 2, 32, 0, 53, dt = mx.float32)
    x = mx.random.normal((2, 4, 16), key = mx.random.key(61)).astype(mx.float32)
    di = mx.random.normal((2, 4, 32), key = mx.random.key(62)).astype(mx.float32)
    expected = layer(x, di)
    with decode.fused_dynamic_conv(layer):
        for n, t in ((1, 2), (2, 4)):
            _equal(invoke(True, x[:, :t], di[:, :t], None, mx.ones((2, t), mx.bool_)), layer.__class__.__base__.__call__(layer, x[:, :t], di[:, :t], None, mx.ones((2, t), mx.bool_)))
            assert len(decode._DYN_CONV_VERDICTS) == n and events == ["stock", "cand"] * n
        with monkeypatch.context() as mp:
            mp.setattr(decode, "_DYN_CONV_PROBE_BYTES", 0)
            _equal(invoke(True, x, di, want = 0), expected)
            assert len(decode._DYN_CONV_VERDICTS) == 2
        _equal(invoke(True, x, di, want = 1), expected)
        with mx.stream(mx.new_stream(mx.gpu)):
            _equal(invoke(True, x, di, want = 1, max_cat = 0), expected)
    for kind in ("metal", "other", "mismatch_out", "mismatch_state", "mismatch_win"):
        seen = []
        def _bad(k, *a, **kw):
            seen.append(1)
            if kind in ("metal", "other"):
                raise RuntimeError("[metal::Device] build failed" if kind == "metal" else "boom")
            out = k(*a, **kw)
            return [out[0] + 1.0] if kind == "mismatch_out" else [out[0], out[1] + 1.0]
        with monkeypatch.context() as mp:
            mp.setattr(decode, "_DYN_CONV_VERDICTS", {})
            mp.setattr(decode, "_DYN_CONV_KERNELS", tuple(functools.partial(_bad, k) for k in decode._DYN_CONV_KERNELS))
            with pytest.raises(RuntimeError, match = "boom") if kind == "other" else contextlib.nullcontext(), decode.fused_dynamic_conv(layer):
                for _ in (0, 1):
                    c = inkling.ArraysCache(1) if kind in ("mismatch_state", "mismatch_win") else None
                    if kind == "mismatch_win":
                        c.start_speculation(4)
                    _equal(layer(x, di, c), expected)
                    assert list(decode._DYN_CONV_VERDICTS.values()) == [False] and len(seen) == 1
            assert len(seen) == 1 and type(layer) is inkling.DynamicShortConvolution and not decode._FUSED_DYN_CONV_OWNERS and (kind != "other" or not decode._DYN_CONV_VERDICTS)
    def _run_tr():
        mx.export_function(str(tmp_path / "f.mlxfn"), lambda a, d: layer(a, d), x, di)
        tr = contextvars.copy_context().run(lambda: decode.nax._SCOPED_MOE_TRACE.set(True) and layer(x, di))
        return (mx.grad(lambda a: layer(a, di).sum())(x), mx.grad(lambda d: layer(x, d).sum())(di), mx.vjp(lambda a: layer(a, di), [x], [mx.ones_like(x)])[1][0],
                mx.jvp(lambda a: layer(a, di), [x], [mx.ones_like(x)])[1][0], mx.vmap(lambda a, d: layer(a, d))(mx.stack([x, x * 0.5]), mx.stack([di, di * 0.5])), mx.compile(lambda a, d: layer(a, d))(x, di), tr)
    stock_tr = _run_tr()
    for warm in (False, True):
        monkeypatch.setattr(decode, "_DYN_CONV_VERDICTS", {})
        monkeypatch.setattr(decode, "_DYN_CONV_PRIMED", set())
        with decode.fused_dynamic_conv(layer):
            if warm:
                _equal(invoke(True, x, di, want = 1), expected)
            before, got_tr = len(events), _run_tr()
            assert mx.eval(*got_tr) is None and "cand" not in events[before:]
            _equal(invoke(True, x, di, want = 1), expected)
        for a, b in zip(got_tr, stock_tr):
            _equal(a, b)


def test_fused_dynamic_conv_guards_ownership_and_operand_reads(monkeypatch, tmp_path):
    import linecache, sys
    inkling, layer, _, invoke = _dc_layer(monkeypatch, 128, 4, 64, 0, 71)
    dc = inkling.DynamicShortConvolution
    xs = (mx.random.normal((1, 4, 128), key = mx.random.key(73)) * 0.8).astype(mx.bfloat16)
    ds = (mx.random.normal((1, 4, 64), key = mx.random.key(74)) * 0.4).astype(mx.bfloat16)
    expected = layer(xs, ds)
    for first, second in ((decode.compact_conv_state, decode.fused_dynamic_conv), (decode.fused_dynamic_conv, decode.compact_conv_state)):
        s1 = first(layer)
        s1.__enter__()
        with second(layer):
            _equal(invoke(True, xs, ds, want = 1), expected)
            c_fb = inkling.ArraysCache(1)
            with monkeypatch.context() as mp:
                mp.setenv("UNSLOTH_MLX_FUSED_DYNAMIC_CONV", "0")
                _equal(invoke(True, mx.tile(xs, (1, 32, 1)), mx.tile(ds, (1, 32, 1)), c_fb, want = 0), dc.__call__(layer, mx.tile(xs, (1, 32, 1)), mx.tile(ds, (1, 32, 1))))
            assert mx.eval(c_fb[0]) is None and mx.get_array_buffer_size(c_fb[0]) <= c_fb[0].nbytes * 2
            saved_both, patched_both = layer.__call__, type(layer)
            layer.__class__ = dc
            _equal(invoke(True, xs, ds, fn = saved_both, want = 0), expected)
            layer.__class__ = patched_both
            s1.__exit__(None, None, None)
            assert type(layer).__name__ == ("_FusedDynamicConv" if second is decode.fused_dynamic_conv else "_CompactConvState")
            if second is decode.fused_dynamic_conv:
                _equal(invoke(True, xs, ds, want = 1, max_cat = 0), expected)
            else:
                with monkeypatch.context() as mp:
                    mp.setattr(dc, "__call__", lambda s, *a, **kw: pytest.fail("rebound __call__ used"))
                    _equal(invoke(True, xs, ds, fn = saved_both, want = 0), expected)
        assert type(layer) is dc and not decode._CONV_TAIL_OWNERS and not decode._FUSED_DYN_CONV_OWNERS
    with decode.fused_dynamic_conv(layer), monkeypatch.context() as mp:
        mp.setattr(dc, "__call__", staticmethod(lambda *, self: self))
        assert invoke(True, self = 71, want = 0) == 71
    mut_code = dc.__call__.__code__.replace(co_consts = (*dc.__call__.__code__.co_consts, "mut"))
    for mod_obj, attr, val in ((dc.__call__, "__code__", inkling.ShortConvolution.__call__.__code__), (dc.__call__, "__code__", mut_code),
                               (dc.__call__, "__defaults__", (None, mx.ones((1, 1), mx.bool_))), (inkling.ArraysCache, "is_speculating", property(lambda self: False))):
        with monkeypatch.context() as mp:
            mp.setattr(mod_obj, attr, val)
            with decode.fused_dynamic_conv(layer):
                assert type(layer) is dc
    with monkeypatch.context() as mp:
        mp.setattr(decode, "_code_name", lambda c: c.co_name)
        mp.setattr(decode, "_moe_module_codes", functools.cache(decode._moe_module_codes.__wrapped__))
        with decode.fused_dynamic_conv(layer):
            assert type(layer).__name__ == "_FusedDynamicConv"
    p, ns, fns = tmp_path / "m.py", {"__name__": "_pin_tmp_mod"}, []
    monkeypatch.setitem(sys.modules, "_pin_tmp_mod", SimpleNamespace(__file__ = str(p)))
    for v in (1, 2):
        p.write_text(f"def f():\n    return {v}\n")
        linecache.cache.pop(str(p), None)
        exec(compile(p.read_text(), str(p), "exec"), ns)
        fns.append((ns["f"], decode._ast_fingerprint(ns["f"])))
    fns[0][0].__code__ = fns[1][0].__code__
    assert decode._pin_function_code(fns[0][0], "_pin_tmp_mod", "f", fns[0][1], None) is None
    st0, st1 = mx.zeros((1, 3, 128), mx.float32), mx.full((1, 3, 128), 0.75, mx.float32)
    def _hook(mp, cls, table):
        orig = cls.__getattribute__
        def _ga(self, name):
            v = table.get((id(self), name), table)
            if isinstance(v, AttributeError):
                raise v
            return orig(self, name) if v is table else v
        mp.setattr(cls, "__getattribute__", _ga)
    def _check(slots, layer_over = {}, cache_over = lambda cf, cs: (), spec = False, want = 1):
        cf, cs = inkling.ArraysCache(len(slots)), inkling.ArraysCache(len(slots))
        for c in (cf, cs):
            c.cache[:] = slots
            if spec:
                c.start_speculation(4)
        with monkeypatch.context() as mp:
            _hook(mp, dc, {(id(layer), k): v for k, v in layer_over.items()})
            _hook(mp, inkling.ArraysCache, {(id(c), k): v for c, k, v in cache_over(cf, cs)})
            _equal(invoke(True, x = xs, dynamic_input = ds, cache = cf, want = want), dc.__call__(layer, xs, ds, cs))
            for i in range(len(slots)):
                _equal(cf[i], cs[i])
        return cf, cs
    with decode.fused_dynamic_conv(layer):
        for slots, spec in (([None], False), ([st1], False), ([None], True)):
            _check(slots, spec = spec)
        with mx.stream(mx.cpu):
            _equal(invoke(True, xs, ds, want = 0), expected)
        _equal(invoke(True, xs, ds, type("ForeignCache", (inkling.ArraysCache,), {})(1), want = 0), expected)
        assert decode._DYN_CONV_VERDICTS[(1, mx.bfloat16, mx.bfloat16, mx.bfloat16, 1, 8, (False,) * 3)]  # the kernel_size = 5 guard below needs a warm verdict
        for setup in (lambda mp: mp.setattr(layer.weight_proj, "_training", True), lambda mp: mp.setitem(layer.weight_proj, "lora_a", mx.zeros((4, 4))),
                      lambda mp: mp.setitem(layer, "weight_proj", type("CustomLin", (nn.Linear,), {})(64, 16, bias = False)), lambda mp: mp.setattr(inkling, "math", SimpleNamespace(sqrt = lambda v: 1.0)),
                      lambda mp: mp.setitem(layer, "weight_proj", type("ZooQL", (nn.QuantizedLinear,), {"__module__": decode.__name__, "__call__": lambda s, v: nn.QuantizedLinear.__call__(s, v) + 1.0}).from_linear(layer.weight_proj).eval()),
                      lambda mp: mp.setattr(dc.__call__, "__code__", (lambda self, a, d, **kw: a + 1).__code__), lambda mp: mp.setattr(layer, "__class__", type("ForeignDyn", (type(layer),), {})), lambda mp: mp.setattr(layer, "kernel_size", 5)):
            with monkeypatch.context() as mp:
                setup(mp)
                with pytest.raises(ValueError) if layer.kernel_size == 5 else contextlib.nullcontext():
                    _equal(invoke(True, xs, ds, cache = inkling.ArraysCache(1), want = 0), dc.__call__(layer, xs, ds, cache = inkling.ArraysCache(1)))
        with monkeypatch.context() as mp:
            mp.setitem(layer.__dict__, "kernel_size", 5)
            mp.setitem(layer.__dict__, "num_heads", 3)
            _check([st0, st1], {"kernel_size": 4, "num_heads": 4, "conv_idx": 1, "static_weight": layer.static_weight * 2.0, "weight_proj": nn.QuantizedLinear.from_linear(layer.weight_proj).eval()})
        _check([st1], {"training": True}, want = 0)
        _check([st0], cache_over = lambda cf, cs: ((cf, "cache", [st1]), (cs, "cache", [st1])))
        tx = [c.__dict__["_speculation"] for c in _check([None], cache_over = lambda cf, cs: ((c, "is_speculating", False) for c in (cf, cs)), spec = True)]
        assert tx[0]["records"] == {} and tx[1]["records"] == {}
        _check([None], cache_over = lambda cf, cs: ((cf, "_speculation", tx[0]), (cs, "_speculation", tx[1])))
        _equal(tx[0]["records"][0][1], tx[1]["records"][0][1])
        _check([st1], cache_over = lambda cf, cs: ((c, "is_speculating", AttributeError("no is_speculating")) for c in (cf, cs)))


def _glimmer(dtype = mx.bfloat16, heads = 4, kv_heads = 2, head_dim = 64, hidden_size = 320, intermediate_size = 128):
    glimmer = pytest.importorskip("mlx_vlm.models.muse_glimmer.language")
    from mlx_vlm.models.muse_glimmer.config import TextConfig
    mx.random.seed(0)
    model = glimmer.LanguageModel(TextConfig(
        hidden_size = hidden_size, intermediate_size = intermediate_size, num_hidden_layers = 3, num_attention_heads = heads,
        num_key_value_heads = kv_heads, head_dim = head_dim, vocab_size = 64, sliding_window = 8, layer_rope_theta = [10000.0, 0, 10000.0],
        layer_types = ["sliding_attention", "full_attention", "sliding_attention"]))
    model.set_dtype(dtype)
    for n, (_, module) in enumerate(model.named_modules()):
        if type(module) is glimmer.CenteredRMSNorm:
            module.weight = (mx.random.normal(module.weight.shape, key = mx.random.key(n)) * 0.3).astype(dtype)
    model.eval()
    return glimmer, model


def test_centered_chunk_keeps_cache_and_only_skips_unread_queries(monkeypatch):
    from unsloth_zoo.mlx import generate
    ar = importlib.import_module("mlx_vlm.generate.ar")
    if decode._ast_fingerprint(ar.generate_step.__wrapped__) != "715fa5761fd6671e":
        pytest.skip("requires the pinned chunk consumer")
    glimmer, model = _glimmer()
    last = model.model.layers[-1]
    ids = mx.random.randint(0, 64, (1, 87), key = mx.random.key(8))
    embeds = model.model.embed_norm(model.model.embed_tokens(ids))
    events, joined = [], []
    forward, heads = glimmer.MLP.__call__, decode._prepared_heads

    def observe(self, x):
        if self is last.mlp:
            events.append((x.shape[1], decode._INT8_PREFILL_CHECKS.get()))
        return forward(self, x)

    def run(step, n):
        joined.clear(), events.clear()
        outer = SimpleNamespace(language_model = model, get_input_embeddings = lambda *a, **kw:
                                SimpleNamespace(inputs_embeds = embeds[:, :n], to_dict = dict))
        cache = model.make_cache()
        token, scores = next(step(ids[:, :n], outer, None, None, prompt_cache = cache, prefill_step_size = 43, max_tokens = 1))
        return token, scores, [c._temporal_order(x) if hasattr(c, "_temporal_order") else x for c in cache for x in c.state]

    monkeypatch.setattr(glimmer.MLP, "__call__", observe)
    monkeypatch.setattr(decode, "_prepared_heads", lambda layer, queries, *args: (
        layer is last.self_attn and joined.append(queries.shape[1]), heads(layer, queries, *args))[1])
    with decode.inference_scopes(model):
        stock = ar.generate_step
        overlapped = generate._overlapped_prefill(stock)
        token, scores, expected = run(stock, 87)
        assert 43 in joined
        actual, merged, arrays = run(overlapped, 87)
        assert set(joined) == {1} and events[:3] == [(43, False), (43, False), (1, None)] and token == actual
        for a, b in zip((scores, *expected), (merged, *arrays), strict = True):
            _equal(a, b)
        near = lambda a, b: mx.allclose(a.astype(mx.float32), b.astype(mx.float32), atol = 5e-2, rtol = 2e-2).item()
        token, scores, expected = run(stock, 86)
        actual, merged, arrays = run(overlapped, 86)
        assert 43 not in joined and events[:2] == [(43, False), (1, False)]
        assert abs(scores[actual].item() - scores[token].item()) < 5e-2 and near(scores, merged)
        assert all(near(a[..., :-1, :], b[..., :-1, :]) for a, b in zip(expected, arrays, strict = True))
        for taps, skipped in (([0, 1], False), ([0, 2], None)):
            args = dict(inputs_embeds = embeds, capture_layer_ids = taps, logits_to_keep = 1)
            consumer = ar.SpeculativePrefill(None, None)
            consumer.kwargs = {"capture_layer_ids": taps}
            output = model(cache = model.make_cache(), **args)
            for checked, seen in ((None, skipped), (True, False if skipped is False else [])):
                with monkeypatch.context() as m:
                    m.setattr(decode, "_INT8_PREFILL_CHECKS", ContextVar("checks", default = checked))
                    result = generate._prefill_chunk(model, _consumer = consumer, cache = model.make_cache(), **args)
                    assert events[-1] == (87, seen) and decode._INT8_PREFILL_CHECKS.get() is checked
                for a, b in zip(output.hidden_states, result.hidden_states, strict = True):
                    _equal(a, b)
                checked or _equal(result.logits, output.logits)
        prompts, owner = mx.random.randint(0, 64, (2, 18), key = mx.random.key(9)), type("_O", (), {})()
        caches = importlib.import_module("mlx_vlm.models.cache")
        entry = lambda cache, **kwargs: decode.last_token_tail_entry(model, cache, {"logits_to_keep": 1, **kwargs})
        for use_rope in (True, False):
            monkeypatch.setattr(last.self_attn, "use_rope", use_rope)
            full, kept = ([caches.BatchRotatingKVCache(8, [0, 3]) if l.is_sliding else caches.BatchKVCache([0, 3]) for l in model.model.layers] for _ in "ab")
            assert entry(kept, capture_layer_ids = [0, 1]) is kept[-1]
            assert not any(entry(kept, **kwargs) for kwargs in ({"capture_layer_ids": [0, 2]}, {"return_hidden": True}, {"logits_to_keep": 2}))
            for taps, served in (((0, 1), kept[-1]), ((0, 2), None)):
                decode.request_layer_taps(model, taps, owner)
                found = entry(kept)
                decode.release_layer_taps(owner)
                assert found is served
            expected = model(prompts, cache = full, logits_to_keep = 1).logits
            events.clear()
            with decode.cache_only_tail(kept[-1], keep = 1):
                assert near(expected, model(prompts, cache = kept, logits_to_keep = 1).logits) and events == [(1, False)]
            for a, b in zip([x for c in full for x in (c.keys, c.values)], [x for c in kept for x in (c.keys, c.values)], strict = True):
                _equal(a, b)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_centered_decoder_is_native_bitwise_and_writes_through_each_cache(dtype, monkeypatch):
    glimmer, model = _glimmer(dtype)
    tokens = mx.random.randint(0, 64, (2, 18), key = mx.random.key(3))
    vlm_cache = importlib.import_module("mlx_vlm.models.cache")
    # Left-padded rows, so each row of a layer has its own offset.
    padded = lambda: [vlm_cache.BatchRotatingKVCache(8, [0, 3]) if layer.is_sliding else vlm_cache.BatchKVCache([0, 3])
                      for layer in model.model.layers]

    def run(make = model.make_cache):
        cache, writes = make(), []
        for c in cache:
            c.update_and_fetch = (lambda update: lambda k, v: writes.append(k.shape) or update(k, v))(c.update_and_fetch)
        logits = [model(tokens[:, a:b], cache = cache).logits for a, b in ((0, 11), (11, 12), (12, 15), (15, 16))]
        return logits + [x for c in cache for x in (c.keys, c.values)], writes

    expected, native_writes = run()
    expected_padded, _ = run(padded)
    launched = {}
    for name in ("_prepared_heads", "_gated_prologue", "_attention_gate", "_centered_tail", "_centered_add", "_centered_join"):
        monkeypatch.setattr(decode, name, functools.partial(
            lambda name, kernel, *args: launched.update({name: launched.get(name, 0) + 1}) or kernel(*args), name, getattr(decode, name)))
    with decode.inference_scopes(model):
        assert {type(layer).__name__ for layer in model.model.layers} == {"_CenteredDecoderLayer"}
        run()   # settles the first-use checks
        launched.clear()
        actual, writes = run()
        counts = dict(launched)
        run(padded)
        launched.clear()
        actual_padded, _ = run(padded)
        assert launched["_prepared_heads"] == counts["_prepared_heads"]
        launched = counts
    for a, b in zip(actual_padded, expected_padded):
        _equal(a, b)
    assert all(type(layer) is glimmer.DecoderLayer and type(layer.self_attn) is glimmer.Attention for layer in model.model.layers)
    for a, b in zip(actual, expected):
        _equal(a, b)
    assert writes == native_writes and len(writes) == 4 * 3
    assert {name: count / 4 for name, count in launched.items()} == {
        "_prepared_heads": 3, "_attention_gate": 3, "_centered_tail": 1, "_centered_add": 1, "_centered_join": 5}


@pytest.mark.parametrize("warm_pins", [False, True], ids = ["cold", "warm"])
def test_centered_attention_defers_before_reading_module_or_cache_state(warm_pins, monkeypatch):
    glimmer, model = _glimmer()
    attention, x = model.model.layers[0].self_attn, mx.random.normal((1, 1, 320), key = mx.random.key(5)).astype(mx.bfloat16)

    class Unreadable:
        @property
        def offset(self):
            raise RuntimeError("offset read")

    class Counted(type(model.make_cache()[0])):
        reads = 0
        offset = property(lambda self: setattr(self, "reads", self.reads + 1) or self.__dict__["_offset"],
                          lambda self, value: self.__dict__.__setitem__("_offset", value))

    def run(scoped):
        cache = Counted(8)
        with decode.fused_centered_decoder(model) if scoped else contextlib.nullcontext():
            output = attention(x, cache = cache)
            mx.eval(output)
        return output, cache.reads

    rope_utils = importlib.import_module(type(attention.rope).__module__)
    rope = rope_utils._compiled_eager_rope
    monkeypatch.setattr(decode, "_EAGER_ROPE_PINS", {})
    if warm_pins:
        run(True)
    with monkeypatch.context() as patch:   # an unpinned RoPE sends the call to stock, which reads the offset itself
        patch.setattr(rope_utils, "_compiled_eager_rope", lambda *args: rope(*args))
        for name in ("_gated_prologue", "_prepared_heads"):
            patch.setattr(decode, name, lambda *args: pytest.fail("took the fused prologue"))
        actual, reads = run(True)
        expected, native_reads = run(False)
        assert reads == native_reads
        _equal(actual, expected)
    class Listed:
        reads = 0
        update_and_fetch = staticmethod(lambda keys, values: (keys, values))

        def __init__(self, offset):
            self.value = offset

        @property
        def offset(self):
            self.reads += 1
            return self.value

    rows, native_cache, cache, launched = mx.concatenate([x, x * 2]), Listed([5, 9]), Listed([5, 9]), []
    expected, prepared = attention(rows, cache = native_cache), decode._prepared_heads
    with decode.fused_centered_decoder(model), monkeypatch.context() as patch:
        patch.setattr(decode, "_prepared_heads", lambda layer, q, *args: launched.append(q.shape[:2]) or prepared(layer, q, *args))
        _equal(attention(rows, cache = cache), expected)
        assert (2, 1) in launched
        ranked = Listed([[5], [9]])   # stock's RoPE broadcasts this offset to a rank its attention refuses
        with pytest.raises(ValueError, match = "rank 4"):
            attention(rows, cache = ranked)
    assert cache.reads == native_cache.reads == ranked.reads == 1 and launched
    native = attention.__call__
    with decode.fused_centered_decoder(model):
        monkeypatch.setattr(glimmer.Attention, "__call__", lambda self, x, mask = None, cache = None, **kwargs: native(x))
        _equal(attention(x, cache = Unreadable()), native(x))


def test_centered_decoder_runs_what_stock_would_run_now(monkeypatch, caplog):
    glimmer, model = _glimmer()
    layer, x = model.model.layers[0], mx.random.normal((1, 3, 320), key = mx.random.key(5)).astype(mx.bfloat16)
    modules = {"layer": layer, "attention": layer.self_attn, "norm": layer.input_layernorm}
    attention = modules["attention"]
    rope_utils = importlib.import_module(type(attention.rope).__module__)
    fused = ("_centered_tail", "_centered_add", "_centered_add_square", "_centered_join", "_gated_prologue", "_prepared_heads", "_attention_gate")
    verify = "verify_block" in inspect.signature(glimmer.Attention.__call__).parameters

    def native_only(patch):
        for name in fused:
            patch.setattr(decode, name, lambda *args: pytest.fail("took the fused chain"))

    expected = {name: module(x) for name, module in modules.items()}
    verified = {name: modules[name](x, verify_block = True) for name in ("layer", "attention") if verify}
    mx.eval(expected, verified)
    with decode.fused_centered_decoder(model):
        mx.eval(layer(x))
        for owner, name, module in ((glimmer, "_finish_mlp", "layer"), (glimmer, "_centered_rms_norm", "layer"),
                                    (rope_utils, "_compiled_eager_rope", "attention"), (glimmer.DecoderLayer, "__call__", "layer"),
                                    (glimmer.Attention, "__call__", "attention"), (glimmer.CenteredRMSNorm, "__call__", "norm")):
            with monkeypatch.context() as patch:
                calls, original = [], getattr(owner, name)
                patch.setattr(owner, name, lambda *args, **kwargs: calls.append(1) or original(*args, **kwargs))
                native_only(patch)
                _equal(modules[module](x), expected[module])
                assert calls, name
        for function, module in ((glimmer.Attention.__call__, "attention"), (glimmer.DecoderLayer.__call__, "layer"),
                                 (glimmer.CenteredRMSNorm.__call__, "norm"), (rope_utils._eager_rope_rotate, "attention")):
            with monkeypatch.context() as patch:
                patch.setattr(function, "__code__", function.__code__.replace())
                native_only(patch)
                _equal(modules[module](x), expected[module])
        with monkeypatch.context() as patch:
            native_only(patch)
            layer.train()
            _equal(layer(x), expected["layer"])
            _equal(attention(x), expected["attention"])
            layer.eval()
            for name, output in verified.items():
                _equal(modules[name](x, verify_block = True), output)
                _equal(modules[name](x, None, None, True), output)
        with monkeypatch.context() as patch:
            patch.setattr(decode, "_CENTERED_VERDICTS", {})
            patch.setattr(decode, "_prepared_heads", lambda layer, q, k, *args: tuple(
                mx.zeros((1, heads, a.shape[1], layer.head_dim), a.dtype) for heads, a in ((layer.n_heads, q), (layer.n_kv_heads, k))))
            _equal(attention(x), expected["attention"])
            assert "prepared in one launch differ" in caplog.text and "attention prologue differs" not in caplog.text
            decode._CENTERED_VERDICTS.clear()
            patch.setattr(decode, "_scaled_rope", lambda x, cos, sin, factor: mx.zeros_like(x).transpose(0, 2, 1, 3))
            _equal(attention(x), expected["attention"])
            assert "attention prologue differs" in caplog.text
            patch.setattr(decode, "_centered_join", lambda residual, x, *args: (residual, x))
            _equal(layer(x), expected["layer"])
            assert "joined centered RMS norms differ" in caplog.text and "the fused centered RMS norms differ" not in caplog.text
            decode._CENTERED_VERDICTS.clear()
            patch.setattr(decode, "_centered_add", lambda residual, *args: residual)
            _equal(layer(x), expected["layer"])
            assert "centered RMS norms differ" in caplog.text
    changed = type("ChangedAttention", (glimmer.Attention,), {"__call__": lambda self, x, mask = None, cache = None: x})
    assert decode._gated_attention_class(changed) is None


def test_centered_decoder_is_bitwise_on_quantized_16_to_1_attention(monkeypatch):
    # The grouping and head size upstream's specialized verify attention needs, with mixed 4- and 6-bit projections.
    glimmer, model = _glimmer(heads = 16, kv_heads = 1, head_dim = 128)
    nn.quantize(model, 64, 4, class_predicate = lambda path, module: isinstance(module, nn.Linear) and (
        {"group_size": 64, "bits": 6} if path.endswith(("v_proj", "o_proj")) else True))
    tokens, verified = mx.random.randint(0, 64, (2, 13), key = mx.random.key(4)), []
    verify = "verify_block" in inspect.signature(glimmer.Attention.__call__).parameters
    sdpa = mx.fast.scaled_dot_product_attention

    def attend(q, *args, **kwargs):
        if q.shape == (2, 2, 32, 128):
            verified.append(1)
        return sdpa(q, *args, **kwargs)

    def run():
        cache = model.make_cache()
        logits = [model(tokens[:, :8], cache = cache).logits, model(tokens[:, 8:9], cache = cache).logits]
        if verify:
            with monkeypatch.context() as patch:
                patch.setattr(mx.fast, "scaled_dot_product_attention", attend)
                logits.append(model(tokens[:, 9:13], cache = cache, verify_block = True).logits)
                x = model.model.embed_tokens(tokens[:, 9:13])
                logits.append(model.model.layers[0].self_attn(x, verify_block = True))
        return logits + [x for c in cache for x in (c.keys, c.values)]

    expected, launched = run(), set()
    with decode.inference_scopes(model):
        run()
        for name in ("_gated_prologue", "_prepared_heads"):
            monkeypatch.setattr(decode, name, functools.partial(
                lambda name, kernel, *args: launched.add(name) or kernel(*args), name, getattr(decode, name)))
        actual = run()
    assert launched == {"_prepared_heads"} and len(verified) == 3 * (3 + 1) * verify
    for a, b in zip(actual, expected):
        _equal(a, b)


def _joinable_attention(value_bits = 6, second = ("v_proj",), **quantization):
    glimmer, model = _glimmer(heads = 16, kv_heads = 1, head_dim = 128)
    nn.quantize(model, 64, 4, class_predicate = lambda path, module: isinstance(module, nn.Linear) and (
        {"group_size": 64, "bits": value_bits} if path.endswith(second) else quantization or True))
    mx.eval(model.parameters())
    return model, model.model.layers[1].self_attn


@pytest.mark.parametrize("name,key", [("q_proj", "scales"), ("k_proj", "weight"), ("gate_proj", "biases")])
def test_joined_projections_read_as_their_own_calls_and_join_replaced_arrays_once(name, key, tmp_path):
    model, layer = _joinable_attention()
    names, keys = ("q_proj", "k_proj", "gate_proj"), ("weight", "scales", "biases")
    x = mx.random.normal((1, 5, 320), key = mx.random.key(3)).astype(mx.bfloat16)
    before = {(n, k): mx.array(np.array(layer[n][k].view(mx.uint8))) for n in names for k in keys}
    own = {n: layer[n](x) for n in names}
    mx.eval(before, own)
    gc.collect()
    held = mx.get_active_memory()
    work = decode.first_use_work()
    products = decode._joined_products(layer, x)
    mx.eval(products)
    assert set(products) == set(names) and decode.first_use_work() == work + 1
    for n in names:   # another stock kernel may serve the wider call, so the last bits can differ
        assert mx.allclose(products[n], own[n], atol = 0.02, rtol = 0.02).item()
    stack = sum(layer[n][k].nbytes for n in names for k in keys)
    del products
    gc.collect()
    assert mx.get_active_memory() - held < stack / 4
    mx.save_safetensors(str(tmp_path / "layer.safetensors"), {f"{n}.{k}": layer[n][k] for n in names for k in keys})
    saved = mx.load(str(tmp_path / "layer.safetensors"))
    for (n, k), array in before.items():
        _equal(layer[n][k], array)
        _equal(saved[f"{n}.{k}"], array)
    with patch.object(mx, "concatenate", side_effect = AssertionError("joined twice")):
        assert set(decode._joined_products(layer, x)) == set(names)
        assert decode.first_use_work() == work + 1
        for _ in range(3):
            layer[name][key] = layer[name][key] + 1
            assert decode._joined_products(layer, x) == {}
    for _ in range(2):
        products = decode._joined_products(layer, x)
        assert set(products) == set(names) and decode.first_use_work() == work + 2
        assert mx.allclose(products[name], layer[name](x), atol = 0.02, rtol = 0.02).item()


@pytest.mark.parametrize("replace", ["modules", "arrays"])
def test_joined_stacks_go_with_the_arrays_they_were_built_from(replace):
    model, layer = _joinable_attention()
    decode._joined_products(layer, mx.zeros((1, 5, 320), mx.bfloat16))
    names = ("q_proj", "k_proj", "gate_proj")
    new = {n: {k: mx.array(np.array(v)) if v.dtype == mx.uint32 else v + 0 for k, v in layer[n].items()} for n in names}
    mx.eval(new)
    gc.collect()
    held, stack = mx.get_active_memory(), sum(v.nbytes for arrays in new.values() for v in arrays.values())
    for n in names:
        if replace == "arrays":
            layer[n].update(new[n])
        else:
            layer[n] = nn.Linear(1, 1, bias = False)
    del new
    gc.collect()
    assert held - mx.get_active_memory() > (0.9 if replace == "arrays" else 1.9) * stack


def test_packed_int8_prefill_shares_only_within_one_projection_group(monkeypatch):
    from unsloth_zoo.mlx import matmul, nax, repack
    if not matmul.lane_qmm_available() or not nax.nax_available():
        pytest.skip("needs an Apple GPU with tensor units")
    _, model = _glimmer(heads = 16, kv_heads = 16, hidden_size = 1024, intermediate_size = 1024)
    layer = model.model.layers[1]
    for block, names, widths in ((layer.self_attn, decode._GATED_PROJECTIONS, (4, 5, 6, 4)),
                                 (layer.mlp, ("gate_proj", "up_proj"), (4, 4))):
        for name, bits in zip(names, widths):
            source = mx.quantize(block[name].weight, group_size = 64, bits = bits)
            p = repack.RepackedLinear(matmul.lane_pack(*source, 64, bits = bits), mx.bfloat16, bits = bits)
            repack.prepare_repacked_int8(p, source)
            setattr(block, name, p)
    x = mx.random.normal((1, 64, 1024), key = mx.random.key(12)).astype(mx.bfloat16)
    calls, quantize = [], nax._int8_quantize_activations
    monkeypatch.setattr(nax, "_int8_quantize_activations", lambda *a: calls.append(a[2]) or quantize(*a))
    with decode.fused_centered_decoder(model), decode.nax_quantized_linear(model, True), decode.row_invariant_lane_projections(model):
        for row in (0, 17):
            x[:, row] = -x[:, row]
            expected = layer.self_attn(x), layer.mlp(x)
            calls.clear()
            token = decode._INT8_PREFILL_CHECKS.set(checks := [])
            try:
                _equal(layer.self_attn(x), expected[0])
                _equal(layer.mlp(x), expected[1])
            finally:
                decode._INT8_PREFILL_CHECKS.reset(token)
            assert calls == [4, 5, 4] and len(checks) == 6 and decode._int8_checks_pass(checks)
            assert nax._INT8_FANOUT.get() is None


@pytest.mark.parametrize("rows", [4, 5, 8, 16])
def test_fast_verify_joins_a_glimmers_projections_on_the_lane_kernel(rows, monkeypatch):
    from mlx_vlm.models.activations import swiglu
    from unsloth_zoo.mlx import matmul
    if not matmul.lane_qmm_available():
        pytest.skip("the lane kernel needs an Apple GPU")
    model, layer = _joinable_attention(second = ("k_proj", "v_proj"))
    model.eval()
    mlp, training_mlp, joined = model.model.layers[1].mlp, model.model.layers[0].mlp, []
    training_mlp.train()
    native, x = type(mlp), mx.random.normal((1, rows, 320), key = mx.random.key(3)).astype(mx.bfloat16)
    products, y = decode._joined_products(layer, x), mlp(x)
    call = matmul.lane_qmms
    monkeypatch.setattr(matmul, "lane_qmms", lambda x, weights, *args, **kwargs: joined.append(len(weights)) or call(x, weights, *args, **kwargs))
    with decode.inference_scopes(model, ("speculative",)):
        assert type(mlp) is native and "_unsloth_lane_qmm" not in vars(mlp.gate_proj)
    with decode.inference_scopes(model, ("speculative",), fast_verify = True):
        assert type(training_mlp) is native and "_unsloth_lane_block" not in vars(training_mlp)
        if rows > 4:
            products = {name: layer[name](x) for name in products}
            y = mlp.down_proj(swiglu(mlp.gate_proj(x), mlp.up_proj(x)))
        assert not joined
        served = decode._joined_products(layer, x)
        assert served.keys() == products.keys() == {"q_proj", "k_proj", "v_proj", "gate_proj"}
        for name in products:
            _equal(served[name], products[name])
        _equal(mlp(x), y)
        assert joined == ([2, 2, 2] if rows > 4 else [])
    assert type(mlp) is native and not any(name.startswith("_unsloth_lane") for _, module in model.named_modules() for name in vars(module))


@pytest.mark.parametrize("group_size,bits,product_bits,width", [
    (64, 4, 5, 320), (64, 5, 4, 320), (64, 2, 4, 320), (32, 3, 8, 1024), (32, 6, 4, 320), (32, 2, 4, 320), (128, 4, 4, 1024),
])
def test_fast_verify_hands_a_glimmer_layer_its_lane_tables(group_size, bits, product_bits, width, monkeypatch):
    from unsloth_zoo.mlx import matmul, nax
    if not matmul.lane_qmm_available() or nax.nax_available():
        pytest.skip("needs an Apple GPU whose lanes read tables")
    _, model = _glimmer(hidden_size = width)
    nn.quantize(model, group_size, bits, class_predicate = lambda path, module: isinstance(module, nn.Linear) and (
        {"group_size": group_size, "bits": product_bits} if path.endswith(("o_proj", "down_proj")) else True))
    model.eval()
    layer, reads, call = model.model.layers[1], [], matmul._lane_simd_dense

    def read(x, weights, *, operands = None, **kwargs):
        if operands is not None:
            reads.append((len(weights), kwargs["bits"]))
        return call(x, weights, operands = operands, **kwargs)

    monkeypatch.setattr(matmul, "_lane_simd_dense", read)
    products, pair = [(1, product_bits)] * 2, [(2, bits)] * (decode._dense_simd_half(group_size, bits) is not None)
    for rows in (4, 5, 8, 9):
        x = mx.random.normal((1, rows, width), key = mx.random.key(rows)).astype(mx.bfloat16)
        with decode.inference_scopes(model, ("speculative",)):
            mx.eval(layer(x))
        with decode.inference_scopes(model, ("speculative",), fast_verify = True):
            with monkeypatch.context() as patch:
                patch.setattr(decode, "_dense_simd_tables_available", lambda _: False)
                for _ in range(2):   # the first call settles each projection's check
                    expected = layer(x)
                    mx.eval(expected)
            assert not reads
            _equal(layer(x), expected)
            assert reads == ([products[0], *pair, products[1]] if rows in (5, 8) else [])
            assert getattr(decode._VERIFY_STATE, "dense_simd_norm", None) is None
            reads.clear()


@pytest.mark.parametrize("axis", ["queries", "keys"])
def test_a_batchs_broadcast_mask_stays_with_the_stock_attention(axis, monkeypatch):
    from mlx_vlm.models.cache import KVCache

    _, model = _glimmer(heads = 16, kv_heads = 1, head_dim = 128)
    x = mx.random.normal((2, 12, 320), key = mx.random.key(3)).astype(mx.bfloat16)
    mask = (mx.arange(12) >= mx.array([1, 4])[:, None])[:, None, None] if axis == "queries" else mx.ones((2, 1, 5, 1), mx.bool_)
    monkeypatch.setattr(decode.attention, "split_tree_attention_ready", lambda *_: True)
    monkeypatch.setattr(decode.attention, "split_batch_pays", lambda *_: True)
    monkeypatch.setattr(decode.attention, "split_tree_attention", lambda *_: pytest.fail("read past the mask"))
    with decode.fused_centered_decoder(model):
        outputs = []
        for scope in (contextlib.nullcontext, decode.verify_block_attention):
            layer, cache = model.model.layers[0].self_attn, KVCache()
            layer(x[:, :7], cache = cache)
            with scope():
                outputs.append(layer(x[:, 7:], mask = mask, cache = cache))
            assert cache.offset == 12
        _equal(*outputs)


def test_projections_that_cannot_share_a_stock_launch_stay_apart(monkeypatch):
    from mlx_lm.tuner.lora import LoRALinear

    x = mx.random.normal((1, 5, 320), key = mx.random.key(3)).astype(mx.bfloat16)
    _, layer = _joinable_attention(group_size = 16, bits = 4, mode = "nvfp4")
    assert decode._joined_products(layer, x) == {}
    _, layer = _joinable_attention()
    layer.gate_proj.bias = mx.ones((2048,), mx.bfloat16)
    assert set(decode._joined_products(layer, x)) == {"q_proj", "k_proj"}
    joined, layer.k_proj = layer.k_proj, LoRALinear.from_base(layer.k_proj)
    assert decode._joined_products(layer, x) == {}
    layer.k_proj = joined
    assert set(decode._joined_products(layer, x)) == {"q_proj", "k_proj"}
    routed = layer.gate_proj.__class__ = type("Routed", (nn.QuantizedLinear,), {"__call__": lambda self, x: x})
    assert decode._joined_products(layer, x) == {}
    monkeypatch.setattr(decode, "_ONE_ROW_STOCK_CALLS", {routed.__call__})
    assert set(decode._joined_products(layer, x)) == {"q_proj", "k_proj"}


@pytest.mark.parametrize("value_bits", [4, 6])
def test_only_verify_blocks_join_projections(value_bits, monkeypatch):
    model, layer = _joinable_attention(value_bits)
    tokens, calls, products = mx.random.randint(0, 64, (2, 30), key = mx.random.key(4)), [], decode._joined_products

    def run(rows, kind = "tree", batch = 1):
        calls.clear()
        cache, ids = model.make_cache(), tokens[:batch, :12 + rows]
        mx.eval(model(ids[:, :12], cache = cache).logits)
        path = mx.arange(rows)
        block = decode.TreeBlock(path, mx.broadcast_to(path, (rows, rows)), None, None)
        with decode.verify_block_attention() if kind == "chain" else contextlib.nullcontext():
            out = (decode.verify_attention_tree(model, ids[:, 12:], cache, block)[0] if kind == "tree" else
                   model(ids[:, 12:], cache = cache)).logits
        mx.eval(out)
        return out, len(calls)

    monkeypatch.setattr(decode, "_joined_products", lambda layer, x: (made := products(layer, x)) and calls.append(x.shape) or made)
    with decode.inference_scopes(model):
        joined, launched = run(9)
        assert launched == 3 and run(17)[1] == run(17, "chain")[1] == run(9, "plain")[1] == run(1, "plain")[1] == 0
        for rows, batch in ((9, 1), (2, 2)):
            verified, launched = run(rows, "chain", batch)
            assert launched == 3 and mx.allclose(verified, run(rows, "plain", batch)[0], atol = 0.02, rtol = 0.02).item()
        for name in ("q_proj", "k_proj", "gate_proj", *["v_proj"] * (value_bits == 4)):
            monkeypatch.setattr(decode, "_joined_products", lambda layer, x: {
                n: mx.roll(y, 1, axis = -1) if n == name else y for n, y in products(layer, x).items()})
            assert not any(mx.allclose(joined, run(9, kind)[0], atol = 0.02, rtol = 0.02).item() for kind in ("tree", "chain"))
        monkeypatch.setattr(decode, "_joined_products", lambda *_: {})
        assert mx.allclose(joined, run(9)[0], atol = 0.02, rtol = 0.02).item()
        monkeypatch.setattr(decode, "_joined_products", products)
        layer.k_proj = functools.partial(lambda projection, x: projection(x), layer.k_proj)   # MLX keeps it as an attribute
        assert products(layer, mx.zeros((1, 9, 320), mx.bfloat16)) == {}
        assert mx.allclose(joined, run(9)[0], atol = 0.02, rtol = 0.02).item()


def test_centered_decoder_hands_a_norm_only_to_the_layer_it_was_made_for():
    glimmer, model = _glimmer()
    first, second, _ = model.model.layers
    x, other = (mx.random.normal((1, 3, 320), key = mx.random.key(n)).astype(mx.bfloat16) for n in (5, 6))
    norm = second.input_layernorm
    expected, expected_other = second(first(x)), second(other)
    with decode.fused_centered_decoder(model):
        mx.eval(first(x))
        h = first(x)
        assert decode._CENTERED_NATIVE.normed[0] is h
        taken = norm(h)
        assert decode._CENTERED_NATIVE.normed is None
        _equal(taken, glimmer._centered_rms_norm(h, norm.weight, norm.eps))
        _equal(second(first(x)), expected)
        first(x)
        _equal(second(other), expected_other)
        h, weight, eps = first(x), norm.weight, norm.eps
        norm.weight = weight * 2
        _equal(norm(h), glimmer._centered_rms_norm(h, weight * 2, eps))
        norm.weight = weight
        h = first(x)
        norm.eps = 0.5
        _equal(norm(h), glimmer._centered_rms_norm(h, weight, 0.5))
        norm.eps = eps
        _equal(second(first(x)), expected)
        first(x)
        with pytest.raises(ValueError):
            first(x[..., :8])
    assert decode._CENTERED_NATIVE.after is None and "_unsloth_next_norm" not in vars(first)
    with decode.fused_centered_decoder(model):
        first(x)
    assert decode._CENTERED_NATIVE.normed is None


@pytest.mark.parametrize("width", [65, 520, 1030, 4100])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_joined_centered_norms_match_native(width, dtype):
    glimmer, _ = _glimmer()
    for shape in ((1, 1, width), (2, 9, width), (1, 33, width)):
        keys = mx.random.split(mx.random.key(width), 5)
        spread = mx.exp(2 * mx.random.normal(shape, key = keys[4]))
        residual, x = ((mx.random.normal(shape, key = k) * spread).astype(dtype) for k in keys[:2])
        w1, w2 = ((mx.random.normal((width,), key = k) * 0.5).astype(dtype) for k in keys[2:4])
        assert decode._centered_joins(residual, x, w1, w2)
        for actual, expected in zip(decode._centered_join(residual, x, w1, w2, 1e-8, 1e-5),
                                    glimmer._prepare_mlp_input(residual, x, w1, w2, 1e-8, 1e-5)):
            _equal(actual, expected)
    narrow = lambda a: a[..., :64]
    assert not decode._centered_joins(narrow(residual), narrow(x), narrow(w1), narrow(w2))
    assert not decode._centered_joins(residual, x, w1, w2.astype(mx.float16 if dtype != mx.float16 else mx.float32))
    assert not decode._centered_joins(residual[:, :1], x, w1, w2) and not decode._centered_joins(residual, x, w1, w2[:1])


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("heads, kv_heads, dim", [(16, 1, 128), (4, 2, 64), (2, 2, 8)])
def test_prepared_heads_match_native(heads, kv_heads, dim, dtype):
    _, model = _glimmer(heads = heads, kv_heads = kv_heads, head_dim = dim)
    turned, straight = (layer.self_attn for layer in model.model.layers[:2])
    for batch, rows, offset, placed in ((1, 1, 70000, None), (1, 16, 5, None), (3, 9, [3, 70000, 11], None), (1, 6, 0, [40, 41, 41, 42, 42, 70000])):
        keys = mx.random.split(mx.random.key(rows), 2)
        shape = (batch, rows, (heads + kv_heads) * dim)
        q, k = mx.split((mx.random.normal(shape, key = keys[0]) * mx.exp(2 * mx.random.normal(shape, key = keys[1]))).astype(dtype), [heads * dim], axis = -1)
        spaced = lambda a: mx.stack([a, -a], axis = -1).reshape(batch, rows, -1)[..., ::2]
        flat = lambda a: mx.broadcast_to(a[..., :1], a.shape)
        for layer, (q, k) in itertools.product((turned, straight), ((q, k), (spaced(q), flat(k)), (flat(q), spaced(k)))):
            queries, native = ((layer.qk_norm(a.reshape(batch, rows, -1, dim))) for a in (q, k))
            queries, native = ((a.astype(mx.float32) * f).astype(dtype).transpose(0, 2, 1, 3) for a, f in ((queries, layer.qk_scale_factor), (native, 1)))
            offsets, rope = mx.array(offset, mx.float32), layer.rope if layer.use_rope else None
            if rope is not None and placed:
                queries, native = (mx.concatenate([rope(a[:, :, i:i + 1], offset = at) for i, at in enumerate(placed)], axis = 2) for a in (queries, native))
            elif rope is not None:
                queries, native = rope(queries, offset = offsets), rope(native, offset = offsets)
            args = rope, offsets, mx.array(placed) if placed else None
            assert decode._heads_prepare(layer, batch, rows, q, k, *args)
            for actual, expected in zip(decode._prepared_heads(layer, q, k, *args), (queries, native)):
                _equal(actual, expected)
    ranked, short = mx.zeros((1, 1)), mx.arange(3)
    assert decode._heads_prepare(straight, batch, rows, q, k, None, None, None) and not decode._heads_prepare(turned, batch, rows, q, k, turned.rope, ranked, None)
    assert not decode._heads_prepare(turned, batch, rows, q, k, turned.rope, mx.zeros((2,)), None) and not decode._heads_prepare(turned, batch, rows, q, k, turned.rope, offsets, short)
    assert not decode._heads_prepare(turned, batch, rows, q, k.astype(mx.float32 if dtype != mx.float32 else mx.bfloat16), None, offsets, None)


def test_heads_wider_than_a_simdgroup_or_under_another_norm_are_prepared_apart(monkeypatch):
    glimmer, model = _glimmer(heads = 2, kv_heads = 1, head_dim = 136)
    layer, x = model.model.layers[0].self_attn, mx.random.normal((1, 3, 320), key = mx.random.key(5)).astype(mx.bfloat16)
    expected = layer(x)
    with decode.fused_centered_decoder(model), monkeypatch.context() as patch:
        patch.setattr(decode, "_prepared_heads", lambda *args: pytest.fail("prepared in one launch"))
        _equal(layer(x), expected)
    glimmer, model = _glimmer()
    layer = model.model.layers[0].self_attn
    with decode.fused_centered_decoder(model):
        layer(x)
    norm = glimmer.RMSNormNoScale.__call__
    monkeypatch.setattr(glimmer.RMSNormNoScale, "__call__", lambda self, x: norm(self, x) * 2)
    expected = layer(x)
    with decode.fused_centered_decoder(model):
        _equal(layer(x), expected)
        monkeypatch.undo()
        launched, prepared = [], decode._prepared_heads
        monkeypatch.setattr(decode, "_prepared_heads", lambda *args: launched.append(1) or prepared(*args))
        layer(x)
        assert launched
    for heads in (4, 2):
        layer.qk_norm = lambda a, norm = layer.qk_norm: norm(a).astype(mx.float32 if a.shape[2] == heads else a.dtype)
        native, cache = (model.make_cache()[0] for _ in range(2))
        expected = layer(x, cache = native)
        with decode.fused_centered_decoder(model):
            _equal(layer(x, cache = cache), expected)
        for actual, wanted in zip(cache.state, native.state, strict = True):
            _equal(actual, wanted)
        layer.qk_norm = glimmer.RMSNormNoScale(1e-5)


@pytest.mark.parametrize("dtype, close", [(mx.bfloat16, 0.05), (mx.float32, 1e-4)])
def test_centered_decoder_takes_function_transformations_as_native(dtype, close, monkeypatch):
    _, model = _glimmer(dtype)
    model.freeze()
    for layer in model.model.layers:
        for name in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            layer[name].unfreeze()
    x, tangent = (model.model.embed_tokens(mx.random.randint(0, 64, (1, 40), key = mx.random.key(n))) for n in (1, 2))
    logits = lambda x: model(None, inputs_embeds = x).logits
    loss = lambda x: mx.square(logits(x).astype(mx.float32)).mean()
    transforms = {
        "vjp": lambda: [mx.grad(loss)(x), *(weight for _, weight in nn.utils.tree_flatten(nn.value_and_grad(model, loss)(x)[1]))],
        "jvp": lambda: mx.jvp(loss, [x], [tangent])[1], "vmap": lambda: [mx.vmap(logits)(mx.stack([x, tangent]))]}
    expected = {name: run() for name, run in transforms.items()}
    mx.eval(expected)
    with decode.fused_centered_decoder(model):
        mx.eval(logits(x))   # first-use checks can't run inside a transformation
        launched = []
        for name in ("_prepared_heads", "_centered_join"):
            monkeypatch.setattr(decode, name, functools.partial(
                lambda name, kernel, *args: launched.append(name) or kernel(*args), name, getattr(decode, name)))
        for name, run in transforms.items():
            launched.clear()
            for actual, wanted in zip(run(), expected[name], strict = True):
                error, size = (mx.linalg.norm(a.astype(mx.float32).reshape(-1)).item() for a in (actual - wanted, wanted))
                assert 0 < size and error <= close * size, name
            assert set(launched) == {"_prepared_heads", "_centered_join"}


@pytest.mark.parametrize("offset, placed", [([3, 70000], None), (0, [40, 41, 41, 42])])
def test_prepared_heads_transform_as_the_separate_chain(offset, placed):
    _, model = _glimmer(mx.float32)
    turned, straight = (layer.self_attn for layer in model.model.layers[:2])
    q, k = (mx.random.normal((2, 4, heads * 64), key = mx.random.key(heads)) for heads in (4, 2))
    offset, placed = mx.array(offset, mx.float32), None if placed is None else mx.array(placed)
    for layer in (turned, straight):
        args = layer.rope if layer.use_rope else None, offset, placed
        chain = lambda q, k: decode._gated_prologue(layer, *(layer.qk_norm(a.reshape(*a.shape[:2], -1, 64)) for a in (q, k)), *args)
        kernel = lambda q, k: decode._prepared_heads(layer, q, k, *args)
        cotangents = [mx.random.normal(out.shape, key = mx.random.key(n)) for n, out in enumerate(chain(q, k))]
        for transform in (lambda f: mx.vjp(f, [q, k], cotangents)[1], lambda f: mx.jvp(f, [q, k], [mx.sin(q), mx.cos(k)])[1],
                          lambda f: mx.jvp(lambda k: f(q, k), [k], [mx.cos(k)])[1],
                          lambda f: mx.vmap(f, in_axes = (0, None))(mx.stack([q, -q, q * 2]), k)):
            for actual, wanted in zip(transform(kernel), transform(chain), strict = True):
                assert mx.allclose(actual, wanted, atol = 1e-5, rtol = 1e-5).item()


def test_joined_norms_a_gpu_refuses_to_launch_are_probed_once(monkeypatch, caplog):
    _, model = _glimmer()
    layer, x, probes = model.model.layers[0], mx.random.normal((1, 3, 320), key = mx.random.key(5)).astype(mx.bfloat16), []
    expected, key = layer(x), ("join", mx.bfloat16, 320)
    kernel = mx.fast.metal_kernel(name = "too_many_threads", input_names = ["x"], output_names = ["h", "normed"], source = "h[0] = normed[0] = x[0];")

    def too_many_threads(residual, x, *args):
        probes.append(x.shape)
        return kernel(inputs = [x], grid = (1 << 20, 1, 1), threadgroup = (1 << 20, 1, 1), output_shapes = [x.shape] * 2, output_dtypes = [x.dtype] * 2)

    def refused(pairs):
        raise ValueError("[eval] Attempting to eval an array during function transformations like compile or vmap is not allowed.")

    with decode.fused_centered_decoder(model):
        mx.eval(layer(x))
        monkeypatch.setattr(decode, "_centered_join", too_many_threads)
        decode._CENTERED_VERDICTS.pop(key)
        with monkeypatch.context() as patch:
            patch.setattr(decode, "_same_bits", refused)
            _equal(layer(x), expected)
        assert key not in decode._CENTERED_VERDICTS and not caplog.text
        probes.clear()
        for _ in range(2):
            _equal(layer(x), expected)
            assert probes == [(1, 1, 320), (2, 17, 320)]
    assert decode._CENTERED_VERDICTS.pop(key) is False and caplog.text.count("need more threads than this GPU allows") == 1


def test_projections_that_split_their_heads_take_the_separate_chain(monkeypatch):
    glimmer, model = _glimmer()
    layer, x = model.model.layers[0].self_attn, mx.random.normal((2, 5, 320), key = mx.random.key(5)).astype(mx.bfloat16)
    expected, projections = layer(x), {name: layer[name] for name in ("q_proj", "k_proj")}
    with decode.fused_centered_decoder(model):
        _equal(layer(x), expected)
        monkeypatch.setattr(decode, "_prepared_heads", lambda *args: pytest.fail("prepared in one launch"))
        for shape in ((2, 5, -1, 64), (2, -1, 64), (10, -1), (-1,)):
            for name, projection in projections.items():
                layer[name] = lambda x, projection = projection: projection(x).reshape(shape)
                _equal(layer(x), expected)
                layer[name] = projection
        for name, projection in projections.items():
            layer[name] = lambda x, projection = projection: projection(x).reshape(1, 10, -1)
        _equal(layer(x), expected)


def test_centered_decoder_chains_match_native_in_fp32():
    # bf16 outputs hide a one-ulp fp32 drift, so compare fp32 outputs over many magnitudes.
    glimmer, model = _glimmer(mx.float32)
    keys = mx.random.split(mx.random.key(11), 6)
    scales = 10.0 ** mx.random.uniform(-12, 12, (4, 2048, 1), key = keys[0])
    scales[0, :3, 0] = mx.array([0.0, 1e-40, 1e25])   # zero, subnormal, and a square that overflows
    x, residual = (mx.random.normal((4, 2048, 320), key = k) * scales for k in keys[1:3])
    w1, w2 = (mx.random.normal((320,), key = k) * 0.5 for k in keys[3:5])
    pairs = [(decode._centered_norm(x, w1, 1e-5), glimmer._centered_rms_norm(x, w1, 1e-5)),
             *zip(decode._centered_mlp_input(residual, x, w1, w2, 1e-8, 1e-5),
                  glimmer._prepare_mlp_input(residual, x, w1, w2, 1e-8, 1e-5)),
             (decode._centered_finish(residual, x, w1, 1e-8), glimmer._finish_mlp(residual, x, w1, 1e-8)),
             *zip(decode._centered_join(residual, x, w1, w2, 1e-8, 1e-5), glimmer._prepare_mlp_input(residual, x, w1, w2, 1e-8, 1e-5))]
    attention = model.model.layers[0].self_attn
    rope, q = attention.rope, mx.random.normal((2, 1024, 4, 64), key = keys[5])
    offset = mx.array([3, 70000])
    cos, sin = decode._rope_tables(offset.astype(mx.float32), rope._frequencies, rope._scale, 1024, "float32")
    for factor in (None, 1.7):
        scaled = q if factor is None else q * factor
        pairs.append((decode._scaled_rope(q, cos, sin, factor), rope(scaled.transpose(0, 2, 1, 3), offset = offset)))
    for actual, expected in pairs:
        _equal(actual, expected)


def test_centered_decoder_nests_and_turns_off(monkeypatch):
    glimmer, model = _glimmer()
    layer = model.model.layers[0]
    with decode.fused_centered_decoder(model):
        with decode.fused_centered_decoder(model):
            pass
        assert type(layer) is not glimmer.DecoderLayer
    assert type(layer) is glimmer.DecoderLayer and type(layer.self_attn) is glimmer.Attention
    monkeypatch.setenv("UNSLOTH_MLX_CENTERED_DECODER", "0")
    with decode.fused_centered_decoder(model):
        assert type(layer) is glimmer.DecoderLayer and type(layer.self_attn) is glimmer.Attention


def _inkling2_compile_lm(quant = False, seed = 101, hidden = 256):
    cfg_mod = pytest.importorskip("mlx_vlm.models.inkling2.config")
    lang_mod = pytest.importorskip("mlx_vlm.models.inkling2.language")
    if not hasattr(lang_mod.Attention, "_attention"):
        pytest.skip(reason = "compiled visits need mlx-vlm 0.8.5's tiled attention")
    cfg = cfg_mod.TextConfig(
        model_type = "inkling2_loop_text", hidden_size = hidden, num_hidden_layers = 7, vocab_size = 64,
        unpadded_vocab_size = 64, num_attention_heads = 2, num_key_value_heads = 1, head_dim = 128,
        swa_num_attention_heads = 2, swa_num_key_value_heads = 1, swa_head_dim = 128, d_rel = 16, rel_extent = 8,
        sliding_window_size = 4, intermediate_size = 64, n_routed_experts = 32, num_experts_per_tok = 2,
        n_layers_per_attn_res_block = 3, log_scaling_n_floor = 2, log_scaling_alpha = 0.1,
        layer_types = ["hybrid_sliding"] * 4 + ["full_attention"] * 2 + ["hybrid_sliding"],
        loop_config = {"core_start": 3, "core_end": 6, "num_passes": 2, "gate_rank": 8},
    )
    lm = lang_mod.LanguageModel(cfg)
    lm.update(nn.utils.tree_unflatten([
        (k, (mx.random.normal(v.shape, key = mx.random.key(seed + i)) * 0.08).astype(v.dtype))
        for i, (k, v) in enumerate(nn.utils.tree_flatten(lm.parameters()))
    ]))
    lm.set_dtype(mx.bfloat16)
    for _, m in lm.named_modules():
        if isinstance(m, lang_mod.AttentionResidual):
            m.query = m.query.astype(mx.float32)
    if quant:
        nn.quantize(lm, 64, 4, class_predicate = lambda _, m: hasattr(m, "to_quantized") and m.weight.shape[-1] % 64 == 0)
    lm.eval()
    mx.eval(lm.parameters())
    return lm


def _clone_inkling2_cache(lm, src):
    dst = lm.make_cache()
    for d, s in zip(dst, src):
        dk = d.caches[0]
        sk = s.caches[0]
        if sk.keys is not None:
            dk.keys = mx.array(sk.keys)
            dk.values = mx.array(sk.values)
            dk.offset = sk.offset
            for attr in ("_end", "_written"):
                setattr(dk, attr, getattr(sk, attr))
        d.caches[1].cache[:] = [None if a is None else mx.array(a) for a in s.caches[1].cache]
    return dst


def _assert_inkling2_caches_equal(got, ref):
    for g, r in zip(got, ref):
        assert (g.caches[0].offset, g.caches[0]._written) == (r.caches[0].offset, r.caches[0]._written)
        _equal(g.caches[0].keys, r.caches[0].keys)
        _equal(g.caches[0].values, r.caches[0].values)
        for a, b in zip(g.caches[1].cache, r.caches[1].cache):
            _equal(a, b)


_INKLING2_COMPILE_TABLES = (
    "_BANDED_MASK_VERDICTS",
    "_INKLING2_COMPILED_VERIFIED", "_INKLING2_COMPILED_BUNDLES", "_NVFP4_T1_VERDICTS", "_NVFP4_T1_LAUNCHES",
)


@contextlib.contextmanager
def _saved_compile_env(monkeypatch, seed, quant = False, clear = False, hidden = 256):
    from unsloth_zoo.mlx import attention, compile as mlx_compile
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", mx.fast.scaled_dot_product_attention)
    monkeypatch.setattr(mx.fast, "_unsloth_safe_sdpa_mask_patch", False, raising = False)
    monkeypatch.setattr(attention, "_GUARDED_SDPA", attention._GUARDED_SDPA)
    mlx_compile._install_safe_fused_sdpa_mask_patches()
    for name in _INKLING2_COMPILE_TABLES:
        monkeypatch.setattr(decode, name, {} if clear else dict(getattr(decode, name)))
    monkeypatch.setattr(decode, "_INKLING2_COMPILE_DISABLED_SEEN", False)
    yield _inkling2_compile_lm(quant = quant, seed = seed, hidden = hidden)


def _prime_compile_cache(lm):
    t_next = mx.array([[12]], mx.int32)
    base = lm.make_cache()
    lm.model(mx.array([[2, 4, 6]], mx.int32), cache = base)
    lm.model(mx.array([[9]], mx.int32), cache = base)
    mx.eval(base)
    ref = lm.model(t_next, cache = _clone_inkling2_cache(lm, base))
    mx.eval(ref)
    return (base, ref, lambda: lm.model(t_next, cache = _clone_inkling2_cache(lm, base)))


def _rec_calls(mp, attr):
    log = []
    orig = getattr(decode, attr)
    mp.setattr(decode, attr, lambda *a, _o = orig, **kw: (r := _o(*a, **kw), log.append(r))[0])
    return log


def _fail_compiled(*a, **kw):
    pytest.fail("compiled")


@contextlib.contextmanager
def _no_compiled(monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(decode, "_inkling2_try_compiled_visit", _fail_compiled)
        yield mp


@contextlib.contextmanager
def _switched_off(monkeypatch, name):
    with monkeypatch.context() as mp:
        mp.setenv(f"UNSLOTH_MLX_INKLING2_{name}", "0")
        yield


def _assert_eager_eq(monkeypatch, run_fn, got):
    with _switched_off(monkeypatch, "COMPILE"):
        _equal(got, run_fn())


@pytest.mark.parametrize("quant", [False, True])
def test_inkling2_compiled_visit_parity(monkeypatch, quant):
    import threading
    with _saved_compile_env(monkeypatch, 101, quant = quant) as lm:
        model = lm.model
        prefill = mx.array([[3, 7, 11]], mx.int32)
        toks = [mx.array([[5 + i]], mx.int32) for i in range(6)]
        t1 = mx.array([[19]], mx.int32)

        def run():
            cache = lm.make_cache()
            outs = [model(t, cache = cache) for t in (prefill, *toks)]
            mx.eval(outs)
            return outs, cache
        stock, stock_cache = run()
        with _switched_off(monkeypatch, "ATTN_RES"), decode.inference_scopes(lm):  # those kernels only match stock within a tolerance
            outs, cache = run()
        for out, ref_out in zip(outs, stock):
            _equal(out, ref_out)
        _assert_inkling2_caches_equal(cache, stock_cache)
        with decode.inference_scopes(lm), _switched_off(monkeypatch, "COMPILE"):
            (ref_pre, *ref_outs), ref_cache = run()
        hits = _rec_calls(monkeypatch, "_inkling2_try_compiled_visit")
        verifies = _rec_calls(monkeypatch, "_inkling2_verify_visit")
        with decode.inference_scopes(lm):
            cache = lm.make_cache()
            _equal(model(prefill, cache = cache), ref_pre)
            for t, ref_out in zip(toks, ref_outs):
                _equal(model(t, cache = cache), ref_out)
            _assert_inkling2_caches_equal(cache, ref_cache)
            n_visits = len(model.layer_indices)
            assert len(hits) == len(toks) * n_visits and all(h is not None for h in hits[-n_visits:]) and verifies
            v_warm = len(decode._INKLING2_COMPILED_VERIFIED)
            with monkeypatch.context() as mp:
                visits = _rec_calls(mp, "_inkling2_collect_visit")
                ref_t1 = model(t1, cache = _clone_inkling2_cache(lm, cache))
            mx.eval(ref_t1)
            n_graphs = len({v.sig for v in visits})
            assert n_graphs < n_visits  # two layers run through one graph
            verifies.clear()
            hits.clear()
            with mx.stream(mx.new_stream(mx.gpu)):
                _equal(model(t1, cache = _clone_inkling2_cache(lm, cache)), ref_t1)
            assert {type(h) for h in hits} == {mx.array} and len(verifies) == n_graphs
            assert len(decode._INKLING2_COMPILED_VERIFIED) == v_warm
            verifies.clear()
            hits.clear()
            t_out = []

            def _run_th():
                o1 = model(t1, cache = _clone_inkling2_cache(lm, cache))
                mx.eval(o1)
                v1 = len(verifies)
                o2 = model(t1, cache = _clone_inkling2_cache(lm, cache))
                mx.eval(o2)
                t_out.extend((o1, o2, v1))

            th = threading.Thread(target = _run_th)
            th.start()
            th.join()
            _equal(t_out[0], ref_t1)
            _equal(t_out[1], ref_t1)
            assert {type(h) for h in hits} == {mx.array} and t_out[2] == n_graphs and len(verifies) == n_graphs
            with _no_compiled(monkeypatch):
                model(t1, cache = _clone_inkling2_cache(lm, cache), skip_final_norm = True, speculative_verify = True)
        hits.clear()
        with monkeypatch.context() as mp_re, decode.inference_scopes(lm):
            mp_re.setattr(decode, "_inkling2_build_visit_compiled", _fail_compiled)
            mp_re.setattr(mx, "eval", _fail_compiled)
            _equal(model(t1, cache = _clone_inkling2_cache(lm, cache)), ref_t1)
        assert len(hits) == n_visits and {type(h) for h in hits} == {mx.array}


@pytest.mark.parametrize("reject_norm", [None, "both", "attention"], ids = ["parallel-norm", "bitwise-norm", "mixed-norm"])
def test_inkling2_compiled_visit_residual_with_norm(monkeypatch, reject_norm):
    hidden = 1024
    attn_eps = 2e-5
    monkeypatch.setattr(decode, "_ATTN_RES_VERIFIED", {})
    verified = decode._attn_res_verified
    launch = decode._attn_res_parallel_launch
    verify_visit = decode._inkling2_verify_visit
    traced_residuals = set()
    checking_norm = False

    def check_verdict(native, count, width, bt, pt, nwt, *args, mode = None):
        if (mode == "single_query_decode" and nwt is not None
                and (reject_norm == "both" or (reject_norm == "attention" and args[-1] == attn_eps))):
            return False
        return verified(native, count, width, bt, pt, nwt, *args, mode = mode)

    def launch_parallel(blocks, partial, query, normalize, weight, eps, dtype):
        if query.size == hidden:
            assert not checking_norm or weight is not None
        if decode._traced_arrays(partial, query, *blocks):
            traced_residuals.add((query.size // hidden, eps if weight is not None else None))
        return launch(blocks, partial, query, normalize, weight, eps, dtype)

    def check_visit(layer, x, blocks, kv, conv, messages, kv_state):
        nonlocal checking_norm
        checking_norm = reject_norm is not None and messages is None
        try:
            return verify_visit(layer, x, blocks, kv, conv, messages, kv_state)
        finally:
            checking_norm = False

    monkeypatch.setattr(decode, "_attn_res_verified", check_verdict)
    monkeypatch.setattr(decode, "_attn_res_parallel_launch", launch_parallel)
    monkeypatch.setattr(decode, "_inkling2_verify_visit", check_visit)
    with _saved_compile_env(monkeypatch, 101, clear = True, hidden = hidden) as lm, decode.inference_scopes(lm):
        for layer in lm.model.layers:
            if layer.is_sliding:
                monkeypatch.setattr(layer.input_layernorm, "eps", attn_eps)
        base = lm.make_cache()
        mx.eval(lm.model(mx.array([[3, 7, 11]], mx.int32), cache = base))
        token = mx.array([[5]], mx.int32)
        ref_cache, got_cache = (_clone_inkling2_cache(lm, base) for _ in range(2))
        with monkeypatch.context() as eager:
            eager.setenv("UNSLOTH_MLX_INKLING2_COMPILE", "0")
            expected = lm.model(token, cache = ref_cache)
            mx.eval(expected)
        visits = _rec_calls(monkeypatch, "_inkling2_collect_visit")
        hits = _rec_calls(monkeypatch, "_inkling2_try_compiled_visit")
        _equal(lm.model(token, cache = got_cache), expected)
        _assert_inkling2_caches_equal(got_cache, ref_cache)
        sliding = [(v.cfg, hit) for v, hit in zip(visits, hits)
                   if v is not None and v.cfg.is_sliding and v.cfg.has_attn_in and not v.cfg.has_messages]
        assert sliding
        for cfg, hit in sliding:
            assert cfg.attn_fast_residual == (reject_norm is None)
            assert cfg.mlp_fast_residual == (reject_norm != "both")
            assert hit is not None
        assert ((1, attn_eps) in traced_residuals) == (reject_norm is None)
        assert any(q == 1 and eps not in (None, attn_eps) for q, eps in traced_residuals) == (reject_norm != "both")
        assert (3, None) in traced_residuals
        assert any(v is not None and v.cfg.attn_fast_qkv_residual and hit is not None for v, hit in zip(visits, hits))
        assert any(k[-1] == "single_query_decode" and k[4] is None and v
                   for k, v in decode._ATTN_RES_VERIFIED.items())
        if reject_norm is None:
            layers = [lm.model.layers[i] for i in lm.model.layer_indices]
            warm = list(zip(layers, visits, hits, strict = True))
            assert all(hit is not None for _, _, hit in warm)
            targets = [next(layer for layer, v, _ in warm if v.cfg.has_attn_in
                            and (v.cfg.is_sliding, v.cfg.has_messages) == kind)
                       for kind in ((True, False), (True, True), (False, False))]
            for layer in targets:
                for name in ("attention_input", "mlp_input"):
                    orig = layer[name]
                    stock = type(orig).__mro__[1](
                        SimpleNamespace(hidden_size = hidden, attn_res_normalize_values = orig.normalize_values),
                        orig.query.size // hidden,
                    ).eval()
                    stock.query = orig.query
                    ref_cache, got_cache = (_clone_inkling2_cache(lm, base) for _ in range(2))
                    visits.clear()
                    hits.clear()
                    with monkeypatch.context() as swap:
                        swap.setitem(layer, name, stock)
                        with monkeypatch.context() as eager:
                            eager.setenv("UNSLOTH_MLX_INKLING2_COMPILE", "0")
                            expected = lm.model(token, cache = ref_cache)
                            mx.eval(expected)
                        _equal(lm.model(token, cache = got_cache), expected)
                    _assert_inkling2_caches_equal(got_cache, ref_cache)
                    for visited, visit, hit in zip(layers, visits, hits, strict = True):
                        if visited is layer:
                            assert visit is None and hit is None
                        else:
                            assert hit is not None


def test_inkling2_compiled_visit_nvfp4_and_mxfp8(monkeypatch):
    nv_mod = pytest.importorskip("mlx_vlm.quantization.nvfp4")
    sw_mod = pytest.importorskip("mlx_vlm.models.switch_layers")
    with _saved_compile_env(monkeypatch, 271, clear = True) as lm:
        model = lm.model
        switches = [layer.mlp.switch_mlp for layer in model.layers]
        scaled_sm = switches[1]
        dense_sm = switches[6]
        nvfp4 = dict(group_size = 16, bits = 4, mode = "nvfp4")
        for i, sm in enumerate(switches[:6]):
            for attr in ("gate_proj", "up_proj", "down_proj"):
                q = getattr(sm, attr).to_quantized(**(dict(group_size = 32, bits = 8, mode = "mxfp8") if i == 3 else nvfp4))
                if i in (1, 2, 4):
                    q = nv_mod.ScaledQuantizedSwitchLinear(q, mx.array(2.5 + i), "weight_scale_2")
                sm[attr] = q.eval()
        mx.eval(lm.parameters())
        base, ref, run = _prime_compile_cache(lm)
        with decode.inference_scopes(lm):
            assert isinstance(decode._moe_gate_up_pack(scaled_sm), decode._NVFP4GateUp)
            with monkeypatch.context() as mp:
                hits = _rec_calls(mp, "_inkling2_try_compiled_visit")
                for cold in (True, False):
                    hits.clear()
                    _equal(run(), ref)
                    assert (hits[0] is None) is cold and (hits[1] is None) is cold
                assert hits[3] is not None
                decode._INKLING2_COMPILED_BUNDLES.clear()
                hits.clear()
                ng_specs = []
                orig_launch = decode._nvfp4_t1_launch
                mp.setattr(decode, "_nvfp4_t1_launch", lambda s: (ng_specs.append(s), orig_launch(s))[1])
                _equal(run(), ref)
                assert {type(h) for h in hits} == {mx.array}
                nv_cls = (decode._NVFP4DualSpec, decode._NVFP4DownSpec)
                assert {(type(s), s.has_scale) for s in ng_specs} >= {
                    (c, hs) for c in nv_cls for hs in (True, False)
                }

                def _decline(patch, both = True):
                    with monkeypatch.context() as mp2:
                        patch(mp2)
                        hits.clear()
                        _equal(run(), ref)
                        assert hits[1] is None and (not both or hits[0] is None)

                ng_specs.clear()
                _decline(lambda m: m.setenv("UNSLOTH_MLX_FUSED_NVFP4_GATE_UP", "0"), both = False)
                assert not ng_specs
                for cls in nv_cls:
                    _decline(lambda m, c = cls: [m.setitem(decode._NVFP4_T1_VERDICTS, k, False)
                                                 for k in list(decode._NVFP4_T1_VERDICTS) if isinstance(k, c)])
                fake_pack = SimpleNamespace(owner = lambda: scaled_sm, active_scopes = 1, matches = lambda m: False)
                _decline(lambda m: m.setitem(decode._MOE_GATE_UP_PACKS, id(scaled_sm), fake_pack), both = False)
            down = dense_sm.down_proj.to_quantized(**nvfp4)
            for i, scale in ((1, mx.array(2.5)), (0, mx.array(2.5)), (0, mx.ones((32,)))):
                with monkeypatch.context() as mp:
                    scaled = nv_mod.ScaledQuantizedSwitchLinear(down, scale, "weight_scale_2", mx.ones((64,))).eval()
                    mp.setitem(switches[i], "down_proj", scaled)
                    visits = _rec_calls(mp, "_inkling2_collect_visit")
                    _assert_eager_eq(monkeypatch, run, run())
                    assert visits[i] is None and visits[3] is not None
                    assert i == 1 or visits[1].sig == visits[2].sig  # two scaled layers share one graph
            assert decode._INKLING2_NVFP4_PINS is not None
            for owner, attr, val in (
                (nv_mod.ScaledQuantizedLinear, "apply_scale", lambda s, o, sc: o * sc),
                (nv_mod.ScaledQuantizedLinear, "global_scale", property(lambda s: s[s._scale_name] * 2.0)),
                (sw_mod.SwitchGLU, "_combine", staticmethod(lambda y, *a: y * 0.5)),
                (type(scaled_sm), "__call__", lambda s, x, idx: sw_mod.SwitchGLU.__call__(s, x, idx) * 0.5),
            ):
                with _no_compiled(monkeypatch) as mp2:
                    mp2.setattr(owner, attr, val)
                    _assert_eager_eq(monkeypatch, run, run())
            with _no_compiled(monkeypatch) as mp:
                comb_hits = []
                mp.setitem(vars(dense_sm), "_combine", lambda y, *a: (comb_hits.append(1), y * 0.5)[1])
                _assert_eager_eq(monkeypatch, run, run())
                assert comb_hits
            with _no_compiled(monkeypatch) as mp:
                custom_hits = []
                sw_call = sw_mod.SwitchGLU.__call__
                f_cls = type("_ForeignSwitch", (sw_mod.SwitchGLU,), {
                    "__call__": lambda s, x, idx: (custom_hits.append(1), sw_call(s, x, idx) * 0.5)[1],
                })
                foreign = f_cls(256, 64, 32, activation = dense_sm.activation).eval()
                foreign.update(dense_sm.parameters())
                mp.setitem(model.layers[6].mlp, "switch_mlp", foreign)
                _assert_eager_eq(monkeypatch, run, run())
                assert custom_hits


def test_inkling2_compiled_visit_guards(monkeypatch):
    lang = pytest.importorskip("mlx_vlm.models.inkling2.language")
    k_mod = pytest.importorskip("mlx_vlm.models.inkling2.kernels")
    with _saved_compile_env(monkeypatch, 251) as lm:
        model = lm.model
        model.layers[3].input_layernorm.eps = 2e-6
        model.layers[3].post_attention_layernorm.eps = 3e-6
        base, ref, run = _prime_compile_cache(lm)

        def _probe(mp = None):
            with (contextlib.nullcontext(mp) if mp is not None else monkeypatch.context()) as m:
                ch = _rec_calls(m, "_inkling2_try_compiled_visit")
                _equal(run(), ref)
            return ch

        with decode.inference_scopes(lm):
            _equal(run(), ref)
            assert {type(h) for h in _probe()} == {mx.array}
            with _no_compiled(monkeypatch) as mp:
                mp.setenv("UNSLOTH_MLX_BANDED_MASK_T1", "0")
                _equal(run(), ref)
            with monkeypatch.context() as mp:
                assert decode._BANDED_MASK_VERDICTS
                mp.setattr(decode, "_BANDED_MASK_VERDICTS", dict.fromkeys(decode._BANDED_MASK_VERDICTS, False))
                assert set(_probe(mp)) == {None}
            with _no_compiled(monkeypatch) as mp:
                mp.setenv("UNSLOTH_MLX_INKLING2_COMPILE", "0")
                _equal(run(), ref)
            with _no_compiled(monkeypatch) as mp:
                mp.setattr(lang.SoftcappedSwiGLU.__call__, "__code__", (lambda s, up, gate: mx.zeros_like(up)).__code__)
                assert not bool(mx.array_equal(run().view(mx.uint16), ref.view(mx.uint16)).item())
            with monkeypatch.context() as mp:
                snap_hits = []
                orig_try = decode._inkling2_try_compiled_visit

                def _mid_try(*a, **kw):
                    if len(snap_hits) == 1:
                        mp.setattr(lang, "_softcapped_swiglu", lambda u, g, gc, uc: mx.zeros_like(u))
                    snap_hits.append(res := orig_try(*a, **kw))
                    return res

                mp.setattr(decode, "_inkling2_try_compiled_visit", _mid_try)
                _equal(run(), ref)
                assert {type(h) for h in snap_hits} == {mx.array}
                mp.setattr(decode, "_inkling2_try_compiled_visit", _fail_compiled)
                assert not bool(mx.array_equal(run().view(mx.uint16), ref.view(mx.uint16)).item())
            for obj, attr in (
                (lang, "_route"), (k_mod, "short_convolution"), (lang.DynamicShortConvolution, "__call__"),
                (lang, "l2_clip"), (lang, "banded_additive_mask"),
                (lang, "kv_sequence_length"), *((mx, n) for n in ("quantized_matmul", "concatenate", "where", "sum", "zeros")),
                (type(model.layers[0]), "__call__"), (type(model.layers[0].attn_sconv), "__call__"),
                (type(model.layers[4].self_attn.k_sconv), "__call__"),
            ):
                orig = getattr(obj, attr)
                with _no_compiled(monkeypatch) as mp:
                    mp.setattr(obj, attr, lambda *a, _o = orig, **kw: _o(*a, **kw))
                    _equal(run(), ref)
            with _no_compiled(monkeypatch) as mp:
                decode._INKLING2_COMPILED_VERIFIED.clear()
                sdpa_log = []
                orig_sdpa = mx.fast.scaled_dot_product_attention
                sdpa_b = lambda *ba, **bkw: (sdpa_log.append("b"), orig_sdpa(*ba, **bkw))[1]

                def _sdpa_a(*a, **kw):
                    sdpa_log.append("a")
                    mx.fast.scaled_dot_product_attention = sdpa_b
                    return orig_sdpa(*a, **kw)

                mp.setattr(mx.fast, "scaled_dot_product_attention", _sdpa_a)
                _equal(run(), ref)
                assert sdpa_log == ["a"] + ["b"] * (len(model.layer_indices) - 1)
            _equal(run(), ref)
            tr = decode._INKLING2_COMPILE_TRACE
            mx.disable_compile()
            try:
                tr.post = False
                assert _probe() == [None] and tr.pre and not tr.post
                assert _probe() == []
            finally:
                mx.enable_compile()
            _equal(mx.compile(lambda t: model(t, cache = _clone_inkling2_cache(lm, base)))(mx.array([[12]], mx.int32)), ref)
            assert {type(h) for h in _probe()} == {mx.array}
            for tbl, pred in (
                (decode._ATTN_RES_VERIFIED, lambda k: k[1] == 256 and k[3] == mx.float32),
                (decode._ATTN_RES_VERIFIED, lambda k: k[1] == 256 and k[3] == mx.bfloat16),
                (decode._MC_T1_VERIFIED, lambda k: k[0] == 256 and k[6] == 2e-6),
                (decode._MC_T1_VERIFIED, lambda k: k[0] == 256 and k[6] == 3e-6),
                (decode._DYN_CONV_VERDICTS, None),
                (decode._ROUTE_TOPK_VERDICTS, None),
                (decode._COMBINE_ROUTES_VERDICTS, None),
            ):
                keys = list(tbl) if pred is None else [k for k in tbl if pred(k)]
                with monkeypatch.context() as mp:
                    for k in keys:
                        mp.setitem(tbl, k, False)
                    assert keys and any(h is None for h in _probe(mp))
            with monkeypatch.context() as mp:
                mp.setattr(decode, "_INKLING2_COMPILED_BUNDLES", {("cap", i): None for i in range(256)})
                assert {type(h) for h in _probe(mp)} == {type(None)}
            with _no_compiled(monkeypatch):
                padded = _clone_inkling2_cache(lm, base)
                padded[-1].caches[1]._left_padding = mx.array([0])
                _equal(model(mx.array([[12]], mx.int32), cache = padded), ref)


def test_inkling2_compiled_visit_retrace_and_rollback(monkeypatch):
    with _saved_compile_env(monkeypatch, 293, clear = True) as lm:
        model, t_after = lm.model, mx.array([[15]], mx.int32)
        primed = _prime_compile_cache(lm)
        for kv in (c.caches[0] for c in primed[0]):  # a rejected draft leaves nonzero rows behind
            kv._written += 3
            kv.keys[..., kv._end :, :] = kv.values[..., kv._end :, :] = 1
        c_ref_after = _clone_inkling2_cache(lm, primed[0])
        with decode.inference_scopes(lm), _switched_off(monkeypatch, "COMPILE"):
            ref_next = model(mx.array([[12]], mx.int32), cache = c_ref_after)
            ref_after = model(t_after, cache = c_ref_after)
            mx.eval(ref_next, ref_after)
        bad_kernel = mx.fast.metal_kernel(name = "test_inkling2_bad_m", input_names = ["x"], output_names = ["y"], source = "bad")
        with decode.inference_scopes(lm):
            _equal(primed[2](), ref_next)
            _equal(primed[2](), ref_next)
            warmed_v, warmed_b = dict(decode._INKLING2_COMPILED_VERIFIED), dict(decode._INKLING2_COMPILED_BUNDLES)
            orig_build = decode._inkling2_build_visit_compiled
            step = decode._inkling2_enter_compile(model, _clone_inkling2_cache(lm, primed[0]), mx.zeros((1, 1, 256), mx.bfloat16))
            rebuild = lambda bk: orig_build(bk[0][0], step.prep_heads, step.ar_fn, step.swiglu_fn)
            for part, cut in (("pre", False), ("post", False), ("pre", True), ("post", True)):
                with monkeypatch.context() as mp:
                    verifies = _rec_calls(mp, "_inkling2_verify_visit")
                    hits = _rec_calls(mp, "_inkling2_try_compiled_visit")
                    mp.setattr(decode, "_INKLING2_COMPILED_VERIFIED", dict(warmed_v))
                    mp.setattr(decode, "_INKLING2_COMPILED_BUNDLES", {
                        bk: (rebuild(bk)[0], fn[1]) if part == "pre" else (fn[0], rebuild(bk)[1]) for bk, fn in warmed_b.items()
                    })
                    c_cut = _clone_inkling2_cache(lm, primed[0])
                    if cut:  # an interrupted check restores its cache and refuses its graph for good
                        with monkeypatch.context() as mp2, pytest.raises(pytest.fail.Exception):
                            mp2.setattr(decode, "_inkling2_verify_visit", _fail_compiled)
                            model(mx.array([[12]], mx.int32), cache = c_cut)
                    _equal(model(mx.array([[12]], mx.int32), cache = c_cut), ref_next)
                    assert {type(h) for h in hits} == ({mx.array, type(None)} if cut else {mx.array})
                    assert (hits[0] is None) is cut and len(verifies) == len(warmed_b) - cut
            for part, mode in (("pre", "mismatch"), ("post", "mismatch"), ("pre", "metal"), ("post", "metal")):
                with monkeypatch.context() as mp:
                    mp.setattr(decode, "_INKLING2_COMPILED_VERIFIED", dict(warmed_v) if mode == "metal" else {})
                    decode._INKLING2_COMPILED_BUNDLES.clear()
                    bad_calls = []

                    def _wrap(fn, idx, _m = mode, _c = bad_calls):
                        def _inner(*pa):
                            _c.append(1)
                            out = fn(*pa)
                            if _m == "mismatch":
                                return (out[0] + 1.0, *out[1:])
                            bad = bad_kernel(inputs = [out[idx]], grid = (1, 1, 1), threadgroup = (1, 1, 1),
                                             output_shapes = [out[idx].shape], output_dtypes = [out[idx].dtype])[0]
                            return tuple(bad if i == idx else v for i, v in enumerate(out))
                        return _inner

                    mp.setattr(decode, "_inkling2_build_visit_compiled", lambda *a, _p = part, **kw: (
                        (_wrap(p[0], 1), p[1]) if _p == "pre" else (p[0], _wrap(p[1], 0))
                    ) if (p := orig_build(*a, **kw)) else None)
                    c_fail = _clone_inkling2_cache(lm, primed[0])
                    _equal(model(mx.array([[12]], mx.int32), cache = c_fail), ref_next)
                    mx.eval(c_fail[0].caches[0].keys, c_fail[0].caches[0].values)
                    assert bad_calls and any(v is False for v in decode._INKLING2_COMPILED_VERIFIED.values())
                    before = len(bad_calls)
                    _equal(model(t_after, cache = c_fail), ref_after)
                    _assert_inkling2_caches_equal(c_fail, c_ref_after)
                    assert len(bad_calls) == before


@pytest.mark.parametrize("mode,window,total,pads,dtype", [
    ("sdpa", None, 664, [0, 16, 53, 8], mx.bfloat16), ("sdpa", None, 664, [0, 7, 0, 40], mx.float16), ("sdpa", 644, 664, [0, 7, 0, 40], mx.bfloat16),
    ("qwen", None, 664, [0, 16, 53, 8], mx.bfloat16), ("qwen", None, 664, [7, 4, 0, 9], mx.float16), ("sdpa", None, 664, [0] * 4, mx.bfloat16),
    ("ring", 1024, 664, [0, 8, 33, 2], mx.float16), ("ring", 664, 702, [0, 664], mx.bfloat16),
])
def test_batch_decode_attention_matches_fp32(monkeypatch, mode, window, total, pads, dtype):
    from mlx_vlm.models.cache import BatchKVCache, BatchRotatingKVCache; from unsloth_zoo.mlx import attention, generate
    if not attention.invariant_attention_available() or (mode == "qwen" and not hasattr(native, "_qwen3_5_left_padded_attention")):
        pytest.skip(reason="needs invariant attention and runtime helper")
    mx.random.seed(22); B, H, K, D, scale = len(pads), 24, 4, 256, 256 ** -0.5
    noise = lambda h, n: mx.random.normal((B, h, n, D)).astype(dtype)
    cache = BatchRotatingKVCache(window, pads) if mode == "ring" else BatchKVCache(pads)
    prefix = min(window or total, total - 2) if mode == "ring" else total - 2
    for n in (prefix, *([1] * (total - 2 - prefix))): cache.update_and_fetch(noise(K, n), noise(K, n))
    q, calls, fused, wkw = noise(H, 1), [], attention.invariant_attention, ({"window_size": window} if mode == "sdpa" and window else {})
    monkeypatch.setattr(attention, "invariant_attention", lambda *a, **kw: calls.append(kw["pads"]) or fused(*a, **kw)); attention.install_fused_attention()
    class Decoder(native.Qwen3_5Attention if mode == "qwen" else nn.Module):
        def __init__(self): nn.Module.__init__(self); self.k_proj = type("_T", (nn.Module,), {"weight": property(lambda s: pytest.fail("read weight"))})()
        def __call__(self, ids, cache):
            c = getattr(cache[0], "kv_cache", cache[0]); mask, (k, v) = c.make_mask(1, **wkw), c.update_and_fetch(noise(K, 1), noise(K, 1))
            if mode == "qwen":
                if not pads[0]: c._qwen3_5_decode_left_padding = pads
                return native._qwen3_5_left_padded_attention(q, k, v, scale = scale, cache = c, mask = None), k, v, mask
            if mode == "sdpa" and not window and any(pads): mask = mask[..., :k.shape[2]]
            return mx.fast.scaled_dot_product_attention(q, k, v, scale = scale, mask = mask if (any(pads) or window) else None), k, v, mask
    model = Decoder().eval(); wrapped = SimpleNamespace(kv_cache = cache) if mode == "sdpa" and not window and any(pads) else cache
    forward, batch = generate._ForwardWidth(model, batch_attention = True), SimpleNamespace(uids = range(B), prompt_cache = [wrapped])
    def _check(got, kk, vv, mm):
        kf, vf = (mx.repeat(x.astype(mx.float32), H // K, axis = 1) for x in (kk, vv))
        want = mx.softmax(mx.where(mm, q.astype(mx.float32) @ kf.swapaxes(-1, -2) * scale, -mx.inf), axis = -1) @ vf
        assert mx.abs(got.astype(mx.float32) - want).max().item() <= 0.02 * mx.abs(want).max().item()
    with (decode.exact_padded_row_decode(model) if mode == "qwen" else contextlib.nullcontext()):
        forward._batch_attention.prepare(batch); _check(*forward(mx.ones((B, 1), mx.int32), cache = [wrapped]))
        assert not calls and forward._batch_attention.layers == {0: (H // K, mode == "qwen")}
        stock = cache.make_mask(1, **wkw); forward._batch_attention.prepare(batch)
        out = forward(mx.ones((B, 1), mx.int32), cache = [wrapped]); _check(*out)
    turn = max(0, total - (window or total)) if mode == "ring" else 0
    want_pads = tuple(max(total - window if mode == "sdpa" and window else 0, max(0, p - turn)) for p in pads)
    assert mx.array_equal(out[3], stock) and calls == [want_pads] and "update_and_fetch" not in vars(cache)


def test_batch_decode_attention_tracks_rotations_between_membership_changes(monkeypatch):
    from mlx_vlm.models.cache import BatchKVCache, BatchRotatingKVCache; from unsloth_zoo.mlx import attention
    if not attention.invariant_attention_available():
        pytest.skip(reason="the kernel needs an Apple GPU")
    model, route, x, q = nn.Module().eval(), decode._BatchDecode(), mx.zeros((4, 2, 512, 128), mx.float16), mx.zeros((4, 16, 1, 128), mx.float16)
    rings = [BatchRotatingKVCache(512, [0, 3, 4, 0]) for _ in range(2)]; batch = SimpleNamespace(uids = range(4), prompt_cache = rings)
    for ring in rings: ring.update_and_fetch(x[:, :, :-2], x[:, :, :-2])
    with monkeypatch.context() as mp:
        mp.setattr(mx, "eval", lambda *_: pytest.fail("evaluated during probe")); route.prepare(batch)
        with decode.batch_decode_attention(model, rings, route):
            for ring in rings: m, (k, v) = ring.make_mask(1), ring.update_and_fetch(x[:, :, :1], x[:, :, :1]); assert route(q, k, v, 1.0, m) is None
    waits, evaluate = [], mx.eval
    for turn in range(6):
        with monkeypatch.context() as mp:
            mp.setattr(attention._BatchArray, "tolist", lambda *_: pytest.fail("read pending padding")); mp.setattr(np, "asarray", lambda *_: pytest.fail("copied pending padding"))
            mp.setattr(mx, "eval", lambda pads: waits.append((turn, len(pads))) or evaluate(pads)); route.prepare(batch)
            with decode.batch_decode_attention(model, rings, route):
                for ring in rings:
                    assert ("update_and_fetch" in vars(ring)) == ("make_mask" in vars(ring)) == (turn == 0 or turn >= 4)
                    mask, token = ring.make_mask(1), mx.full((4, 2, 1, 128), turn + 1, mx.float16)
                    split, (k, v) = (ring.make_mask(1, window_size = 256) if turn == 4 else None), ring.update_and_fetch(token, token)
                    assert mx.array_equal(mask[2, 0, 0], mx.roll(mx.arange(512) >= 4 - turn, turn)) and k[2, 0, turn - 1, 0].item() == turn + 1
                    if (turn == 0 or turn >= 4) and attention.invariant_attention_available():
                        mp.undo(); out = route(q, k, v, 1.0, mask)
                        assert out[2, 0, 0, 0].item() == pytest.approx(sum(range(1, turn + 2)) / (508 if not turn else 512), rel = 0.002) and (split is None or route(q, k, v, 1.0, split) is None)
    extra = BatchRotatingKVCache(512, [512])
    for n in (512, 1, 1, 1, 1, 1): extra.update_and_fetch(x[:1, :, :n], x[:1, :, :n])
    mx.eval(ring.state, extra.state); ring.extend(extra); batch.uids, batch.prompt_cache = range(5), [ring]
    route.prepare(batch); assert waits == [(0, 2), (4, 2)] and route.span(ring)[1] == (0, 0, 0, 0, 506)
    mx.eval(ring.state); ring.filter(mx.array([0, 1, 2])); batch.uids = range(3); route.prepare(batch); assert route.span(ring)[1] == (0, 0, 0)
    ring.trim(1); route.prepare(batch); assert not route.state
    full = BatchKVCache([0, 12, 20]); full.update_and_fetch(x[:3], x[:3]); mx.eval(full.state); full.filter(mx.array([1, 2]))
    batch.uids, batch.prompt_cache = (1, 2), [full]; route.prepare(batch); assert route.span(full)[1] == (0, 8)
    late, resumed = BatchRotatingKVCache(512, [0, 260, 265, 270, 275]), decode._BatchDecode(); resumed.layers[0] = (8, False)
    late.update_and_fetch(mx.zeros((5, 2, 500, 128), mx.float16), mx.zeros((5, 2, 500, 128), mx.float16)); mx.eval(late.state); late.filter(mx.array([1, 2, 3, 4])); batch = SimpleNamespace(uids = range(4), prompt_cache = [late])
    for n in range(501, 800):
        if resumed.prepare(batch) or late in resumed.state: break
        late.update_and_fetch(x[:, :, :1], x[:, :, :1])
    assert n < 799 and resumed.span(late)[1] == (0, 0, 0, 0)


@pytest.mark.parametrize("kv,share,width,start,pads,window,old,refused,hooks", [
    (4, 6, 128, 253, [0, 7], None, False, 0, 2), (2, 8, 128, 254, [0, 7], 512, False, 0, 2), (2, 8, 128, 256, [0, 0], 257, False, 0, 4),
    (1, 16, 256, 511, [0, 7], 512, False, 0, 0), (2, 8, 512, 511, [0, 0], None, False, 0, 0), (4, 6, 128, 664, [0, 7], None, True, 0, 0),
    (4, 6, 128, 2048, [0, 0], None, False, 0, 0), (4, 6, 128, 2048, [0, 7], None, False, 0, 4), (4, 4, 128, 1023, [0, 7], None, False, 0, 1),
    (4, 4, 128, 1040, [20, 30], None, False, 0, 4), (4, 6, 128, 270, [18, 22], None, False, 0, 1), (4, 6, 128, 253, [0, 7], None, False, 2, 0),
])
def test_batch_decode_attention_schedules_interception(monkeypatch, kv, share, width, start, pads, window, old, refused, hooks):
    from mlx_vlm.models.cache import BatchKVCache, BatchRotatingKVCache; from unsloth_zoo.mlx import attention
    model, b, probes = nn.Module().eval(), len(pads), []
    monkeypatch.setattr(decode.nax, "kernel_probe_passed", lambda key, *_: probes.append(key) or not refused); monkeypatch.setattr(attention, "invariant_attention", lambda q, *a, **kw: q)
    c, x, q = (BatchRotatingKVCache(window, pads) if window else BatchKVCache(pads)), mx.ones((b, kv, start - 1, width), mx.bfloat16), mx.ones((b, kv * share, 1, width), mx.bfloat16)
    c.update_and_fetch(x, x); batch, route, count = SimpleNamespace(uids = range(b), prompt_cache = [c]), decode._BatchDecode(), 0
    with monkeypatch.context() as mp:
        mp.setattr(mx, "eval", lambda *_: pytest.fail("evaluated during probe")); route.prepare(batch)
        with decode.batch_decode_attention(model, [c], route):
            m, (k, v) = c.make_mask(1), c.update_and_fetch(x[:, :, :1], x[:, :, :1])
            route(q, k, v, 0.125, None if old else (m if any(pads) else None), True if old else None)
    if window and not hooks: monkeypatch.setattr(mx, "eval", lambda *_: pytest.fail("settled an impossible window"))
    for t in range(4):
        batch.uids = range(t + 1, t + 1 + b) if refused else range(b); route.prepare(batch); assert not refused or not route.pending
        with decode.batch_decode_attention(model, [c], route):
            armed = "update_and_fetch" in vars(c) or "make_mask" in vars(c); count += armed
            m, (k, v) = c.make_mask(1), c.update_and_fetch(x[:, :, :1], x[:, :, :1])
            if armed: assert route(q, k, v, 0.125, m if any(pads) else None) is q
    assert count == hooks and probes == ([attention.BATCH_PROBE_KEY] if hooks or refused else [])
    if hooks == 2 and window is None:
        other = BatchKVCache(pads); other.update_and_fetch(x, x); other.left_padding, batch.prompt_cache[0] = c.left_padding, other
        route.prepare(batch); assert not route.state and route.pending
        for _ in range(3): other.update_and_fetch(x[:, :, :1], x[:, :, :1]); route.prepare(batch)
        assert other in route.state; other.left_padding = mx.array([0, 9]); route.prepare(batch)
    batch.prompt_cache.clear(); del c; assert not route.state and not route.pending


def test_batch_decode_attention_discovers_runtime_eligibility_and_declines_unproven_scopes(monkeypatch):
    from mlx_vlm.models import cache as runtime; from unsloth_zoo.mlx import attention, generate, utils as mlx_utils
    if not attention.invariant_attention_available():
        monkeypatch.setattr(decode.nax, "kernel_probe_passed", lambda key, *_: key == attention.BATCH_PROBE_KEY)
    attention.install_fused_attention(); locked = []
    _Lock = type("_L", (), {"__enter__": lambda s: locked.append(1), "__exit__": lambda s, *a: locked.append(0)})
    with monkeypatch.context() as mp: mp.setattr(decode, "_PADDED_ROW_LOCK", _Lock()); assert decode._padded_row_active() is False and locked == [1, 0]
    k, q, m0 = mx.ones((4, 2, 664, 128), mx.bfloat16), mx.ones((4, 32, 1, 128), mx.bfloat16), nn.Module().eval()
    for kind, fn in (("sinks", lambda r, kk, vv, mk: attention.fused_sdpa_over(attention._NATIVE_SDPA)(q, kk, vv, scale = 0.125, mask = mk, sinks = mx.ones(32, q.dtype))), ("float", lambda r, kk, vv, mk: r(q, kk, vv, 0.125, mk.astype(mx.float32))),
                     ("custom", lambda r, kk, vv, mk: r(q, kk, vv, 0.125, mx.ones(mk.shape, mx.bool_))), ("low", lambda r, kk, vv, mk: r(q[:, :4], kk, vv, 0.125, mk)), ("none", lambda *_: None)):
        c, r = runtime.BatchKVCache([0, 7, 0, 13]), decode._BatchDecode(); c.update_and_fetch(k, k)
        with monkeypatch.context() as mp:
            mp.setattr(mx, "eval", lambda *_: pytest.fail(f"evaluated {kind}"))
            for step in range(3):
                r.prepare(SimpleNamespace(uids = range(step, step + 4) if step == 2 else range(4), prompt_cache = [c]))
                with decode.batch_decode_attention(m0, [c], r):
                    assert (step == 0) == ("update_and_fetch" in vars(c))
                    mk, (kk, vv) = c.make_mask(1), c.update_and_fetch(k[:, :, :1], k[:, :, :1]); fn(r, kk, vv, mk)
        assert r.layers == {0: False} and not r.state and not r.probe and not r.pending
    mk_k, cs, mr = mx.ones((2, 4, 1024, 128), mx.bfloat16), [runtime.BatchKVCache([0, 7]) for _ in range(3)], decode._BatchDecode()
    for c in cs: c.update_and_fetch(mk_k, mk_k)
    mb = SimpleNamespace(uids = (0, 1), prompt_cache = cs); mr.prepare(mb)
    with decode.batch_decode_attention(m0, cs, mr):
        m, (k0, v0) = cs[0].make_mask(1), cs[0].update_and_fetch(mk_k[:, :, :1], mk_k[:, :, :1]); attention.fused_sdpa_over(attention._NATIVE_SDPA)(mx.ones((2, 32, 1, 128), mx.bfloat16), k0, v0, scale = 0.125, mask = m, sinks = mx.ones(32, mx.bfloat16))
        for ci, nh in ((1, 16), (2, 32)): m, (kk, vv) = cs[ci].make_mask(1), cs[ci].update_and_fetch(mk_k[:, :, :1], mk_k[:, :, :1]); mr(mx.ones((2, nh, 1, 128), mx.bfloat16), kk, vv, 0.125, m)
    mr.prepare(mb); assert mr.layers == {0: False, 1: (4, False), 2: (8, False)} and list(mr.state) == [cs[2]]
    c_tr, r_tr = runtime.BatchKVCache([0, 7, 0, 13]), decode._BatchDecode(); c_tr.update_and_fetch(k, k); b_tr = SimpleNamespace(uids = range(4), prompt_cache = [c_tr]); r_tr.prepare(b_tr)
    with decode.batch_decode_attention(m0, [c_tr], r_tr): pass
    with decode.batch_decode_attention(m0, [c_tr], r_tr): mk, (kk, vv) = c_tr.make_mask(1), c_tr.update_and_fetch(k[:, :, :1], k[:, :, :1]); mx.eval(mx.compile(lambda x: (r_tr(x, kk, vv, 0.125, mk), x.sum())[1])(q))
    with decode.batch_decode_attention(m0, [c_tr], r_tr): mk, (kk, vv) = c_tr.make_mask(1), c_tr.update_and_fetch(k[:, :, :1], k[:, :, :1]); r_tr(q, kk, vv, 0.125, mk)
    r_tr.prepare(b_tr); assert r_tr.layers == {0: (16, False)} and c_tr in r_tr.state
    c_nc, r_nc = runtime.BatchKVCache([0, 7, 0, 13]), decode._BatchDecode(); c_nc.update_and_fetch(k, k); r_nc.prepare(SimpleNamespace(uids = range(4), prompt_cache = [c_nc]))
    for _ in range(4):
        with decode.batch_decode_attention(m0, [c_nc], r_nc): pass
    assert r_nc.layers == {0: False} and not r_nc.probe
    Decoder = type("D", (nn.Module,), {"__call__": lambda s, ids, cache, inputs_embeds = None: (None if "make_mask" not in vars(cache[0]) else pytest.fail("hooked")) or ids.sum()})
    model, cache = Decoder().eval(), runtime.BatchKVCache([0, 7, 0, 13]); cache.update_and_fetch(k, k)
    with monkeypatch.context() as mp: mp.setattr(model, "named_modules", lambda: pytest.fail("walked modules")); assert generate._ForwardWidth(model)._batch_attention is None; forward = generate._ForwardWidth(model, batch_attention = True)
    route, ids, prepared = forward._batch_attention, mx.ones((4, 1), mx.int32), []
    monkeypatch.setattr(route, "prepare", lambda b: prepared.append(b) or decode._BatchDecode.prepare(route, b))
    for spec in (True, False): generate._next_vlm_batch(SimpleNamespace(_generation_batch = SimpleNamespace(is_speculative = spec, _language_model = forward, uids = range(4), prompt_cache = [cache]), model = None, next = lambda: ((), ())))
    assert len(prepared) == 1
    mx.eval(forward(ids[:1], cache = [cache]), forward(mx.ones((4, 2), mx.int32), cache = [cache]), forward(ids, inputs_embeds = mx.ones((4, 1)), cache = [cache]), mx.compile(lambda x: forward(x, cache = [cache]))(ids))
    with decode.batch_decode_attention(model, [cache], route): mk, (kk, vv) = cache.make_mask(1), cache.update_and_fetch(k[:, :, :1], k[:, :, :1]); route(q, kk, vv, 0.125, mk)
    route.prepare(SimpleNamespace(uids = range(4), prompt_cache = [cache])); assert cache in route.state
    cache._right_padding = mx.array([0, 0, 0, 1]); assert not decode._batch_cache_aligned(cache); del cache._right_padding
    if hasattr(runtime, "RaggedBatchKVCache"):
        ragged, other = runtime.RaggedBatchKVCache([0, 3]), decode._BatchDecode(); ragged.update_and_fetch(k[:2], k[:2]); other.layers[0] = (16, False); other.prepare(SimpleNamespace(uids = range(2), prompt_cache = [ragged]))
        with decode.batch_decode_attention(model, [ragged], other):
            ragged.trim_right([0, 1]); assert mx.array_equal(ragged.make_mask(1), type(ragged).make_mask(ragged, 1)); ragged.update_and_fetch(k[:2, :, :1], k[:2, :, :1]); assert attention._BATCH_DECODE.get().current is None
        assert decode._batch_cache_update(ragged) is None
    with decode.batch_decode_attention(model, [cache], route):
        append = lambda **kw: (cache.make_mask(1, **kw), cache.update_and_fetch(k[:, :, :1], k[:, :, :1]))
        mask, pair = append(); active = attention._BATCH_DECODE.get(); call = lambda m: active(q, *pair, 0.125, m); monkeypatch.setattr(attention, "invariant_attention", lambda *a, **kw: q)
        assert call(mask) is q and call(mask[..., :pair[0].shape[2]]) is q and call(mask[..., -pair[0].shape[2]:]) is q and call(mask[..., ::-1]) is None
        assert active(mx.ones((4, 128, 1, 128), mx.bfloat16), *pair, 0.125, mask) is q and attention.fused_sdpa_over(lambda *a, **kw: k)(q, *pair, scale = 0.125, mask = mask) is k
        assert attention.fused_sdpa_over(attention._NATIVE_SDPA)(q, *pair, scale = 0.125, mask = mask, sinks = mx.ones(32, q.dtype)) is not q
        with monkeypatch.context() as mp: mp.setattr(attention, "_NATIVE_SDPA", lambda *a, **kw: k); assert attention.fused_sdpa_over(attention._NATIVE_SDPA)(q, *pair, scale = 0.125, mask = mask) is k
        for obj, name, val in ((mlx_utils, "mlx_training_patches_active", lambda: True), (decode._VERIFY_STATE, "attention", True)):
            with monkeypatch.context() as mp: mp.setattr(obj, name, val, raising = False); assert call(mask) is None
        def traced(x): assert active(x, *pair, 0.125, mask) is None; return x.sum()
        mx.eval(mx.compile(traced)(q), mx.grad(traced)(q)); other_m, pair = append(right_padding = mx.array([0, 0, 0, 1])); assert call(other_m) is None
        for mut in (lambda m: m.__setitem__((3, slice(None), slice(None), 0), False), lambda m: m.__setitem__((3, slice(None), slice(None), slice(None)), False)):
            mask, pair = append(); sl = mask[..., :pair[0].shape[2]]; assert call(mx.array(mask)) is None; mut(sl); assert call(sl) is None and call(mask) is q; mut(mask); assert call(mask) is None
        assert call(None) is call(mask.astype(mx.float32)) is active(q, *pair, 0.125, None, [0, 7, 0, 12]) is None; mask, pair = append()
        assert call(mask) is q and all(active(q, v, v, 0.125, mask) is None for v in pair) and active(q[:, :2], *pair, 0.125, mask) is None
        pair[1][3, :, 20, :] = 0; assert call(mask) is None; mask, pair = append(); changed = pair[0]; changed += 1; assert call(mask) is None
        if hasattr(native, "_qwen3_5_left_padding_info"):
            padded, pair = decode._padded_row_route(native, lambda *a, **kw: None, ()), cache.update_and_fetch(k[:, :, :1], k[:, :, :1]); cache.left_padding[1] = 12; assert padded(q, *pair, cache = cache, scale = 0.125, mask = None) is None
    assert attention._BATCH_DECODE.get() is None; route.prepare(SimpleNamespace(uids = [0, 1, 2, 5], prompt_cache = [cache])); assert cache in route.state
    with decode.batch_decode_attention(model, [cache], route): cache.update_and_fetch(k[:, :, :1], k[:, :, :1])
    assert cache not in route.state; cache.left_padding = mx.array([0, 7, 0, cache._idx + 1]); route.prepare(SimpleNamespace(uids = [0, 1, 2, 4], prompt_cache = [cache])); assert not route.state
    cache.update_and_fetch(k[:, :, :1], k[:, :, :1]); route.prepare(SimpleNamespace(uids = range(4), prompt_cache = [cache]))
    for key, val in (("_unsloth_speculative_call", 1), (decode._FAST_VERIFY_PIN, False)):
        with monkeypatch.context() as mp:
            mp.setitem(vars(model), key, val)
            with decode.batch_decode_attention(model, [cache], route): assert attention._BATCH_DECODE.get() is None
    model.train()
    with decode.batch_decode_attention(model, [cache], route): assert attention._BATCH_DECODE.get() is None
