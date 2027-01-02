# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
lora = pytest.importorskip("mlx_lm.tuner.lora")
utils = pytest.importorskip("unsloth_zoo.mlx.utils")

from mlx_simulation import mlx_is_simulated

pytestmark = pytest.mark.skipif(mlx_is_simulated(), reason = "needs real mlx, not the simulation shim")
STOCK = lora.LoRALinear.__call__


def _layer(dtype = mx.bfloat16, bias = False, quantized = False, dropout = 0.0):
    mx.random.seed(0)
    base = nn.Linear(256, 384, bias = bias)
    base.set_dtype(dtype)
    if bias:
        base.bias = (0.3 * mx.random.normal((384,))).astype(dtype)
    if quantized:
        base = nn.QuantizedLinear.from_linear(base)
    layer = lora.LoRALinear.from_base(base, r = 8, scale = 2.0, dropout = dropout)
    layer.lora_b = mx.random.normal(layer.lora_b.shape)
    mx.eval(layer.parameters())
    return layer, mx.random.normal((2, 64, 256)).astype(dtype)


def _share(layer, x, small = 2e-4):
    exact = lambda: x.astype(mx.float32) @ layer.linear.weight.astype(mx.float32).T
    lora_of = lambda: layer.scale * ((x.astype(mx.float32) @ layer.lora_a) @ layer.lora_b)
    layer.lora_b = layer.lora_b * (small * mx.linalg.norm(exact()) / mx.linalg.norm(lora_of()))
    want, with_lora = lora_of(), layer(x).astype(mx.float32)
    layer.lora_b = mx.zeros_like(layer.lora_b)
    got = with_lora - layer(x).astype(mx.float32)
    return ((got * want).sum() / (want * want).sum()).item()


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_a_small_lora_arrives(dtype, bias):
    before = _share(*_layer(dtype, bias))
    with utils.whole_lora_sums():
        after = _share(*_layer(dtype, bias))
    assert lora.LoRALinear.__call__ is STOCK
    assert before < (0.5 if dtype == mx.bfloat16 else 0.95)
    assert after == pytest.approx(1.0, abs = 0.15)


def test_the_gradient_is_that_of_float32():
    layer, x = _layer()
    target = mx.random.normal((2, 64, 384))

    def loss(params, x, module):
        module.update(params)
        return (module(x).astype(mx.float32) * target).sum()

    params = {"lora_a": layer.lora_a, "lora_b": layer.lora_b}
    with utils.whole_lora_sums():
        got = mx.grad(loss, argnums = (0, 1))(params, x, layer)
    full, _ = _layer()
    full.linear.weight = full.linear.weight.astype(mx.float32)
    want = mx.grad(loss, argnums = (0, 1))(params, x.astype(mx.float32), full)
    for a, b in ((got[0]["lora_a"], want[0]["lora_a"]), (got[0]["lora_b"], want[0]["lora_b"]), (got[1], want[1])):
        assert (mx.linalg.norm(a.astype(mx.float32) - b) / mx.linalg.norm(b)).item() < 0.02
    assert got[0]["lora_b"].dtype == mx.float32 and got[1].dtype == mx.bfloat16


@pytest.mark.parametrize("case", ["quantized float16", "float32", "switch"])
def test_the_other_layers_keep_their_bits(case, monkeypatch):
    if case == "switch":
        monkeypatch.setenv("UNSLOTH_MLX_WHOLE_LORA", "0")
    dtype = {"quantized float16": mx.float16, "float32": mx.float32}.get(case, mx.bfloat16)
    layer, x = _layer(dtype, quantized = case.startswith("quantized"))
    expected = layer(x)
    with utils.whole_lora_sums():
        assert (lora.LoRALinear.__call__ is STOCK) is (case == "switch")
        assert mx.array_equal(layer(x), expected).item()


def test_generation_inside_training_is_as_before():
    layer, x = _layer()
    expected = layer(x)
    layer.eval()
    with utils.whole_lora_sums():
        whole = lora.LoRALinear.__call__
        with utils.lean_lora_calls():
            assert mx.array_equal(layer(x), expected).item()
        assert lora.LoRALinear.__call__ is whole
        assert not mx.array_equal(layer(x), expected).item()
    assert lora.LoRALinear.__call__ is STOCK


def test_an_error_in_training_removes_it():
    with pytest.raises(RuntimeError), utils.whole_lora_sums():
        raise RuntimeError("stopped")
    assert lora.LoRALinear.__call__ is STOCK


@pytest.mark.parametrize("stream_first", [False, True])
@pytest.mark.parametrize("training_ends_first", [False, True])
def test_a_stream_left_open_neither_stops_nor_keeps_it(stream_first, training_ends_first):
    layer, x = _layer()
    expected = layer(x)
    with utils.whole_lora_sums():
        whole = layer(x)
    training, stream = utils.whole_lora_sums(), utils.lean_lora_calls()
    for context in (stream, training) if stream_first else (training, stream):
        context.__enter__()
    assert mx.array_equal(layer(x), whole).item()
    first, last = (training, stream) if training_ends_first else (stream, training)
    first.__exit__(None, None, None)
    assert mx.array_equal(layer(x), expected if training_ends_first else whole).item()
    last.__exit__(None, None, None)
    assert lora.LoRALinear.__call__ is STOCK and not utils._LORA_CALLS


@pytest.mark.parametrize("quantized", [False, True])
def test_a_compiled_checkpointed_step_uses_it(quantized, monkeypatch):
    calls = []
    real = utils.mx.addmm
    monkeypatch.setattr(utils.mx, "addmm", lambda *a, **k: calls.append(1) or real(*a, **k))
    layer, x = _layer(quantized = quantized, dropout = 0.1)
    layer.train()

    @mx.compile
    def step(a, b, x):
        def loss(a, b):
            def forward(a, b, x):
                layer.lora_a, layer.lora_b = a, b
                return layer(x).astype(mx.float32).square().mean()
            return mx.checkpoint(forward)(a, b, x)
        return mx.value_and_grad(loss, argnums = (0, 1))(a, b)

    with utils.whole_lora_sums():
        value, grads = step(layer.lora_a, layer.lora_b, x)
        mx.eval(value, grads)
    assert calls
    assert mx.isfinite(value).item() and all(mx.abs(g).max().item() > 0 for g in grads)


def test_a_quantized_bfloat16_lora_runs_in_bfloat16(monkeypatch):
    seen = []
    real = utils.mx.addmm
    monkeypatch.setattr(utils.mx, "addmm", lambda c, a, b, **k: seen.append((a.dtype, b.dtype)) or real(c, a, b, **k))
    layer, x = _layer(quantized = True)
    expected = layer(x)
    with utils.whole_lora_sums():
        got = layer(x)
    assert seen == [(mx.bfloat16, mx.bfloat16)] and got.dtype == mx.bfloat16
    assert mx.allclose(got.astype(mx.float32), expected.astype(mx.float32), atol = 5e-2, rtol = 5e-2).item()


def test_a_quantized_bfloat16_gradient_is_close_to_float32():
    layer, x = _layer(quantized = True)
    target = mx.random.normal((2, 64, 384))

    def loss(params, x):
        layer.update(params)
        return (layer(x).astype(mx.float32) * target).sum()

    params = {"lora_a": layer.lora_a, "lora_b": layer.lora_b}
    want = mx.grad(loss)(params, x.astype(mx.float32))
    with utils.whole_lora_sums():
        got = mx.grad(loss)(params, x)
    for name in ("lora_a", "lora_b"):
        assert got[name].dtype == mx.float32
        assert (mx.linalg.norm(got[name] - want[name]) / mx.linalg.norm(want[name])).item() < 0.01


def _quantized_share(layer, x, small = 2e-4):
    # The quantized output is rounded to bfloat16 before any LoRA is added, so a small one still rounds away.
    linear = layer.linear
    weight = mx.dequantize(linear.weight, linear.scales, linear.biases, group_size = linear.group_size, bits = linear.bits)
    exact = x.astype(mx.float32) @ weight.astype(mx.float32).T
    lora_of = lambda: layer.scale * ((x.astype(mx.float32) @ layer.lora_a) @ layer.lora_b)
    layer.lora_b = layer.lora_b * (small * mx.linalg.norm(exact) / mx.linalg.norm(lora_of()))
    want, with_lora = lora_of(), layer(x).astype(mx.float32)
    layer.lora_b = mx.zeros_like(layer.lora_b)
    got = with_lora - layer(x).astype(mx.float32)
    return ((got * want).sum() / (want * want).sum()).item()


def test_a_quantized_small_lora_arrives_as_with_mlx_lm():
    before = _quantized_share(*_layer(quantized = True))
    with utils.whole_lora_sums():
        after = _quantized_share(*_layer(quantized = True))
    assert after == pytest.approx(before, abs = 0.02)


def test_a_quantized_lora_keeps_dropout_and_an_array_scale():
    layer, x = _layer(quantized = True, dropout = 0.5)
    layer.train()
    mx.random.seed(1)
    expected = layer(x)
    with utils.whole_lora_sums():
        mx.random.seed(1)
        got = layer(x)
        layer.scale = mx.array(2.0)
        mx.random.seed(2)
        array_scale = layer(x)
        mx.random.seed(2)
        assert mx.array_equal(array_scale, STOCK(layer, x)).item()
    assert mx.allclose(got.astype(mx.float32), expected.astype(mx.float32), atol = 5e-2, rtol = 5e-2).item()
