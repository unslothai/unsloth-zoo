# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""LoRA layers in generation use fewer launches and give mlx-lm's own bits."""

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
lora = pytest.importorskip("mlx_lm.tuner.lora")
utils = pytest.importorskip("unsloth_zoo.mlx.utils")

from mlx_simulation import mlx_is_simulated

pytestmark = pytest.mark.skipif(mlx_is_simulated(), reason = "needs real mlx, not the simulation shim")

metal = pytest.mark.skipif(not mx.metal.is_available(), reason = "needs Metal")


def _layer(dtype = mx.bfloat16, quantized = False, dropout = 0.0, rank = 4, sizes = (64, 96)):
    base = nn.Linear(*sizes, bias = False)
    base.weight = base.weight.astype(dtype)
    layer = lora.LoRALinear.from_base(nn.QuantizedLinear.from_linear(base) if quantized else base, r = rank, dropout = dropout, scale = 0.37)
    layer.lora_b = mx.random.normal(layer.lora_b.shape)
    layer.eval()
    mx.eval(layer.parameters())
    return layer


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_the_bits_are_those_of_the_stock_call(dtype, quantized, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MLX_LORA_KERNEL", "0")
    mx.random.seed(0)
    layers, stock = [_layer(dtype, quantized) for _ in range(3)], lora.LoRALinear.__call__
    first, second = (mx.random.normal((4, rows, 64)).astype(dtype) for rows in (1, 7))
    expected = [layer(x) for x in (first, second) for layer in layers]
    with utils.lean_lora_calls():
        assert lora.LoRALinear.__call__ is not stock
        got = [layer(x) for x in (first, second) for layer in layers]
    assert lora.LoRALinear.__call__ is stock
    assert all(a.dtype == b.dtype == dtype and mx.array_equal(a, b).item() for a, b in zip(expected, got))


DTYPES = [mx.bfloat16, mx.float16, mx.float32]


@pytest.mark.parametrize("adapter", DTYPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_mixed_dtypes_keep_the_stock_bits(dtype, adapter):
    layer = _layer(dtype)
    layer.lora_a, layer.lora_b = layer.lora_a.astype(adapter), layer.lora_b.astype(adapter)
    for x in (mx.random.normal((4, 7, 64)).astype(d) for d in DTYPES):
        expected = layer(x)
        with utils.lean_lora_calls():
            got = layer(x)
        assert got.dtype == expected.dtype and mx.array_equal(got, expected).item(), x.dtype


def _lora_model(dtype, quantized):
    from mlx_lm.models import llama
    from mlx_lm.tuner.utils import linear_to_lora_layers
    model = llama.Model(llama.ModelArgs(
        model_type = "llama", hidden_size = 64, num_hidden_layers = 3, intermediate_size = 128, num_attention_heads = 4,
        rms_norm_eps = 1e-5, vocab_size = 128, tie_word_embeddings = False))
    model.set_dtype(dtype)
    if quantized:
        nn.quantize(model, group_size = 32, bits = 4)
    names = [f"self_attn.{p}_proj" for p in "qkvo"] + [f"mlp.{p}_proj" for p in ("gate", "up", "down")]
    linear_to_lora_layers(model, 3, {"rank": 4, "scale": 0.5, "dropout": 0.0, "keys": names})
    for _, module in model.named_modules():
        if type(module) is lora.LoRALinear:
            module.lora_b = mx.random.normal(module.lora_b.shape)
    model.eval()
    return model, 3 * len(names)


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_every_projection_of_a_model_takes_the_fused_add(dtype, quantized, monkeypatch):
    from unsloth_zoo.mlx.generate import generation_mode
    model, projections = _lora_model(dtype, quantized)
    tokens, fused, add = mx.array([[1, 2, 3]]), [], utils._add_lora()
    expected = model(tokens)
    mx.eval(expected)
    monkeypatch.setattr(utils, "_add_lora", lambda: lambda *args: fused.append(1) or add(*args))
    with generation_mode(model):
        got = model(tokens)
        mx.eval(got)
    assert len(fused) == projections and mx.array_equal(got, expected).item()


def test_a_shared_input_is_cast_once(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MLX_LORA_KERNEL", "0")
    casts, layers = [], [_layer() for _ in range(3)]

    class Input:  # counts the casts of one projection input
        dtype = mx.bfloat16

        def __init__(self, value):
            self.value = value

        def astype(self, dtype):
            casts.append(dtype)
            return self.value.astype(dtype)

    for layer in layers:
        layer.linear = lambda x: mx.zeros((1, 96), mx.bfloat16)
    with utils.lean_lora_calls():
        for x in (Input(mx.ones((1, 64), mx.bfloat16)), Input(mx.zeros((1, 64), mx.bfloat16))):
            for layer in layers:
                layer(x)
    assert casts == [mx.float32] * 2


def test_training_layers_other_patches_and_the_switch_keep_the_stock_call(monkeypatch):
    stock, layer, x = lora.LoRALinear.__call__, _layer(dropout = 0.5), mx.ones((2, 64), mx.bfloat16)
    layer.train()
    mx.random.seed(1)
    expected = layer(x)
    mx.eval(expected)
    mx.random.seed(1)
    with utils.lean_lora_calls():
        assert mx.array_equal(expected, layer(x)).item()  # the dropout mask was drawn
    monkeypatch.setenv("UNSLOTH_MLX_LEAN_LORA", "0")
    with utils.lean_lora_calls():
        assert lora.LoRALinear.__call__ is stock
    monkeypatch.delenv("UNSLOTH_MLX_LEAN_LORA")

    def patched(self, x):
        return stock(self, x)

    monkeypatch.setattr(lora.LoRALinear, "__call__", patched)
    with utils.lean_lora_calls():
        assert lora.LoRALinear.__call__ is patched


def test_generation_enters_the_lean_calls():
    from unsloth_zoo.mlx.generate import generation_mode
    stock = lora.LoRALinear.__call__

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = _layer()

    with generation_mode(Model()):
        assert lora.LoRALinear.__call__ is not stock
        with generation_mode(Model()):
            pass
        assert lora.LoRALinear.__call__ is not stock
    assert lora.LoRALinear.__call__ is stock


def _launches(monkeypatch):
    seen, launch = [], utils._lora_launch
    monkeypatch.setattr(utils, "_lora_launch", lambda x, *args: seen.append(x.shape) or launch(x, *args))
    return seen


@metal
@pytest.mark.parametrize("rank", [1, 8, 16, 64])
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_one_token_steps_take_one_launch_no_less_accurate(dtype, quantized, rank, monkeypatch):
    np = pytest.importorskip("numpy")
    mx.random.seed(rank)
    layer, x = _layer(dtype, quantized, rank = rank, sizes = (1024, 3072)), mx.random.normal((5, 1, 1024)).astype(dtype)
    base, stock = layer.linear(x), layer(x)
    exact = lambda value: np.array(value.astype(mx.float32)).astype(np.float64)
    change = layer.scale * (exact(x) @ exact(layer.lora_a)) @ exact(layer.lora_b)
    truth = exact(base) + change
    seen = _launches(monkeypatch)
    with utils.lean_lora_calls():
        got = layer(x)
    assert (5, 1, 1024) in seen and got.dtype == dtype and got.shape == stock.shape
    assert np.abs(change).mean() > 0.1 * np.abs(exact(base)).mean()  # an adapter that is left out would show
    ours, theirs = np.abs(exact(got) - truth), np.abs(exact(stock) - truth)
    assert ours.mean() <= 1.01 * theirs.mean() and ours.max() <= 1.5 * theirs.max()


@metal
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_every_projection_of_a_model_takes_the_launch_on_every_step(dtype, quantized, monkeypatch):
    from mlx_lm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx.generate import generation_mode
    model, projections = _lora_model(dtype, quantized)
    assert utils._lora_launch_works(dtype, 4)
    seen, cache = _launches(monkeypatch), make_prompt_cache(model)
    with generation_mode(model, call = ("batch",)):
        mx.eval(model(mx.array([[1, 2, 3], [4, 5, 6]]), cache = cache))
        assert not seen
        for step in range(1, 4):
            mx.eval(model(mx.array([[step], [step + 7]]), cache = cache))
            assert len(seen) == step * projections
        with generation_mode(model, call = ("batch", "speculative")):
            mx.eval(model(mx.array([[4], [11]]), cache = cache))
        assert len(seen) == 3 * projections
        mx.eval(model(mx.array([[5], [12]]), cache = cache))
        assert len(seen) == 4 * projections


@metal
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_the_launch_does_not_wait_for_the_layer(dtype, monkeypatch):
    model, projections = _lora_model(dtype, True)
    kernel, layers, launched = utils._lora_kernel(), [], []
    linear = nn.QuantizedLinear.__call__
    monkeypatch.setattr(nn.QuantizedLinear, "__call__", lambda self, x: layers.append(linear(self, x)) or layers[-1])

    def record(**kwargs):
        launched.append(not any(value is layers[-1] for value in kwargs["inputs"]))
        return kernel(**kwargs)

    assert utils._lora_launch_works(dtype, 4)
    monkeypatch.setattr(utils, "_lora_kernel", lambda: record)
    with utils.lean_lora_calls():
        mx.eval(model(mx.array([[1], [2]])))
    assert launched == [True] * projections


@pytest.mark.parametrize("drafts_close_first", [True, False])
def test_a_nested_draft_stops_the_launches_until_it_closes(drafts_close_first, monkeypatch):
    seen, stock = [], lora.LoRALinear.__call__
    monkeypatch.setattr(utils, "_lora_launch_works", lambda *args: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.Device(mx.gpu))
    monkeypatch.setattr(utils, "_lora_launch", lambda x, y, *args: seen.append(1) or y)
    layer, x = _layer(), mx.random.normal((2, 1, 64)).astype(mx.bfloat16)
    expected, plain, drafts = layer(x), utils.lean_lora_calls(("batch",)), utils.lean_lora_calls(("batch", "speculative"))
    plain.__enter__()
    layer(x)
    assert len(seen) == 1
    drafts.__enter__()
    assert mx.array_equal(layer(x), expected).item() and len(seen) == 1
    (drafts if drafts_close_first else plain).__exit__(None, None, None)
    layer(x)
    assert len(seen) == (2 if drafts_close_first else 1)
    (plain if drafts_close_first else drafts).__exit__(None, None, None)
    assert lora.LoRALinear.__call__ is stock and utils._LORA_DRAFTING == [0]


@metal
def test_each_row_is_independent_of_the_batch():
    layer, x = _layer(rank = 8, sizes = (256, 512)), mx.random.normal((9, 1, 256)).astype(mx.bfloat16)
    base = layer.linear(x)
    outputs = [utils._lora_launch(x[i:j], base[i:j], layer.lora_a, layer.lora_b, layer.scale) for i, j in ((0, 9), (0, 4), (4, 9))]
    assert mx.array_equal(outputs[0], mx.concatenate(outputs[1:])).item()


@metal
def test_other_shapes_drafts_and_the_switch_keep_the_stock_bits(monkeypatch):
    layer, seen = _layer(rank = 8), _launches(monkeypatch)
    one, block = (mx.random.normal((2, n, 64)).astype(mx.bfloat16) for n in (1, 6))
    wide, lone = (mx.random.normal((rows, 1, 64)).astype(mx.bfloat16) for rows in (65, 1))
    utils._lora_launch_works(mx.bfloat16, 8)
    seen.clear()

    def same(x, call = None):
        expected = layer(x)
        with utils.lean_lora_calls(call):
            return mx.array_equal(layer(x), expected).item() and not seen

    assert same(block) and same(wide) and same(lone) and same(one, ("batch", "speculative")) and same(one, "speculative")
    monkeypatch.setenv("UNSLOTH_MLX_LORA_KERNEL", "0")
    assert same(one)
    monkeypatch.delenv("UNSLOTH_MLX_LORA_KERNEL")
    with mx.stream(mx.cpu):
        assert same(one)  # after the GPU passed the probe
    same(one)
    assert seen


def test_a_gpu_that_cannot_run_the_kernel_keeps_the_stock_bits(monkeypatch):
    monkeypatch.setattr(utils, "_lora_launch", lambda *args: (_ for _ in ()).throw(ValueError("threadgroup too large")))
    utils._lora_launch_works.cache_clear()
    layer, x = _layer(), mx.random.normal((2, 1, 64)).astype(mx.bfloat16)
    expected = layer(x)
    try:
        with utils.lean_lora_calls():
            assert mx.array_equal(layer(x), expected).item()
    finally:
        utils._lora_launch_works.cache_clear()
