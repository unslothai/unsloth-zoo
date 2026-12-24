# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""LoRA layers in generation use fewer launches and give mlx-lm's own bits."""

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
lora = pytest.importorskip("mlx_lm.tuner.lora")
utils = pytest.importorskip("unsloth_zoo.mlx.utils")


def _layer(dtype = mx.bfloat16, quantized = False, dropout = 0.0):
    base = nn.Linear(64, 96, bias = False)
    base.weight = base.weight.astype(dtype)
    layer = lora.LoRALinear.from_base(nn.QuantizedLinear.from_linear(base) if quantized else base, r = 4, dropout = dropout, scale = 0.37)
    layer.lora_b = mx.random.normal(layer.lora_b.shape)
    layer.eval()
    mx.eval(layer.parameters())
    return layer


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_the_bits_are_those_of_the_stock_call(dtype, quantized):
    mx.random.seed(0)
    layers, stock = [_layer(dtype, quantized) for _ in range(3)], lora.LoRALinear.__call__
    first, second = (mx.random.normal((4, rows, 64)).astype(dtype) for rows in (1, 7))
    expected = [layer(x) for x in (first, second) for layer in layers]
    with utils.lean_lora_calls():
        assert lora.LoRALinear.__call__ is not stock
        got = [layer(x) for x in (first, second) for layer in layers]
    assert lora.LoRALinear.__call__ is stock
    assert all(a.dtype == b.dtype == dtype and mx.array_equal(a, b).item() for a, b in zip(expected, got))


def test_a_shared_input_is_cast_once(monkeypatch):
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
