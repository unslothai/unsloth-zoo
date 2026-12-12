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

import pytest

mx = pytest.importorskip("mlx.core")
if "mlx_simulation" in str(getattr(mx, "__file__", "")):
    pytest.skip("requires real MLX runtime", allow_module_level=True)

import mlx.nn as nn
from mlx_lm.tuner.lora import LoRALinear

import unsloth_zoo.mlx.utils as mlx_utils


def _lora(dtype, quantized=False, scale=2.0):
    mx.random.seed(0)
    base = nn.Linear(256, 384, bias=True)
    base.set_dtype(dtype)
    if quantized:
        base = nn.QuantizedLinear.from_linear(base, group_size=64, bits=4)
    lora = LoRALinear.from_base(base, r=16, scale=scale)
    lora.lora_b = mx.random.normal(lora.lora_b.shape) * 0.05
    return lora


@pytest.fixture
def training():
    mlx_utils.acquire_mlx_training_patches()
    yield
    mlx_utils.release_mlx_training_patches()


def test_lora_call_is_patched_only_while_training():
    native = LoRALinear.__call__
    assert getattr(native, "_unsloth_original", None) is None
    mlx_utils.acquire_mlx_training_patches()
    try:
        assert LoRALinear.__call__._unsloth_original is native
        paused = mlx_utils.pause_mlx_training_patches()
        try:
            # Evaluation inside a run pauses the patches; only the last run's pause takes them off.
            assert (LoRALinear.__call__ is native) == paused
        finally:
            mlx_utils.resume_mlx_training_patches(paused)
        assert LoRALinear.__call__._unsloth_original is native
    finally:
        mlx_utils.release_mlx_training_patches()
    assert LoRALinear.__call__ is native


def test_a_rebound_lora_call_is_left_alone(monkeypatch):
    def rebound(self, x):
        return self.linear(x)

    monkeypatch.setattr(LoRALinear, "__call__", rebound)
    mlx_utils.acquire_mlx_training_patches()
    try:
        assert LoRALinear.__call__ is rebound
    finally:
        mlx_utils.release_mlx_training_patches()
    assert LoRALinear.__call__ is rebound


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("quantized", [False, True])
def test_training_lora_keeps_the_mlx_lm_forward_outside_bfloat16(training, dtype, quantized):
    # Unscaled float16 gradients underflow in a float16 LoRA backward; float32 has nothing to gain.
    dt = getattr(mx, dtype)
    lora = _lora(dt, quantized)
    x = mx.random.normal((2, 64, 256)).astype(dt)
    assert mx.array_equal(LoRALinear.__call__(lora, x), LoRALinear.__call__._unsloth_original(lora, x)).item()


@pytest.mark.parametrize("dtype", ["bfloat16"])
@pytest.mark.parametrize("quantized", [False, True])
def test_training_lora_matches_mlx_lm_in_the_activation_dtype(training, dtype, quantized):
    dt = getattr(mx, dtype)
    lora = _lora(dt, quantized)
    x = mx.random.normal((2, 64, 256)).astype(dt)
    cot = mx.random.normal((2, 64, 384)).astype(dt)

    def loss(params, call):
        lora.update(params)
        return (call(lora, x) * cot).astype(mx.float32).sum()

    native = LoRALinear.__call__._unsloth_original
    params = lora.trainable_parameters()
    out, ref = LoRALinear.__call__(lora, x), native(lora, x)
    assert out.dtype == dt
    tol = 5e-2
    assert mx.allclose(out.astype(mx.float32), ref.astype(mx.float32), atol=tol, rtol=tol).item()
    grads = mx.grad(loss)(params, LoRALinear.__call__)
    refs = mx.grad(loss)(params, native)
    for name in ("lora_a", "lora_b"):
        g, r = grads[name], refs[name]
        assert g.dtype == mx.float32   # adapters stay float32; only the matmuls run in the activation dtype
        rel = (mx.linalg.norm(g - r) / mx.linalg.norm(r)).item()
        assert rel < 1e-2, (name, rel)


def test_training_lora_keeps_dropout_and_scale(training):
    lora = _lora(mx.bfloat16, scale=4.0)
    lora.dropout = nn.Dropout(p=0.5)
    x = mx.ones((1, 8, 256), dtype=mx.bfloat16)
    lora.train()
    mx.random.seed(1)
    out = LoRALinear.__call__(lora, x)
    mx.random.seed(1)
    ref = LoRALinear.__call__._unsloth_original(lora, x)
    assert mx.allclose(out.astype(mx.float32), ref.astype(mx.float32), atol=5e-2, rtol=5e-2).item()


def test_an_array_scale_keeps_the_mlx_lm_forward(training):
    lora = _lora(mx.bfloat16)
    lora.scale = mx.array(2.0)
    x = mx.random.normal((1, 8, 256)).astype(mx.bfloat16)
    out = LoRALinear.__call__(lora, x)
    ref = LoRALinear.__call__._unsloth_original(lora, x)
    assert mx.array_equal(out, ref).item()
