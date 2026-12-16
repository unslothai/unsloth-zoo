# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Pre-quantized MXFP4 loads dequantize below sm_80, where the native matmul_ogs kernels cannot compile, and for training
without packed experts, where transformers' native experts have no backward; CPU only."""

import types

import pytest
import torch

from unsloth_zoo.temporary_patches import mxfp4 as mx


@pytest.fixture(autouse = True)
def _inference_env(monkeypatch):
    monkeypatch.delenv("UNSLOTH_ENABLE_FULL_FINETUNING", raising = False)
    monkeypatch.delenv("UNSLOTH_MXFP4_KEEP_PACKED", raising = False)
    monkeypatch.setattr(mx, "_native_mxfp4_experts_lack_backward", lambda: True)


def _gpu(monkeypatch, capability, hip = None, available = True):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)
    monkeypatch.setattr(torch.version, "hip", hip)


def _quantizer(dequantize = False, pre_quantized = True):
    return types.SimpleNamespace(
        quantization_config = types.SimpleNamespace(dequantize = dequantize),
        pre_quantized = pre_quantized,
    )


@pytest.mark.parametrize("capability, expected", [
    ((7, 5), True),   # T4
    ((7, 0), True),   # V100
    ((8, 0), False),  # A100 runs the native kernels
    ((8, 6), False),  # A10 / RTX 30xx
    ((8, 9), False),  # L4 / RTX 40xx
    ((9, 0), False),  # H100
    ((10, 0), False), # B200
    ((12, 0), False), # RTX 50xx
])
def test_capability_boundary(monkeypatch, capability, expected):
    _gpu(monkeypatch, capability)
    quantizer = _quantizer()
    mx._dequantize_unusable_native_mxfp4(quantizer)
    assert quantizer.quantization_config.dequantize is expected


@pytest.mark.parametrize("kwargs", [
    dict(capability = (7, 5), hip = "6.4"),            # ROCm reports its own arch numbers
    dict(capability = (7, 5), available = False),      # CPU / XPU loads are transformers' call
])
def test_non_nvidia_untouched(monkeypatch, kwargs):
    _gpu(monkeypatch, **kwargs)
    quantizer = _quantizer()
    mx._dequantize_unusable_native_mxfp4(quantizer)
    assert quantizer.quantization_config.dequantize is False


def test_quantize_on_the_fly_untouched(monkeypatch):
    # dequantize = True on a 16 bit checkpoint would skip quantizing it altogether.
    _gpu(monkeypatch, (7, 5))
    quantizer = _quantizer(pre_quantized = False)
    mx._dequantize_unusable_native_mxfp4(quantizer)
    assert quantizer.quantization_config.dequantize is False


def test_validate_environment_dequantizes_on_t4(monkeypatch):
    quantizer_mxfp4 = pytest.importorskip("transformers.quantizers.quantizer_mxfp4")
    from transformers import Mxfp4Config

    mx.patch_mxfp4_offload_guard()
    validate = quantizer_mxfp4.Mxfp4HfQuantizer.validate_environment
    assert getattr(validate, "_unsloth_mxfp4_patched", False)
    _gpu(monkeypatch, (7, 5))
    quantizer = quantizer_mxfp4.Mxfp4HfQuantizer(Mxfp4Config())
    quantizer.pre_quantized = True
    assert quantizer.quantization_config.dequantize is False
    # transformers itself returns right away once dequantize is set, so no CUDA call is reached.
    validate(quantizer)
    assert quantizer.quantization_config.dequantize is True


@pytest.mark.parametrize("env, lacks_backward, expected", [
    ({"UNSLOTH_ENABLE_FULL_FINETUNING": "1"}, True, True),
    ({"UNSLOTH_MXFP4_KEEP_PACKED": "0"}, True, True),
    ({"UNSLOTH_ENABLE_FULL_FINETUNING": "1"}, False, False),  # Unsloth's differentiable native experts
    ({}, True, False),                                          # inference / packed LoRA keep native on sm_80+
    ({"UNSLOTH_MXFP4_KEEP_PACKED": "1"}, True, False),
])
def test_training_gate_sm80_plus(monkeypatch, env, lacks_backward, expected):
    _gpu(monkeypatch, (9, 0))
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(mx, "_native_mxfp4_experts_lack_backward", lambda: lacks_backward)
    quantizer = _quantizer()
    mx._dequantize_unusable_native_mxfp4(quantizer)
    assert quantizer.quantization_config.dequantize is expected


def test_training_gate_skips_rocm(monkeypatch):
    _gpu(monkeypatch, (9, 4), hip = "6.4")
    monkeypatch.setenv("UNSLOTH_ENABLE_FULL_FINETUNING", "1")
    quantizer = _quantizer()
    mx._dequantize_unusable_native_mxfp4(quantizer)
    assert quantizer.quantization_config.dequantize is False


def test_lacks_backward_detects_transformers_class(monkeypatch):
    mxfp4_integration = pytest.importorskip("transformers.integrations.mxfp4")
    monkeypatch.undo()  # drop the autouse stub of the function under test
    upstream = type("Mxfp4GptOssExperts", (), {"__module__": "transformers.integrations.mxfp4"})
    unsloth = type("Mxfp4GptOssExperts", (), {"__module__": "unsloth_zoo.temporary_patches.gpt_oss"})
    monkeypatch.setattr(mxfp4_integration, "Mxfp4GptOssExperts", upstream, raising = False)
    assert mx._native_mxfp4_experts_lack_backward() is True
    monkeypatch.setattr(mxfp4_integration, "Mxfp4GptOssExperts", unsloth, raising = False)
    assert mx._native_mxfp4_experts_lack_backward() is False


def test_inference_mxfp4_mlp_falls_back_to_module_forward():
    # Newer transformers (5.22.2, 5.27.1) have no module level mlp_forward; the inference loop must call Mxfp4GptOssMLP itself.
    import inspect
    from unsloth_zoo.temporary_patches import gpt_oss
    source = inspect.getsource(gpt_oss)
    assert 'raise RuntimeError("Unsloth: MXFP4 forward is not found")' not in source
    assert "hidden_states, _ = decoder_layer.mlp(hidden_states)" in source
