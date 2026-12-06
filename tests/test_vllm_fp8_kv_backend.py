"""FP8 KV cache with FlashInfer unusable: the pinned vLLM backend must accept an FP8 KV cache on the device."""
import inspect
import sys
import types

import pytest
import torch

from unsloth_zoo import vllm_utils


def _fake_fa_backend(monkeypatch, takes_fp8):
    seen = []

    class FlashAttentionBackend:
        @classmethod
        def supports_kv_cache_dtype(cls, kv_cache_dtype):
            seen.append(kv_cache_dtype)
            return takes_fp8

    module = types.ModuleType("vllm.v1.attention.backends.flash_attn")
    module.FlashAttentionBackend = FlashAttentionBackend
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.flash_attn", module)
    return seen


def _fake_cuda(monkeypatch, capability):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)
    monkeypatch.setattr(torch.version, "hip", None, raising = False)


# FA's FP8 KV answer is what vLLM reports: FA3 on sm_90, FA4 on sm_100, never sm_89 or sm_12x.
@pytest.mark.parametrize("capability, fa_takes_fp8, expected", [
    ((7, 5), False, None),
    ((8, 0), False, None),
    ((8, 6), False, None),
    ((8, 9), False, "TRITON_ATTN"),
    ((9, 0), True, "FLASH_ATTN"),
    ((10, 0), True, "FLASH_ATTN"),
    ((10, 0), False, "TRITON_ATTN"),  # sm_100 without FA4
    ((12, 0), False, "TRITON_ATTN"),  # RTX 50xx / RTX PRO 6000: FA2 only
    ((12, 1), False, "TRITON_ATTN"),
])
def test_fp8_kv_backend_by_capability(monkeypatch, capability, fa_takes_fp8, expected):
    _fake_cuda(monkeypatch, capability)
    seen = _fake_fa_backend(monkeypatch, fa_takes_fp8)
    assert vllm_utils._fp8_kv_flashinfer_free_backend("fp8") == expected
    if expected is not None:
        assert seen == ["fp8"]


def test_fp8_kv_backend_probe_failure_picks_triton(monkeypatch):
    _fake_cuda(monkeypatch, (9, 0))
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.flash_attn", None)
    assert vllm_utils._fp8_kv_flashinfer_free_backend("fp8") == "TRITON_ATTN"


def test_fp8_kv_backend_off_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert vllm_utils._fp8_kv_flashinfer_free_backend("fp8") is None


def test_fp8_kv_branch_precedes_flash_attn_pin():
    src = inspect.getsource(vllm_utils.load_vllm)
    fp8 = src.index("_fp8_kv_flashinfer_free_backend(")
    pin = src.index('engine_args["attention_backend"] = "FLASH_ATTN"')
    assert fp8 < pin
