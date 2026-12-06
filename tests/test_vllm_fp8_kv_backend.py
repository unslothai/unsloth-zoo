"""FP8 KV cache with FlashInfer unusable: the pinned vLLM backend must accept an FP8 KV cache on the device."""
import pytest
import torch

from unsloth_zoo import vllm_utils


@pytest.mark.parametrize("capability, expected", [
    ((7, 5), None),           # FLASH_ATTN not selectable at all
    ((8, 0), None),           # A100: neither FA2 nor Triton reads FP8 KV
    ((8, 6), None),
    ((8, 9), "TRITON_ATTN"),  # L4 / RTX 40xx: FA2 refuses FP8 KV, Triton reads it natively
    ((9, 0), "FLASH_ATTN"),   # FA3
    ((10, 0), "FLASH_ATTN"),
    ((12, 0), "FLASH_ATTN"),
])
def test_fp8_kv_backend_by_capability(monkeypatch, capability, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    assert vllm_utils._fp8_kv_flashinfer_free_backend() == expected


def test_fp8_kv_backend_off_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert vllm_utils._fp8_kv_flashinfer_free_backend() is None


def test_fp8_kv_branch_precedes_flash_attn_pin():
    # The FP8 KV choice must be taken before the plain FLASH_ATTN pin in load_vllm.
    import inspect
    src = inspect.getsource(vllm_utils.load_vllm)
    fp8 = src.index("_fp8_kv_flashinfer_free_backend()")
    pin = src.index('engine_args["attention_backend"] = "FLASH_ATTN"')
    assert fp8 < pin
