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


@pytest.mark.parametrize("capability, fa_takes_fp8, expected", [
    ((7, 5), False, None),
    ((8, 0), False, None),
    ((8, 6), False, None),
    ((8, 9), False, "TRITON_ATTN"),
    ((9, 0), True, "FLASH_ATTN"),
    ((10, 0), True, "FLASH_ATTN"),
    ((10, 0), False, "TRITON_ATTN"),
    ((12, 0), False, "TRITON_ATTN"),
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


def _pin_block():
    """The `if _UNSLOTH_FLASHINFER_UNUSABLE:` backend pin block of load_vllm, compiled on its own."""
    import ast
    import textwrap
    tree = ast.parse(textwrap.dedent(inspect.getsource(vllm_utils.load_vllm)))
    for node in ast.walk(tree):
        if (isinstance(node, ast.If) and isinstance(node.test, ast.Name)
                and node.test.id == "_UNSLOTH_FLASHINFER_UNUSABLE" and isinstance(node.body[0], ast.If)
                and "_config_uses_mla" in ast.unparse(node.body[0].test)):
            return compile(ast.Module(body = [node.body[0]], type_ignores = []), "<pin>", "exec")
    raise AssertionError("backend pin block not found in load_vllm")


@pytest.mark.parametrize("capability, fa_takes_fp8, expected", [
    ((8, 0), False, "FLASH_ATTN"),
    ((8, 6), False, "FLASH_ATTN"),
    ((8, 9), False, "TRITON_ATTN"),
    ((9, 0), True, "FLASH_ATTN"),
])
def test_fp8_kv_cache_always_gets_a_pin(monkeypatch, capability, fa_takes_fp8, expected):
    # No pin below sm_89 let a spawned worker pick FlashInfer and kept the import block after return_args.
    _fake_cuda(monkeypatch, capability)
    _fake_fa_backend(monkeypatch, fa_takes_fp8)
    engine_args = {"kv_cache_dtype": "fp8"}
    namespace = dict(vars(vllm_utils), engine_args = engine_args, config = None,
                     _config_uses_mla = lambda config: False)
    exec(_pin_block(), namespace)
    assert engine_args["attention_backend"] == expected


def test_fp8_kv_backend_reads_the_engine_card(monkeypatch):
    # Outside torchrun the engine runs on ordinal 0, whatever card is current.
    monkeypatch.setattr(vllm_utils, "_torchrun_launch_info", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None, raising = False)

    def capability(device = None):
        return (8, 9) if device is not None and torch.device(device).index == 0 else (8, 0)

    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    _fake_fa_backend(monkeypatch, False)
    assert vllm_utils._fp8_kv_flashinfer_free_backend("fp8") == "TRITON_ATTN"
