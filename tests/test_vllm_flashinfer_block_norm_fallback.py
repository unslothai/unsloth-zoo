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

"""While FlashInfer is blocked, vLLM's NVIDIA Qwen3.5 norm still needs `from flashinfer.norm import
gemma_fused_add_rmsnorm, gemma_rmsnorm` (no fallback in vLLM 0.34). The block must serve those two in PyTorch,
keep the package itself hidden from find_spec, and drop the stand-in on unblock."""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import sys
import types

import pytest
import torch

import unsloth_zoo.vllm_utils as vllm_utils


@pytest.fixture(autouse = True)
def _isolate(monkeypatch):
    for name in [n for n in sys.modules if n == "flashinfer" or n.startswith("flashinfer.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(vllm_utils, "_UNSLOTH_BLOCKED_FLASHINFER_MODULES", {})
    yield
    vllm_utils._unblock_flashinfer_import()


def _reference(x, weight, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim = True) + eps) * (1.0 + weight.float())).to(x.dtype)


def test_gemma_norm_imports_and_matches_under_the_block():
    vllm_utils._block_flashinfer_import()
    assert importlib.util.find_spec("flashinfer") is None
    with pytest.raises(ImportError):
        importlib.import_module("flashinfer")
    with pytest.raises(ImportError):
        exec("from flashinfer.norm import rmsnorm_sigmoid_gate", {})

    scope = {}
    exec("from flashinfer.norm import gemma_fused_add_rmsnorm, gemma_rmsnorm", scope)
    gemma_rmsnorm, gemma_fused_add_rmsnorm = scope["gemma_rmsnorm"], scope["gemma_fused_add_rmsnorm"]

    torch.manual_seed(0)
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        x = torch.randn(5, 64).to(dtype)
        residual = torch.randn(5, 64).to(dtype)
        weight = (0.1 * torch.randn(64)).to(dtype)
        eps = 1e-6
        out = gemma_rmsnorm(x, weight, eps)
        assert out.dtype == dtype
        torch.testing.assert_close(out, _reference(x, weight, eps))

        total = x.float() + residual.float()
        x_in, r_in = x.clone(), residual.clone()
        assert gemma_fused_add_rmsnorm(x_in, r_in, weight, eps) is None  # in place, like FlashInfer
        torch.testing.assert_close(r_in, total.to(dtype))
        torch.testing.assert_close(x_in, _reference(total, weight, eps).to(dtype))


def test_unblock_drops_the_stand_in_and_restores_flashinfer(monkeypatch):
    root = types.ModuleType("flashinfer")
    root.__spec__ = importlib.machinery.ModuleSpec("flashinfer", loader = None)
    root.__path__ = []
    norm = types.ModuleType("flashinfer.norm")
    monkeypatch.setitem(sys.modules, "flashinfer", root)
    monkeypatch.setitem(sys.modules, "flashinfer.norm", norm)

    vllm_utils._block_flashinfer_import()
    vllm_utils._block_flashinfer_import()  # a second block must not record the stand-in as the original
    assert sys.modules["flashinfer.norm"] is not norm
    vllm_utils._unblock_flashinfer_import()
    assert sys.modules["flashinfer"] is root
    assert sys.modules["flashinfer.norm"] is norm


def test_unblock_leaves_no_stand_in_when_flashinfer_was_never_imported():
    vllm_utils._block_flashinfer_import()
    assert "flashinfer.norm" in sys.modules
    vllm_utils._unblock_flashinfer_import()
    assert "flashinfer" not in sys.modules
    assert "flashinfer.norm" not in sys.modules


def test_vllm_qwen3_5_norm_runs_under_the_block():
    """The real vLLM class, where installed (vLLM >= 0.34 NVIDIA Qwen3.5 model code)."""
    try:
        model = importlib.import_module("vllm.models.qwen3_5.nvidia.model")
    except Exception as error:
        pytest.skip(f"vLLM's NVIDIA Qwen3.5 model is not importable here: {error!r}")
    vllm_utils._block_flashinfer_import()
    norm = model.Qwen3_5RMSNorm(32, eps = 1e-6)
    with torch.no_grad():
        norm.weight.normal_(0, 0.1)
        x, residual = torch.randn(3, 32), torch.randn(3, 32)
        torch.testing.assert_close(norm(x.clone()), _reference(x, norm.weight, 1e-6))
        out, new_residual = norm(x.clone(), residual.clone())
        torch.testing.assert_close(new_residual, x + residual)
        torch.testing.assert_close(out, _reference(x + residual, norm.weight, 1e-6))


def test_the_stand_in_answers_find_spec():
    vllm_utils._block_flashinfer_import()
    assert importlib.util.find_spec("flashinfer.norm") is not None
    assert importlib.util.find_spec("flashinfer") is None
