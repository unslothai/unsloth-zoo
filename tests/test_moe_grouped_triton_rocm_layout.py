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

"""ROCm auto routing sends base-sized grouped GEMMs to Triton only on a K-major weight; a backward dX whose operand
is not K-major takes the loop; the LoRA fold declines a base stack that is not stored [E, N, K]. ROCm is simulated."""

import types

import pytest
import torch

from unsloth_zoo.temporary_patches import moe_lora_fold as LF
from unsloth_zoo.temporary_patches import moe_utils as MU

DEV = types.SimpleNamespace(type = "cuda", index = 0)


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for name in ("UNSLOTH_MOE_GROUPED_TRITON", "UNSLOTH_DISABLE_MOE_TRITON", "UNSLOTH_MOE_GROUPED_TRITON_MAX_ROWS"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(MU, "_GROUPED_MM_TRITON_STANDIN", False)


def _rocm(monkeypatch, on = True):
    monkeypatch.setattr(MU, "is_rocm_torch", lambda *a, **k: on)


def _k_major(E, K, N):
    return torch.empty(E, N, K).transpose(-2, -1)        # HF [E, out, in] stack seen as [E, K, N]


def _n_major(E, K, N):
    return torch.empty(E, K, N)


def test_needs_k_major_only_in_rocm_auto(monkeypatch):
    _rocm(monkeypatch, True)
    assert MU._triton_grouped_mm_needs_k_major(0)
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "auto")
    assert MU._triton_grouped_mm_needs_k_major(0)
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "1")
    assert not MU._triton_grouped_mm_needs_k_major(0)      # forcing keeps any layout
    monkeypatch.delenv("UNSLOTH_MOE_GROUPED_TRITON")
    monkeypatch.setattr(MU, "_GROUPED_MM_TRITON_STANDIN", True)
    assert not MU._triton_grouped_mm_needs_k_major(0)
    monkeypatch.setattr(MU, "_GROUPED_MM_TRITON_STANDIN", False)
    _rocm(monkeypatch, False)
    assert not MU._triton_grouped_mm_needs_k_major(0)      # NVIDIA unchanged


@pytest.mark.parametrize("E, K, N", [(512, 2560, 1280), (512, 1280, 2560), (128, 2048, 1536), (128, 768, 2048),
                                     (64, 2048, 2048), (64, 1024, 2048), (4, 40, 48)])
def test_rocm_layout_gate(monkeypatch, E, K, N):
    _rocm(monkeypatch, True)
    assert not MU._triton_grouped_mm_layout_declines(DEV, _k_major(E, K, N))
    assert MU._triton_grouped_mm_layout_declines(DEV, _n_major(E, K, N))
    # The backward dX operand of a K-major forward weight is N-major, and the other way round.
    assert MU._triton_grouped_mm_layout_declines(DEV, _k_major(E, K, N).transpose(-2, -1))
    assert not MU._triton_grouped_mm_layout_declines(DEV, _n_major(E, K, N).transpose(-2, -1))


@pytest.mark.parametrize("weight", [_n_major(64, 2048, 16), _n_major(64, 16, 2048), _k_major(8, 32, 2048)])
def test_lora_sized_gemms_not_gated(monkeypatch, weight):
    _rocm(monkeypatch, True)
    assert not MU._triton_grouped_mm_layout_declines(DEV, weight)


def test_no_gate_on_nvidia_or_forced(monkeypatch):
    _rocm(monkeypatch, False)
    assert not MU._triton_grouped_mm_layout_declines(DEV, _n_major(128, 2048, 1536))
    _rocm(monkeypatch, True)
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "1")
    assert not MU._triton_grouped_mm_layout_declines(DEV, _n_major(128, 2048, 1536))


def _ctx(x, w, offs):
    return types.SimpleNamespace(saved_tensors = (x, w, offs), needs_input_grad = (True, False, False),
                                 w_transposed = MU._is_transposed_stack(w))


@pytest.mark.parametrize("declines", [True, False])
def test_backward_dx_follows_layout_gate(monkeypatch, declines):
    E, K, N = 4, 40, 48
    counts = torch.tensor([3, 0, 5, 2])
    offs = torch.cumsum(counts, 0).to(torch.int32)
    w = _k_major(E, K, N).normal_()
    grad = torch.randn(int(counts.sum()), N)
    seen = []
    monkeypatch.setattr(MU, "_triton_grouped_mm_layout_declines", lambda device, weight: seen.append(weight.stride()) or declines)
    triton_calls = []

    def fake_triton(inputs, weight, offsets):
        triton_calls.append(weight.shape)
        return MU._grouped_mm_eager(inputs, weight, offsets)

    monkeypatch.setattr(MU, "_grouped_mm_triton_impl", fake_triton)
    with torch.no_grad():
        gx, gw, _ = MU._GroupedMMTriton.backward(_ctx(None, w, offs), grad)
    assert gw is None and gx.shape == (grad.shape[0], K)
    ref = torch.cat([grad[s:e] @ w[i].T for i, (s, e) in enumerate(zip([0, 3, 3, 8], [3, 3, 8, 10]))])
    torch.testing.assert_close(gx, ref)
    assert seen == [w.transpose(-2, -1).stride()]           # the gate saw dX's own operand
    assert len(triton_calls) == (0 if declines else 1)


@pytest.mark.parametrize("stored, K, N, ok", [
    ((64, 2048, 1024), 1024, 2048, True),                    # [E, out, in]: read K-major
    ((64, 1024, 2048), 1024, 2048, False),                   # [E, in, out]
    ((64, 2048, 2048), 2048, 2048, False),                   # square: the layout is ambiguous
])
def test_fold_base_layout(stored, K, N, ok):
    assert LF._base_is_k_major(torch.nn.Parameter(torch.empty(*stored), requires_grad = False), K, N) is ok


def test_fold_base_layout_packed():
    assert not LF._base_is_k_major(torch.empty(64 * 1024 * 2048 // 2, 1, dtype = torch.uint8), 1024, 2048)
