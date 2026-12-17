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

import types

import pytest
import torch

from unsloth_zoo import saving_utils as su


def _make_packed_nvfp4_linear(out_features = 32, in_features = 64, mxfp4 = False, seed = 0):
    assert in_features % 16 == 0
    g = torch.Generator().manual_seed(seed)
    packed = torch.randint(
        0, 256, (out_features, in_features // 2), generator = g, dtype = torch.uint8
    )
    if mxfp4:
        # On-the-fly MXFP4 stores E8M0 powers of two as bf16 group scales with global_scale = 1.0.
        exps = torch.randint(-3, 3, (out_features, in_features // 16), generator = g)
        scale = torch.exp2(exps.to(torch.float32)).to(torch.bfloat16)
        global_scale = torch.ones((1,), dtype = torch.float32)
    else:
        scale = (
            torch.rand((out_features, in_features // 16), generator = g, dtype = torch.float32)
            * 0.5
            + 0.1
        ).to(torch.float8_e4m3fn)
        global_scale = torch.tensor([2.5], dtype = torch.float32)

    class _FakeNVFP4Linear(torch.nn.Linear):
        @property
        def weight(self):
            w = self.weight_packed
            w.quant_state = types.SimpleNamespace(
                scale = self.weight_scale,
                global_scale = self.weight_global_scale,
                shape = (self.out_features, self.in_features),
                dtype = self._unsloth_nvfp4_dtype,
            )
            return w

    mod = torch.nn.Linear(in_features, out_features, bias = False, dtype = torch.bfloat16)
    del mod._parameters["weight"]
    mod._parameters["weight_packed"] = torch.nn.Parameter(packed, requires_grad = False)
    mod._parameters["weight_scale"] = torch.nn.Parameter(scale, requires_grad = False)
    mod._parameters["weight_global_scale"] = torch.nn.Parameter(global_scale, requires_grad = False)
    mod.__class__ = _FakeNVFP4Linear
    mod._unsloth_nvfp4_dtype = torch.bfloat16
    return mod


def _reference_e2m1_dequant(mod):
    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype = torch.float32)
    p = mod.weight_packed
    rows, half = p.shape
    codes = torch.stack((p & 0x0F, p >> 4), dim = -1).reshape(rows, half * 2).long()
    vals = e2m1[codes & 7] * (1.0 - 2.0 * ((codes >> 3) & 1).float())
    gs = mod.weight_scale.float() / mod.weight_global_scale.float().reshape(-1)[0]
    return (vals.view(rows, -1, 16) * gs.unsqueeze(-1)).view(rows, half * 2).to(torch.bfloat16)


def test_packed_nvfp4_is_not_misclassified_as_packed_gguf():
    nvfp4_mod = _make_packed_nvfp4_linear()
    assert su._is_packed_nvfp4_linear(nvfp4_mod)
    assert not su._is_packed_gguf_linear(nvfp4_mod)
    assert su.check_if_quantized(nvfp4_mod)

    gguf_mod = torch.nn.Linear(64, 32, bias = False)
    del gguf_mod._parameters["weight"]
    gguf_mod._parameters["weight_packed"] = torch.nn.Parameter(
        torch.zeros((32, 36), dtype = torch.uint8), requires_grad = False
    )
    assert su._is_packed_gguf_linear(gguf_mod)
    assert not su._is_packed_nvfp4_linear(gguf_mod)


@pytest.mark.parametrize("mxfp4", [False, True])
def test_dequantize_and_merge_lora_use_dequant_base_on_packed_nvfp4(mxfp4, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", "nearest")
    mod = _make_packed_nvfp4_linear(out_features = 32, in_features = 64, mxfp4 = mxfp4, seed = 11)
    ref_dq = _reference_e2m1_dequant(mod)

    dq = su.dequantize_module_weight(mod)
    assert dq.shape == (32, 64) and dq.dtype == torch.bfloat16
    torch.testing.assert_close(dq, ref_dq, rtol = 0, atol = 0)

    # W16 differs deliberately from dequant(W4) (e.g. Falcon-H1 / UNSLOTH_QLORA_MERGE_BASE=dequant).
    w16 = torch.full((32, 64), 7.0, dtype = torch.bfloat16)
    lora_A = torch.randn(4, 64, dtype = torch.bfloat16) * 0.1
    lora_B = torch.randn(32, 4, dtype = torch.bfloat16) * 0.1
    alpha = 2.0
    stats = su.LoraStats(module = mod, lora_A = lora_A, lora_B = lora_B, alpha = alpha)

    merged_dequant = su._merge_lora(w16.clone(), stats, "model.layers.0.q_proj", use_dequant_base = True)
    expected = ref_dq.float() + alpha * (lora_B.float() @ lora_A.float())
    torch.testing.assert_close(merged_dequant, expected, rtol = 1e-5, atol = 1e-5)

    # Storage sizing counts logical (out * in * element_size), not packed (out * in // 2 * element_size).
    assert su.get_torch_storage_size_new(stats, element_size = 2) == 32 * 64 * 2
