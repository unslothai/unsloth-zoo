# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""Offloaded FP8 / FP4 experts: the next token's routed rows come with their own scales."""

import types

import pytest
import torch

from unsloth_zoo.temporary_patches import moe_fp8_grouped, moe_utils_fp8, moe_utils_sonic

if not hasattr(torch, "float8_e8m0fnu"):
    pytest.skip("needs FP8 scales", allow_module_level = True)


class _OnCard(torch.Tensor):
    device = torch.device("cuda", 0)


def _experts(weight, scale, **kw):
    module = types.SimpleNamespace(**kw)
    for name in ("gate_up_proj", "down_proj"):
        for suffix, value in (("", weight), ("_scale_inv", scale)):
            setattr(module, name + suffix, torch.Tensor._make_subclass(_OnCard, value.clone()))
    return module


def _fp8(module):
    view = moe_fp8_grouped._stack_view(module, "gate_up_proj", module.__dict__.setdefault("views", {}))
    return view, view.packed_scales


def _fp4(module):
    view = moe_utils_fp8._fp4_experts_as_mxfp4(module)[0]
    return view, torch.exp2(view.mxfp4_scales.float() - 127)


_CASES = {
    "fp8": (_fp8, torch.ones(4, 64, 64).to(torch.float8_e4m3fn), (4, 2, 2)),
    "fp4": (_fp4, torch.ones(4, 64, 32, dtype = torch.int8), (4, 64, 2)),
}


@pytest.mark.parametrize("dtype", [torch.float8_e8m0fnu, torch.bfloat16, torch.float32], ids = str)
@pytest.mark.parametrize("case", list(_CASES))
def test_routed_rows_come_with_their_own_scales(case, dtype):
    build, weight, grid = _CASES[case]
    module = _experts(weight, torch.full(grid, 0.5).to(dtype), block_size = (32, 32) if case == "fp8" else None)
    scale = module.gate_up_proj_scale_inv
    for name in ("gate_up_proj", "down_proj"):
        getattr(module, name)._unsloth_routed_rows_only = getattr(module, name + "_scale_inv")._unsloth_routed_rows_only = True
    assert (build(module)[1] == 0.5).all()
    # As the expert cache writes a row: same address, `_version` of the parameter unchanged.
    scale.data.view(torch.uint8).copy_(torch.full(grid, 4.0).to(dtype).view(torch.uint8))
    assert (build(module)[1] == 4.0).all()


@pytest.mark.parametrize("case", list(_CASES))
def test_experts_that_stay_on_the_card_convert_their_scales_once(case):
    build, weight, grid = _CASES[case]
    module = _experts(weight, torch.full(grid, 0.5, dtype = torch.bfloat16), block_size = (32, 32) if case == "fp8" else None)
    assert build(module)[0] is build(module)[0]


def test_no_interleaved_copy_of_offloaded_experts(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_SONIC_CACHE_GIB", "1")
    weight = torch.nn.Parameter(torch.arange(16.0).view(2, 2, 4), requires_grad = False)
    assert moe_utils_sonic._interleaved_gate_up(weight).tolist()[0][0] == [0.0, 2.0, 1.0, 3.0]
    weight._unsloth_routed_rows_only = True
    assert moe_utils_sonic._interleaved_gate_up(weight) is None
