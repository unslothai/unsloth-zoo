# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Packed NVFP4 copy_ must refuse another global scale mode or shape."""

import pytest
import torch

from unsloth_zoo.packed_experts import Nvfp4ExpertParam, quantize_experts_nvfp4


def _stack(seed, mode = "divide", parts = 1):
    torch.manual_seed(seed)
    q = quantize_experts_nvfp4(torch.randn(2, 32, 32) * 0.1, torch.bfloat16)
    glob = q.packed_global.reshape(2, -1)[:, :1]
    if mode == "multiply":
        glob = 1.0 / glob
    return Nvfp4ExpertParam(
        q.data.clone(), packed_scales = q.packed_scales.clone(), packed_global = glob.repeat(1, parts).contiguous(),
        packed_global_mode = mode,
    )


def test_same_convention_copy_updates_a_detached_snapshot():
    param = _stack(0)
    snapshot = param.detach()
    src = _stack(1)
    param.copy_(src)
    assert torch.equal(param.dequantize(), src.dequantize())
    assert torch.equal(snapshot.dequantize(), src.dequantize())


@pytest.mark.parametrize("change", ["mode", "global_shape"])
def test_other_global_convention_or_shape_is_refused(change):
    param = _stack(0)
    snapshot = param.detach()
    src = _stack(1, mode = "multiply") if change == "mode" else _stack(1, parts = 2)
    before = snapshot.dequantize().clone()
    with pytest.raises(RuntimeError, match = "different layouts"):
        param.copy_(src)
    assert torch.equal(param.dequantize(), before) and torch.equal(snapshot.dequantize(), before)
