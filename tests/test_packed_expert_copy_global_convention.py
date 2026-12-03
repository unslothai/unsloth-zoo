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

"""copy_ into a packed NVFP4 stack refuses a source whose global scale convention (divide / multiply) or global
shape differs: a detached snapshot shares the stack's tensors but keeps its own mode, and a reshaped global is a new
tensor, so either copy left the snapshot decoding with stale scales. Same-convention copies still update it."""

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
    # nothing was half copied: the stack and its snapshot still decode alike
    assert torch.equal(param.dequantize(), before) and torch.equal(snapshot.dequantize(), before)
