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


"""GPU: the fused MXFP4 self-check also runs the decode GEMV (a separate kernel from the tile GEMM), so a GEMV that
returns wrong rows (Triton 3.3 does) turns the fused path off instead of passing the probe."""

import pytest
import torch

from unsloth_zoo import mxfp4_gemm as mg

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and mg._HAS_TRITON), reason = "needs CUDA and Triton",
)


def _gate_open():
    if mg._triton_too_old():
        return False
    return mg.is_rocm_torch(torch) or mg._triton_lowers_dot(torch.cuda.get_device_capability(), mg.triton.__version__)


@pytest.mark.parametrize("corrupt", [False, True])
def test_probe_runs_the_decode_gemv(monkeypatch, corrupt):
    if not _gate_open():
        pytest.skip("Triton too old for the fused MXFP4 kernels")
    real, calls = mg._launch_gemv, []

    def gemv(x, blocks, scales, counts, out, launcher):
        calls.append(x.shape[0])
        out = real(x, blocks, scales, counts, out, launcher)
        return out.neg_() if corrupt else out

    monkeypatch.setattr(mg, "_launch_gemv", gemv)
    monkeypatch.setattr(mg, "_AVAILABLE", {})
    device = torch.device("cuda", torch.cuda.current_device())
    ok = mg.mxfp4_grouped_mm_available(device)
    assert calls, "the self-check never ran the decode GEMV"
    if corrupt:
        assert ok is False
