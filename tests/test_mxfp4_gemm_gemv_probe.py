# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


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
        pytest.skip("Triton < 3.3: the version gate answers before the probe, so the GEMV check never runs")
    real, calls = mg._launch_gemv, []

    def gemv(x, blocks, scales, counts, out, launcher, addend = None):
        calls.append(x.shape[0])
        out = real(x, blocks, scales, counts, out, launcher, addend)
        return out.neg_() if corrupt else out

    monkeypatch.setattr(mg, "_launch_gemv", gemv)
    monkeypatch.setattr(mg, "_AVAILABLE", {})
    device = torch.device("cuda", torch.cuda.current_device())
    ok = mg.mxfp4_grouped_mm_available(device)
    assert calls, "the self-check never ran the decode GEMV"
    if corrupt:
        assert ok is False
