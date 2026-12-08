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

"""The grouped_mm training probe checks the kernel against references computed on the probed device in float32,
never a float64 host matmul: the host BLAS of AMD's ROCm torch wheels raises SIGILL on CPUs without AVX2, which
killed every MoE-patched load there. A wrong kernel is still refused. CPU only."""

import pytest
import torch

from unsloth_zoo.temporary_patches import moe_utils as mu

CPU = torch.device("cpu")


def _reference_grouped_mm(x, w, offs = None):
    ends = offs.tolist()
    rows = [x[s:e] @ w[g] for g, (s, e) in enumerate(zip([0] + ends[:-1], ends))]
    return torch.cat(rows) if rows else x.new_empty((0, w.shape[-1]))


@pytest.fixture
def matmuls(monkeypatch):
    seen = []
    original = torch.Tensor.__matmul__

    def matmul(a, b):
        seen.append((a.dtype, b.dtype, a.device.type))
        return original(a, b)

    monkeypatch.setattr(torch.Tensor, "__matmul__", matmul)
    monkeypatch.delenv("UNSLOTH_MOE_GROUPED_MM_PROBE", raising = False)
    return seen


def test_probe_reference_is_float32_on_the_probed_device(monkeypatch, matmuls):
    monkeypatch.setattr(torch, "_grouped_mm", _reference_grouped_mm, raising = False)
    assert mu._grouped_mm_trains_on(CPU) is None
    assert matmuls, "the probe compared against no reference"
    assert all(torch.float64 not in (a, b) for a, b, _ in matmuls), matmuls
    assert all(dev == CPU.type for _, _, dev in matmuls), matmuls


def test_probe_still_refuses_a_wrong_kernel(monkeypatch, matmuls):
    def off_by_one(x, w, offs = None):
        return _reference_grouped_mm(x, w, offs) + 1

    monkeypatch.setattr(torch, "_grouped_mm", off_by_one, raising = False)
    why = mu._grouped_mm_trains_on(CPU)
    assert why is not None and "forward differs" in why


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a CUDA or ROCm GPU")
def test_probe_on_a_gpu_compares_on_that_gpu(matmuls):
    dev = torch.device("cuda", torch.cuda.current_device())
    if not mu._TORCH_GROUPED_MM_AVAILABLE or not mu._grouped_mm_survives_out_of_process(dev):
        pytest.skip("torch._grouped_mm does not run on this GPU")
    why = mu._grouped_mm_trains_on(dev)
    if not matmuls:
        pytest.skip(f"the kernel failed before any reference was computed: {why}")
    assert all(torch.float64 not in (a, b) for a, b, _ in matmuls), matmuls
    assert all(d == "cuda" for _, _, d in matmuls), matmuls
    assert why is None, why
