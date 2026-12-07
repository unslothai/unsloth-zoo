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

"""CPU-only: which devices may run the matmul_ogs MXFP4 self-check (ROCm only on measured archs)."""

import types

import pytest
import torch

import unsloth_zoo.triton_kernels_compat as tkc


def _fake_props(arch):
    return lambda device: types.SimpleNamespace(gcnArchName = arch)


@pytest.mark.parametrize("arch, expected", [
    ("gfx1151", True),
    ("gfx1151:xnack-", True),
    ("GFX1151", True),
    ("gfx942:sramecc+:xnack-", False),
    ("gfx1100", False),
    ("gfx90a", False),
    ("", False),
])
def test_rocm_gate_follows_measured_archs(monkeypatch, arch, expected):
    monkeypatch.setattr(torch.version, "hip", "7.13.0", raising = False)
    monkeypatch.setattr(torch.cuda, "get_device_properties", _fake_props(arch))
    assert tkc._matmul_ogs_device_supported(torch.device("cuda", 0)) is expected


def test_rocm_gate_unknown_arch_when_properties_fail(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.13.0", raising = False)
    def boom(device):
        raise RuntimeError("no device")
    monkeypatch.setattr(torch.cuda, "get_device_properties", boom)
    assert tkc._matmul_ogs_device_supported(torch.device("cuda", 0)) is False


def test_cuda_and_cpu_unchanged(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    assert tkc._matmul_ogs_device_supported(torch.device("cuda", 0)) is True
    assert tkc._matmul_ogs_device_supported(torch.device("cpu")) is False


def test_self_check_refuses_unmeasured_rocm_arch_without_launching(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.13.0", raising = False)
    monkeypatch.setattr(torch.cuda, "get_device_properties", _fake_props("gfx942"))
    monkeypatch.setattr(tkc, "get_triton_kernels", lambda: object())
    def no_launch(*a, **k):
        raise AssertionError("self-check must not build weights on an unmeasured arch")
    monkeypatch.setattr(tkc, "mxfp4_ogs_weight", no_launch)
    assert tkc._self_check(torch.device("cuda", 0)) is False


def test_self_check_reaches_the_probe_on_gfx1151(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.13.0", raising = False)
    monkeypatch.setattr(torch.cuda, "get_device_properties", _fake_props("gfx1151"))
    monkeypatch.setattr(tkc, "get_triton_kernels", lambda: object())
    reached = []
    def stop(tk):
        reached.append(tk)
        raise RuntimeError("probe reached")
    monkeypatch.setattr(tkc, "triton_kernels_backend_for", stop)
    with pytest.raises(RuntimeError, match = "probe reached"):
        tkc._self_check(torch.device("cuda", 0))
    assert len(reached) == 1
