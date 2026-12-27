# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from unittest import mock

import pytest
import torch

from unsloth_zoo import memory_budget as tiled_mlp


def _fake_cuda(free_bytes):
    fake = mock.MagicMock()
    fake.is_available.return_value = True
    fake.mem_get_info.return_value = (free_bytes, free_bytes * 2)
    fake.memory_reserved.return_value = 0
    fake.memory_allocated.return_value = 0
    return fake


def test_target_gb_cuda_uses_free_memory():
    with mock.patch.object(tiled_mlp, "DEVICE_TYPE", "cuda"), \
         mock.patch.object(torch, "cuda", _fake_cuda(8 * 1024 ** 3)):
        assert tiled_mlp._default_target_gb() == 4.0


def test_target_gb_xpu_uses_free_memory_not_constant():
    fake_cuda = mock.MagicMock()
    fake_cuda.is_available.return_value = False
    fake_xpu = mock.MagicMock()
    fake_xpu.is_available.return_value = True
    fake_xpu.mem_get_info.return_value = (2 * 1024 ** 3, 4 * 1024 ** 3)
    with mock.patch.object(tiled_mlp, "DEVICE_TYPE", "xpu"), \
         mock.patch.object(torch, "cuda", fake_cuda), \
         mock.patch.object(torch, "xpu", fake_xpu, create=True):
        assert tiled_mlp._default_target_gb() == 1.0


def test_target_gb_xpu_unsupported_uses_bounded_default_not_host():
    # Using host RAM as the budget would OOM an XPU that cannot report free memory.
    fake_cuda = mock.MagicMock()
    fake_cuda.is_available.return_value = False
    fake_xpu = mock.MagicMock()
    fake_xpu.is_available.return_value = True
    fake_xpu.mem_get_info.side_effect = RuntimeError(
        "The device doesn't support querying the available free memory."
    )
    with mock.patch.object(tiled_mlp, "DEVICE_TYPE", "xpu"), \
         mock.patch.object(torch, "cuda", fake_cuda), \
         mock.patch.object(torch, "xpu", fake_xpu, create=True), \
         mock.patch("psutil.virtual_memory") as host_ram:
        assert tiled_mlp._default_target_gb() == 4.0
        host_ram.assert_not_called()


@pytest.mark.parametrize("free, expected", [(2 * 1024 ** 3, 1.0), (None, 4.0)])
def test_target_gb_npu_uses_npu_memory_not_host(free, expected):
    fake_cuda = mock.MagicMock()
    fake_cuda.is_available.return_value = False
    fake_npu = mock.MagicMock()
    if free is None:
        fake_npu.mem_get_info.side_effect = RuntimeError("no free-memory query")
    else:
        fake_npu.mem_get_info.return_value = (free, 4 * 1024 ** 3)
    with mock.patch.object(tiled_mlp, "DEVICE_TYPE", "npu"), \
         mock.patch.object(torch, "cuda", fake_cuda), \
         mock.patch.object(torch, "npu", fake_npu, create=True), \
         mock.patch("psutil.virtual_memory") as host_ram:
        assert tiled_mlp._default_target_gb() == expected
        host_ram.assert_not_called()


def test_target_gb_cpu_uses_host_memory():
    fake_cuda = mock.MagicMock()
    fake_cuda.is_available.return_value = False
    fake_vm = mock.MagicMock(available=10 * 1024 ** 3)
    # Pin off the runner's cgroup limit, which would cap the fake reading.
    with mock.patch.object(tiled_mlp, "DEVICE_TYPE", "cpu"), \
         mock.patch.object(torch, "cuda", fake_cuda), \
         mock.patch.object(tiled_mlp, "_cgroup_memory_bounds", return_value=(None, None)), \
         mock.patch.object(tiled_mlp, "_windows_commit_headroom", return_value=None), \
         mock.patch("psutil.virtual_memory", return_value=fake_vm):
        assert tiled_mlp._default_target_gb() == 5.0


def _capped_cuda(free_bytes, total_bytes, allocated_bytes, fraction):
    fake = _fake_cuda(free_bytes)
    fake.mem_get_info.return_value = (free_bytes, total_bytes)
    fake.memory_allocated.return_value = allocated_bytes
    fake.get_per_process_memory_fraction.return_value = fraction
    return fake


def test_target_gb_cuda_respects_per_process_fraction():
    gib = 1024 ** 3
    fake = _capped_cuda(int(11.7 * gib), 22 * gib, int(10.3 * gib), 12 / 22)
    with mock.patch.object(tiled_mlp, "DEVICE_TYPE", "cuda"), mock.patch.object(torch, "cuda", fake):
        assert tiled_mlp._default_target_gb() == pytest.approx(0.85, abs = 1e-6)
        assert tiled_mlp.cuda_usable_bytes() == pytest.approx(1.7 * gib, abs = 1)


@pytest.mark.parametrize("fraction", [1.0, None])
def test_target_gb_cuda_uncapped_reads_free_memory(fraction):
    gib = 1024 ** 3
    fake = _capped_cuda(8 * gib, 22 * gib, 10 * gib, fraction)
    if fraction is None:
        del fake.get_per_process_memory_fraction
    with mock.patch.object(tiled_mlp, "DEVICE_TYPE", "cuda"), mock.patch.object(torch, "cuda", fake):
        assert tiled_mlp._default_target_gb() == 4.0


def test_target_gb_cuda_cap_never_raises_the_budget():
    gib = 1024 ** 3
    fake = _capped_cuda(2 * gib, 22 * gib, 1 * gib, 0.9)
    with mock.patch.object(tiled_mlp, "DEVICE_TYPE", "cuda"), mock.patch.object(torch, "cuda", fake):
        assert tiled_mlp._default_target_gb() == 1.0
