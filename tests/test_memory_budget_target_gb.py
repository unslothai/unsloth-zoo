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
        assert tiled_mlp._default_target_gb() == 4.0  # half of 8 GB free


def test_target_gb_xpu_uses_free_memory_not_constant():
    # Regression: on a small XPU the budget must track free memory, not a fixed 4 GB that could exceed what is left and OOM the tiler.
    fake_cuda = mock.MagicMock()
    fake_cuda.is_available.return_value = False
    fake_xpu = mock.MagicMock()
    fake_xpu.is_available.return_value = True
    fake_xpu.mem_get_info.return_value = (2 * 1024 ** 3, 4 * 1024 ** 3)
    with mock.patch.object(tiled_mlp, "DEVICE_TYPE", "xpu"), \
         mock.patch.object(torch, "cuda", fake_cuda), \
         mock.patch.object(torch, "xpu", fake_xpu, create=True):
        assert tiled_mlp._default_target_gb() == 1.0  # half of 2 GB free, not 4.0


def test_target_gb_xpu_unsupported_uses_bounded_default_not_host():
    # Intel GPUs that raise on mem_get_info get a bounded default; host RAM would OOM the XPU.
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
        assert tiled_mlp._default_target_gb() == 4.0  # bounded default, not host RAM
        host_ram.assert_not_called()  # host RAM must not drive an accelerator budget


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
    # The runner's own cgroup memory limit would cap the fake reading, so this test pins it off.
    with mock.patch.object(tiled_mlp, "DEVICE_TYPE", "cpu"), \
         mock.patch.object(torch, "cuda", fake_cuda), \
         mock.patch.object(tiled_mlp, "_cgroup_memory_bounds", return_value=(None, None)), \
         mock.patch.object(tiled_mlp, "_windows_commit_headroom", return_value=None), \
         mock.patch("psutil.virtual_memory", return_value=fake_vm):
        assert tiled_mlp._default_target_gb() == 5.0  # half of 10 GB host RAM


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
        del fake.get_per_process_memory_fraction  # torch without the getter
    with mock.patch.object(tiled_mlp, "DEVICE_TYPE", "cuda"), mock.patch.object(torch, "cuda", fake):
        assert tiled_mlp._default_target_gb() == 4.0


def test_target_gb_cuda_cap_never_raises_the_budget():
    gib = 1024 ** 3
    fake = _capped_cuda(2 * gib, 22 * gib, 1 * gib, 0.9)
    with mock.patch.object(tiled_mlp, "DEVICE_TYPE", "cuda"), mock.patch.object(torch, "cuda", fake):
        assert tiled_mlp._default_target_gb() == 1.0
