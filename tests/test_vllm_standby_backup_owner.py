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

"""vLLM > 0.35 frees a sleeping allocation's host backup with cudaFreeHost. Standby must give it a backup vLLM
allocated: freeing torch's pinned memory that way leaves torch handing out an unmapped block (segfault)."""

import dataclasses
import sys
import types

import pytest
import torch


@pytest.fixture(scope = "module")
def vllm_utils():
    try:
        import unsloth_zoo.vllm_utils as m
    except Exception as e:  # no accelerator on this host
        pytest.skip(f"unsloth_zoo.vllm_utils unavailable: {e}")
    return m


@dataclasses.dataclass
class _Data:
    handle: tuple
    tag: str
    cpu_backup_tensor: object = None
    is_asleep: bool = False


class _Host:
    """Stand-in for cudaHostAlloc / cudaFreeHost: knows which blocks it allocated."""

    def __init__(self):
        self.owned, self.created, self.freed_foreign = {}, 0, 0

    def alloc(self, size):
        t = torch.zeros(size, dtype = torch.uint8)
        self.owned[t.data_ptr()] = t
        self.created += 1
        return t

    def free(self, ptr):
        if self.owned.pop(ptr, None) is None: self.freed_foreign += 1
        return 0


def _install(vllm_utils, monkeypatch, vllm):
    """vllm: "0.33" (no backup calls), "0.35" (own backups, host registered), "main" (own backups, cudaFreeHost)."""
    for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        monkeypatch.delenv(key, raising = False)
    host, copies = _Host(), []

    class _Generate:
        def generate(self, *args, **kwargs):
            return None

    class CuMemAllocator:
        default_tag = "default"
        _unmap_and_release = staticmethod(lambda handle: None)
        _create_and_map = staticmethod(lambda handle: None)

        def _python_free_callback(self, ptr):
            data = self.pointer_to_data.pop(ptr)
            if data.cpu_backup_tensor is not None:
                if vllm != "0.33": self._release_cpu_backup(data.cpu_backup_tensor)
                data.cpu_backup_tensor = None
            return data.handle

    libcudart = types.SimpleNamespace(cudaMemcpy = lambda dst, src, n: copies.append((dst, src, n)))
    if vllm == "0.35":
        CuMemAllocator._create_cpu_backup = staticmethod(host.alloc)
        CuMemAllocator._release_cpu_backup = staticmethod(lambda t: None)
    elif vllm == "main":
        libcudart.cudaFreeHost = host.free
        CuMemAllocator._create_cpu_backup = staticmethod(host.alloc)
        CuMemAllocator._release_cpu_backup = staticmethod(lambda t: libcudart.cudaFreeHost(t.data_ptr()))

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = type("LLM", (_Generate,), {})
    fake_vllm.AsyncLLMEngine = type("AsyncLLMEngine", (_Generate,), {})
    utils = types.ModuleType("vllm.utils")
    utils.is_pin_memory_available = lambda: False
    cumem = types.ModuleType("vllm.device_allocator.cumem")
    cumem.CuMemAllocator, cumem.AllocationData, cumem.libcudart = CuMemAllocator, _Data, libcudart
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.device_allocator", types.ModuleType("vllm.device_allocator"))
    monkeypatch.setitem(sys.modules, "vllm.utils", utils)
    monkeypatch.setitem(sys.modules, "vllm.device_allocator.cumem", cumem)
    monkeypatch.setattr(vllm_utils, "vllm", fake_vllm, raising = False)
    monkeypatch.setattr(vllm_utils, "vllm_version", "0.35.0", raising = False)
    monkeypatch.setattr(vllm_utils, "DEVICE_TYPE", "cuda")
    monkeypatch.setattr(vllm_utils, "_device_empty_cache", lambda: None)
    vllm_utils.patch_vllm_enable_sleep_mode()
    alloc = CuMemAllocator()
    alloc.pointer_to_data = {
        100: _Data((0, 64, 100, 1), "weights"),
        200: _Data((0, 32, 200, 2), "kv_cache"),
        300: _Data((0, 16, 300, 3), "runtime"),
    }
    return host, copies, alloc


TAGS = ("weights", "runtime", "cudagraph")


def test_free_while_asleep_never_frees_torch_memory(vllm_utils, monkeypatch):
    host, _, alloc = _install(vllm_utils, monkeypatch, "main")
    alloc.sleep(TAGS)
    for ptr in list(alloc.pointer_to_data): alloc._python_free_callback(ptr)
    assert host.freed_foreign == 0
    assert host.created == 1 and not host.owned  # the runtime backup went back to vLLM


def test_backup_is_reused_and_freed_once_awake(vllm_utils, monkeypatch):
    host, copies, alloc = _install(vllm_utils, monkeypatch, "main")
    for _ in range(3):
        alloc.sleep(TAGS)
        alloc.wake_up()
    backup = alloc.pointer_to_data[300].cpu_backup_tensor.data_ptr()
    assert copies == [(backup, 300, 16), (300, backup, 16)] * 3
    assert host.created == 1
    for ptr in list(alloc.pointer_to_data): alloc._python_free_callback(ptr)
    assert host.freed_foreign == 0 and not host.owned


def test_stale_backup_is_not_restored(vllm_utils, monkeypatch):
    host, copies, alloc = _install(vllm_utils, monkeypatch, "main")
    alloc.sleep(TAGS)
    alloc.wake_up()
    del copies[:]
    alloc.sleep(("weights",))  # runtime is discarded this time
    alloc.wake_up()
    assert copies == [] and not host.owned and host.freed_foreign == 0


@pytest.mark.parametrize("vllm", ["0.33", "0.35"])
def test_released_vllm_keeps_the_torch_backup(vllm_utils, monkeypatch, vllm):
    host, copies, alloc = _install(vllm_utils, monkeypatch, vllm)
    alloc.sleep(TAGS)
    assert host.created == 0
    assert isinstance(alloc.pointer_to_data[300].cpu_backup_tensor, torch.Tensor)
    alloc.wake_up()
    assert [c[2] for c in copies] == [16, 16]
    assert alloc.pointer_to_data[300].cpu_backup_tensor is None
