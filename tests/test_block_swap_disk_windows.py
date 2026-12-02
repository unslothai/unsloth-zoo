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

"""Block swap disk tier on Windows: unbuffered overlapped I/O. Tests marked `_win` run only there."""

import importlib.util
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "block_swap_disk_windows_under_test", os.path.join(_HERE, "unsloth_zoo", "block_swap_disk.py"))
_disk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_disk)

_win = pytest.mark.skipif(sys.platform != "win32", reason = "Windows file I/O")


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    monkeypatch.delenv("UNSLOTH_OFFLOAD_DISK", raising = False)
    monkeypatch.delenv("UNSLOTH_OFFLOAD_DISK_INPLACE", raising = False)
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising = False)
    _disk._SPILL[:] = []
    yield
    _disk._SPILL[:] = []


def test_disk_tier_reason_allows_windows_with_kernel32(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(_disk, "_kernel32", lambda: object(), raising = False)
    assert _disk.disk_tier_reason() is None
    monkeypatch.setattr(_disk, "_kernel32", lambda: None, raising = False)
    assert "kernel32" in _disk.disk_tier_reason()
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK", "0")
    assert _disk.disk_tier_reason() == "UNSLOTH_OFFLOAD_DISK=0"


def test_disk_tier_reason_still_refuses_other_platforms(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert _disk.disk_tier_reason() is not None


def test_spill_dir_is_picked_without_statvfs(monkeypatch, tmp_path):
    # On POSIX shutil.disk_usage calls statvfs, so its reading is taken before statvfs is removed.
    import shutil
    real = shutil.disk_usage(str(tmp_path))
    monkeypatch.setattr(shutil, "disk_usage", lambda d: real)
    monkeypatch.delattr(os, "statvfs", raising = False)
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_DIR", str(tmp_path))
    assert _disk.pick_spill_dir(1 << 20) == str(tmp_path)
    assert _disk._has_room(str(tmp_path), 1 << 20)
    assert not _disk._has_room(str(tmp_path), 1 << 60)


def test_windows_candidates_skip_the_linux_scratch_mount(monkeypatch):
    monkeypatch.delenv("UNSLOTH_OFFLOAD_DISK_DIR", raising = False)
    monkeypatch.setattr(sys, "platform", "win32")
    assert "/mnt/local-scratch" not in _disk._candidate_dirs()


@pytest.mark.skipif(not hasattr(os, "preadv"), reason = "POSIX stand-in for the unbuffered handle")
@pytest.mark.parametrize("off, n", [(0, 100_003), (99_000, 1003)])
def test_unbuffered_read_to_end_of_file_keeps_the_unbuffered_handle(tmp_path, monkeypatch, off, n):
    # Windows refuses an unbuffered read at an unaligned offset: a retry from the tail past a partial last
    # sector used to hit that and drop the unbuffered handle for good.
    monkeypatch.setattr(_disk, "_BOUNCE_BYTES", 8192)
    monkeypatch.setattr(_disk, "_BOUNCE", threading.local())
    data = torch.randint(0, 255, (100_003,), dtype = torch.uint8, generator = torch.Generator().manual_seed(4))
    path = tmp_path / "shard.bin"
    path.write_bytes(data.numpy().tobytes())
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_INPLACE", "buffered")
    f = _disk._CkptFile(str(path))
    f.dfd = os.dup(f.fd)
    real = _disk._pread

    def strict(fd, mv, offset):
        if fd == f.dfd and offset % _disk.ALIGN:
            raise OSError(22, "unaligned unbuffered read")
        return real(fd, mv, offset)

    monkeypatch.setattr(_disk, "_pread", strict)
    out = torch.empty(n, dtype = torch.uint8)
    f.read_into(off, out, drop = True)
    assert torch.equal(out, data[off:off + n])
    assert f.dfd is not None
    f.close()

def test_windows_spill_falls_back_to_buffered_when_unbuffered_is_refused(monkeypatch, tmp_path):
    opened = []

    class _Fake:
        def __init__(self, path, write = False, direct = False, temporary = False):
            if direct:
                raise OSError(22, "unbuffered refused")
            opened.append((write, temporary))

        def close(self):
            pass

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(_disk, "_WinFile", _Fake)
    store = _disk.SpillFile(1 << 20, directory = str(tmp_path))
    assert not store.direct and opened == [(True, True)]
    store.close()


@_win
def test_disk_tier_is_available_on_windows():
    assert _disk.disk_tier_reason() is None


@_win
def test_spill_file_round_trips_an_odd_tail_and_is_deleted_on_close(tmp_path):
    store = _disk.SpillFile(1 << 22, directory = str(tmp_path))
    assert store.direct and isinstance(store.fd, _disk._WinFile)
    path = store.path
    assert os.path.exists(path)
    g = torch.Generator().manual_seed(0)
    a = torch.randn(1000, generator = g, dtype = torch.float32).to(torch.bfloat16)
    b = torch.randint(0, 255, (777,), dtype = torch.uint8, generator = g)
    c = torch.randint(0, 255, (100_003,), dtype = torch.uint8, generator = g)
    base0 = store.write_region([(a, 0), (b, 2048)], 2048 + b.nbytes)
    base1 = store.write_region([(c, 0)], c.nbytes)
    assert base0 % _disk.ALIGN == 0 and base1 % _disk.ALIGN == 0 and base1 > base0
    for t, off in ((a, base0), (b, base0 + 2048), (c, base1)):
        flat = t.reshape(-1).view(torch.uint8)
        view, owner = _disk.read_bytes(store, off, flat.numel())
        assert torch.equal(view, flat)
    view, owner = _disk.read_bytes(store, base1 + c.nbytes, _disk._round_up(c.nbytes) - c.nbytes)
    assert not view.any()
    d = torch.full((5000,), 7, dtype = torch.uint8)
    store.write_region([(d, 0)], d.nbytes, at = base1)
    view, owner = _disk.read_bytes(store, base1, 5000)
    assert torch.equal(view, d)
    store.close()
    assert store.fd is None
    assert not os.path.exists(path)


@_win
def test_unbuffered_handle_refuses_unaligned_reads(tmp_path):
    store = _disk.SpillFile(1 << 20, directory = str(tmp_path))
    store.write_region([(torch.arange(256, dtype = torch.uint8).repeat(64), 0)], 16384)
    owner, buf = _disk._aligned_empty(8192, pin = False)
    with pytest.raises(OSError):
        _disk._pread(store.fd, memoryview(buf.numpy())[:4096], 1)
    with pytest.raises(OSError):
        _disk._pread(store.fd, memoryview(buf.numpy())[:100], 0)
    assert _disk._pread(store.fd, memoryview(buf.numpy())[:4096], 4096) == 4096
    assert torch.equal(buf[:4096], torch.arange(256, dtype = torch.uint8).repeat(16))
    store.close()


@_win
def test_spill_reads_past_the_end_raise(tmp_path):
    store = _disk.SpillFile(1 << 20, directory = str(tmp_path))
    store.write_region([(torch.ones(4096, dtype = torch.uint8), 0)], 4096)
    owner, buf = _disk._aligned_empty(8192, pin = False)
    with pytest.raises(OSError, match = "short read"):
        store.read(0, buf)
    store.close()


@_win
def test_parallel_reads_from_one_handle_are_byte_exact(tmp_path):
    store = _disk.SpillFile(64 << 20, directory = str(tmp_path))
    src = torch.randint(0, 255, (16 << 20,), dtype = torch.uint8, generator = torch.Generator().manual_seed(1))
    base = store.write_region([(src, 0)], src.nbytes)
    owner, dst = _disk._aligned_empty(src.nbytes, pin = False)
    chunk = 1 << 20
    with ThreadPoolExecutor(max_workers = 4) as ex:
        list(ex.map(lambda k: store.read(base + k * chunk, dst[k * chunk:(k + 1) * chunk]),
                    range(src.nbytes // chunk)))
    assert torch.equal(dst, src)
    store.close()


@_win
@pytest.mark.parametrize("off, n", [(0, 100_003), (1, 4095), (4093, 20_000), (99_000, 1003)])
def test_checkpoint_file_reads_any_range_unbuffered_and_buffered(tmp_path, monkeypatch, off, n):
    monkeypatch.setattr(_disk, "_BOUNCE_BYTES", 8192)
    monkeypatch.setattr(_disk, "_BOUNCE", threading.local())
    data = torch.randint(0, 255, (100_003,), dtype = torch.uint8, generator = torch.Generator().manual_seed(2))
    path = tmp_path / "shard.bin"
    path.write_bytes(data.numpy().tobytes())
    f = _disk._CkptFile(str(path))
    assert f.size == 100_003 and isinstance(f.dfd, _disk._WinFile)
    for drop in (True, False):
        out = torch.empty(n, dtype = torch.uint8)
        f.read_into(off, out, drop = drop)
        assert torch.equal(out, data[off:off + n]), (off, n, drop)
    assert f.dfd is not None  # still set: no read fell back to buffered reads
    f.close()
    os.remove(path)


@_win
@pytest.mark.parametrize("off, n", [(9000, 3000), (0, 12_000), (4096, 8192)])
def test_checkpoint_read_past_the_end_of_a_truncated_file_raises(tmp_path, monkeypatch, off, n):
    monkeypatch.setattr(_disk, "_BOUNCE_BYTES", 16384)
    monkeypatch.setattr(_disk, "_BOUNCE", threading.local())
    path = tmp_path / "trunc.bin"
    path.write_bytes(bytes(range(256)) * 39 + bytes(16))
    f = _disk._CkptFile(str(path))
    _disk._bounce().fill_(0xAB)
    for drop in (True, False):
        with pytest.raises(OSError, match = "short read"):
            f.read_into(off, torch.zeros(n, dtype = torch.uint8), drop = drop)
    f.close()


@_win
def test_checkpoint_region_serves_safetensors_in_place(tmp_path):
    st = pytest.importorskip("safetensors.torch")
    g = torch.Generator().manual_seed(3)
    w = {"a": torch.randn(37, 129, generator = g), "b": torch.randn(1001, generator = g).to(torch.bfloat16)}
    path = str(tmp_path / "model.safetensors")
    st.save_file(w, path)
    index = _disk.CheckpointIndex([path])
    assert index.files
    params = [torch.nn.Parameter(w["a"].clone(), requires_grad = False),
              torch.nn.Parameter(w["b"].clone(), requires_grad = False)]
    layout = [0, _disk._round_up(w["a"].nbytes)]
    region_bytes = layout[1] + w["b"].nbytes
    region = _disk.inplace_region(index, params, layout, region_bytes)
    assert region is not None and region.ckpt_bytes == w["a"].nbytes + w["b"].nbytes
    for t, off in zip((w["a"], w["b"]), layout):
        flat = t.reshape(-1).view(torch.uint8)
        out = torch.empty(flat.numel(), dtype = torch.uint8)
        region.read(off, out)
        assert torch.equal(out, flat)
