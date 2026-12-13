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

"""read_into, used when a disk layer is promoted into host RAM or card memory: bounded aligned reads, same bytes."""

import threading

import pytest
import torch

from unsloth_zoo import block_swap_disk as disk


class _Store:
    """Spill-file stand-in: aligned windows only, records every read."""

    def __init__(self, data, fail_at = None):
        self.data, self.reads, self.fail_at = data, [], fail_at
        self.lock = threading.Lock()

    def read(self, offset, dst):
        assert offset % disk.ALIGN == 0 and dst.numel() % disk.ALIGN == 0
        assert dst.data_ptr() % disk.ALIGN == 0
        with self.lock:
            if self.fail_at is not None and len(self.reads) == self.fail_at:
                raise OSError("short read")
            self.reads.append((offset, dst.numel()))
        n = max(0, min(dst.numel(), self.data.numel() - offset))
        dst[:n].copy_(self.data[offset:offset + n])
        dst[n:].zero_()


def _data(n):
    return torch.randint(0, 256, (n,), dtype = torch.uint8, generator = torch.Generator().manual_seed(0))


@pytest.mark.parametrize("offset", [0, 1, 4095, 4096 + 7, 3 * 4096])
@pytest.mark.parametrize("nbytes", [3_149_824, 1 << 20, 100, 4096])
def test_read_into_bounded_and_bitwise(monkeypatch, offset, nbytes):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_CHUNK_MB", "1")
    data = _data(offset + nbytes + 3 * 4096)
    store = _Store(data)
    dst = torch.full((nbytes + 5,), 7, dtype = torch.uint8)
    disk.read_into(store, offset, nbytes, dst)
    assert torch.equal(dst[:nbytes], data[offset:offset + nbytes])
    assert torch.all(dst[nbytes:] == 7)
    # Every staged window is at most one chunk, not the whole region.
    assert max(n for _, n in store.reads) <= 1 << 20
    # Windows (read concurrently) cover the region once, without rereading it.
    reads = sorted(store.reads)
    lo = offset - offset % disk.ALIGN
    assert reads[0][0] == lo
    for (a, n), (b, _) in zip(reads, reads[1:]):
        assert b == a + n
    assert sum(n for _, n in store.reads) == disk._round_up(offset + nbytes) - lo


def test_read_into_failed_read_raises(monkeypatch):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_CHUNK_MB", "1")
    store = _Store(_data(5 << 20), fail_at = 2)
    with pytest.raises(OSError):
        disk.read_into(store, 0, 4 << 20, torch.empty(4 << 20, dtype = torch.uint8))


def test_read_into_inference_mode_destination(monkeypatch):
    # An arena installed under inference_mode is an inference tensor: the copies run in the caller's mode.
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_CHUNK_MB", "1")
    data = _data(3 << 20)
    with torch.inference_mode():
        dst = torch.empty(3 << 20, dtype = torch.uint8)
        disk.read_into(_Store(data), 0, 3 << 20, dst)
    assert torch.equal(dst, data)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a CUDA GPU")
def test_read_into_card_destination(monkeypatch):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_CHUNK_MB", "1")
    data = _data((3 << 20) + 4096)
    dst = torch.empty(3 << 20, dtype = torch.uint8, device = "cuda")
    disk.read_into(_Store(data), 777, 3 << 20, dst)
    assert torch.equal(dst.cpu(), data[777:777 + (3 << 20)])
