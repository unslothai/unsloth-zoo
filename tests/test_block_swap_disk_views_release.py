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

"""disk_views of an encoded disk block: the encoded read is released once decoded, before the per-weight copies, and
the weights read back are byte-identical (raw and encoded blocks, spill file and buffered file, aligned and unaligned
bases)."""

import importlib.util
import os
import sys
import weakref

import pytest
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, "unsloth_zoo", file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sys.modules.setdefault("unsloth_zoo.block_swap_disk", _load("unsloth_zoo.block_swap_disk", "block_swap_disk.py"))
sys.modules.setdefault("unsloth_zoo.block_swap_codec", _load("unsloth_zoo.block_swap_codec", "block_swap_codec.py"))
_bs = _load("block_swap_disk_views_release_under_test", "block_swap.py")
_disk = sys.modules["unsloth_zoo.block_swap_disk"]
_codec = sys.modules["unsloth_zoo.block_swap_codec"]

_SHAPES = [((256, 1024), torch.bfloat16), ((1024, 512), torch.bfloat16), ((333,), torch.float32)]


def _raw():
    torch.manual_seed(0)
    sig, parts, off = [], [], 0
    for shape, dt in _SHAPES:
        t = (torch.randn(shape) * 0.02).to(dt)
        off = -(-off // 16) * 16
        sig.append((shape, dt, "cpu", off))
        parts.append((off, t.reshape(-1).view(torch.uint8)))
        off += t.numel() * t.element_size()
    # The codec takes regions in 512-byte multiples, like the padded regions block swap stores.
    raw = torch.zeros(-(-off // 512) * 512, dtype = torch.uint8)
    for o, b in parts:
        raw[o:o + b.numel()] = b
    return raw, sig


def _block(store, base, raw, sig, c):
    b = _bs._Block.__new__(_bs._Block)
    b.sizes = {"cpu": raw.numel()}
    b.codec = {"cpu": c}
    b.params = [nn.Parameter(torch.empty(0), requires_grad = False) for _ in sig]
    b.sig = sig
    b.disk = {"base": base}
    b.disk_store = store
    return b


def _encode(raw):
    enc = _codec.encode_region(raw, device = "cpu")
    if enc is None:
        pytest.skip(reason = "encode_region declined this region (codec off via UNSLOTH_BLOCK_SWAP_CODEC, or no size saving)")
    parts, c = enc
    blob = torch.empty(c.nbytes, dtype = torch.uint8)
    _codec.write_parts(blob, parts)
    return blob, c


def _buffered(tmp_path, payload, offset):
    path = tmp_path / "blob.bin"
    with open(path, "wb") as f:
        f.truncate(_disk._round_up(offset + payload.numel()))
        f.seek(offset)
        f.write(memoryview(payload.numpy()))
    store = _disk.SpillFile.__new__(_disk.SpillFile)
    store.fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    store.direct = False
    return store


class _OwnersAtCopy(TorchDispatchMode):
    """Counts the disk reads still alive at each per-weight copy."""

    def __init__(self, owners):
        super().__init__()
        self.owners, self.live = owners, []

    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        if func in (torch.ops.aten.clone.default, torch.ops.aten._to_copy.default):
            self.live.append(sum(r() is not None for r in self.owners))
        return func(*args, **(kwargs or {}))


def _views(monkeypatch, b):
    owners = []
    read = _disk.read_bytes

    def traced(store, offset, nbytes):
        buf, owner = read(store, offset, nbytes)
        owners.append(weakref.ref(owner))
        return buf, owner

    monkeypatch.setattr(_disk, "read_bytes", traced)
    mode = _OwnersAtCopy(owners)
    with mode:
        out = b.disk_views("cpu")
    monkeypatch.setattr(_disk, "read_bytes", read)
    assert len(owners) == 1
    return out, mode.live


def _check(out, raw, sig):
    assert len(out) == len(sig)
    for t, (shape, dt, _, off) in zip(out, sig):
        n = torch.Size(shape).numel() * torch.empty(0, dtype = dt).element_size()
        assert t.dtype == dt and tuple(t.shape) == tuple(shape)
        assert torch.equal(t.reshape(-1).view(torch.uint8), raw[off:off + n])


@pytest.mark.parametrize("offset", [0, 4096, 8192 + 512])
def test_encoded_disk_views_release_the_encoded_read_before_the_copies(monkeypatch, tmp_path, offset):
    raw, sig = _raw()
    blob, c = _encode(raw)
    store = _buffered(tmp_path, blob, offset)
    try:
        out, live = _views(monkeypatch, _block(store, offset, raw, sig, c))
        _check(out, raw, sig)
        assert live and all(n == 0 for n in live), live
    finally:
        store.close()


@pytest.mark.parametrize("offset", [0, 48, 4096 + 16])
def test_raw_disk_views_unchanged(monkeypatch, tmp_path, offset):
    raw, sig = _raw()
    store = _buffered(tmp_path, raw, offset)
    try:
        out, live = _views(monkeypatch, _block(store, offset, raw, sig, None))
        _check(out, raw, sig)
        # Raw weights are copied straight out of the read, so it stays alive for them.
        assert live and all(n == 1 for n in live), live
    finally:
        store.close()


@pytest.mark.parametrize("encoded", [False, True])
def test_spill_file_disk_views_round_trip(monkeypatch, tmp_path, encoded):
    raw, sig = _raw()
    payload, c = _encode(raw) if encoded else (raw, None)
    store = _disk.SpillFile(payload.numel() + 4096, directory = str(tmp_path))
    try:
        base = store.write_region([(payload, 0)], payload.numel())
        out, live = _views(monkeypatch, _block(store, base, raw, sig, c))
        _check(out, raw, sig)
        assert live and all(n == (0 if encoded else 1) for n in live), live
    finally:
        store.close()
