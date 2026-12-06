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

"""Disk tier layers of a packed GGUF load read in place from the .gguf files instead of a spill copy (CPU)."""

import importlib.util
import os
import struct
import sys
import types

import pytest
import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_dspec = importlib.util.spec_from_file_location(
    "unsloth_zoo.block_swap_disk", os.path.join(_HERE, "unsloth_zoo", "block_swap_disk.py"))
_dmod = importlib.util.module_from_spec(_dspec)
_dspec.loader.exec_module(_dmod)
sys.modules.setdefault("unsloth_zoo.block_swap_disk", _dmod)
_spec = importlib.util.spec_from_file_location(
    "block_swap_disk_inplace_gguf_under_test", os.path.join(_HERE, "unsloth_zoo", "block_swap.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
_disk = _mod._disk()

_tier = pytest.mark.skipif(_disk.disk_tier_reason() is not None, reason = "no disk tier on this platform")

Q4_K, F32 = 12, 0
Q4_K_BLOCK = (256, 144)  # values, bytes


@pytest.fixture(autouse = True)
def _env(tmp_path, monkeypatch):
    spill = tmp_path / "spill"
    spill.mkdir()
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_DIR", str(spill))
    for k in ("UNSLOTH_OFFLOAD_DISK", "UNSLOTH_OFFLOAD_HOST_LIMIT", "UNSLOTH_OFFLOAD_DISK_INPLACE"):
        monkeypatch.delenv(k, raising = False)
    _disk._SPILL[:] = []
    yield
    _disk._SPILL[:] = []


def _string(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _write_gguf(path, tensors, align = 32):
    """A minimal GGUF v3 file: {name: (ggml_type, torch shape, uint8 bytes)}, data aligned to `align`."""
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1)
    head += _string("general.alignment") + struct.pack("<II", 4, align)
    off, infos, blobs = 0, b"", []
    for name, (ggml_type, shape, data) in tensors.items():
        dims = list(reversed(shape))
        infos += _string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", ggml_type, off)
        blob = data.numpy().tobytes()
        pad = -(off + len(blob)) % align
        blobs.append(blob + b"\0" * pad)
        off += len(blob) + pad
    head += infos
    head += b"\0" * (-len(head) % align)
    with open(path, "wb") as f:
        f.write(head + b"".join(blobs))


def _q4k(rows, cols, seed):
    g = torch.Generator().manual_seed(seed)
    row_bytes = cols // Q4_K_BLOCK[0] * Q4_K_BLOCK[1]
    return torch.randint(0, 256, (rows, row_bytes), dtype = torch.uint8, generator = g)


def _layers(n = 3, rows = 48, cols = 512):
    """Per layer the packed blocks a UnslothGGUFLinear keeps (uint8 (out, row_bytes)), plus an F32 norm."""
    return [{"q": _q4k(rows, cols, 10 * i), "o": _q4k(cols, rows * 16, 10 * i + 1),
             "norm": torch.rand(cols, generator = torch.Generator().manual_seed(10 * i + 2))} for i in range(n)]


def _tensors(layers, cols = 512, rows = 48):
    out = {}
    for i, layer in enumerate(layers):
        out[f"blk.{i}.attn_q.weight"] = (Q4_K, (rows, cols), layer["q"])
        out[f"blk.{i}.attn_output.weight"] = (Q4_K, (cols, rows * 16), layer["o"])
        out[f"blk.{i}.attn_norm.weight"] = (F32, (cols,), layer["norm"].view(torch.uint8))
    return out


class _Named(nn.Module):
    """A packed GGUF load: name_or_path plus the `_unsloth_gguf_load_args` record gguf_packed keeps."""

    def __init__(self, name, gguf_file):
        super().__init__()
        self.name_or_path = name
        self._unsloth_gguf_load_args = {"gguf_file": gguf_file, "gguf_packed": True}


def _params(layer):
    return [nn.Parameter(layer["q"].clone(), requires_grad = False),
            nn.Parameter(layer["o"].clone(), requires_grad = False)]


def _layout(params):
    out, off = [], 0
    for p in params:
        out.append(off)
        off += _disk._round_up(p.data.nbytes)
    return out, off


def _check_region(region, params, layout):
    for p, off in zip(params, layout):
        out = torch.full((p.data.nbytes,), 7, dtype = torch.uint8)
        region.read(off, out)
        assert torch.equal(out, p.data.reshape(-1)), off


@_tier
@pytest.mark.parametrize("mode", ["auto", "buffered"])
def test_packed_gguf_blocks_are_read_in_place_from_the_gguf(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_INPLACE", mode)
    layers = _layers()
    folder = tmp_path / "repo"
    folder.mkdir()
    _write_gguf(str(folder / "m-Q4_K_M.gguf"), _tensors(layers))
    index = _disk.checkpoint_index(_Named(str(folder), "m-Q4_K_M.gguf"))
    assert index is not None and len(index.files) == 1
    for layer in layers:
        params = _params(layer)
        layout, size = _layout(params)
        region = _disk.inplace_region(index, params, layout, size)
        assert isinstance(region, _disk.CheckpointRegion)
        assert region.ckpt_bytes == sum(p.data.nbytes for p in params)
        assert region.written == 0 and _disk.live_spill() is None
        _check_region(region, params, layout)
        # Unaligned windows over both weights, as the reader threads split a region.
        piece = torch.empty(5000, dtype = torch.uint8)
        region.read(layout[1] - 1234, piece)
        whole = torch.zeros(size, dtype = torch.uint8)
        region.read(0, whole)
        assert torch.equal(piece, whole[layout[1] - 1234:layout[1] - 1234 + 5000])


@_tier
def test_split_absolute_and_hub_cache_gguf_files_are_indexed(tmp_path, monkeypatch):
    layers = _layers(4)
    tensors = list(_tensors(layers).items())
    folder = tmp_path / "snap"
    folder.mkdir()
    names = [f"m-Q4_K_M-{i:05d}-of-00002.gguf" for i in (1, 2)]
    _write_gguf(str(folder / names[0]), dict(tensors[:6]))
    _write_gguf(str(folder / names[1]), dict(tensors[6:]))
    # The first shard named, every shard indexed: a local folder, an absolute path, and the Hub cache.
    hub = types.SimpleNamespace(try_to_load_from_cache = lambda repo, fname, revision = None:
                                str(folder / fname) if repo == "org/m-GGUF" and fname == names[0] else None)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    for model in (_Named(str(folder), names[0]), _Named("org/m-GGUF", str(folder / names[0])),
                  _Named("org/m-GGUF", names[0])):
        files = _disk._checkpoint_files(model)
        assert [os.path.basename(f) for f in files] == names, files
    index = _disk.checkpoint_index(_Named("org/m-GGUF", names[0]))
    assert index is not None and len(index.files) == 2
    for layer in (layers[0], layers[3]):
        params = _params(layer)
        layout, size = _layout(params)
        region = _disk.inplace_region(index, params, layout, size)
        assert region.ckpt_bytes == sum(p.data.nbytes for p in params) and region.written == 0
        _check_region(region, params, layout)
    # No record, a dense (dequantized) GGUF load, or a record naming a missing file: no index (the safetensors
    # lookup finds nothing either).
    plain = _Named(str(folder), names[0])
    del plain._unsloth_gguf_load_args
    assert _disk.checkpoint_index(plain) is None
    dense = _Named(str(folder), names[0])
    dense._unsloth_gguf_load_args["gguf_packed"] = False
    assert _disk.checkpoint_index(dense) is None
    assert _disk.checkpoint_index(_Named(str(folder), "other.gguf")) is None


@_tier
def test_changed_blocks_fall_back_to_the_spill(tmp_path):
    layers = _layers(1)
    _write_gguf(str(tmp_path / "m.gguf"), _tensors(layers))
    index = _disk.checkpoint_index(_Named(str(tmp_path), "m.gguf"))
    params = _params(layers[0])
    params[1].data[3, 5] ^= 1  # not the file's bytes any more
    layout, size = _layout(params)
    region = _disk.inplace_region(index, params, layout, size)
    # The unchanged weight from the file, the changed one written to the spill and read back from there.
    assert region.ckpt_bytes == params[0].data.nbytes and region.written == _disk._round_up(params[1].data.nbytes)
    _check_region(region, params, layout)
    params[0].data[0, 0] ^= 1
    assert _disk.inplace_region(index, params, layout, size) is None


class _FakeBlock:
    """What _Block.spill reads of a block (no CUDA streams needed): its raw weights in their slot layout."""

    def __init__(self, params):
        self.params = params
        self.layout, self.size = _layout(params)
        self.refs = None

    def nbytes(self):
        return self.size

    def disk_compressible(self):
        return False

    def set_disk(self, refs):
        self.refs = refs


@_tier
@pytest.mark.parametrize("why", ["no_room", "inplace_env"])
def test_block_spill_reads_gguf_blocks_in_place_when_the_spill_has_no_room(tmp_path, monkeypatch, why):
    layers = _layers(2)
    _write_gguf(str(tmp_path / "m.gguf"), _tensors(layers))
    index = _disk.checkpoint_index(_Named(str(tmp_path), "m.gguf"))
    assert index is not None
    # Room on disk and no opt-in: the usual spill copy, as for a safetensors checkpoint.
    block = _FakeBlock(_params(layers[0]))
    _mod._Block.spill(block, index = index)
    assert isinstance(block.refs[0].store, _disk.SpillFile) and _disk.live_spill().written >= block.size
    _disk._SPILL[:] = []
    if why == "no_room":
        def no_room(nbytes):
            raise ValueError("Unsloth: offload_layers needs more disk (test)")
        monkeypatch.setattr(_disk, "_shared_spill", no_room)
    else:
        monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_INPLACE", "1")
    for layer in layers:
        block = _FakeBlock(_params(layer))
        _mod._Block.spill(block, index = index)
        store = block.refs[0].store
        assert isinstance(store, _disk.CheckpointRegion), type(store)
        assert store.ckpt_bytes == sum(p.data.nbytes for p in block.params) and store.written == 0
        for r, p in zip(block.refs, block.params):
            buf, owner = _disk.read_bytes(r.store, r.offset, r.nbytes)
            assert torch.equal(buf, p.data.reshape(-1))
    # No layer byte was written: no spill file exists.
    assert _disk.live_spill() is None


@_tier
def test_unbuffered_reads_at_gguf_offsets_are_byte_exact(tmp_path, monkeypatch):
    # GGUF data is only 32-byte aligned: every read goes through the aligned bounce buffer (O_DIRECT, or
    # FILE_FLAG_NO_BUFFERING on Windows), across bounce refills.
    monkeypatch.setattr(_disk, "_BOUNCE_BYTES", 8192)
    monkeypatch.setattr(_disk, "_BOUNCE", __import__("threading").local())
    layers = _layers(2)
    tensors = _tensors(layers)
    _write_gguf(str(tmp_path / "m.gguf"), tensors)
    index = _disk.CheckpointIndex([str(tmp_path / "m.gguf")])
    f = index.files[0]
    datas = [d.reshape(-1) for _, _, d in tensors.values()]
    assert [n for _, _, n in index.entries] == [d.numel() for d in datas]
    for (_, off, n), d in zip(index.entries, datas):
        assert off % 32 == 0
        out = torch.empty(n, dtype = torch.uint8)
        f.read_into(off, out, drop = True)
        assert torch.equal(out, d)
