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
Q4_K_BLOCK = (256, 144)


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
        # Unaligned read across a slot boundary, as reader threads split regions.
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
    plain = _Named(str(folder), names[0])
    del plain._unsloth_gguf_load_args
    assert _disk.checkpoint_index(plain) is None
    dense = _Named(str(folder), names[0])
    dense._unsloth_gguf_load_args["gguf_packed"] = False
    assert _disk.checkpoint_index(dense) is None
    assert _disk.checkpoint_index(_Named(str(folder), "other.gguf")) is None


@_tier
def test_the_loaded_gguf_source_is_indexed_when_the_hub_lookup_misses(tmp_path, monkeypatch):
    layers = _layers(4)
    tensors = list(_tensors(layers).items())
    folder = tmp_path / "custom_cache" / "snap"
    folder.mkdir(parents = True)
    names = [f"m-Q4_K_M-{i:05d}-of-00002.gguf" for i in (1, 2)]
    _write_gguf(str(folder / names[0]), dict(tensors[:6]))
    _write_gguf(str(folder / names[1]), dict(tensors[6:]))
    hub = types.SimpleNamespace(try_to_load_from_cache = lambda repo, fname, revision = None: None)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    model = _Named("org/m-GGUF", names[0])
    assert _disk.checkpoint_index(model) is None
    model._unsloth_gguf_source = str(folder / names[0])
    index = _disk.checkpoint_index(model)
    assert index is not None and [os.path.basename(f.path) for f in index.files] == names
    params = _params(layers[3])
    layout, size = _layout(params)
    region = _disk.inplace_region(index, params, layout, size)
    assert region.ckpt_bytes == sum(p.data.nbytes for p in params) and region.written == 0
    _check_region(region, params, layout)
    dense = _Named("org/m-GGUF", names[0])
    dense._unsloth_gguf_source = str(folder / names[0])
    dense._unsloth_gguf_load_args["gguf_packed"] = False
    assert _disk.checkpoint_index(dense) is None
    gone = _Named(str(folder), names[0])
    gone._unsloth_gguf_source = str(tmp_path / "gone.gguf")
    assert len(_disk.checkpoint_index(gone).files) == 2


def test_split_gguf_shards_are_found_whatever_the_suffix_case(tmp_path):
    names = [f"M-Q4_K_M-{i:05d}-of-00002.GGUF" for i in (1, 2)]
    for name in names:
        (tmp_path / name).write_bytes(b"GGUF")
    assert _disk._gguf_shards(str(tmp_path / names[0])) == [str(tmp_path / n) for n in names]


@_tier
def test_changed_blocks_fall_back_to_the_spill(tmp_path):
    layers = _layers(1)
    _write_gguf(str(tmp_path / "m.gguf"), _tensors(layers))
    index = _disk.checkpoint_index(_Named(str(tmp_path), "m.gguf"))
    params = _params(layers[0])
    params[1].data[3, 5] ^= 1
    layout, size = _layout(params)
    region = _disk.inplace_region(index, params, layout, size)
    assert region.ckpt_bytes == params[0].data.nbytes and region.written == _disk._round_up(params[1].data.nbytes)
    _check_region(region, params, layout)
    params[0].data[0, 0] ^= 1
    assert _disk.inplace_region(index, params, layout, size) is None


class _FakeBlock:
    """Stand-in for _Block in _Block.spill (raw weights, no CUDA streams)."""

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
@pytest.mark.parametrize("why", ["room", "no_room", "inplace_env"])
def test_block_spill_reads_gguf_blocks_in_place_first(tmp_path, monkeypatch, why):
    layers = _layers(2)
    _write_gguf(str(tmp_path / "m.gguf"), _tensors(layers))
    index = _disk.checkpoint_index(_Named(str(tmp_path), "m.gguf"))
    assert index is not None and index.gguf
    if why == "no_room":
        def no_room(nbytes):
            raise ValueError("Unsloth: offload_layers needs more disk (test)")
        monkeypatch.setattr(_disk, "_shared_spill", no_room)
    elif why == "inplace_env":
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
    # No duplicate of the packed blocks, even with room for one.
    assert _disk.live_spill() is None


@_tier
def test_gguf_blocks_spill_with_the_kill_switch_and_safetensors_keep_the_spill(tmp_path, monkeypatch):
    layers = _layers(1)
    _write_gguf(str(tmp_path / "m.gguf"), _tensors(layers))
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_INPLACE", "0")
    assert _disk.checkpoint_index(_Named(str(tmp_path), "m.gguf")) is None
    monkeypatch.delenv("UNSLOTH_OFFLOAD_DISK_INPLACE")
    index = _disk.checkpoint_index(_Named(str(tmp_path), "m.gguf"))
    # A safetensors index (not GGUF) still spills where the spill has room.
    index.gguf = False
    block = _FakeBlock(_params(layers[0]))
    _mod._Block.spill(block, index = index)
    assert isinstance(block.refs[0].store, _disk.SpillFile) and _disk.live_spill().written >= block.size


def _fetch(tier, region, size):
    """A DiskTier fetch of the whole region as BlockSwap starts it, then the staging -> slot copies on the host."""
    block = types.SimpleNamespace(disk_store = region, disk_runs = ((0, _disk._round_up(size), 0),), codec = {},
                                  stage = None, disk_futs = None)
    sid = tier.free.popleft()
    tier._start(block, sid)
    for f in block.disk_futs:
        f.result()
    tier.inflight.remove(block)
    stage = tier.ring[sid][1]
    out = torch.full((size,), 7, dtype = torch.uint8)
    copies = tier.slot_copies[sid]
    if copies is None:
        out.copy_(stage[:size])
    else:
        for s, r, n in copies:
            out[r:r + n].copy_(stage[s:s + n])
    tier.free.append(sid)
    return out, copies


@_tier
@pytest.mark.parametrize("mode", ["auto", "buffered"])
def test_staged_fetch_reads_gguf_extents_into_the_slot_without_a_bounce_copy(tmp_path, monkeypatch, mode):
    # GGUF tensors are only 32-byte aligned: a fetch reads each layer's aligned file span straight into the staging
    # slot (one read for its adjacent tensors) and the card copies take each tensor from its offset there.
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_INPLACE", mode)
    layers = _layers(3)
    _write_gguf(str(tmp_path / "m.gguf"), _tensors(layers))
    index = _disk.checkpoint_index(_Named(str(tmp_path), "m.gguf"))
    regions = []
    for i, layer in enumerate(layers):
        params = _params(layer)
        if i == 2:
            params[1].data[3, 5] ^= 1      # a changed weight: spilled, read beside the checkpoint span
        layout, size = _layout(params)
        regions.append((_disk.inplace_region(index, params, layout, size), params, layout, size))
    tier = _disk.DiskTier(max(r[3] for r in regions))
    def no_bounce():
        raise AssertionError("bounce buffer used")
    monkeypatch.setattr(_disk, "_bounce", no_bounce)
    try:
        for i, (region, params, layout, size) in enumerate(regions):
            out, copies = _fetch(tier, region, size)
            assert copies is not None
            reads = region.stage_plan(0, _disk._round_up(size))[0]
            ckpt_reads = [r for r in reads if getattr(r[0], "__func__", None) is _disk._CkptFile.read_aligned]
            assert len(ckpt_reads) == 1 and len(reads) == (2 if i == 2 else 1)
            for read, off, n, stage_off in ckpt_reads:
                assert off % _disk.ALIGN == 0 and n % _disk.ALIGN == 0 and stage_off % _disk.ALIGN == 0
            for p, off in zip(params, layout):
                assert torch.equal(out[off:off + p.data.nbytes], p.data.reshape(-1)), (i, off)
    finally:
        tier.close()


def test_host_fit_counts_the_staging_ring_as_allocated():
    n = 3 << 20
    stub = types.SimpleNamespace(blocks = [types.SimpleNamespace(nbytes = lambda: n)], _on_disk = lambda k: True)
    stub._largest_disk_block = lambda: _mod.BlockSwap._largest_disk_block(stub)
    tier = _disk.DiskTier(stub._largest_disk_block(), slots = 2)
    try:
        assert _mod.BlockSwap._staging_bytes(stub) == tier.host_bytes() > 2 * n
    finally:
        tier.close()


def test_no_disk_blocks_need_no_staging_without_the_disk_module(monkeypatch):
    monkeypatch.setattr(_mod, "_DISK", [_mod._NoDiskTier])
    stub = types.SimpleNamespace(blocks = [types.SimpleNamespace(nbytes = lambda: 1 << 20)], _on_disk = lambda k: False)
    stub._largest_disk_block = lambda: _mod.BlockSwap._largest_disk_block(stub)
    assert _mod.BlockSwap._staging_bytes(stub) == 0


@_tier
def test_staged_region_is_freed_without_a_gc_pass(tmp_path):
    import gc
    import weakref
    layers = _layers(1)
    _write_gguf(str(tmp_path / "m.gguf"), _tensors(layers))
    index = _disk.checkpoint_index(_Named(str(tmp_path), "m.gguf"))
    params = _params(layers[0])
    params[1].data[3, 5] ^= 1          # one spilled piece: the plan reads it through the region
    layout, size = _layout(params)
    region = _disk.inplace_region(index, params, layout, size)
    tier = _disk.DiskTier(size)
    gc.disable()
    try:
        assert _fetch(tier, region, size)[1] is not None
        # A resolved future's worker still holds its work item (and the region's bound read) until the next
        # loop turn, so join the readers first: only a reference cycle may keep the region alive past here.
        tier.pool.shutdown(wait = True)
        for pool, _ in tier.pools.values():
            pool.shutdown(wait = True)
        ref = weakref.ref(region)
        del region
        assert ref() is None
    finally:
        gc.enable()
        tier.close()


@_tier
def test_staged_fetch_falls_back_when_the_span_does_not_fit_the_slot(tmp_path, monkeypatch):
    layers = _layers(1)
    _write_gguf(str(tmp_path / "m.gguf"), _tensors(layers))
    index = _disk.checkpoint_index(_Named(str(tmp_path), "m.gguf"))
    params = _params(layers[0])
    layout, size = _layout(params)
    region = _disk.inplace_region(index, params, layout, size)
    tier = _disk.DiskTier(size)
    # A plan whose aligned spans need more staging than the slot has (as a span with long gaps would).
    reads, copies, _ = region.stage_plan(0, _disk._round_up(size))
    region._plans[(0, _disk._round_up(size))] = (reads, copies, tier.ring[0][1].numel() + _disk.ALIGN)
    try:
        out, copies = _fetch(tier, region, size)
        assert copies is None
        for p, off in zip(params, layout):
            assert torch.equal(out[off:off + p.data.nbytes], p.data.reshape(-1))
    finally:
        tier.close()


@_tier
def test_unbuffered_reads_at_gguf_offsets_are_byte_exact(tmp_path, monkeypatch):
    # GGUF data is 32-byte aligned, so a read at a tensor's offset goes through the bounce buffer; 8 KiB forces refills.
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


@_tier
@pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason = "posix_fadvise only")
@pytest.mark.parametrize("room", [True, False])
def test_buffered_in_place_reads_keep_the_page_cache_only_with_room(tmp_path, monkeypatch, room):
    # Buffered (layered filesystems, or =buffered): pages stay cached when the file fits twice over in free RAM,
    # as a spill file there is cached too; without room each read's pages are dropped behind it.
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_INPLACE", "buffered")
    monkeypatch.setattr(_disk, "_page_cache_room", lambda n: room)
    dropped = []
    monkeypatch.setattr(os, "posix_fadvise", lambda fd, off, n, how: dropped.append((off, n)))
    layers = _layers(1)
    tensors = _tensors(layers)
    _write_gguf(str(tmp_path / "m.gguf"), tensors)
    index = _disk.CheckpointIndex([str(tmp_path / "m.gguf")])
    f = index.files[0]
    assert f.dfd is None
    _, off, n = index.entries[0]
    out = torch.empty(n, dtype = torch.uint8)
    f.read_into(off, out, drop = True)
    assert torch.equal(out, layers[0]["q"].reshape(-1))
    lo = off - off % _disk.ALIGN
    span = torch.empty(_disk._round_up(off + n) - lo, dtype = torch.uint8)
    f.read_aligned(lo, span)
    assert torch.equal(span[off - lo:off - lo + n], out)
    assert (dropped == []) == room and (room or len(dropped) == 2)


@_tier
def test_split_checkpoint_keeps_the_page_cache_only_when_every_shard_fits(tmp_path, monkeypatch):
    # Cached shards still count as available memory, so each shard alone fitting says nothing about the whole.
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_INPLACE", "buffered")
    asked = []
    monkeypatch.setattr(_disk, "_page_cache_room", lambda n: asked.append(n) or False)
    paths = []
    for k in range(3):
        paths.append(str(tmp_path / f"m-{k}.gguf"))
        _write_gguf(paths[-1], _tensors(_layers(1)))
    index = _disk.CheckpointIndex(paths)
    total = sum(f.size for f in index.files)
    assert len(index.files) == 3
    for f in index.files:
        f._drop(0, 4096)
    assert asked == [total] * 3


@_tier
def test_concurrent_direct_refusals_fall_back_without_closing_under_other_readers(tmp_path, monkeypatch):
    # O_DIRECT accepted at open, refused per read, on several reader threads of one shard: each falls back to the
    # buffered read; none closes the handle another is reading (EBADF) or closes it twice (os.close(None)).
    import threading
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_INPLACE", "buffered")
    data = torch.randint(0, 255, (16 * _disk.ALIGN,), dtype = torch.uint8, generator = torch.Generator().manual_seed(7))
    path = tmp_path / "shard.bin"
    path.write_bytes(data.numpy().tobytes())
    f = _disk._CkptFile(str(path))
    dfd = f.dfd = os.dup(f.fd)
    real = _disk._pread
    gate = threading.Barrier(2)

    def refuse(fd, mv, offset):
        if fd == dfd:
            gate.wait(timeout = 10)         # both threads are inside a direct read before either falls back
            raise OSError(22, "direct read refused")
        return real(fd, mv, offset)

    monkeypatch.setattr(_disk, "_pread", refuse)
    errors, outs = [], {}

    def worker(off, aligned):
        try:
            if aligned:
                _, dst = _disk._aligned_empty(_disk.ALIGN, pin = False)
                f.read_aligned(off, dst)
            else:
                dst = torch.empty(_disk.ALIGN, dtype = torch.uint8)
                f.read_into(off, dst, drop = True)
            outs[off] = dst.clone()
        except BaseException as e:
            errors.append(e)

    for aligned in (True, False):
        f.dfd, f.dead = dfd, None
        gate.reset()
        errors.clear()
        outs.clear()
        threads = [threading.Thread(target = worker, args = (k * _disk.ALIGN, aligned)) for k in (0, 1)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert errors == []
        for off, out in outs.items():
            assert torch.equal(out, data[off:off + _disk.ALIGN])
        assert f.dfd is None and f.dead == dfd
        os.fstat(dfd)                       # still open until close()
    f.close()
    with pytest.raises(OSError):
        os.fstat(dfd)


def _experts(n_experts = 4, rows = 32, cols = 512, seed = 0):
    return {name: _q4k(n_experts * rows, cols, seed + k).view(n_experts, rows, -1)
            for k, name in enumerate(("gate", "up", "down"))}


def _expert_tensors(experts):
    E, rows, _ = experts["gate"].shape
    return {f"blk.0.ffn_{name}_exps.weight": (Q4_K, (E, rows, 512), experts[name])
            for name in ("gate", "up", "down")}


@_tier
def test_expert_stacks_fused_by_rows_are_read_in_place(tmp_path):
    experts = _experts()
    _write_gguf(str(tmp_path / "m.gguf"), _expert_tensors(experts))
    index = _disk.checkpoint_index(_Named(str(tmp_path), "m.gguf"))
    fused = torch.cat([experts["gate"], experts["up"]], dim = 1).contiguous()
    params = [nn.Parameter(fused, requires_grad = False), nn.Parameter(experts["down"].clone(), requires_grad = False)]
    assert index.match(fused.reshape(-1)) is None
    pieces = index.match_rows(fused.reshape(-1), fused.shape[-1])
    assert pieces is not None and len(pieces) == 2 * fused.shape[0]
    assert sum(n for _, _, n, _ in pieces) == fused.numel()
    layout, size = _layout(params)
    region = _disk.inplace_region(index, params, layout, size)
    assert isinstance(region, _disk.CheckpointRegion)
    assert region.ckpt_bytes == sum(p.data.nbytes for p in params) and region.written == 0
    assert _disk.live_spill() is None
    _check_region(region, params, layout)
    # A staged fetch reads the gate and up stacks as two spans, not one read per expert.
    plan = region.stage_plan(0, size)
    assert plan is not None and len(plan[0]) <= 3
    stage = torch.zeros(plan[2], dtype = torch.uint8)
    for read, off, length, at in plan[0]:
        (read or region.read)(off, stage[at:at + length])
    whole = torch.full((size,), 7, dtype = torch.uint8)
    for s, r, m in plan[1]:
        whole[r:r + m] = stage[s:s + m]
    for p, off in zip(params, layout):
        assert torch.equal(whole[off:off + p.data.nbytes], p.data.reshape(-1))


@_tier
def test_rows_the_file_does_not_hold_fall_back_to_the_spill(tmp_path):
    experts = _experts()
    _write_gguf(str(tmp_path / "m.gguf"), _expert_tensors(experts))
    index = _disk.checkpoint_index(_Named(str(tmp_path), "m.gguf"))
    fused = torch.cat([experts["gate"], experts["up"]], dim = 1).contiguous()
    permuted = torch.cat([experts["up"], experts["gate"].flip(1)], dim = 1).contiguous()
    changed = fused.clone()
    changed[2, 40, 7] ^= 1
    for bad in (permuted, changed):
        assert index.match_rows(bad.reshape(-1), bad.shape[-1]) is None
        params = [nn.Parameter(experts["down"].clone(), requires_grad = False), nn.Parameter(bad, requires_grad = False)]
        layout, size = _layout(params)
        region = _disk.inplace_region(index, params, layout, size)
        assert region.ckpt_bytes == params[0].data.nbytes
        assert region.written == _disk._round_up(params[1].data.nbytes)
        _check_region(region, params, layout)


@_tier
@pytest.mark.parametrize("changed", [None, 0, 1, 2])
def test_row_split_fused_gguf_tensor_maps_every_unchanged_slice_in_place(tmp_path, changed):
    fused = _q4k(96, 512, 3)
    _write_gguf(str(tmp_path / "m.gguf"), {"blk.0.attn_qkv_gate.weight": (Q4_K, (96, 512), fused)})
    index = _disk.checkpoint_index(_Named(str(tmp_path), "m.gguf"))
    params = [nn.Parameter(fused[a:b].clone(), requires_grad = False) for a, b in ((64, 96), (0, 48), (48, 64))]
    if changed is not None:
        params[changed].data[1, 3] ^= 1
    layout, size = _layout(params)
    region = _disk.inplace_region(index, params, layout, size)
    # params hold file rows 64:96, 0:48, 48:64: a changed slice hides every later one in the file.
    spilled = {None: [], 0: [params[0]], 1: params, 2: [params[2], params[0]]}[changed]
    if len(spilled) == len(params):
        assert region is None
        return
    assert region.written == sum(_disk._round_up(p.data.nbytes) for p in spilled)
    assert region.ckpt_bytes == sum(p.data.nbytes for p in params if not any(p is s for s in spilled))
    _check_region(region, params, layout)
