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

"""GGUF frozen tables: quantized rows read straight from a GGUF file decode bitwise like gguf-py."""

import os

import pytest
import torch

from unsloth_zoo import frozen_table_store as fts
from unsloth_zoo.frozen_table_store import (
    FROZEN_TABLE_STATS,
    FrozenTableStore,
    UnslothFrozenTableEmbedding,
    gguf_row_range,
    make_gguf_decode,
    read_gguf_header,
    reset_frozen_table_stats,
    resolve_gguf_tensor_locations,
)
from unsloth_zoo.gguf_kernels import GGMLType as T
from unsloth_zoo.gguf_kernels.testing import random_packed

gguf = pytest.importorskip("gguf")
np = pytest.importorskip("numpy")

# The engram table type first; then K-quants, codebook quants and plain floats.
TYPES = [T.IQ4_NL, T.Q4_K, T.Q6_K, T.Q8_0, T.IQ1_S, T.IQ2_XXS, T.IQ4_XS, T.BF16, T.F16, T.F32]
COLS = 256


def _bits_equal(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    same = (a.view(torch.int32) == b.view(torch.int32)) | (torch.isnan(a) & torch.isnan(b))
    return int((~same).sum())


def _write_gguf(path, tensors, arch = "unsloth_test"):
    """tensors: {name: (ggml type, uint8 rows (rows, row_bytes) or a float tensor)}. Returns {name: packed}."""
    writer = gguf.GGUFWriter(str(path), arch)
    writer.add_uint32("unsloth_test.marker", 7)
    writer.add_array("unsloth_test.offsets", [0, 5, 11])
    writer.add_string("general.name", "tiny")
    packed = {}
    for name, (ggml_type, data) in tensors.items():
        qtype = gguf.GGMLQuantizationType(int(ggml_type))
        raw = data.contiguous().numpy()
        writer.add_tensor(name, raw, raw_dtype = qtype)
        packed[name] = data
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return packed


def _gguf_py_rows(path, name, rows, cols):
    """gguf-py's own reader and dequantizer: the oracle."""
    from gguf.quants import dequantize
    reader = gguf.GGUFReader(str(path))
    (t,) = [t for t in reader.tensors if t.name == name]
    want = dequantize(np.asarray(t.data), t.tensor_type).reshape(rows, cols).astype(np.float32)
    return torch.from_numpy(want)


@pytest.fixture(scope = "module")
def table_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("gguf") / "tables.gguf"
    rows = 97
    tensors = {
        f"tbl_{int(t)}.weight": (t, random_packed(t, rows, COLS, seed = int(t))) for t in TYPES
    }
    # A small leading tensor so no table starts at the data section's first byte.
    tensors = {"lead.weight": (T.F32, random_packed(T.F32, 3, 32, seed = 99)), **tensors}
    packed = _write_gguf(path, tensors)
    return path, rows, packed


def test_header_matches_gguf_py(table_file):
    path, rows, packed = table_file
    metadata, infos, data_start = read_gguf_header(str(path), keep_keys = ["unsloth_test.offsets"])
    assert metadata["general.architecture"] == "unsloth_test"
    assert metadata["unsloth_test.marker"] == 7
    assert metadata["unsloth_test.offsets"] == [0, 5, 11]
    reader = gguf.GGUFReader(str(path))
    by_name = {t.name: t for t in reader.tensors}
    assert [i["name"] for i in infos] == [t.name for t in reader.tensors]
    for info in infos:
        t = by_name[info["name"]]
        assert info["offset"] == int(t.data_offset)
        assert info["ggml_type"] == int(t.tensor_type)
        assert info["shape"] == tuple(int(x) for x in reversed(t.shape.tolist()))


@pytest.mark.parametrize("ggml_type", TYPES, ids = lambda t: str(int(t)))
def test_rows_bitwise_equal_gguf_py(table_file, ggml_type):
    path, rows, packed = table_file
    name = f"tbl_{int(ggml_type)}.weight"
    want = _gguf_py_rows(path, name, rows, COLS)
    store = FrozenTableStore.from_gguf(str(path), name, mode = "disk")
    assert store.num_rows == rows and store.planes["weight"].row_bytes == packed[name].shape[1]
    # Unsorted, repeated, first and last rows.
    ids = torch.tensor([[5, 0, rows - 1, 5], [42, 42, 1, 96 % rows]])
    got = store.gather(ids)
    assert got.dtype == torch.float32 and got.shape == (*ids.shape, COLS)
    assert _bits_equal(got.reshape(-1, COLS), want[ids.reshape(-1)]) == 0
    # The whole table, in one gather.
    assert _bits_equal(store.gather(torch.arange(rows)), want) == 0
    store.close()


@pytest.mark.parametrize("reader", ["mmap", "pread"])
def test_row_range_and_readers(table_file, reader):
    path, rows, packed = table_file
    name = f"tbl_{int(T.IQ4_NL)}.weight"
    want = _gguf_py_rows(path, name, rows, COLS)
    start, count = 13, 40
    store = FrozenTableStore.from_gguf(str(path), name, row_start = start, num_rows = count, mode = "disk",
                                       reader = reader)
    assert store.num_rows == count
    ids = torch.tensor([0, count - 1, 7, 7, 20])
    assert _bits_equal(store.gather(ids), want[start + ids]) == 0
    with pytest.raises(IndexError):
        store.gather(torch.tensor([count]))
    store.close()


def test_split_gguf(tmp_path):
    """A table in the second shard of a split file is found by name across the shards."""
    a, b = tmp_path / "m-00001-of-00002.gguf", tmp_path / "m-00002-of-00002.gguf"
    _write_gguf(a, {"other.weight": (T.F32, random_packed(T.F32, 2, 32, seed = 1))})
    table = random_packed(T.IQ4_NL, 31, COLS, seed = 5)
    _write_gguf(b, {"per_layer_token_embd.weight": (T.IQ4_NL, table)})
    want = _gguf_py_rows(b, "per_layer_token_embd.weight", 31, COLS)
    store = FrozenTableStore.from_gguf([str(a), str(b)], "per_layer_token_embd.weight", row_start = 10,
                                       num_rows = 21)
    ids = torch.tensor([0, 20, 3])
    assert _bits_equal(store.gather(ids), want[10 + ids]) == 0
    with pytest.raises(KeyError):
        resolve_gguf_tensor_locations([str(a)], ["per_layer_token_embd.weight"])
    store.close()


@pytest.mark.parametrize("mode", ["disk", "ram", "gpu"])
def test_modes_and_dtype(table_file, mode):
    path, rows, packed = table_file
    name = f"tbl_{int(T.Q4_K)}.weight"
    want = _gguf_py_rows(path, name, rows, COLS)
    device = torch.device("cuda") if mode == "gpu" and torch.cuda.is_available() else torch.device("cpu")
    store = FrozenTableStore.from_gguf(str(path), name, mode = mode, device = device)
    ids = torch.tensor([3, 1, 90], device = device)
    got = store.gather(ids, dtype = torch.bfloat16)
    assert got.dtype == torch.bfloat16 and got.device.type == device.type
    assert _bits_equal(got.float(), want[ids.cpu()].to(torch.bfloat16).float()) == 0
    store.close()


def test_frozen_embedding_module(table_file):
    """The parameter-free module binds to a GGUF store, exports nothing in an adapter save, decoded rows in a full
    save, and fingerprints the GGUF header."""
    path, rows, packed = table_file
    name = f"tbl_{int(T.IQ4_NL)}.weight"
    want = _gguf_py_rows(path, name, rows, COLS)
    store = FrozenTableStore.from_gguf(str(path), name, mode = "disk")
    emb = UnslothFrozenTableEmbedding(rows, COLS, dtype = torch.float32, table_name = "engram")
    emb.bind(store)
    reset_frozen_table_stats()
    ids = torch.tensor([[4, 9, 4]])
    out = emb(ids)
    assert _bits_equal(out.reshape(-1, COLS), want[ids.reshape(-1)]) == 0
    assert FROZEN_TABLE_STATS["unique_rows"] == 2
    assert FROZEN_TABLE_STATS["bytes_read_est"] == 2 * packed[name].shape[1]
    assert list(emb.state_dict()) == []
    with fts.full_table_export():
        sd = emb.state_dict()
    assert list(sd) == ["weight"] and _bits_equal(sd["weight"], want) == 0
    prov = store.provenance()
    assert prov["tensors"][0]["dtype"] == "GGUF_IQ4_NL"
    assert prov["tensors"][0]["name"] == f"{name}[0:{rows}]"
    assert len(prov["files"]["tables.gguf"]["header_sha256"]) == 64
    store.close()


def test_full_save_reloads_through_load_state_dict(table_file):
    import warnings
    path, rows, _ = table_file
    store = FrozenTableStore.from_gguf(str(path), f"tbl_{int(T.Q4_K)}.weight", mode = "disk")
    emb = UnslothFrozenTableEmbedding(rows, COLS, dtype = torch.float32, table_name = "engram")
    emb.bind(store)
    with fts.full_table_export():
        saved = {k: v.clone() for k, v in emb.state_dict().items()}
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert not emb.load_state_dict(saved, strict = True).unexpected_keys
    other = {"weight": saved["weight"].clone()}
    other["weight"][-1] += 1
    with pytest.warns(UserWarning, match = "bind_frozen_tables"), pytest.raises(RuntimeError, match = "weight"):
        emb.load_state_dict(other, strict = True)
    store.close()


def test_decode_shape_checks():
    decode = make_gguf_decode("IQ4_NL", COLS)
    assert decode({"weight": torch.zeros((0, 144), dtype = torch.uint8)}).shape == (0, COLS)
    with pytest.raises(ValueError):
        decode({"weight": torch.zeros((2, 143), dtype = torch.uint8)})
    with pytest.raises(ValueError):
        make_gguf_decode("IQ4_NL", 100)  # not whole 32-value blocks


def test_flipped_byte_changes_only_its_row(tmp_path):
    """The store reads the file's current bytes for exactly the gathered row: a byte flipped inside row r changes
    row r's decode and no other row."""
    path = tmp_path / "flip.gguf"
    table = random_packed(T.IQ4_NL, 16, COLS, seed = 3, special = False)
    _write_gguf(path, {"t.weight": (T.IQ4_NL, table)})
    loc = resolve_gguf_tensor_locations(str(path), ["t.weight"])["t.weight"]
    before = FrozenTableStore.from_gguf(str(path), "t.weight", mode = "disk").gather(torch.arange(16))
    row, row_bytes = 9, loc.nbytes // 16
    with open(path, "r+b") as f:
        f.seek(loc.offset + row * row_bytes + 2 + 5)  # a nibble byte of the first block, past its fp16 scale
        byte = f.read(1)[0]
        f.seek(-1, os.SEEK_CUR)
        f.write(bytes([byte ^ 0xFF]))
    after = FrozenTableStore.from_gguf(str(path), "t.weight", mode = "disk").gather(torch.arange(16))
    changed = [r for r in range(16) if not torch.equal(before[r], after[r])]
    assert changed == [row]


def test_row_range_bounds(table_file):
    path, rows, _ = table_file
    loc = resolve_gguf_tensor_locations(str(path), [f"tbl_{int(T.Q8_0)}.weight"])[f"tbl_{int(T.Q8_0)}.weight"]
    assert loc.dtype == "GGUF_Q8_0" and loc.shape == (rows, COLS)
    assert gguf_row_range(loc, 0, rows).offset == loc.offset
    with pytest.raises(ValueError):
        gguf_row_range(loc, 90, 8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a CUDA device")
@pytest.mark.parametrize("ggml_type", TYPES, ids = lambda t: str(int(t)))
def test_cuda_rows_decode_on_device_bitwise(table_file, ggml_type):
    """Rows paged from disk, decoded on the GPU (the Triton dequantize kernel) where the ids live."""
    path, rows, packed = table_file
    name = f"tbl_{int(ggml_type)}.weight"
    want = _gguf_py_rows(path, name, rows, COLS)
    store = FrozenTableStore.from_gguf(str(path), name, mode = "disk")
    ids = torch.tensor([[7, 0, rows - 1], [7, 50, 3]], device = "cuda")
    got = store.gather(ids)
    assert got.device.type == "cuda" and got.dtype == torch.float32
    assert _bits_equal(got.reshape(-1, COLS), want[ids.reshape(-1).cpu()]) == 0
    store.close()


def test_full_save_preparation_includes_gguf_table(table_file):
    """save_pretrained enters the decoded export for a GGUF-bound table and fills a pre-collected state_dict."""
    path, rows, _ = table_file
    name = f"tbl_{int(T.IQ4_NL)}.weight"
    want = _gguf_py_rows(path, name, rows, COLS)
    store = FrozenTableStore.from_gguf(str(path), name, mode = "disk")
    model = torch.nn.Module()
    model.engram = UnslothFrozenTableEmbedding(rows, COLS, dtype = torch.float32, table_name = "engram")
    model.engram.bind(store)
    supplied = {}
    assert fts._prepare_full_table_save(model, (), {"state_dict": supplied})
    assert list(supplied) == ["engram.weight"] and _bits_equal(supplied["engram.weight"], want) == 0
    store.close()


def _write_f8_e4m3(path, tensors, align = None):
    """Writes I8, then patches each tensor to ggml type 43 with its logical width: gguf-py has no type 43 writer."""
    import struct
    writer = gguf.GGUFWriter(str(path), "unsloth_test")
    if align is not None:
        writer.add_custom_alignment(align)
    for name, (raw, cols) in tensors.items():
        writer.add_tensor(name, raw.contiguous().numpy().view(np.int8), raw_dtype = gguf.GGMLQuantizationType.I8)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    data = bytearray(path.read_bytes())
    for name, (raw, cols) in tensors.items():
        key = struct.pack("<Q", len(name)) + name.encode()
        at = data.index(key) + len(key)
        assert struct.unpack_from("<I", data, at)[0] == 2
        struct.pack_into("<Q", data, at + 4, cols)
        struct.pack_into("<I", data, at + 20, 43)
    path.write_bytes(bytes(data))


@pytest.mark.parametrize("mode", ["disk", "ram", "gpu"])
def test_f8_e4m3_engram_blocks_decode_with_their_scale(tmp_path, mode):
    rows, cols = 64, 64
    g = torch.Generator().manual_seed(0)
    codes = torch.randint(0, 256, (rows, cols), generator = g, dtype = torch.uint8)
    codes[(codes & 0x7F) == 0x7F] = 0x11
    scales = torch.randint(110, 135, (rows, cols // 32, 1), generator = g, dtype = torch.uint8)
    blocked = torch.cat([scales, codes.view(rows, cols // 32, 32)], -1).view(rows, cols // 32 * 33)
    plain = torch.randint(0, 0x7E, (rows, cols), generator = g, dtype = torch.uint8)
    path = tmp_path / "f8.gguf"
    _write_f8_e4m3(path, {"plain.weight": (plain, cols), "per_layer_token_embd.weight": (blocked, cols)})
    want = codes.view(torch.float8_e4m3fn).float() * torch.exp2(scales.float() - 127).repeat_interleave(32, 1).view(rows, cols)
    locs = resolve_gguf_tensor_locations(str(path), ["plain.weight", "per_layer_token_embd.weight"])
    assert locs["per_layer_token_embd.weight"].nbytes == rows * cols // 32 * 33
    assert locs["plain.weight"].nbytes == rows * cols
    device = torch.device("cuda") if mode == "gpu" and torch.cuda.is_available() else torch.device("cpu")
    store = FrozenTableStore.from_gguf(str(path), "per_layer_token_embd.weight", row_start = 8, num_rows = 50,
                                       mode = mode, device = device)
    ids = torch.tensor([0, 49, 7, 7], device = device)
    got = store.gather(ids)
    assert got.device.type == device.type and got.dtype == torch.float32
    assert _bits_equal(got, want[8 + ids.cpu()]) == 0
    store.close()
    store = FrozenTableStore.from_gguf(str(path), "plain.weight")
    assert _bits_equal(store.gather(torch.arange(rows)), plain.view(torch.float8_e4m3fn).float()) == 0
    store.close()


def _blocks(rows, cols, seed, scales = None):
    """[e8m0, 32 x e4m3] block rows, finite codes, and their float32 decode."""
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 256, (rows, cols), generator = g, dtype = torch.uint8)
    codes[(codes & 0x7F) == 0x7F] = 0x38  # 1.0, no NaN codes
    if scales is None:
        scales = torch.randint(110, 135, (rows, cols // 32, 1), generator = g, dtype = torch.uint8)
    blocked = torch.cat([scales, codes.view(rows, cols // 32, 32)], -1).view(rows, cols // 32 * 33)
    want = codes.view(torch.float8_e4m3fn).float().view(rows, cols // 32, 32) * torch.exp2(scales.float() - 127)
    return blocked, want.view(rows, cols)


@pytest.mark.parametrize("rows,cols,align,last", [(2, 32, 32, False), (2, 256, 32, True), (2, 256, 32, False),
                                                  (64, 32, 128, False), (1, 32, 32, True)])
def test_small_and_high_alignment_f8_e4m3_blocks_are_not_read_as_plain(tmp_path, rows, cols, align, last):
    """Exact byte arithmetic: the scale bytes need not fill an alignment unit to tell the layouts apart."""
    blocked, want = _blocks(rows, cols, seed = rows * cols + align)
    tensors = {"per_layer_token_embd.weight": (blocked, cols)}
    if not last:
        tensors["after.weight"] = (torch.zeros(4, 32, dtype = torch.uint8), 32)
    path = tmp_path / "small.gguf"
    _write_f8_e4m3(path, tensors, align = align)
    loc = resolve_gguf_tensor_locations(str(path), ["per_layer_token_embd.weight"])["per_layer_token_embd.weight"]
    assert loc.nbytes == rows * cols // 32 * 33
    store = FrozenTableStore.from_gguf(str(path), "per_layer_token_embd.weight")
    assert _bits_equal(store.gather(torch.arange(rows)), want) == 0
    store.close()


@pytest.mark.parametrize("align", [32, 64, 128])
def test_plain_f8_e4m3_wins_when_both_layouts_fit(tmp_path, align):
    """Upstream type 43 is plain one-byte e4m3: a 1 x 32 plain table pads to 64 bytes at alignment 64, where the
    33-byte block layout would also fit. It loads as plain at every alignment, never refused or read as blocks."""
    plain = torch.full((1, 32), 0x38, dtype = torch.uint8)
    plain[0, 5] = 0xB8
    path = tmp_path / "plain.gguf"
    _write_f8_e4m3(path, {"plain.weight": (plain, 32), "after.weight": (torch.zeros(4, 32, dtype = torch.uint8), 32)},
                   align = align)
    loc = resolve_gguf_tensor_locations(str(path), ["plain.weight"])["plain.weight"]
    assert loc.nbytes == 32 and loc.dtype == "GGUF_F8_E4M3"
    store = FrozenTableStore.from_gguf(str(path), "plain.weight")
    assert _bits_equal(store.gather(torch.tensor([0])), plain.view(torch.float8_e4m3fn).float()) == 0
    store.close()


def test_f8_e4m3_span_fitting_neither_layout_is_refused(tmp_path):
    """300 bytes before the next tensor fit neither a plain (64) nor a blocked (66) 1 x 64 table: refuse, never
    decode the bytes as plain."""
    path = tmp_path / "neither.gguf"
    _write_f8_e4m3(path, {"odd.weight": (torch.zeros(1, 300, dtype = torch.uint8), 64),
                          "after.weight": (torch.zeros(4, 32, dtype = torch.uint8), 32)})
    with pytest.raises(ValueError, match = "neither"):
        resolve_gguf_tensor_locations(str(path), ["odd.weight"])


def test_e8m0_nan_scale_makes_its_block_nan(tmp_path):
    """OCP MX: e8m0 0xff is NaN for all 32 values of its block, not +-inf; other blocks are untouched."""
    rows, cols = 64, 64
    scales = torch.full((rows, cols // 32, 1), 127, dtype = torch.uint8)
    scales[3, 1] = 0xFF
    blocked, want = _blocks(rows, cols, seed = 5, scales = scales)
    path = tmp_path / "nan.gguf"
    _write_f8_e4m3(path, {"per_layer_token_embd.weight": (blocked, cols)})
    store = FrozenTableStore.from_gguf(str(path), "per_layer_token_embd.weight")
    got = store.gather(torch.arange(rows))
    store.close()
    assert torch.isnan(got[3, 32:]).all() and not torch.isinf(got).any()
    keep = torch.ones_like(got, dtype = torch.bool)
    keep[3, 32:] = False
    assert _bits_equal(got[keep], want[keep]) == 0


def test_truncated_final_f8_e4m3_payload_names_the_tensor(tmp_path):
    blocked, _ = _blocks(64, 64, seed = 7)
    path = tmp_path / "cut.gguf"
    _write_f8_e4m3(path, {"plain.weight": (torch.zeros(4, 32, dtype = torch.uint8), 32),
                          "per_layer_token_embd.weight": (blocked, 64)})
    _, infos, _ = read_gguf_header(str(path))
    (info,) = [i for i in infos if i["name"] == "per_layer_token_embd.weight"]
    with open(path, "r+b") as f:
        f.truncate(info["offset"])
    with pytest.raises(ValueError, match = "per_layer_token_embd.weight extends past the end"):
        resolve_gguf_tensor_locations(str(path), ["per_layer_token_embd.weight"])


def test_f8_e4m3_blocks_decode_without_a_float8_cast(tmp_path, monkeypatch):
    """Devices whose torch cannot cast float8_e4m3fn (MPS on torch 2.10) decode the e4m3 bytes with integer ops,
    bitwise equal to the native cast, all 256 codes included."""
    codes = torch.arange(256, dtype = torch.uint8)
    native = codes.view(torch.float8_e4m3fn).float()
    assert torch.equal(fts._e4m3_bits_to_float(codes).view(torch.int32), native.view(torch.int32))
    blocked, want = _blocks(64, 64, seed = 9)
    path = tmp_path / "nofp8.gguf"
    _write_f8_e4m3(path, {"per_layer_token_embd.weight": (blocked, 64)})
    monkeypatch.setattr(fts, "_fp8_view_supported", lambda device: False)
    real_view = torch.Tensor.view

    def view(self, *args, **kwargs):
        if args and args[0] in (torch.float8_e4m3fn, torch.float8_e5m2):
            raise RuntimeError("float8 cast unsupported on this device")
        return real_view(self, *args, **kwargs)

    store = FrozenTableStore.from_gguf(str(path), "per_layer_token_embd.weight")
    monkeypatch.setattr(torch.Tensor, "view", view)
    got = store.gather(torch.arange(64))
    monkeypatch.undo()
    store.close()
    assert _bits_equal(got, want) == 0


def test_a_table_larger_than_the_ram_is_decoded_into_a_file(tmp_path, monkeypatch):
    """A full save on a PC with less RAM than the decoded table: the same rows, held by a file beside the save."""
    monkeypatch.setattr(fts, "_available_host_bytes", lambda: 10_000)
    monkeypatch.setattr(fts, "_SMALL_TABLE_BYTES", 0)
    assert fts._decoded_table_folder(1 << 20) is None  # not inside a save
    folder = tmp_path / "saved"
    with fts.decoded_tables_beside(folder):
        assert fts._decoded_table_folder(4_000) is None  # fits
        table = fts.decoded_table_buffer((1000, 64), torch.bfloat16)
        assert folder.is_dir() and not any(folder.iterdir())  # already deleted: nothing left behind
        table.copy_(torch.arange(1000)[:, None].expand(1000, 64))
        assert torch.equal(table[:, 7], torch.arange(1000).to(torch.bfloat16))
        monkeypatch.setattr(fts.shutil, "disk_usage", lambda _: type("U", (), {"free": 200_000}))
        with pytest.raises(RuntimeError, match = "free disk space"):
            fts.decoded_table_buffer((1000, 64), torch.bfloat16)
        monkeypatch.setattr(fts, "_available_host_bytes", lambda: 200_000)
        assert fts._decoded_table_folder(128_000) is None  # too little disk, but it still fits in the RAM
    assert fts._SAVE_FOLDER.get() is None


def test_save_pretrained_decodes_into_a_file_beside_the_save(table_file, tmp_path, monkeypatch):
    from safetensors.torch import load_file
    from transformers import PretrainedConfig, PreTrainedModel

    class Model(PreTrainedModel):
        config_class = PretrainedConfig

        def __init__(self, config):
            super().__init__(config)
            self.engram = UnslothFrozenTableEmbedding(rows, COLS, dtype = torch.float32, table_name = "engram")
            self.proj = torch.nn.Linear(4, 4)
            self.post_init()

        def _init_weights(self, module):
            pass

    path, rows, _ = table_file
    name = f"tbl_{int(T.IQ4_NL)}.weight"
    model = Model(PretrainedConfig())
    store = FrozenTableStore.from_gguf(str(path), name, mode = "disk")
    model.engram.bind(store)
    monkeypatch.setattr(fts, "_available_host_bytes", lambda: 1000)
    monkeypatch.setattr(fts, "_SMALL_TABLE_BYTES", 0)
    folders, temporary = [], fts.tempfile.TemporaryFile
    monkeypatch.setattr(fts.tempfile, "TemporaryFile", lambda **kw: folders.append(kw["dir"]) or temporary(**kw))
    fts._install_save_guard(PreTrainedModel)
    out = tmp_path / "saved"
    model.save_pretrained(out)
    assert folders == [str(out)]
    assert not list(out.glob(".unsloth_table_*"))
    saved = load_file(str(out / "model.safetensors"))["engram.weight"]
    assert _bits_equal(saved, _gguf_py_rows(path, name, rows, COLS)) == 0
    store.close()


@pytest.mark.parametrize("available", [200_000, 10_000])
def test_a_save_folder_that_cannot_be_mapped(tmp_path, monkeypatch, available):
    def no_mmap(*args, **kwargs):
        raise OSError(19, "No such device")

    monkeypatch.setattr(fts, "_available_host_bytes", lambda: available)
    monkeypatch.setattr(fts, "_SMALL_TABLE_BYTES", 0)
    monkeypatch.setattr(fts.mmap, "mmap", no_mmap)
    with fts.decoded_tables_beside(tmp_path):
        if available > 128_000:
            assert fts.decoded_table_buffer((1000, 64), torch.bfloat16).shape == (1000, 64)
        else:
            with pytest.raises(RuntimeError, match = "local disk"):
                fts.decoded_table_buffer((1000, 64), torch.bfloat16)
