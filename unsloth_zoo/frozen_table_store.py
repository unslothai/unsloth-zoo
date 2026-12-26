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

"""Disk-backed frozen embedding tables (Qwen4Exp n-gram PLE table, DeepSeek-V4.1 engram).

The table is never concatenated or copied into anonymous memory. Each checkpoint tensor that
holds a row range of the table is memory mapped read-only straight from its safetensors file
(or from a GGUF file: quantized rows are dequantized per gathered row, ``FrozenTableStore.from_gguf``),
advised ``MADV_RANDOM`` (a 320 B row must not fault a 128 KiB readahead window), and gathered
per step with ``torch.index_select`` on the mapped view (ATen faults pages from many threads,
which gives NVMe queue depth without per-row Python). Only the unique rows of a batch are read,
moved to the ids device (pinned + ``non_blocking`` when CUDA), decoded there, then expanded with
the inverse index.

Modes (``UNSLOTH_FROZEN_TABLE``):
    auto  gpu if the table is under 5% of free VRAM, ram if under 50% of available host RAM, else disk
    disk  the mapping above; page cache is reclaimable so there is no anonymous RSS
    ram   the same mapping plus a sequential ``MADV_WILLNEED`` warm-up
    gpu   the planes are materialized on the device and gathered there
Reader (``UNSLOTH_FROZEN_TABLE_READER``): ``mmap`` (default) or ``pread`` (thread pool of
``os.preadv`` over coalesced row runs, for filesystems where mmap faults are slow).
"""

from __future__ import annotations

__all__ = [
    "frozen_table_step_stats",
    "frozen_table_provenance",
    "compare_frozen_table_provenance",
    "set_frozen_table_memo_slots",
    "FrozenTableStore",
    "UnslothFrozenTableEmbedding",
    "FROZEN_TABLE_STATS",
    "read_safetensors_header",
    "resolve_tensor_locations",
    "read_gguf_header",
    "resolve_gguf_tensor_locations",
    "gguf_row_range",
    "make_gguf_decode",
    "resolve_frozen_table_mode",
    "frozen_table_next_step",
    "decode_bf16_rows",
    "make_view_decode",
    "make_fp8_tensor_scaled_decode",
    "make_fp8_block_decode",
    "make_fp4_block_decode",
    "reset_frozen_table_stats",
    "bind_frozen_tables",
    "install_frozen_table_load_hook",
    "iter_frozen_table_modules",
    "frozen_table_read_ahead",
]

from contextlib import contextmanager
import contextvars
import copy
import functools
import hashlib
import json
import mmap
import os
import shutil
import struct
import sys
import tempfile
import threading
import time
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

FROZEN_TABLE_STATS = {
    "gathers": 0,
    "rows": 0,
    "unique_rows": 0,
    "memo_hits": 0,
    "memo_misses": 0,
    "bytes_read_est": 0,
    "resident_gathers": 0,
    "promoted_to_ram": 0,
    "read_ahead_rows": 0,
    "read_ahead_used": 0,
}
_STATS_LOCK = threading.Lock()
_STEP = [0]
# Memo hits / misses since the last frozen_table_next_step().
_STEP_STATS = {"memo_hits": 0, "memo_misses": 0}


def _default_memo_slots() -> int:
    # One entry by default; pipeline parallel sets its in-flight count itself.
    try:
        return max(1, int(os.environ.get("UNSLOTH_FROZEN_TABLE_MEMO_SLOTS", "1")))
    except ValueError:
        return 1


def reset_frozen_table_stats():
    with _STATS_LOCK:
        for k in FROZEN_TABLE_STATS:
            FROZEN_TABLE_STATS[k] = 0
        for k in _STEP_STATS:
            _STEP_STATS[k] = 0


def frozen_table_next_step() -> int:
    """Invalidate every module memo and reset frozen_table_step_stats() (call once per optimizer step)."""
    with _STATS_LOCK:
        _STEP[0] += 1
        for k in _STEP_STATS:
            _STEP_STATS[k] = 0
    for ref in list(_MODULES.values()):
        module = ref()
        if module is not None and module._memo:
            module._memo = []
    return _STEP[0]


def frozen_table_step_stats() -> Dict[str, int]:
    """{"memo_hits", "memo_misses"} of every frozen table lookup since the last frozen_table_next_step()."""
    with _STATS_LOCK:
        return dict(_STEP_STATS)


def set_frozen_table_memo_slots(module: nn.Module, slots: int) -> int:
    """Memo entries each frozen table of `module` keeps: one per micro-batch in flight awaiting its recompute.
    Returns the number of tables."""
    slots = max(1, int(slots))
    n = 0
    for m in module.modules():
        if isinstance(m, UnslothFrozenTableEmbedding):
            m.memo_slots = slots
            if m._memo:
                m._memo = list(m._memo[:slots])
            n += 1
    return n


def _bump(**kw):
    with _STATS_LOCK:
        for k, v in kw.items():
            FROZEN_TABLE_STATS[k] += int(v)
            if k in _STEP_STATS:
                _STEP_STATS[k] += int(v)


# ----------------------------------------------------------------------------------------------
# safetensors headers
# ----------------------------------------------------------------------------------------------
_ST_DTYPES = {
    "BOOL": (torch.bool, 1),
    "U8": (torch.uint8, 1),
    "I8": (torch.int8, 1),
    "I16": (torch.int16, 2),
    "I32": (torch.int32, 4),
    "I64": (torch.int64, 8),
    "F16": (torch.float16, 2),
    "BF16": (torch.bfloat16, 2),
    "F32": (torch.float32, 4),
    "F64": (torch.float64, 8),
}
for _name, _size in (("uint16", 2), ("uint32", 4), ("uint64", 8)):
    if hasattr(torch, _name):
        _ST_DTYPES[f"U{8 * _size}"] = (getattr(torch, _name), _size)
if hasattr(torch, "float8_e4m3fn"):
    _ST_DTYPES["F8_E4M3"] = (torch.float8_e4m3fn, 1)
if hasattr(torch, "float8_e5m2"):
    _ST_DTYPES["F8_E5M2"] = (torch.float8_e5m2, 1)
if hasattr(torch, "float8_e8m0fnu"):
    _ST_DTYPES["F8_E8M0"] = (torch.float8_e8m0fnu, 1)


_MAX_HEADER_BYTES = 100 * 1024 * 1024


def read_safetensors_header(path: str) -> Tuple[dict, int]:
    """Return (header dict, absolute byte offset of the data section)."""
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"Unsloth: {path} is not a safetensors file (short header).")
        (n,) = struct.unpack("<Q", raw)
        if n > _MAX_HEADER_BYTES:
            raise ValueError(f"Unsloth: {path} has an implausible safetensors header length {n}.")
        header = json.loads(f.read(n))
    return header, 8 + n


@dataclass(frozen=True)
class TensorLocation:
    path: str
    name: str
    dtype: str  # safetensors dtype string
    shape: Tuple[int, ...]
    offset: int  # absolute byte offset in the file
    nbytes: int
    # The unresolved path: only the hub snapshot path (not its blob) names the repo and revision.
    source_path: Optional[str] = None


def _checkpoint_files(source: Union[str, Sequence[str]]) -> Tuple[Optional[dict], List[str]]:
    """``source`` = an index json, a directory, a single .safetensors file, or a list of files.
    Returns (weight_map or None, files)."""
    if isinstance(source, (list, tuple)):
        files = [str(x) for x in source]
        indexes = [f for f in files if f.endswith(".json")]
        if len(indexes) == 1 and len(files) == 1:
            return _checkpoint_files(indexes[0])
        return None, [f for f in files if f.endswith(".safetensors")]
    source = str(source)
    if os.path.isdir(source):
        index = os.path.join(source, "model.safetensors.index.json")
        if os.path.exists(index):
            source = index
        elif os.path.exists(os.path.join(source, "model.safetensors")):
            return None, [os.path.join(source, "model.safetensors")]
        else:
            files = sorted(
                os.path.join(source, f) for f in os.listdir(source) if f.endswith(".safetensors")
            )
            if not files:
                raise FileNotFoundError(f"Unsloth: no safetensors files in {source}.")
            return None, files
    if source.endswith(".json"):
        with open(source, "r", encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        base = os.path.dirname(source)
        weight_map = {k: os.path.join(base, v) for k, v in weight_map.items()}
        return weight_map, sorted(set(weight_map.values()))
    return None, [source]


def resolve_tensor_locations(
    source: Union[str, Sequence[str]],
    names: Optional[Iterable[str]] = None,
    predicate: Optional[Callable[[str], bool]] = None,
) -> Dict[str, TensorLocation]:
    """Find tensors by exact ``names`` or ``predicate(name)`` across a checkpoint, reading headers only."""
    weight_map, files = _checkpoint_files(source)
    wanted = set(names) if names is not None else None
    if weight_map is not None:
        files = sorted({
            weight_map[k] for k in weight_map
            if (wanted is not None and k in wanted) or (predicate is not None and predicate(k))
        })
    out = {}
    for path in files:
        header, data_start = read_safetensors_header(path)
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if not ((wanted is not None and name in wanted) or (predicate is not None and predicate(name))):
                continue
            begin, end = (int(x) for x in meta["data_offsets"])
            if meta.get("dtype") not in _ST_DTYPES or not 0 <= begin <= end:
                raise ValueError(f"Unsloth: {path} has an invalid safetensors entry for {name}: {meta}.")
            shape = [int(x) for x in meta["shape"]]
            numel = 1
            for x in shape:
                if x < 0:
                    raise ValueError(f"Unsloth: {path} has a negative dimension for {name}.")
                numel *= x
            if numel * _ST_DTYPES[meta["dtype"]][1] != end - begin:
                raise ValueError(f"Unsloth: {path}: {name} spans {end - begin} bytes, its shape and dtype need "
                                 f"{numel * _ST_DTYPES[meta['dtype']][1]}.")
            out[name] = TensorLocation(
                path=os.path.realpath(path),
                name=name,
                dtype=meta["dtype"],
                shape=tuple(int(x) for x in meta["shape"]),
                offset=data_start + int(begin),
                nbytes=int(end) - int(begin),
                source_path=os.path.abspath(path),
            )
    if wanted is not None:
        missing = wanted - set(out)
        if missing:
            raise KeyError(f"Unsloth: frozen table tensors not found in checkpoint: {sorted(missing)[:4]}")
    return out


# ----------------------------------------------------------------------------------------------
# GGUF tables: a quantized tensor of a GGUF file read row by row (blocks never span rows)
# ----------------------------------------------------------------------------------------------
_GGUF_MAGIC = b"GGUF"
_GGUF_PREFIX = "GGUF_"  # TensorLocation.dtype of a GGUF tensor: "GGUF_" + ggml type name
# ggml type 43 as 33-byte [e8m0 scale, 32 x e4m3] blocks (DeepSeek-V4.1 engram), not plain F8_E4M3: span tells them apart.
_GGUF_F8_E4M3_B32 = _GGUF_PREFIX + "F8_E4M3_B32"
# value type -> struct format of a scalar; 8 = string, 9 = array
_GGUF_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_GGUF_MAX_STRING = 1 << 30


class _GgufCursor:
    def __init__(self, f):
        self.f = f
        self.pos = 0

    def read(self, n: int) -> bytes:
        raw = self.f.read(n)
        if len(raw) != n:
            raise ValueError("Unsloth: truncated GGUF header.")
        self.pos += n
        return raw

    def unpack(self, fmt: str):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        n = self.unpack("<Q")
        if n > _GGUF_MAX_STRING:
            raise ValueError(f"Unsloth: implausible GGUF string length {n}.")
        return self.read(n).decode("utf-8", errors="replace")

    def skip_value(self, vtype: int, keep: bool):
        if vtype in _GGUF_SCALARS:
            return self.unpack(_GGUF_SCALARS[vtype])
        if vtype == 8:
            return self.string()
        if vtype != 9:
            raise ValueError(f"Unsloth: unknown GGUF value type {vtype}.")
        item, n = self.unpack("<I"), self.unpack("<Q")
        if item in _GGUF_SCALARS and not keep:
            self.read(n * struct.calcsize(_GGUF_SCALARS[item]))
            return None
        values = [self.skip_value(item, keep) for _ in range(n)]
        return values if keep else None


def read_gguf_header(path: str, keep_keys: Optional[Iterable[str]] = None) -> Tuple[dict, List[dict], int]:
    """(metadata, tensor infos, absolute data offset) of one GGUF file, reading only its header. Metadata holds
    the scalar keys and the array keys named in ``keep_keys`` (vocabularies are skipped). Each tensor info is
    {"name", "ggml_type", "shape" (torch order, rows first), "offset" (absolute)}."""
    keep = set(keep_keys or ())
    with open(path, "rb") as f:
        cur = _GgufCursor(f)
        if cur.read(4) != _GGUF_MAGIC:
            raise ValueError(f"Unsloth: {path} is not a GGUF file.")
        version = cur.unpack("<I")
        if version < 2:
            raise ValueError(f"Unsloth: {path} is GGUF version {version}; only version 2 and later are read.")
        n_tensors, n_kv = cur.unpack("<Q"), cur.unpack("<Q")
        metadata = {}
        for _ in range(n_kv):
            key = cur.string()
            vtype = cur.unpack("<I")
            value = cur.skip_value(vtype, keep=key in keep)
            if vtype != 9 or key in keep:
                metadata[key] = value
        infos = []
        for _ in range(n_tensors):
            name = cur.string()
            n_dims = cur.unpack("<I")
            if n_dims > 8:
                raise ValueError(f"Unsloth: {path}: tensor {name} has {n_dims} dimensions.")
            dims = [cur.unpack("<Q") for _ in range(n_dims)]
            ggml_type, offset = cur.unpack("<I"), cur.unpack("<Q")
            infos.append({"name": name, "ggml_type": int(ggml_type), "shape": tuple(int(d) for d in reversed(dims)),
                          "offset": int(offset)})
        align = int(metadata.get("general.alignment", 32) or 32)
        data_start = (cur.pos + align - 1) // align * align
    for info in infos:
        info["offset"] += data_start
    return metadata, infos, data_start


def resolve_gguf_tensor_locations(
    source: Union[str, Sequence[str]],
    names: Iterable[str],
) -> Dict[str, TensorLocation]:
    """GGUF tensors by name across one file or every shard of a split file, reading headers only. A location's
    dtype is ``"GGUF_<type>"`` (``GGUF_IQ4_NL``) and its shape is (rows, columns) in torch order."""
    from unsloth_zoo.gguf_kernels.formats import GGML_TYPE_NAMES, ggml_packed_bytes
    files = [str(x) for x in source] if isinstance(source, (list, tuple)) else [str(source)]
    wanted = set(names)
    out = {}
    for path in files:
        metadata, infos, _ = read_gguf_header(path)
        size = os.path.getsize(path)
        align = int(metadata.get("general.alignment", 32) or 32)
        ends = sorted({info["offset"] for info in infos} | {size})
        for info in infos:
            if info["name"] not in wanted:
                continue
            ggml_type, shape = info["ggml_type"], info["shape"]
            if ggml_type not in GGML_TYPE_NAMES:
                raise NotImplementedError(f"Unsloth: GGUF tensor {info['name']} has ggml type {ggml_type}, which "
                                          "the GGUF kernels cannot decode.")
            rows = 1
            for x in shape[:-1]:
                rows *= x
            nbytes = ggml_packed_bytes(ggml_type, shape)
            dtype = _GGUF_PREFIX + GGML_TYPE_NAMES[ggml_type]
            if info["offset"] + nbytes > size:
                raise ValueError(f"Unsloth: GGUF tensor {info['name']} extends past the end of {path}.")
            if ggml_type == 43 and int(shape[-1]) % 32 == 0:
                span = next((e for e in ends if e > info["offset"]), size) - info["offset"]
                dtype, nbytes = _gguf_f8_e4m3_layout(info["name"], path, rows, int(shape[-1]), span, align)
            out[info["name"]] = TensorLocation(
                path=os.path.realpath(path),
                name=info["name"],
                dtype=dtype,
                shape=(rows, int(shape[-1])),
                offset=info["offset"],
                nbytes=nbytes,
                source_path=os.path.abspath(path),
            )
    missing = wanted - set(out)
    if missing:
        raise KeyError(f"Unsloth: GGUF tensors not found: {sorted(missing)[:4]}")
    return out


def gguf_row_range(loc: TensorLocation, start: int, count: int) -> TensorLocation:
    """Rows [start, start + count) of a GGUF (or any row-major) tensor location, as a location of its own."""
    rows = loc.shape[0]
    if not 0 <= start <= start + count <= rows:
        raise ValueError(f"Unsloth: rows [{start}, {start + count}) are outside {loc.name} ({rows} rows).")
    row_bytes = loc.nbytes // rows if rows else 0
    return TensorLocation(
        path=loc.path,
        name=f"{loc.name}[{start}:{start + count}]",
        dtype=loc.dtype,
        shape=(count, *loc.shape[1:]),
        offset=loc.offset + start * row_bytes,
        nbytes=count * row_bytes,
        source_path=loc.source_path,
    )


def _gguf_type_of(st_dtype: str) -> Optional[int]:
    if not isinstance(st_dtype, str) or not st_dtype.startswith(_GGUF_PREFIX) or st_dtype == _GGUF_F8_E4M3_B32:
        return None
    from unsloth_zoo.gguf_kernels.formats import ggml_type_id
    return ggml_type_id(st_dtype[len(_GGUF_PREFIX):])


def _gguf_f8_e4m3_layout(name: str, path: str, rows: int, columns: int, span: int, align: int):
    """(dtype, nbytes) of a ggml type 43 tensor from the bytes the file gives it (``span``: up to the next tensor
    or the end of the file). A payload fits when it is no longer than the span and the span is no longer than the
    payload padded to the alignment. Type 43 is plain one-byte F8_E4M3 upstream, so plain wins whenever it fits;
    [e8m0, 32 x e4m3] blocks only when they fit and plain cannot (the 1/32 scale bytes are really there).
    A span that fits neither is refused."""
    plain, blocked = rows * columns, rows * (columns // 32) * 33
    pad = lambda n: (n + align - 1) // align * align  # noqa: E731
    if plain <= span <= pad(plain):
        return _GGUF_PREFIX + "F8_E4M3", plain
    if blocked <= span <= pad(blocked):
        return _GGUF_F8_E4M3_B32, blocked
    raise ValueError(
        f"Unsloth: GGUF tensor {name} in {path} is ggml type 43 with {span} bytes before the next tensor; plain "
        f"F8_E4M3 takes {plain} ({pad(plain)} aligned) and [e8m0, 32 x e4m3] blocks take {blocked} "
        f"({pad(blocked)} aligned), so its layout is neither."
    )


def _fp8_view_supported(device: torch.device) -> bool:
    # CUDA and CPU cast float8_e4m3fn natively; MPS (torch 2.10) and others may not, so they decode with bit math.
    return device.type in ("cuda", "cpu")


def _e4m3_bits_to_float(raw: torch.Tensor) -> torch.Tensor:
    """e4m3fn bytes to float32 with integer ops only (any device), bitwise equal to the native cast."""
    x = raw.to(torch.int32)
    mag = x & 0x7F
    e, m = mag >> 3, mag & 7
    normal = (((e + 120) << 23) | (m << 20)).view(torch.float32)
    value = torch.where(e == 0, m.float() * (2.0 ** -9), normal)
    value = torch.where((x & 0x80) != 0, -value, value)
    # NaN with the native cast's bits (sign | 0x7ff00000), so every code matches it bitwise.
    nan = (((x & 0x80) << 24) | 0x7FF00000).view(torch.float32)
    return torch.where(mag == 0x7F, nan, value)


# 2^(e - 127) per e8m0 byte; 0xff is NaN (OCP MX), not inf.
_E8M0_SCALE = torch.exp2(torch.arange(256, dtype=torch.float32) - 127.0)
_E8M0_SCALE[255] = float("nan")
_E8M0_SCALE_ON: Dict[torch.device, torch.Tensor] = {}


def _e8m0_scale(e8m0: torch.Tensor) -> torch.Tensor:
    table = _E8M0_SCALE_ON.get(e8m0.device)
    if table is None:
        table = _E8M0_SCALE_ON.setdefault(e8m0.device, _E8M0_SCALE.to(e8m0.device))
    return torch.take(table, e8m0.long()) if _fp8_view_supported(e8m0.device) else table[e8m0.long()]


def make_f8_e4m3_block32_decode(columns: int):
    columns = int(columns)
    if columns % 32:
        raise ValueError(f"Unsloth: F8_E4M3 block rows hold whole 32-value blocks, got a row of {columns}.")
    blocks = columns // 32

    def decode(planes: Dict[str, torch.Tensor], dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        (raw,) = planes.values()
        if raw.dim() != 2 or raw.shape[-1] != blocks * 33:
            raise ValueError(f"Unsloth: F8_E4M3 block rows of {columns} columns take {blocks * 33} bytes, got "
                             f"{tuple(raw.shape)}.")
        raw = raw.view(raw.shape[0], blocks, 33)
        scale = _e8m0_scale(raw[..., :1])
        if _fp8_view_supported(raw.device):
            values = raw[..., 1:].contiguous().view(torch.float8_e4m3fn).float()
        else:
            values = _e4m3_bits_to_float(raw[..., 1:])
        return (values * scale).reshape(raw.shape[0], columns).to(dtype or torch.float32)

    decode.ggml_type = 43
    decode.columns = columns
    decode.st_dtype = _GGUF_F8_E4M3_B32
    return decode


def _gguf_decode_for(st_dtype: str, columns: int):
    if st_dtype == _GGUF_F8_E4M3_B32:
        return make_f8_e4m3_block32_decode(columns)
    ggml_type = _gguf_type_of(st_dtype)
    return None if ggml_type is None else make_gguf_decode(ggml_type, columns)


def make_gguf_decode(ggml_type, columns: int):
    """Single plane of GGUF rows (any ggml type the GGUF kernels decode), dequantized per gathered row on the rows'
    device: the Triton dequantize kernel on GPU, the torch reference elsewhere. float32 unless ``dtype`` is given."""
    from unsloth_zoo.gguf_kernels import dequantize_gguf
    from unsloth_zoo.gguf_kernels.formats import GGML_TYPE_NAMES, ggml_row_bytes, ggml_type_id
    ggml_type = ggml_type_id(ggml_type)
    columns = int(columns)
    row_bytes = ggml_row_bytes(ggml_type, columns)

    def decode(planes: Dict[str, torch.Tensor], dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        (raw,) = planes.values()
        if raw.dim() != 2 or raw.shape[-1] != row_bytes:
            raise ValueError(f"Unsloth: {GGML_TYPE_NAMES[ggml_type]} rows of {columns} columns take {row_bytes} "
                             f"bytes, got {tuple(raw.shape)}.")
        target = dtype or torch.float32
        if raw.shape[0] == 0:
            return torch.empty((0, columns), dtype=target, device=raw.device)
        return dequantize_gguf(raw.contiguous(), ggml_type, (raw.shape[0], columns), target)

    decode.ggml_type = ggml_type
    decode.columns = columns
    decode.st_dtype = _GGUF_PREFIX + GGML_TYPE_NAMES[ggml_type]
    return decode


# ----------------------------------------------------------------------------------------------
# Mapped files (shared across tables, closed when the last table using them dies)
# ----------------------------------------------------------------------------------------------
_PAGE = mmap.PAGESIZE
_FILES_LOCK = threading.Lock()
_FILES: Dict[str, "_MappedFile"] = {}
# Finalizers can run in any allocation, even under _FILES_LOCK; queue releases, don't block.
_PENDING_RELEASES: List[List["_MappedFile"]] = []


def _madvise(mm: mmap.mmap, start: int, length: int, advice: int) -> bool:
    """madvise(2) on a page-aligned range; no-op where unsupported. Test hook."""
    fn = getattr(mm, "madvise", None)
    if fn is None or advice is None:
        return False
    try:
        fn(advice, start, length)
        return True
    except (OSError, ValueError):
        return False


def _aligned_range(offset: int, nbytes: int, file_size: int) -> Tuple[int, int]:
    start = (offset // _PAGE) * _PAGE
    end = min(((offset + nbytes + _PAGE - 1) // _PAGE) * _PAGE, file_size)
    return start, end - start


class _MappedFile:
    def __init__(self, path: str):
        self.path = path
        self.fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        try:
            st = os.fstat(self.fd)
            self.size = st.st_size
            self.identity = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
            self.mm = mmap.mmap(self.fd, self.size, access=mmap.ACCESS_READ) if self.size else None
        except BaseException:
            os.close(self.fd)
            raise
        self.refs = 0
        self._whole = None

    def region(self, offset: int, nbytes: int) -> torch.Tensor:
        """Zero-copy uint8 view of [offset, offset + nbytes) with a storage of its own: two shards of one file are
        not views of one shared storage (a save would treat them as tied and clone them)."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # read-only buffer: we never write to it
            return torch.frombuffer(self.mm, dtype=torch.uint8, count=nbytes, offset=offset)

    def whole(self) -> torch.Tensor:
        if self._whole is None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)  # read-only buffer: we never write to it
                self._whole = torch.frombuffer(self.mm, dtype=torch.uint8)
        return self._whole

    def close(self):
        # Never unmap explicitly (frombuffer tensors would dangle); the last tensor unmaps it.
        self._whole = None
        self.mm = None
        if self.fd is not None:
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = None


def _file_identity(path: str):
    st = os.stat(path)
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _acquire_file(path: str) -> _MappedFile:
    try:
        with _FILES_LOCK:
            f = _FILES.get(path)
            # Keyed by path, but a file replaced at that path (a new save) is a new mapping: never the old inode.
            if f is None or f.mm is None or f.identity != _file_identity(path):
                f = _FILES[path] = _MappedFile(path)
            f.refs += 1
            # After our reference is taken, so a release queued meanwhile cannot close the mapping we return.
            _drain_releases()
            return f
    finally:
        _try_drain_releases()


def _drain_releases():
    """Apply queued releases; the caller holds _FILES_LOCK."""
    while _PENDING_RELEASES:
        # The mappings themselves, not their paths: a file replaced at the same path is a different mapping.
        for f in _PENDING_RELEASES.pop():
            f.refs -= 1
            if f.refs <= 0:
                if _FILES.get(f.path) is f:
                    _FILES.pop(f.path, None)
                f.close()


def _try_drain_releases():
    # Recheck after unlocking: a release queued while we held the lock found it busy and left the drain to us.
    while _PENDING_RELEASES and _FILES_LOCK.acquire(blocking = False):
        try:
            _drain_releases()
        finally:
            _FILES_LOCK.release()


def _release_files(files: List["_MappedFile"]):
    # list.append is atomic, so this is safe from a finalizer. If the lock is busy, its holder drains the queue.
    _PENDING_RELEASES.append(list(files))
    _try_drain_releases()


# ----------------------------------------------------------------------------------------------
# Decoders
# ----------------------------------------------------------------------------------------------
def decode_bf16_rows(planes: Dict[str, torch.Tensor], dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Single plane of bf16 rows (Qwen4Exp n-gram table)."""
    (raw,) = planes.values()
    rows = raw.view(torch.bfloat16)
    return rows if dtype is None or dtype == rows.dtype else rows.to(dtype)


_FP8_ST_DTYPES = ("F8_E4M3", "F8_E5M2", "F8_E8M0")


def make_view_decode(st_dtype: str):
    """Single plane of rows stored as safetensors dtype ``st_dtype`` (BF16 / F16 / F32 ...), cast on request."""
    if st_dtype in _FP8_ST_DTYPES:
        # Raw fp8 values are not the table: cast as they are, every row is off by the checkpoint's scale.
        raise ValueError(f"Unsloth: a {st_dtype} table needs its scale to decode; use make_fp8_tensor_scaled_decode.")
    torch_dtype = _ST_DTYPES[st_dtype][0]

    def decode(planes: Dict[str, torch.Tensor], dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        (raw,) = planes.values()
        rows = raw.view(torch_dtype)
        return rows if dtype is None or dtype == rows.dtype else rows.to(dtype)

    decode.st_dtype = st_dtype
    return decode


def make_fp8_tensor_scaled_decode(st_dtype: str, scale: torch.Tensor):
    """fp8 rows times one per-tensor ``scale``, matching transformers' ``FP8Embedding.forward``."""
    torch_dtype = _ST_DTYPES[st_dtype][0]
    if st_dtype not in _FP8_ST_DTYPES or scale.numel() != 1:
        raise ValueError(f"Unsloth: a per-tensor scaled table needs fp8 rows and one scale, got {st_dtype} and "
                         f"{tuple(scale.shape)}.")
    scale = scale.detach().reshape(1).clone()
    on_device = {}

    def decode(planes: Dict[str, torch.Tensor], dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        # The scale in the lookup's dtype, as transformers casts the model's weight_scale to the load dtype.
        (raw,) = planes.values()
        target = dtype or scale.dtype
        s = on_device.get((raw.device, target))
        if s is None:
            s = on_device[(raw.device, target)] = scale.to(device=raw.device, dtype=target)
        return raw.view(torch_dtype).to(target) * s

    decode.st_dtype = st_dtype
    decode.scale = scale
    return decode


def make_fp8_block_decode(block_size: int = 32, weight_plane: str = "weight", scale_plane: str = "scale"):
    """fp8 e4m3 rows times per-block e8m0 scales, exactly DeepseekV41EngramEmbedding.forward:
    ``values.float().unflatten(-1, (-1, block)) * scales.float().unsqueeze(-1)`` (float32 result)."""

    # e8m0 is needed only for raw e8m0 scales; fp32-widened scales decode on any torch with float8_e4m3fn.
    if not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError("Unsloth: this torch has no float8_e4m3fn, needed to decode an fp8 table.")

    def decode(planes: Dict[str, torch.Tensor], dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        values = planes[weight_plane].view(torch.float8_e4m3fn)
        scales = planes[scale_plane]
        # e8m0 bytes or fp32 powers of two (no F8_E8M0 in transformers); split by bytes per row
        if scales.dtype == torch.uint8 and values.shape[-1] and scales.shape[-1] == 4 * (values.shape[-1] // block_size):
            scales = scales.view(torch.float32)
        elif not (scales.is_floating_point() and scales.element_size() > 1):
            if not hasattr(torch, "float8_e8m0fnu"):
                raise RuntimeError(
                    "Unsloth: this torch has no float8_e8m0fnu, needed for raw e8m0 table scales; use a checkpoint "
                    "with fp32-widened scales (Unsloth's converted DeepSeek-V4.1) or a newer torch."
                )
            scales = scales.view(torch.float8_e8m0fnu)
        scales = scales.float()
        out = values.float().unflatten(-1, (-1, block_size)) * scales.unsqueeze(-1)
        out = out.flatten(-2)
        return out if dtype is None or dtype == out.dtype else out.to(dtype)

    decode.block_size = block_size
    return decode


_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def make_fp4_block_decode(block_size: int = 32, weight_plane: str = "weight", scale_plane: str = "scale"):
    """MXFP4 rows (two e2m1 values per byte, the low four bits first) times per-block e8m0 scales, float32 result."""
    values = torch.tensor(_E2M1_VALUES + tuple(-v for v in _E2M1_VALUES), dtype=torch.float32)
    byte = torch.arange(256)
    pairs = torch.stack([values[byte & 15], values[byte >> 4]], -1)
    on = {}

    def decode(planes: Dict[str, torch.Tensor], dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        codes = planes[weight_plane]
        table = on.get(codes.device)
        if table is None:
            table = on[codes.device] = pairs.to(codes.device)
        out = table[codes.view(torch.uint8).long()].flatten(-2)
        scales = _e8m0_scale(planes[scale_plane].view(torch.uint8))
        out = (out.unflatten(-1, (-1, block_size)) * scales.unsqueeze(-1)).flatten(-2)
        return out if dtype is None or dtype == out.dtype else out.to(dtype)

    decode.block_size = block_size
    return decode


# ----------------------------------------------------------------------------------------------
# Mode
# ----------------------------------------------------------------------------------------------
_MODES = ("auto", "disk", "ram", "gpu")


def _available_host_bytes() -> int:
    # psutil capped by an enforcing cgroup limit (a container's RAM, not the host's); works on Windows and macOS.
    try:
        from unsloth_zoo.memory_budget import host_memory_bytes
        return int(host_memory_bytes()[1])
    except Exception:
        pass
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return 0


_SAVE_FOLDER = contextvars.ContextVar("_unsloth_frozen_table_save_folder", default=None)


@contextmanager
def decoded_tables_beside(folder):
    token = _SAVE_FOLDER.set(os.fspath(folder) if folder else None)
    try:
        yield
    finally:
        _SAVE_FOLDER.reset(token)


def _decoded_table_folder(nbytes: int) -> Optional[str]:
    folder, available = _SAVE_FOLDER.get(), _available_host_bytes()
    if nbytes <= _SMALL_TABLE_BYTES or folder is None or not available or nbytes <= 0.5 * available:
        return None
    os.makedirs(folder, exist_ok=True)
    free = shutil.disk_usage(folder).free
    if free < 2 * nbytes:
        if nbytes <= 0.9 * available:
            return None
        raise RuntimeError(
            f"Unsloth: saving this model decodes a lookup table of {nbytes / 2**30:.0f} GiB. That needs "
            f"{2 * nbytes / 2**30:.0f} GiB of free disk space in {folder} (half of it only during the save), and "
            f"{free / 2**30:.0f} GiB are free. Save the LoRA adapter instead, or save to a larger disk.")
    return folder


def decoded_table_buffer(shape, dtype) -> torch.Tensor:
    """Uninitialized CPU tensor; if over half the free RAM, a mapped and already-deleted file (its pages can leave RAM)."""
    shape = tuple(int(d) for d in shape)
    nbytes = int(np.prod(shape, dtype=np.int64)) * torch.empty((), dtype=dtype).element_size()
    folder = _decoded_table_folder(nbytes)
    if folder is None:
        return torch.empty(shape, dtype=dtype)
    try:
        with tempfile.TemporaryFile(dir=folder, prefix=".unsloth_table_") as f:
            f.truncate(nbytes)
            mapped = mmap.mmap(f.fileno(), nbytes)
    except OSError as e:  # some network / FUSE folders cannot be mapped
        if nbytes > 0.9 * _available_host_bytes():
            raise RuntimeError(
                f"Unsloth: a lookup table of {nbytes / 2**30:.0f} GiB does not fit in the RAM and {folder} cannot hold "
                f"it in a mapped file ({e}). Save to a local disk instead.") from e
        return torch.empty(shape, dtype=dtype)
    return torch.frombuffer(mapped, dtype=dtype).view(shape)


_SMALL_TABLE_BYTES = 256 << 20
_READ_CHUNK_BYTES = 64 << 10
_READ_POOL = [None, 0]
_READ_POOL_LOCK = threading.Lock()


def _reset_read_pool_in_child():
    # A forked child inherits dead workers and maybe a lock held by another parent thread.
    global _READ_POOL_LOCK
    _READ_POOL_LOCK = threading.Lock()
    _READ_POOL[:] = [None, 0]


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_read_pool_in_child)


def _run_all(pool: ThreadPoolExecutor, fn, items):
    """Run fn over items on pool, returning only once every submitted item finished, even when a submit raises:
    callers reuse or unmap the buffers a running item still writes."""
    futures = []
    try:
        for item in items:
            futures.append(pool.submit(fn, item))
    finally:
        wait(futures)
    for f in futures:
        f.result()


def _read_pool(threads: int) -> ThreadPoolExecutor:
    with _READ_POOL_LOCK:
        if _READ_POOL[0] is None or _READ_POOL[1] < threads:
            # Never shut down a replaced pool: another thread may still be reading it.
            _READ_POOL[:] = [ThreadPoolExecutor(max_workers=threads, thread_name_prefix="unsloth_frozen_read"), threads]
        return _READ_POOL[0]
# Stores resolved to "ram": their prefetched pages are reclaimable page cache, which free RAM does not subtract.
_RAM_STORES = weakref.WeakSet()
_PROMOTE_LOCK = threading.Lock()


# Rows per read-ahead task, and tasks at a time: the drive sees this many reads at once.
_AHEAD_ROWS = 128
_AHEAD_THREADS = 32
# Rows read ahead are kept until this many newer bytes were: the page cache drops 4 KB pages first when RAM is short.
_AHEAD_KEEP_BYTES = 256 << 20
_AHEAD_POOLS: list = [None, None]


def _reset_ahead_pools_in_child():
    _AHEAD_POOLS[:] = [None, None]


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_ahead_pools_in_child)


class _ReadAhead:
    """The rows of one later batch: sorted unique ids, and per plane their bytes once ``done``."""

    def __init__(self, ids):
        self.ids, self.rows, self.done, self.pid = ids, None, threading.Event(), os.getpid()


def _ahead_pool(readers: bool = True) -> ThreadPoolExecutor:
    """The read-ahead's readers, or the one thread that hashes a batch's ids and waits for them."""
    with _READ_POOL_LOCK:
        i = 0 if readers else 1
        if _AHEAD_POOLS[i] is None:
            _AHEAD_POOLS[i] = ThreadPoolExecutor(
                max_workers=_AHEAD_THREADS if readers else 1, thread_name_prefix="unsloth_frozen_ahead")
        return _AHEAD_POOLS[i]


def _host_claims() -> Optional[int]:
    """Host RAM already promised: bound "ram" tables, plus layers an offload_layers load has still to move to host
    RAM. None while such a load has not sized itself yet."""
    claimed = sum(int(s.nbytes) for s in list(_RAM_STORES))
    swap = sys.modules.get("unsloth_zoo.block_swap")
    to_come = getattr(swap, "host_bytes_to_come", None)
    if to_come is not None:
        try:
            more = to_come()
        except Exception:
            more = 0
        if more is None:
            return None
        claimed += int(more)
    return claimed


def resolve_frozen_table_mode(table_bytes: int, device: Optional[torch.device] = None, mode: Optional[str] = None) -> str:
    mode = (mode or os.environ.get("UNSLOTH_FROZEN_TABLE", "auto")).strip().lower()
    if mode not in _MODES:
        raise ValueError(f"Unsloth: UNSLOTH_FROZEN_TABLE must be one of {_MODES}, got {mode!r}.")
    if mode != "auto":
        return mode
    # A small table is an ordinary embedding on any backend (tiny and test models).
    if table_bytes <= _SMALL_TABLE_BYTES:
        return "gpu"
    try:
        if torch.cuda.is_available() and (device is None or getattr(device, "type", None) == "cuda"):
            dev = device
            free, _ = torch.cuda.mem_get_info(dev)
            if table_bytes < 0.05 * free:
                return "gpu"
    except Exception:
        pass
    claimed = _host_claims()
    if claimed is not None and table_bytes + claimed < 0.5 * _available_host_bytes():
        return "ram"
    return "disk"


# ----------------------------------------------------------------------------------------------
# Store
# ----------------------------------------------------------------------------------------------
@dataclass
class _Shard:
    file: _MappedFile
    offset: int
    rows: int
    row_start: int
    view: Optional[torch.Tensor]  # uint8 [rows, row_bytes] zero-copy view of the mapping


class _Plane:
    def __init__(self, name: str, locations: Sequence[TensorLocation]):
        if not locations:
            raise ValueError(f"Unsloth: frozen table plane {name!r} has no tensors.")
        self.name = name
        self.st_dtype = locations[0].dtype
        cols = locations[0].shape[1:]
        for loc in locations:
            if loc.dtype != self.st_dtype or loc.shape[1:] != cols:
                raise ValueError(
                    f"Unsloth: frozen table plane {name!r} mixes dtypes/shapes "
                    f"({loc.name}: {loc.dtype} {loc.shape} vs {self.st_dtype} {cols})."
                )
            if loc.shape[0] and loc.nbytes % loc.shape[0]:
                raise ValueError(f"Unsloth: {loc.name} size is not a whole number of rows.")
        self.cols = cols
        width = 1
        for x in cols:
            width *= int(x)
        self.row_bytes = width * _ST_DTYPES[self.st_dtype][1] if self.st_dtype in _ST_DTYPES else \
            next((loc.nbytes // loc.shape[0] for loc in locations if loc.shape[0]), 0)
        self.locations = list(locations)
        self.shards: List[_Shard] = []
        self.num_rows = sum(loc.shape[0] for loc in locations)
        self.starts = None


class FrozenTableStore:
    """Read-only row table made of one or more planes (same row count), each a list of row shards
    in safetensors files. ``gather(ids)`` returns decoded rows on ``ids.device``."""

    def __init__(
        self,
        planes: Dict[str, Sequence[TensorLocation]],
        decode: Optional[Callable] = None,
        mode: Optional[str] = None,
        reader: Optional[str] = None,
        device: Optional[torch.device] = None,
        pread_threads: Optional[int] = None,
        name: str = "table",
    ):
        self.name = name
        self.planes = {k: _Plane(k, v) for k, v in planes.items()}
        rows = {p.num_rows for p in self.planes.values()}
        if len(rows) != 1:
            raise ValueError(f"Unsloth: frozen table planes disagree on row count: { {k: p.num_rows for k, p in self.planes.items()} }")
        self.num_rows = rows.pop()
        self.row_bytes = sum(p.row_bytes for p in self.planes.values())
        self.nbytes = self.num_rows * self.row_bytes
        if decode is None:
            # One plane: view it in the checkpoint's own dtype (an fp16 or fp32 table must not be read as bf16).
            if len(self.planes) != 1:
                raise ValueError(f"Unsloth: frozen table {name} has {len(self.planes)} planes and needs a decoder.")
            (only,) = self.planes.values()
            gguf_decode = _gguf_decode_for(only.st_dtype, only.cols[-1])
            if gguf_decode is not None:
                decode = gguf_decode
            elif only.st_dtype not in _ST_DTYPES:
                raise ValueError(f"Unsloth: frozen table {name} has unsupported dtype {only.st_dtype}.")
            else:
                decode = make_view_decode(only.st_dtype)
        self.decode = decode
        self.mode = resolve_frozen_table_mode(self.nbytes, device, mode)
        # Auto mode put the table on disk only because an offload_layers load had not sized itself yet: the first
        # gather (after the load) decides again, so a table host RAM can hold is not read from disk for good.
        self._deferred = (
            self.mode == "disk" and (mode or os.environ.get("UNSLOTH_FROZEN_TABLE", "auto")).strip().lower() == "auto"
            and _host_claims() is None
        )
        if self.mode == "ram":
            _RAM_STORES.add(self)
        self.reader = (reader or os.environ.get("UNSLOTH_FROZEN_TABLE_READER", "mmap")).strip().lower()
        if self.reader not in ("mmap", "pread"):
            raise ValueError(f"Unsloth: UNSLOTH_FROZEN_TABLE_READER must be mmap or pread, got {self.reader!r}.")
        if self.reader == "pread" and not hasattr(os, "pread"):
            self.reader = "mmap"
        self.pread_threads = pread_threads or int(os.environ.get("UNSLOTH_FROZEN_TABLE_THREADS", "0")) or min(32, (os.cpu_count() or 4) * 2)
        self._pool = None
        self.read_threads = max(1, int(os.environ.get("UNSLOTH_FROZEN_TABLE_READ_THREADS", "0") or 0) or 32)  # I/O queue depth, not cores
        self._staging: Dict[Tuple[str, torch.device], torch.Tensor] = {}
        self._staging_event = None
        self._staging_lock = threading.Lock()
        self._device_planes: Dict[str, torch.Tensor] = {}
        self._ahead: Tuple[_ReadAhead, ...] = ()
        self.madvise_calls: List[Tuple[str, int, int, int]] = []

        paths, files = [], []
        try:
            for plane in self.planes.values():
                row = 0
                starts = []
                for loc in plane.locations:
                    f = _acquire_file(loc.path)
                    paths.append(loc.path)
                    files.append(f)
                    if loc.offset + loc.nbytes > f.size:
                        raise ValueError(f"Unsloth: {loc.name} extends past the end of {loc.path}.")
                    view = f.region(loc.offset, loc.nbytes).view(loc.shape[0], plane.row_bytes) if loc.shape[0] else None
                    plane.shards.append(_Shard(f, loc.offset, loc.shape[0], row, view))
                    starts.append(row)
                    row += loc.shape[0]
                plane.starts = torch.tensor(starts, dtype=torch.int64)
        except Exception:
            _release_files(files)
            raise
        self._paths = paths
        self._finalizer = weakref.finalize(self, _release_files, list(files))
        try:
            self._advise()
            if self.mode == "gpu":
                self._materialize(device)
        except Exception:
            self.close()
            raise

    # -- construction helpers ------------------------------------------------------------------
    @classmethod
    def from_checkpoint(
        cls,
        source: Union[str, Sequence[str]],
        plane_tensor_names: Dict[str, Sequence[str]],
        **kwargs,
    ) -> "FrozenTableStore":
        """``plane_tensor_names`` = {plane: [tensor names in row order]}."""
        names = [n for v in plane_tensor_names.values() for n in v]
        locs = resolve_tensor_locations(source, names=names)
        return cls({p: [locs[n] for n in v] for p, v in plane_tensor_names.items()}, **kwargs)

    @classmethod
    def from_gguf(
        cls,
        source: Union[str, Sequence[str]],
        tensor_name: str,
        row_start: int = 0,
        num_rows: Optional[int] = None,
        **kwargs,
    ) -> "FrozenTableStore":
        """Rows [row_start, row_start + num_rows) of the GGUF tensor ``tensor_name`` (one file, or every shard of a
        split file), left packed on disk and dequantized per gathered row (``make_gguf_decode``)."""
        loc = resolve_gguf_tensor_locations(source, [tensor_name])[tensor_name]
        if num_rows is None:
            num_rows = loc.shape[0] - row_start
        loc = gguf_row_range(loc, int(row_start), int(num_rows))
        kwargs.setdefault("decode", _gguf_decode_for(loc.dtype, loc.shape[-1]))
        kwargs.setdefault("name", tensor_name)
        return cls({"weight": [loc]}, **kwargs)

    def close(self):
        _RAM_STORES.discard(self)
        stop = getattr(self, "_warm_stop", None)
        if stop is not None:
            stop.set()
        for p in self.planes.values():
            for s in p.shards:
                s.view = None
        self._device_planes.clear()
        self._staging.clear()
        self._ahead = ()
        if self._pool is not None:
            self._pool.shutdown(wait=True)   # no worker may still read a descriptor released below
            self._pool = None
        self._finalizer()

    def __deepcopy__(self, memo):
        return self  # read-only, shared

    def __reduce__(self):
        raise TypeError("Unsloth: FrozenTableStore maps checkpoint files and cannot be pickled; rebind after load.")

    def provenance(self) -> dict:
        """Cheap fingerprint of where the rows come from: per tensor name, dtype, shape, sampled sha256, fp8 scale.
        File sizes, header hashes and the revision are informational only (a repacked file keeps the rows)."""
        cached = getattr(self, "_provenance", None)
        if cached is not None:
            return cached
        files, tensors = {}, []
        for plane_name, plane in self.planes.items():
            # The mapped files, not whatever the paths name now.
            for loc, shard in zip(plane.locations, plane.shards):
                base = os.path.basename(loc.source_path or loc.path)
                if base not in files:
                    files[base] = {"size": shard.file.size, "header_sha256": _header_sha256(shard.file)}
                tensors.append({
                    "name": loc.name, "plane": plane_name, "file": base, "dtype": loc.dtype,
                    "shape": list(loc.shape), "sample_sha256": _sample_sha256(shard.file, loc),
                })
        first = next(iter(self.planes.values())).locations[0]
        repo_id, revision = _hub_identity(first.source_path or first.path)
        self._provenance = {
            "name": self.name, "num_rows": self.num_rows, "repo_id": repo_id, "revision": revision,
            "files": files, "tensors": tensors,
        }
        scale = getattr(self.decode, "scale", None)
        if isinstance(scale, torch.Tensor):
            self._provenance["decode_scale"] = {
                "dtype": str(scale.dtype).replace("torch.", ""), "values": scale.reshape(-1).double().tolist(),
            }
        return self._provenance

    def __repr__(self):
        planes = ", ".join(f"{k}:{p.st_dtype}x{p.row_bytes}B/{len(p.shards)} shards" for k, p in self.planes.items())
        return f"FrozenTableStore({self.name}, rows={self.num_rows}, {planes}, mode={self.mode}, reader={self.reader})"

    def _promote_deferred(self):
        """Re-run the auto RAM check deferred at construction, once the offload load's host bytes are known."""
        with _PROMOTE_LOCK:
            if not self._deferred:
                return
            claimed = _host_claims()
            if claimed is None:
                return  # still loading: ask again at the next gather
            self._deferred = False
            if self.mode == "disk" and self.nbytes + claimed < 0.5 * _available_host_bytes():
                self.mode = "ram"
                _RAM_STORES.add(self)
                _bump(promoted_to_ram=1)
                self._advise()

    # -- paging advice -------------------------------------------------------------------------
    def _advise(self):
        rand = getattr(mmap, "MADV_RANDOM", None)
        willneed = getattr(mmap, "MADV_WILLNEED", None)
        for plane in self.planes.values():
            for s in plane.shards:
                if s.rows == 0 or s.file.mm is None:
                    continue
                start, length = _aligned_range(s.offset, s.rows * plane.row_bytes, s.file.size)
                if self.mode in ("disk", "ram") and _madvise(s.file.mm, start, length, rand):
                    self.madvise_calls.append((s.file.path, start, length, rand))
                if self.mode == "ram":
                    chunk = 256 * 1024 * 1024
                    for off in range(start, start + length, chunk):
                        n = min(chunk, start + length - off)
                        if _madvise(s.file.mm, off, n, willneed):
                            self.madvise_calls.append((s.file.path, off, n, willneed))
        if self.mode == "ram":
            self._warm_page_cache()

    def _warm_page_cache(self):
        """Read a "ram" table into the page cache sequentially: MADV_WILLNEED is only a hint, ignored on some
        filesystems (Colab's overlay), so early steps would fault gathered rows in one page at a time.
        ``UNSLOTH_FROZEN_TABLE_WARM``: ``background`` (default), ``sync`` or ``0`` (MADV_WILLNEED only)."""
        how = os.environ.get("UNSLOTH_FROZEN_TABLE_WARM", "background").strip().lower()
        if how in ("0", "off", "false", "none") or not hasattr(os, "pread"):
            return
        ranges = []
        for plane in self.planes.values():
            for s in plane.shards:
                if s.rows and s.file.fd is not None:
                    start, length = _aligned_range(s.offset, s.rows * plane.row_bytes, s.file.size)
                    ranges.append((s.file, start, length))
        if not ranges:
            return
        try:
            threads = max(1, int(os.environ.get("UNSLOTH_FROZEN_TABLE_WARM_THREADS", "4") or 4))
        except ValueError:
            threads = 4
        # Own descriptors: close() may release the shared ones (and the numbers be reused) mid read.
        fds = {}
        try:
            for f, _, _ in ranges:
                if f not in fds:
                    fds[f] = os.dup(f.fd)
        except OSError:  # out of descriptors: the warm-up is only an optimisation
            for fd in fds.values():
                os.close(fd)
            return
        # Each pread allocates a chunk-sized bytes that glibc keeps resident: 16 MiB held ~64 MiB anon per process.
        chunk = 1024 * 1024
        jobs = iter([(fds[f], min(chunk, start + length - off), off) for f, start, length in ranges
                     for off in range(start, start + length, chunk)])
        self.warm_stats = stats = {"bytes": sum(r[2] for r in ranges), "done": 0, "seconds": None, "how": how}
        self._warm_stop = stop = threading.Event()
        weakref.finalize(self, stop.set)
        lock = threading.Lock()

        def worker():
            while not stop.is_set():
                with lock:
                    job = next(jobs, None)
                if job is None:
                    return
                try:
                    n = len(os.pread(*job))
                except OSError:
                    n = 0
                with lock:
                    stats["done"] += n

        def close_fds():
            for fd in fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass

        def run():
            # Daemon workers, not a ThreadPoolExecutor: interpreter exit must not wait for the whole table.
            t0 = time.perf_counter()
            started = []
            try:
                for _ in range(threads):
                    w = threading.Thread(target=worker, name="unsloth-table-warm", daemon=True)
                    w.start()
                    started.append(w)
            except Exception as e:   # no thread to spare: demand reads take over (the warm-up is an optimisation)
                stop.set()
                stats["error"] = f"{type(e).__name__}: {e}"
            finally:
                # Started workers may still be inside pread on these descriptors: close them only after they left.
                for w in started:
                    w.join()
                stop.set()
                close_fds()
                stats["seconds"] = time.perf_counter() - t0

        if how == "sync":
            run()
            return
        try:
            threading.Thread(target=run, name="unsloth-table-warm", daemon=True).start()
        except Exception as e:
            stop.set()
            close_fds()
            stats["error"] = f"{type(e).__name__}: {e}"

    def _materialize(self, device):
        if device is None:
            device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        for name, plane in self.planes.items():
            out = torch.empty((self.num_rows, plane.row_bytes), dtype=torch.uint8, device=device)
            for s in plane.shards:
                if s.rows:
                    out[s.row_start: s.row_start + s.rows].copy_(s.view)
            self._device_planes[name] = out

    # -- gather --------------------------------------------------------------------------------
    def _staging_buffer(self, plane: _Plane, rows: int, pin: bool) -> torch.Tensor:
        if not pin:
            return torch.empty((rows, plane.row_bytes), dtype=torch.uint8)
        if self._staging_event is not None:
            self._staging_event.synchronize()  # previous H2D out of this buffer has finished
        key = (plane.name, pin)
        buf = self._staging.get(key)
        if buf is None or buf.shape[0] < rows:
            buf = torch.empty((max(rows, 1) * 5 // 4 + 1, plane.row_bytes), dtype=torch.uint8, pin_memory=True)
            self._staging[key] = buf
        return buf[:rows]

    def _segments(self, plane: _Plane, uniq: torch.Tensor):
        """Split sorted unique ids into (shard, local ids, out slice) without Python per-row work."""
        cuts = torch.searchsorted(uniq, plane.starts).tolist() + [uniq.numel()]
        for i, s in enumerate(plane.shards):
            a, b = cuts[i], cuts[i + 1]
            if b > a:
                yield s, uniq[a:b] - s.row_start, a, b

    @staticmethod
    def _drive_is_read(segments) -> bool:
        """Whether rows spread over ``segments`` come from the drive: threads only slow down cached ones."""
        some = segments[::-(-len(segments) // 8)]
        t0 = time.perf_counter()
        for s, local, a, b in some:
            np.take(s.view.numpy(), local[::-(-(b - a) * len(some) // 8)].numpy(), axis=0)
        return time.perf_counter() - t0 > 1e-4

    def _read_mmap(self, plane: _Plane, uniq: torch.Tensor, out: torch.Tensor):
        step = max(64, _READ_CHUNK_BYTES // max(1, plane.row_bytes))
        segments = list(self._segments(plane, uniq))
        few = max(8, uniq.numel() // self.read_threads)
        if self.mode == "disk" and few < step and self._drive_is_read(segments):
            step = few  # still one read per thread at once
        n = min(self.read_threads, sum(-(-(b - a) // step) for _, _, a, b in segments))
        # Every caller of this store shares read_threads readers (two gathers at once would otherwise double them).
        # Keyed by pid: a forked child must not inherit slots (or the semaphore's lock) held by parent threads.
        pid = os.getpid()
        owned = self.__dict__.get("_read_slots")
        if owned is None:
            owned = self.__dict__.setdefault("_read_slots", (pid, threading.BoundedSemaphore(self.read_threads)))
        if owned[0] != pid:
            owned = self.__dict__["_read_slots"] = (pid, threading.BoundedSemaphore(self.read_threads))
        slots = owned[1]
        # After a worker failed to start, read inline: each failed submit leaves a queued item behind.
        # numpy.take like the workers: index_select(out=) refuses inference-mode staging outside inference mode.
        if n <= 1 or (self.mode == "ram" and uniq.numel() <= step) or getattr(self, "_read_submit_failed", False):
            for s, local, a, b in segments:
                with slots:
                    source, ids, dst = s.view.numpy(), local.numpy(), out[a:b].numpy()
                    # NumPy buffers take's output with its default bounds-checking mode.
                    for lo in range(0, b - a, step):
                        hi = min(lo + step, b - a)
                        np.take(source, ids[lo:hi], axis=0, out=dst[lo:hi])
            return
        tasks = []
        for s, local, a, b in segments:
            for lo in range(0, b - a, step):
                hi = min(lo + step, b - a)
                tasks.append((s.view, local[lo:hi], out[a + lo: a + hi]))
        # numpy.take, not index_select: single-threaded and GIL-free; index_select spawned ~1000 OpenMP threads.
        # Late or submit-failed workers find no tasks left and never write into out after we return.
        cond = threading.Condition()
        pending = iter(tasks)
        state = {"active": 0, "error": None, "closed": False}

        def drain(worker=True):
            # Only pool workers are counted: the cleanup below runs on the calling thread, so the caller's own reads
            # are over by then, and a signal (delivered to the caller only) can never strand an uncounted release.
            while True:
                with cond:
                    task = None if state["closed"] or state["error"] is not None else next(pending, None)
                    if task is None:
                        return
                    if worker:
                        state["active"] += 1
                try:
                    with slots:
                        np.take(task[0].numpy(), task[1].numpy(), axis=0, out=task[2].numpy())
                except BaseException as exception:
                    with cond:
                        if state["error"] is None:
                            state["error"] = exception
                finally:
                    if worker:
                        with cond:
                            state["active"] -= 1
                            cond.notify_all()

        pool = _read_pool(self.read_threads)
        try:
            for _ in range(n - 1):
                try:
                    pool.submit(drain)
                except RuntimeError:
                    self._read_submit_failed = True
                    break
            drain(worker=False)
        finally:
            # Also on KeyboardInterrupt (in submit, a read or the wait): close the list, then wait out every read
            # in flight, so nothing writes into out (CUDA's reused pinned staging) once this returns or raises.
            interrupted = None
            with cond:
                state["closed"] = True
                while state["active"]:
                    try:
                        cond.wait()
                    except BaseException as exception:
                        interrupted = interrupted or exception
            error = state["error"]
        if interrupted is not None:
            raise interrupted
        if error is not None:
            raise error

    def _read_pread(self, plane: _Plane, uniq: torch.Tensor, out: torch.Tensor):
        rb = plane.row_bytes
        out_np = out.numpy()
        jobs = []
        for s, local, a, b in self._segments(plane, uniq):
            ids = local.tolist()
            run_start = 0
            for j in range(1, len(ids) + 1):
                if j == len(ids) or ids[j] != ids[j - 1] + 1:
                    jobs.append((s.file.fd, s.offset + ids[run_start] * rb, a + run_start, a + j))
                    run_start = j
        if not jobs:
            return

        def work(chunk):
            preadv = getattr(os, "preadv", None)
            for fd, off, lo, hi in chunk:
                view = memoryview(out_np[lo:hi]).cast("B")
                want = len(view)
                done = 0
                while done < want:
                    if preadv is not None:
                        n = preadv(fd, [view[done:]], off + done)
                    else:
                        data = os.pread(fd, want - done, off + done)
                        n = len(data)
                        view[done: done + n] = data
                    if n <= 0:
                        raise OSError(f"Unsloth: short read from frozen table file at offset {off + done}.")
                    done += n

        n = min(self.pread_threads, len(jobs))
        if n <= 1:
            work(jobs)
            return
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=self.pread_threads, thread_name_prefix="unsloth_frozen_table")
        step = (len(jobs) + n - 1) // n
        _run_all(self._pool, work, [jobs[i: i + step] for i in range(0, len(jobs), step)])

    def read_ahead(self, ids: torch.Tensor):
        """Read the rows of these CPU ids, so the lookup that needs them later does not wait for the drive. Any thread;
        it never takes the slots a lookup reads through."""
        if self._device_planes:
            return
        warm = getattr(self, "warm_stats", None)
        if warm is not None and warm["seconds"] is not None and "error" not in warm:
            return  # the whole table was read already
        uniq = torch.unique(ids.reshape(-1).long(), sorted=True)
        if uniq.numel() == 0 or int(uniq[0]) < 0 or int(uniq[-1]) >= self.num_rows:
            return
        room = _AHEAD_KEEP_BYTES - uniq.numel() * self.row_bytes
        if room < 0:
            return
        batch = _ReadAhead(uniq)
        kept = [batch]
        for old in self._ahead:  # newest first
            room -= old.ids.numel() * self.row_bytes
            if room < 0:
                break
            kept.append(old)
        self._ahead = tuple(kept)  # replaced, never changed: a lookup walks it without a lock
        try:
            rows, tasks = {}, []
            for name, plane in self.planes.items():
                out = rows[name] = torch.empty((uniq.numel(), plane.row_bytes), dtype=torch.uint8)
                for s, local, a, b in self._segments(plane, uniq):
                    tasks += [(s.view, *part) for part in zip(local.split(_AHEAD_ROWS), out[a:b].split(_AHEAD_ROWS))]
            # numpy.take as in _read_mmap: GIL-free, and the faults of each thread are one more read in the drive's queue.
            _run_all(_ahead_pool(), lambda task: np.take(
                task[0].numpy(), task[1].numpy(), axis=0, out=task[2].numpy()), tasks)
            batch.rows = rows
            _bump(read_ahead_rows=uniq.numel())
        finally:
            batch.done.set()

    def _rows_read_ahead(self, uniq: torch.Tensor):
        """(rows by plane, where each id of ``uniq`` is in them, which ids they lack) from the batch read ahead that
        holds most of ``uniq``, or None. A read of these rows still under way is waited for, not repeated."""
        for batch in self._ahead:
            if batch.pid != os.getpid():
                continue
            at = torch.searchsorted(batch.ids, uniq).clamp_(max=batch.ids.numel() - 1)
            lacks = batch.ids[at] != uniq
            if int(lacks.sum()) * 2 > uniq.numel():
                continue
            batch.done.wait()
            if batch.rows is not None:
                return batch.rows, at, lacks
        return None

    def gather_raw_unique(self, uniq_cpu: torch.Tensor, device: torch.device) -> Dict[str, torch.Tensor]:
        """Raw uint8 rows for sorted unique int64 CPU ids, on ``device``."""
        pin = device.type == "cuda" and torch.cuda.is_available()
        if not pin:
            return self._gather_raw_unique(uniq_cpu, device, False)
        # Pinned staging, shared by all callers, is owned until the copy event is recorded.
        with self._staging_lock:
            return self._gather_raw_unique(uniq_cpu, device, True)

    def _gather_raw_unique(self, uniq_cpu: torch.Tensor, device: torch.device, pin: bool) -> Dict[str, torch.Tensor]:
        out = {}
        ahead = self._rows_read_ahead(uniq_cpu) if self._ahead and not self._device_planes else None
        if ahead is not None:
            held, at, lacks = ahead
            missing = uniq_cpu[lacks]
            _bump(read_ahead_used=uniq_cpu.numel() - missing.numel())
        for name, plane in self.planes.items():
            if name in self._device_planes:
                dev_plane = self._device_planes[name]
                out[name] = dev_plane.index_select(0, uniq_cpu.to(dev_plane.device, non_blocking=True)).to(device)
                continue
            buf = self._staging_buffer(plane, uniq_cpu.numel(), pin)
            read = self._read_pread if self.reader == "pread" else self._read_mmap
            if ahead is None:
                read(plane, uniq_cpu, buf)
            else:
                np.take(held[name].numpy(), at.numpy(), axis=0, out=buf.numpy())
                if missing.numel():
                    rest = torch.empty((missing.numel(), plane.row_bytes), dtype=torch.uint8)
                    read(plane, missing, rest)
                    buf.numpy()[lacks.numpy()] = rest.numpy()
            out[name] = buf.to(device, non_blocking=True) if pin else (buf if device.type == "cpu" else buf.to(device))
        if pin:
            # Record on the destination card's stream; the current device may be another card.
            with torch.cuda.device(device):
                ev = torch.cuda.Event()
                ev.record(torch.cuda.current_stream(device))
            self._staging_event = ev
        return out

    def resident_on(self, device: torch.device) -> bool:
        """Move every plane to ``device`` (gpu mode): lookups then need no host ids or round trip."""
        device = torch.device(device)
        if device.index is None and device.type != "cpu":
            backend = getattr(torch, device.type, None)
            current = getattr(backend, "current_device", None)
            if callable(current) and getattr(backend, "is_available", lambda: False)():
                device = torch.device(device.type, current())
        dev = self._device_planes
        return len(dev) == len(self.planes) and len(dev) > 0 and all(t.device == device for t in dev.values())

    def _gather_resident(self, ids: torch.Tensor, flat: torch.Tensor, dtype: Optional[torch.dtype]) -> torch.Tensor:
        # No unique / .cpu() / int(): each blocks the host per lookup, stalling pipelines and compiled regions.
        # An out-of-range id is a device-side assert here; UNSLOTH_FROZEN_TABLE_CHECK_IDS=1 checks on the host.
        if flat.device.type == "cpu" or os.environ.get("UNSLOTH_FROZEN_TABLE_CHECK_IDS", "0") == "1":
            lo, hi = int(flat.min()), int(flat.max())
            if lo < 0 or hi >= self.num_rows:
                raise IndexError(f"Unsloth: frozen table id out of range [{lo}, {hi}] for {self.num_rows} rows.")
        raw = {name: plane.index_select(0, flat) for name, plane in self._device_planes.items()}
        rows = self.decode(raw, dtype)
        _bump(gathers=1, rows=flat.numel(), resident_gathers=1)
        return rows.reshape(*ids.shape, *rows.shape[1:])

    def gather(self, ids: torch.Tensor, dtype: Optional[torch.dtype] = None,
               host_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Rows for ``ids`` on ``ids.device``, shape ``ids.shape + row shape``; ``host_ids`` is an optional CPU copy.
        Out-of-range ids raise IndexError, except in gpu mode (device-side assert unless CHECK_IDS=1)."""
        if ids.is_floating_point() or ids.is_complex():
            raise TypeError("Unsloth: frozen table ids must be integers.")
        device = ids.device
        flat = ids.reshape(-1)  # widened to int64 where it is used: on the device only for a resident table
        if flat.numel() == 0:
            dec = self.decode({k: torch.empty((0, p.row_bytes), dtype=torch.uint8, device=device) for k, p in self.planes.items()}, dtype)
            return dec.reshape(*ids.shape, *dec.shape[1:])
        if self.resident_on(device):
            return self._gather_resident(ids, flat.long(), dtype)
        if getattr(self, "_deferred", False):
            self._promote_deferred()
        # One device-to-host copy; unique and the range check then run on the CPU (a device unique syncs twice).
        if host_ids is not None:
            if (
                not isinstance(host_ids, torch.Tensor) or host_ids.device.type != "cpu"
                or host_ids.is_floating_point() or host_ids.is_complex() or host_ids.dtype == torch.bool
                or tuple(host_ids.shape) != tuple(ids.shape)
            ):
                raise ValueError(
                    f"Unsloth: host_ids must be a CPU integer copy of ids {tuple(ids.shape)}, got "
                    f"{getattr(host_ids, 'dtype', type(host_ids))} {tuple(getattr(host_ids, 'shape', ()))} on "
                    f"{getattr(host_ids, 'device', '?')}."
                )
            host = host_ids.reshape(-1).long()
        else:
            host = (flat.cpu() if flat.device.type != "cpu" else flat).long()
        uniq_cpu, inv = torch.unique(host, sorted=True, return_inverse=True)
        lo, hi = int(uniq_cpu[0]), int(uniq_cpu[-1])
        if lo < 0 or hi >= self.num_rows:
            raise IndexError(f"Unsloth: frozen table id out of range [{lo}, {hi}] for {self.num_rows} rows.")
        raw = self.gather_raw_unique(uniq_cpu, device)
        rows = self.decode(raw, dtype)
        out = rows.index_select(0, inv.to(rows.device, non_blocking=True))
        _bump(gathers=1, rows=flat.numel(), unique_rows=uniq_cpu.numel(),
              bytes_read_est=0 if self._device_planes else uniq_cpu.numel() * self.row_bytes)
        return out.reshape(*ids.shape, *rows.shape[1:])


# ----------------------------------------------------------------------------------------------
# Module
# ----------------------------------------------------------------------------------------------
class UnslothFrozenTableEmbedding(nn.Module):
    """Parameter-free stand-in for a frozen ``nn.Embedding``: the table lives in a
    :class:`FrozenTableStore` kept as a plain attribute, so ``state_dict``, ``.to()``,
    ``named_parameters``, accelerate hooks, FSDP/DDP and optimizers never see it."""

    def __init__(self, num_embeddings: int, embedding_dim: int, dtype: Optional[torch.dtype] = None,
                 table_name: str = "", row_shape: Optional[Tuple[int, ...]] = None):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.row_shape = tuple(row_shape) if row_shape is not None else (self.embedding_dim,)
        self.table_dtype = dtype if dtype is not None else torch.get_default_dtype()
        self.table_name = table_name
        self.frozen_table_store: Optional[FrozenTableStore] = None
        # Most recent first: (ids, host snapshot, key, rows), at most memo_slots.
        self._memo: list = []
        self.memo_slots = _default_memo_slots()
        self._handle = _register_module(self)

    # Upstream reads weight.device to pick the lookup device; meta means not placed, ids stay.
    @property
    def weight(self) -> torch.Tensor:
        return torch.empty((self.num_embeddings, *self.row_shape), dtype=self.table_dtype, device="meta")

    @property
    def is_bound(self) -> bool:
        return self.frozen_table_store is not None

    def bind(self, store: FrozenTableStore):
        if store.num_rows != self.num_embeddings:
            raise ValueError(
                f"Unsloth: frozen table {self.table_name or ''} expects {self.num_embeddings} rows, "
                f"the checkpoint has {store.num_rows}."
            )
        dec = store.decode({k: torch.zeros((1, p.row_bytes), dtype=torch.uint8) for k, p in store.planes.items()}, None)
        if tuple(dec.shape[1:]) != tuple(self.row_shape):
            raise ValueError(
                f"Unsloth: frozen table {self.table_name or ''} rows decode to {tuple(dec.shape[1:])}, "
                f"expected {tuple(self.row_shape)}."
            )
        self.frozen_table_store = store
        self._memo = []
        return self

    def __deepcopy__(self, memo):
        # A copy is its own module for the lookup op (its own dtype, its own lifetime); the read-only store is shared.
        new = type(self).__new__(type(self))
        memo[id(self)] = new
        for k, v in self.__dict__.items():
            new.__dict__[k] = [] if k == "_memo" else copy.deepcopy(v, memo)
        new._handle = _register_module(new)
        return new

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        # The checkpoint tensors as zero-copy views of the mapped files, under their checkpoint names: a full save
        # (save_pretrained) streams them from the page cache into the new checkpoint, which loads back either way.
        store = self.frozen_table_store
        if store is None:
            return
        decoded = _decoded_export_name(self, full_save=_FULL_SAVE[0] > 0)
        if decoded:
            # Decoded rows: stored planes would reload unscaled, so a full save writes the decoded table; anything
            # else (adapter save) exports nothing rather than 2x the table in RAM.
            if _FULL_SAVE[0] > 0:
                destination[prefix + decoded] = self._decode_all()
            return
        export = getattr(self, "export_suffixes", None) or {}
        for plane in store.planes.values():
            torch_dtype = _ST_DTYPES[plane.st_dtype][0]
            names = getattr(self, "checkpoint_suffixes", {}).get(plane.name, ())
            if plane.name in export and len(plane.shards) == 1:
                # Module's own parameter names; the model's save conversion maps them back to the checkpoint's.
                names = (export[plane.name],)
            for shard, suffix in zip(plane.shards, names):
                if shard.view is not None:
                    destination[prefix + suffix] = shard.view.view(torch_dtype).view(shard.rows, *plane.cols)
        # The fp8 table's per-tensor scale goes with its rows, so the saved checkpoint decodes the same.
        for suffix, tensor in (getattr(self, "checkpoint_extras", None) or {}).items():
            destination[prefix + suffix] = tensor

    def _decode_all(self, chunk_rows: int = 1 << 20) -> torch.Tensor:
        store = self.frozen_table_store
        out = decoded_table_buffer((self.num_embeddings, *self.row_shape), self.table_dtype)
        for lo in range(0, self.num_embeddings, chunk_rows):
            ids = torch.arange(lo, min(lo + chunk_rows, self.num_embeddings))
            out[lo:lo + ids.numel()] = store.gather(ids, dtype=self.table_dtype).cpu()
        return out

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
        # Views of the bound mapping, or the same table from another file, load as a no-op; other table keys are reported
        # unexpected. torch passes strict=True and applies the caller's strict.
        incoming = [k for k in state_dict if k.startswith(prefix)]
        if not incoming:
            return
        exported = {}
        # Inside a full save, decoded rows (GGUF, dequantized FP8) are never views of the mapping: skip decoding them.
        if self.frozen_table_store is not None and not (_FULL_SAVE[0] > 0 and _decoded_export_name(self, True)):
            self._save_to_state_dict(exported, prefix, True)
        d = _decoded_export_name(self, True) if self.frozen_table_store is not None else None
        decoded = prefix + d if d else None
        refused = []
        for key in incoming:
            want, got = exported.get(key), state_dict[key]
            # An unsharded FP8 table exports its stored plane under the decoded-rows name.
            ok = want is not None and (_same_view(got, want) or _same_sampled_rows(got, want))
            if not ok and not (key == decoded and self._same_decoded_rows(got)):
                refused.append(key)
        if not refused:
            return
        unexpected_keys.extend(refused)
        where = "is not bound to a checkpoint" if self.frozen_table_store is None else \
            "keeps reading the checkpoint rows it is bound to"
        warnings.warn(
            f"Unsloth: {refused[:3]} not loaded: frozen table {self.table_name or prefix.rstrip('.')} {where}, and "
            "load_state_dict never copies a frozen table. To read it from another checkpoint call "
            "unsloth_zoo.frozen_table_store.bind_frozen_tables(model, checkpoint) (the model's own state_dict() then "
            "loads back), or drop the table keys from the state dict.",
            stacklevel=2,
        )

    def _same_decoded_rows(self, a) -> bool:
        if not isinstance(a, torch.Tensor) or a.dtype != self.table_dtype or \
                tuple(a.shape) != (self.num_embeddings, *self.row_shape):
            return False
        idx = _fingerprint_index(self.num_embeddings)
        try:
            want = self.frozen_table_store.gather(idx, dtype=a.dtype)
            return _same_bytes(a.index_select(0, idx.to(a.device)), want)
        except Exception:
            return False

    def _apply(self, fn, recurse=True):
        # Track dtype casts (model.to(torch.float32), .half()) without owning any tensor.
        try:
            probe = fn(torch.empty(0, dtype=self.table_dtype))
            if isinstance(probe, torch.Tensor) and probe.is_floating_point():
                if probe.dtype != self.table_dtype:
                    self._memo = []
                self.table_dtype = probe.dtype
        except Exception:
            pass
        return super()._apply(fn, recurse)

    def extra_repr(self):
        return f"{self.num_embeddings}, {self.embedding_dim}, dtype={self.table_dtype}, store={self.frozen_table_store!r}"

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        # Hides host unique/page-in/copy from torch.compile; no graph break or recompile.
        if _LOOKUP_OP is not None:
            # dtype is an argument: a cast after compile recompiles rather than going stale.
            return _LOOKUP_OP(ids, self._handle, self.table_dtype)
        return self._lookup(ids)

    def _lookup(self, ids: torch.Tensor) -> torch.Tensor:
        store = self.frozen_table_store
        if store is None:
            raise RuntimeError(
                f"Unsloth: frozen table {self.table_name or ''} is not bound to its checkpoint. Call "
                "unsloth_zoo.frozen_table_store.bind_frozen_tables(model, checkpoint) after loading, "
                "or set UNSLOTH_FROZEN_TABLE=gpu to load it as a normal embedding."
            )
        if ids.is_inference() or store.resident_on(ids.device):
            # Inference tensors have no version counter and no recompute; a gpu re-gather beats the memo check.
            with torch.no_grad():
                return store.gather(ids, dtype=self.table_dtype)
        step = _STEP[0]
        key = (ids.data_ptr(), ids._version, tuple(ids.shape), tuple(ids.stride()), ids.device, step, self.table_dtype,
               ids.dtype)
        # One entry per lookup awaiting its recompute. Entries hold their ids tensor alive, so its address cannot
        # be reused while keyed. Copy on write: concurrent DataParallel lookups can only drop an entry.
        entries = tuple(self._memo or ())
        # Every hit compares values: writes through ``.data`` or numpy do not bump the version counter.
        host = ids.detach().cpu() if ids.device.type != "cpu" else None
        probe = ids if host is None else host
        for entry in entries:
            _, m_snapshot, m_key, _ = entry
            if (
                m_key[2] == key[2] and m_key[4] == key[4] and m_key[5] == step and m_key[6] == key[6]
                and m_key[7] == key[7] and torch.equal(m_snapshot, probe)
            ):
                return self._memo_hit(entry)
        with torch.no_grad():
            rows = store.gather(ids, dtype=self.table_dtype, host_ids=host)
            snapshot = ids.detach().clone() if host is None else host
        _bump(memo_misses=1)
        # Hold ids (address not reused while keyed); a value snapshot guards in-place edits.
        slots = max(1, int(getattr(self, "memo_slots", 1)))
        self._memo = [(ids, snapshot, key, rows), *(self._memo or ())][:slots]
        return rows

    def _memo_hit(self, entry):
        # FIFO: promoting a hit would evict a micro-batch still awaiting backward (1F1B: F1 F2 B1 F3).
        _bump(memo_hits=1)
        return entry[3]


def _same_view(a, b) -> bool:
    return (
        isinstance(a, torch.Tensor) and a.device == b.device and a.dtype == b.dtype and a.shape == b.shape
        and a.stride() == b.stride() and a.data_ptr() == b.data_ptr()
    )


_FINGERPRINT_ROWS = 8
_SMALL_EXTRA_NUMEL = 4096


def _fingerprint_index(n: int) -> torch.Tensor:
    k = min(n, _FINGERPRINT_ROWS)
    # Integer math: linspace follows the default dtype (bf16 rounds n - 1 past the last row, fp16 overflows).
    rows = sorted({(i * (n - 1) + (k - 1) // 2) // (k - 1) for i in range(k)}) if k > 1 else [0]
    return torch.tensor(rows, dtype=torch.long)


def _same_bytes(x, y) -> bool:
    # Bytes, not values: NaN rows and fp8 dtypes compare too.
    x, y = (t.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8) for t in (x, y))
    return torch.equal(x, y)


def _same_sampled_rows(a, b) -> bool:
    """Bitwise equal on the sampled rows (all of it if small); a difference outside the sample goes undetected."""
    if not isinstance(a, torch.Tensor) or a.dtype != b.dtype or a.shape != b.shape:
        return False
    try:
        if b.dim() == 0 or b.numel() <= _SMALL_EXTRA_NUMEL:
            return _same_bytes(a, b)
        idx = _fingerprint_index(b.shape[0])
        # index_select, not t[idx]: advanced indexing of a mapped tensor costs tens of ms on a 1 GiB table.
        return _same_bytes(a.index_select(0, idx.to(a.device)), b.index_select(0, idx.to(b.device)))
    except Exception:
        return False


_MODULES: Dict[int, "weakref.ref"] = {}
_NEXT_HANDLE = [0]


def _register_module(module) -> int:
    with _STATS_LOCK:
        _NEXT_HANDLE[0] += 1
        handle = _NEXT_HANDLE[0]
    _MODULES[handle] = weakref.ref(module, lambda _, h=handle: _MODULES.pop(h, None))
    return handle


def _module_for(handle: int) -> UnslothFrozenTableEmbedding:
    ref = _MODULES.get(int(handle))
    module = ref() if ref is not None else None
    if module is None:
        raise RuntimeError(f"Unsloth: frozen table handle {handle} has no live module.")
    return module


def _make_lookup_op():
    custom_op = getattr(getattr(torch, "library", None), "custom_op", None)
    if custom_op is None:
        return None

    def lookup(ids: torch.Tensor, handle: int, dtype: torch.dtype) -> torch.Tensor:
        # A fresh tensor: a custom op's output must not be one it handed out before (the memo's rows).
        return _module_for(handle)._lookup(ids).to(dtype, copy=True)

    # This module defers annotations (strings); torch 2.4 infer_schema needs the real types.
    lookup.__annotations__ = {"ids": torch.Tensor, "handle": int, "dtype": torch.dtype, "return": torch.Tensor}

    def fake(ids, handle, dtype):
        m = _module_for(handle)
        return ids.new_empty((*ids.shape, *m.row_shape), dtype=dtype)

    # cudagraph_unsafe: host-backed lookups copy ids to the host, which cannot be captured. torch < 2.8 has no tags.
    tag = getattr(torch._C.Tag, "cudagraph_unsafe", None)
    for kwargs in ([dict(tags=(tag,))] if tag is not None else []) + [dict()]:
        try:
            # _v2: the schema gained dtype; a graph cached against the two-argument op must not bind to it
            op = custom_op("unsloth_zoo::frozen_table_lookup_v2", mutates_args=(), **kwargs)(lookup)
            op.register_fake(fake)
            return op
        except TypeError:
            continue
        except Exception:
            return None
    return None


_LOOKUP_OP = _make_lookup_op()


_SAMPLE_BYTES = 64 << 10
_SAMPLES = 8


def _mapped_bytes(f: "_MappedFile", start: int, n: int) -> bytes:
    mm = f.mm
    if mm is None or start < 0 or n < 0 or start + n > f.size:
        raise ValueError(f"Unsloth: short read of {n} bytes at {start} from {f.path} ({f.size} bytes mapped).")
    return mm[start:start + n]


def _header_sha256(f: "_MappedFile", data_start: Optional[int] = None) -> str:
    if _mapped_bytes(f, 0, 4) == _GGUF_MAGIC:
        # GGUF: metadata and tensor infos, up to the data section.
        if data_start is None:
            data_start = read_gguf_header(f.path)[2]
        return hashlib.sha256(_mapped_bytes(f, 0, min(int(data_start), f.size))).hexdigest()
    (n,) = struct.unpack("<Q", _mapped_bytes(f, 0, 8))
    if n > _MAX_HEADER_BYTES:
        raise ValueError(f"Unsloth: {f.path} has an implausible safetensors header length {n}.")
    return hashlib.sha256(_mapped_bytes(f, 8, n)).hexdigest()


def _sample_sha256(f: "_MappedFile", loc: "TensorLocation") -> str:
    h = hashlib.sha256()
    if loc.nbytes <= _SAMPLES * _SAMPLE_BYTES:
        h.update(_mapped_bytes(f, loc.offset, loc.nbytes))
    else:
        for k in range(_SAMPLES):
            h.update(_mapped_bytes(f, loc.offset + (loc.nbytes - _SAMPLE_BYTES) * k // (_SAMPLES - 1), _SAMPLE_BYTES))
    return h.hexdigest()


def _hub_identity(path: str) -> Tuple[Optional[str], Optional[str]]:
    """(repo id, revision) of a file inside a hub cache snapshot (.../models--org--name/snapshots/<rev>/...)."""
    # Both separators: a Windows path read on POSIX names the same snapshot.
    parts = os.path.abspath(path).replace("\\", "/").split("/")
    for i, seg in enumerate(parts[:-2]):
        if seg.startswith("models--") and parts[i + 1] == "snapshots":
            return seg[len("models--"):].replace("--", "/"), parts[i + 2]
    return None, None


_LEADING_WRAPPERS = ("base_model.model.", "base_model.", "module.", "_orig_mod.")
_INNER_WRAPPERS = {"_orig_mod", "_fsdp_wrapped_module"}  # torch.compile / FSDP1 wrap submodules too


def _table_key(name: str) -> str:
    """A table's module path without wrapper prefixes (PEFT, DDP, torch.compile, FSDP1)."""
    changed = True
    while changed:
        changed = False
        for prefix in _LEADING_WRAPPERS:
            if name.startswith(prefix):
                name, changed = name[len(prefix):], True
    return ".".join(part for part in name.split(".") if part not in _INNER_WRAPPERS)


def frozen_table_provenance(model: nn.Module) -> Optional[dict]:
    """{"format", "version", "tables"} provenance of every bound frozen table of `model`, or None.
    Callers saving without the tables write it themselves and check it with compare_frozen_table_provenance."""
    tables = {}
    for name, module in iter_frozen_table_modules(model):
        describe = getattr(module.frozen_table_store, "provenance", None)
        if callable(describe):  # a table held in memory (built from tensors) has no checkpoint to describe
            tables[_table_key(name)] = describe()
    if not tables:
        return None
    return {"format": "unsloth_frozen_tables", "version": 1, "tables": tables}


def compare_frozen_table_provenance(saved: dict, live: Optional[dict]) -> List[str]:
    """Differences between a saved provenance and the live model's ([] = same base tables).
    Revision, file sizes and header hashes are not compared (the same rows can be repacked)."""
    if not saved or not saved.get("tables"):
        return []
    live_tables = {_table_key(k): v for k, v in ((live or {}).get("tables") or {}).items()}
    problems = []
    for key, want in saved["tables"].items():
        got = live_tables.get(_table_key(key))
        if got is None:
            problems.append(f"{key}: no such frozen table bound in this model")
            continue
        if want.get("num_rows") != got.get("num_rows"):
            problems.append(f"{key}: {got.get('num_rows')} rows, saved with {want.get('num_rows')}")
        want_t = {(t["name"], t["plane"]): t for t in want.get("tensors", [])}
        got_t = {(t["name"], t["plane"]): t for t in got.get("tensors", [])}
        if set(want_t) != set(got_t):
            problems.append(f"{key}: table tensors {sorted(got_t)} differ from the saved {sorted(want_t)}")
            continue
        for plane in sorted({p for _, p in want_t}):
            # Shard order defines row order.
            if [t["name"] for t in want["tensors"] if t["plane"] == plane] != [
                t["name"] for t in got["tensors"] if t["plane"] == plane
            ]:
                problems.append(f"{key}: {plane} shards are in another row order")
        for ident, t in want_t.items():
            g = got_t[ident]
            for field in ("dtype", "shape", "sample_sha256"):
                if t.get(field) != g.get(field):
                    what = "contents" if field == "sample_sha256" else field
                    problems.append(f"{key}: {ident[0]} {what} differ from the saved base table")
                    break
        if want.get("decode_scale") != got.get("decode_scale"):
            problems.append(f"{key}: decoder scale differs from the saved base table")
        if want.get("repo_id") and got.get("repo_id") and want["repo_id"] != got["repo_id"]:
            problems.append(f"{key}: from {got['repo_id']}, saved with {want['repo_id']}")
    return problems


def iter_frozen_table_modules(model: nn.Module):
    for name, module in model.named_modules():
        if isinstance(module, UnslothFrozenTableEmbedding):
            yield name, module


def frozen_table_read_ahead(model: nn.Module) -> Optional[Callable[[object], None]]:
    """A function that takes a batch the model will see later (its CPU ``input_ids``, or a mapping with them) and reads
    the table rows it looks up in the background, or None when no table of ``model`` is read from host memory or disk.

    A table module with ``_unsloth_ids_of_tokens`` (input_ids, packed_seq_lengths or None -> row ids) takes part. Only
    a hint: a row it misses is read by the lookup, as without it. ``UNSLOTH_FROZEN_TABLE_READ_AHEAD=0`` turns it off."""
    if os.environ.get("UNSLOTH_FROZEN_TABLE_READ_AHEAD", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    tables = []
    for _, module in iter_frozen_table_modules(model):
        store, ids_of = module.frozen_table_store, getattr(module, "_unsloth_ids_of_tokens", None)
        if hasattr(store, "read_ahead") and ids_of is not None and store.mode != "gpu":
            tables.append((weakref.ref(store), ids_of))
    if not tables:
        return None
    from unsloth_zoo.temporary_patches.utils import uncompiled_in_this_thread

    waiting = threading.BoundedSemaphore(64)  # gradient accumulation collates all its micro-batches at once

    def read(tokens, lengths):
        try:
            for ref, ids_of in tables:
                store = ref()
                if store is not None:
                    with uncompiled_in_this_thread():
                        ids = ids_of(tokens, lengths)
                    store.read_ahead(ids)
        except Exception:
            pass
        finally:
            waiting.release()

    def hint(batch):
        try:
            tokens, lengths = (batch, None) if isinstance(batch, torch.Tensor) else (
                batch["input_ids"], batch.get("packed_seq_lengths"))
            if not isinstance(tokens, torch.Tensor) or tokens.device.type != "cpu" or tokens.dim() != 2:
                return
        except Exception:
            return
        if waiting.acquire(blocking=False):  # reads that fall this far behind help nobody
            try:
                lengths = None if lengths is None else torch.as_tensor(lengths).tolist()
                _ahead_pool(readers=False).submit(read, tokens.clone(), lengths)
            except Exception:
                waiting.release()

    return hint


# ----------------------------------------------------------------------------------------------
# Binding to a checkpoint
# ----------------------------------------------------------------------------------------------
# Plane name to key-suffix regexes after the prefix, in order; group 1 is the shard index.
DEFAULT_CHECKPOINT_PLANES = {"weight": (r"shard_(\d+)\.weight", r"weight")}


def _checkpoint_keys(source) -> Tuple[List[str], Union[str, List[str]]]:
    weight_map, files = _checkpoint_files(source)
    if weight_map is not None:
        return list(weight_map), source
    keys = []
    for path in files:
        header, _ = read_safetensors_header(path)
        keys.extend(k for k in header if k != "__metadata__")
    return keys, files


def _common_suffix(a: List[str], b: List[str]) -> int:
    n = 0
    while n < len(a) and n < len(b) and a[-1 - n] == b[-1 - n]:
        n += 1
    return n


def _match_plane(module_name: str, keys: List[str], alternatives: Sequence[str],
                 prefixes: Optional[Sequence[str]] = None) -> List[str]:
    import re
    if prefixes:
        # Exact checkpoint prefixes, for a table whose checkpoint name differs from its module path.
        keyset = set(keys)
        for prefix in prefixes:
            for alt in alternatives:
                rx = re.compile(r"^" + re.escape(prefix) + r"\.(?:" + alt + r")$")
                items = [k for k in keyset if rx.match(k)]
                if len(items) == 1:
                    return [(items[0], items[0][len(prefix) + 1:])]
                if len(items) > 1:
                    raise RuntimeError(f"Unsloth: frozen table {module_name} matches several keys under {prefix}: {sorted(items)[:3]}.")
        return []
    mod_parts = module_name.split(".")
    # The part from the last "layers.<i>" on must match exactly (never bind layer 1's table to layer 14's).
    need = len(mod_parts)
    for i in range(len(mod_parts) - 1, -1, -1):
        if mod_parts[i] == "layers":
            need = len(mod_parts) - i
            break
    else:
        need = min(len(mod_parts), 2)
    for alt in alternatives:
        rx = re.compile(r"^(?P<prefix>.+?)\.(?:" + alt + r")$")
        groups: Dict[str, List[Tuple[int, str]]] = {}
        for k in keys:
            m = rx.match(k)
            if m is None:
                continue
            prefix = m.group("prefix")
            idx = int(m.group(2)) if m.re.groups >= 2 and m.group(2) is not None else 0
            groups.setdefault(prefix, []).append((idx, k))
        scored = []
        for prefix, items in groups.items():
            score = _common_suffix(prefix.split("."), mod_parts)
            if score >= need:
                scored.append((score, prefix, items))
        if not scored:
            continue
        scored.sort(key=lambda x: -x[0])
        if len(scored) > 1 and scored[0][0] == scored[1][0]:
            raise RuntimeError(
                f"Unsloth: frozen table {module_name} matches several checkpoint prefixes: "
                f"{[s[1] for s in scored[:3]]}."
            )
        items = sorted(scored[0][2])
        idx = [i for i, _ in items]
        if rx.groups >= 2 and idx != list(range(len(items))):
            raise RuntimeError(f"Unsloth: frozen table {module_name} shards are not contiguous: {idx[:8]}...")
        prefix = scored[0][1]
        return [(k, k[len(prefix) + 1:]) for _, k in items]
    return []


def bind_frozen_tables(
    model: nn.Module,
    checkpoint: Union[str, Sequence[str]],
    mode: Optional[str] = None,
    reader: Optional[str] = None,
    strict: bool = True,
    quantizer=None,
) -> Dict[str, FrozenTableStore]:
    """Bind every :class:`UnslothFrozenTableEmbedding` in ``model`` to its rows in ``checkpoint``
    (index json, directory, safetensors file or list of files). Reads safetensors headers only.
    Raises if a table cannot be found or does not match (never falls back to loading it into RAM)."""
    modules = list(iter_frozen_table_modules(model))
    if not modules:
        return {}
    keys, source = _checkpoint_keys(checkpoint)
    device = None
    for p in model.parameters():
        if p.device.type not in ("meta", "cpu"):
            device = p.device
            break
    bound = {}
    for name, module in modules:
        spec = getattr(module, "checkpoint_planes", None) or DEFAULT_CHECKPOINT_PLANES
        planes, suffixes = {}, {}
        prefixes = getattr(module, "checkpoint_prefixes", None)
        optional = set(getattr(module, "optional_planes", ()) or ())
        for plane, alternatives in spec.items():
            found = _match_plane(name, keys, alternatives, prefixes)
            if not found and plane in optional:
                continue
            if not found:
                if not strict:
                    break
                raise RuntimeError(
                    f"Unsloth: could not find frozen table {name} (plane {plane!r}) in the checkpoint. "
                    "Refusing to load it into memory; set UNSLOTH_FROZEN_TABLE=gpu for a normal load."
                )
            planes[plane] = [k for k, _ in found]
            suffixes[plane] = [x for _, x in found]
        else:
            select = getattr(module, "select_planes", None)
            if select is not None:
                # Planes picked by the checkpoint dtypes (a bf16 save carries an unused scale next to its rows).
                dtypes = {p: resolve_tensor_locations(source, names=n[:1])[n[0]].dtype for p, n in planes.items()}
                keep = set(select(dtypes))
                planes = {p: v for p, v in planes.items() if p in keep}
                suffixes = {p: v for p, v in suffixes.items() if p in keep}
            decode = getattr(module, "decode_fn", None)
            make_decode = getattr(module, "make_decode", None)
            if decode is None and make_decode is not None:
                decode = make_decode(set(planes))
            extras = {}
            if decode is None and len(planes) == 1:
                decode, extras = _scaled_fp8_decode(source, keys, name, planes, suffixes)
            store = FrozenTableStore.from_checkpoint(
                source, planes, decode=decode, mode=mode, reader=reader, device=device, name=name,
            )
            first = next(iter(store.planes.values()))
            row_shape = getattr(module, "row_shape", None)
            dec = store.decode(
                {k: torch.zeros((1, p.row_bytes), dtype=torch.uint8) for k, p in store.planes.items()}, None
            )
            if row_shape is not None and tuple(dec.shape[1:]) != tuple(row_shape):
                store.close()
                raise RuntimeError(
                    f"Unsloth: frozen table {name} rows decode to {tuple(dec.shape[1:])}, expected {tuple(row_shape)} "
                    f"(checkpoint {first.st_dtype} {first.cols})."
                )
            module.bind(store)
            module.checkpoint_suffixes = suffixes
            module.checkpoint_extras = extras
            # transformers attaches model.hf_quantizer only after the weights are loaded.
            load_quantizer = quantizer if quantizer is not None else getattr(model, "hf_quantizer", None)
            # A dequantized FP8 load saves no quantization_config: fp8 shards + weight_scale would reload unscaled.
            module.full_save_decoded = "weight" if extras and not _fp8_weights_kept(load_quantizer) else None
            after_bind = getattr(module, "after_bind", None)
            if after_bind is not None:
                after_bind(model, set(planes), load_quantizer)
            bound[name] = store
    return bound


def _fp8_weights_kept(quantizer) -> bool:
    """True when the load's quantizer keeps FP8 weights, so a save keeps the quantization_config they need."""
    qc = getattr(quantizer, "quantization_config", None)
    if qc is None:
        return False
    method = getattr(qc, "quant_method", None)
    method = getattr(method, "value", method)
    return str(method) == "fp8" and not bool(getattr(qc, "dequantize", False))


def _read_small_tensor(loc: "TensorLocation") -> torch.Tensor:
    with open(loc.path, "rb") as f:
        f.seek(loc.offset)
        raw = f.read(loc.nbytes)
    if len(raw) != loc.nbytes:
        raise ValueError(f"Unsloth: short read of {loc.name} from {loc.path}.")
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(_ST_DTYPES[loc.dtype][0]).reshape(loc.shape)


def _scaled_fp8_decode(source, keys, name, planes, suffixes):
    """(decode, {suffix: tensor}) for a single fp8 plane with a per-tensor ``weight_scale``; (None, {}) if not fp8.
    Raises without a scale: decoding raw values would silently scale every row wrong."""
    ((plane, names),) = planes.items()
    locs = resolve_tensor_locations(source, names=names[:1])
    st_dtype = locs[names[0]].dtype
    if st_dtype not in _FP8_ST_DTYPES:
        return None, {}
    prefix = names[0][: len(names[0]) - len(suffixes[plane][0]) - 1]
    scale_key = prefix + ".weight_scale"
    if scale_key not in keys:
        found = [k for k in keys if k.startswith(prefix + ".") and "scale" in k[len(prefix):]]
        raise RuntimeError(
            f"Unsloth: frozen table {name} is stored as {st_dtype} without a per-tensor weight_scale "
            f"(found {found[:2] or 'no scale'}), which the disk / ram table cannot decode. "
            "Set UNSLOTH_FROZEN_TABLE=gpu for a normal load."
        )
    scale = _read_small_tensor(resolve_tensor_locations(source, names=[scale_key])[scale_key])
    if scale.numel() != 1:
        raise RuntimeError(
            f"Unsloth: frozen table {name} has a {tuple(scale.shape)} weight_scale; only a per-tensor scale is "
            "supported. Set UNSLOTH_FROZEN_TABLE=gpu for a normal load."
        )
    return make_fp8_tensor_scaled_decode(st_dtype, scale), {"weight_scale": scale.reshape(tuple(scale.shape))}


# Set on an nn.Embedding whose checkpoint may store it as fp8 rows and one weight_scale (UNSLOTH_FROZEN_TABLE=gpu).
SCALED_TABLE_MARK = "_unsloth_maybe_scaled_fp8"


@torch.no_grad()
def scale_fp8_embeddings(model: nn.Module, checkpoint_files, quantizer=None) -> List[str]:
    """Multiply marked embeddings loaded from fp8 rows by the checkpoint's ``weight_scale``. transformers casts the
    fp8 rows to the load dtype and drops the scale unless its own fp8 quantizer runs. Returns the scaled names."""
    marked = [(n, m) for n, m in model.named_modules()
              if type(m) is nn.Embedding and getattr(m, SCALED_TABLE_MARK, False)]
    if not marked or not checkpoint_files or not str(checkpoint_files[0]).endswith(".safetensors"):
        return []
    method = getattr(getattr(quantizer, "quantization_config", None), "quant_method", None)
    if str(getattr(method, "value", method)) == "fp8":
        return []  # FP8Embedding or the dequantizing load applied it
    keys, source = _checkpoint_keys([str(f) for f in checkpoint_files])
    done = []
    for name, module in marked:
        found = _match_plane(name, keys, DEFAULT_CHECKPOINT_PLANES["weight"], None)
        if not found:
            continue
        planes, suffixes = {"weight": [k for k, _ in found]}, {"weight": [x for _, x in found]}
        try:
            _, extras = _scaled_fp8_decode(source, keys, name, planes, suffixes)
        except RuntimeError as e:
            prefix = found[0][0][: len(found[0][0]) - len(found[0][1])]
            scales = [k for k in keys if k.startswith(prefix) and "scale" in k[len(prefix):]]
            if not scales:
                continue  # rows stored without a scale hold their values
            raise RuntimeError(f"Unsloth: {name} is stored as fp8 rows with {scales[:2]}, which cannot be applied: "
                               "only one per-tensor weight_scale is supported.") from e
        setattr(module, SCALED_TABLE_MARK, False)
        weight = module.weight
        # A layer of another pipeline stage is a stand-in without storage.
        if not extras or weight.is_meta or not all(weight.stride()):
            continue
        scale = extras["weight_scale"].reshape(()).to(device=weight.device, dtype=weight.dtype)
        for rows in weight.data.split(1 << 20):
            rows.mul_(scale)
        done.append(name)
    return done


_LOAD_HOOK_INSTALLED = [False]
_FULL_SAVE = [0]


@contextmanager
def full_table_export():
    """Inside a full model save: a table whose model holds decoded rows exports them decoded."""
    _FULL_SAVE[0] += 1
    try:
        yield
    finally:
        _FULL_SAVE[0] -= 1


def install_frozen_table_load_hook() -> bool:
    """Bind frozen tables right after ``PreTrainedModel._load_pretrained_model`` (checkpoint files are known
    there). Idempotent. A model without frozen tables is untouched."""
    if _LOAD_HOOK_INSTALLED[0]:
        return True
    try:
        from transformers.modeling_utils import PreTrainedModel
    except Exception:
        return False
    original = PreTrainedModel.__dict__.get("_load_pretrained_model")
    if original is None:
        return False
    # transformers 5: staticmethod; transformers 4.5x: classmethod taking cls first.
    is_classmethod = isinstance(original, classmethod)
    original_fn = original.__func__ if isinstance(original, (staticmethod, classmethod)) else original
    if getattr(original_fn, "_unsloth_frozen_table_hook", False):
        _LOAD_HOOK_INSTALLED[0] = True
        return True

    def _bind_after_load(model, checkpoint_files, quantizer):
        scale_fp8_embeddings(model, checkpoint_files, quantizer)
        unbound = [n for n, m in iter_frozen_table_modules(model) if not m.is_bound]
        if unbound:
            if not checkpoint_files or not str(checkpoint_files[0]).endswith(".safetensors"):
                raise RuntimeError(
                    f"Unsloth: frozen tables {unbound[:2]} need a safetensors checkpoint to stream from. "
                    "Set UNSLOTH_FROZEN_TABLE=gpu for a normal load."
                )
            bind_frozen_tables(model, list(checkpoint_files), quantizer=quantizer)

    # functools.wraps: keep the markers of patches below this one (and __wrapped__) visible on the wrapper.
    if is_classmethod:
        @functools.wraps(original_fn)
        def _load_pretrained_model(cls, model, state_dict, checkpoint_files, *args, **kwargs):
            result = original_fn(cls, model, state_dict, checkpoint_files, *args, **kwargs)
            _bind_after_load(model, checkpoint_files, kwargs.get("hf_quantizer"))
            return result
    else:
        @functools.wraps(original_fn)
        def _load_pretrained_model(model, state_dict, checkpoint_files, load_config, *args, **kwargs):
            result = original_fn(model, state_dict, checkpoint_files, load_config, *args, **kwargs)
            _bind_after_load(model, checkpoint_files, getattr(load_config, "hf_quantizer", None))
            return result

    _load_pretrained_model._unsloth_frozen_table_hook = True
    _load_pretrained_model.__wrapped__ = original_fn
    PreTrainedModel._load_pretrained_model = (
        classmethod(_load_pretrained_model) if is_classmethod else staticmethod(_load_pretrained_model)
    )
    _install_save_guard(PreTrainedModel)
    _LOAD_HOOK_INSTALLED[0] = True
    return True


def _check_save_target(model, save_directory):
    """A full save streams the table from the checkpoint files it was loaded from: writing into that directory
    would replace those files while they are being read."""
    sources = {p for _, m in iter_frozen_table_modules(model) if m.frozen_table_store is not None
               for p in m.frozen_table_store._paths}
    if not sources or not save_directory or not os.path.isdir(save_directory):
        return
    target = os.path.realpath(save_directory)
    clash = [p for p in sources if os.path.dirname(p) == target]
    clash += [os.path.join(save_directory, f) for f in os.listdir(save_directory)
              if os.path.realpath(os.path.join(save_directory, f)) in sources]
    if clash:
        raise ValueError(
            f"Unsloth: {save_directory} holds the checkpoint files this model's frozen table is read from "
            f"(e.g. {clash[0]}). Save to a different directory."
        )


def _decoded_export_name(module, full_save: bool = False) -> Optional[str]:
    """State dict name a full save writes decoded rows under, or None to stream the stored planes."""
    decoded = getattr(module, "export_decoded", None)
    store = getattr(module, "frozen_table_store", None)
    if not decoded and store is not None and any(p.st_dtype not in _ST_DTYPES for p in store.planes.values()):
        # GGUF blocks have no safetensors dtype.
        decoded = "weight"
    if not decoded and full_save:
        # Stored planes elsewhere (state_dict, DCP), decoded rows in a full save (a dequantized FP8 load).
        decoded = getattr(module, "full_save_decoded", None)
    return decoded


def _stored_export_suffixes(module) -> List[str]:
    """State dict suffixes the stored planes (and their extras) are exported under outside a full save."""
    store = module.frozen_table_store
    export = getattr(module, "export_suffixes", None) or {}
    out = []
    for plane in store.planes.values():
        names = getattr(module, "checkpoint_suffixes", {}).get(plane.name, ())
        if plane.name in export and len(plane.shards) == 1:
            names = (export[plane.name],)
        out += [suffix for suffix, _ in zip(names, plane.shards)]
    return out + list(getattr(module, "checkpoint_extras", None) or {})


def _prepare_full_table_save(model, args, kwargs) -> bool:
    """Whether a full-model save must export decoded tables; a pre-collected ``state_dict`` (Trainer / FSDP)
    gets the missing decoded tables added here."""
    decoded = [(n, m, k) for n, m in iter_frozen_table_modules(model) if (k := _decoded_export_name(m, full_save=True))]
    # An adapter-only save filters state_dict() to the adapters: decoding tables would only allocate them.
    if not decoded or getattr(model, "_hf_peft_config_loaded", False):
        return False
    supplied = kwargs.get("state_dict")
    if supplied is None and len(args) >= 2 and isinstance(args[1], dict):
        supplied = args[1]
    if supplied is not None:
        for name, module, suffix in decoded:
            store = module.frozen_table_store
            if store is None:
                continue
            prefix = f"{name}." if name else ""
            key = prefix + suffix
            # Collected outside the save: the stored planes (an unsharded table's raw rows under `key` too) are
            # replaced by the decoded rows.
            stored = set() if getattr(module, "export_decoded", None) else {
                prefix + s for s in _stored_export_suffixes(module)}
            raw = {_ST_DTYPES[p.st_dtype][0] for p in store.planes.values() if p.st_dtype in _ST_DTYPES}
            have = supplied.get(key)
            if have is not None and not (key in stored and getattr(have, "dtype", None) in raw):
                continue
            for k in stored:
                supplied.pop(k, None)
            supplied[key] = module._decode_all()
    return True


def _install_save_guard(PreTrainedModel):
    original = PreTrainedModel.save_pretrained
    if getattr(original, "_unsloth_frozen_table_guard", False):
        return

    # functools.wraps: keeps __wrapped__ and the markers of patches below (unsloth_zoo's MXFP4 dense save).
    @functools.wraps(original)
    def save_pretrained(self, save_directory, *args, **kwargs):
        _check_save_target(self, save_directory)
        with decoded_tables_beside(save_directory):
            if not _prepare_full_table_save(self, args, kwargs):
                return original(self, save_directory, *args, **kwargs)
            with full_table_export():
                return original(self, save_directory, *args, **kwargs)

    save_pretrained._unsloth_frozen_table_guard = True
    PreTrainedModel.save_pretrained = save_pretrained
