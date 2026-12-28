# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import json
import os
import subprocess
import sys

import pytest

from unsloth_zoo import llama_cpp

np = pytest.importorskip("numpy")
gguf = pytest.importorskip("gguf")

# numpy duplicates the file's descriptor once for each write that it hands to the system.
_ENTRYPOINT = b"""\
import json, os, sys
import gguf, gguf.lazy, gguf.quants
import numpy as np
way, out, rows = sys.argv[1], sys.argv[2], int(sys.argv[3])
if way == "chunked" and not hasattr(gguf.lazy, "LazyChunkedTensor"):
    class LazyChunkedTensor:  # only in our llama.cpp
        def __init__(self, chunks, shape, dtype, qtype):
            self._chunks, self.shape, self.dtype, self._qtype = chunks, shape, np.dtype(dtype), qtype
            self.nbytes = int(np.prod(shape)) * self.dtype.itemsize
        def tofile(self, *args, **kwargs):
            from gguf.quants import quantize
            for load in self._chunks: quantize(load(), self._qtype).tofile(*args, **kwargs)
    gguf.lazy.LazyChunkedTensor = LazyChunkedTensor
starts, dup = [], os.dup
def counted(fd):
    starts.append(os.lseek(fd, 0, os.SEEK_CUR))
    return dup(fd)
if __name__ == "__main__":
    writer = gguf.GGUFWriter(out, "llama", use_temp_file = way == "temp")
    big = np.zeros((rows, 64), np.float16)
    big[:, 0], big[-1] = np.arange(rows) % 1000, 7
    small = np.arange(12, dtype = np.float32).reshape(3, 4)
    if way == "lazy": big = gguf.LazyNumpyTensor.from_eager(big)
    if way == "columns": big = np.asfortranarray(big)
    if way == "chunked":
        whole = big.astype(np.float32)
        big = gguf.lazy.LazyChunkedTensor([lambda: whole], whole.shape, np.float16, gguf.GGMLQuantizationType.F16)
    os.dup = counted
    if way == "data":
        for name, x in (("small", small), ("big", big)): writer.add_tensor_info(name, x.shape, x.dtype, x.nbytes)
        writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_ti_data_to_file()
        writer.write_tensor_data(small); writer.write_tensor_data(tensor = big)
    else:
        writer.add_tensor("small", small); writer.add_tensor("big", tensor = big) if way == "temp" else writer.add_tensor("big", big)
        writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_tensors_to_file()
    writer.close()
    print(json.dumps(starts))
"""


def _convert(tmp_path, name, content, way, rows = 1000):
    script, out = tmp_path / f"{name}.py", tmp_path / f"{name}.gguf"
    script.write_bytes(content)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    result = subprocess.run([sys.executable, str(script), way, str(out), str(rows)], capture_output = True, text = True, env = env)
    assert result.returncode == 0 and "WARNING" not in result.stdout, result.stdout + result.stderr
    return json.loads(result.stdout.splitlines()[-1]), out


@pytest.mark.parametrize("way", ["lazy", "plain", "data", "temp", "columns", "chunked"])
def test_a_large_tensor_is_written_in_parts(tmp_path, way):
    patched, status = llama_cpp._patch_large_writes(_ENTRYPOINT)
    assert status == "applied" and llama_cpp._patched_content_parses(patched)
    assert llama_cpp._patch_large_writes(patched) == (patched, "already-applied")
    assert patched.count(b"part = 1 << 30") == 1
    whole, expected = _convert(tmp_path, "whole", _ENTRYPOINT, way)
    same, normal = _convert(tmp_path, "normal", patched, way)
    parts, out = _convert(tmp_path, "parts", patched.replace(b"part = 1 << 30", b"part = 30000"), way)
    assert out.read_bytes() == expected.read_bytes() == normal.read_bytes()
    assert whole == same and len(whole) == 2  # a tensor below the limit is one write, as before
    if way == "columns":
        assert parts == whole  # numpy writes such an array value by value
        return
    assert len(parts) == 1 + 5  # 128,000 bytes
    assert max(b - a for a, b in zip(parts[1:], parts[2:])) <= 30000


def test_the_generated_converter_has_it(tmp_path):
    crlf, _ = llama_cpp._patch_large_writes(_ENTRYPOINT.replace(b"\n", b"\r\n"))
    assert llama_cpp._LARGE_WRITES_MARKER in crlf and b"\n" not in crlf.replace(b"\r\n", b"")
    assert llama_cpp._patch_large_writes(b"import gguf\n") == (b"import gguf\n", "pattern-missing")
    import inspect
    assert "_patch_large_writes(patched_content)" in inspect.getsource(llama_cpp._download_convert_hf_to_gguf_cached)


@pytest.mark.skipif(os.environ.get("UNSLOTH_TEST_2_GIB") != "1", reason = "writes 5.4 GB")
def test_a_real_tensor_above_2_gib(tmp_path):
    patched, _ = llama_cpp._patch_large_writes(_ENTRYPOINT)
    rows = 202048 * 6656 // 64  # token embedding of Muse Glimmer 30B
    for way in ("lazy", "plain"):
        parts, out = _convert(tmp_path, way, patched, way, rows)
        assert len(parts) == 1 + 3 and out.stat().st_size > 2689662976
        tensor = next(t for t in gguf.GGUFReader(str(out)).tensors if t.name == "big")
        data = np.asarray(tensor.data).reshape(rows, -1)
        assert (data[:-1, 0] == (np.arange(rows - 1) % 1000).astype(data.dtype)).all() and (data[-1] == 7).all()
        del tensor, data
        os.remove(out)
