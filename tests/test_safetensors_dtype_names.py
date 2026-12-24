"""Every hand-written table of safetensors dtype names knows the FP8 and unsigned names; one tiny file per name goes
through the frozen table reader."""

import json
import struct

import pytest
import torch

NAMES = {
    "U16": "uint16", "U32": "uint32", "U64": "uint64", "I64": "int64", "BF16": "bfloat16", "F16": "float16", "F32": "float32",
    "F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2", "F8_E8M0": "float8_e8m0fnu",
}


def _dtype(name):
    dtype = getattr(torch, NAMES[name], None)
    if dtype is None:
        pytest.skip(f"this torch has no {NAMES[name]}")
    return dtype


@pytest.mark.parametrize("name", list(NAMES))
def test_the_tables_know_the_name(name):
    from unsloth_zoo.device_map_planner import _SAFETENSORS_BYTES
    from unsloth_zoo.saving_utils import _SAFETENSORS_DTYPE_NAMES, SAFETENSORS_DTYPES
    from unsloth_zoo.speculative.stitch import _SAFETENSORS_DTYPES

    dtype = _dtype(name)
    assert SAFETENSORS_DTYPES[name] == dtype and _SAFETENSORS_DTYPES[name] == dtype
    assert _SAFETENSORS_DTYPE_NAMES[dtype] == name
    assert _SAFETENSORS_BYTES[name] == dtype.itemsize


@pytest.mark.parametrize("name", list(NAMES))
def test_a_tiny_file_of_each_dtype_is_read_back(name, tmp_path):
    from unsloth_zoo.frozen_table_store import _read_small_tensor, resolve_tensor_locations

    dtype = _dtype(name)
    raw = bytes((i * 7 + 3) % 60 for i in range(32 * dtype.itemsize))
    head = json.dumps({"x": {"dtype": name, "shape": [4, 8], "data_offsets": [0, len(raw)]}}).encode()
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + raw)
    found = resolve_tensor_locations(str(tmp_path), names = ["x"])["x"]
    tensor = _read_small_tensor(found)
    assert tensor.dtype == dtype and tuple(tensor.shape) == (4, 8)
    assert torch.equal(tensor.view(torch.uint8).flatten(), torch.frombuffer(bytearray(raw), dtype = torch.uint8))
