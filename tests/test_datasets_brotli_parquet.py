# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("datasets")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

ROOT = Path(__file__).resolve().parent.parent
CPU = """
import datasets
from unsloth_zoo.cpu.runtime import apply_cpu_security_patches
assert apply_cpu_security_patches() == apply_cpu_security_patches()
"""
MLX = f"""
import importlib.util
spec = importlib.util.spec_from_file_location("mlx_runtime_under_test", {str(ROOT / "unsloth_zoo" / "mlx" / "runtime.py")!r})
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)
runtime.install_mlx_security_patches()
runtime.install_mlx_security_patches()
assert not {{"datasets", "pyarrow.dataset", "pyarrow.parquet"}} & set(sys.modules)
"""
PROBE = """
import sys
import pandas
import pyarrow
pyarrow.__version__ = sys.argv[1]
{install}
import datasets
import pyarrow.parquet as pq

def show(label, read):
    try:
        print(label, len(read()))
    except Exception as exc:
        while exc is not None and "Brotli" not in str(exc):
            exc = exc.__cause__
        print(label, "refused" if exc else "other error")

options = dict(data_files = sys.argv[2], split = "train", cache_dir = sys.argv[3])
show("LOAD", lambda: datasets.load_dataset("parquet", **options))
show("STREAM", lambda: list(datasets.load_dataset("parquet", streaming = True, **options)))
show("FILE", lambda: pq.ParquetFile(sys.argv[2]).read())
show("TABLE", lambda: pq.read_table(sys.argv[2]))
show("LIST", lambda: pq.read_table([sys.argv[2]]))
show("FOLDER", lambda: pq.read_table(sys.argv[4]))
show("DATASET", lambda: pq.ParquetDataset(sys.argv[4]).read())
show("PANDAS", lambda: pandas.read_parquet(sys.argv[2]))
show("PANDAS_FOLDER", lambda: pandas.read_parquet(sys.argv[4]))
"""
FILE_READS = ["LOAD", "STREAM", "FILE", "TABLE", "LIST", "PANDAS"]
FOLDER_READS = ["FOLDER", "DATASET", "PANDAS_FOLDER"]
FILES = 40  # Enough to be checked in threads; only the last one has the codec under test.


def _probe(tmp_path, install, version, compression):
    path = tmp_path / "rows.parquet"
    pq.write_table(pa.table({"text": ["one", "two"], "n": [1, 2]}), path, compression = compression)
    folder = tmp_path / "folder"
    folder.mkdir()
    for index in range(FILES - 1):
        pq.write_table(pa.table({"text": ["one", "two"], "n": [1, 2]}), folder / f"{index:02}.parquet")
    (folder / f"{FILES - 1}.parquet").write_bytes(path.read_bytes())
    done = subprocess.run(
        [sys.executable, "-c", PROBE.format(install = install), version, str(path), str(tmp_path / "cache"), str(folder)],
        cwd = ROOT, env = {**os.environ, "PYTHONPATH": str(ROOT), "HF_HUB_OFFLINE": "1", "UNSLOTH_IS_PRESENT": "1", "CUDA_VISIBLE_DEVICES": ""},
        capture_output = True, text = True, timeout = 600,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    lines = [line.split(maxsplit = 1) for line in done.stdout.splitlines()]
    return {line[0]: line[1] for line in lines if line and line[0] in FILE_READS + FOLDER_READS}


@pytest.mark.parametrize("install", [CPU, MLX], ids = ["cpu", "mlx"])
@pytest.mark.parametrize("version, compression, expected", [
    ("23.0.1", {"text": "snappy", "n": "brotli"}, "refused"),
    ("26.0.0", "brotli", "refused"),
    ("23.0.1", "snappy", "read"),
    ("23.0.1", "zstd", "read"),
    ("26.0.1", "brotli", "read"),
])
def test_only_an_old_pyarrow_refuses_only_brotli(tmp_path, install, version, compression, expected):
    rows = {**dict.fromkeys(FILE_READS, 2), **dict.fromkeys(FOLDER_READS, 2 * FILES)}
    want = {name: "refused" if expected == "refused" else str(count) for name, count in rows.items()}
    assert _probe(tmp_path, install, version, compression) == want
