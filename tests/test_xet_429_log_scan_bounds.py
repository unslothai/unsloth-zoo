# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import __future__, ast, builtins, os, pathlib, tracemalloc
import pytest

_INIT = pathlib.Path(__file__).resolve().parents[1] / "unsloth_zoo" / "__init__.py"
MARK = b"error: 429 Too Many Requests\n"
MIB = 1 << 20


@pytest.fixture
def scan(monkeypatch):
    tree = ast.parse(_INIT.read_text(encoding = "utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "has_429_exact_full_read")
    ns = {"Path": pathlib.Path}
    exec(compile(ast.Module(body = [node], type_ignores = []), str(_INIT), "exec", flags = __future__.annotations.compiler_flag), ns)
    real = builtins.open

    class Counting:
        def __init__(self, f): self.f = f
        def __enter__(self): return self
        def __exit__(self, *a): self.f.close()
        def __getattr__(self, name): return getattr(self.f, name)
        def read(self, *a):
            data = self.f.read(*a)
            run.read += len(data)
            return data
        def readinto(self, b):
            n = self.f.readinto(b)
            run.read += n
            return n

    monkeypatch.setattr(builtins, "open", lambda p, *a, **k: Counting(real(p, *a, **k)) if str(p).endswith(".log") else real(p, *a, **k))

    def run(log_dir):
        run.read = 0
        return ns["has_429_exact_full_read"](log_dir)
    return run


def _sparse(path, size, marker_at = None):
    with open(path, "wb") as f:
        f.truncate(size)
        if marker_at is not None:
            f.seek(marker_at)
            f.write(MARK)


def test_huge_log_is_read_up_to_a_cap(tmp_path, scan):
    _sparse(tmp_path / "x.log", 512 * MIB)
    assert scan(tmp_path) is False
    assert scan.read <= 64 * MIB
    with open(tmp_path / "x.log", "ab") as f:
        f.write(b"ok\n")
    assert scan(tmp_path) is False
    assert scan.read < MIB


@pytest.mark.parametrize("at", [0, 5000, 512 * MIB - 5000, 512 * MIB - len(MARK)])
def test_marker_near_either_end_of_a_huge_log(tmp_path, scan, at):
    _sparse(tmp_path / "x.log", 512 * MIB, at)
    assert scan(tmp_path) is True
    assert scan(tmp_path) is True
    assert scan.read == 0
    with open(tmp_path / "x.log", "ab") as f:
        f.write(b"ok\n")
    assert scan(tmp_path) is True
    assert scan.read == 0


def test_many_logs_are_capped_and_later_imports_finish(tmp_path, scan):
    for i in range(6):
        _sparse(tmp_path / f"{i}.log", 64 * MIB, 32 * MIB if i == 0 else None)
        os.utime(tmp_path / f"{i}.log", (1000 + i, 1000 + i))
    assert scan(tmp_path) is False
    assert scan.read <= 256 * MIB
    assert scan(tmp_path) is True, "the oldest log was never reached"


def test_newest_log_is_read_first(tmp_path, scan):
    for i in range(6):
        _sparse(tmp_path / f"{i}.log", 64 * MIB, 32 * MIB if i == 3 else None)
        os.utime(tmp_path / f"{i}.log", (9000 if i == 3 else 1000 + i,) * 2)
    assert scan(tmp_path) is True
    assert scan.read <= 64 * MIB


@pytest.mark.parametrize("split", range(0, len(MARK) + 1, 3))
def test_marker_split_across_two_appends(tmp_path, scan, split):
    log = tmp_path / "x.log"
    log.write_bytes(b"ok\n" * MIB + MARK[:split])
    first = scan(tmp_path)
    with open(log, "ab") as f:
        f.write(MARK[split:])
    assert first is (b"429 Too Many Requests" in MARK[:split])
    assert scan(tmp_path) is True
    assert scan.read < MIB


def test_oversized_manifest_is_ignored(tmp_path, scan):
    (tmp_path / "x.log").write_bytes(MARK)
    _sparse(tmp_path / ".unsloth_429_scan.json", 512 * MIB)
    tracemalloc.start()
    try:
        assert scan(tmp_path) is True
        assert tracemalloc.get_traced_memory()[1] < 16 * MIB, "the manifest was read whole"
    finally:
        tracemalloc.stop()
    assert (tmp_path / ".unsloth_429_scan.json").stat().st_size < 1000
