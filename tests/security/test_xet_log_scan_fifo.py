# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""The 429 log scan must not hang on a *.log FIFO or device in a shared cache."""
import os
import pathlib
import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.skipif(not hasattr(os, "mkfifo"), reason = "POSIX FIFOs")
_INIT = pathlib.Path(__file__).resolve().parents[2] / "unsloth_zoo" / "__init__.py"

_RUNNER = textwrap.dedent('''
    import __future__, ast, pathlib, sys
    init, log_dir = sys.argv[1], sys.argv[2]
    tree = ast.parse(pathlib.Path(init).read_text(encoding = "utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "has_429_exact_full_read")
    ns = {"Path": pathlib.Path}
    exec(compile(ast.fix_missing_locations(ast.Module(body = [node], type_ignores = [])), init, "exec",
                 __future__.annotations.compiler_flag, True), ns)
    print(ns["has_429_exact_full_read"](log_dir))
''')


def _scan(log_dir):
    return subprocess.run([sys.executable, "-I", "-c", _RUNNER, str(_INIT), str(log_dir)],
                          capture_output = True, text = True, timeout = 20)


@pytest.mark.parametrize("name", ["b.log", ".unsloth_429_scan.json"])
@pytest.mark.parametrize("kind", ["fifo", "dev_zero"])
def test_scan_does_not_hang(tmp_path, kind, name):
    (tmp_path / "a.log").write_bytes(b"ok\n")
    planted = tmp_path / name
    if kind == "fifo":
        os.mkfifo(planted)
    else:
        planted.symlink_to("/dev/zero")
    (tmp_path / "c.log").write_bytes(b"x 429 Too Many Requests y\n")
    try:
        run = _scan(tmp_path)
    except subprocess.TimeoutExpired:
        pytest.fail(f"scan hung on a planted {kind} named {name}")
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "True"
