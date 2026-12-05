# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Every distributed test takes its rendezvous port from tests/_rendezvous_port.py.

A port from ``bind(("127.0.0.1", 0))`` is in the kernel's ephemeral range and is released before rank 0 listens
on it, so another xdist worker's gloo connection can take it first and the ranks die with EADDRINUSE.
"""

from __future__ import annotations

import ast
from pathlib import Path

TESTS = Path(__file__).resolve().parent
HELPER = TESTS / "_rendezvous_port.py"
# A file that never starts a torch rendezvous may bind port 0 for its own server.
RENDEZVOUS = ("MASTER_PORT", "master_port", "master-port", "init_process_group", "TCPStore")


def _binds_port_zero(tree: ast.AST) -> list[int]:
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "bind"
        and node.args
        and isinstance(node.args[0], ast.Tuple)
        and len(node.args[0].elts) == 2
        and isinstance(node.args[0].elts[1], ast.Constant)
        and node.args[0].elts[1].value == 0
    ]


def _offenders(paths, root: Path) -> list[str]:
    found = []
    for path in paths:
        if path == HELPER:
            continue
        source = path.read_text(encoding = "utf-8")
        if not any(word in source for word in RENDEZVOUS):
            continue
        for line in _binds_port_zero(ast.parse(source)):
            found.append(f"{path.relative_to(root).as_posix()}:{line}")
    return found


def test_distributed_tests_take_their_port_from_the_shared_helper():
    offenders = _offenders(sorted(TESTS.rglob("*.py")), TESTS.parent)
    assert not offenders, "use tests._rendezvous_port.free_port() for MASTER_PORT:\n" + "\n".join(offenders)


def test_the_guard_flags_a_port_zero_rendezvous(tmp_path):
    bad = tmp_path / "test_bad.py"
    bad.write_text(
        "import socket\n"
        "def _port():\n"
        "    with socket.socket() as s:\n"
        "        s.bind((\"127.0.0.1\", 0))\n"
        "        return s.getsockname()[1]\n"
        "MASTER_PORT = _port()\n",
        encoding = "utf-8",
    )
    server = tmp_path / "test_server.py"
    server.write_text("import socket\nsocket.socket().bind((\"127.0.0.1\", 0))\n", encoding = "utf-8")
    assert _offenders([bad, server], tmp_path) == ["test_bad.py:4"]


def test_free_port_stays_below_the_ephemeral_range(monkeypatch):
    from tests import _rendezvous_port as rp

    for worker in ("gw0", "gw3", "gw11"):
        monkeypatch.setenv("PYTEST_XDIST_WORKER", worker)
        port = rp.free_port()
        assert rp.LOW <= port < rp.HIGH, (worker, port)
