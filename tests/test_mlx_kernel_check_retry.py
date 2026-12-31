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

"""Retry kernel checks macOS OOM-killed"""

import json

import pytest

pytest.importorskip("mlx.core")

from unsloth_zoo.mlx import nax  # noqa: E402

CHECKS = """
import os, signal, sys


def killed():
    os.kill(os.getpid(), signal.SIGKILL)


def out_of_memory():
    sys.exit("[METAL] Command buffer execution failed: Insufficient Memory (00000008)")


def innocent_victim():
    sys.exit("[METAL] Command buffer execution failed: Innocent Victim (00000005:kIOGPUCommandBufferCallbackErrorInnocentVictim)")


def crashes():
    os.abort()


def wrong():
    raise AssertionError("the numbers differ")


def right():
    pass


def check_format(spec):
    if tuple(spec) != (4, 64, "float16"):
        raise ValueError(spec)
"""


@pytest.mark.parametrize(
    "check, stored",
    [("killed", None), ("out_of_memory", None), ("innocent_victim", None), ("crashes", False), ("wrong", False), ("right", True)],
)
def test_what_is_remembered(check, stored, monkeypatch, tmp_path):
    (tmp_path / "kernel_checks.py").write_text(CHECKS)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(nax, "_PROBE_PATH", str(tmp_path / "probes.json"))
    monkeypatch.setattr(nax, "_PROBES", {})
    assert nax.kernel_probe_passed("key", "kernel_checks", check, lambda: True) is (stored is True)
    path = tmp_path / "probes.json"
    assert (list(json.loads(path.read_text()).values()) if path.exists() else []) == (
        [] if stored is None else [stored]
    )


def test_probe_verdict_is_per_format(monkeypatch, tmp_path):
    (tmp_path / "kernel_checks.py").write_text(CHECKS, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(nax, "_PROBE_PATH", str(tmp_path / "probes.json"))
    monkeypatch.setattr(nax, "_PROBES", {})
    for bits in (4, 5, 4):
        assert nax.kernel_probe_passed(
            "wide", "kernel_checks", "check_format", lambda: True, args=((bits, 64, "float16"),)
        ) is (bits == 4)
