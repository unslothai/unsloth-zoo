# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""GGUF export on Windows: the converter and llama-quantize keep the fast cores without a visible window."""

import subprocess
import sys
import threading
import time
import types

import pytest

import unsloth_zoo.llama_cpp as L


@pytest.fixture
def asked(monkeypatch):
    """Stands for unsloth's helper; collects (process name, id) of every program it is asked for."""
    pids = []
    helper = types.ModuleType("studio.backend.utils.windows_power")
    helper.full_speed_without_window = lambda pid: pids.append(pid)
    for name in ("studio", "studio.backend", "studio.backend.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, helper.__name__, helper)
    return pids


SLEEP = "import os, time; print(os.getpid(), flush = True); time.sleep(3)"


def test_the_program_behind_the_shell_is_reached_once(asked, monkeypatch):
    monkeypatch.setattr(L, "IS_WINDOWS", True)
    command = f'"{sys.executable}" -c "{SLEEP}"'
    if sys.platform != "win32":
        command += "; true"  # keeps the shell alive as the parent, as cmd.exe is
    run = L._run_at_full_speed(command, shell = True, check = True, stdout = subprocess.PIPE, text = True)
    assert asked.count(int(run.stdout.split()[0])) == 1
    assert len(asked) == len(set(asked))


def test_the_python_behind_a_virtual_environment_is_reached(asked, monkeypatch, tmp_path):
    """On Windows its python.exe only starts the real Python, which is what converts."""
    monkeypatch.setattr(L, "IS_WINDOWS", True)
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(tmp_path / "venv")], check = True)
    python = tmp_path / "venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    run = L._run_at_full_speed([str(python), "-c", SLEEP], check = True, stdout = subprocess.PIPE, text = True)
    assert int(run.stdout.split()[0]) in asked
    if sys.platform == "win32":
        assert len(asked) >= 2  # the launcher and the real one


def test_programs_that_ran_before_are_left_alone(asked, monkeypatch):
    monkeypatch.setattr(L, "IS_WINDOWS", True)
    before = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        time.sleep(1.5)
        L._run_at_full_speed([sys.executable, "-c", SLEEP], stdout = subprocess.PIPE)
        assert asked and before.pid not in asked
    finally:
        before.kill()
        before.wait()


def test_errors_and_other_systems_are_as_before(asked, monkeypatch):
    failing = [sys.executable, "-c", "raise SystemExit(3)"]
    monkeypatch.setattr(L, "IS_WINDOWS", True)
    with pytest.raises(subprocess.CalledProcessError) as error:
        L._run_at_full_speed(failing, check = True)
    assert error.value.returncode == 3
    monkeypatch.setattr(L, "IS_WINDOWS", False)
    monkeypatch.setattr(threading, "Thread", lambda *a, **k: pytest.fail("a thread off Windows"))
    assert L._run_at_full_speed(failing).returncode == 3


def test_without_the_helper_it_only_runs(monkeypatch):
    monkeypatch.setattr(L, "IS_WINDOWS", True)
    monkeypatch.setitem(sys.modules, "studio.backend.utils.windows_power", None)
    assert L._run_at_full_speed([sys.executable, "-c", "print(1)"], stdout = subprocess.PIPE).stdout.split() == [b"1"]
    assert not [t for t in threading.enumerate() if getattr(t, "_target", None) is L._full_speed_for_children]
