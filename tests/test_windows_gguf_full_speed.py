# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import subprocess
import sys
import threading
import time

import pytest

import unsloth_zoo.llama_cpp as L


@pytest.fixture
def no_studio(monkeypatch):
    for name in [name for name in sys.modules if name.split(".")[0] == "studio"]:
        monkeypatch.delitem(sys.modules, name)
    yield
    for name in [name for name in sys.modules if name.split(".")[0] == "studio"]:
        del sys.modules[name]


@pytest.fixture
def asked(no_studio, monkeypatch, tmp_path):
    utils = tmp_path / "site" / "studio" / "backend" / "utils"
    utils.mkdir(parents = True)
    for folder in (utils, utils.parent, utils.parent.parent):
        (folder / "__init__.py").touch()
    (utils / "windows_power.py").write_text("pids = []\nfull_speed_without_window = pids.append\n", encoding = "utf-8")
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    from studio.backend.utils.windows_power import pids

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
    monkeypatch.setattr(L, "IS_WINDOWS", True)
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(tmp_path / "venv")], check = True)
    python = tmp_path / "venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    run = L._run_at_full_speed([str(python), "-c", SLEEP], check = True, stdout = subprocess.PIPE, text = True)
    assert int(run.stdout.split()[0]) in asked
    if sys.platform == "win32":
        assert len(asked) >= 2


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


def test_a_start_time_that_reads_too_early_misses_no_program(asked, monkeypatch):
    """Linux gives the start of a program up to a second early."""
    monkeypatch.setattr(L, "IS_WINDOWS", True)
    real = L.psutil.Process.create_time
    monkeypatch.setattr(L.psutil.Process, "create_time", lambda self: real(self) - 2)
    run = L._run_at_full_speed([sys.executable, "-c", SLEEP], check = True, stdout = subprocess.PIPE, text = True)
    assert int(run.stdout.split()[0]) in asked


def test_errors_and_other_systems_are_as_before(asked, monkeypatch):
    failing = [sys.executable, "-c", "raise SystemExit(3)"]
    monkeypatch.setattr(L, "IS_WINDOWS", True)
    with pytest.raises(subprocess.CalledProcessError) as error:
        L._run_at_full_speed(failing, check = True)
    assert error.value.returncode == 3
    monkeypatch.setattr(L, "IS_WINDOWS", False)
    monkeypatch.setattr(threading, "Thread", lambda *a, **k: pytest.fail("a thread off Windows"))
    assert L._run_at_full_speed(failing).returncode == 3


def test_a_slow_first_import_misses_no_program(asked, monkeypatch, tmp_path):
    monkeypatch.setattr(L, "IS_WINDOWS", True)
    for name in [name for name in sys.modules if name.split(".")[0] == "studio"]:
        del sys.modules[name]
    slow = tmp_path / "site" / "studio" / "backend" / "__init__.py"
    slow.write_text("import time\ntime.sleep(3)\n", encoding = "utf-8")
    run = L._run_at_full_speed([sys.executable, "-c", SLEEP.replace("(3)", "(6)")], stdout = subprocess.PIPE)
    from studio.backend.utils.windows_power import pids

    assert int(run.stdout.split()[0]) in pids


@pytest.mark.parametrize("own", ["studio.py", "studio/__init__.py"])
def test_a_users_own_studio_is_not_run(own, no_studio, monkeypatch, tmp_path):
    monkeypatch.setattr(L, "IS_WINDOWS", True)
    (tmp_path / own).parent.mkdir(exist_ok = True)
    (tmp_path / own).write_text("open(__file__ + '.ran', 'w').close()", encoding = "utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    L._run_at_full_speed([sys.executable, "-c", SLEEP], stdout = subprocess.PIPE)
    assert not (tmp_path / (own + ".ran")).exists()


def test_without_the_helper_it_only_runs(no_studio, monkeypatch):
    monkeypatch.setattr(L, "IS_WINDOWS", True)
    monkeypatch.setitem(sys.modules, "studio", None)
    assert L._run_at_full_speed([sys.executable, "-c", "print(1)"], stdout = subprocess.PIPE).stdout.split() == [b"1"]
    assert not [t for t in threading.enumerate() if getattr(t, "_target", None) is L._full_speed_for_children]
