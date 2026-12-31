# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""scripts/affected_tests.py picks the tests a pull request can affect and tells its own breaks from old ones."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "affected_tests.py"
spec = importlib.util.spec_from_file_location("affected_tests", SCRIPT)
affected = importlib.util.module_from_spec(spec)
spec.loader.exec_module(affected)

SOURCE = """LIMIT = 4

def scale(x):
    return x * LIMIT

class Cache:
    def get(self):
        return 1
"""


def test_names_of_the_changed_lines() -> None:
    assert affected.names_in(SOURCE, {4}) == {"scale"}
    assert affected.names_in(SOURCE, {1}) == {"LIMIT"}
    assert affected.names_in(SOURCE, {8}) == {"Cache", "get"}
    assert affected.names_in("@cache\ndef get(): pass\nSIZE: int = 4\n", {1, 3}) == {"get", "SIZE"}
    assert affected.names_in("def broken(:", {1}) == set()


def test_order_is_changed_tests_then_names_then_modules() -> None:
    tests = {
        "tests/test_a.py": "import unsloth_zoo.maths",
        "tests/test_b.py": "from unsloth_zoo.maths import scale",
        "tests/test_c.py": "nothing here",
        "tests/test_d.py": "scale and rare_name",
        "tests/test_e.py": "changed itself",
        "tests/test_f.py": "maths maths maths",
    }
    changed = ["unsloth_zoo/maths.py", "tests/test_e.py"]
    assert affected.order(changed, {"scale", "rare_name"}, tests) == [
        "tests/test_e.py", "tests/test_d.py", "tests/test_b.py", "tests/test_f.py", "tests/test_a.py"
    ]
    assert affected.order(["README.md", "pyproject.toml"], set(), tests) == []
    # The package itself is named by every test.
    assert affected.order(["unsloth_zoo/__init__.py"], set(), {"tests/test_g.py": "unsloth_zoo"}) == []


def test_files_of_the_workflow_are_left_out() -> None:
    done = affected.already_run((ROOT / affected.WORKFLOW).read_text(encoding = "utf-8"))
    assert "tests/test_upstream_signatures.py" in done and len(done) > 100
    assert "tests/security" in done and "tests" not in done
    # A failure in the advisory gate is only a warning.
    assert not {"tests/test_rl_replacements_cpu.py", "tests/test_temporary_patches_imports.py"} & done
    warns = "run_gate cpu-advisory python -m pytest \\\n  tests/test_x.py \\\n  -v\nrun_gate tokens python -m pytest tests/test_y.py -v"
    assert affected.already_run(warns) == {"tests/test_y.py"}
    assert affected.already_run("# tests/test_only_in_a_comment.py") == set()
    # Only three of its tests run here.
    assert "tests/test_cpu_heap_reuse.py" not in done
    assert affected.already_run("pytest tests/test_x.py -v \\\n  -k some\npytest tests/test_y.py") == {"tests/test_y.py"}


def test_mlx_files_get_their_own_process() -> None:
    files = [f"tests/test_{i}.py" for i in range(9)] + ["tests/test_mlx_x.py"]
    got = affected.batches(files)
    assert got == [files[:8], files[8:9], files[9:]]


def test_the_step_has_the_base_commit_and_runs_on_pull_requests_only() -> None:
    job = yaml.safe_load((ROOT / affected.WORKFLOW).read_text(encoding = "utf-8"))["jobs"]["core-upstream-matrix"]
    checkout = next(step for step in job["steps"] if "actions/checkout@" in step.get("uses", ""))
    assert checkout["with"]["fetch-depth"] == 2
    step = next(step for step in job["steps"] if "affected_tests.py" in step.get("run", ""))
    assert "github.event_name == 'pull_request'" in step["if"]


@pytest.fixture
def repo(tmp_path):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd = tmp_path, check = True, capture_output = True)

    def write(path, text):
        (tmp_path / path).parent.mkdir(parents = True, exist_ok = True)
        (tmp_path / path).write_text(text, encoding = "utf-8")

    git("init", "-q")
    write(affected.WORKFLOW, "")
    write("pytest.ini", "[pytest]\npythonpath = .\n")
    write("unsloth_zoo/__init__.py", "")
    write("unsloth_zoo/maths.py", SOURCE)
    write("tests/test_new.py", "from unsloth_zoo.maths import scale\ndef test_new():\n    assert scale(2) == 8\n")
    write("tests/test_old.py", "from unsloth_zoo.maths import scale\ndef test_old():\n    assert scale(2) == 9\n")
    git("add", "."), git("commit", "-qm", "base")

    def run(source, **tests):
        write("unsloth_zoo/maths.py", source)
        for name, text in tests.items():
            write(f"tests/{name}.py", text)
        git("add", "."), git("commit", "-qm", "change")
        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST")}
        # Two edits in one second can have the same size and time, and then the old bytecode is used.
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return subprocess.run([sys.executable, str(SCRIPT), "--python", sys.executable], cwd = tmp_path, env = env, capture_output = True, text = True)

    return run


def test_only_a_new_failure_is_red(repo) -> None:
    fine = repo(SOURCE.replace("x * LIMIT", "LIMIT * x"))
    assert fine.returncode == 0, fine.stdout + fine.stderr
    assert "test_old::test_old fails without this pull request too" in fine.stdout
    broken = repo(SOURCE.replace("x * LIMIT", "x + LIMIT"))
    assert broken.returncode == 1, broken.stdout + broken.stderr
    assert "::error::tests.test_new::test_new fails with this pull request" in broken.stdout
    assert "::error::tests.test_old" not in broken.stdout


def test_a_changed_file_with_an_old_failure_is_not_red(repo) -> None:
    old = "from unsloth_zoo.maths import scale\ndef test_old():\n    assert scale(2) == 9\n"
    got = repo(SOURCE, test_old = old + "def test_added():\n    assert scale(1) == 4\n")
    assert got.returncode == 0, got.stdout + got.stderr
    got = repo(SOURCE, test_old = old + "def test_added():\n    assert scale(1) == 5\n")
    assert got.returncode == 1, got.stdout + got.stderr
    assert "::error::tests.test_old::test_added" in got.stdout
    assert "::error::tests.test_old::test_old" not in got.stdout


def test_state_left_by_another_file_is_not_red(repo) -> None:
    got = repo(
        SOURCE.replace("x * LIMIT", "LIMIT * x"),
        test_leak = "import unsloth_zoo.maths as maths\ndef test_leak():\n    maths.LIMIT = 5\n",
    )
    assert got.returncode == 0, got.stdout + got.stderr
    assert "test_new::test_new passes when its file runs in its own process" in got.stdout


def test_a_crash_is_red_only_when_new(repo) -> None:
    crash = "import os\nfrom unsloth_zoo.maths import scale\ndef test_crash():\n    os._exit(3)\n"
    got = repo(SOURCE, test_crash = crash)
    assert got.returncode == 1, got.stdout + got.stderr
    assert "::error::pytest exit 3" in got.stdout
    got = repo(SOURCE.replace("x * LIMIT", "LIMIT * x"))
    assert got.returncode == 0, got.stdout + got.stderr


@pytest.mark.parametrize("started", [True, False])
def test_an_unfinished_base_run_blames_nobody(tmp_path, monkeypatch, capsys, started) -> None:
    path, test = "tests/test_x.py", "tests.test_x::test_x"

    class Run:
        def __init__(self, python, tree, deadline, out):
            self.base = out.name == "base"
            self.log = tmp_path / "log"
            self.log.write_text("")

        def __call__(self, numbered):
            if self.base and not started:
                return {"files": numbered[1], "started": False}
            return {"files": numbered[1], "started": True, "log": self.log, "seen": {test: "late" if self.base else "failed"}}

    def git(*args):
        if args[0] == "worktree":
            (Path(args[3]) / "tests").mkdir(parents = True)
            (Path(args[3]) / path).write_text("")

    monkeypatch.setattr(affected, "Run", Run)
    monkeypatch.setattr(affected, "git", git)
    monkeypatch.setattr(affected, "select", lambda base: [path])
    monkeypatch.setattr(affected.tempfile, "mkdtemp", lambda **kwargs: str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["affected_tests.py", "--python", "python"])
    assert affected.main() == 0
    assert f"::warning::{test} fails, and the time limit" in capsys.readouterr().out
