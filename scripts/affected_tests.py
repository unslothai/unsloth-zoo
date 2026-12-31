#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Run the tests a pull request can affect, for a few minutes. The whole suite runs in unsloth's Core CI after the
merge; this finds most breaks before it.

Order: changed test files, tests that name a changed function or class (rare names first), then tests that name a
changed module. A file that this workflow already runs, and that can fail it, is left out. A failure counts only when
the file also fails in its own process and the base commit passes."""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ElementTree
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WORKFLOW = ".github/workflows/consolidated-tests-ci.yml"
DEADLINE = "AFFECTED_TESTS_DEADLINE"
BATCH = 8
HANG = 300  # seconds a started test may take after the limit
# Core CI gives these their own process too: they leave process state behind or time something.
ALONE = ("test_mlx", "test_moe_bnb4bit_per_expert_conversions", "test_hf_xet_fallback", "test_gemma3_forced_float32")


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], capture_output = True, encoding = "utf-8", errors = "replace", check = True
    ).stdout


def names_in(source: str, lines: set[int]) -> set[str]:
    """Functions, classes and module-level constants that contain one of `lines`."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return set()
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            first = min([node.lineno, *(decorator.lineno for decorator in node.decorator_list)])
            if not node.name.startswith("__") and lines & set(range(first, node.end_lineno + 1)):
                out.add(node.name)
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and lines & set(range(node.lineno, node.end_lineno + 1)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            out |= {target.id for target in targets if isinstance(target, ast.Name)}
    return out


def changed_names(base: str, path: str) -> set[str]:
    out = set()
    lines = {"-": set(), "+": set()}
    for match in re.finditer(
        r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", git("diff", "-U0", base, "HEAD", "--", path), re.M
    ):
        for side, start, count in (("-", match[1], match[2]), ("+", match[3], match[4])):
            lines[side] |= set(range(int(start), int(start) + int(count or 1)))
    for side, commit in (("-", base), ("+", "HEAD")):
        try:
            out |= names_in(git("show", f"{commit}:{path}"), lines[side])
        except subprocess.CalledProcessError:
            pass  # added or deleted
    return out


def order(changed: list[str], names: set[str], tests: dict[str, str]) -> list[str]:
    """Every test file the change can affect, the most likely one first. `tests` maps a path to its text."""
    words = {path: Counter(re.findall(r"\w+", text)) for path, text in tests.items()}
    rank: dict[str, int] = {}
    for name in names:
        users = [path for path in tests if name in words[path]]
        for path in users:
            rank[path] = min(rank.get(path, len(tests)), len(users))
    stems = set()
    for path in changed:
        if path.endswith(".py") and path not in tests and not path.endswith("/conftest.py"):
            if path.startswith(("unsloth_zoo/", "tests/")):
                stem = Path(path).parent.name if path.endswith("/__init__.py") else Path(path).stem
                stems.add(stem)
    stems.discard("unsloth_zoo")
    count = {path: sum(words[path][stem] for stem in stems) for path in tests}
    listed = [path for path in changed if path in tests]
    listed += sorted(rank, key = lambda path: (rank[path], path))
    listed += sorted((p for p in tests if count[p]), key = lambda path: (-count[path], path))
    return list(dict.fromkeys(listed))


def already_run(workflow: str) -> set[str]:
    """Test files, and folders given to pytest, that the workflow runs whole (a command with -k does not) and whose
    failure counts (cpu-advisory only warns)."""
    code = "\n".join(line for line in workflow.splitlines() if not line.lstrip().startswith(("#", "echo ")))
    lines = re.sub(r"\\\n\s*", " ", code).splitlines()
    code = "\n".join(line for line in lines if not re.search(" -k | cpu-advisory ", line))
    return set(re.findall(r"tests/[\w/]*test_\w+\.py|(?<=pytest )tests/\w+(?= )", code))


def select(base: str) -> list[str]:
    changed = git("diff", "--name-only", "--no-renames", base, "HEAD").splitlines()
    tests = {
        path.as_posix(): path.read_text(encoding = "utf-8")
        for path in sorted(Path("tests").rglob("test_*.py"))
    }
    names = set()
    for path in changed:
        if path.startswith("unsloth_zoo/") and path.endswith(".py"):
            names |= changed_names(base, path)
    done = already_run(Path(WORKFLOW).read_text(encoding = "utf-8"))
    return [path for path in order(changed, names, tests) if path not in done and str(Path(path).parent) not in done]


def batches(files: list[str]) -> list[list[str]]:
    """Small groups in order, each one a process."""
    out: list[list[str]] = []
    group: list[str] = []
    for path in files:
        if Path(path).name.startswith(ALONE):
            out.append([path])
            continue
        group.append(path)
        if len(group) == 1:
            out.append(group)
        if len(group) == BATCH:
            group = []
    return out


def pytest_runtest_setup(item) -> None:
    """Loaded as a pytest plugin too: no test starts after the time limit."""
    import pytest

    if time.time() > float(os.environ[DEADLINE]):
        pytest.skip("not started within the time limit")


class Run:
    def __init__(self, python: str, tree: Path, deadline: float, out: Path) -> None:
        self.python, self.tree, self.deadline, self.out = python, tree, deadline, out
        out.mkdir(parents = True, exist_ok = True)

    def __call__(self, numbered: tuple[int, list[str]]) -> dict:
        number, files = numbered
        if time.time() > self.deadline:
            return {"files": files, "started": False}
        xml, log = self.out / f"{number}.xml", self.out / f"{number}.log"
        env = dict(os.environ)
        env[DEADLINE] = str(self.deadline)
        env["UNSLOTH_COMPILE_LOCATION"] = str(self.out / f"compiled-{number}")
        env["OMP_NUM_THREADS"] = "1"
        env["PYTHONPATH"] = os.pathsep.join([str(self.tree), str(Path(__file__).resolve().parent)])
        command = [self.python, "-m", "pytest", "-v", "-rs", "--tb=short", "-p", "affected_tests"]
        command += [f"--junitxml={xml}", *files]
        with open(log, "w", encoding = "utf-8") as handle:
            try:
                code = subprocess.run(
                    command, cwd = self.tree, env = env, stdout = handle, stderr = subprocess.STDOUT,
                    timeout = self.deadline - time.time() + HANG
                ).returncode
            except subprocess.TimeoutExpired:
                code = "timeout: the last test in the log hung"
        seen: dict[str, str] = {}
        if xml.exists():
            for case in ElementTree.parse(xml).iter("testcase"):
                bad = case.find("failure") is not None or case.find("error") is not None
                skip = case.find("skipped")
                late = skip is not None and "time limit" in (skip.get("message") or "")
                name = f"{case.get('classname')}::{case.get('name')}".lstrip(":")
                state = "failed" if bad else "late" if late else "skipped" if skip is not None else "passed"
                seen[name] = "failed" if seen.get(name) == "failed" else state
        # 5 means nothing was collected: a module-level skip.
        if code not in (0, 5) and "failed" not in seen.values():
            seen[f"pytest exit {code}: {' '.join(files)}"] = "failed"
        return {"files": files, "started": True, "log": log, "seen": seen}


def file_of(test: str, files: list[str]) -> str:
    dotted = {path[:-3].replace("/", "."): path for path in files}
    return next((path for name, path in dotted.items() if re.match(re.escape(name) + r"(\W|$)", test)), "")


def main() -> int:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--base", default = "HEAD^1")
    parser.add_argument("--minutes", type = float, default = 5)
    parser.add_argument("--workers", type = int, default = 4)
    parser.add_argument("--python", help = "interpreter with the packages; without it only print the list")
    args = parser.parse_args()
    files = select(args.base)
    if not args.python:
        print("\n".join(files))
        return 0
    print(f"{len(files)} test files can be affected by this change")
    work = Path(tempfile.mkdtemp(prefix = "affected-tests-"))
    run = Run(args.python, Path.cwd(), time.time() + 60 * args.minutes, work / "head")
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(run, enumerate(batches(files))))
    ran = [r for r in results if r["started"]]
    counts = Counter(state for r in ran for state in r["seen"].values())
    failed = {}
    for result in ran:
        bad = [test for test, state in result["seen"].items() if state == "failed"]
        for test in bad:
            failed[test] = [file_of(test, result["files"])] if file_of(test, result["files"]) else result["files"]
        print(f"::group::{'FAILED ' if bad else ''}{' '.join(result['files'])}")
        print(result["log"].read_text(encoding = "utf-8", errors = "replace"))
        print("::endgroup::")
    print(f"{sum(len(r['files']) for r in ran)} of {len(files)} files started within {args.minutes:g} minutes:", dict(counts))
    if not failed:
        return 0
    # A test that is already red on the base branch is not this pull request's fault.
    tree = work / "base-tree"
    git("worktree", "add", "--detach", str(tree), args.base)
    again = sorted({path for paths in failed.values() for path in paths})
    deadline = time.time() + 60 * args.minutes
    head = Run(args.python, Path.cwd(), deadline, work / "head-alone")
    before = Run(args.python, tree, deadline, work / "base")
    with ThreadPoolExecutor(args.workers) as pool:
        alone = pool.map(head, enumerate([path] for path in again))
        base = pool.map(before, enumerate([path] for path in again if (tree / path).exists()))
        alone, base = list(alone), list(base)
    unknown = {r["files"][0] for r in base if not r["started"]}
    base = [r for r in base if r["started"]]
    late = {test for r in base for test, state in r["seen"].items() if state == "late"}
    red = {test for r in base for test, state in r["seen"].items() if state == "failed"}
    crashed = {r["files"][0] for r in base for test in r["seen"] if test.startswith("pytest exit")}
    confirmed, unfinished = {}, set()
    for result in alone:
        path = result["files"][0]
        if not result["started"] or "late" in result["seen"].values():
            unfinished.add(path)  # still counts as failed
        if result["started"]:
            confirmed.update({test: path for test, state in result["seen"].items() if state == "failed"})
    for test, paths in failed.items():
        if test not in confirmed:
            left = unfinished & set(paths)
            if left:
                confirmed[test] = min(left)
            elif not (test.startswith("pytest exit") and set(paths) & set(confirmed.values())):
                print(f"::warning::{test} passes when its file runs in its own process")
    ours = 0
    for test, path in sorted(confirmed.items()):
        if test in red or (test.startswith("pytest exit") and path in crashed):
            print(f"::warning::{test} fails without this pull request too")
        elif test in late or path in unknown:
            print(f"::warning::{test} fails, and the time limit came before it could run on the base commit")
        else:
            print(f"::error::{test} fails with this pull request and not without it")
            ours += 1
    return 1 if ours else 0


if __name__ == "__main__":
    sys.exit(main())
