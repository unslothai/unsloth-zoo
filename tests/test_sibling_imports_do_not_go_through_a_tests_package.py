# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""unsloth ships tests/__init__.py, so under its CI importing siblings via tests. fails."""

import ast
import pathlib

TESTS = pathlib.Path(__file__).resolve().parent


def _imports_through_the_tests_package(source: str) -> list:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if not node.level and (node.module or "").split(".")[0] == "tests":
                found.append(f"from {node.module} import ...")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "tests":
                    found.append(f"import {alias.name}")
    return found


def test_the_pattern_is_recognized():
    assert _imports_through_the_tests_package("from tests.a import b") == [
        "from tests.a import ..."
    ]
    assert _imports_through_the_tests_package("import tests.a") == ["import tests.a"]
    assert _imports_through_the_tests_package("from .a import b") == []
    assert _imports_through_the_tests_package("from testsuite import b") == []
    assert _imports_through_the_tests_package("from a import tests") == []


def _scan_the_suite() -> dict:
    offenders = {}
    for path in sorted(TESTS.rglob("*.py")):
        hits = _imports_through_the_tests_package(
            path.read_text(encoding = "utf-8", errors = "replace")
        )
        if hits:
            offenders[path.relative_to(TESTS).as_posix()] = hits
    return offenders


def test_the_guard_scans_itself():
    here = pathlib.Path(__file__).resolve()
    assert _imports_through_the_tests_package(here.read_text(encoding = "utf-8")) == []
    assert here in set(TESTS.rglob("*.py"))


def test_no_test_file_imports_a_sibling_through_the_tests_package():
    offenders = _scan_the_suite()
    assert not offenders, (
        "these reach a sibling through `tests.`, which binds to another "
        f"project's package under unsloth's CI: {offenders}. Import the module "
        "by name after putting this directory on sys.path instead."
    )
