# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import ast
import collections
from pathlib import Path

_TESTS = Path(__file__).resolve().parent


def _top_level_rebinds(source):
    seen = collections.defaultdict(list)
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                seen[target.id].append(node.lineno)
    return {name: lines for name, lines in seen.items() if len(lines) > 1}


def test_no_test_module_binds_a_top_level_name_twice():
    found = {}
    for path in sorted(_TESTS.rglob("test_*.py")):
        rebinds = _top_level_rebinds(path.read_text(encoding="utf-8"))
        if rebinds:
            found[str(path.relative_to(_TESTS))] = rebinds
    assert not found, f"top-level names bound more than once (the last binding wins for the whole file): {found}"


def test_the_check_sees_a_rebound_table():
    assert _top_level_rebinds("A = {1: (1, 2, 3)}\n\ndef f():\n    return A\n\nA = {1: (1, 2)}\n") == {"A": [1, 6]}
    assert _top_level_rebinds("A = 1\nB = 2\nif True:\n    A = 3\n") == {}
