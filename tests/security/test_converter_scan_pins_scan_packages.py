# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Pins converter_scan's patterns to scripts/scan_packages.py, not in the wheel."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import scan_packages as canonical  # noqa: E402


def _load_converter_scan():
    """Load by path: importing unsloth_zoo.converter_scan runs device detection."""
    path = REPO_ROOT / "unsloth_zoo" / "converter_scan.py"
    spec = importlib.util.spec_from_file_location("converter_scan_under_test_pin", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


vendored = _load_converter_scan()


def _canonical_pattern_names():
    return {name for name in dir(canonical) if name.startswith("RE_")}


def test_every_vendored_pattern_exists_in_canonical():
    missing = sorted(set(vendored.VENDORED_PATTERNS) - _canonical_pattern_names())
    assert not missing, f"vendored patterns absent from scripts/scan_packages.py: {missing}"


@pytest.mark.parametrize("name", sorted(vendored.VENDORED_PATTERNS))
def test_vendored_pattern_is_byte_identical(name):
    theirs = getattr(canonical, name)
    ours = vendored.VENDORED_PATTERNS[name]
    assert ours.pattern == theirs.pattern, (
        f"{name} drifted from scripts/scan_packages.py. Update the canonical "
        f"scanner first, then copy the pattern into unsloth_zoo/converter_scan.py."
    )
    assert ours.flags == theirs.flags, f"{name} flags drifted: {ours.flags} != {theirs.flags}"


def test_every_canonical_pattern_is_accounted_for():
    accounted = set(vendored.VENDORED_PATTERNS) | set(vendored.PATTERNS_NOT_VENDORED)
    unaccounted = sorted(_canonical_pattern_names() - accounted)
    assert not unaccounted, (
        f"scripts/scan_packages.py grew patterns that unsloth_zoo/converter_scan.py "
        f"neither vendors nor lists in PATTERNS_NOT_VENDORED: {unaccounted}"
    )


def test_omissions_are_still_real_patterns():
    stale = sorted(set(vendored.PATTERNS_NOT_VENDORED) - _canonical_pattern_names())
    assert not stale, f"PATTERNS_NOT_VENDORED names patterns canonical no longer has: {stale}"


def test_omissions_carry_a_reason():
    for name, reason in vendored.PATTERNS_NOT_VENDORED.items():
        assert reason and reason.strip(), f"{name} is omitted with no reason given"


def test_no_pattern_is_both_vendored_and_omitted():
    overlap = sorted(set(vendored.VENDORED_PATTERNS) & set(vendored.PATTERNS_NOT_VENDORED))
    assert not overlap, overlap


def test_vendored_set_covers_what_check_py_file_consumes():
    import ast
    import inspect
    import textwrap

    source = textwrap.dedent(inspect.getsource(canonical.check_py_file))
    used = {
        node.id
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Name) and node.id.startswith("RE_")
    }
    assert used, "failed to parse RE_* names out of check_py_file"
    missing = sorted(used - set(vendored.VENDORED_PATTERNS))
    assert not missing, (
        f"check_py_file consumes patterns the export-path scanner does not vendor: {missing}"
    )
