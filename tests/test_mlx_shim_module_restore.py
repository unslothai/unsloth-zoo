# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import sys

import pytest


@pytest.fixture(autouse=True, scope="module")
def _install_shim():
    from mlx_simulation import simulate_mlx_on_torch
    simulate_mlx_on_torch()


def _owned(name):
    prefixes = ("mlx", "mlx_lm", "mlx_vlm")
    return (
        name == "unsloth_zoo.mlx" or name.startswith("unsloth_zoo.mlx.")
        or any(name == prefix or name.startswith(f"{prefix}.") for prefix in prefixes)
    )


def _walk_parent_attributes(name):
    parts = name.split(".")
    module = sys.modules.get(parts[0])
    for part in parts[1:]:
        if module is None:
            return None
        module = getattr(module, part, None)
    return module


def test_restore_puts_parent_attributes_back():
    from mlx_simulation import restore_modules, snapshot_modules

    import unsloth_zoo.mlx.trainer  # noqa: F401
    saved = snapshot_modules(_owned)
    before = sys.modules["unsloth_zoo.mlx.trainer"]

    for name in list(sys.modules):
        if name == "unsloth_zoo.mlx" or name.startswith("unsloth_zoo.mlx."):
            sys.modules.pop(name, None)
    import unsloth_zoo.mlx.trainer  # noqa: F401,F811
    assert sys.modules["unsloth_zoo.mlx.trainer"] is not before, (
        "the re-import did not build a new module, so this proves nothing"
    )

    restore_modules(saved, _owned)

    assert sys.modules["unsloth_zoo.mlx.trainer"] is before
    assert _walk_parent_attributes("unsloth_zoo.mlx.trainer") is before, (
        "parent attribute still points at the module built under the shim"
    )
    assert _walk_parent_attributes("unsloth_zoo.mlx") is sys.modules["unsloth_zoo.mlx"]


def test_restore_drops_attributes_for_modules_it_cannot_restore():
    from mlx_simulation import restore_modules, snapshot_modules

    saved = snapshot_modules(_owned)
    # Restore all modules, or names bound by later test files go stale (issue 1131).
    original = dict(saved)
    fresh = [
        name for name in ("unsloth_zoo.mlx.trainer", "unsloth_zoo.mlx.utils")
        if name not in saved
    ]
    try:
        if not fresh:
            for name in list(sys.modules):
                if name.startswith("unsloth_zoo.mlx."):
                    sys.modules.pop(name, None)
                    saved.pop(name, None)
            fresh = ["unsloth_zoo.mlx.trainer"]

        __import__(fresh[0])
        restore_modules(saved, _owned)

        for name in fresh:
            assert _walk_parent_attributes(name) is sys.modules.get(name), name
    finally:
        restore_modules(original, _owned)


def test_the_shim_files_use_the_shared_restore():
    from pathlib import Path

    here = Path(__file__).resolve().parent
    for filename in ("test_mlx_preference.py", "test_mlx_trainer_internals.py"):
        source = (here / filename).read_text(encoding = "utf-8")
        assert "restore_modules(" in source, filename
        assert "sys.modules.update(" not in source, (
            f"{filename} restores sys.modules without repairing parent attributes"
        )
