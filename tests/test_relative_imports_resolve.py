# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A relative import transformers cannot resolve breaks saves."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "unsloth_zoo"

# Copied from transformers: match what it matches.
RELATIVE_FROM = re.compile(r"^\s*from\s+\.(\S+)\s+import", re.MULTILINE)
RELATIVE_IMPORT = re.compile(r"^\s*import\s+\.(\S+)\s*$", re.MULTILINE)


def _modules():
    return sorted(p for root in (ROOT, ROOT.parent / "unsloth_zoo_downloads") for p in root.rglob("*.py"))


def _rel(p):
    return str(p.relative_to(ROOT.parent))


@pytest.mark.parametrize("path", _modules(), ids = _rel)
def test_every_relative_import_transformers_sees_resolves_to_a_file(path):
    source = path.read_text(encoding = "utf-8")
    seen = RELATIVE_FROM.findall(source) + RELATIVE_IMPORT.findall(source)
    broken = [imp for imp in seen if not (path.parent / f"{imp}.py").is_file()]
    assert not broken, (
        f"{_rel(path)}: transformers would try to open "
        f"{_rel(path.parent)}/{broken[0]}.py during custom_object_save and "
        f"fail. Spell these absolutely: {broken}"
    )


def test_resolvable_relative_imports_are_left_alone():
    sources = "\n".join(p.read_text(encoding = "utf-8") for p in _modules())
    assert len(re.findall(r"^\s*from \.\w+ import", sources, re.MULTILINE)) > 100


def test_the_transformers_patterns_are_the_ones_we_copied():
    dynamic = pytest.importorskip("transformers.dynamic_module_utils")
    import inspect

    source = inspect.getsource(dynamic.get_relative_imports)
    assert r"from\s+\.(\S+)\s+import" in source
    assert r"import\s+\.(\S+)\s*$" in source


def test_transformers_can_walk_the_package_without_raising():
    dynamic = pytest.importorskip("transformers.dynamic_module_utils")

    for name in ("__init__.py", "device_type.py", "saving_utils.py", "loss_utils.py"):
        files = dynamic.get_relative_import_files(str(ROOT / name))
        missing = [f for f in files if not Path(f).is_file()]
        assert not missing, f"walking {name} produced unopenable paths: {missing}"


def test_the_import_it_died_on_is_actually_gone():
    for name in ("__init__.py", "device_type.py"):
        source = (ROOT / name).read_text(encoding = "utf-8")
        assert "from .mlx.runtime import" not in source
        assert "from unsloth_zoo.mlx.runtime import" in source


def test_the_module_it_could_not_find_exists_and_is_nested():
    assert (ROOT / "mlx" / "runtime.py").is_file()
    assert not (ROOT / "mlx.runtime.py").exists()
