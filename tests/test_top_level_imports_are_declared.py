# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Module-level third-party imports must be declared; unsloth_zoo imports them eagerly."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    tomllib = pytest.importorskip("tomli")

ROOT = Path(__file__).resolve().parents[1]

DISTRIBUTION = {"PIL": "pillow"}

# Imported at module level but deliberately undeclared: each is a hard requirement of the declared dependency that guarantees it, not a resolver accident.
GUARANTEED_BY = {"safetensors": "transformers"}

# Imported only when vLLM is installed, and every vLLM requires it.
ONLY_WITH_VLLM = {"msgspec": {"vllm_lora_request.py"}}


def _normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _declared() -> set[str]:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding = "utf-8"))["project"]
    return {_normalise(re.split(r"[<>=!~ ;\[]", spec, maxsplit = 1)[0]) for spec in project["dependencies"]}


def _module_level_imports() -> dict[str, list[str]]:
    # sys.stdlib_module_names is 3.10+; on the 3.9 floor this check is left to the newer lanes.
    stdlib = getattr(sys, "stdlib_module_names", None)
    if stdlib is None:
        pytest.skip("needs sys.stdlib_module_names (Python 3.10+)")
    found: dict[str, list[str]] = {}
    for path in sorted([*(ROOT / "unsloth_zoo").glob("*.py"), *(ROOT / "unsloth_zoo_downloads").glob("*.py")]):
        for node in ast.parse(path.read_text(encoding = "utf-8")).body:
            if isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module.split(".")[0]]
            else:
                continue
            for name in names:
                if name in stdlib or name in {"unsloth_zoo", "unsloth_zoo_downloads"}:
                    continue
                found.setdefault(name, []).append(path.name)
    return found


def test_module_level_imports_are_declared_dependencies():
    declared = _declared()
    imports = _module_level_imports()
    assert {"torch", "transformers", "requests"} <= set(imports), (
        "the scan found fewer module-level imports than the zoo has; it would pass on nothing"
    )
    missing = {
        name: sorted(set(files))
        for name, files in imports.items()
        if _normalise(DISTRIBUTION.get(name, name)) not in declared
        and _normalise(GUARANTEED_BY.get(name, "")) not in declared
        and not set(files) <= ONLY_WITH_VLLM.get(name, set())
    }
    assert not missing, (
        f"imported at module level but not in [project].dependencies: {missing}. Declare them, "
        "or move the import inside the function that needs it."
    )


def test_every_guarantor_is_itself_declared():
    declared = _declared()
    assert all(_normalise(dep) in declared for dep in GUARANTEED_BY.values())


def test_vllm_only_modules_are_imported_behind_the_vllm_check():
    modules = {Path(file).stem for files in ONLY_WITH_VLLM.values() for file in files}
    imported = set()
    for path in sorted((ROOT / "unsloth_zoo").rglob("*.py")):
        source = path.read_text(encoding = "utf-8")
        if not any(module in source for module in modules):
            continue
        tree = ast.parse(source)
        guarded = {
            node
            for block in ast.walk(tree)
            if isinstance(block, ast.If)
            and ast.unparse(block.test) == "importlib.util.find_spec('vllm') is not None"
            for child in block.body
            for node in ast.walk(child)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or "", *(alias.name for alias in node.names)]
            else:
                continue
            for module in modules & {name.split(".")[-1] for name in names}:
                assert node in guarded, f"{path.name}:{node.lineno} imports {module} without checking for vLLM"
                imported.add(module)
    assert imported == modules
