# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest

try:
    import tomllib
except ImportError:  # Python < 3.11
    tomllib = pytest.importorskip("tomli")
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def _requests_specs():
    data = tomllib.loads(PYPROJECT.read_text())
    project = data["project"]
    lists = [project.get("dependencies", [])] + list(project.get("optional-dependencies", {}).values())
    return [Requirement(r) for deps in lists for r in deps if Requirement(r).name == "requests"]


def test_requests_floor_excludes_netrc_leak():
    specs = _requests_specs()
    assert specs
    for req in specs:
        assert not req.specifier.contains(Version("2.32.3")), str(req)
        assert req.specifier.contains(Version("2.32.4")), str(req)
