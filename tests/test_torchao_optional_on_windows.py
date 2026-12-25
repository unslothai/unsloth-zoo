# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""PyTorch's own index has no current torchao for Windows: requiring it makes uv --torch-backend pick an old Unsloth."""

from pathlib import Path

import pytest

requirements = pytest.importorskip("packaging.requirements")
tomllib = pytest.importorskip("tomllib")

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _torchao_required(sys_platform, platform_machine):
    declared = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["dependencies"]
    found = [r for r in map(requirements.Requirement, declared) if r.name == "torchao"]
    assert found
    environment = {"sys_platform": sys_platform, "platform_machine": platform_machine}
    return any(r.marker is None or r.marker.evaluate(environment) for r in found)


@pytest.mark.parametrize("machine", ["AMD64", "ARM64"])
def test_torchao_is_not_required_on_windows(machine):
    assert not _torchao_required("win32", machine)


@pytest.mark.parametrize("platform", [("linux", "x86_64"), ("linux", "aarch64"), ("darwin", "x86_64")])
def test_torchao_stays_required_elsewhere(platform):
    assert _torchao_required(*platform)


def test_apple_silicon_never_required_it():
    assert not _torchao_required("darwin", "arm64")
