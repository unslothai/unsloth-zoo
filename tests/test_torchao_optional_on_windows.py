# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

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


@pytest.mark.parametrize("platform", [("linux", "x86_64"), ("darwin", "x86_64")])
def test_torchao_stays_required_elsewhere(platform):
    assert _torchao_required(*platform)


def test_torchao_is_not_required_on_linux_arm64():
    assert not _torchao_required("linux", "aarch64")


def test_apple_silicon_never_required_it():
    assert not _torchao_required("darwin", "arm64")
