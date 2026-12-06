# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""hf_transfer has no win_arm64 wheel: every pyproject entry must skip native Windows on ARM and nothing else."""

from __future__ import annotations

import os

import pytest

tomllib = pytest.importorskip("tomllib")
requirements = pytest.importorskip("packaging.requirements")

_PYPROJECT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pyproject.toml")


def _hf_transfer_requirements():
    with open(_PYPROJECT, "rb") as f:
        project = tomllib.load(f)["project"]
    groups = {"dependencies": project["dependencies"], **project.get("optional-dependencies", {})}
    found = []
    for group, deps in groups.items():
        for dep in deps:
            req = requirements.Requirement(dep)
            if req.name.replace("-", "_").lower() == "hf_transfer":
                found.append((group, req))
    assert found, "no hf_transfer requirement found in pyproject.toml"
    return found


def _env(sys_platform, machine):
    return {"sys_platform": sys_platform, "platform_machine": machine, "python_version": "3.12", "extra": ""}


@pytest.mark.parametrize("group,req", _hf_transfer_requirements(), ids = lambda v: getattr(v, "name", v))
def test_native_windows_arm64_skips_hf_transfer(group, req):
    assert req.marker is not None and not req.marker.evaluate(_env("win32", "ARM64"))


@pytest.mark.parametrize(
    "sys_platform,machine",
    [("win32", "AMD64"), ("win32", "x86"), ("linux", "x86_64"), ("linux", "aarch64"), ("darwin", "arm64"), ("darwin", "x86_64")],
)
def test_every_other_platform_keeps_hf_transfer(sys_platform, machine):
    for _, req in _hf_transfer_requirements():
        assert req.marker is None or req.marker.evaluate(_env(sys_platform, machine))
