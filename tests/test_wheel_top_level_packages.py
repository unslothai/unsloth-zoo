# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import sys

import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_PACKAGES = ["unsloth_zoo", "unsloth_zoo_downloads"]

# Names other wheels also write into, so unsloth_zoo must never claim them.
_SHARED_TOP_LEVEL = ("test", "tests", "doc", "docs", "example", "examples", "scripts")


def _find_config():
    if sys.version_info < (3, 11):
        pytest.skip("tomllib needs Python 3.11+")
    import tomllib

    with open(os.path.join(_REPO_ROOT, "pyproject.toml"), "rb") as f:
        data = tomllib.load(f)
    return data["tool"]["setuptools"]["packages"]["find"]


def _discover(config):
    # PEP420PackageFinder also counts directories without __init__.py.
    from setuptools.discovery import PEP420PackageFinder

    found = PEP420PackageFinder.find(
        where = _REPO_ROOT,
        include = tuple(config.get("include", ("*",))),
        exclude = tuple(config.get("exclude", ())),
    )
    return sorted(p for p in found if "." not in p)


def test_config_excludes_the_shared_trees():
    config = _find_config()
    assert config.get("include") == [
        "unsloth_zoo",
        "unsloth_zoo.*",
        "unsloth_zoo_downloads",
        "unsloth_zoo_downloads.*",
    ]
    for name in ("tests*", "scripts*"):
        assert name in config.get("exclude", []), f"{name} must stay excluded"


def test_a_sibling_of_the_package_is_not_discovered(tmp_path):
    from setuptools.discovery import PEP420PackageFinder

    (tmp_path / "unsloth_zoo").mkdir()
    (tmp_path / "unsloth_zoo" / "__init__.py").touch()
    (tmp_path / "unsloth_zoo_cache").mkdir()
    (tmp_path / "unsloth_zoo_cache" / "blob.py").touch()
    (tmp_path / "unsloth_zoo_downloads_cache").mkdir()
    (tmp_path / "unsloth_zoo_downloads_cache" / "blob.py").touch()
    config = _find_config()
    found = PEP420PackageFinder.find(
        where = str(tmp_path),
        include = tuple(config["include"]),
        exclude = tuple(config["exclude"]),
    )
    assert sorted(found) == ["unsloth_zoo"]


def test_only_the_two_packages_are_discovered():
    top_level = _discover(_find_config())
    assert top_level == _PACKAGES, f"unexpected top-level packages: {top_level}"


def test_shared_names_are_never_discovered():
    top_level = set(_discover(_find_config()))
    assert not top_level.intersection(_SHARED_TOP_LEVEL)


def test_package_payload_is_untouched():
    from setuptools.discovery import PEP420PackageFinder

    config = _find_config()
    found = PEP420PackageFinder.find(
        where = _REPO_ROOT,
        include = tuple(config["include"]),
        exclude = tuple(config["exclude"]),
    )
    assert "unsloth_zoo" in found
    assert "unsloth_zoo._vendored" in found
    assert "unsloth_zoo_downloads" in found
    assert len(found) > 10, f"only found {len(found)} packages, discovery is wrong"
