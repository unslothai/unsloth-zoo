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

"""An old unsloth beside a current unsloth_zoo, or a torch past the tested range, gets one clear line at import."""

import json
import os
import subprocess
import sys
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pytest

import unsloth_zoo.version_check as vc

_ROOT = Path(__file__).resolve().parents[1]
_ZOO = ["torch<2.16.0,>=2.4.0; python_version >= '3'", "torchao>=0.13.0"]


def _install(monkeypatch, versions, requirements):
    def version(name):
        if name not in versions: raise PackageNotFoundError(name)
        return versions[name]
    monkeypatch.setattr(vc, "version", version)
    monkeypatch.setattr(vc, "requires", lambda name: requirements.get(name))
    monkeypatch.setattr(vc, "_is_editable", lambda name: False)


@pytest.mark.parametrize("unsloth, zoo, months", [
    ("2026.3.11", "2026.12.11", 9), ("2026.9.4", "2026.12.11", 3), ("2025.12.10", "2026.3.1", 3),
])
def test_an_old_unsloth_is_named_with_the_fix(monkeypatch, capsys, unsloth, zoo, months):
    _install(monkeypatch, {"unsloth": unsloth, "unsloth_zoo": zoo, "torch": "2.15.0+cu132"}, {"unsloth_zoo": _ZOO})
    vc.warn_about_versions(zoo)
    out = capsys.readouterr().out
    assert f"unsloth {unsloth} is {months} months older than unsloth_zoo {zoo}" in out
    assert f'"unsloth>={".".join(zoo.split(".")[:2])}"' in out


@pytest.mark.parametrize("unsloth", ["2026.12.14", "2026.10.1", "2027.1.1", "0+unknown"])
def test_versions_that_belong_together_print_nothing(monkeypatch, capsys, unsloth):
    _install(monkeypatch, {"unsloth": unsloth, "unsloth_zoo": "2026.12.11", "torch": "2.15.1+cu132"}, {"unsloth_zoo": _ZOO, "unsloth": ["torch==2.14.1+cu130; extra == \"cu130onlytorch2141\""]})
    vc.warn_about_versions("2026.12.11")
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("torch, package, requirements", [
    ("2.16.0+cu135", "unsloth_zoo", {"unsloth_zoo": _ZOO}),
    ("2.16.0a0+git1234", "unsloth_zoo", {"unsloth_zoo": _ZOO}),
    ("2.15.0", "unsloth", {"unsloth_zoo": _ZOO, "unsloth": ["torch<2.15.0,>=2.4.0"]}),
])
def test_a_torch_past_the_tested_range_is_named(monkeypatch, capsys, torch, package, requirements):
    _install(monkeypatch, {"unsloth": "2026.12.14", "unsloth_zoo": "2026.12.11", "torch": torch}, requirements)
    vc.warn_about_versions("2026.12.11")
    out = capsys.readouterr().out
    assert f"torch {torch} is newer than {package}" in out and out.count("To fix:") == 1


def test_a_torch_limit_for_another_platform_prints_nothing(monkeypatch, capsys):
    _install(monkeypatch, {"unsloth": "2026.12.14", "unsloth_zoo": "2026.12.11", "torch": "2.16.0"}, {"unsloth_zoo": ["torch<2.16.0; sys_platform == 'none'"]})
    vc.warn_about_versions("2026.12.11")
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("editable", [True, False])
def test_the_stale_metadata_of_an_editable_install_is_not_used(monkeypatch, capsys, tmp_path, editable):
    info = tmp_path / "unsloth-2026.3.11.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: unsloth\nVersion: 2026.3.11\nRequires-Dist: torch<2.0\n")
    (info / "direct_url.json").write_text(json.dumps({"url": "file:///src/unsloth", "dir_info": {"editable": editable}}))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(vc, "requires", lambda name: ["torch<2.0"] if name == "unsloth" else None)
    vc.warn_about_versions("2026.12.11")
    assert ("To fix:" in capsys.readouterr().out) is not editable


def test_a_source_tree_or_a_broken_install_does_not_stop_the_import(monkeypatch, capsys):
    _install(monkeypatch, {}, {})
    vc.warn_about_versions("2026.12.11")
    _install(monkeypatch, {"unsloth": "2026.12.14", "unsloth_zoo": "2026.12.11", "torch": "weird"}, {"unsloth_zoo": _ZOO})
    vc.warn_about_versions("2026.12.11")
    assert capsys.readouterr().out == ""


def test_import_prints_it(tmp_path):
    info = tmp_path / "unsloth-2026.3.11.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: unsloth\nVersion: 2026.3.11\n")
    env = {k: v for k, v in os.environ.items() if k != "UNSLOTH_ZOO_DISABLE_GPU_INIT"}
    env.update(PYTHONPATH = os.pathsep.join([str(tmp_path), str(_ROOT), env.get("PYTHONPATH", "")]), CUDA_VISIBLE_DEVICES = "", UNSLOTH_IS_PRESENT = "1")
    out = subprocess.run([sys.executable, "-c", "import unsloth_zoo; print(unsloth_zoo.__file__)"], capture_output = True, text = True, env = env, timeout = 900)
    assert str(_ROOT) in out.stdout, out.stderr[-2000:]
    assert out.stdout.count("months older than unsloth_zoo") == 1, out.stdout
