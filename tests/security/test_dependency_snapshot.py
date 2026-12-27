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

from __future__ import annotations

import ast
import importlib.util
import io
import json
import re
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "dependency-snapshot.yml"
SHA = "a" * 40

_spec = importlib.util.spec_from_file_location(
    "dependency_snapshot", REPO_ROOT / "scripts" / "dependency_snapshot.py"
)
ds = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ds)


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    pytest.importorskip("tomllib")

    def resolve(specs, platform, no_deps = False):
        return {(ds.base_name(s), "1.0") for s in specs} | {(f"extra-{i}", "2.0") for i in range(80)}

    monkeypatch.setattr(ds, "resolve", resolve)
    project = (REPO_ROOT / "pyproject.toml").read_text(encoding = "utf-8")
    (tmp_path / "pyproject.toml").write_text(project, encoding = "utf-8")
    (tmp_path / "unsloth_zoo").mkdir()
    (tmp_path / "unsloth_zoo" / "vllm_bnb.py").write_text('SPEC = "vllm-bnb-plugin==9.9"')
    return ds.build(REPO_ROOT, tmp_path, SHA, "refs/heads/main", ds.REPOSITORY)


def test_snapshot_format(snapshot):
    assert {"version", "sha", "ref", "job", "detector", "scanned", "manifests"} == set(snapshot)
    assert set(snapshot["manifests"]) == {
        ds.MANIFEST,
        *(f"{file} (packages this file installs)" for file in ds.CODE_INSTALLS),
    }
    item = snapshot["manifests"][ds.MANIFEST]
    assert "vllm-bnb-plugin@1.0" in item["resolved"]
    assert item["file"]["source_location"] == "pyproject.toml"
    resolved = item["resolved"]
    assert resolved["transformers@1.0"]["relationship"] == "direct"
    assert resolved["extra-1@2.0"]["relationship"] == "indirect"
    assert resolved["mlx@1.0"]["package_url"] == "pkg:pypi/mlx@1.0"
    assert not any(key.startswith("unsloth") for key in resolved)
    assert ds.refusal(snapshot) is None


def test_a_hollow_snapshot_is_refused_and_not_sent(snapshot, tmp_path, monkeypatch):
    sent = []
    monkeypatch.setenv("GITHUB_TOKEN", "not-a-token")
    monkeypatch.setattr(ds, "submit", lambda *args: sent.append(args) or "")
    path = tmp_path / "snapshot.json"
    for bad in ({"manifests": {}}, {"sha": ""}, {"ref": "main"}):
        path.write_text(json.dumps({**snapshot, **bad}))
        assert ds.refusal({**snapshot, **bad})
        assert ds.main(["submit", str(path)]) == 1 and not sent
    path.write_text(json.dumps(snapshot))
    assert ds.main(["submit", str(path)]) == 0 and len(sent) == 1


@pytest.mark.parametrize("result, sent", [("SUCCESS", True), ("ACCEPTED", True), ("INVALID", False), (None, False)])
def test_a_201_counts_only_when_github_took_the_snapshot(monkeypatch, result, sent):
    answer = json.dumps({"id": 1, "result": result, "message": "why"}).encode()
    monkeypatch.setattr(ds.urllib.request, "urlopen", lambda *args, **kwargs: io.BytesIO(answer))
    if sent:
        assert ds.submit({}, ds.REPOSITORY, "not-a-token") == f"{result}: why"
    else:
        with pytest.raises(SystemExit, match = "refused the snapshot"):
            ds.submit({}, ds.REPOSITORY, "not-a-token")


def _installs(source: str) -> list:
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.List, ast.Tuple)):
            words = [e.value for e in node.elts if isinstance(e, ast.Constant)]
            if "install" in words and {"pip", "pip3", "uv"} & set(words):
                found.append(node.lineno)
        elif isinstance(node, ast.Call) and node.args:
            name = getattr(node.func, "attr", None) or getattr(node.func, "id", "")
            literal = isinstance(node.args[0], (ast.Constant, ast.JoinedStr))
            text = ast.unparse(node.args[0]) if literal else ""
            if name == "_pip_install_command":
                found.append(node.lineno)
            elif name in ("system", "popen", "run", "Popen", "call", "check_call", "check_output"):
                if re.search(r"\bpip3?\b.*\binstall\b", text):
                    found.append(node.lineno)
    return found


def test_every_install_in_the_code_is_listed():
    """Dependabot cannot see these installs, so CODE_INSTALLS must list them all."""
    assert _installs('subprocess.run([sys.executable, "-m", "pip", "install", "x"])')
    assert _installs('os.system("pip install x")')
    assert not _installs('raise ImportError("pip install x")')
    found = {
        path.relative_to(REPO_ROOT).as_posix(): len(lines)
        for package in ("unsloth_zoo", "unsloth_zoo_downloads")
        for path in (REPO_ROOT / package).rglob("*.py")
        if "install" in (source := path.read_text(encoding = "utf-8")) and (lines := _installs(source))
    }
    listed = {file: count for file, (count, _, _) in ds.CODE_INSTALLS.items()}
    assert found == listed, "update CODE_INSTALLS in scripts/dependency_snapshot.py"
    for file, (_, packages, _) in ds.CODE_INSTALLS.items():
        text = (REPO_ROOT / file).read_text(encoding = "utf-8")
        for name in packages:
            assert re.search(rf"[\"']{name.replace('-', '[-_]')}\b", text), f"{file}: {name}"


def test_a_pinned_version_comes_from_the_code(tmp_path):
    (tmp_path / "unsloth_zoo").mkdir()
    (tmp_path / "unsloth_zoo" / "vllm_bnb.py").write_text('SPEC = "vllm-bnb-plugin==9.9"')
    assert ds.code_specs(tmp_path, "unsloth_zoo/vllm_bnb.py") == ["vllm-bnb-plugin==9.9"]
    assert ds.code_specs(tmp_path, "unsloth_zoo/llama_cpp.py") == []


def test_the_workflow_is_safe_to_hold_a_write_token():
    document = yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))
    triggers = document.get(True) or document.get("on")
    assert set(triggers) == {"push", "schedule", "workflow_dispatch"}
    assert set(triggers["push"]["branches"]) == {"main", "pip"}
    assert {"pyproject.toml", *ds.CODE_INSTALLS} <= set(triggers["push"]["paths"])
    assert "github.ref" not in document["concurrency"]["group"], "an older run could be sent last"
    assert document["permissions"] == {"contents": "read"}
    build, submit = document["jobs"]["build"], document["jobs"]["submit"]
    assert "permissions" not in build and submit["permissions"] == {"contents": "write"}
    assert submit["needs"] == "build" and "pip-branch" not in json.dumps(submit)
    assert not any("pip-branch/" in step.get("run", "") for step in build["steps"])
