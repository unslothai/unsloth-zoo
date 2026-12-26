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

"""Pushing a model again keeps the model card the user has on the Hub (mocked Hub)."""

import ast
import fnmatch
import os
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub
import pytest

MLX_UTILS = Path(__file__).resolve().parents[1] / "unsloth_zoo" / "mlx" / "utils.py"
USER_CARD = """---
license: mit
tags:
- mine
---

# My own text
"""
UNREADABLE = ConnectionError("the Hub did not answer")
CARDS = pytest.mark.parametrize("hub_card", [None, USER_CARD, UNREADABLE], ids = ["new", "old", "failed"])


class _Api:
    hub_card = None
    folder_files = []
    cards = []

    def __init__(self, token = None):
        pass

    def create_repo(self, repo_id, **kwargs):
        return f"https://huggingface.co/{repo_id}"

    def file_exists(self, repo_id, filename, revision = None):
        if isinstance(self.hub_card, Exception):
            raise self.hub_card
        return self.hub_card is not None

    def hf_hub_download(self, repo_id, filename, revision = None, force_download = False):
        if isinstance(self.hub_card, Exception):
            raise self.hub_card
        path = os.path.join(self.tmp, "hub_README.md")
        with open(path, "w", encoding = "utf-8") as file:
            file.write(self.hub_card)
        return path

    def upload_folder(self, folder_path, allow_patterns = None, ignore_patterns = None, create_pr = False, **kwargs):
        _Api.folder_files = [
            name for name in os.listdir(folder_path)
            if (allow_patterns is None or any(fnmatch.fnmatch(name, p) for p in allow_patterns))
            and not any(fnmatch.fnmatch(name, p) for p in ignore_patterns or [])
        ]
        return SimpleNamespace(pr_revision = "refs/pr/7" if create_pr else None)

    upload_large_folder = upload_folder

    def upload_file(self, path_or_fileobj, path_in_repo, revision = None, **kwargs):
        assert path_in_repo == "README.md"
        _Api.cards.append((revision, huggingface_hub.ModelCard(path_or_fileobj.decode("utf-8"))))


@pytest.fixture
def hub(monkeypatch, tmp_path):
    (tmp_path / "hub").mkdir()
    monkeypatch.setattr(_Api, "tmp", str(tmp_path / "hub"), raising = False)
    monkeypatch.setattr(_Api, "cards", [])
    monkeypatch.setattr(_Api, "folder_files", [])
    monkeypatch.setattr(huggingface_hub, "HfApi", _Api)
    return monkeypatch


@CARDS
def test_merged_push_only_writes_the_first_card(hub, hub_card):
    saving_utils = pytest.importorskip("unsloth_zoo.saving_utils")
    pushed = []
    hub.setattr(_Api, "hub_card", hub_card)
    hub.setattr(huggingface_hub.ModelCard, "push_to_hub", lambda self, repo_id, **kwargs: pushed.append(repo_id))
    model = SimpleNamespace(config = SimpleNamespace(_name_or_path = "unsloth/tiny", model_type = "llama"))
    saving_utils.create_huggingface_repo(model, "user/repo", private = False, token = "t")
    assert pushed == (["user/repo"] if hub_card is None else [])


def _mlx_push(name, folder, **kwargs):
    """Read with ast, not imported: importing mlx/utils.py pulls in mlx."""
    nodes = [
        node for node in ast.parse(MLX_UTILS.read_text(encoding = "utf-8")).body
        if getattr(node, "name", None) == name
        or (isinstance(node, ast.Assign) and "_DEFAULT_COMMIT_" in getattr(node.targets[0], "id", ""))
    ]
    namespace = {
        "os": os,
        "Path": Path,
        "_ensure_hub_repo_visibility": lambda *args: None,
        "_MODEL_SIDECAR_SUFFIXES": (".json",),
    }
    exec(compile(ast.Module(body = nodes, type_ignores = []), str(MLX_UTILS), "exec"), namespace)
    for file in ("README.md", "config.json", "model.safetensors.index.json"):
        (folder / file).write_text("---\ntags:\n- mlx\n---\n" if file == "README.md" else "{}")
    args = (None, None, folder) if name == "push_to_hub_merged" else (folder,)
    namespace[name](*args, repo_id = "user/repo", **kwargs)
    assert "config.json" in _Api.folder_files
    return "README.md" in _Api.folder_files


MLX = pytest.mark.parametrize("name", ["push_to_hub_merged", "_push_lora_adapters_to_hub"])


@MLX
@CARDS
@pytest.mark.parametrize("message", [None, "mine"])
def test_mlx_pushes_only_write_the_first_card(hub, tmp_path, name, hub_card, message):
    hub.setattr(_Api, "hub_card", hub_card)
    assert _mlx_push(name, tmp_path, commit_message = message) is (hub_card is None)
    assert _Api.cards == []


@MLX
@pytest.mark.parametrize(
    "kwargs, revision",
    [({}, None), ({"revision": "branch"}, "branch"), ({"create_pr": True}, "refs/pr/7")],
)
def test_mlx_tags_are_added_to_the_card_on_the_hub(hub, tmp_path, name, kwargs, revision):
    hub.setattr(_Api, "hub_card", USER_CARD)
    assert not _mlx_push(name, tmp_path, tags = ["mine", "new"], **kwargs)
    ((written_to, card),) = _Api.cards
    assert written_to == revision
    assert card.data.tags == ["mine", "new"] and card.data.license == "mit"
    assert card.text.strip() == "# My own text"


@MLX
@pytest.mark.parametrize("hub_card", [USER_CARD, UNREADABLE], ids = ["has_them", "failed"])
def test_mlx_card_is_not_rewritten(hub, tmp_path, name, hub_card):
    hub.setattr(_Api, "hub_card", hub_card)
    assert not _mlx_push(name, tmp_path, tags = "mine")
    assert _Api.cards == []
