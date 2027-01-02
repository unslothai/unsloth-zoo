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

import os
from types import SimpleNamespace

import huggingface_hub
import pytest
from huggingface_hub.utils import filter_repo_objects
from unsloth_zoo import saving_utils

SHA = "a" * 40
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

    def repo_info(self, repo_id, revision = None, **kwargs):
        self.read_from = revision
        return SimpleNamespace(sha = SHA)

    def hf_hub_download(self, repo_id, filename, revision = None, **kwargs):
        self.downloaded = revision
        path = self.tmp / filename
        path.write_text(self.hub_card, encoding = "utf-8")
        return path

    def upload_folder(self, folder_path, allow_patterns = None, ignore_patterns = None, create_pr = False, **kwargs):
        _Api.folder_files = list(filter_repo_objects(
            os.listdir(folder_path), allow_patterns = allow_patterns, ignore_patterns = ignore_patterns,
        ))
        return SimpleNamespace(pr_revision = "refs/pr/7" if create_pr else None)

    upload_large_folder = upload_folder

    def upload_file(self, path_or_fileobj, path_in_repo, revision = None, parent_commit = None, **kwargs):
        assert path_in_repo == "README.md"
        _Api.cards.append((self.read_from, self.downloaded, revision, parent_commit, huggingface_hub.ModelCard(path_or_fileobj.decode("utf-8"))))


@pytest.fixture
def hub(monkeypatch, tmp_path):
    (tmp_path / "hub").mkdir()
    monkeypatch.setattr(_Api, "tmp", tmp_path / "hub", raising = False)
    monkeypatch.setattr(_Api, "cards", [])
    monkeypatch.setattr(_Api, "folder_files", [])
    monkeypatch.setattr(huggingface_hub, "HfApi", _Api)
    return monkeypatch


@CARDS
def test_merged_push_only_writes_the_first_card(hub, hub_card):
    pushed = []
    hub.setattr(_Api, "hub_card", hub_card)
    hub.setattr(huggingface_hub.ModelCard, "push_to_hub", lambda self, repo_id, **kwargs: pushed.append(repo_id))
    model = SimpleNamespace(config = SimpleNamespace(_name_or_path = "unsloth/tiny", model_type = "llama"))
    saving_utils.create_huggingface_repo(model, "user/repo", private = False, token = "t")
    assert pushed == (["user/repo"] if hub_card is None else [])


def _mlx_push(name, folder, local_card = True, **kwargs):
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        from mlx_simulation import simulate_mlx_on_torch
        simulate_mlx_on_torch()
    from unsloth_zoo.mlx import utils

    if local_card:
        (folder / "README.md").write_text("---\ntags:\n- mlx\n---\n", encoding = "utf-8")
    for file in ("config.json", "model.safetensors.index.json"):
        (folder / file).write_text("{}", encoding = "utf-8")
    args = (None, None, folder) if name == "push_to_hub_merged" else (folder,)
    getattr(utils, name)(*args, repo_id = "user/repo", **kwargs)
    assert ("config.json" in _Api.folder_files) == (kwargs.get("adapter_format") != "peft")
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
    ((read_from, downloaded, written_to, parent, card),) = _Api.cards
    assert read_from == written_to == revision
    assert downloaded == parent == SHA
    assert card.data.tags == ["mine", "new"] and card.data.license == "mit"
    assert card.text.strip() == "# My own text"


@MLX
def test_mlx_first_card_keeps_a_string_tag_whole(hub, tmp_path, name):
    assert _mlx_push(name, tmp_path, local_card = False, tags = "custom")
    assert huggingface_hub.ModelCard.load(tmp_path / "README.md").data.tags == ["mlx", "unsloth", "custom"]


def test_a_lora_in_the_peft_format_gets_a_peft_card(hub, tmp_path):
    assert _mlx_push("_push_lora_adapters_to_hub", tmp_path, local_card = False, tags = "custom", adapter_format = "peft")
    card = huggingface_hub.ModelCard.load(tmp_path / "README.md").data
    assert (card.library_name, card.tags) == ("peft", ["peft", "unsloth", "custom"])


@MLX
@pytest.mark.parametrize("hub_card", [USER_CARD, UNREADABLE], ids = ["has_them", "failed"])
def test_mlx_card_is_not_rewritten(hub, tmp_path, name, hub_card):
    hub.setattr(_Api, "hub_card", hub_card)
    assert not _mlx_push(name, tmp_path, tags = "mine")
    assert _Api.cards == []
