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


"""A merged push to a repo that already holds an earlier upload: Hub uploads only add files, so after a T4 re-split
push the old single `model.safetensors` stayed and transformers loaded it before the new index. Stale weight files
and an earlier adapter are removed in one commit; files of this push and other files stay."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_t4_split_push_uploads_final_shards import (  # noqa: E402
    TARGET, _as_t4_with_large_single_shard, _final_folder_shards, _peft_model, _tiny_llama_dir, hub_events,  # noqa: F401
)
from unsloth_zoo.saving_utils import merge_and_overwrite_lora  # noqa: E402

EARLIER = {"model.safetensors", "adapter_config.json", "adapter_model.safetensors", "README.md", "notes.txt"}


@pytest.fixture
def remote(hub_events, monkeypatch):
    from huggingface_hub import HfApi
    events, _ = hub_events
    files = set(EARLIER)
    deletions = []

    def list_repo_files(self, repo_id, *args, **kwargs):
        uploaded = set()
        for kind, item in events:
            uploaded |= set(item) if kind == "folder" else {item}
        return sorted((files | uploaded) - set(deletions))

    def create_commit(self, repo_id, operations, *args, **kwargs):
        deletions.extend(op.path_in_repo for op in operations)

    monkeypatch.setattr(HfApi, "list_repo_files", list_repo_files)
    monkeypatch.setattr(HfApi, "create_commit", create_commit)
    return list_repo_files, deletions


@pytest.mark.parametrize("low_disk", [False, True])
def test_t4_split_push_removes_the_earlier_single_file(hub_events, remote, tmp_path, monkeypatch, low_disk):
    events, snapshots = hub_events
    list_repo_files, deletions = remote
    base = _tiny_llama_dir(str(tmp_path / "base"))
    _as_t4_with_large_single_shard(monkeypatch)
    merge_and_overwrite_lora(
        lambda *a, **k: base, _peft_model(base), tokenizer = None, save_directory = TARGET,
        push_to_hub = True, token = "hf_fake", save_method = "merged_16bit", low_disk_space_usage = low_disk,
    )
    after = set(list_repo_files(None, TARGET))
    shards = {f for f in after if f.endswith(".safetensors") and f.startswith("model")}
    assert len(shards) > 1 and "model.safetensors" not in after, sorted(after)
    assert "model.safetensors.index.json" in after
    assert not {"adapter_config.json", "adapter_model.safetensors"} & after
    assert {"README.md", "notes.txt"} <= after
    assert sorted(deletions) == ["adapter_config.json", "adapter_model.safetensors", "model.safetensors"]


def test_same_layout_push_deletes_only_the_earlier_adapter(hub_events, remote, tmp_path):
    list_repo_files, deletions = remote
    base = _tiny_llama_dir(str(tmp_path / "base"))
    merge_and_overwrite_lora(
        lambda *a, **k: base, _peft_model(base), tokenizer = None, save_directory = TARGET,
        push_to_hub = True, token = "hf_fake", save_method = "merged_16bit", low_disk_space_usage = False,
    )
    assert sorted(deletions) == ["adapter_config.json", "adapter_model.safetensors"]
    assert "model.safetensors" in set(list_repo_files(None, TARGET))
