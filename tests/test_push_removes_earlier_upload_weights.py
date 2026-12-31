# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


"""A merged push removes weights and an adapter an earlier upload left in the repo; other files stay."""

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
def remote(hub_events, monkeypatch, request):
    from huggingface_hub import HfApi
    events, _ = hub_events
    files = set(getattr(request, "param", EARLIER))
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


T4_PIECES = {
    "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model.safetensors.index.json",
    "temp_split_0a1b2c3d_000.safetensors",
}


@pytest.mark.parametrize("remote", [EARLIER - {"model.safetensors"} | T4_PIECES], indirect = True)
@pytest.mark.parametrize("low_disk", [False, True])
def test_t4_push_removes_the_pieces_an_older_version_uploaded(hub_events, remote, tmp_path, monkeypatch, low_disk):
    list_repo_files, deletions = remote
    base = _tiny_llama_dir(str(tmp_path / "base"))
    _as_t4_with_large_single_shard(monkeypatch)
    merge_and_overwrite_lora(
        lambda *a, **k: base, _peft_model(base), tokenizer = None, save_directory = TARGET,
        push_to_hub = True, token = "hf_fake", save_method = "merged_16bit", low_disk_space_usage = low_disk,
    )
    after = set(list_repo_files(None, TARGET))
    assert {f for f in after if "safetensors" in f} == {"model.safetensors"}
    assert {"README.md", "notes.txt"} <= after
    assert set(deletions) == T4_PIECES | {"adapter_config.json", "adapter_model.safetensors"}


def test_same_layout_push_deletes_only_the_earlier_adapter(hub_events, remote, tmp_path):
    list_repo_files, deletions = remote
    base = _tiny_llama_dir(str(tmp_path / "base"))
    merge_and_overwrite_lora(
        lambda *a, **k: base, _peft_model(base), tokenizer = None, save_directory = TARGET,
        push_to_hub = True, token = "hf_fake", save_method = "merged_16bit", low_disk_space_usage = False,
    )
    assert sorted(deletions) == ["adapter_config.json", "adapter_model.safetensors"]
    assert "model.safetensors" in set(list_repo_files(None, TARGET))


class _Api:
    def __init__(self, files, list_error = None, commit_error = None):
        self.files, self.list_error, self.commit_error, self.deleted = files, list_error, commit_error, None

    def list_repo_files(self, repo_id, repo_type = None):
        if self.list_error: raise self.list_error
        return self.files

    def create_commit(self, repo_id, operations, **kwargs):
        if self.commit_error: raise self.commit_error
        self.deleted = sorted(op.path_in_repo for op in operations)


def test_unlisted_repo_only_warns(capsys):
    from unsloth_zoo.saving_utils import _remove_previous_remote_weights
    api = _Api([], list_error = OSError("offline"))
    assert _remove_previous_remote_weights(api, TARGET, ["model.safetensors"]) == []
    assert "could not list" in capsys.readouterr().out


def test_failed_delete_warns_with_the_stale_names(capsys):
    from unsloth_zoo.saving_utils import _remove_previous_remote_weights
    api = _Api(["model.safetensors", "adapter_config.json", "README.md"], commit_error = OSError("403"))
    assert _remove_previous_remote_weights(api, TARGET, ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]) == []
    out = capsys.readouterr().out
    assert "adapter_config.json, model.safetensors" in out and "delete them on the Hub" in out


def test_four_bit_single_file_push_drops_the_earlier_shards():
    from unsloth_zoo.saving_utils import _remove_previous_remote_weights
    api = _Api([
        "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model.safetensors.index.json",
        "model.safetensors", "config.json",
    ])
    _remove_previous_remote_weights(api, TARGET, ["model.safetensors"])
    assert api.deleted == ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model.safetensors.index.json"]


def test_push_drops_the_modelopt_config_of_a_quantized_checkpoint():
    # It would make the uploaded 16-bit weights load as FP8.
    from unsloth_zoo.saving_utils import _remove_previous_remote_weights
    api = _Api(["model.safetensors", "hf_quant_config.json", "config.json"])
    _remove_previous_remote_weights(api, TARGET, ["model.safetensors"])
    assert api.deleted == ["hf_quant_config.json"]
