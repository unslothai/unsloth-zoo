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

import hashlib
import json
import os
import re

from unsloth_zoo.private_staging import STAGING_NOT_TO_PUSH

_INDEX = "model.safetensors.index.json"
_MODELOPT = "hf_quant_config.json"
MLX_WEIGHT = re.compile(r"model(\.safetensors)?(-\d{5}(-of-\d{5})?)?(\.tmp)?\.safetensors")
_TORCH_WEIGHT = re.compile(r"pytorch_model(-\d{5}-of-\d{5})?\.bin")
_STALE_FILES = frozenset({
    _INDEX, "pytorch_model.bin.index.json", _MODELOPT,
    "adapter_config.json", "adapters.safetensors", "adapter_model.safetensors", "adapter_model.bin",
})


def merged_weight_files(folder):
    try:
        index = (folder / _INDEX).read_bytes()
        shards = set(json.loads(index)["weight_map"].values())
        if not shards or not all(
            isinstance(name, str) and MLX_WEIGHT.fullmatch(name) and (folder / name).is_file()
            for name in shards
        ):
            return set(), None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return set(), None
    if (folder / _MODELOPT).is_file():
        shards.add(_MODELOPT)
    return shards | {_INDEX}, index


def _stale(names, weight_files):
    return sorted(
        name for name in names
        if name not in weight_files and (
            name in _STALE_FILES or MLX_WEIGHT.fullmatch(name) or _TORCH_WEIGHT.fullmatch(name)
        )
    )


def forget_earlier_upload(folder):
    # upload_large_folder's metadata is not scoped to the repo or revision.
    for part in (".cache", "huggingface", "upload"):
        folder = folder / part
        if folder.is_symlink():
            raise OSError(f"Not clearing a linked upload cache: {folder}")
    for path in folder.rglob("*.metadata"):
        path.unlink(missing_ok=True)


def files_not_to_push(folder, weight_files):
    return ["lora_adapter_before_merge*", "earlier_peft_adapter*", *STAGING_NOT_TO_PUSH, *(_stale(os.listdir(folder), weight_files) if weight_files else ())]


def remove_stale_remote_files(api, repo_id, weight_files, index, revision=None, create_pr=False):
    try:
        if "/" not in repo_id:
            repo_id = f"{api.whoami()['name']}/{repo_id}"
        info = api.repo_info(repo_id, repo_type="model", revision=revision, files_metadata=True)
        remote = {f.rfilename: f for f in info.siblings}
    except Exception as error:
        print(f"Unsloth: Warning: could not check {repo_id} for earlier weights: {error}")
        return
    missing = sorted(weight_files.difference(remote))
    if missing:
        print(f"Unsloth: Warning: {repo_id} lacks {', '.join(missing)} after the push; kept its earlier weights.")
        return
    stale = _stale(remote, weight_files)
    if not stale:
        return
    from huggingface_hub import CommitOperationDelete
    from huggingface_hub.utils.sha import git_hash

    # Another push can replace the index while our shards are still present.
    manifest = remote[_INDEX]
    matches = (manifest.lfs.sha256 == hashlib.sha256(index).hexdigest() if manifest.lfs
               else manifest.blob_id == git_hash(index))
    if not info.sha or not matches:
        print(f"Unsloth: Warning: could not verify the uploaded index on {repo_id}; kept its earlier weights.")
        return
    try:
        api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            revision=revision,
            parent_commit=info.sha,
            create_pr=create_pr,
            operations=[CommitOperationDelete(path_in_repo=name) for name in stale],
            commit_message="Remove weights of an earlier upload (Trained with Unsloth)",
        )
    except Exception as error:
        print(f"Unsloth: Warning: could not remove earlier files from {repo_id}: {', '.join(stale)} ({error})")
