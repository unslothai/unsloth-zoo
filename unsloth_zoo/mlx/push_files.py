# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Files a merged MLX push replaces in a Hub repo. Uploads only add files, so weights or an adapter from an earlier
push would stay and be loaded instead."""

import json
import os
import re
import shutil

_INDEX = "model.safetensors.index.json"
_MODELOPT = "hf_quant_config.json"
# What saving_utils._remove_previous_remote_weights removes (it needs torch), plus MLX's adapters.safetensors and the
# other shard spellings mlx-lm loads, with the .tmp of an interrupted save. Other model-*.safetensors names stay: they
# hold separate parts such as an MTP head.
_WEIGHT_FILE = re.compile(
    r"model(\.safetensors)?(-\d{5}(-of-\d{5})?)?(\.tmp)?\.safetensors|pytorch_model(-\d{5}-of-\d{5})?\.bin"
)
_STALE_FILES = frozenset({
    _INDEX, "pytorch_model.bin.index.json", _MODELOPT,
    "adapter_config.json", "adapters.safetensors", "adapter_model.safetensors", "adapter_model.bin",
})


def merged_weight_files(folder):
    """The index and weight files of the merged save in `folder`, with ModelOpt's marker if it has one; empty when the
    index does not describe a save."""
    try:
        with open(os.path.join(folder, _INDEX), encoding="utf-8") as file:
            shards = set(json.load(file)["weight_map"].values())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return set()
    if not shards or not all(os.path.isfile(os.path.join(folder, name)) for name in shards):
        return set()
    return shards | {_INDEX} | {_MODELOPT}.intersection(os.listdir(folder))


def _stale(names, weight_files):
    return sorted(
        name for name in names
        if name not in weight_files and (name in _STALE_FILES or _WEIGHT_FILE.fullmatch(name))
    )


def forget_earlier_upload(folder):
    """upload_large_folder skips files it once sent from `folder`, even to another repo or replaced there since."""
    shutil.rmtree(os.path.join(folder, ".cache", "huggingface", "upload"), ignore_errors=True)


def files_not_to_push(folder, weight_files):
    """Ignore patterns: an adapter, also one a merged save moved aside, and weights the index does not name."""
    return ["lora_adapter_before_merge*", *(_stale(os.listdir(folder), weight_files) if weight_files else ())]


def remove_stale_remote_files(api, repo_id, weight_files, revision=None, create_pr=False):
    """Delete what an earlier push left on `revision`, or propose it with `create_pr`; a failure only warns."""
    try:
        if "/" not in repo_id:   # the uploads accept a bare name, listing and committing do not
            repo_id = f"{api.whoami()['name']}/{repo_id}"
        remote = api.list_repo_files(repo_id=repo_id, repo_type="model", revision=revision)
    except Exception as error:
        print(f"Unsloth: Warning: could not list {repo_id} to remove an earlier upload's weights: {error}")
        return
    missing = sorted(weight_files.difference(remote))
    if missing:
        print(f"Unsloth: Warning: {repo_id} lacks {', '.join(missing)} after the push; kept its earlier weights.")
        return
    stale = _stale(remote, weight_files)
    if not stale:
        return
    from huggingface_hub import CommitOperationDelete
    try:
        api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            revision=revision,
            create_pr=create_pr,
            operations=[CommitOperationDelete(path_in_repo=name) for name in stale],
            commit_message="Remove weights of an earlier upload (Trained with Unsloth)",
        )
    except Exception as error:
        print(
            f"Unsloth: Warning: {repo_id} still holds {', '.join(stale)} from an earlier upload, which may be "
            f"loaded instead of the new weights; delete them on the Hub. ({error})"
        )
        return
    where = f"a pull request on {repo_id}" if create_pr else repo_id
    print(f"Unsloth: Removed {len(stale)} file(s) an earlier upload left in {where}: {', '.join(stale)}")
