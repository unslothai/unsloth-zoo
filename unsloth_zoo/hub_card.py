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

"""Keeps the model card a user already has on the Hub when a model is pushed there again."""


def keep_hub_model_card(api, repo_id, revision = None):
    """True when the repo has a card, or when the Hub cannot say: a card that may exist is never replaced."""
    try:
        keep = api.file_exists(repo_id, "README.md", revision = revision)
    except Exception as exc:
        print(f"Unsloth: Could not check {repo_id} for a model card ({exc}), so none is uploaded.")
        return True
    if keep:
        print(f"Unsloth: {repo_id} already has a model card, so it is kept.")
    return keep


def add_tags_to_hub_model_card(api, repo_id, tags, revision = None, create_pr = False, commit = None):
    """Adds `tags` to the card on the Hub and leaves its text and other metadata alone."""
    tags = [tags] if isinstance(tags, str) else list(tags or [])
    if create_pr:
        # On the pull request `commit` opened, never on the branch it targets.
        revision = getattr(commit, "pr_revision", None)
        if revision is None:
            return
    if not tags:
        return
    try:
        from huggingface_hub import ModelCard
        # force_download: never fall back to an older cached card.
        card = ModelCard.load(
            api.hf_hub_download(repo_id, "README.md", revision = revision, force_download = True)
        )
        old = card.data.get("tags") or []
        old = [old] if isinstance(old, str) else old
        if all(tag in old for tag in tags):
            return
        card.data["tags"] = list(dict.fromkeys([*old, *tags]))
        api.upload_file(
            path_or_fileobj = str(card).encode("utf-8"),
            path_in_repo = "README.md",
            repo_id = repo_id,
            repo_type = "model",
            revision = revision,
            commit_message = "Add model card tags (Trained with Unsloth)",
        )
    except Exception as exc:
        print(f"Unsloth: Could not add tags to the model card of {repo_id} ({exc}); continuing.")
