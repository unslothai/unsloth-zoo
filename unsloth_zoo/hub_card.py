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

def hub_card_exists(api, repo_id, revision = None):
    """Only an explicit False permits uploading a local card."""
    try:
        return api.file_exists(repo_id, "README.md", revision = revision)
    except Exception:
        print(f"Unsloth: Could not check the model card of {repo_id}; leaving it alone.")
        return None


def _tags(tags):
    return [tags] if isinstance(tags, str) else list(tags or [])


def prepare_mlx_card(api, repo_id, revision, folder, tags, library = "mlx"):
    exists = hub_card_exists(api, repo_id, revision)
    if exists is False and tags:
        try:
            from huggingface_hub import ModelCard

            path = folder / "README.md"
            card = ModelCard.load(path) if path.exists() else ModelCard(f"---\nlibrary_name: {library}\ntags: [{library}, unsloth]\n---\n")
            card.data.tags = list(dict.fromkeys([*_tags(card.data.tags), *_tags(tags), library, "unsloth"]))
            card.save(path)
        except Exception:
            print(f"Unsloth: Could not set model card tags for {repo_id}; continuing.")
    return exists


def add_tags_to_hub_model_card(api, repo_id, tags, revision = None, create_pr = False, commit = None):
    if not tags:
        return
    if create_pr:
        revision = getattr(commit, "pr_revision", None)
        if not revision:
            return
    try:
        from huggingface_hub import ModelCard

        # Pin both ends so an edit during the download wins over our tag update.
        parent = api.repo_info(repo_id, revision = revision, expand = ["sha"]).sha
        if not parent:
            return
        card = ModelCard.load(api.hf_hub_download(repo_id, "README.md", revision = parent))
        old = _tags(card.data.tags)
        merged = list(dict.fromkeys([*old, *_tags(tags)]))
        if merged == old:
            return
        card.data.tags = merged
        api.upload_file(
            path_or_fileobj = str(card).encode("utf-8"),
            path_in_repo = "README.md",
            repo_id = repo_id,
            repo_type = "model",
            revision = revision,
            parent_commit = parent,
            commit_message = "Add model card tags (Trained with Unsloth)",
        )
    except Exception:
        print(f"Unsloth: Could not add tags to the model card of {repo_id}; continuing.")
