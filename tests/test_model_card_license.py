# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A generated model card declares no license, since the publisher was never asked for one."""

from types import SimpleNamespace

import huggingface_hub
import pytest

from unsloth_zoo import saving_utils


@pytest.mark.parametrize("config_license", [None, "mit", "apache-2.0"])
def test_generated_card_declares_no_license(monkeypatch, config_license):
    pushed = {}
    api = SimpleNamespace(
        create_repo = lambda repo_id, **kwargs: f"https://huggingface.co/{repo_id}",
        file_exists = lambda *args, **kwargs: False,
    )
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda token = None: api)
    monkeypatch.setattr(
        huggingface_hub.ModelCard,
        "push_to_hub",
        lambda self, repo_id, **kwargs: pushed.update({repo_id: str(self)}),
    )
    config = SimpleNamespace(_name_or_path = "unsloth/tiny", model_type = "llama")
    if config_license is not None:
        config.license = config_license

    saving_utils.create_huggingface_repo(SimpleNamespace(config = config), "user/repo", token = "t")

    card = huggingface_hub.ModelCard(pushed["user/repo"])
    assert card.data.license is None
    assert "license" not in str(card).lower()
    assert card.data.base_model == "unsloth/tiny"
    assert card.data.language == ["en"]
