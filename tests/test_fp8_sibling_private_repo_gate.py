# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import json
import warnings
from types import SimpleNamespace

import pytest
from huggingface_hub.errors import EntryNotFoundError, GatedRepoError

from unsloth_zoo import saving_utils


RESTRICTED_ENV = "UNSLOTH_ALLOW_RESTRICTED_FP8_SIBLING"
SERVICE_TOKEN  = "SERVICE_TOKEN"


def _gated_repo_error(message):
    """hf_hub 1.x requires response= for GatedRepoError; 0.x defaults it to None."""
    response = SimpleNamespace(headers = {}, request = None)
    try:
        return GatedRepoError(message, response = response)
    except TypeError:
        return GatedRepoError(message)


def _repo_not_found(path):
    """A private repo looks absent to anonymous readers."""
    return FileNotFoundError(f"{path} (repository not found)")


def _hub(monkeypatch, tmp_path, *, anonymous_head, listed = True):
    """anonymous_head None means public, else the HEAD error."""
    seen = SimpleNamespace(list_tokens = [], download_tokens = [], head_tokens = [])

    def fake_ls(self, path, detail = True, **kwargs):
        seen.list_tokens.append(self.token)
        if not listed:
            raise _repo_not_found(path)
        return [{"name": f"{path}/model.safetensors"}]
    monkeypatch.setattr(saving_utils.HfFileSystem, "ls", fake_ls, raising = True)

    config = tmp_path / "hub-config.json"
    config.write_text(json.dumps({"model_type": "llama"}), encoding = "utf-8")

    import huggingface_hub
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download",
        lambda *a, **kw: (seen.download_tokens.append(kw.get("token")), str(config))[1],
        raising = True,
    )

    def fake_head(url, token = None, **kwargs):
        seen.head_tokens.append(token)
        if anonymous_head is not None:
            raise anonymous_head(url)
        return None
    monkeypatch.setattr(
        huggingface_hub, "get_hf_file_metadata", fake_head, raising = True,
    )
    return seen


def _resolve(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        sibling = saving_utils._resolve_fp8_16bit_sibling(
            "unsloth/GLM-5.2-FP8", token = SERVICE_TOKEN,
        )
    return sibling, [str(w.message) for w in caught]


@pytest.fixture(autouse = True)
def _no_opt_in(monkeypatch):
    monkeypatch.delenv(RESTRICTED_ENV, raising = False)


def test_a_public_sibling_still_resolves(monkeypatch, tmp_path):
    _hub(monkeypatch, tmp_path, anonymous_head = None)

    sibling, messages = _resolve(monkeypatch, tmp_path)

    assert sibling == "unsloth/GLM-5.2"
    assert [m for m in messages if "sibling" in m] == [], messages


def test_a_gated_sibling_is_not_merged_onto(monkeypatch, tmp_path):
    _hub(monkeypatch, tmp_path, anonymous_head = lambda url: _gated_repo_error(f"403 {url}"))

    sibling, messages = _resolve(monkeypatch, tmp_path)

    assert sibling is None
    assert any("gated or private" in m for m in messages), messages
    assert any(RESTRICTED_ENV in m for m in messages), messages


def test_a_private_sibling_is_not_merged_onto(monkeypatch, tmp_path):
    seen = _hub(monkeypatch, tmp_path, anonymous_head = _repo_not_found, listed = False)

    sibling, _ = _resolve(monkeypatch, tmp_path)

    assert sibling is None
    assert SERVICE_TOKEN not in seen.list_tokens + seen.download_tokens


def test_a_restricted_sibling_resolves_when_explicitly_opted_in(monkeypatch, tmp_path):
    seen = _hub(monkeypatch, tmp_path, anonymous_head = _repo_not_found)
    monkeypatch.setenv(RESTRICTED_ENV, "1")

    sibling, messages = _resolve(monkeypatch, tmp_path)

    assert sibling == "unsloth/GLM-5.2"
    assert [m for m in messages if "gated or private" in m] == []
    assert SERVICE_TOKEN in seen.list_tokens


def test_the_lookup_never_spends_the_callers_token_on_the_rewritten_name(monkeypatch, tmp_path):
    seen = _hub(monkeypatch, tmp_path, anonymous_head = None)

    sibling, _ = _resolve(monkeypatch, tmp_path)

    assert sibling == "unsloth/GLM-5.2"
    assert seen.list_tokens and seen.download_tokens, "the Hub was never asked"
    assert all(not t for t in seen.list_tokens + seen.download_tokens), seen


def test_an_unreachable_hub_is_not_reported_as_a_restricted_sibling(monkeypatch, tmp_path):
    _hub(monkeypatch, tmp_path,
         anonymous_head = lambda url: TimeoutError(f"read timed out for {url}"))

    sibling, messages = _resolve(monkeypatch, tmp_path)

    assert sibling is None
    assert any("could not check the Hugging Face Hub" in m for m in messages), messages
    assert [m for m in messages if "gated or private" in m] == []


def test_a_warm_cache_cannot_make_a_gated_sibling_look_public(monkeypatch, tmp_path):
    """HEAD, not download: hf_hub_download falls back to cache when HEAD fails."""
    seen = _hub(monkeypatch, tmp_path,
                anonymous_head = lambda url: _gated_repo_error(f"403 {url}"))

    sibling, messages = _resolve(monkeypatch, tmp_path)

    assert sibling is None
    assert any("gated or private" in m for m in messages), messages
    assert seen.head_tokens and all(not t for t in seen.head_tokens), seen.head_tokens


def test_a_sibling_that_ships_no_config_json_still_resolves(monkeypatch, tmp_path):
    _hub(monkeypatch, tmp_path,
         anonymous_head = lambda url: EntryNotFoundError(f"404 no config.json at {url}"))

    sibling, messages = _resolve(monkeypatch, tmp_path)

    assert sibling == "unsloth/GLM-5.2"
    assert [m for m in messages if "gated or private" in m] == [], messages
