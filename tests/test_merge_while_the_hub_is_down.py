# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""An export after a long training must not fail because the Hub is down, if the base is in the cache."""

from __future__ import annotations

import json
import types

import huggingface_hub
import pytest
import torch

import _merge_e2e_helpers as H
from test_merge_offline_cached_base import REPO, REVISION, _base, _fresh_hub_sessions, _merge_on_the_cpu, _offline_cache
from unsloth_zoo import saving_utils as S


def _http_error(status):
    from huggingface_hub.errors import HfHubHTTPError

    response = types.SimpleNamespace(status_code = status, headers = {}, request = None)
    return HfHubHTTPError(f"{status} from the Hub", response = response)


OUTAGES = {
    "connection": lambda: ConnectionError("Temporary failure in name resolution"),
    "timeout": lambda: TimeoutError("timed out"),
    "503": lambda: _http_error(503),
    "429": lambda: _http_error(429),
}


@pytest.fixture
def trained(monkeypatch, tmp_path):
    from huggingface_hub import constants

    model, base_dir = _base(tmp_path, max_shard_size = "20KB")
    _offline_cache(monkeypatch, tmp_path, base_dir)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    model.config._name_or_path, model.config._commit_hash = REPO, REVISION
    repo_dir = tmp_path / "hub" / f"models--{REPO.replace('/', '--')}"
    return types.SimpleNamespace(
        model = model, base_dir = base_dir, out = tmp_path / "merged", main = repo_dir / "refs" / "main",
        snapshot = repo_dir / "snapshots" / REVISION,
    )


def _hub_goes_down(monkeypatch, outage, working_listings = 0):
    listings = []

    def down(*args, **kwargs):
        raise OUTAGES[outage]()

    def ls(self, path, detail = True, **kwargs):
        listings.append(path)
        if len(listings) > working_listings: down()
        return [{"name": f"{path}/model.safetensors", "size": 1}]

    monkeypatch.setattr(S.HfFileSystem, "ls", ls)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", down)
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", down)


def _export(trained, name = REPO, **more):
    S.merge_and_overwrite_lora(**{**dict(
        get_model_name = lambda *a, **k: name, model = trained.model, tokenizer = None,
        save_directory = str(trained.out), save_method = "merged_16bit", output_dtype = torch.float32,
    ), **more})


def _assert_exported(trained):
    H.assert_merge_correct(
        family = "llama", base_tensors = H.read_safetensors_dir(trained.base_dir), out_dir = str(trained.out),
        save_dtype = torch.float32, adapted = H.extract_adapted(trained.model),
    )


@pytest.mark.parametrize("outage", OUTAGES)
def test_the_loaded_revision_is_merged_from_the_cache(monkeypatch, trained, capsys, outage):
    trained.main.write_text("1" * 40)  # `main` moved since the load
    _hub_goes_down(monkeypatch, outage)
    _export(trained)
    _assert_exported(trained)
    assert REVISION in capsys.readouterr().out


def test_an_outage_that_starts_during_the_export(monkeypatch, trained):
    _hub_goes_down(monkeypatch, "429", working_listings = 1)
    monkeypatch.setattr(S, "check_model_quantization_status", lambda *a, **k: (False, None))
    _export(trained)
    _assert_exported(trained)


def test_a_base_other_than_the_loaded_repo_uses_its_cached_main(monkeypatch, trained):
    # A 4-bit load merges into the 16-bit repo, whose commit the model does not know.
    trained.model.config._name_or_path = REPO + "-bnb-4bit"
    _hub_goes_down(monkeypatch, "connection")
    _export(trained)
    _assert_exported(trained)


def test_a_4bit_merge_needs_only_the_loaded_repo(monkeypatch, trained):
    config = json.loads((trained.snapshot / "config.json").read_text())
    config["quantization_config"] = {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4"}
    (trained.snapshot / "config.json").write_text(json.dumps(config))
    _hub_goes_down(monkeypatch, "connection")
    for save_method in S._MERGES_FROM_LOADED_WEIGHTS:
        found = S._merge_base_source("ns/the-16bit-repo", trained.model, None, save_method)
        assert found[:2] == (str(trained.snapshot), True)
    with pytest.raises(S.HubUnreachableError):
        S._merge_base_source("ns/the-16bit-repo", trained.model, None, "merged_16bit")
    with pytest.raises(S.HubUnreachableError):
        S._merge_base_source(REPO, trained.model, None, "merged_16bit")


@pytest.mark.parametrize("missing", ["shard", "revision"])
def test_an_incomplete_cache_still_stops(monkeypatch, trained, missing):
    if missing == "shard":
        next(trained.snapshot.glob("model-00002-*.safetensors")).unlink()
    else:
        trained.model.config._commit_hash = "2" * 40
    _hub_goes_down(monkeypatch, "503")
    with pytest.raises(RuntimeError, match = "could not reach the Hugging Face Hub"):
        _export(trained)
    assert not list(trained.out.glob("*.safetensors"))


def test_a_reachable_hub_is_still_asked(monkeypatch, trained):
    monkeypatch.setattr(S, "determine_base_model_source", lambda *a: (REPO, False, "HF_unquantized", False, None))
    assert S._merge_base_source(REPO, trained.model, None, "merged_16bit")[0] == REPO
