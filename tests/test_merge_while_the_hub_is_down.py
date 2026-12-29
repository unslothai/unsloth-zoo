# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""An export after a long training must not fail because the Hub is down, if the base is in the cache."""

from __future__ import annotations

import errno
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


def _refused_connection():
    try:
        huggingface_hub.utils.get_session().get("http://127.0.0.1:9")
    except Exception as error:
        return error


OUTAGES = {
    "refused": _refused_connection,
    "connection": lambda: ConnectionError("Temporary failure in name resolution"),
    "timeout": lambda: TimeoutError("timed out"),
    "503": lambda: _http_error(503),
    "500": lambda: _http_error(500),
    "429": lambda: _http_error(429),
}
NOT_OUTAGES = {
    "401": lambda: _http_error(401),
    "403": lambda: _http_error(403),
    "404": lambda: _http_error(404),
    "disk full": lambda: OSError(errno.ENOSPC, "No space left on device"),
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
        raise {**OUTAGES, **NOT_OUTAGES}[outage]()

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
    out = capsys.readouterr().out
    assert f"the revision the model was loaded from: {REPO} (revision {REVISION})" in out


@pytest.mark.parametrize("working_listings", [0, 1])
@pytest.mark.parametrize("answer", NOT_OUTAGES)
def test_a_refusal_or_a_full_disk_does_not_use_the_cache(monkeypatch, trained, answer, working_listings):
    _hub_goes_down(monkeypatch, answer, working_listings)
    if working_listings:
        monkeypatch.setattr(S, "check_model_quantization_status", lambda *a, **k: (False, None))
    with pytest.raises(S.HubUnreachableError):
        _export(trained)
    assert not trained.out.exists()


def test_a_gated_repo_found_out_while_listing_does_not_use_the_cache(monkeypatch, trained):
    _hub_goes_down(monkeypatch, "503", working_listings = 1)
    status = S.check_model_quantization_status

    def gated(name, *args, **kwargs):
        if "@" not in name: return status(name, *args, **kwargs) if name.startswith("/") else (False, None)
        raise S._hub_unreachable_error(name, None) from S.GatedRepoError("gated", response = _http_error(403).response)

    monkeypatch.setattr(S, "check_model_quantization_status", gated)
    with pytest.raises(S.HubUnreachableError):
        _export(trained)


def test_an_outage_that_starts_during_the_export(monkeypatch, trained):
    _hub_goes_down(monkeypatch, "429", working_listings = 1)
    monkeypatch.setattr(S, "check_model_quantization_status", lambda *a, **k: (False, None))
    _export(trained)
    _assert_exported(trained)


def test_a_base_other_than_the_loaded_repo_uses_its_cached_main(monkeypatch, trained, capsys):
    # A 4-bit load merges into the 16-bit repo, whose commit the model does not know.
    trained.model.config._name_or_path = REPO + "-bnb-4bit"
    _hub_goes_down(monkeypatch, "connection")
    _export(trained)
    _assert_exported(trained)
    out = capsys.readouterr().out
    assert f"cached `main` of {REPO} (revision {REVISION})" in out and f"loaded from {REPO}-bnb-4bit" in out


def test_the_own_cache_dir_is_used(monkeypatch, trained, tmp_path):
    from huggingface_hub import constants

    trained.model._unsloth_hub_cache_dir = str(tmp_path / "hub")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "empty"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty"))
    _hub_goes_down(monkeypatch, "503")
    _export(trained)
    _assert_exported(trained)


def test_a_4bit_merge_needs_only_the_loaded_repo(monkeypatch, trained, capsys):
    config = json.loads((trained.snapshot / "config.json").read_text())
    config["quantization_config"] = {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4"}
    (trained.snapshot / "config.json").write_text(json.dumps(config))
    _hub_goes_down(monkeypatch, "connection")
    for save_method in S._MERGES_FROM_LOADED_WEIGHTS:
        found = S._merge_base_source("ns/the-16bit-repo", trained.model, None, save_method)
        assert found[:2] == (str(trained.snapshot), True)
        assert f"merged into the loaded weights, with the cached files of {REPO} " in capsys.readouterr().out
    with pytest.raises(S.HubUnreachableError):
        S._merge_base_source("ns/the-16bit-repo", trained.model, None, "merged_16bit")
    with pytest.raises(S.HubUnreachableError):
        S._merge_base_source(REPO, trained.model, None, "merged_16bit")


@pytest.mark.parametrize("missing", ["shard", "half a shard", "indexed file", "revision"])
def test_an_incomplete_cache_still_stops(monkeypatch, trained, missing):
    if missing == "shard":
        next(trained.snapshot.glob("model-00002-*.safetensors")).unlink()
    elif missing == "half a shard":
        shard = next(trained.snapshot.glob("model-00002-*.safetensors"))
        shard.write_bytes(shard.read_bytes()[:-1])
    elif missing == "indexed file":
        index_path = trained.snapshot / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())
        index["weight_map"]["more.weight"] = "more.safetensors"
        index_path.write_text(json.dumps(index))
    else:
        trained.model.config._commit_hash = "2" * 40
    _hub_goes_down(monkeypatch, "503")
    with pytest.raises(RuntimeError, match = "could not reach the Hugging Face Hub"):
        _export(trained)
    assert not trained.out.exists()


def test_a_reachable_hub_is_still_asked(monkeypatch, trained):
    monkeypatch.setattr(S, "determine_base_model_source", lambda *a: (REPO, False, "HF_unquantized", False, None))
    assert S._merge_base_source(REPO, trained.model, None, "merged_16bit")[0] == REPO
