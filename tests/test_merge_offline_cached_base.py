# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import json
import os
import shutil

import pytest
import torch

import _merge_e2e_helpers as H
from unsloth_zoo import saving_utils
from unsloth_zoo.saving_utils import merge_and_overwrite_lora

FAMILY = "llama"
REPO = "ns/tiny-cached-base"
REVISION = "0" * 40


@pytest.fixture(autouse = True)
def _merge_on_the_cpu(monkeypatch):
    monkeypatch.setattr(saving_utils, "_active_merge_device", lambda: "cpu")


def _reset_hub_sessions():
    # huggingface_hub 0.x sessions opened online ignore a later HF_HUB_OFFLINE.
    from huggingface_hub import utils as hub_utils

    reset = getattr(hub_utils, "reset_sessions", None)
    if reset is not None:
        reset()


@pytest.fixture(autouse = True)
def _fresh_hub_sessions():
    # Reset after the test too, so an offline session does not leak.
    yield
    _reset_hub_sessions()


def _offline_cache(monkeypatch, tmp_path, base_dir, with_safetensors = True):
    from huggingface_hub import constants

    cache = tmp_path / "hub"
    repo_dir = cache / f"models--{REPO.replace('/', '--')}"
    snapshot = repo_dir / "snapshots" / REVISION
    shutil.copytree(base_dir, snapshot)
    if not with_safetensors:
        for f in snapshot.glob("*.safetensors"):
            f.unlink()
    (repo_dir / "refs").mkdir()
    (repo_dir / "refs" / "main").write_text(REVISION)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    _reset_hub_sessions()


def _base(tmp_path, max_shard_size = "5GB"):
    if not H.family_available(FAMILY):
        pytest.skip(f"{FAMILY} unavailable in this transformers")
    H.set_offline_cpu_env()
    spec = H.make_spec(FAMILY)
    base_dir = os.path.join(str(tmp_path), "base")
    model = H.build_and_save_base(spec, base_dir, max_shard_size = max_shard_size)
    peft_model = H.attach_lora(model, spec, "full")
    H.seed_lora(peft_model)
    return peft_model, base_dir


def test_offline_resolves_a_cached_repo_to_its_snapshot(monkeypatch, tmp_path):
    _, base_dir = _base(tmp_path)
    _offline_cache(monkeypatch, tmp_path, base_dir)
    snapshot = str(tmp_path / "hub" / f"models--{REPO.replace('/', '--')}" / "snapshots" / REVISION)
    assert saving_utils.check_local_model_exists(REPO) == snapshot
    assert saving_utils.determine_base_model_source(REPO)[:3] == (snapshot, True, "local_unquantized")
    assert saving_utils.check_local_model_exists("ns/not-in-the-cache") is None


def test_online_never_reads_the_cache(monkeypatch, tmp_path):
    from huggingface_hub import constants
    _, base_dir = _base(tmp_path)
    _offline_cache(monkeypatch, tmp_path, base_dir)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    assert saving_utils.check_local_model_exists(REPO) is None


def test_a_cached_snapshot_without_safetensors_is_not_a_local_base(monkeypatch, tmp_path):
    _, base_dir = _base(tmp_path)
    _offline_cache(monkeypatch, tmp_path, base_dir, with_safetensors = False)
    assert saving_utils.check_local_model_exists(REPO) is None


@pytest.mark.parametrize("pinned", [False, True])
def test_merged_16bit_from_a_cached_base_offline(monkeypatch, tmp_path, pinned):
    peft_model, base_dir = _base(tmp_path)
    adapted = H.extract_adapted(peft_model)
    _offline_cache(monkeypatch, tmp_path, base_dir)
    if pinned:  # Loaded with revision = REVISION, which never writes refs/main.
        peft_model.config._name_or_path, peft_model.config._commit_hash = REPO, REVISION
        (tmp_path / "hub" / f"models--{REPO.replace('/', '--')}" / "refs" / "main").unlink()
    out_dir = os.path.join(str(tmp_path), "merged")
    merge_and_overwrite_lora(
        get_model_name = lambda *a, **k: REPO,
        model = peft_model,
        tokenizer = None,
        save_directory = out_dir,
        save_method = "merged_16bit",
        output_dtype = torch.float32,
        push_to_hub = False,
    )
    assert any(f.endswith(".safetensors") for f in os.listdir(out_dir))
    H.assert_merge_correct(
        family = FAMILY, base_tensors = H.read_safetensors_dir(base_dir), out_dir = out_dir,
        save_dtype = torch.float32, adapted = adapted,
    )


def test_offline_merge_does_not_take_the_weights_of_another_revision(monkeypatch, tmp_path):
    peft_model, base_dir = _base(tmp_path)
    _offline_cache(monkeypatch, tmp_path, base_dir)
    peft_model.config._name_or_path, peft_model.config._commit_hash = REPO, "1" * 40
    out_dir = tmp_path / "merged"
    with pytest.raises(RuntimeError, match = "1" * 40):
        merge_and_overwrite_lora(
            get_model_name = lambda *a, **k: REPO,
            model = peft_model,
            tokenizer = None,
            save_directory = str(out_dir),
            save_method = "merged_16bit",
            output_dtype = torch.float32,
            push_to_hub = False,
        )
    assert not list(out_dir.glob("*.safetensors"))


def test_an_offline_quantized_revision_still_finds_its_16bit_weights(monkeypatch, tmp_path):
    peft_model, base_dir = _base(tmp_path)
    _offline_cache(monkeypatch, tmp_path, base_dir)
    peft_model.config._name_or_path, peft_model.config._commit_hash = REPO, REVISION
    asked = []
    monkeypatch.setattr(saving_utils, "_resolve_fp8_16bit_sibling", lambda name, token = None: asked.append(name) or base_dir)
    config_path = tmp_path / "hub" / f"models--{REPO.replace('/', '--')}" / "snapshots" / REVISION / "config.json"
    config = json.loads(config_path.read_text())

    config_path.write_text(json.dumps({**config, "quantization_config": {"quant_method": "fp8"}}))
    merge_and_overwrite_lora(
        get_model_name = lambda *a, **k: REPO, model = peft_model, save_directory = str(tmp_path / "merged"),
        save_method = "merged_16bit", output_dtype = torch.float32,
    )
    assert asked == [REPO]  # the sibling is looked up by repo name, not by snapshot folder

    config_path.write_text(json.dumps({**config, "quantization_config": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4"}}))
    assert saving_utils._offline_loaded_snapshot(REPO, peft_model) is None


def test_offline_mode_holds_after_an_online_session_was_opened(monkeypatch, tmp_path):
    from huggingface_hub.utils import get_session

    get_session()
    peft_model, base_dir = _base(tmp_path)
    _offline_cache(monkeypatch, tmp_path, base_dir)
    with pytest.raises(RuntimeError, match = "could not reach the Hugging Face Hub"):
        saving_utils.check_hf_model_exists(REPO)


@pytest.mark.parametrize("keep_index", [True, False])
def test_a_partially_cached_snapshot_is_not_a_local_base(monkeypatch, tmp_path, keep_index):
    # An interrupted download leaves some shards in the cache; merging from them drops layers.
    peft_model, base_dir = _base(tmp_path, max_shard_size = "20KB")
    _offline_cache(monkeypatch, tmp_path, base_dir)
    snapshot = tmp_path / "hub" / f"models--{REPO.replace('/', '--')}" / "snapshots" / REVISION
    shards = sorted(snapshot.glob("model-*-of-*.safetensors"))
    assert len(shards) > 2
    shards[len(shards) // 2].unlink()
    if not keep_index:
        (snapshot / "model.safetensors.index.json").unlink()
    assert saving_utils.check_local_model_exists(REPO) is None

    out_dir = os.path.join(str(tmp_path), "merged")
    with pytest.raises(RuntimeError, match = "could not reach the Hugging Face Hub"):
        merge_and_overwrite_lora(
            get_model_name = lambda *a, **k: REPO,
            model = peft_model,
            tokenizer = None,
            save_directory = out_dir,
            save_method = "merged_16bit",
            output_dtype = torch.float32,
            push_to_hub = False,
        )
    assert not os.path.isdir(out_dir) or not any(
        f.endswith(".safetensors") for f in os.listdir(out_dir)
    )
