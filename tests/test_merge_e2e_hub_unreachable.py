# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import os

import pytest

import _merge_e2e_helpers as H
from unsloth_zoo import saving_utils
from unsloth_zoo.saving_utils import merge_and_overwrite_lora


FAMILY = "llama"


@pytest.fixture(autouse = True)
def _merge_on_the_cpu(monkeypatch):
    """_active_merge_device is lru_cached, so patch the module attribute."""
    monkeypatch.setattr(saving_utils, "_active_merge_device", lambda: "cpu")


def _skip_if_missing():
    if not H.family_available(FAMILY):
        pytest.skip(f"{FAMILY} unavailable in this transformers")


def _peft_model(tmp_path):
    H.set_offline_cpu_env()
    spec = H.make_spec(FAMILY)
    base_dir = os.path.join(str(tmp_path), "base")
    model = H.build_and_save_base(spec, base_dir)
    peft_model = H.attach_lora(model, spec, "full")
    H.seed_lora(peft_model)
    return peft_model, base_dir


def _hub_raises(monkeypatch, error):
    """Both Hub round trips fail: the existence probe and the config fetch."""
    import huggingface_hub

    def fake_ls(self, path, detail = True, **kwargs):
        raise error
    monkeypatch.setattr(saving_utils.HfFileSystem, "ls", fake_ls, raising = True)

    def fake_download(*args, **kwargs):
        raise error
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download, raising = True)


def _looks_like_a_successful_export(out_dir):
    if not os.path.isdir(out_dir):
        return False
    return any(name.endswith(".safetensors") for name in os.listdir(out_dir))


def test_unreachable_hub_raises_and_writes_nothing(monkeypatch, tmp_path):
    _skip_if_missing()
    peft_model, _base_dir = _peft_model(tmp_path)
    out_dir = os.path.join(str(tmp_path), "merged")
    error = ConnectionError("Temporary failure in name resolution")
    _hub_raises(monkeypatch, error)

    with pytest.raises(RuntimeError) as excinfo:
        merge_and_overwrite_lora(
            get_model_name = lambda *a, **k: "ns/a-base-only-on-the-hub",
            model = peft_model,
            tokenizer = None,
            save_directory = out_dir,
            save_method = "merged_16bit",
            push_to_hub = False,
        )

    message = str(excinfo.value)
    assert "connectivity" in message or "rate limiting" in message, message
    assert not _looks_like_a_successful_export(out_dir), (
        "a partial output directory was left behind, which is exactly what makes "
        "the failure look like a success"
    )


def test_the_failure_is_not_reported_only_as_a_warning(monkeypatch, tmp_path):
    _skip_if_missing()
    peft_model, _base_dir = _peft_model(tmp_path)
    out_dir = os.path.join(str(tmp_path), "merged")
    _hub_raises(monkeypatch, ConnectionError("dns failure"))

    result = "<not set>"
    try:
        result = merge_and_overwrite_lora(
            get_model_name = lambda *a, **k: "ns/a-base-only-on-the-hub",
            model = peft_model,
            tokenizer = None,
            save_directory = out_dir,
            save_method = "merged_16bit",
            push_to_hub = False,
        )
    except RuntimeError:
        return
    pytest.fail(f"returned {result!r} for an unreachable Hub instead of raising")


def test_a_genuinely_absent_base_also_raises(monkeypatch, tmp_path):
    _skip_if_missing()
    peft_model, _base_dir = _peft_model(tmp_path)
    out_dir = os.path.join(str(tmp_path), "merged")

    def fake_ls(self, path, detail = True, **kwargs):
        raise FileNotFoundError(f"{path} (repository not found)")
    monkeypatch.setattr(saving_utils.HfFileSystem, "ls", fake_ls, raising = True)

    with pytest.raises(RuntimeError) as excinfo:
        merge_and_overwrite_lora(
            get_model_name = lambda *a, **k: "ns/definitely-not-a-real-repo",
            model = peft_model,
            tokenizer = None,
            save_directory = out_dir,
            save_method = "merged_16bit",
            push_to_hub = False,
        )

    message = str(excinfo.value)
    assert "Nothing was written" in message, message
    assert "gated" in message, "the raise should name the cause a user can act on"
    assert not _looks_like_a_successful_export(out_dir)


def test_a_4bit_base_for_a_16bit_merge_raises_rather_than_warning(tmp_path):
    """The recovery for an nf4/fp4 base is forced_merged_4bit."""
    _skip_if_missing()
    peft_model, base_dir = _peft_model(tmp_path)
    out_dir = os.path.join(str(tmp_path), "merged")

    import json
    config_path = os.path.join(base_dir, "config.json")
    with open(config_path, encoding = "utf-8") as f:
        config = json.load(f)
    config["quantization_config"] = {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4"}
    with open(config_path, "w", encoding = "utf-8") as f:
        json.dump(config, f)

    with pytest.raises(RuntimeError) as excinfo:
        merge_and_overwrite_lora(
            get_model_name = lambda *a, **k: base_dir,
            model = peft_model,
            tokenizer = None,
            save_directory = out_dir,
            save_method = "merged_16bit",
            push_to_hub = False,
        )

    message = str(excinfo.value)
    assert "Nothing was written" in message, message
    assert "forced_merged_4bit" in message, "the raise must still name the recovery"
    assert not _looks_like_a_successful_export(out_dir)


def test_an_hf_uri_is_still_addressed_as_a_repo(monkeypatch):
    """hf://namespace/name is HfFileSystem syntax, not a filesystem path."""
    assert saving_utils._is_hub_repo_id("hf://openai-community/gpt2") is True
    assert saving_utils._is_hub_repo_id("openai-community/gpt2") is True
    assert saving_utils._is_hub_repo_id("hf://a/b/c") is False
    assert saving_utils._is_hub_repo_id("/abs/base") is False


def test_a_local_base_still_merges_with_the_hub_down(monkeypatch, tmp_path):
    _skip_if_missing()
    peft_model, base_dir = _peft_model(tmp_path)
    out_dir = os.path.join(str(tmp_path), "merged")
    _hub_raises(monkeypatch, ConnectionError("dns failure"))

    H.run_merge(peft_model, base_dir, out_dir, save_dtype = None)

    assert _looks_like_a_successful_export(out_dir), os.listdir(out_dir)
    tensors = H.read_safetensors_dir(out_dir)
    assert tensors, "the merge wrote no tensors"
    remnants = [k for k in tensors if ".lora_A" in k or ".lora_B" in k]
    assert remnants == [], f"adapter keys survived the merge: {remnants[:4]}"
