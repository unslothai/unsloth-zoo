# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""The training copy of a vLLM model reads generation_config.json like from_pretrained does."""

from collections import OrderedDict

import pytest
import torch

transformers = pytest.importorskip("transformers")

from unsloth_zoo import vllm_utils

FILE = dict(eos_token_id = [2, 3], do_sample = True, temperature = 0.6, top_k = 20)


def _rebuilt(monkeypatch, source):
    monkeypatch.setattr(vllm_utils, "get_target_device", lambda *a, **k: "cpu", raising = False)
    config = transformers.Qwen3Config(
        vocab_size = 64, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 2, num_attention_heads = 2,
        num_key_value_heads = 1, head_dim = 8, tie_word_embeddings = False, eos_token_id = 2, dtype = torch.bfloat16,
    )
    config.architectures = ["Qwen3ForCausalLM"]
    hf = transformers.Qwen3ForCausalLM(config).to(torch.bfloat16)
    weights = OrderedDict((k, v.detach().clone()) for k, v in hf.state_dict().items())
    if source is not None: weights._unsloth_checkpoint_source = source
    return vllm_utils.convert_vllm_to_huggingface(weights, config, dtype = torch.bfloat16)


def _has_file_settings(model):
    return all(getattr(model.generation_config, k) == v for k, v in FILE.items())


def test_folder_with_and_without_the_file(monkeypatch, tmp_path):
    assert _rebuilt(monkeypatch, (str(tmp_path), None, None)).generation_config.eos_token_id == 2
    assert _rebuilt(monkeypatch, None).generation_config.eos_token_id == 2
    transformers.GenerationConfig(**FILE).save_pretrained(tmp_path)
    model = _rebuilt(monkeypatch, (str(tmp_path), None, None))
    assert _has_file_settings(model)
    model.generation_config.save_pretrained(tmp_path / "merged")
    assert _has_file_settings(_rebuilt(monkeypatch, (str(tmp_path / "merged"), None, None)))


@pytest.mark.parametrize("text", ['{"eos_token_id": [2', "[1, 2]", "null", '{"max_new_tokens": -4}'])
def test_a_broken_file_does_not_stop_the_load(monkeypatch, tmp_path, text):
    (tmp_path / "generation_config.json").write_text(text)
    assert _rebuilt(monkeypatch, (str(tmp_path), None, None)).generation_config.eos_token_id == 2


def test_a_file_without_a_stop_id_keeps_the_one_of_config_json(monkeypatch, tmp_path):
    (tmp_path / "generation_config.json").write_text('{"do_sample": true, "temperature": 0.6}')
    config = _rebuilt(monkeypatch, (str(tmp_path), None, None)).generation_config
    assert (config.eos_token_id, config.temperature) == (2, 0.6)


def _cached(cache, sha, temperature):
    repo = cache / "models--someone--model"
    transformers.GenerationConfig(**{**FILE, "temperature": temperature}).save_pretrained(repo / "snapshots" / sha)
    (repo / "refs").mkdir(exist_ok = True)
    (repo / "refs" / "main").write_text(sha)


def _no_network(monkeypatch, tmp_path):
    try: from huggingface_hub.utils import _detect_agent
    except ImportError: pass
    else:  # hf_hub_download asks for this list once a day, also with local_files_only
        monkeypatch.setattr(_detect_agent, "_registry", None)
        monkeypatch.setattr("huggingface_hub.constants.AGENT_HARNESSES_PATH", str(tmp_path / "harnesses.json"))
    for name in ("HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.setattr(f"huggingface_hub.constants.{name}", False)
    monkeypatch.setattr("socket.socket.connect", lambda *a: pytest.fail("asked the network"))


def test_repo_in_the_cache_at_a_revision_without_network(monkeypatch, tmp_path):
    _cached(tmp_path, "a" * 40, 0.6)
    _cached(tmp_path, "b" * 40, 0.9)
    _no_network(monkeypatch, tmp_path)
    model = lambda revision, name = "someone/model": _rebuilt(monkeypatch, (name, revision, str(tmp_path))).generation_config
    assert model("a" * 40).temperature == 0.6
    assert model(None).temperature == 0.9
    assert model("c" * 40).eos_token_id == 2
    assert model(None, "someone/other").eos_token_id == 2


def test_download_dir_without_the_file_falls_back_to_the_usual_cache(monkeypatch, tmp_path):
    usual, weights = tmp_path / "usual", tmp_path / "weights"
    for name in ("huggingface_hub.constants.HF_HUB_CACHE", "huggingface_hub.file_download.HF_HUB_CACHE", "transformers.utils.hub.TRANSFORMERS_CACHE"):
        monkeypatch.setattr(name, str(usual), raising = False)
    _cached(usual, "a" * 40, 0.6)
    _no_network(monkeypatch, tmp_path)
    temperature = lambda: _rebuilt(monkeypatch, ("someone/model", None, str(weights))).generation_config.temperature
    assert temperature() == 0.6
    _cached(weights, "a" * 40, 0.9)
    assert temperature() == 0.9
