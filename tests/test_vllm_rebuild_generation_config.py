# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""The training copy of a vLLM model reads generation_config.json like from_pretrained does."""

from collections import OrderedDict
from types import SimpleNamespace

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


def _usual_cache(monkeypatch, folder):
    for name in ("huggingface_hub.constants.HF_HUB_CACHE", "huggingface_hub.file_download.HF_HUB_CACHE", "transformers.utils.hub.TRANSFORMERS_CACHE"):
        monkeypatch.setattr(name, str(folder), raising = False)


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
    _usual_cache(monkeypatch, usual)
    _cached(usual, "a" * 40, 0.6)
    _no_network(monkeypatch, tmp_path)
    temperature = lambda: _rebuilt(monkeypatch, ("someone/model", None, str(weights))).generation_config.temperature
    assert temperature() == 0.6
    _cached(weights, "a" * 40, 0.9)
    assert temperature() == 0.9


def _from_engine(monkeypatch, config, engine_model, name, revision = None, download_dir = None, **kwargs):
    """The two calls a fast_inference load makes: take the weights from vLLM, build the training copy on them."""
    ns = SimpleNamespace
    monkeypatch.setattr(vllm_utils, "get_target_device", lambda *a, **k: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 0))
    engine = ns(
        model_executor = ns(driver_worker = ns(model_runner = ns(model = engine_model))),
        model_config = ns(model = name, revision = revision),
        vllm_config = ns(load_config = ns(download_dir = download_dir)),
    )
    _, weights = vllm_utils.get_vllm_state_dict(ns(llm_engine = engine), config = config, **kwargs)
    return vllm_utils.convert_vllm_to_huggingface(weights, config, dtype = torch.float32, **kwargs)


def test_deepseek_v41_from_the_engine(monkeypatch, tmp_path):
    from test_deepseek_v41_vllm_state_dict import _config, _vllm_model
    transformers.GenerationConfig(**FILE).save_pretrained(tmp_path)
    built = SimpleNamespace(generation_config = transformers.GenerationConfig(eos_token_id = 2), modules = lambda: [])
    monkeypatch.setattr(vllm_utils, "convert_deepseek_v41_vllm_to_huggingface", lambda weights, config, dtype: built)
    monkeypatch.setattr(vllm_utils, "_normal_tensors_after_rebuild", lambda model, weights: model)
    assert _has_file_settings(_from_engine(monkeypatch, _config(), _vllm_model(), str(tmp_path)))


def test_muse_glimmer_from_the_engine(monkeypatch, tmp_path):
    rebuild = pytest.importorskip("test_fast_inference_vlm_rebuild")
    if not hasattr(transformers, "MuseGlimmerForConditionalGeneration"): pytest.skip(reason = "Muse Glimmer needs Transformers 5")
    config = rebuild._muse_glimmer_config()
    engine_model = rebuild._vllm_muse_glimmer(rebuild._randomize(transformers.MuseGlimmerForConditionalGeneration(config)))
    engine_model = engine_model.llm_engine.model_executor.driver_worker.model_runner.model
    transformers.GenerationConfig(**FILE).save_pretrained(tmp_path)
    assert _has_file_settings(_from_engine(monkeypatch, config, engine_model, str(tmp_path), is_vision_model = True))


def test_inkling2_copy_is_the_revision_and_folder_vllm_loaded(monkeypatch, tmp_path):
    """vLLM's layout, offline: only the weights in download_dir, the json files in the usual cache."""
    if not hasattr(transformers, "Inkling2ForConditionalGeneration"): pytest.skip(reason = "this Transformers has no Inkling 2")
    usual, weights = tmp_path / "usual", tmp_path / "weights"
    _usual_cache(monkeypatch, usual)
    _no_network(monkeypatch, tmp_path)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    config = transformers.Inkling2Config(
        text_config = dict(
            vocab_size = 64, unpadded_vocab_size = 64, hidden_size = 32, num_hidden_layers = 2, num_attention_heads = 2,
            num_key_value_heads = 1, head_dim = 16, swa_num_attention_heads = 2, swa_num_key_value_heads = 1,
            swa_head_dim = 16, d_rel = 4, rel_extent = 16, moe_intermediate_size = 16, n_routed_experts = 4,
            num_experts_per_tok = 2, eos_token_id = 2, layer_types = ["hybrid_sliding", "hybrid"],
        ),
        vision_config = dict(
            hidden_size = 32, num_hidden_layers = 1, num_attention_heads = 2, projection_hidden_dim = 32, text_hidden_size = 32,
        ),
        image_token_id = 60,
    )
    config.architectures = ["Inkling2ForConditionalGeneration"]
    views = {}
    for sha, temperature in (("a" * 40, 0.6), ("b" * 40, 0.9)):
        _cached(usual, sha, temperature)
        model = transformers.Inkling2ForConditionalGeneration(config)
        views[sha] = OrderedDict((k, v.clone()) for k, v in model.model.language_model.state_dict().items())
        folder = weights / "models--someone--model" / "snapshots" / sha
        model.save_pretrained(folder)
        (folder / "config.json").rename(usual / folder.relative_to(weights) / "config.json")
        (folder / "generation_config.json").unlink()
    monkeypatch.setattr(vllm_utils, "get_inkling2_vllm_state_dict", lambda *a: views["a" * 40])
    config._name_or_path = "someone/other"
    model = _from_engine(monkeypatch, config, None, "someone/model", "a" * 40, str(weights), is_vision_model = True)
    assert _has_file_settings(model)
    assert len(model._unsloth_inkling2_vllm_sharing["shared"]) == len(views["a" * 40])
