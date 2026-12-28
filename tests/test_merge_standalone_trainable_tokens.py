# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import sys

import pytest
import torch
from safetensors.torch import load

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _merge_e2e_helpers import read_safetensors_dir, run_merge, set_offline_cpu_env  # noqa: E402
from unsloth_zoo import saving_utils  # noqa: E402
from unsloth_zoo.saving_utils import _active_trainable_tokens_weight, merge_and_overwrite_lora  # noqa: E402

ROWS = [10, 11]


def _base(tmp_path, tie):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
                         num_attention_heads = 4, num_key_value_heads = 2, tie_word_embeddings = tie)
    base_dir = str(tmp_path / "base")
    LlamaForCausalLM(config).save_pretrained(base_dir)
    return base_dir


@pytest.mark.parametrize("targets", [["lm_head"], ["embed_tokens"], ["embed_tokens", "lm_head"]])
@pytest.mark.parametrize("active", [True, False])
@pytest.mark.parametrize("tie", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_standalone_trainable_tokens_merge_writes_the_trained_rows(tmp_path, targets, active, tie, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip(reason = "cuda parametrization needs a CUDA device; the cpu cases cover the same merge path")
    peft = pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM
    set_offline_cpu_env()
    base_dir = _base(tmp_path, tie = tie)
    model = AutoModelForCausalLM.from_pretrained(base_dir, dtype = torch.float32).to(device)
    model = peft.get_peft_model(model, peft.TrainableTokensConfig(target_modules = targets, token_indices = ROWS))
    with torch.no_grad():
        for module in model.modules():
            delta = getattr(module, "trainable_tokens_delta", None)
            if delta is not None and "default" in delta:
                delta["default"].fill_(0.5)
    if not active:
        # Disabled adapters are not merged.
        model.base_model.disable_adapter_layers()
    out = str(tmp_path / "merged")
    run_merge(model, base_dir, out, save_dtype = torch.float32)
    saved = read_safetensors_dir(out)
    base = read_safetensors_dir(base_dir)
    for target in targets:
        # A tied checkpoint stores the one table as embed_tokens.
        key = "lm_head.weight" if target == "lm_head" and not tie else "model.embed_tokens.weight"
        want = torch.full_like(base[key][ROWS], 0.5) if active else base[key][ROWS]
        torch.testing.assert_close(saved[key][ROWS], want)
        torch.testing.assert_close(saved[key][:10], base[key][:10])


def _trained(tmp_path, tie, state = "active"):
    peft = pytest.importorskip("peft")
    from peft.tuners.trainable_tokens.layer import TrainableTokensLayer
    from transformers import AutoModelForCausalLM
    set_offline_cpu_env()
    base_dir = _base(tmp_path, tie = tie)
    model = AutoModelForCausalLM.from_pretrained(base_dir, dtype = torch.float32)
    indices = ROWS if tie else {"embed_tokens": ROWS, "lm_head": ROWS}
    config = lambda: peft.LoraConfig(r = 4, target_modules = ["q_proj"], trainable_token_indices = indices)
    model = peft.get_peft_model(model, config())
    model.add_adapter("second", config())
    fills = {"default": 0.5, "second": 0.25}
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, TrainableTokensLayer):
                for name, value in fills.items(): module.trainable_tokens_delta[name].fill_(value)
    if state == "second": model.set_adapter("second")
    if state == "disabled": model.base_model.disable_adapter_layers()
    return model, base_dir


@pytest.fixture
def table_builds(monkeypatch):
    # PEFT's get_merged_weights copies the whole vocabulary table, so each extra call costs that much memory.
    pytest.importorskip("peft")
    from peft.tuners.trainable_tokens.layer import TrainableTokensLayer
    calls, original = [], TrainableTokensLayer.get_merged_weights
    monkeypatch.setattr(TrainableTokensLayer, "get_merged_weights", lambda self, active: calls.append(self) or original(self, active))
    return calls


def _check_tables(saved, base_dir, tie, value):
    base = read_safetensors_dir(base_dir)
    for key in ["model.embed_tokens.weight"] + ([] if tie else ["lm_head.weight"]):
        want = base[key].clone()
        if value is not None: want[ROWS] = value
        torch.testing.assert_close(saved[key], want.to(saved[key].dtype))


def _check_builds(calls, model, tie):
    # PEFT 0.18 on Transformers 5 wraps a tied output layer twice.
    if any(".base_layer.token_adapter" in name for name, _ in model.named_modules()): return
    assert len(calls) == (1 if tie else 2)


@pytest.mark.parametrize("tie", [True, False])
@pytest.mark.parametrize("state", ["active", "disabled", "second"])
def test_lora_with_trained_tokens_merges_each_table_once(tmp_path, tie, state, table_builds):
    model, base_dir = _trained(tmp_path, tie, state)
    out = str(tmp_path / "merged")
    table_builds.clear()
    run_merge(model, base_dir, out, save_dtype = torch.float32)
    _check_tables(read_safetensors_dir(out), base_dir, tie, {"active": 0.5, "second": 0.25}.get(state))
    if state != "disabled": _check_builds(table_builds, model, tie)


@pytest.mark.parametrize("tie", [True, False])
def test_the_folder_a_gguf_is_made_from(tmp_path, tie, table_builds):
    model, base_dir = _trained(tmp_path, tie)
    out = str(tmp_path / "merged")
    table_builds.clear()
    merge_and_overwrite_lora(
        lambda *args, **kwargs: base_dir, model = model, tokenizer = None, save_directory = out, push_to_hub = False,
        save_method = "merged_16bit", output_dtype = torch.bfloat16, low_disk_space_usage = True, use_temp_file = False,
    )
    _check_tables(read_safetensors_dir(out), base_dir, tie, 0.5)
    _check_builds(table_builds, model, tie)


@pytest.mark.parametrize("tie", [True, False])
def test_a_hub_push(tmp_path, tie, table_builds, monkeypatch):
    from huggingface_hub import HfApi, ModelCard
    model, base_dir = _trained(tmp_path, tie)
    saved = {}

    def upload_file(self, *args, path_or_fileobj = None, path_in_repo = None, **kwargs):
        if path_in_repo.endswith(".safetensors"):
            with open(path_or_fileobj, "rb") as f: saved.update(load(f.read()))

    def upload_folder(self, *args, folder_path = None, **kwargs):
        for name in os.listdir(folder_path):
            upload_file(self, path_or_fileobj = os.path.join(folder_path, name), path_in_repo = name)

    monkeypatch.setattr(HfApi, "upload_file", upload_file)
    monkeypatch.setattr(HfApi, "upload_folder", upload_folder)
    monkeypatch.setattr(HfApi, "create_repo", lambda self, *args, **kwargs: "https://huggingface.co/someone/merged")
    monkeypatch.setattr(HfApi, "repo_info", lambda self, *args, **kwargs: type("Info", (), {"private": True})())
    monkeypatch.setattr(HfApi, "list_repo_files", lambda self, *args, **kwargs: [])
    monkeypatch.setattr(ModelCard, "push_to_hub", lambda self, *args, **kwargs: None)
    monkeypatch.setattr(saving_utils, "_active_merge_device", lambda: "cpu")
    monkeypatch.setattr(saving_utils, "DEVICE_TYPE", "cpu")
    monkeypatch.chdir(tmp_path)
    table_builds.clear()
    merge_and_overwrite_lora(
        lambda *args, **kwargs: base_dir, model = model, tokenizer = None, save_directory = "someone/merged",
        save_method = "merged_16bit", output_dtype = torch.bfloat16, low_disk_space_usage = True, push_to_hub = True,
        token = "hf_fake",
    )
    _check_tables(saved, base_dir, tie, 0.5)
    _check_builds(table_builds, model, tie)


def test_a_kept_table_is_never_given_to_a_later_layer():
    pytest.importorskip("peft")
    from peft.tuners.trainable_tokens.layer import TrainableTokensLayer
    tables = {}
    for value in range(50):
        layer = TrainableTokensLayer(torch.nn.Embedding(8, 4), "default", token_indices = [1])
        layer.update_layer("default", token_indices = [1])
        with torch.no_grad(): layer.trainable_tokens_delta["default"].fill_(value)
        assert (_active_trainable_tokens_weight(layer, tables)[1] == value).all()
        del layer
