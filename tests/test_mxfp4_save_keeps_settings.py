# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""`save_method = "mxfp4"` of gpt-oss keeps the stop ids, the vocabulary size and the context settings of the trained model."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

import _merge_e2e_helpers as H

STOPS = [3, 4, 5]
OLD, NEW = 64, 70


def _build(folder, rows = OLD, train = (), prepare = None, **lora):
    """A packed gpt-oss whose config.json names one stop id and generation_config.json three, and a LoRA on top of it."""
    import transformers as T
    from peft import LoraConfig, get_peft_model

    H.set_offline_cpu_env()
    torch.manual_seed(H.SEED)
    model = T.GptOssForCausalLM(T.GptOssConfig(**H._common(
        vocab_size = OLD, hidden_size = 64, head_dim = 16, intermediate_size = 64, num_local_experts = 3,
        num_experts_per_tok = 2, eos_token_id = STOPS[0], pad_token_id = 0, bos_token_id = 2,
    ))).to(torch.bfloat16)
    model.generation_config = T.GenerationConfig(
        bos_token_id = 2, pad_token_id = 0, eos_token_id = STOPS, do_sample = True, temperature = 0.7)
    model.save_pretrained(folder)
    tensors = load_file(folder / "model.safetensors")
    for key in [k for k in tensors if k.endswith((".gate_up_proj", ".down_proj"))]:
        experts, width, out = tensors.pop(key).shape
        tensors[key + "_blocks"] = torch.randint(256, (experts, out, width // 32, 16), dtype = torch.uint8)
        tensors[key + "_scales"] = torch.full((experts, out, width // 32), 119, dtype = torch.uint8)
    save_file(tensors, folder / "model.safetensors", metadata = {"format": "pt"})
    config = json.loads((folder / "config.json").read_text())
    config["quantization_config"] = {"quant_method": "mxfp4"}
    (folder / "config.json").write_text(json.dumps(config))

    model.config._name_or_path = str(folder)
    if rows != OLD:
        model.resize_token_embeddings(rows)
        with torch.no_grad():
            for layer in (model.get_input_embeddings(), model.get_output_embeddings()):
                layer.weight[OLD:] = torch.randn(rows - OLD, 64)
    if prepare is not None: prepare(model.config)
    model = get_peft_model(model, LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj", *train], **lora))
    H.seed_lora(model)
    return model


def _save(model, base, out, **more):
    from unsloth_zoo.saving_utils import merge_and_overwrite_lora
    merge_and_overwrite_lora(**{**dict(
        get_model_name = lambda *a, **k: str(base), model = model, tokenizer = None, save_directory = str(out),
        save_method = "mxfp4", output_dtype = None, low_disk_space_usage = False, push_to_hub = False,
    ), **more})


def _read(folder, name):
    return json.loads(Path(folder, name).read_text())


def _reload(folder, ids):
    """Logits of plain Transformers in a new process, without any patch of Unsloth."""
    code = (
        "import sys, torch, transformers as T\n"
        "model = T.AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype = torch.bfloat16,\n"
        "    quantization_config = T.Mxfp4Config(dequantize = True)).eval()\n"
        "assert 'unsloth_zoo' not in sys.modules\n"
        "with torch.no_grad(): logits = model(torch.tensor([eval(sys.argv[2])])).logits.float()\n"
        "torch.save([logits, model.generation_config.eos_token_id], sys.argv[3])\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, str(folder), str(ids), str(folder / "logits.pt")],
        capture_output = True, text = True, env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout = 600,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    return torch.load(folder / "logits.pt")


@pytest.mark.parametrize("used", [False, True], ids = ["new folder", "used folder"])
def test_the_stop_ids_and_sampling_settings_are_saved(tmp_path, used):
    model = _build(tmp_path / "base")
    out = tmp_path / "out"
    if used:
        out.mkdir()
        (out / "generation_config.json").write_text('{"eos_token_id": 9, "max_length": 12}')
    _save(model, tmp_path / "base", out)
    saved = _read(out, "generation_config.json")
    assert saved["eos_token_id"] == STOPS and saved["do_sample"] is True and saved["temperature"] == 0.7
    assert "max_length" not in saved
    assert _reload(out, [1, 2, 3])[1] == STOPS


@pytest.mark.parametrize("low_disk", [False, True])
def test_a_push_uploads_them(tmp_path, monkeypatch, low_disk):
    from unsloth_zoo import saving_utils as S

    sent = {}

    class Hub:
        def upload_folder(self, folder_path, **kw):
            sent.update({p.name: p.read_bytes() for p in Path(folder_path).iterdir() if p.is_file()})

        def upload_file(self, path_or_fileobj, path_in_repo, **kw):
            sent[path_in_repo] = Path(path_or_fileobj).read_bytes()

        def list_repo_files(self, *args, **kw):
            return list(sent)

    model = _build(tmp_path / "base", rows = NEW)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(S, "create_huggingface_repo", lambda **kw: ("me", "me/out", Hub()))
    _save(model, tmp_path / "base", "me/out", push_to_hub = True, low_disk_space_usage = low_disk, token = "offline")
    assert json.loads(sent["generation_config.json"])["eos_token_id"] == STOPS
    assert json.loads(sent["config.json"])["vocab_size"] == NEW
    (tmp_path / "sent").write_bytes(sent["model.safetensors"])
    assert load_file(tmp_path / "sent")["lm_head.weight"].shape[0] == NEW


@pytest.mark.parametrize("train", [(), ("embed_tokens", "lm_head")], ids = ["frozen tables", "trained tables"])
def test_a_resized_vocabulary_loads_again(tmp_path, train):
    model = _build(tmp_path / "base", rows = NEW, train = train)
    _save(model, tmp_path / "base", tmp_path / "out")
    assert _read(tmp_path / "out", "config.json")["vocab_size"] == NEW
    before, after = (load_file(tmp_path / x / "model.safetensors") for x in ("base", "out"))
    for name in ("model.embed_tokens.weight", "lm_head.weight"):
        assert after[name].shape[0] == NEW
        if not train: assert torch.equal(after[name][:OLD], before[name])

    model = model.merge_and_unload()
    layers = model.model.layers
    for i, layer in enumerate(layers):
        from unsloth_zoo.mxfp4_dequant import mxfp4_dequantize_torch
        for name in ("gate_up_proj", "down_proj"):
            key = f"model.layers.{i}.mlp.experts.{name}"
            for part in ("_blocks", "_scales"): assert torch.equal(before[key + part], after[key + part])
            weight = mxfp4_dequantize_torch(before[key + "_blocks"], before[key + "_scales"], dtype = torch.bfloat16)
            getattr(layer.mlp.experts, name).data = weight.reshape(3, weight.shape[1], -1).transpose(1, 2).contiguous()
    ids = [1, OLD - 1, OLD, NEW - 1]
    with torch.no_grad(): expected = model.eval()(torch.tensor([ids])).logits.float()
    got = _reload(tmp_path / "out", ids)[0]
    assert got.shape[-1] == NEW
    assert (got - expected).abs().max() < 0.02 * expected.abs().max()


@pytest.mark.parametrize("rows", [OLD, NEW])
def test_trained_token_rows_are_saved(tmp_path, rows):
    model = _build(tmp_path / "base", rows = rows, trainable_token_indices = {"embed_tokens": [3, rows - 1]})
    for name, param in model.named_parameters():
        if "trainable_tokens" in name: param.data = torch.randn_like(param)
    _save(model, tmp_path / "base", tmp_path / "out")
    after = load_file(tmp_path / "out" / "model.safetensors")
    expected = model.merge_and_unload().get_input_embeddings().weight
    assert torch.equal(after["model.embed_tokens.weight"], expected.to(torch.bfloat16))


def test_the_context_settings_are_saved(tmp_path):
    rope = {"rope_type": "linear", "factor": 4.0}

    def prepare(config):
        config.max_position_embeddings = 4096
        if getattr(config, "rope_parameters", None) is not None: config.rope_parameters = {**rope, "rope_theta": 5000.0}
        else: config.rope_scaling = dict(rope)

    model = _build(tmp_path / "base", prepare = prepare)
    _save(model, tmp_path / "base", tmp_path / "out")
    saved = _read(tmp_path / "out", "config.json")
    assert saved["max_position_embeddings"] == 4096
    kept = saved.get("rope_parameters") or saved["rope_scaling"]
    assert kept["rope_type"] == "linear" and kept["factor"] == 4.0


def test_an_unchanged_vocabulary_keeps_its_bytes(tmp_path):
    model = _build(tmp_path / "base")
    _save(model, tmp_path / "base", tmp_path / "out")
    before, after = (load_file(tmp_path / x / "model.safetensors") for x in ("base", "out"))
    assert before.keys() == after.keys()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed == {f"model.layers.{i}.self_attn.{x}_proj.weight" for i in range(2) for x in "qv"}
    config = _read(tmp_path / "base", "config.json"), _read(tmp_path / "out", "config.json")
    assert all(config[1][k] == v for k, v in config[0].items() if k not in ("transformers_version", "dtype"))
