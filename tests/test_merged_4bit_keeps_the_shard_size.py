# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team.

import json
import shutil

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("bitsandbytes")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from safetensors.torch import load_file

from unsloth_zoo.saving_utils import merge_and_overwrite_lora

LIMIT = 30_000


def _model(folder, base_limit = "5GB"):
    config = transformers.LlamaConfig(
        vocab_size = 64, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 4,
        num_attention_heads = 4, num_key_value_heads = 4, max_position_embeddings = 64,
    )
    if not folder.exists():
        transformers.LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(folder, max_shard_size = base_limit)
    nf4 = transformers.BitsAndBytesConfig(
        load_in_4bit = True, bnb_4bit_quant_type = "nf4", bnb_4bit_compute_dtype = torch.bfloat16,
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        folder, quantization_config = nf4, device_map = {"": "cpu"}, dtype = torch.bfloat16,
    )
    torch.manual_seed(0)
    model = peft.get_peft_model(model, peft.LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"]))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name: param.fill_(0.01)
    return model


def _saved(tmp_path, monkeypatch, name, **kwargs):
    from transformers import PreTrainedModel

    model = _model(tmp_path / "base")
    sizes, save = [], PreTrainedModel.save_pretrained
    def spy(self, *args, **kw):
        sizes.append(kw.get("max_shard_size"))
        return save(self, *args, **kw)
    monkeypatch.setattr(PreTrainedModel, "save_pretrained", spy)
    out = tmp_path / name
    merge_and_overwrite_lora(
        lambda name, **_: name, model, None, str(out),
        save_method = "merged_4bit", **kwargs,
    )
    monkeypatch.undo()
    return out, sizes, {path.name: load_file(path) for path in out.glob("*.safetensors")}


def test_merged_4bit_keeps_the_shard_size(tmp_path, monkeypatch):
    _, sizes, whole = _saved(tmp_path, monkeypatch, "whole")
    assert sizes == ["5GB"] and list(whole) == ["model.safetensors"]

    small, _, files = _saved(tmp_path, monkeypatch, "small", max_shard_size = LIMIT)
    assert len(files) > 2
    assert max(sum(x.nbytes for x in file.values()) for file in files.values()) <= LIMIT
    weight_map = json.loads((small / "model.safetensors.index.json").read_text())["weight_map"]
    assert set(weight_map.values()) == set(files)
    joined = {name: x for file in files.values() for name, x in file.items()}
    whole = whole["model.safetensors"]
    assert joined.keys() == whole.keys()
    assert all(torch.equal(joined[name], whole[name]) for name in whole)

    # The files of the larger limit are gone when the same folder is used again, and the other way round.
    again, _, files = _saved(tmp_path, monkeypatch, "small")
    assert list(files) == ["model.safetensors"] and not (again / "model.safetensors.index.json").exists()
    model = transformers.AutoModelForCausalLM.from_pretrained(again, device_map = {"": "cpu"})
    other, _, files = _saved(tmp_path, monkeypatch, "small", max_shard_size = LIMIT)
    assert "model.safetensors" not in files and len(files) > 2
    reloaded = transformers.AutoModelForCausalLM.from_pretrained(other, device_map = {"": "cpu"})
    ids = torch.arange(8)[None]
    with torch.no_grad():
        assert torch.equal(model(ids).logits, reloaded(ids).logits)


@pytest.mark.parametrize("base_limit, limit", [("5GB", LIMIT), (100_000, None), (100_000, LIMIT)])
def test_saving_into_the_folder_of_the_base(tmp_path, monkeypatch, base_limit, limit):
    # A newer Unsloth moves the old files away itself: test without it.
    plain = transformers.PreTrainedModel.save_pretrained
    while getattr(plain, "_unsloth_replaces_the_other_layout", False): plain = plain.__wrapped__
    monkeypatch.setattr(transformers.PreTrainedModel, "save_pretrained", plain)

    def save(folder, out):
        merge_and_overwrite_lora(
            lambda name, **_: name, _model(folder, base_limit), None, str(out),
            save_method = "merged_4bit", max_shard_size = limit,
        )
    base, want = tmp_path / "base", tmp_path / "want"
    save(base, want)
    same = tmp_path / "same"
    shutil.copytree(base, same)
    (same / "pytorch_model.bin").write_bytes(b"the user's")
    save(same, same)

    def weights(folder):
        return {path.name for path in folder.iterdir() if path.name.startswith("model")}
    assert weights(same) == weights(want)
    assert (same / "pytorch_model.bin").read_bytes() == b"the user's"
    ids = torch.arange(8)[None]
    with torch.no_grad():
        one, two = (
            transformers.AutoModelForCausalLM.from_pretrained(x, device_map = {"": "cpu"})(ids).logits
            for x in (same, want)
        )
    assert torch.equal(one, two)
