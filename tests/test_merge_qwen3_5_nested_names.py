# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import json
import os
import shutil

import pytest
import torch
from safetensors.torch import load_file, save_file

import _merge_e2e_helpers as H
from unsloth_zoo import saving_utils

transformers = pytest.importorskip("transformers")
FAMILIES = [f for f in ("qwen3_5", "qwen3_5_moe") if H.family_available(f)]
pytestmark = pytest.mark.skipif(not FAMILIES, reason = "this Transformers has no Qwen3.5")


def _tiny(family):
    text = dict(
        hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 4,
        num_key_value_heads = 2, vocab_size = 64, head_dim = 8, layer_types = ["linear_attention", "full_attention"],
        moe_intermediate_size = 16, shared_expert_intermediate_size = 16, num_experts = 4, num_experts_per_tok = 2,
    )
    vision = dict(hidden_size = 32, intermediate_size = 64, depth = 2, num_heads = 4, patch_size = 16, out_hidden_size = 32)
    config = transformers.AutoConfig.for_model(family)
    for part, values in ((config.text_config, text), (config.vision_config, vision)):
        for name, value in values.items():
            if hasattr(part, name):
                setattr(part, name, value)
    torch.manual_seed(H.SEED)
    return transformers.AutoModelForImageTextToText.from_config(config).to(torch.float32)


def _nested(name, whole):
    if name.startswith("model.visual.") or (whole and name.startswith("model.language_model.")):
        return "model." + "language_model." * max(whole, 1) + name[len("model."):]
    return name


def _write_base(folder, tensors, whole, shards):
    names = sorted(tensors)
    parts = [names[i::shards] for i in range(shards)]
    files = [f"model-{i + 1:05d}-of-{shards:05d}.safetensors" for i in range(shards)] if shards > 1 else ["model.safetensors"]
    for old in os.listdir(folder):
        if "safetensors" in old:
            os.remove(os.path.join(folder, old))
    weight_map = {}
    for file, part in zip(files, parts):
        save_file({_nested(n, whole): tensors[n].contiguous().clone() for n in part}, os.path.join(folder, file), {"format": "pt"})
        weight_map.update({_nested(n, whole): file for n in part})
    if shards > 1:
        size = sum(t.numel() * t.element_size() for t in tensors.values())
        with open(os.path.join(folder, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {"total_size": size}, "weight_map": weight_map}, f)


@pytest.mark.parametrize("shards", [1, 3])
@pytest.mark.parametrize("whole", [0, 1, 2])
@pytest.mark.parametrize("family", FAMILIES)
def test_merge_writes_the_usual_names(family, whole, shards, tmp_path):
    from peft import LoraConfig, get_peft_model

    H.set_offline_cpu_env()
    model = _tiny(family)
    base, merged = str(tmp_path / "base"), str(tmp_path / "merged")
    model.save_pretrained(base)
    model.config._name_or_path = base
    tensors = {n: t.detach().clone() for n, t in model.state_dict().items() if n != "lm_head.weight"}
    if family == "qwen3_5_moe":
        tensors["lm_head.weight"] = model.state_dict()["lm_head.weight"].detach().clone()
    _write_base(base, tensors, whole, shards)
    source = {f: open(os.path.join(base, f), "rb").read() for f in os.listdir(base)}

    model = get_peft_model(model, LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj", "qkv"]))
    H.seed_lora(model)
    expected = dict(tensors)
    for name, module in H._iter_lora_modules(model):
        key = H._module_to_key(name, None)
        delta = module.lora_B["default"].weight @ module.lora_A["default"].weight * module.scaling["default"]
        expected[key] = tensors[key] + delta.detach()
    assert any("visual" in n for n in expected if not torch.equal(expected[n], tensors[n]))

    H.run_merge(model, base, merged, save_dtype = torch.float32)

    found = H.read_safetensors_dir(merged)
    assert set(found) == set(expected)
    for name, tensor in expected.items():
        assert torch.allclose(found[name], tensor, atol = 1e-5, rtol = 1e-5), name
    index = H.read_index(merged)
    if shards > 1:
        assert set(index["weight_map"]) == set(expected)
        for name, file in index["weight_map"].items():
            assert name in load_file(os.path.join(merged, file))
    assert source == {f: open(os.path.join(base, f), "rb").read() for f in os.listdir(base)}

    again, info = transformers.AutoModelForImageTextToText.from_pretrained(
        merged, dtype = torch.float32, output_loading_info = True)
    assert not [n for n in info["missing_keys"] if n != "lm_head.weight"], info["missing_keys"]
    state = again.state_dict()
    for name, tensor in expected.items():
        assert torch.allclose(state[name], tensor, atol = 1e-5, rtol = 1e-5), name


def test_low_disk_upload_sends_the_usual_names(tmp_path, monkeypatch):
    from huggingface_hub import HfApi, ModelCard
    from peft import LoraConfig, get_peft_model

    H.set_offline_cpu_env()
    monkeypatch.setattr(saving_utils, "_active_merge_device", lambda: "cpu")
    family = FAMILIES[0]
    model = _tiny(family)
    base = str(tmp_path / "base")
    model.save_pretrained(base)
    model.config._name_or_path = base
    tensors = {n: t.detach().clone() for n, t in model.state_dict().items() if n != "lm_head.weight"}
    _write_base(base, tensors, 2, 3)
    model = get_peft_model(model, LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"]))
    H.seed_lora(model)
    sent = {}

    def upload_file(self, *args, path_or_fileobj = None, path_in_repo = None, **kwargs):
        with open(path_or_fileobj, "rb") as f:
            sent[path_in_repo] = f.read()

    class _Info:
        private = True

    monkeypatch.setattr(HfApi, "upload_file", upload_file)
    monkeypatch.setattr(HfApi, "upload_folder", lambda self, *a, **k: None)
    monkeypatch.setattr(HfApi, "create_repo", lambda self, *a, **k: "https://huggingface.co/fakeuser/merged")
    monkeypatch.setattr(HfApi, "repo_info", lambda self, *a, **k: _Info())
    monkeypatch.setattr(HfApi, "list_repo_files", lambda self, *a, **k: [])
    monkeypatch.setattr(ModelCard, "push_to_hub", lambda self, *a, **k: None)
    monkeypatch.chdir(tmp_path)
    saving_utils.merge_and_overwrite_lora(
        lambda *a, **k: base, model, tokenizer = None, save_directory = "fakeuser/merged", push_to_hub = True,
        token = "hf_fake", save_method = "merged_16bit", output_dtype = torch.float32, low_disk_space_usage = True,
    )
    from safetensors.torch import load
    names = {n: f for f, data in sent.items() if f.endswith(".safetensors") for n in load(data)}
    assert set(names) == set(tensors)
    assert json.loads(sent["model.safetensors.index.json"])["weight_map"] == names


def _base_and_lora(tmp_path, family = None, **lora):
    from peft import LoraConfig, get_peft_model

    H.set_offline_cpu_env()
    model = _tiny(family or FAMILIES[0])
    base = tmp_path / "base"
    model.save_pretrained(base)
    model.config._name_or_path = str(base)
    names = H.read_safetensors_dir(str(base))
    model = get_peft_model(model, LoraConfig(r = 4, lora_alpha = 8, **{"target_modules": ["q_proj"], **lora}))
    H.seed_lora(model)
    return model, base, names


def _bytes(folder):
    return {f: (folder / f).read_bytes() for f in os.listdir(folder) if "safetensors" in f}


@pytest.mark.parametrize("single_pass", ["1", "0"])
@pytest.mark.parametrize("route", ["local", "low_disk", "linked_base", "hard_linked_output", "linked_output", "cached"])
def test_no_name_is_written_into_the_base(route, single_pass, tmp_path, monkeypatch):
    model, base, tensors = _base_and_lora(tmp_path)
    _write_base(str(base), tensors, 1, 3)
    source, name, out = base, str(base), tmp_path / "merged"
    monkeypatch.setenv("UNSLOTH_MERGE_SINGLE_PASS", single_pass)
    monkeypatch.setattr(saving_utils, "_active_merge_device", lambda: "cpu")
    if route in ("linked_base", "cached"):
        from huggingface_hub import constants

        repo = tmp_path / "hub" / "models--ns--tiny"
        source, snapshot = repo / "blobs", repo / "snapshots" / ("0" * 40)
        shutil.copytree(base, source)
        snapshot.mkdir(parents = True)
        (repo / "refs").mkdir()
        (repo / "refs" / "main").write_text("0" * 40)
        for file in os.listdir(source):
            (snapshot / file).symlink_to(source / file)
        name = str(snapshot)
        if route == "cached":
            name = model.config._name_or_path = "ns/tiny"
            monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
            monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
            monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    elif route.endswith("output"):
        out.mkdir()
        for file in _bytes(base):
            (os.link if route == "hard_linked_output" else os.symlink)(base / file, out / file)
    before = _bytes(source)
    H.run_merge(model, name, str(out), save_dtype = torch.float32, low_disk_space_usage = route == "low_disk")
    assert _bytes(source) == before
    assert set(H.read_safetensors_dir(str(out))) == set(H.read_index(str(out))["weight_map"]) == set(tensors)
    for file in before:
        assert not (out / file).is_symlink() and not os.path.samefile(out / file, source / file)


def test_a_linked_file_is_never_renamed_in_place(tmp_path):
    model, base, tensors = _base_and_lora(tmp_path)
    _write_base(str(base), tensors, 1, 1)
    before, file = _bytes(base), "model.safetensors"
    out = tmp_path / "out"
    out.mkdir()
    os.link(base / file, out / file)
    assert saving_utils._write_usual_qwen3_5_names(str(out), [file], model)
    assert set(H.read_safetensors_dir(str(out))) == set(tensors) and _bytes(base) == before
    os.remove(out / file)
    os.symlink(base / file, out / file)
    with pytest.raises(RuntimeError, match = "outside the output directory"):
        saving_utils._write_usual_qwen3_5_names(str(out), [file], model)
    assert _bytes(base) == before


@pytest.mark.parametrize("stop_at", ["index", 0, 1, 2])
def test_the_next_run_finishes_an_interrupted_one(stop_at, tmp_path, monkeypatch):
    model, base, tensors = _base_and_lora(tmp_path)
    _write_base(str(base), tensors, 2, 3)
    files, left = sorted(f for f in _bytes(base) if not f.endswith(".json")), [3 if stop_at == "index" else stop_at]

    def no_index(*args, **kwargs):
        raise KeyboardInterrupt

    def stop(path, mode = "r", **kwargs):
        if mode == "r+b":
            left[0] -= 1
            if left[0] < 0:
                raise KeyboardInterrupt
        return open(path, mode, **kwargs)

    monkeypatch.setattr(saving_utils, "open", stop, raising = False)
    if stop_at == "index":
        monkeypatch.setattr(saving_utils, "_export_index_atomically", no_index)
    with pytest.raises(KeyboardInterrupt):
        saving_utils._write_usual_qwen3_5_names(str(base), files, model)
    monkeypatch.undo()
    assert saving_utils._write_usual_qwen3_5_names(str(base), files, model)
    found = H.read_safetensors_dir(str(base))
    assert set(found) == set(H.read_index(str(base))["weight_map"]) == set(tensors)
    assert all(torch.equal(found[name], tensors[name]) for name in tensors)


@pytest.mark.parametrize("files", [1, 2])
def test_both_names_of_a_tensor_are_left_alone(files, tmp_path):
    model = _tiny(FAMILIES[0])
    both = {"model.visual.a": torch.ones(2), "model.language_model.visual.a": torch.zeros(2)}
    for i in range(files):
        save_file(dict(list(both.items())[i::files]), tmp_path / f"{i}.safetensors")
    before = _bytes(tmp_path)
    assert not saving_utils._write_usual_qwen3_5_names(str(tmp_path), sorted(before), model)
    assert _bytes(tmp_path) == before


def test_the_lora_goes_into_the_usual_one_of_both_names(tmp_path):
    model, base, tensors = _base_and_lora(tmp_path, target_modules = ["q_proj", "qkv"])
    _write_base(str(base), tensors, 0, 1)
    old = load_file(base / "model.safetensors")
    save_file({**old, **tensors}, base / "model.safetensors", {"format": "pt"})
    H.run_merge(model, str(base), str(tmp_path / "merged"), save_dtype = torch.float32)
    found = H.read_safetensors_dir(str(tmp_path / "merged"))
    assert set(found) == set(old) | set(tensors)
    changed = {name for name in found if not torch.equal(found[name], {**old, **tensors}[name])}
    assert changed == {
        "model.language_model.layers.1.self_attn.q_proj.weight",
        *(f"model.visual.blocks.{i}.attn.qkv.weight" for i in range(2)),
    }


def test_text_only_model_writes_the_usual_names(tmp_path):
    from peft import LoraConfig, get_peft_model

    model, base, tensors = _base_and_lora(tmp_path)
    _write_base(str(base), tensors, 1, 3)
    text = transformers.AutoModelForCausalLM.from_config(model.config.text_config).to(torch.float32)
    text.model.load_state_dict(model.base_model.model.model.language_model.state_dict(), strict = False)
    text.config._name_or_path = str(base)
    text = get_peft_model(text, LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj"]))
    H.seed_lora(text)
    merged = str(tmp_path / "merged")
    H.run_merge(text, str(base), merged, save_dtype = torch.float32)
    found = H.read_safetensors_dir(merged)
    assert set(found) == set(H.read_index(merged)["weight_map"]) == set(tensors)
    key = "model.language_model.layers.1.self_attn.q_proj.weight"
    assert not torch.allclose(found[key], tensors[key])


@pytest.mark.skipif("qwen3_5_moe" not in FAMILIES, reason = "this Transformers has no Qwen3.5 MoE")
def test_expert_lora_finds_its_tensors_in_every_shard(tmp_path):
    model, base, tensors = _base_and_lora(
        tmp_path, "qwen3_5_moe", target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"])
    if not any(".experts.0." in name for name in tensors):
        pytest.skip(reason = "this Transformers saves stacked experts")
    found = []
    for whole in (0, 1):
        _write_base(str(base), tensors, whole, 3)
        merged = str(tmp_path / f"merged{whole}")
        H.run_merge(model, str(base), merged, save_dtype = torch.float32)
        found.append(H.read_safetensors_dir(merged))
    assert set(found[0]) == set(found[1]) == set(tensors)
    assert all(torch.equal(found[0][name], found[1][name]) for name in tensors)
    assert any(".experts." in name and not torch.equal(found[0][name], tensors[name]) for name in tensors)


def test_usual_names_stay_as_they_are(tmp_path, monkeypatch):
    family = FAMILIES[0]
    model = _tiny(family)
    path = tmp_path / "model.safetensors"
    save_file({"model.visual.a": torch.ones(2), "model.language_model.b": torch.ones(2)}, path)
    before = path.read_bytes()
    assert not saving_utils._write_usual_qwen3_5_names(str(tmp_path), [path.name], model)
    assert path.read_bytes() == before
    save_file({"model.language_model.visual.a": torch.ones(2)}, path)
    model.config.model_type = "another"
    monkeypatch.setattr(saving_utils, "_names_in", lambda paths: pytest.fail("read the files of another model"))
    assert not saving_utils._write_usual_qwen3_5_names(str(tmp_path), [path.name], model)
