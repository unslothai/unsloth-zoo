# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""save_method = "merged_16bit" of an NVFP4 base through merge_and_overwrite_lora, reloaded with stock transformers."""
from __future__ import annotations

import json
import os
import shutil

import pytest
import torch

if not hasattr(torch, "float8_e4m3fn"):
    pytest.skip("float8_e4m3fn unavailable", allow_module_level = True)

import _merge_e2e_helpers as H
from safetensors.torch import save_file

from unsloth_zoo import saving_utils

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
_NVFP4 = {
    "num_bits": 4, "type": "float", "symmetric": True, "strategy": "tensor_group", "group_size": 16,
    "dynamic": False, "actorder": None, "block_structure": None,
}
_FP8 = {
    "num_bits": 8, "type": "float", "symmetric": True, "strategy": "channel", "group_size": None,
    "dynamic": False, "actorder": None, "block_structure": None,
}


def _pack_nvfp4(weight):
    """({suffix: tensor}, decoded): the layout llm-compressor writes, low nibble first."""
    weight = weight.float()
    rows, cols = weight.shape
    global_scale = (448 * 6 / weight.abs().max()).reshape(1)
    groups = weight.view(rows, -1, 16)
    scale = (groups.abs().amax(-1) / 6 * global_scale).clamp(2 ** -6, 448).to(torch.float8_e4m3fn)
    step = (scale.float() / global_scale).unsqueeze(-1)
    codes = ((groups / step).abs().unsqueeze(-1) - _E2M1).abs().argmin(-1)
    negative = groups < 0
    decoded = (torch.where(negative, -_E2M1[codes], _E2M1[codes]) * step).view(rows, cols)
    codes = (codes + 8 * negative).view(rows, cols).to(torch.uint8)
    return {
        "weight_packed": codes[:, ::2] | (codes[:, 1::2] << 4), "weight_scale": scale,
        "weight_global_scale": global_scale, "input_global_scale": torch.tensor([12.5]),
    }, decoded.to(torch.bfloat16)


def _pack_fp8(weight, block = None):
    weight = weight.float()
    rows, cols = weight.shape
    if block is None:
        scale = full = weight.abs().amax(1, keepdim = True) / 448
    else:
        scale = torch.stack([
            torch.stack([part.abs().max() for part in line.split(block, 1)]) for line in weight.split(block, 0)
        ]) / 448
        full = scale.repeat_interleave(block, 0)[:rows].repeat_interleave(block, 1)[:, :cols]
    packed = (weight / full).to(torch.float8_e4m3fn)
    return {"weight": packed, "weight_scale": scale}, (packed.float() * full).to(torch.bfloat16)


def _pack_mxfp8(weight):
    """float8 codes with one e8m0 exponent byte per 32 values."""
    weight = weight.float()
    groups = weight.view(weight.shape[0], -1, 32)
    exponent = (groups.abs().amax(-1) / 448).log2().ceil()
    packed = (groups / exponent.exp2().unsqueeze(-1)).view_as(weight).to(torch.float8_e4m3fn)
    decoded = (packed.float().view_as(groups) * exponent.exp2().unsqueeze(-1)).view_as(weight)
    return {"weight": packed, "weight_scale": (exponent + 127).to(torch.uint8)}, decoded.to(torch.bfloat16)


def _quant_config(fp8 = False, block = None):
    groups = {"group_0": {
        "format": "nvfp4-pack-quantized", "targets": ["Linear"], "output_activations": None, "weights": dict(_NVFP4),
        "input_activations": dict(_NVFP4, dynamic = "local"),
    }}
    if fp8:
        weights = dict(_FP8) if block is None else dict(_FP8, strategy = "block", block_structure = [block, block])
        groups["group_1"] = {
            "format": "float-quantized", "targets": ["re:.*self_attn.*"], "output_activations": None, "weights": weights,
            "input_activations": {"num_bits": 8, "type": "float", "strategy": "token", "dynamic": True},
        }
        if fp8 == "mxfp8":
            groups["group_1"].update(format = "mxfp8-quantized", weights = dict(_FP8, strategy = "group", group_size = 32))
    return {
        "quant_method": "compressed-tensors", "format": "mixed-precision" if fp8 else "nvfp4-pack-quantized",
        "config_groups": groups, "ignore": ["lm_head"], "kv_cache_scheme": None, "sparsity_config": {},
        "quantization_status": "compressed",
    }


def _write_shards(folder, tensors, shards = 1, scales_apart = False):
    keys = sorted(tensors)
    if shards == 1:
        save_file(tensors, os.path.join(folder, "model.safetensors"), metadata = {"format": "pt"})
        return
    name = lambda i: f"model-{i % shards + 1:05d}-of-{shards:05d}.safetensors"  # noqa: E731
    owner = {k: i * shards // len(keys) for i, k in enumerate(keys)}
    if scales_apart:  # every companion scale of a weight one shard further
        for k in keys:
            base, _, suffix = k.rpartition(".")
            if suffix in ("weight_scale", "weight_global_scale"):
                owner[k] = owner.get(base + ".weight_packed", owner.get(base + ".weight")) + 1
    weight_map = {k: name(i) for k, i in owner.items()}
    for filename in sorted(set(weight_map.values())):
        save_file({k: tensors[k] for k in keys if weight_map[k] == filename},
                  os.path.join(folder, filename), metadata = {"format": "pt"})
    with open(os.path.join(folder, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)


def _nvfp4_checkpoint(root, spec, *, fp8 = False, block = None, quant = None, **shard_kwargs):
    """(packed folder, {key: decoded bf16 tensor}, folder holding that decoded checkpoint)."""
    plain, packed, decoded_dir = (os.path.join(root, n) for n in ("plain", "tiny-NVFP4", "decoded"))
    H.set_offline_cpu_env()
    H.build_and_save_base(spec, plain, dtype = torch.bfloat16)
    tensors, decoded = {}, {}
    for key, value in H.read_safetensors_dir(plain).items():
        base = key[: -len(".weight")]
        if value.dim() != 2 or not base.endswith("_proj"):
            tensors[key] = decoded[key] = value.contiguous()
            continue
        if not fp8 or "self_attn" not in key:
            state, decoded[key] = _pack_nvfp4(value)
        else:
            state, decoded[key] = _pack_mxfp8(value) if fp8 == "mxfp8" else _pack_fp8(value, block)
        tensors.update({f"{base}.{suffix}": t.contiguous() for suffix, t in state.items()})
    for folder in (packed, decoded_dir):
        os.makedirs(folder)
        shutil.copy(os.path.join(plain, "config.json"), folder)
    _write_shards(packed, tensors, **shard_kwargs)
    _write_shards(decoded_dir, decoded)
    config = json.load(open(os.path.join(packed, "config.json")))
    config["quantization_config"] = quant or _quant_config(fp8, block)
    json.dump(config, open(os.path.join(packed, "config.json"), "w"))
    return packed, decoded, decoded_dir


def _loaded(decoded_dir, packed):
    """The model a loader builds from the packed checkpoint: decoded weights, the packed folder as its source."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(decoded_dir, torch_dtype = torch.bfloat16)
    model.config._name_or_path = packed
    return model


def _logits(model):
    with torch.no_grad():
        return model.eval()(input_ids = torch.arange(1, 25).view(2, 12)).logits.float()


CELLS = {
    "one_shard": {},
    "scales_in_another_shard": dict(shards = 3, scales_apart = True),
    "fp8_beside": dict(fp8 = True, shards = 2, scales_apart = True),
    # 24 does not divide 32 / 64: the last block of a row and column is partial.
    "fp8_block_beside": dict(fp8 = True, block = 24, shards = 2),
    "mxfp8_beside": dict(fp8 = "mxfp8", shards = 2, scales_apart = True),
}


@pytest.mark.parametrize("cell", sorted(CELLS))
def test_merged_export_reloads_as_the_lora_model(cell, tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", "nearest")
    spec = H.make_spec("qwen3")
    packed, decoded, decoded_dir = _nvfp4_checkpoint(str(tmp_path), spec, **CELLS[cell])
    model = _loaded(decoded_dir, packed)
    base = _logits(model)
    peft = H.attach_lora(model, spec, "full")
    adapted, live = H.extract_adapted(peft), _logits(peft)
    out = str(tmp_path / "out")
    copied, copy_file = [], saving_utils._copy_file_from_source
    monkeypatch.setattr(saving_utils, "_copy_file_from_source", lambda *args: copied.append(args[2]) or copy_file(*args))
    H.run_merge(peft, packed, out, save_dtype = torch.bfloat16)
    # Each shard is written once, from the base where it is, and is the one a copied base gives.
    assert not [f for f in copied if f.endswith(".safetensors")]
    monkeypatch.setenv("UNSLOTH_MERGE_SINGLE_PASS", "0")
    H.run_merge(peft, packed, out + "_copied", save_dtype = torch.bfloat16)
    shards = [f for f in sorted(os.listdir(out)) if f.endswith(".safetensors")]
    assert shards and [f for f in copied if f.endswith(".safetensors")]
    for name in shards:
        with open(os.path.join(out, name), "rb") as once, open(os.path.join(out + "_copied", name), "rb") as twice:
            assert once.read() == twice.read()

    assert "quantization_config" not in json.load(open(os.path.join(out, "config.json")))
    assert set(H.read_safetensors_dir(out)) == set(decoded)
    index = H.read_index(out)
    assert index is None or set(index["weight_map"]) == set(decoded)
    n_adapted, n_pass = H.assert_merge_correct(
        family = "qwen3", base_tensors = decoded, out_dir = out, save_dtype = torch.bfloat16, adapted = adapted, base_dir = decoded_dir,
    )
    assert n_adapted == 14 and n_pass >= 3
    from transformers import AutoModelForCausalLM
    got = _logits(AutoModelForCausalLM.from_pretrained(out, torch_dtype = torch.bfloat16))
    shift = (live - base).abs().max()
    assert (got - live).abs().max() < 0.05 * shift


def test_expert_lora_merges_into_the_nvfp4_experts(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", "nearest")
    spec = H.make_spec("qwen3_moe")
    packed, decoded, decoded_dir = _nvfp4_checkpoint(str(tmp_path), spec, shards = 3, scales_apart = True)
    model = _loaded(decoded_dir, packed)
    if hasattr(model.model.layers[0].mlp.experts, "gate_up_proj"):  # transformers 5 stacks the experts
        spec.kind, spec.fused_params = "fused", ("mlp.experts.gate_up_proj", "mlp.experts.down_proj")
    peft = H.attach_lora(model, spec, "expert_only")
    live = _logits(peft)
    with peft.disable_adapter():
        shift = (live - _logits(peft)).abs().max()
    out = str(tmp_path / "out")
    H.run_merge(peft, packed, out, save_dtype = torch.bfloat16)
    merged = H.read_safetensors_dir(out)
    assert set(merged) == set(decoded) == set(H.read_index(out)["weight_map"])
    assert all(torch.equal(merged[k], decoded[k]) for k in decoded if ".experts." not in k)
    from transformers import AutoModelForCausalLM
    got = _logits(AutoModelForCausalLM.from_pretrained(out, torch_dtype = torch.bfloat16))
    assert shift > 0 and (got - live).abs().max() < 0.05 * shift


def test_tied_embeddings_and_kv_cache_scales(tmp_path):
    # kv_cache_scheme checkpoints store self_attn.k_scale / v_scale; the GGUF converter fails on them.
    spec = H.make_spec("qwen3")
    spec.config.tie_word_embeddings = True
    quant = dict(_quant_config(), kv_cache_scheme = {"num_bits": 8, "type": "float", "strategy": "tensor"})
    packed, decoded, decoded_dir = _nvfp4_checkpoint(str(tmp_path), spec, quant = quant)
    path = os.path.join(packed, "model.safetensors")
    tensors = H.read_safetensors_dir(packed)
    for name in ("k_scale", "v_scale"):
        tensors[f"model.layers.0.self_attn.{name}"] = torch.tensor([0.1], dtype = torch.bfloat16)
    save_file(tensors, path, metadata = {"format": "pt"})
    peft = H.attach_lora(_loaded(decoded_dir, packed), spec, "attn_only")
    adapted = H.extract_adapted(peft)
    out = str(tmp_path / "out")
    H.run_merge(peft, packed, out, save_dtype = torch.bfloat16)
    assert "lm_head.weight" not in decoded and set(H.read_safetensors_dir(out)) == set(decoded)
    H.assert_merge_correct(
        family = "qwen3", base_tensors = decoded, out_dir = out, save_dtype = torch.bfloat16, adapted = adapted, base_dir = decoded_dir,
    )


@pytest.mark.parametrize("nested", [False, True])
def test_vision_model_keeps_its_vision_tower(nested, tmp_path):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3VLConfig"):
        pytest.skip("Qwen3-VL needs a newer transformers")
    H.set_offline_cpu_env()
    config = transformers.Qwen3VLConfig(
        text_config = dict(H._common(head_dim = 8), rope_scaling = {"rope_type": "default", "mrope_section": [2, 1, 1]}),
        vision_config = dict(depth = 1, hidden_size = 32, intermediate_size = 48, num_heads = 2, out_hidden_size = 32,
                             deepstack_visual_indexes = [0], num_position_embeddings = 16),
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    model = transformers.Qwen3VLForConditionalGeneration(config).to(torch.bfloat16)
    folder = str(tmp_path / "tiny-NVFP4")
    model.save_pretrained(folder)
    tensors, decoded = {}, {}
    for key, value in H.read_safetensors_dir(folder).items():
        if "language_model" in key and key.endswith("_proj.weight"):
            state, decoded[key] = _pack_nvfp4(value)
            tensors.update({f"{key[: -len('.weight')]}.{s}": t.contiguous() for s, t in state.items()})
        else:
            tensors[key] = decoded[key] = value.contiguous()
    _write_shards(folder, tensors)
    saved = json.load(open(os.path.join(folder, "config.json")))
    (saved["text_config"] if nested else saved)["quantization_config"] = _quant_config()
    json.dump(saved, open(os.path.join(folder, "config.json"), "w"))
    model.config._name_or_path = folder
    spec = H.FamilySpec("qwen3_vl", "dense", config)
    peft = H.attach_lora(model, spec, "full")
    adapted = H.extract_adapted(peft)
    out = str(tmp_path / "out")
    H.run_merge(peft, folder, out, save_dtype = torch.bfloat16)
    n_adapted, n_pass = H.assert_merge_correct(
        family = "qwen3_vl", base_tensors = decoded, out_dir = out, save_dtype = torch.bfloat16, adapted = adapted, base_dir = folder,
    )
    assert n_adapted == 14 and n_pass > 10
    assert "quantization_config" not in open(os.path.join(out, "config.json")).read()


def _int_group(**change):
    weights = dict({"num_bits": 8, "type": "int", "symmetric": True, "strategy": "channel", "group_size": None}, **change)
    return {"format": "pack-quantized", "targets": ["re:.*embed_tokens.*"], "weights": weights}


@pytest.mark.parametrize("scenario", ["full", "expert_only"])
def test_an_int8_embedding_beside_nvfp4_is_decoded(scenario, tmp_path):
    # unsloth/gemma-4-E2B-it-NVFP4: NVFP4 and FP8 layers plus one INT8 pack-quantized embedding.
    pytest.importorskip("compressed_tensors")
    from test_compressed_int_pack_merge import _decompress, _pack

    spec = H.make_spec("qwen3" if scenario == "full" else "qwen3_moe")
    quant, group = _quant_config(fp8 = True), _int_group()
    quant["config_groups"]["group_2"] = group
    packed, decoded, decoded_dir = _nvfp4_checkpoint(str(tmp_path), spec, fp8 = True, quant = quant)
    tensors, key = H.read_safetensors_dir(packed), "model.embed_tokens.weight"
    state = _pack(tensors.pop(key), group)
    decoded[key] = _decompress(state, group).to(torch.bfloat16)
    tensors.update({f"model.embed_tokens.{k}": v.contiguous() for k, v in state.items()})
    os.remove(os.path.join(packed, "model.safetensors"))
    _write_shards(packed, tensors, shards = 2)
    _write_shards(decoded_dir, decoded)
    model = _loaded(decoded_dir, packed)
    if scenario == "expert_only" and hasattr(model.model.layers[0].mlp.experts, "gate_up_proj"):
        spec.kind, spec.fused_params = "fused", ("mlp.experts.gate_up_proj", "mlp.experts.down_proj")
    peft = H.attach_lora(model, spec, scenario)
    out = str(tmp_path / "out")
    H.run_merge(peft, packed, out, save_dtype = torch.bfloat16)
    merged = H.read_safetensors_dir(out)
    assert set(merged) == set(decoded) == set(H.read_index(out)["weight_map"])
    assert torch.equal(merged[key], decoded[key])
    if scenario == "full":
        H.assert_merge_correct(
            family = "qwen3", base_tensors = decoded, out_dir = out, save_dtype = torch.bfloat16,
            adapted = H.extract_adapted(peft), base_dir = decoded_dir,
        )


@pytest.mark.parametrize("change", [
    lambda q: q["config_groups"].update(group_1 = _int_group(num_bits = 2)),
    lambda q: q.update(sparsity_config = {"format": "sparse-24-bitmask"}),
    lambda q: q["config_groups"]["group_0"]["weights"].update(actorder = "group"),
    lambda q: q["config_groups"]["group_0"]["weights"].update(group_size = 32),
    lambda q: q["config_groups"]["group_0"].update(output_activations = {"num_bits": 8, "type": "float"}),
], ids = ["int2_beside", "sparse", "reordered_columns", "group_size_32", "output_activations"])
def test_layouts_the_merge_cannot_decode_refuse_before_writing(change, tmp_path):
    class _Tokenizer:
        def save_pretrained(self, save_directory):
            os.makedirs(save_directory, exist_ok = True)
            open(os.path.join(save_directory, "tokenizer.json"), "w").close()

    spec, quant = H.make_spec("qwen3"), _quant_config()
    change(quant)
    packed, _, decoded_dir = _nvfp4_checkpoint(str(tmp_path), spec, quant = quant)
    peft = H.attach_lora(_loaded(decoded_dir, packed), spec, "attn_only")
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match = "not supported.*Nothing was written"):
        H.run_merge(peft, packed, str(out), save_dtype = torch.bfloat16, tokenizer = _Tokenizer())
    assert not out.exists() or not os.listdir(out)


def test_a_weight_without_its_scales_refuses_before_any_shard_changes(tmp_path):
    spec = H.make_spec("qwen3")
    packed, _, decoded_dir = _nvfp4_checkpoint(str(tmp_path), spec)
    tensors = H.read_safetensors_dir(packed)
    del tensors["model.layers.1.mlp.up_proj.weight_global_scale"]
    save_file(tensors, os.path.join(packed, "model.safetensors"), metadata = {"format": "pt"})
    with pytest.raises(RuntimeError, match = "Nothing was merged"):
        saving_utils._compressed_nvfp4_disk_view(packed, ["model.safetensors"])


def test_disk_preflight_counts_the_second_rewrite_of_a_scale_in_another_shard(tmp_path, monkeypatch):
    # The scale cleanup rewrites a shard once more after every shard has grown to 16-bit size.
    from collections import namedtuple

    big, small = torch.zeros(4096, 2048, dtype = torch.uint8), torch.zeros(4096, 256, dtype = torch.float8_e4m3fn)
    one, two = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    save_file({"a.weight_packed": big, "a.weight_scale": small, "a.weight_global_scale": torch.ones(1),
               "b.weight_scale": small.clone(), "b.weight_global_scale": torch.ones(1)}, str(tmp_path / one))
    save_file({"b.weight_packed": big.clone()}, str(tmp_path / two))
    margin = saving_utils._REFRESH_DISK_MARGIN
    # Shard 1 grows by 24 MiB, shard 2 by 24 MiB: one pass peaks at 24 + 32 MiB, the cleanup at 48 + 34 MiB.
    free = margin + 70 * 2 ** 20
    monkeypatch.setattr(saving_utils.shutil, "disk_usage", lambda p: namedtuple("U", "total used free")(free, 0, free))
    with pytest.raises(RuntimeError, match = "Not enough disk space"):
        saving_utils._check_disk_for_dequantized_export(str(tmp_path), [one, two], torch.bfloat16, fp8_cleanup = True)


@pytest.mark.parametrize("quant, block", [
    ({"weight_block_size": [128, 128]}, (128, 128)),
    ({"config_groups": {"g": {"weights": dict(_FP8, strategy = "block", block_structure = [128, 128])}}}, (128, 128)),
    (_quant_config(fp8 = True, block = 24), (24, 24)),
    (_quant_config(fp8 = True), None),
])
def test_fp8_block_size_is_read_from_the_checkpoint(quant, block):
    assert saving_utils._fp8_block_size_of(quant) == block


def test_low_disk_push_uploads_only_decoded_weights(tmp_path, monkeypatch):
    # Shards are uploaded one by one, after the scales another shard still needed are gone.
    from huggingface_hub import HfApi, ModelCard
    from safetensors.torch import load

    uploaded = {}

    def upload_file(self, *args, path_or_fileobj = None, path_in_repo = None, **kwargs):
        with open(path_or_fileobj, "rb") as f:
            uploaded[path_in_repo] = f.read()

    monkeypatch.setattr(HfApi, "upload_file", upload_file)
    monkeypatch.setattr(HfApi, "upload_folder", lambda self, *a, **k: None)
    monkeypatch.setattr(HfApi, "create_repo", lambda self, *a, **k: "https://huggingface.co/someone/merged")
    monkeypatch.setattr(HfApi, "repo_info", lambda self, *a, **k: type("Info", (), {"private": True})())
    monkeypatch.setattr(HfApi, "list_repo_files", lambda self, *a, **k: [])
    monkeypatch.setattr(ModelCard, "push_to_hub", lambda self, *a, **k: None)
    monkeypatch.chdir(tmp_path)
    spec = H.make_spec("qwen3")
    packed, decoded, decoded_dir = _nvfp4_checkpoint(str(tmp_path), spec, shards = 3, scales_apart = True)
    peft = H.attach_lora(_loaded(decoded_dir, packed), spec, "attn_only")
    saving_utils.merge_and_overwrite_lora(
        get_model_name = lambda *a, **k: packed, model = peft, tokenizer = None, save_directory = "someone/merged",
        save_method = "merged_16bit", push_to_hub = True, low_disk_space_usage = True, token = "x",
    )
    shards = {name: load(data) for name, data in uploaded.items() if name.endswith(".safetensors")}
    tensors = {k: v for shard in shards.values() for k, v in shard.items()}
    assert set(tensors) == set(decoded) and {v.dtype for v in tensors.values()} == {torch.bfloat16}
    index = json.loads(uploaded["model.safetensors.index.json"])["weight_map"]
    assert index == {k: name for name, shard in shards.items() for k in shard}
    assert torch.equal(tensors["model.layers.0.mlp.up_proj.weight"], decoded["model.layers.0.mlp.up_proj.weight"])


@pytest.mark.parametrize("fp8", [False, True])
def test_a_quantized_base_without_an_adapter_is_written_as_16bit(fp8, tmp_path):
    spec = H.make_spec("qwen3")
    packed, decoded, decoded_dir = _nvfp4_checkpoint(str(tmp_path), spec, fp8 = fp8, shards = 2, scales_apart = True)
    model = _loaded(decoded_dir, packed)
    kwargs = dict(model = model, tokenizer = None, save_method = "merged_16bit", output_dtype = torch.bfloat16)
    out = str(tmp_path / "out")
    saving_utils.merge_and_overwrite_lora(lambda *a, **k: packed, save_directory = out, without_adapter = True, **kwargs)
    merged = H.read_safetensors_dir(out)
    assert set(merged) == set(decoded) and all(torch.equal(merged[k], decoded[k]) for k in decoded)
    assert "quantization_config" not in json.load(open(os.path.join(out, "config.json")))
    with pytest.warns(UserWarning, match = "not a PeftModel"):
        assert saving_utils.merge_and_overwrite_lora(lambda *a, **k: packed, save_directory = str(tmp_path / "no"), **kwargs) is None


def test_without_adapter_on_a_lora_model_keeps_its_trained_biases(tmp_path, monkeypatch):
    from peft import LoraConfig, get_peft_model

    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", "nearest")
    spec = H.make_spec("qwen3")
    spec.config.attention_bias = True
    packed, decoded, decoded_dir = _nvfp4_checkpoint(str(tmp_path), spec)
    model = get_peft_model(_loaded(decoded_dir, packed), LoraConfig(r = 4, target_modules = ["q_proj"], bias = "all"))
    with torch.no_grad():
        for param in model.parameters():
            if param.requires_grad: param.normal_(std = 0.05)
    kwargs = dict(model = model, tokenizer = None, save_method = "merged_16bit", output_dtype = torch.bfloat16)
    outs = {}
    for flag in (False, True):
        out = str(tmp_path / str(flag))
        saving_utils.merge_and_overwrite_lora(lambda *a, **k: packed, save_directory = out, without_adapter = flag, **kwargs)
        outs[flag] = H.read_safetensors_dir(out)
    bias = "model.layers.0.self_attn.q_proj.bias"
    assert not torch.equal(outs[True][bias], decoded[bias])
    assert all(torch.equal(outs[True][k], outs[False][k]) for k in decoded)


@pytest.mark.parametrize("resolved", ["model-FP8", "model"])
def test_an_fp8_checkpoint_without_an_adapter_ignores_its_16bit_sibling(resolved, tmp_path):
    group = {"targets": ["Linear"], "weights": _FP8, "format": "float-quantized"}
    quant = {"quant_method": "compressed-tensors", "format": "float-quantized", "config_groups": {"group_0": group}, "ignore": ["lm_head"]}
    packed, decoded, decoded_dir = _nvfp4_checkpoint(str(tmp_path / "build"), H.make_spec("qwen3"), fp8 = True)
    own, sibling = str(tmp_path / "model-FP8"), str(tmp_path / "model")
    shutil.copytree(decoded_dir, sibling)
    tensors = {}
    for key, value in decoded.items():
        if value.dim() != 2 or not key.endswith("_proj.weight"):
            tensors[key] = value
            continue
        state, decoded[key] = _pack_fp8(value * 2)
        tensors.update({f"{key[: -len('.weight')]}.{suffix}": t.contiguous() for suffix, t in state.items()})
    os.makedirs(own)
    save_file(tensors, os.path.join(own, "model.safetensors"), metadata = {"format": "pt"})
    config = json.load(open(os.path.join(decoded_dir, "config.json")))
    json.dump({**config, "quantization_config": quant}, open(os.path.join(own, "config.json"), "w"))
    out = str(tmp_path / "out")
    saving_utils.merge_and_overwrite_lora(
        lambda *a, **k: str(tmp_path / resolved), model = _loaded(sibling, own), tokenizer = None, save_directory = out,
        save_method = "merged_16bit", output_dtype = torch.bfloat16, without_adapter = True,
    )
    merged = H.read_safetensors_dir(out)
    assert set(merged) == set(decoded) and all(torch.equal(merged[k], decoded[k]) for k in decoded)
