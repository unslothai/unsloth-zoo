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

"""merged_16bit of a LoRA on a GPTQ or AWQ checkpoint: scale * (code - zero point) from the packed words, plus the LoRA. The
words are packed here one code at a time, so a wrong bit, channel or group order cannot cancel out."""

import json
import os

import pytest
import torch

import _merge_e2e_helpers as H
from safetensors.torch import save_file
from unsloth_zoo import saving_utils

SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
AWQ_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]  # AutoAWQ's gemm packing: the channels of one word, lowest bits first


def _words(codes, bits, order = None):
    """[n, m] codes -> [n, ceil(m * bits / 32)] signed int32."""
    per = 32 // bits
    out = []
    for row in codes.tolist():
        line = []
        for start in range(0, len(row), per):
            part = row[start : start + per]
            word = sum(part[c] << (bits * i) for i, c in enumerate(order or range(len(part))))
            line.append(word - (1 << 32) if word >= 1 << 31 else word)
        out.append(line)
    return torch.tensor(out, dtype = torch.int32)


def _pack(shape, seed, method = "gptq", bits = 4, group = 32, sym = True, act_order = False, v2 = False):
    """({suffix: tensor}, decoded float32 weight [out, in]) of random codes."""
    g = torch.Generator().manual_seed(seed)
    outs, ins = shape
    group = group if group > 0 else ins
    groups = -(-ins // group)
    codes = torch.randint(0, 2 ** bits, (ins, outs), generator = g)
    zeros = torch.full((groups, outs), 2 ** (bits - 1)) if sym else torch.randint(0, 2 ** bits, (groups, outs), generator = g)
    if not sym:
        zeros[0, :4] = torch.tensor([0, 2 ** bits - 1, 0, 1])  # zero point 0 is stored as all ones in the v1 format
    scales = (torch.rand(groups, outs, generator = g) * 1e-2 + 1e-3).to(torch.float16)
    index = torch.arange(ins) // group
    if act_order:
        index = index[torch.randperm(ins, generator = g)]
    decoded = torch.stack([scales[index[i]].float() * (codes[i] - zeros[index[i]]).float() for i in range(ins)], 1)
    if method == "awq":
        return {"qweight": _words(codes, 4, AWQ_ORDER), "qzeros": _words(zeros, 4, AWQ_ORDER), "scales": scales}, decoded
    stored = zeros if v2 else (zeros - 1) % 2 ** bits
    return {"qweight": _words(codes.t(), bits).t().contiguous(), "qzeros": _words(stored, bits), "scales": scales, "g_idx": index.int()}, decoded


VARIANTS = {
    "gptq_int4": ({"quant_method": "gptq", "bits": 4}, {}),
    "gptq_int4_asym": ({"quant_method": "gptq", "bits": 4, "sym": False}, dict(sym = False)),
    "gptq_act_order": ({"quant_method": "gptq", "bits": 4, "desc_act": True, "checkpoint_format": "gptq"}, dict(sym = False, act_order = True)),
    "gptq_int8": ({"quant_method": "gptq", "bits": 8}, dict(bits = 8, sym = False)),
    "gptq_int2": ({"quant_method": "gptq", "bits": 2}, dict(bits = 2, sym = False)),
    "gptq_v2": ({"quant_method": "gptq", "bits": 4, "checkpoint_format": "gptq_v2"}, dict(sym = False, v2 = True)),
    # The label says v1, the words are v2: gptqmodel sees it by the uniform midpoint.
    "gptq_v2_words_under_v1": ({"quant_method": "gptq", "bits": 4}, dict(v2 = True)),
    "awq": ({"quant_method": "awq", "bits": 4, "group_size": 32, "version": "gemm"}, dict(method = "awq", sym = False)),
    "awq_whole_column": ({"quant_method": "awq", "w_bit": 4, "q_group_size": -1}, dict(method = "awq", sym = False, group = -1)),
}


def _checkpoint(tmp_path, quant, pack, shards = 1, mixed = False, family = "llama", **config):
    """A tiny model with every projection packed: (LoRA model, folder, {key: tensor as a 16-bit file would hold it, float32})."""
    H.set_offline_cpu_env()
    spec, plain, folder = H.make_spec(family), str(tmp_path / "plain"), str(tmp_path / "packed")
    for key, value in config.items():
        setattr(spec.config, key, value)
    model = H.build_and_save_base(spec, plain, dtype = torch.bfloat16)
    tensors, decoded = {}, {}
    for i, (key, value) in enumerate(sorted(H.read_safetensors_dir(plain).items())):
        decoded[key] = value.float()
        if not key.endswith("_proj.weight"):
            tensors[key] = value.contiguous()
            continue
        packed, decoded[key] = _pack(value.shape, i, **{**pack, **(dict(bits = 8) if mixed and i % 2 else {})})
        tensors.update({key[: -len("weight")] + name: t for name, t in packed.items()})
    with open(f"{plain}/config.json") as f:
        config = json.load(f)
    os.makedirs(folder)
    with open(f"{folder}/config.json", "w") as f:
        json.dump({**config, "quantization_config": quant}, f)
    if shards == 1:
        save_file(tensors, f"{folder}/model.safetensors", metadata = {"format": "pt"})
    else:  # alternating names, so the companions of a weight are in the other file
        where = {k: SHARDS[i % 2] for i, k in enumerate(sorted(tensors))}
        for name in SHARDS:
            save_file({k: v for k, v in tensors.items() if where[k] == name}, f"{folder}/{name}", metadata = {"format": "pt"})
        with open(f"{folder}/model.safetensors.index.json", "w") as f:
            json.dump({"metadata": {}, "weight_map": where}, f)
    model.config._name_or_path = folder
    return H.attach_lora(model, spec, "full"), folder, decoded


def _merge(peft_model, folder, out, dtype = torch.float32, method = "merged_16bit"):
    saving_utils.merge_and_overwrite_lora(
        get_model_name = lambda *a, **k: folder, model = peft_model, tokenizer = None, save_directory = out,
        save_method = method, push_to_hub = False, output_dtype = dtype,
    )


def _check(peft_model, decoded, out, dtype):
    merged, adapted = H.read_safetensors_dir(out), H.extract_adapted(peft_model)
    assert merged.keys() == decoded.keys()
    assert adapted.keys() <= decoded.keys() and any(k.endswith("_proj.weight") for k in adapted)
    for key, base in decoded.items():
        want = base
        if key in adapted:
            a = adapted[key]
            want = base + a.alpha * (a.lora_B.float() @ a.lora_A.float())
        assert merged[key].dtype == dtype, key
        # bfloat16 rounds the decoded weight and the sum, each by up to 2^-9 of the larger one.
        rounding = 1e-6 if dtype is torch.float32 else 2 ** -8
        torch.testing.assert_close(merged[key].float(), want, rtol = 0, atol = rounding * max(base.abs().max(), want.abs().max()).item(), msg = key)
    with open(f"{out}/config.json") as f:
        assert "quantization_config" not in json.load(f)


@pytest.mark.parametrize("shards", [1, 2])
@pytest.mark.parametrize("name", VARIANTS)
def test_the_merge_adds_the_lora_to_the_decoded_weights(tmp_path, name, shards):
    quant, pack = VARIANTS[name]
    peft_model, folder, decoded = _checkpoint(tmp_path, quant, pack, shards)
    _merge(peft_model, folder, str(tmp_path / "out"))
    _check(peft_model, decoded, str(tmp_path / "out"), torch.float32)


@pytest.mark.parametrize("name", ["gptq_int4_asym", "awq"])
def test_the_default_16_bit_export_and_an_earlier_one_in_the_folder(tmp_path, name):
    quant, pack = VARIANTS[name]
    peft_model, folder, decoded = _checkpoint(tmp_path, quant, pack, 2)
    for _ in range(2):  # a second export must not take the first one's merged shards for its source
        _merge(peft_model, folder, str(tmp_path / "out"), torch.bfloat16)
        _check(peft_model, decoded, str(tmp_path / "out"), torch.bfloat16)


@pytest.mark.parametrize("name", ["gptq_act_order", "awq"])
def test_an_adapter_on_some_layers_only(tmp_path, name):
    """The other packed layers are decoded too, and hold exactly the decoded weight."""
    from peft import LoraConfig, get_peft_model
    peft_model, folder, decoded = _checkpoint(tmp_path, *VARIANTS[name], 2)
    model = get_peft_model(peft_model.unload(), LoraConfig(r = 4, target_modules = ["v_proj", "down_proj"], layers_to_transform = [1]))
    H.seed_lora(model)
    assert len(H.extract_adapted(model)) == 2
    _merge(model, folder, str(tmp_path / "out"))
    _check(model, decoded, str(tmp_path / "out"), torch.float32)
    merged = H.read_safetensors_dir(str(tmp_path / "out"))
    assert sum(torch.equal(merged[k], v) for k, v in decoded.items()) == len(decoded) - 2


def test_layers_with_another_bit_width(tmp_path):
    """gptqmodel's `dynamic` gives single layers other bits; the shapes tell them."""
    peft_model, folder, decoded = _checkpoint(tmp_path, {"quant_method": "gptq", "bits": 4, "dynamic": {"+:x": {"bits": 8}}}, dict(sym = False), mixed = True)
    _merge(peft_model, folder, str(tmp_path / "out"))
    _check(peft_model, decoded, str(tmp_path / "out"), torch.float32)


def test_layers_with_a_bias_that_peft_holds_twice(tmp_path):
    """PEFT's GPTQ and AWQ layers keep the base layer as quant_linear_module too, so its bias showed up under two names."""
    peft_model, folder, decoded = _checkpoint(tmp_path, *VARIANTS["gptq_int4"], attention_bias = True)
    for _, module in H._iter_lora_modules(peft_model):
        module.quant_linear_module = module.base_layer
    assert any(".quant_linear_module.bias" in k for k in peft_model.state_dict())
    _merge(peft_model, folder, str(tmp_path / "out"))
    _check(peft_model, decoded, str(tmp_path / "out"), torch.float32)


def test_the_size_of_a_layer_whose_weight_only_knows_its_shape():
    """gptqmodel's TorchLinear: `weight` is no tensor, so asking it for numel() ended the merge."""
    from types import SimpleNamespace
    layer = SimpleNamespace(in_features = 128, out_features = 64, qweight = torch.zeros(16, 64), weight = SimpleNamespace(shape = (64, 128)))
    assert saving_utils.get_torch_storage_size_new(saving_utils.LoraStats(layer, None, None, 0), 2) == 128 * 64 * 2


def test_an_unknown_layout_stops_before_a_shard_is_changed(tmp_path):
    peft_model, folder, _ = _checkpoint(tmp_path, *VARIANTS["awq"])
    tensors = H.read_safetensors_dir(folder)
    key = next(k for k in tensors if k.endswith(".qzeros"))
    tensors[key] = tensors[key][:, :-1].contiguous()
    save_file(tensors, f"{folder}/model.safetensors", metadata = {"format": "pt"})
    with pytest.raises(RuntimeError, match = "is no AWQ layout.*Nothing was merged"):
        _merge(peft_model, folder, str(tmp_path / "out"))
    assert not any(k.endswith("_proj.weight") for k in H.read_safetensors_dir(str(tmp_path / "out")))


@pytest.mark.parametrize("name", ["gptq_int4", "awq"])
def test_the_cpu_save_takes_the_same_way(tmp_path, monkeypatch, name):
    from unsloth_zoo.cpu import loader
    quant, pack = VARIANTS[name]
    peft_model, folder, decoded = _checkpoint(tmp_path, quant, pack)
    peft_model.config.quantization_config = quant
    loader.save_pretrained_merged(peft_model, str(tmp_path / "out"), None, dtype = torch.float32)
    _check(peft_model, decoded, str(tmp_path / "out"), torch.float32)


def test_the_cpu_save_without_an_adapter_still_writes_the_checkpoint(tmp_path):
    """The merge writes nothing for a model that is no PeftModel, so the save returned with an empty folder."""
    from unsloth_zoo.cpu import loader
    quant, pack = VARIANTS["awq"]
    peft_model, _, decoded = _checkpoint(tmp_path, quant, pack)
    model = peft_model.unload()
    model.config.quantization_config = quant
    loader.save_pretrained_merged(model, str(tmp_path / "out"), None)
    assert H.read_safetensors_dir(str(tmp_path / "out")).keys() == decoded.keys()


@pytest.mark.parametrize("save", ["save_pretrained_merged", "push_to_hub_merged", "save_pretrained_gguf"])
def test_the_cpu_saves_read_a_private_base_with_the_users_token(tmp_path, monkeypatch, save):
    from unsloth_zoo.cpu import loader
    quant, pack = VARIANTS["awq"]
    peft_model, _, _ = _checkpoint(tmp_path, quant, pack)
    peft_model.config.quantization_config = quant

    def merge(*args, token = None, **kwargs):
        raise InterruptedError(token)
    monkeypatch.setattr(saving_utils, "merge_and_overwrite_lora", merge)
    monkeypatch.setattr(loader, "_refuse_public_repo_for_private_push", lambda *a: None)
    with pytest.raises(InterruptedError, match = "^mine$"):
        getattr(loader, save)(peft_model, str(tmp_path / "out"), None, token = "mine")


@pytest.mark.parametrize("name", VARIANTS)
def test_a_layer_decoded_in_slices(name):
    quant, pack = VARIANTS[name]
    packed, decoded = _pack((64, 160), 0, **pack)
    layout = {"bits": quant.get("bits", 4), **saving_utils._gptq_awq_layout(quant)[0]}
    if layout.get("group_size", 1) < 1: layout["group_size"] = 160
    for step in (32, 64, 1024):
        assert torch.equal(saving_utils._decode_gptq_awq(packed, layout, (64, 160), torch.float32, step), decoded)


def test_experts_stored_one_by_one(tmp_path):
    """Qwen3 MoE GPTQ files hold each expert's qweight; Transformers 5 loads them as one stack."""
    quant, pack = VARIANTS["gptq_int4_asym"]
    peft_model, folder, decoded = _checkpoint(tmp_path, quant, pack, 2, family = "qwen3_moe")
    assert any(".experts.0.gate_proj.weight" in k for k in decoded)
    _merge(peft_model, folder, str(tmp_path / "out"))
    save_file(decoded, f"{tmp_path}/plain/model.safetensors", metadata = {"format": "pt"})  # the reference a stacked model is read from
    H.assert_merge_correct(family = "qwen3_moe", base_tensors = decoded, out_dir = str(tmp_path / "out"), save_dtype = torch.float32,
                           adapted = H.extract_adapted(peft_model), base_dir = str(tmp_path / "plain"))


def test_the_words_match_gptqmodel():
    """The same words through gptqmodel's own layers."""
    torch_layers = pytest.importorskip("gptqmodel.nn_modules.qlinear.torch")
    layout = saving_utils._gptq_awq_layout({"quant_method": "gptq", "checkpoint_format": "gptq_v2"})[0]
    packed, decoded = _pack((64, 128), 0, sym = False, act_order = True, v2 = True)
    layer = torch_layers.TorchLinear(bits = 4, group_size = 32, sym = False, desc_act = True, in_features = 128, out_features = 64, bias = False)
    for name, value in packed.items():
        getattr(layer, name).data = value
    layer.eval()
    theirs = layer.dequantize_weight(dtype = torch.float32).t()
    ours = saving_utils._decode_gptq_awq(packed, dict(layout, bits = 4), (64, 128), torch.float32)
    assert torch.equal(ours, decoded) and torch.equal(theirs, decoded)
