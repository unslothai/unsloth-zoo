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

"""save_pretrained_merged(dtype = torch.float32) of a LoRA on a quantized checkpoint writes the decoded weights plus the
LoRA in float32, for every format the 16-bit export decodes. INT4 / INT8 packs: test_compressed_int_pack_merge.py."""

import json
import os

import pytest
import torch
from safetensors.torch import save_file

import _merge_e2e_helpers as H
from unsloth_zoo.mxfp4_dequant import mxfp4_dequantize_torch

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _nvfp4(weight):
    rows, cols = weight.shape
    groups = weight.view(rows, -1, 16)
    global_scale = (448 * 6 / weight.abs().max()).reshape(1)
    scale = (groups.abs().amax(-1) / 6 * global_scale).clamp(2 ** -6, 448).to(torch.float8_e4m3fn)
    step = (scale.float() / global_scale).unsqueeze(-1)
    codes = ((groups / step).abs().unsqueeze(-1) - _E2M1).abs().argmin(-1)
    decoded = (torch.where(groups < 0, -_E2M1[codes], _E2M1[codes]) * step).view(rows, cols)
    codes = (codes + 8 * (groups < 0)).view(rows, cols).to(torch.uint8)
    return {"weight_packed": codes[:, ::2] | (codes[:, 1::2] << 4), "weight_scale": scale,
            "weight_global_scale": global_scale}, decoded


def _exponents(weight):
    return torch.log2(weight.view(weight.shape[0], -1, 32).abs().amax(-1)).floor() - 2


def _mxfp4(weight):
    exponent = _exponents(weight)
    groups = weight.view(weight.shape[0], -1, 32) / torch.exp2(exponent).unsqueeze(-1)
    codes = (groups.abs().unsqueeze(-1) - _E2M1).abs().argmin(-1) + 8 * (groups < 0)
    codes = codes.view(weight.shape).to(torch.uint8)
    packed, scale = codes[:, ::2] | (codes[:, 1::2] << 4), (exponent + 127).to(torch.uint8)
    decoded = mxfp4_dequantize_torch(packed.view(len(packed), -1, 16), scale, dtype = torch.float32).view(weight.shape)
    return {"weight_packed": packed, "weight_scale": scale}, decoded


def _mxfp8(weight):
    exponent = _exponents(weight)
    step = torch.exp2(exponent).repeat_interleave(32, dim = 1)
    codes = (weight / step).to(torch.float8_e4m3fn)
    return {"weight": codes, "weight_scale": (exponent + 127).to(torch.uint8)}, codes.float() * step


def _fp8(weight):
    scale = (weight.abs().amax(1, keepdim = True) / 448).to(torch.bfloat16)
    codes = (weight / scale).to(torch.float8_e4m3fn)
    return {"weight": codes, "weight_scale": scale}, codes.float() * scale.float()


def _block_fp8(weight):
    scale = (weight.abs().max() / 448).reshape(1, 1)
    codes = (weight / scale).to(torch.float8_e4m3fn)
    return {"weight": codes, "weight_scale_inv": scale}, codes.float() * scale


def _llm_int8(weight):
    absmax = weight.abs().amax(1)
    codes = (weight / absmax[:, None] * 127).round().to(torch.int8)
    return {"weight": codes, "SCB": absmax, "weight_format": torch.tensor(0, dtype = torch.uint8)}, codes.float() * (absmax[:, None] / 127)


def _compressed(fmt, **weights):
    weights = {"type": "float", "symmetric": True, **weights}
    return {"quant_method": "compressed-tensors", "format": fmt, "quantization_status": "compressed", "ignore": ["lm_head"],
            "config_groups": {"group_0": {"format": fmt, "targets": ["Linear"], "weights": weights}}}


_FORMATS = {
    "nvfp4": (_nvfp4, _compressed("nvfp4-pack-quantized", num_bits = 4, strategy = "tensor_group", group_size = 16)),
    "mxfp4": (_mxfp4, _compressed("mxfp4-pack-quantized", num_bits = 4, strategy = "group", group_size = 32)),
    "mxfp8": (_mxfp8, _compressed("mxfp8-quantized", num_bits = 8, strategy = "group", group_size = 32)),
    "fp8": (_fp8, _compressed("float-quantized", num_bits = 8, strategy = "channel")),
    "block_fp8": (_block_fp8, {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128], "activation_scheme": "dynamic"}),
    "llm_int8": (_llm_int8, {"quant_method": "bitsandbytes", "load_in_8bit": True, "load_in_4bit": False}),
}


def _write(folder, config, tensors, quant):
    """Two shards; the scale of a weight is in the other one, except gpt-oss's, which is always beside its blocks."""
    os.makedirs(folder)
    with open(f"{folder}/config.json", "w") as f:
        json.dump({**config, "quantization_config": quant}, f)
    where = {k: f"model-0000{1 + k.endswith(('scale', 'scale_inv', 'SCB'))}-of-00002.safetensors" for k in tensors}
    for name in set(where.values()):
        save_file({k: v.contiguous() for k, v in tensors.items() if where[k] == name}, f"{folder}/{name}", metadata = {"format": "pt"})
    with open(f"{folder}/model.safetensors.index.json", "w") as f:
        json.dump({"metadata": {"total_size": 1}, "weight_map": where}, f)


def _check(family, plain, out, decoded, adapted):
    save_file({k: v.contiguous() for k, v in decoded.items()}, f"{plain}/model.safetensors", metadata = {"format": "pt"})
    written = H.read_safetensors_dir(out)
    assert set(written) == set(decoded) and {v.dtype for v in written.values()} == {torch.float32}
    H.assert_merge_correct(family = family, base_tensors = decoded, out_dir = out, save_dtype = torch.float32, adapted = adapted, base_dir = plain)
    with open(f"{out}/config.json") as f:
        config = json.load(f)
    assert "quantization_config" not in config and config.get("dtype", config.get("torch_dtype")) == "float32"
    # bf16 would have lost this: the export really holds more than 16 bits.
    assert any(not torch.equal(v, v.to(torch.bfloat16).float()) for v in written.values())


@pytest.mark.parametrize("family", ["llama", "qwen3_moe"])
@pytest.mark.parametrize("kind", list(_FORMATS))
def test_a_quantized_checkpoint_merges_to_float32(tmp_path, monkeypatch, kind, family):
    H.set_offline_cpu_env()
    spec, plain, folder, out = H.make_spec(family), str(tmp_path / "plain"), str(tmp_path / "quantized"), str(tmp_path / "out")
    spec.config.moe_intermediate_size = 64  # groups of 32
    model = H.build_and_save_base(spec, plain, dtype = torch.bfloat16)
    pack, quant = _FORMATS[kind]
    tensors, decoded = {}, {}
    for key, value in H.read_safetensors_dir(plain).items():
        if not key.endswith("_proj.weight"):
            tensors[key], decoded[key] = value, value.float()
            continue
        state, decoded[key] = pack(value.float())
        tensors.update({key[: -len("weight")] + name: v for name, v in state.items()})
    with open(f"{plain}/config.json") as f:
        _write(folder, json.load(f), tensors, quant)
    model.config._name_or_path = folder
    peft = H.attach_lora(model, spec, "full")
    H.run_merge(peft, folder, out, save_dtype = torch.float32)
    _check(family, plain, out, decoded, H.extract_adapted(peft))


def test_a_gpt_oss_mxfp4_checkpoint_merges_to_float32(tmp_path):
    """gpt-oss's own layout: one packed (experts, rows, groups, 16) tensor per stack, transposed in the model."""
    H.set_offline_cpu_env()
    spec, plain, folder, out = H.make_spec("gpt_oss"), str(tmp_path / "plain"), str(tmp_path / "quantized"), str(tmp_path / "out")
    spec.config.intermediate_size = 64  # groups of 32
    model = H.build_and_save_base(spec, plain, dtype = torch.bfloat16)
    tensors, decoded = {}, {}
    for key, value in H.read_safetensors_dir(plain).items():
        if not key.endswith(("experts.gate_up_proj", "experts.down_proj")):
            tensors[key], decoded[key] = value, value.float()
            continue
        stack = value.float().transpose(1, 2)
        experts, rows, columns = stack.shape
        state, plain_rows = _mxfp4(stack.reshape(-1, columns))
        tensors[key + "_blocks"] = state["weight_packed"].view(experts, rows, -1, 16)
        tensors[key + "_scales"] = state["weight_scale"].view(experts, rows, -1)
        decoded[key] = plain_rows.view(stack.shape).transpose(1, 2)
    assert len(tensors) == len(decoded) + 4
    with open(f"{plain}/config.json") as f:
        _write(folder, json.load(f), tensors, {"quant_method": "mxfp4"})
    model.config._name_or_path = folder
    peft = H.attach_lora(model, spec, "full")
    H.run_merge(peft, folder, out, save_dtype = torch.float32)
    _check("gpt_oss", plain, out, decoded, H.extract_adapted(peft))


def test_per_expert_loras_on_gpt_oss_mxfp4_merge_in_float32(tmp_path, monkeypatch):
    """A 4-bit gpt-oss holds one Linear per expert, and Unsloth's own MXFP4 decoder returns bf16."""
    from collections import defaultdict

    import transformers.integrations.mxfp4 as hf_mxfp4
    from unsloth_zoo import saving_utils as S

    def decode(blocks, scales, rows_per_chunk = None):
        return mxfp4_dequantize_torch(blocks, scales, dtype = torch.bfloat16).view(*blocks.shape[:2], -1)

    monkeypatch.setattr(hf_mxfp4, "convert_moe_packed_tensors", decode)
    monkeypatch.setattr(hf_mxfp4, "convert_moe_packed_tensors_cpu", decode, raising = False)
    torch.manual_seed(0)
    state, plain = _mxfp4(torch.randn(2 * 48, 64) * 0.05)
    name = "model.layers.0.mlp.experts.down_proj"
    path = str(tmp_path / "model.safetensors")
    save_file({name + "_blocks": state["weight_packed"].view(2, 48, -1, 16), name + "_scales": state["weight_scale"].view(2, 48, -1)}, path)
    loras = [(torch.randn(4, 64) * 0.05, torch.randn(48, 4) * 0.05) for _ in range(2)]
    stats = {f"{name}s.{i}": S.LoraStats(module = None, lora_A = a, lora_B = b, alpha = 1.0) for i, (a, b) in enumerate(loras)}
    S._merge_and_overwrite_lora_mxfp4(str(tmp_path), "model.safetensors", defaultdict(lambda: None, stats), torch.float32, "GptOssForCausalLM")
    want = torch.stack([w + b @ a for w, (a, b) in zip(plain.view(2, 48, 64), loras)]).transpose(1, 2)
    torch.testing.assert_close(H.read_safetensors_dir(str(tmp_path))[name], want, rtol = 0, atol = 1e-6)


def test_the_disk_check_counts_the_16_bit_tensors_a_float32_export_widens(tmp_path):
    from unsloth_zoo.saving_utils import _dequantized_shard_bytes

    path = str(tmp_path / "model.safetensors")
    save_file({"a.weight": torch.zeros(64, 64, dtype = torch.float8_e4m3fn), "b.weight": torch.zeros(64, 64, dtype = torch.bfloat16)}, path)
    header = os.path.getsize(path) - 3 * 64 * 64
    assert _dequantized_shard_bytes(path, 2) == header + 4 * 64 * 64
    assert _dequantized_shard_bytes(path, 4) == header + 8 * 64 * 64
