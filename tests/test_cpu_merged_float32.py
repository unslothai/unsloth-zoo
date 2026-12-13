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

"""CPU save_pretrained_merged(save_method = "merged_16bit", dtype = torch.float32) writes float32 weights with the
merged LoRA delta unrounded, as the GPU export documents; without dtype the export stays 16-bit."""

import copy
import glob
import json
import os

import pytest
import torch

_TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"


def _model(dtype, lora = True):
    from transformers import AutoModelForCausalLM
    try:
        model = AutoModelForCausalLM.from_pretrained(_TINY, dtype = dtype)
    except Exception as error:
        pytest.skip(reason = f"offline: {_TINY} is not in the HF cache ({error})")
    if not lora:
        return model
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    config = LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj", "up_proj", "down_proj"],
                        init_lora_weights = False)
    return get_peft_model(model, config)


def _read(directory):
    from safetensors.torch import load_file
    tensors = {}
    for path in sorted(glob.glob(os.path.join(directory, "*.safetensors"))):
        tensors.update(load_file(path))
    with open(os.path.join(directory, "config.json")) as f:
        return tensors, json.load(f)


def _reference(model):
    merged = copy.deepcopy(model).float()
    merged = merged.merge_and_unload() if hasattr(merged, "merge_and_unload") else merged
    return {k: v.detach().float() for k, v in merged.state_dict().items()}


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, "float32", "torch.float32"])
def test_float32_request_writes_unrounded_float32(tmp_path, monkeypatch, stream, dtype):
    from unsloth_zoo.cpu import loader
    monkeypatch.setenv("UNSLOTH_CPU_STREAM_MERGE", "1" if stream else "0")
    model = _model(torch.float32)
    reference = _reference(model)
    loader.save_pretrained_merged(model, str(tmp_path / "fp32"), save_method = "merged_16bit", dtype = dtype)
    tensors, config = _read(tmp_path / "fp32")
    floats = {k: v for k, v in tensors.items() if v.is_floating_point()}
    assert floats and all(v.dtype == torch.float32 for v in floats.values())
    assert config.get("dtype", config.get("torch_dtype")) == "float32"
    worst = max((v - reference[k]).abs().max().item() for k, v in floats.items())
    assert worst < 1e-6, worst


@pytest.mark.parametrize("stream", [True, False])
def test_bf16_base_lora_merges_in_float32(tmp_path, monkeypatch, stream):
    from unsloth_zoo.cpu import loader
    monkeypatch.setenv("UNSLOTH_CPU_STREAM_MERGE", "1" if stream else "0")
    model = _model(torch.bfloat16)
    reference = _reference(model)
    loader.save_pretrained_merged(model, str(tmp_path / "fp32"), save_method = "merged_16bit", dtype = torch.float32)
    tensors, _ = _read(tmp_path / "fp32")
    floats = {k: v for k, v in tensors.items() if v.is_floating_point()}
    assert floats and all(v.dtype == torch.float32 for v in floats.values())
    worst = max((v - reference[k]).abs().max().item() for k, v in floats.items())
    assert worst < 1e-6, worst
    assert next(model.parameters()).dtype == torch.bfloat16


@pytest.mark.parametrize("stream", [True, False])
def test_bf16_adapters_merge_in_float32(tmp_path, monkeypatch, stream):
    from unsloth_zoo.cpu import loader
    monkeypatch.setenv("UNSLOTH_CPU_STREAM_MERGE", "1" if stream else "0")
    model = _model(torch.float32)
    for name, param in model.named_parameters():
        if ".lora_" in name:
            param.data = param.data.bfloat16()
    reference = _reference(model)
    loader.save_pretrained_merged(model, str(tmp_path / "fp32"), save_method = "merged_16bit", dtype = torch.float32)
    tensors, _ = _read(tmp_path / "fp32")
    floats = {k: v for k, v in tensors.items() if v.is_floating_point()}
    worst = max((v - reference[k]).abs().max().item() for k, v in floats.items())
    assert worst < 1e-6, worst
    assert {p.dtype for n, p in model.named_parameters() if ".lora_" in n} == {torch.bfloat16}


@pytest.mark.parametrize("host_bf16", [True, False], ids = ["bf16_host", "no_bf16_host"])
@pytest.mark.parametrize("stream", [True, False])
def test_default_merged_16bit_stays_16bit(tmp_path, monkeypatch, stream, host_bf16):
    # Only dtype = torch.float32 widens the export. The 16-bit dtype follows the host (_merged_16bit_dtype): float16
    # on a CPU without native bf16 (GitHub's AMD runners), so pin the host instead of reading the runner's.
    from unsloth_zoo.cpu import loader
    monkeypatch.setenv("UNSLOTH_CPU_STREAM_MERGE", "1" if stream else "0")
    monkeypatch.setattr(loader, "cpu_bf16_supported", lambda: host_bf16)
    expected = torch.bfloat16 if host_bf16 else torch.float16
    model = _model(torch.float32)
    for name, kwargs in (("default", {}), ("bf16", {"dtype": torch.bfloat16}), ("none", {"dtype": None})):
        loader.save_pretrained_merged(model, str(tmp_path / name), save_method = "merged_16bit", **kwargs)
        tensors, _ = _read(tmp_path / name)
        assert {v.dtype for v in tensors.values() if v.is_floating_point()} == {expected}, name


def test_full_finetune_bf16_widens_to_float32(tmp_path):
    from unsloth_zoo.cpu import loader
    model = _model(torch.bfloat16, lora = False)
    reference = _reference(model)
    loader.save_pretrained_merged(model, str(tmp_path / "full"), save_method = "merged_16bit", dtype = torch.float32)
    tensors, _ = _read(tmp_path / "full")
    floats = {k: v for k, v in tensors.items() if v.is_floating_point()}
    assert all(v.dtype == torch.float32 for v in floats.values())
    assert all(torch.equal(v, reference[k]) for k, v in floats.items())
    assert next(model.parameters()).dtype == torch.bfloat16
