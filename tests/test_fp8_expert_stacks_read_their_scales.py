# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("transformers")

from unsloth_zoo import fp8_expert_stacks as S
from unsloth_zoo.temporary_patches import fp8_unscaled_guard as guard

if not hasattr(torch, "float8_e4m3fn"):
    pytest.skip("needs FP8 tensors", allow_module_level = True)

QUANT = {"quant_method": "compressed-tensors", "format": "float-quantized", "quantization_status": "compressed",
         "config_groups": {"g": {"targets": ["ThisLayerDoesNotExist"], "weights": {"num_bits": 8, "type": "float",
                                 "strategy": "channel", "symmetric": True}}}}


def _pack(weight):
    scale = weight.abs().amax(-1, keepdim = True) / 448
    return (weight / scale).to(torch.float8_e4m3fn), scale.to(torch.bfloat16)


def _checkpoint(path, shards = 1, drop_scale = None):
    from transformers import GraniteMoeConfig, GraniteMoeForCausalLM
    torch.manual_seed(0)
    config = GraniteMoeConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 16, num_hidden_layers = 2,
                              num_attention_heads = 4, num_key_value_heads = 2, num_local_experts = 4,
                              num_experts_per_tok = 2, pad_token_id = 0, bos_token_id = 1, eos_token_id = 2)
    model = GraniteMoeForCausalLM(config).to(torch.bfloat16)
    model.save_pretrained(path)
    from safetensors.torch import load_file
    tensors = load_file(os.path.join(path, "model.safetensors"))
    stacks = [k for k, v in tensors.items() if v.dim() == 3]
    assert len(stacks) == 4 and all(k.endswith(".weight") for k in stacks)
    want = {k: tensors[k].float() for k in stacks}
    for k in stacks:
        tensors[k], scale = _pack(tensors[k].float())
        if k != drop_scale:
            tensors[k + "_scale"] = scale
    if shards == 1:
        save_file(tensors, os.path.join(path, "model.safetensors"), metadata = {"format": "pt"})
    else:
        os.remove(os.path.join(path, "model.safetensors"))
        parts = [{k: v for k, v in tensors.items() if k.endswith("_scale") == bool(i)} for i in range(2)]
        names = [f"model-0000{i + 1}-of-00002.safetensors" for i in range(2)]
        for name, part in zip(names, parts):
            save_file(part, os.path.join(path, name), metadata = {"format": "pt"})
        index = {k: name for name, part in zip(names, parts) for k in part}
        with open(os.path.join(path, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {"total_size": 1}, "weight_map": index}, f)
    return want


class _Config:
    def __init__(self, method = "compressed-tensors"):
        self.quantization_config = {"quant_method": method}


class _Model:
    def __init__(self, method = "compressed-tensors"):
        self.config = _Config(method)


def _load(path):
    """Loads through the guard with compressed-tensors detection forced on: the test checkpoint has no quantization config."""
    from transformers import GraniteMoeForCausalLM
    from transformers.modeling_utils import PreTrainedModel

    guard.patch_unscaled_fp8_guard()
    is_ct = S._is_compressed_tensors
    S._is_compressed_tensors = lambda model: True
    try:
        assert PreTrainedModel._load_pretrained_model._unsloth_fp8_guard
        return GraniteMoeForCausalLM.from_pretrained(path, dtype = torch.bfloat16)
    finally:
        S._is_compressed_tensors = is_ct


@pytest.mark.parametrize("shards", [1, 2])
def test_stacks_load_with_their_scales(tmp_path, shards):
    want = _checkpoint(str(tmp_path), shards)
    got = [p.detach().float() for n, p in _load(str(tmp_path)).named_parameters() if p.dim() == 3]
    assert len(got) == len(want) == 4
    for stack in want.values():
        errors = [((g - stack).norm() / stack.norm()).item() for g in got if g.shape == stack.shape]
        assert min(errors) < 0.05, errors
    assert not S._FILES


def test_other_files_open_as_before(tmp_path):
    from transformers import modeling_utils
    _checkpoint(str(tmp_path))
    file = str(tmp_path / "model.safetensors")
    _load(str(tmp_path))
    with modeling_utils.safe_open(file, framework = "pt") as f:
        key = next(k for k in f.keys() if k.endswith("weight_scale"))
        assert f.get_tensor(key[: -len("_scale")]).dtype == torch.float8_e4m3fn


def test_what_counts_as_a_stack(tmp_path):
    codes = torch.ones(3, 8, 4).to(torch.float8_e4m3fn)
    save_file({"a.weight": codes, "a.weight_scale": torch.ones(3, 8, 1), "b.weight": codes.clone(), "c.weight": codes[0].clone(),
               "c.weight_scale": torch.ones(8, 1), "d.weight": codes.float(), "d.weight_scale": torch.ones(3, 8, 1)},
              str(tmp_path / "model.safetensors"))
    files = [str(tmp_path / "model.safetensors")]
    assert set(S.fp8_expert_stacks(_Model(), files).weights) == {"a.weight"}
    assert S.fp8_expert_stacks(_Model("fp8"), files) is None and S.fp8_expert_stacks(_Model(), None) is None


def test_a_stack_nobody_decoded_is_refused(tmp_path):
    _checkpoint(str(tmp_path))
    files = [str(tmp_path / "model.safetensors")]
    stacks = S.fp8_expert_stacks(_Model(), files)
    assert stacks.unread() == sorted(stacks.scales)
    with pytest.raises(RuntimeError, match = "without their scales"):
        guard._refuse_unscaled_fp8(_Model(), stacks.unread(), files)


def test_overlapping_loads_of_one_checkpoint(tmp_path):
    from transformers import modeling_utils
    _checkpoint(str(tmp_path))
    files = [str(tmp_path / "model.safetensors")]
    first, second = (S.fp8_expert_stacks(_Model(), files) for _ in range(2))
    one, two = S.decode_fp8_expert_stacks(first), S.decode_fp8_expert_stacks(second)
    one.__enter__()
    with two:
        one.__exit__()
        with modeling_utils.safe_open(files[0], framework = "pt") as f:
            for key in second.weights:
                assert f.get_tensor(key).dtype == torch.float32
    assert not second.unread() and not S._FILES


def test_the_cpu_backend_still_installs_the_guard():
    code = ("import transformers.modeling_utils as m; from unsloth_zoo.cpu.runtime import apply_cpu_security_patches as a; "
            "names = a(); assert 'patch_unscaled_fp8_guard' in names, names; "
            "assert m.PreTrainedModel._load_pretrained_model._unsloth_fp8_guard")
    env = {**os.environ, "UNSLOTH_IS_PRESENT": "1", "CUDA_VISIBLE_DEVICES": "",
           "PYTHONPATH": os.pathsep.join([os.path.dirname(os.path.dirname(S.__file__)), os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run([sys.executable, "-c", code], env = env, capture_output = True, text = True)
    assert done.returncode == 0, done.stderr[-2000:]
