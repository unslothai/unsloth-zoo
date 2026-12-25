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

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys

import pytest
import torch

if not hasattr(torch, "float8_e4m3fn"):
    pytest.skip("float8_e4m3fn unavailable", allow_module_level = True)

from safetensors.torch import load_file, save_file

from unsloth_zoo.cpu import FastCPUModel

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
_SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")


_PLAIN_LOAD = """
import sys, torch
from unsloth_zoo.cpu import install_cpu_training_defaults
install_cpu_training_defaults()
from transformers import AutoModelForCausalLM
AutoModelForCausalLM.from_pretrained(sys.argv[1], torch_dtype = torch.float32)
print("LOADED")
"""


def _pack_fp8(weight, scheme):
    weight = weight.float()
    scale = {
        "tensor": lambda: weight.abs().max() / 448,
        "row": lambda: weight.abs().amax(1) / 448,
        "block": lambda: weight.view(weight.shape[0] // 16, 16, -1, 16).abs().amax((1, 3)) / 448,
    }[scheme]()
    full = scale if scheme == "tensor" else scale[:, None] if scheme == "row" else \
        scale.repeat_interleave(16, 0).repeat_interleave(16, 1)
    codes = (weight / full).to(torch.float8_e4m3fn)
    return {"weight": codes, "weight_scale": scale}, codes.float() * full


def _pack_mxfp8(weight):
    """One power of two per 32 weights, stored as its exponent + 127."""
    groups = weight.float().view(weight.shape[0], -1, 32)
    exponent = torch.floor(torch.log2(groups.abs().amax(-1) / 448)) + 1
    codes = (groups / torch.exp2(exponent)[..., None]).to(torch.float8_e4m3fn)
    decoded = (codes.float() * torch.exp2(exponent)[..., None]).view(weight.shape)
    return {"weight": codes.view(weight.shape), "weight_scale_inv": (exponent + 127).to(torch.uint8)}, decoded


def _pack_nvfp4(weight):
    rows, cols = weight.shape
    groups = weight.float().view(rows, -1, 16)
    scale_2 = weight.float().abs().max() / (6 * 448)
    scale = (groups.abs().amax(-1) / 6 / scale_2).clamp(2 ** -6, 448).to(torch.float8_e4m3fn)
    step = (scale.float() * scale_2).unsqueeze(-1)
    codes = ((groups / step).abs().unsqueeze(-1) - _E2M1).abs().argmin(-1)
    decoded = (torch.where(groups < 0, -_E2M1[codes], _E2M1[codes]) * step).view(rows, cols)
    codes = (codes + 8 * (groups < 0)).view(rows, cols).to(torch.uint8)
    return {"weight": codes[:, ::2] | (codes[:, 1::2] << 4), "weight_scale": scale, "weight_scale_2": scale_2}, decoded


def _model(moe):
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(0)
    common = dict(
        vocab_size = 128, hidden_size = 64, intermediate_size = 96, num_hidden_layers = 2, num_attention_heads = 4,
        num_key_value_heads = 2, max_position_embeddings = 64, tie_word_embeddings = False, initializer_range = 0.1,
    )
    if not moe:
        return LlamaForCausalLM(LlamaConfig(**common))
    return Qwen3MoeForCausalLM(Qwen3MoeConfig(
        **common, head_dim = 16, moe_intermediate_size = 32, num_experts = 4, num_experts_per_tok = 2))


def _checkpoint(folder, algo = "FP8", scheme = "tensor", standalone = True, moe = False):
    folder = str(folder)
    _model(moe).to(torch.bfloat16).save_pretrained(folder)
    dense = {}
    for path in glob.glob(folder + "/*.safetensors"):
        dense.update(load_file(path))
        os.remove(path)
    tensors, decoded = {}, {}
    for key, value in dense.items():
        base = key[: -len(".weight")]
        if not base.endswith("_proj"):
            tensors[key], decoded[key] = value.contiguous(), value.float()
            continue
        packed, decoded[key] = _pack_nvfp4(value) if algo == "NVFP4" else _pack_mxfp8(value) if algo == "MXFP8" else \
            _pack_fp8(value, scheme)
        tensors.update({f"{base}.{name}": tensor.contiguous() for name, tensor in packed.items()})
        tensors[base + ".input_scale"] = torch.tensor(0.05)
        for name in "kv":
            if base.endswith(f"self_attn.{name}_proj"):
                tensors[f"{base}.{name}_scale"] = torch.tensor(0.0625)
    weight_map = {k: _SHARDS[k.endswith(("_scale", "_scale_inv")) or "lm_head" in k] for k in tensors}
    for shard in _SHARDS:
        save_file({k: v for k, v in tensors.items() if weight_map[k] == shard}, os.path.join(folder, shard), metadata = {"format": "pt"})
    with open(os.path.join(folder, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)
    block = {"quant_algo": algo, "kv_cache_quant_algo": "FP8", "exclude_modules": ["lm_head"]}
    with open(os.path.join(folder, "hf_quant_config.json"), "w") as f:
        json.dump({"producer": {"name": "modelopt", "version": "0.27.0"}, "quantization": block}, f)
    if not standalone:
        path = os.path.join(folder, "config.json")
        with open(path) as f:
            config = json.load(f)
        config["quantization_config"] = {"quant_method": "modelopt", "quant_algo": algo, "ignore": ["lm_head"]}
        with open(path, "w") as f:
            json.dump(config, f)
    return decoded


@pytest.fixture
def load(monkeypatch):
    import transformers

    class _Tokenizer:
        pad_token = eos_token = "</s>"
        pad_token_id = eos_token_id = 2
        padding_side = "right"
        init_kwargs = {}

        def __len__(self):
            return 128

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tokenizer())
    monkeypatch.setenv("UNSLOTH_CPU_FROZEN_BF16", "0")
    return lambda folder, **kwargs: FastCPUModel.from_pretrained(str(folder), max_seq_length = 32, **kwargs)[0]


def _saved(model, folder):
    model.save_pretrained(str(folder))
    out = {}
    for path in glob.glob(str(folder) + "/*.safetensors"):
        out.update(load_file(path))
    return out


@pytest.mark.parametrize("standalone", [True, False])
@pytest.mark.parametrize("algo, scheme, moe", [
    ("FP8", "tensor", False), ("FP8", "row", False), ("FP8", "block", False), ("FP8", "tensor", True),
    ("NVFP4", None, False), ("NVFP4", None, True), ("MXFP8", None, False),
])
def test_weights_are_decoded_with_their_scales(algo, scheme, moe, standalone, load, tmp_path):
    decoded = _checkpoint(tmp_path / "in", algo, scheme, standalone, moe)
    model = load(tmp_path / "in", load_in_4bit = False, dtype = torch.float32)
    assert getattr(model.config, "quantization_config", None) is None
    got = _saved(model, tmp_path / "out")
    assert set(got) == set(decoded)
    for key, weight in decoded.items():
        torch.testing.assert_close(got[key], weight, rtol = 1e-6, atol = 0)


def test_the_second_spelling_of_the_method_is_read_too(load, tmp_path):
    decoded = _checkpoint(tmp_path / "in", standalone = False)
    path = tmp_path / "in" / "config.json"
    config = json.loads(path.read_text())
    config["quantization_config"]["quant_method"] = "modelopt_mixed"
    path.write_text(json.dumps(config))
    model = load(tmp_path / "in", load_in_4bit = False, dtype = torch.float32)
    assert getattr(model.config, "quantization_config", None) is None
    got = _saved(model, tmp_path / "out")
    for key, weight in decoded.items():
        torch.testing.assert_close(got[key], weight, rtol = 1e-6, atol = 0)


@pytest.mark.parametrize("native_bf16", [True, False])
def test_the_default_4bit_request_loads_decoded_dense_weights(native_bf16, load, tmp_path, monkeypatch):
    from unsloth_zoo.cpu import loader

    # Set here, as CI runners come with and without native bfloat16; without it, a model that fits loads in float32.
    monkeypatch.setattr(loader, "cpu_bf16_supported", lambda: native_bf16)
    dtype = torch.bfloat16 if native_bf16 else torch.float32
    decoded = _checkpoint(tmp_path / "in")
    model = load(tmp_path / "in", load_in_4bit = True, dtype = torch.bfloat16)
    assert model._unsloth_cpu_4bit_skipped == "prequantized_modelopt"
    for key, weight in decoded.items():
        assert torch.equal(model.state_dict()[key], weight.to(dtype)), key
        assert model.state_dict()[key].dtype == dtype, key


def test_one_training_step_starts_from_the_source_models_loss(load, tmp_path):
    decoded = _checkpoint(tmp_path / "in", "NVFP4")
    ids = torch.arange(3, 27)[None]
    source = _model(False)
    source.load_state_dict(decoded)
    want = source(input_ids = ids, labels = ids).loss
    model = load(tmp_path / "in", load_in_4bit = False, dtype = torch.float32, full_finetuning = True)
    loss = model(input_ids = ids, labels = ids).loss
    torch.testing.assert_close(loss, want, rtol = 1e-4, atol = 0)
    loss.backward()
    torch.optim.SGD(model.parameters(), lr = 0.1).step()
    assert model(input_ids = ids, labels = ids).loss < loss


def test_a_format_without_a_decoder_stops_with_a_clear_message(load, tmp_path):
    _checkpoint(tmp_path / "in", "INT8")
    for path in glob.glob(str(tmp_path / "in") + "/*.safetensors"):
        tensors = {k: v.view(torch.int8) if v.dtype == torch.float8_e4m3fn else v for k, v in load_file(path).items()}
        save_file(tensors, path, metadata = {"format": "pt"})
    with pytest.raises(RuntimeError, match = "cannot be decoded on CPU"):
        load(tmp_path / "in", load_in_4bit = False, dtype = torch.float32)


def test_other_checkpoints_are_read_as_before(load, tmp_path, monkeypatch):
    from unsloth_zoo.cpu import loader

    _model(False).to(torch.bfloat16).save_pretrained(str(tmp_path / "in"))
    monkeypatch.setattr(loader, "decode_modelopt_weights", lambda: pytest.fail("not a ModelOpt checkpoint"))
    load(tmp_path / "in", load_in_4bit = False, dtype = torch.float32)


@pytest.mark.parametrize("standalone", [True, False])
def test_transformers_alone_no_longer_loads_unscaled_fp8(standalone, tmp_path):
    _checkpoint(tmp_path, standalone = standalone)
    out = subprocess.run([sys.executable, "-c", _PLAIN_LOAD, str(tmp_path)], capture_output = True, text = True)
    assert "LOADED" not in out.stdout and "without their scales" in out.stderr, out.stdout + out.stderr[-3000:]


def test_an_fp8_layer_the_model_does_not_use_is_no_error(tmp_path):
    from transformers import AutoModelForCausalLM

    from unsloth_zoo.cpu.runtime import apply_cpu_security_patches

    model = _model(False)
    assert "patch_unscaled_fp8_guard" in apply_cpu_security_patches()
    model.save_pretrained(str(tmp_path))
    path = str(tmp_path / "model.safetensors")
    extra, _ = _pack_fp8(torch.randn(64, 64), "tensor")
    save_file({**load_file(path), **{f"model.layers.9.mlp.up_proj.{k}": v for k, v in extra.items()}}, path, metadata = {"format": "pt"})
    AutoModelForCausalLM.from_pretrained(str(tmp_path), torch_dtype = torch.float32)


def test_overlapping_loads_decode_until_the_last_one_ends(tmp_path):
    from transformers import modeling_utils

    from unsloth_zoo.cpu.modelopt import _DecodedFile, decode_modelopt_weights

    decoded = _checkpoint(tmp_path / "fp8")
    _model(False).save_pretrained(str(tmp_path / "plain"))
    shard, key = str(tmp_path / "fp8" / _SHARDS[0]), "model.layers.0.mlp.up_proj.weight"
    original = modeling_utils.safe_open
    first, second = decode_modelopt_weights(), decode_modelopt_weights()
    first.__enter__()
    second.__enter__()
    first.__exit__(None, None, None)
    with modeling_utils.safe_open(shard, framework = "pt") as f:
        torch.testing.assert_close(f.get_tensor(key), decoded[key], rtol = 1e-6, atol = 0)
    with modeling_utils.safe_open(str(tmp_path / "plain" / "model.safetensors"), framework = "pt") as f:
        assert not isinstance(f, _DecodedFile)
    _checkpoint(tmp_path / "other")
    config = tmp_path / "other" / "config.json"
    config.write_text(json.dumps({**json.loads(config.read_text()), "quantization_config": {"quant_method": "fp8"}}))
    with modeling_utils.safe_open(str(tmp_path / "other" / _SHARDS[0]), framework = "pt") as f:
        assert not isinstance(f, _DecodedFile)
    second.__exit__(None, None, None)
    assert modeling_utils.safe_open is original


@pytest.mark.parametrize("case, stops", [
    ("scale_of_one", False), ("scale_beside_a_dense_weight", False), ("unused_fp8_namesake", False), ("unscaled", True),
])
def test_the_guard_only_stops_wrong_weights(case, stops, tmp_path):
    from transformers import AutoModelForCausalLM

    from unsloth_zoo.cpu.runtime import apply_cpu_security_patches

    model = _model(False)
    apply_cpu_security_patches()
    model.save_pretrained(str(tmp_path))
    path, base = str(tmp_path / "model.safetensors"), "model.layers.0.mlp.up_proj"
    tensors = load_file(path)
    tensors[base + ".weight_scale"] = torch.tensor(1.0 if case == "scale_of_one" else 0.1)
    if case in ("scale_of_one", "unscaled"):
        tensors[base + ".weight"] = tensors[base + ".weight"].to(torch.float8_e4m3fn)
    if case == "unused_fp8_namesake":
        tensors.update({f"mtp.{base}.{k}": v for k, v in _pack_fp8(torch.randn(16, 16), "tensor")[0].items()})
    save_file(tensors, path, metadata = {"format": "pt"})
    if stops:
        with pytest.raises(RuntimeError, match = "without their scales"):
            AutoModelForCausalLM.from_pretrained(str(tmp_path), torch_dtype = torch.float32)
    else:
        AutoModelForCausalLM.from_pretrained(str(tmp_path), torch_dtype = torch.float32)


def test_a_scale_beside_a_dense_weight_is_ignored(load, tmp_path):
    decoded = _checkpoint(tmp_path / "in")
    path = next(p for p in glob.glob(str(tmp_path / "in" / "*.safetensors")) if "model.norm.weight" in load_file(p))
    save_file({**load_file(path), "model.norm.weight_scale": torch.tensor(2.0)}, path, metadata = {"format": "pt"})
    model = load(tmp_path / "in", load_in_4bit = False, dtype = torch.float32)
    assert torch.equal(model.model.norm.weight, decoded["model.norm.weight"])


@pytest.mark.parametrize("sharded", [True, False])
def test_another_variant_in_the_folder_is_not_read(sharded, load, tmp_path):
    folder = tmp_path / "in"
    decoded = _checkpoint(folder)
    paths = [str(folder / shard) for shard in _SHARDS]
    tensors = {k: v for path in paths for k, v in load_file(path).items()}
    if not sharded:
        for path in (*paths, str(folder / "model.safetensors.index.json")):
            os.remove(path)
        save_file(tensors, str(folder / "model.safetensors"), metadata = {"format": "pt"})
    other = {k: v * 2 if k.endswith("weight_scale") else v for k, v in tensors.items()}
    save_file(other, str(folder / "model.test.safetensors"), metadata = {"format": "pt"})
    for variant, factor in ((None, 1), ("test", 2)):
        kwargs = {} if variant is None else {"variant": variant}
        model = load(folder, load_in_4bit = False, dtype = torch.float32, **kwargs)
        key = "model.layers.0.mlp.up_proj.weight"
        torch.testing.assert_close(model.state_dict()[key], decoded[key] * factor, rtol = 1e-6, atol = 0)


def test_the_format_may_be_named_only_by_the_callers_config(load, tmp_path):
    from transformers import AutoConfig

    decoded = _checkpoint(tmp_path / "in")
    os.remove(tmp_path / "in" / "hf_quant_config.json")
    config = AutoConfig.from_pretrained(str(tmp_path / "in"))
    config.quantization_config = {"quant_method": "modelopt", "quant_algo": "FP8"}
    model = load(tmp_path / "in", load_in_4bit = False, dtype = torch.float32, config = config)
    key = "model.layers.0.mlp.up_proj.weight"
    torch.testing.assert_close(model.state_dict()[key], decoded[key], rtol = 1e-6, atol = 0)
