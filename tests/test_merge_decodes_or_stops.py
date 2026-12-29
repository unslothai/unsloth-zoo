# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""A merge to 16-bit decodes INT8 as compressed-tensors does, or stops before the old folder changes."""

import hashlib
import json
import pathlib

import pytest
import torch

import _merge_e2e_helpers as H
import unsloth_zoo.saving_utils as S
from safetensors.torch import save_file


class _File:
    def __init__(self, tensors):
        self.get_tensor = tensors.__getitem__


def _decode(tensors, block_size = None):
    return S._fp8_dequantize_weight(_File(tensors), tensors, "m.weight", weight_block_size = block_size)[0]


def _args(strategy, symmetric):
    extra = {"group_size": 16} if strategy == "group" else {"block_structure": [4, 16]} if strategy == "block" else {}
    return dict(num_bits = 8, type = "int", strategy = strategy, symmetric = symmetric, **extra)


def _compress(weight, args, dtype):
    from compressed_tensors.compressors import BaseCompressor
    from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme

    rows, cols = {"tensor": (weight.shape[-2], weight.shape[-1]), "channel": (1, weight.shape[-1]),
                  "group": (1, 16), "block": (4, 16)}[args["strategy"]]
    tiles = weight.unfold(-2, rows, rows).unfold(-2, cols, cols).flatten(-2)
    low, high = tiles.amin(-1).clamp(max = 0), tiles.amax(-1).clamp(min = 0)
    if args["symmetric"]: scale, zero = tiles.abs().amax(-1) / 127, None
    else:
        scale = (high - low) / 255
        zero = (-128 - low / scale).round().clamp(-128, 127).to(torch.int8)
    if args["strategy"] == "tensor" and weight.ndim == 2:
        scale, zero = scale.reshape(1), None if zero is None else zero.reshape(1)
    state = {"weight": weight.to(dtype), "weight_scale": scale.to(dtype)}
    if zero is not None: state["weight_zero_point"] = zero
    scheme = QuantizationScheme(targets = ["Linear"], weights = QuantizationArgs.model_validate(args))
    compressor = BaseCompressor.get_value_from_registry("int-quantized")
    packed = compressor.compress(state, scheme)
    return packed, compressor.decompress(packed, scheme)["weight"]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("strategy", ["tensor", "channel", "group", "block"])
@pytest.mark.parametrize("shape", [(16, 48), (3, 16, 48)])
def test_int8_equals_the_library(shape, strategy, symmetric, dtype):
    library = pytest.importorskip("compressed_tensors.compressors").BaseCompressor
    if not hasattr(library.get_value_from_registry("int-quantized"), "can_compress"): pytest.skip("older compressor API")
    if strategy == "block" and len(shape) == 3: pytest.skip("the library has no blocks for stacked experts")
    torch.manual_seed(0)
    packed, want = _compress(torch.randn(shape), _args(strategy, symmetric), dtype)
    assert packed["weight"].dtype == torch.int8 and ("weight_zero_point" in packed) == (not symmetric)
    got = _decode({"m." + k: v for k, v in packed.items()}, (4, 16) if strategy == "block" else None)
    assert torch.equal(got.to(dtype), want)


def test_reordered_columns_use_the_scale_of_their_group():
    codes = torch.randint(-128, 128, (4, 6), dtype = torch.int8)
    scale, groups = torch.rand(4, 2), torch.tensor([1, 0, 0, 1, 1, 0], dtype = torch.int32)
    tensors = {"m.weight": codes, "m.weight_scale": scale, "m.weight_g_idx": groups}
    assert torch.equal(_decode(tensors), codes.float() * scale[:, groups.long()])
    tensors["m.weight_g_idx"] = torch.full((6,), -1)
    assert torch.equal(_decode(tensors), codes.float() * scale.repeat_interleave(3, 1))


def test_a_last_group_with_fewer_columns_keeps_the_group_size():
    codes, scale = torch.randint(-128, 128, (4, 24), dtype = torch.int8), torch.rand(4, 2)
    quant = {"config_groups": {"g": {"weights": _args("group", True)}, "h": {"weights": _args("channel", True)}}}
    got = _decode({"m.weight": codes, "m.weight_scale": scale}, S._fp8_block_size_of(quant))
    assert torch.equal(got, codes.float() * scale.repeat_interleave(torch.tensor([16, 8]), 1))


def test_a_scale_that_does_not_fit_stops():
    tensors = {"m.weight": torch.ones(4, 6, dtype = torch.int8), "m.weight_scale": torch.ones(3, 1)}
    with pytest.raises(RuntimeError, match = "does not divide"): _decode(tensors)


def _digest(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(pathlib.Path(folder).iterdir())}


def _base(tmp_path, change, quant):
    H.set_offline_cpu_env()
    spec, base = H.make_spec("llama"), tmp_path / "base"
    H.build_and_save_base(spec, str(base), dtype = torch.bfloat16)
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(str(base), torch_dtype = torch.bfloat16)
    tensors = {k: v.contiguous() for k, v in H.read_safetensors_dir(str(base)).items()}
    change(tensors)
    save_file(tensors, base / "model.safetensors", metadata = {"format": "pt"})
    config = json.loads((base / "config.json").read_text())
    (base / "config.json").write_text(json.dumps({**config, "quantization_config": quant}))
    model.config._name_or_path = str(base)
    return H.attach_lora(model, spec, "attn_only"), str(base)


INT8 = {"quant_method": "compressed-tensors", "format": "int-quantized",
        "config_groups": {"g": {"targets": ["Linear"], "weights": _args("channel", True)}}}
UNKNOWN = {"quant_method": "compressed-tensors", "format": "some-new-format", "config_groups": {}}
KEY = "model.layers.0.mlp.up_proj.weight"


def _codes(dtype, suffix = "weight", **scales):
    def change(tensors):
        rows, cols = tensors.pop(KEY).shape
        tensors[KEY.removesuffix("weight") + suffix] = torch.ones(rows, cols, dtype = dtype)
        for name in scales: tensors[KEY.removesuffix("weight") + name] = torch.ones(rows, 1)
    return change


@pytest.mark.parametrize("quant, change, named", [
    (UNKNOWN, _codes(torch.int8, weight_scale = 1), KEY),
    (UNKNOWN, _codes(torch.int32, "weight_packed", weight_scale = 1), KEY + "_packed"),
    (UNKNOWN, _codes(torch.float8_e4m3fn, weight_scale = 1), KEY),
    (UNKNOWN, _codes(torch.bfloat16, weight_scale = 1), KEY + "_scale"),
    (INT8, _codes(torch.int8), KEY),
    (INT8, _codes(torch.int16, weight_scale = 1), KEY),
    (INT8, _codes(torch.bfloat16, SCB = 1), KEY.removesuffix("weight") + "SCB"),
    ({**INT8, "format": "mixed-precision"}, _codes(torch.int8, weight_scale = 1), KEY),
    ({**INT8, "config_groups": {**INT8["config_groups"], "p": {
        "targets": ["Linear"], "format": "pack-quantized", "weights": _args("channel", True)}}}, _codes(torch.int8, weight_scale = 1), "int-quantized"),
])
def test_a_format_the_merge_cannot_decode_leaves_the_old_folder(tmp_path, quant, change, named):
    model, base = _base(tmp_path, change, quant)
    out = tmp_path / "out"
    out.mkdir()
    save_file({"old": torch.ones(2)}, out / "model.safetensors", metadata = {"format": "pt"})
    (out / "config.json").write_text("{}")
    before = _digest(out)
    with pytest.raises(RuntimeError, match = "Nothing was") as error:
        H.run_merge(model, base, str(out), save_dtype = torch.bfloat16)
    assert named in str(error.value)
    assert _digest(out) == before


@pytest.mark.parametrize("nested", [False, True])
def test_a_quantized_head_and_embedding_are_decoded_and_buffers_stay(tmp_path, nested):
    want = {}
    def change(tensors):
        for key in ("lm_head.weight", "model.embed_tokens.weight"):
            codes = torch.randint(-128, 128, tensors[key].shape, dtype = torch.int8)
            scale = torch.rand(len(codes), 1, dtype = torch.bfloat16)
            tensors.update({key: codes, key + "_scale": scale})
            want[key] = (codes.float() * scale.float()).to(torch.bfloat16)
        want["model.position_ids"] = tensors["model.position_ids"] = torch.arange(8)[None]
    quant = {"quant_method": "compressed-tensors", "quantization_config": INT8} if nested else INT8
    model, base = _base(tmp_path, change, quant)
    model.get_input_embeddings().weight.data.copy_(want["model.embed_tokens.weight"])
    model.get_output_embeddings().weight.data.copy_(want["lm_head.weight"])
    H.run_merge(model, base, str(tmp_path / "out"), save_dtype = torch.bfloat16)
    got = H.read_safetensors_dir(str(tmp_path / "out"))
    assert not [k for k in got if k.endswith("_scale")]
    for key, value in want.items(): assert torch.equal(got[key], value)


def test_a_stack_of_experts_in_codes_stops_and_known_layouts_pass():
    def header(**dtypes):
        shapes = {"I32": [4, 8, 16], "I8": [4, 8, 16], "U8": [4, 8, 16]}
        return [{k.replace("__", "."): {"dtype": d, "shape": shapes.get(d, [4, 8, 1])} for k, d in dtypes.items()}]
    stack = header(mlp__experts__gate_up_proj = "I8")
    with pytest.raises(RuntimeError, match = "mlp.experts.gate_up_proj"): S._refuse_codes_the_merge_keeps(stack, "m", fp8 = True)
    S._refuse_codes_the_merge_keeps(header(mlp__experts__gate_up_proj_blocks = "U8", mlp__experts__gate_up_proj_scales = "U8"), "m", mxfp4 = True)
    S._refuse_codes_the_merge_keeps(header(a__weight_packed = "I32", a__weight_scale = "BF16", a__weight_zero_point = "I8"), "m", packed = True)
    S._refuse_codes_the_merge_keeps(header(t__shard_0__weight = "F8_E4M3", t__weight_scale = "BF16", x__weight = "F8_E4M3", x__weight_scale_inv = "F8_E8M0"), "m", fp8 = True)
    S._refuse_codes_the_merge_keeps(header(a__qweight = "I32", a__qzeros = "I32", a__g_idx = "I32"), "m", gptq = True)
    S._refuse_codes_the_merge_keeps(header(position_ids = "I64", num_batches_tracked = "I64", a__weight = "BF16"), "m")
