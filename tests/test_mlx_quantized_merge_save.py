# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import importlib
import json
import shutil
import sys

import pytest


def _real_mlx_runtime():
    try:
        importlib.import_module("mlx_lm.tuner.lora")
    except Exception:
        return False
    origin = getattr(sys.modules.get("mlx.core"), "__file__", "") or ""
    return "mlx_simulation" not in origin


if not _real_mlx_runtime():
    pytest.skip("needs the real mlx runtime", allow_module_level=True)

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten as mlx_tree_flatten, tree_map as mlx_tree_map

from unsloth_zoo.mlx.utils import (
    _cast_merged_model_to_config_dtype,
    _get_model_config,
    _model_has_quantized_module,
    _quantize_merged_model_for_save,
)

DIMS = 256


class _Stack(nn.Module):
    def __init__(self, *modules):
        super().__init__()
        self.layers = list(modules)


def _linear():
    return nn.Linear(DIMS, DIMS, bias=False)


def _write_tiny_checkpoint(path, kind):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    text = dict(
        hidden_size=128, num_hidden_layers=2, intermediate_size=256, num_attention_heads=2, num_key_value_heads=2,
        head_dim=64, rms_norm_eps=1e-5, vocab_size=128, max_position_embeddings=128, tie_word_embeddings=False,
    )
    mx.random.seed(0)
    if kind == "vlm":
        glimmer = pytest.importorskip("mlx_vlm.models.muse_glimmer.muse_glimmer")
        config = {
            "model_type": "Muse_Glimmer", "image_token_id": 3, "video_token_id": 4,
            "out_hidden_size": 256, "projector_hidden_size": 64,
            "text_config": {**text, "bos_token_id": 1, "eos_token_id": 2},
            "vision_config": {"hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 1,
                              "num_hidden_layers": 1, "patch_size": 2, "use_ij_pos_encoding": True},
        }
        model = glimmer.Model(glimmer.ModelConfig.from_dict(config))
    else:
        from mlx_lm.models import llama

        config = {"model_type": "llama", **text}
        model = llama.Model(llama.ModelArgs(**config))
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    mx.save_safetensors(str(path / "model.safetensors"), dict(mlx_tree_flatten(model.parameters())), metadata={"format": "mlx"})
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "<|patch|>": 3, "<|video|>": 4, **{f"w{i}": i for i in range(5, 128)}}
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")), unk_token="<unk>", bos_token="<s>", eos_token="</s>",
    ).save_pretrained(path)


@pytest.mark.parametrize("lora", [False, True], ids=["base", "lora"])
@pytest.mark.parametrize("kind", ["vlm", "text"])
def test_a_selectively_quantized_model_reloads_from_its_merged_4bit_save(tmp_path, kind, lora):
    from mlx.utils import tree_unflatten
    from unsloth_zoo.mlx.loader import FastMLXModel
    from unsloth_zoo.mlx.utils import _effective_mlx_quantization_map, _fuse_mlx_module

    def state(model):
        grids = {name: (m.group_size, m.bits, m.mode) for name, m in model.named_modules() if isinstance(m, nn.QuantizedLinear)}
        out = model(mx.array([[5, 9, 17, 33]]))
        return grids, {**dict(mlx_tree_flatten(model.parameters())), "logits": getattr(out, "logits", out)}

    def mixed(path, module):
        return {"group_size": 32, "bits": 8} if path.endswith("layers.0.self_attn.q_proj") else "layers.0" in path or {}

    _write_tiny_checkpoint(tmp_path / "base", kind)
    model, tokenizer = FastMLXModel.from_pretrained(
        str(tmp_path / "base"), max_seq_length=64, patch_mode="unpatched", quant_predicate=mixed if kind == "text" else None)
    if lora:
        FastMLXModel.get_peft_model(model, r=4, lora_alpha=8, use_gradient_checkpointing=False)
        for name, module in model.named_modules():
            if "lora_b" in module:
                module.lora_b = mx.random.normal(module.lora_b.shape) * 0.1
    model.save_pretrained_merged(str(tmp_path / "merged"), tokenizer, save_method="merged_4bit")
    if lora:
        fused = [(n, _fuse_mlx_module(m, False, n)) for n, m in model.named_modules() if hasattr(m, "fuse")]
        assert fused
        model.update_modules(tree_unflatten(fused))
    grids, tensors = state(model)
    assert set(grids.values()) == ({(64, 4, "affine")} if kind == "vlm" else {(64, 4, "affine"), (32, 8, "affine")})
    assert not any("vision" in name or (kind == "text" and "layers.1" in name) for name in grids)
    assert "bits" not in model._config["quantization"], "an adapter saved now would claim a fully quantized base"

    config = json.loads((tmp_path / "merged" / "config.json").read_text(encoding="utf-8"))
    entries = {path: entry for path, entry in model._config["quantization"].items() if entry}
    assert config["quantization"] == {"group_size": 64, "bits": 4, "mode": "affine", **entries}
    assert config["quantization_config"] == config["quantization"]
    shutil.copytree(tmp_path / "merged", tmp_path / "gridless")
    config["quantization"] = config["quantization_config"] = model._config["quantization"]
    (tmp_path / "gridless" / "config.json").write_text(json.dumps(config), encoding="utf-8")
    for folder in ("merged", "gridless"):
        for flags in ({}, {"load_in_4bit": False}):
            reloaded, _ = FastMLXModel.from_pretrained(str(tmp_path / folder), max_seq_length=64, patch_mode="unpatched", **flags)
            found_grids, found = state(reloaded)
            assert found_grids == grids and found.keys() == tensors.keys()
            assert _effective_mlx_quantization_map(reloaded).keys() == grids.keys(), "what an adapter records of its base"
            for key, value in tensors.items():
                assert found[key].dtype == value.dtype and mx.array_equal(found[key], value), (folder, flags, key)
        with pytest.raises(ValueError, match="already quantized with"):
            FastMLXModel.from_pretrained(str(tmp_path / folder), max_seq_length=64, load_in_8bit=True)


@pytest.mark.parametrize("quantization", [
    {"group_size": 64, "bits": 4, "lm_head": {"group_size": 64, "bits": 8}},
    {"quant_method": "fp8", "modules_to_not_convert": ["lm_head"]},
    {"group_0": {"weights": {"num_bits": 4}}},
    {"proj": {"mode": "nf4_dense", "storage": "dense_dequantized", "bits": 4}},
    {"proj": {"bits": []}},
    {"lm_head": {}},
    {},
])
def test_other_quantization_metadata_gets_no_grid(quantization):
    from unsloth_zoo.mlx.loader import _mlx_vlm_config_override_data

    assert _mlx_vlm_config_override_data({"quantization": quantization}) is None


@pytest.mark.parametrize("mode", ["mxfp4", "nvfp4", "mxfp8"])
def test_selective_grid_uses_native_mode_defaults(tmp_path, mode):
    from unsloth_zoo.mlx.utils import _save_mlx_config

    layer = _linear().to_quantized(mode=mode)
    path = tmp_path / "config.json"
    _save_mlx_config({"quantization": {"proj": {"mode": mode}}}, path)
    grid = json.loads(path.read_text(encoding="utf-8"))["quantization"]
    assert (grid["group_size"], grid["bits"], grid["mode"]) == (layer.group_size, layer.bits, mode)


def test_unquantized_model_is_detected_as_unquantized():
    assert not _model_has_quantized_module(_Stack(_linear(), _linear()))


@pytest.mark.parametrize(
    "mode,group_size,bits",
    [
        ("affine", 64, 4),
        ("affine", 64, 8),
        ("affine", 32, 4),
        ("mxfp4", 32, 4),
    ],
)
def test_every_quantized_grid_is_detected(mode, group_size, bits):
    quantized = nn.QuantizedLinear.from_linear(
        _linear(), group_size=group_size, bits=bits, mode=mode)
    assert _model_has_quantized_module(_Stack(quantized, _linear()))


def test_quantized_embedding_is_detected():
    embedding = nn.QuantizedEmbedding.from_embedding(
        nn.Embedding(512, DIMS), group_size=64, bits=4)
    assert _model_has_quantized_module(_Stack(embedding))


def test_partially_quantized_model_counts_as_quantized():
    """The predicate skips embed_tokens / lm_head, so 4-bit loads are only partly quantized."""
    quantized = nn.QuantizedLinear.from_linear(
        _linear(), group_size=64, bits=4, mode="affine")
    model = _Stack(quantized, _linear(), nn.Embedding(512, DIMS))
    assert _model_has_quantized_module(model)


def test_switch_linear_experts_are_detected():
    switch_layers = pytest.importorskip("mlx_lm.models.switch_layers")
    experts = switch_layers.SwitchLinear(DIMS, DIMS, num_experts=2, bias=False)
    experts = experts.to_quantized(group_size=64, bits=4, mode="affine")
    assert _model_has_quantized_module(_Stack(experts))


def test_qqlinear_is_detected():
    """QQLinear holds uint32 weights only in eval mode, as save_merged_model sets it."""
    quantized = pytest.importorskip("mlx.nn.layers.quantized")
    qq_linear = getattr(quantized, "QQLinear", None)
    if qq_linear is None:
        pytest.skip("this mlx has no QQLinear")
    module = qq_linear.from_linear(
        nn.Linear(DIMS, DIMS, bias=False), group_size=16, bits=4, mode="nvfp4")
    module.eval()
    assert not type(module).__name__.startswith("Quantized")
    assert _model_has_quantized_module(_Stack(module))


def test_unpacked_bits_attributes_do_not_count_as_quantized():
    class _CarriesTheAttributes(nn.Module):
        def __init__(self):
            super().__init__()
            self.bits = 4
            self.group_size = 64
            self.linear = _linear()

    assert not _model_has_quantized_module(_Stack(_CarriesTheAttributes()))


def _tiny_llama(dtype, hidden_size=128, intermediate_size=256, vocab_size=512):
    llama = pytest.importorskip("mlx_lm.models.llama")
    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=hidden_size,
        num_hidden_layers=2,
        intermediate_size=intermediate_size,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=vocab_size,
    )
    model = llama.Model(args)
    model.update(mlx_tree_map(lambda v: v.astype(dtype), model.parameters()))
    return model


def _tiny_llama_config(hidden_size=128, intermediate_size=256, vocab_size=512,
                       **overrides):
    config = {
        "model_type": "llama",
        "hidden_size": hidden_size,
        "num_hidden_layers": 2,
        "intermediate_size": intermediate_size,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-5,
        "vocab_size": vocab_size,
        "torch_dtype": "float16",
    }
    config.update(overrides)
    return config


def test_quantize_for_save_emits_a_loadable_top_level_grid():
    """mlx-lm's loader indexes quantization["group_size"] unconditionally."""
    model = _tiny_llama(mx.float16)
    model._config = _tiny_llama_config(quantization={}, quantization_config={})

    _quantize_merged_model_for_save(model)
    quantization = _get_model_config(model)["quantization"]

    assert quantization["group_size"] == 64, quantization
    assert quantization["bits"] == 4, quantization
    assert quantization["mode"] == "affine", quantization
    assert not [k for k in quantization if k not in ("group_size", "bits", "mode")], (
        f"per-layer entries leaked into the saved grid: {quantization}"
    )


def test_quantize_for_save_does_not_inherit_a_stale_grid():
    model = _tiny_llama(mx.float16)
    model._config = _tiny_llama_config(
        quantization={"group_size": 32, "bits": 8, "mode": "affine"},
    )

    _quantize_merged_model_for_save(model)
    quantization = _get_model_config(model)["quantization"]

    assert quantization["group_size"] == 64, quantization
    assert quantization["bits"] == 4, quantization
    assert quantization["mode"] == "affine", quantization


def test_quantize_for_save_casts_to_the_config_dtype():
    model = _tiny_llama(mx.float32)
    model._config = _tiny_llama_config(torch_dtype="float16")

    _quantize_merged_model_for_save(model)

    scales = [
        (path, module.scales.dtype)
        for path, module in model.named_modules()
        if isinstance(module, nn.QuantizedLinear)
    ]
    assert scales, "nothing was quantized"
    assert all(dtype == mx.float16 for _, dtype in scales), scales
    assert model.model.embed_tokens.weight.dtype == mx.float16
    assert model.model.norm.weight.dtype == mx.float16


def test_quantize_for_save_leaves_dtype_alone_when_config_says_nothing():
    model = _tiny_llama(mx.float32)
    model._config = _tiny_llama_config()
    model._config.pop("torch_dtype")

    _quantize_merged_model_for_save(model)

    assert model.model.norm.weight.dtype == mx.float32


def _loader_cast(model, dtype="bfloat16"):
    from unsloth_zoo.mlx.loader import _convert_mlx_dtype
    _convert_mlx_dtype(model, getattr(mx, dtype))


def _merged_save_cast(model, dtype="bfloat16"):
    _cast_merged_model_to_config_dtype(model, {"torch_dtype": dtype})


@pytest.mark.parametrize("cast", [_loader_cast, _merged_save_cast])
def test_casts_keep_the_routes_of_a_router_with_a_large_common_bias(cast):
    from types import SimpleNamespace
    language = pytest.importorskip("mlx_vlm.models.glm4v_moe.language")

    mx.random.seed(0)
    gate = language.MoEGate(SimpleNamespace(
        num_experts_per_tok=8, norm_topk_prob=True, n_routed_experts=128, routed_scaling_factor=1.0,
        n_group=1, topk_group=1, hidden_size=DIMS, topk_method="noaux_tc"))
    gate.weight = (mx.random.normal(gate.weight.shape) * 0.05).astype(mx.bfloat16)
    gate.e_score_correction_bias = 27.0 + 0.4 * mx.random.uniform(shape=(128,))
    model = _Stack(gate, _linear())
    x = mx.random.normal((64, DIMS)).astype(mx.bfloat16)
    routes, scores = gate(x)
    mx.eval(routes, scores)

    cast(model)
    assert model.layers[1].weight.dtype == mx.bfloat16
    after, after_scores = gate(x)
    assert mx.array_equal(mx.sort(after, axis=-1), mx.sort(routes, axis=-1))
    assert after_scores.dtype == scores.dtype


@pytest.mark.parametrize("cast", [_loader_cast, _merged_save_cast])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("stored", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("own_predicate", [False, True])
def test_casts_give_every_router_bias_float32(cast, dtype, stored, own_predicate):
    """Also one stored in 16 bits: its gradient is 0 and Adam's epsilon is 0 in float16, so full finetuning made it NaN."""
    names = {"e_score_correction_bias", "e_score_correction_bias_1", "expert_bias", "router_bias", "router_biases",
             "balancing_biases", "bias", "bias_vl"}
    model = nn.Module()
    model.mlp, model.proj = nn.Module(), nn.Linear(4, 4)
    model.mlp.gate = nn.Module()
    for name in names | {"weight", "scales", "biases", "A_log"}:
        model.mlp.gate[name] = mx.zeros(4, getattr(mx, stored))
    if own_predicate:
        model.cast_predicate = lambda name: "A_log" not in name and "score_correction_bias" not in name

    cast(model, dtype)
    kept = {"A_log"} if own_predicate else set()
    assert {name: value.dtype for name, value in model.mlp.gate.items()} == {
        **dict.fromkeys(names, mx.float32),
        **dict.fromkeys({"weight", "scales", "biases", "A_log"} - kept, getattr(mx, dtype)),
        **dict.fromkeys(kept, getattr(mx, stored)),
    }
    assert model.proj.weight.dtype == model.proj.bias.dtype == getattr(mx, dtype)


def test_quantize_for_save_does_not_claim_a_grid_it_could_not_apply():
    """quantize_model writes the grid even when no module could be converted."""
    dims = dict(hidden_size=48, intermediate_size=96, vocab_size=100)
    model = _tiny_llama(mx.float16, **dims)
    model._config = _tiny_llama_config(**dims)

    _quantize_merged_model_for_save(model)

    assert not _model_has_quantized_module(model), "fixture is quantizable"
    assert "quantization" not in _get_model_config(model)
    assert "quantization_config" not in _get_model_config(model)


class _StubTokenizer:
    def save_pretrained(self, path):
        pass


def test_merged_4bit_save_hands_the_live_model_back_unchanged(tmp_path):
    from unsloth_zoo.mlx.utils import save_merged_model

    model = _tiny_llama(mx.float32)
    model._config = _tiny_llama_config()
    tokens = mx.array([[1, 2, 3]])
    before = model(tokens)
    mx.eval(before)

    save_merged_model(model, _StubTokenizer(), tmp_path / "merged",
                      quantize_unquantized=True)

    assert not _model_has_quantized_module(model)
    assert model.model.norm.weight.dtype == mx.float32
    assert "quantization" not in _get_model_config(model)
    after = model(tokens)
    mx.eval(after)
    assert mx.array_equal(before, after)


def test_merged_4bit_save_still_writes_a_quantized_checkpoint(tmp_path):
    from unsloth_zoo.mlx.utils import save_merged_model

    model = _tiny_llama(mx.float32)
    model._config = _tiny_llama_config()

    save_merged_model(model, _StubTokenizer(), tmp_path / "merged",
                      quantize_unquantized=True)

    config = json.loads((tmp_path / "merged" / "config.json").read_text())
    assert config["quantization"]["bits"] == 4
    assert config["quantization"]["group_size"] == 64


def test_merged_4bit_save_removes_a_config_it_had_to_invent(tmp_path):
    """The quantize step always assigns _config, so restore must remove an invented one."""
    from unsloth_zoo.mlx.utils import save_merged_model

    model = _tiny_llama(mx.float16)
    assert not hasattr(model, "_config")

    save_merged_model(model, _StubTokenizer(), tmp_path / "merged",
                      quantize_unquantized=True)

    assert not hasattr(model, "_config")


def test_a_failed_merged_4bit_save_still_returns_the_model(tmp_path, monkeypatch):
    """Restore must cover quantize: an OOM there fails after modules are replaced."""
    import mlx_lm.utils

    from unsloth_zoo.mlx.utils import save_merged_model

    model = _tiny_llama(mx.float32)
    model._config = _tiny_llama_config()

    def _explode(*args, **kwargs):
        import mlx.nn as _nn
        _nn.quantize(args[0], group_size=64, bits=4)
        raise RuntimeError("simulated failure after the modules were replaced")

    monkeypatch.setattr(mlx_lm.utils, "quantize_model", _explode)

    with pytest.raises(RuntimeError):
        save_merged_model(model, _StubTokenizer(), tmp_path / "merged",
                          quantize_unquantized=True)

    assert not _model_has_quantized_module(model)
    assert model.model.norm.weight.dtype == mx.float32


def test_unquantized_vlm_merge_does_not_claim_to_be_quantized(tmp_path):
    pytest.importorskip("mlx_vlm")

    from unsloth_zoo.mlx.utils import save_merged_model

    model = _tiny_llama(mx.float16)
    model._config = _tiny_llama_config(
        vision_config={"hidden_size": 32},
        quantization={"group_size": 64, "bits": 4, "mode": "affine"},
        quantization_config={"group_size": 64, "bits": 4, "mode": "affine"},
    )

    save_merged_model(model, _StubTokenizer(), tmp_path / "merged",
                      quantize_unquantized=True)

    config = json.loads((tmp_path / "merged" / "config.json").read_text())
    assert "quantization" not in config, config
    assert "quantization_config" not in config, config


def test_vlm_merge_strips_a_grid_that_lives_on_model_config(tmp_path):
    """_get_model_config falls back to model.config and model.args, so sanitizing _config is not enough."""
    pytest.importorskip("mlx_vlm")

    from unsloth_zoo.mlx.utils import save_merged_model

    model = _tiny_llama(mx.float16)
    assert not hasattr(model, "_config")
    model.config = _tiny_llama_config(
        vision_config={"hidden_size": 32},
        quantization={"group_size": 64, "bits": 4, "mode": "affine"},
        quantization_config={"group_size": 64, "bits": 4, "mode": "affine"},
    )

    save_merged_model(model, _StubTokenizer(), tmp_path / "merged",
                      quantize_unquantized=True)

    config = json.loads((tmp_path / "merged" / "config.json").read_text())
    assert "quantization" not in config, config
    assert "quantization_config" not in config, config


@pytest.mark.parametrize("how", [dict(dequantize=True), dict(dequantize=False)])
def test_a_merged_save_gives_a_trained_model_back(tmp_path, how):
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers

    from unsloth_zoo.mlx.utils import save_merged_model

    model = _tiny_llama(mx.float32)
    model._config = _tiny_llama_config()
    nn.quantize(model, group_size=64, bits=4)
    linear_to_lora_layers(model, 2, {"rank": 4, "scale": 1.0, "dropout": 0.0})
    for name, module in model.named_modules():
        if hasattr(module, "lora_b"):
            module.lora_b = mx.ones_like(module.lora_b) * 0.01
    held_in_a_list = nn.QuantizedLinear.from_linear(nn.Linear(64, 64), 64, 4)
    model.extra = [held_in_a_list]
    held_in_a_dict = nn.QuantizedLinear.from_linear(nn.Linear(64, 64), 64, 4)
    model.named = {"proj": held_in_a_dict}
    before = dict(tree_flatten(model.parameters()))
    kinds = [type(module) for _, module in model.named_modules()]
    assert any("lora" in name for name in before)

    contents = []
    for folder in ("first", "second"):
        save_merged_model(model, _StubTokenizer(), tmp_path / folder, **how)
        contents.append({name: value for file in sorted((tmp_path / folder).glob("*.safetensors"))
                         for name, value in mx.load(str(file)).items()})
    assert model.extra[0] is held_in_a_list and model.named["proj"] is held_in_a_dict
    assert [type(module) for _, module in model.named_modules()] == kinds
    after = dict(tree_flatten(model.parameters()))
    assert after.keys() == before.keys() and all(mx.array_equal(after[name], before[name]) for name in before)
    first, second = contents
    assert not any("lora" in name for name in first)
    assert first.keys() == second.keys() and all(mx.array_equal(first[name], second[name]) for name in first)


def test_a_merged_save_holds_a_few_tensors_at_a_time(tmp_path, monkeypatch):
    from mlx.utils import tree_flatten

    from unsloth_zoo.mlx import utils

    model = _tiny_llama(mx.float32)
    model._config = _tiny_llama_config()
    model.scalar = mx.array(3.0)
    largest = max(value.nbytes for _, value in tree_flatten(model.parameters()))
    monkeypatch.setattr(utils, "_SAVED_AT_ONCE", largest)
    evaluated, real = [], mx.eval
    monkeypatch.setattr(mx, "eval", lambda *args: (evaluated.append(sum(v.nbytes for _, v in tree_flatten(args))), real(*args))[1])
    utils._write_merged_model(model, _StubTokenizer(), tmp_path / "merged", False, False)
    monkeypatch.undo()
    assert len(evaluated) > 2 and max(evaluated) < 2 * largest
    assert not any(value.size for _, value in tree_flatten(model.parameters()))


def test_merged_files_are_what_mlx_writes(tmp_path):
    import mlx_lm.utils

    from unsloth_zoo.mlx.utils import _save_model_files

    model = _tiny_llama(mx.float16)
    nn.quantize(model.model.layers[0], group_size=64, bits=4)
    model.set_dtype(mx.bfloat16, lambda dtype: dtype == mx.float16)
    model.scalar, model.none, model.turned = mx.array(3.0), mx.zeros((0, 4)), mx.arange(12).reshape(3, 4).T
    model.angles = mx.array([1 + 2j, 3 - 4j])
    for folder in ("mlx", "ours"):
        (tmp_path / folder).mkdir()
    mlx_lm.utils.save_model(tmp_path / "mlx", model)
    _save_model_files(tmp_path / "ours", model)
    want, got = (mx.load(str(tmp_path / folder / "model.safetensors"), return_metadata=True) for folder in ("mlx", "ours"))
    assert want[1] == got[1] and want[0].keys() == got[0].keys()
    for name, value in want[0].items():
        assert value.dtype == got[0][name].dtype and value.shape == got[0][name].shape
        assert mx.array_equal(value, got[0][name]).item(), name
    assert (tmp_path / "mlx/model.safetensors.index.json").read_text() == (tmp_path / "ours/model.safetensors.index.json").read_text()


def test_a_large_quantized_table_is_written_by_rows(tmp_path, monkeypatch):
    from unsloth_zoo.mlx import utils

    model = _tiny_llama(mx.bfloat16)
    model._config = _tiny_llama_config()
    nn.quantize(model, group_size=64, bits=4)
    table = model.model.embed_tokens
    want = mx.dequantize(table.weight, table.scales, table.biases, 64, 4)
    monkeypatch.setattr(utils, "_SAVED_AT_ONCE", want.nbytes // 5)
    largest, real = [], mx.eval

    def evaluated(*args):
        largest.extend(value.nbytes for _, value in mlx_tree_flatten(args))
        return real(*args)

    monkeypatch.setattr(mx, "eval", evaluated)
    utils.save_merged_model(model, _StubTokenizer(), tmp_path / "merged", dequantize=True)
    monkeypatch.undo()
    assert max(largest) < want.nbytes
    saved = mx.load(str(tmp_path / "merged" / "model.safetensors"))["model.embed_tokens.weight"]
    assert saved.dtype == want.dtype and mx.array_equal(saved, want)


def test_a_renamed_tensor_is_copied_and_not_loaded(tmp_path, monkeypatch):
    from unsloth_zoo.mlx import utils

    table, moved = mx.random.normal((64, 32)).astype(mx.bfloat16), mx.random.normal((2, 3, 4, 5, 6))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), {"language_model.model.embed.weight": table, "vision_tower.patch.weight": moved})
    (tmp_path / "config.json").write_text("{}")

    def sanitize(weights):
        return {name.replace("model.language_model.", "language_model.model.").replace("model.visual.", "vision_tower."):
                value.transpose(0, 2, 3, 4, 1) if value.ndim == 5 else value for name, value in weights.items()}

    monkeypatch.setattr(utils, "_build_mlx_vlm_sanitize_pipelines", lambda *args, **kwargs: [[("model", sanitize)]])
    monkeypatch.setattr(utils, "_apply_mlx_vlm_sanitizers", lambda pipeline, weights: sanitize(weights))
    copied, real = [], utils._copied_tensors
    monkeypatch.setattr(utils, "_copied_tensors", lambda path, names: (copied.extend(names), real(path, names))[1])
    utils._prepare_mlx_gguf_export_directory(tmp_path, norm_offsets={})
    assert copied == ["language_model.model.embed.weight"]
    saved = mx.load(str(tmp_path / "model.safetensors"))
    assert saved.keys() == {"model.language_model.embed.weight", "model.visual.patch.weight"}
    assert mx.array_equal(saved["model.language_model.embed.weight"], table)
    assert mx.array_equal(saved["model.visual.patch.weight"], moved.transpose(0, 4, 1, 2, 3))


def test_the_gguf_renames_hold_one_tensor_at_a_time_and_a_few_rows_of_a_large_table(tmp_path, monkeypatch):
    from unsloth_zoo.mlx import utils

    names = [f"language_model.model.layers.{i}.weight" for i in range(8)] + ["language_model.model.embed.weight"]
    want = {name: mx.random.normal((8192 if "embed" in name else 512, 512), key=mx.random.key(i)).astype(mx.bfloat16)
            for i, name in enumerate(names)}
    mx.save_safetensors(str(tmp_path / "model.safetensors"), want)
    (tmp_path / "config.json").write_text("{}")
    layer, table = want[names[0]].nbytes, want[names[-1]].nbytes

    def sanitize(weights):
        return {name.replace("model.language_model.", "language_model.model."): value for name, value in weights.items()}

    monkeypatch.setattr(utils, "_SAVED_AT_ONCE", table // 2)
    monkeypatch.setattr(utils, "_build_mlx_vlm_sanitize_pipelines", lambda *args, **kwargs: [[("model", sanitize)]])

    def apply(pipeline, weights):
        mx.synchronize()  # Metal frees the previous tensor only once its command buffer has completed
        return {name: mx.array(value) for name, value in sanitize(weights).items()}

    monkeypatch.setattr(utils, "_apply_mlx_vlm_sanitizers", apply)
    mx.synchronize()
    mx.clear_cache()
    before = mx.get_active_memory()
    mx.reset_peak_memory()
    utils._prepare_mlx_gguf_export_directory(tmp_path, norm_offsets={})
    assert mx.get_peak_memory() - before < 4 * layer
    saved = mx.load(str(tmp_path / "model.safetensors"))
    assert all(mx.array_equal(saved[name.replace("language_model.model.", "model.language_model.")], value) for name, value in want.items())
    assert len(saved) == len(want)


def test_a_merged_save_writes_a_tensor_over_2_gb(tmp_path):
    """Its bytes do not fit the int32 of one dimension: gemma-3-27b's embedding in 16-bit is 2.8 GB."""
    from unsloth_zoo.mlx.utils import _save_model_files

    model, shape = nn.Module(), (2**15, 2**15 + 8)
    model.weight = mx.broadcast_to(mx.array(7, mx.uint16), shape)
    _save_model_files(tmp_path, model)
    file = tmp_path / "model.safetensors"
    with open(file, "rb") as stream:
        header = int.from_bytes(stream.read(8), "little")
        assert json.loads(stream.read(header))["weight"]["shape"] == list(shape)
        stream.seek(-4, 2)
        assert stream.read() == b"\7\0\7\0"
    assert file.stat().st_size == 8 + header + 2 * shape[0] * shape[1]
    file.unlink()
