# SPDX-License-Identifier: AGPL-3.0-only
"""Load residency: finished loads own their weights; offloaded PLE rows and experts stay bit-exact."""

import concurrent.futures
import contextlib
import copy
import gc
import inspect
import itertools
import json
import os
import re
import sys
import threading
import time
import warnings
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from mlx_simulation import mlx_is_simulated

if mlx_is_simulated():
    pytest.skip("Requires native MLX", allow_module_level = True)
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason = "Requires Metal")

import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from unsloth_zoo.mlx import inference as zoo_inference
from unsloth_zoo.mlx import offload as zoo_offload
from unsloth_zoo.mlx.loader import (
    FastMLXModel, _MLXQuantizationSpec, _apply_mlx_quantization, _apply_offload, _auto_offload,
    _convert_mlx_dtype, _eval_in_chunks, _finish_load, _load_mlx_vlm_with_extra_weight_filter, _mlx_save_pretrained_merged, _settle_offload,
)
from unsloth_zoo.mlx.offload import (
    DiskEmbedding, OffloadSwitchGLU, context_bytes, offload_experts, offload_footprint, offload_inventory,
    offload_ple, offload_setting, offloadable, plan_offload,
)

_SIDES = (2048, 1024, 512)
_BYTES = sum(side * side * 4 for side in _SIDES)
_SMALLEST_LAYER = min(side * side * 4 for side in _SIDES)


@pytest.fixture(autouse = True)
def _real_mlx_still_installed():
    # A sibling file's torch shim would make these measure nothing.
    if sys.modules.get("mlx.core") is not mx or mx.default_device() != mx.gpu:
        pytest.skip("another test replaced mlx.core with the simulation shim")


def _lazy_model(tmp_path):
    path = str(tmp_path / "weights.safetensors")
    mx.save_safetensors(path, {
        str(i): mx.random.normal((side, side)).astype(mx.float32)
        for i, side in enumerate(_SIDES)
    })
    mx.clear_cache()
    mapped = mx.load(path)
    model = nn.Sequential(*(nn.Linear(side, side, bias = False) for side in _SIDES))
    for i, layer in enumerate(model.layers):
        layer.update({"weight": mapped[str(i)]})
    return model


def test_runtime_quantization_reads_each_weight_before_its_kernel(tmp_path, monkeypatch):
    """Each weight is read before its quantize kernel runs, or the GPU command buffer waits on disk; by then reading each source must allocate nothing."""
    quantize, evaluate = mx.quantize, mx.eval
    pending, reads = {}, []

    def recording_quantize(weight, *args, **kwargs):
        quantized = quantize(weight, *args, **kwargs)
        pending[id(quantized[0])] = (quantized[0], weight)  # held, so the id is never reused
        return quantized

    def checking_eval(*arrays):
        for _, array in tree_flatten(list(arrays)):
            _, source = pending.pop(id(array), (None, None))
            if source is not None:
                before = mx.get_active_memory()
                evaluate(source)
                reads.append(mx.get_active_memory() - before)
        return evaluate(*arrays)

    model = _lazy_model(tmp_path)
    monkeypatch.setattr(mx, "quantize", recording_quantize)
    monkeypatch.setattr(mx, "eval", checking_eval)
    spec = _MLXQuantizationSpec(enabled = True, bits = 4, group_size = 64)
    model, _ = _apply_mlx_quantization(model, {}, spec, is_vlm = False)
    mx.eval(model.parameters())  # as the load branches do after quantizing
    assert len(reads) == len(_SIDES) and not any(reads), reads


def test_finish_load_returns_resident_weights(tmp_path):
    model = _lazy_model(tmp_path)
    before = mx.get_active_memory()
    returned, tokenizer = _finish_load(model, "tokenizer")
    assert (returned, tokenizer) == (model, "tokenizer")
    assert mx.get_active_memory() - before >= _BYTES


def test_tables_mlx_vlm_reads_from_disk_stay_there(tmp_path):  # as it exposes DeepSeek V4.1's Engram
    model, before = _lazy_model(tmp_path), mx.get_active_memory()
    for layer in model.layers[:2]:  # V4.1 has two
        layer.__class__ = type("OffloadedEngramEmbedding", (nn.Linear,), {})
    _finish_load(_convert_mlx_dtype(model, mx.bfloat16) or model, None)
    assert 0 < mx.get_active_memory() - before < _SIDES[1] ** 2 * 2


def test_glm5_next_fused_layers_take_their_checkpoint_bits(monkeypatch):
    glm = pytest.importorskip("mlx_vlm.models.glm5_next.glm5_next")
    from mlx_vlm.utils import _quantization_for_module_path

    monkeypatch.delattr(glm.Model, "quantization_path_aliases", raising = False)
    fused = {"mlp.shared_experts.gate_up_proj": "mlp.shared_experts.gate_proj", "self_attn.qkv_proj": "self_attn.q_proj",
             "self_attn.fbg_a_proj": "self_attn.f_a_proj", "self_attn.qkv_a_proj": "self_attn.q_a_proj"}
    # Bits of their own, as GLM-5.3-Flash-4bit's 6-bit shared experts beside its 4-bit default.
    bits = [{"group_size": 64, "bits": 5 + i} for i in range(len(fused))]
    quantization = {f"model.layers.3.{source}": b for source, b in zip(fused.values(), bits)}
    model = glm.Model.__new__(glm.Model)
    load = lambda *_, **__: [_quantization_for_module_path(quantization, f"language_model.model.layers.3.{p}", model) for p in fused]
    assert _load_mlx_vlm_with_extra_weight_filter("glm", "glm5_next", load, {}) == bits


@pytest.mark.parametrize("layout", ["oQ2e", "oQ4e-ngram"])
def test_a_deepseek_v41_oq_quant_loads_as_its_model(tmp_path, layout):
    v41 = pytest.importorskip("mlx_vlm.models.deepseek_v41.deepseek_v41")
    from mlx_vlm.models.deepseek_v41.config import ModelConfig
    from mlx_vlm.utils import load_model
    from unsloth_zoo.mlx.loader import (
        _ensure_deepseek_v41_omlx_layout, _ensure_native_vlm_weight_names, _ensure_omlx_layout, _global_quant_params,
        _mlx_vlm_config_override_data,
    )

    assert _ensure_deepseek_v41_omlx_layout is _ensure_omlx_layout  # as Unsloth Studio releases install it

    text = dict(vocab_size = 512, hidden_size = 256, moe_intermediate_size = 128, num_hidden_layers = 4, num_attention_heads = 4,
                head_dim = 64, qk_rope_head_dim = 32, q_lora_rank = 128, o_lora_rank = 64, o_groups = 2, n_routed_experts = 8,
                num_experts_per_tok = 2, sliding_window = 16, compress_ratios = [0, 2, 1, 1], kv_source_layer_ids = [1, 2],
                index_source_layer_ids = [1, 2, 3], index_n_heads = 2, index_head_dim = 64, candidate_source_layer_id = 2,
                engram_layer_ids = [1], engram_num_embeddings = [1024], engram_n_heads = 2, engram_head_dim = 64)
    config = {"model_type": "deepseek_v41", "text_config": text, "vision_config": {"num_hidden_layers": 1, "hidden_size": 64}}
    model = v41.Model(ModelConfig.from_dict(json.loads(json.dumps(config))))
    mx.random.seed(0)
    model.update(tree_map(lambda value: mx.random.normal(value.shape) * 0.05, model.parameters()))
    mxfp = layout == "oQ4e-ngram"
    mxfp8 = {"group_size": 32, "bits": 8, "mode": "mxfp8"}
    source_fp8 = lambda path: ".compressor." not in path and not path.endswith(("indexer.wk", "weights_proj"))

    def quantized_as(path, module):
        if not hasattr(module, "to_quantized") or path.startswith(("vision", "aligner")) or path.endswith(
            ("head", "embed_tokens", "ffn.gate", "engram.embed", "wo_a")
        ):
            return False
        if ".switch_mlp." in path:
            return {"group_size": 32, "bits": 4, "mode": "mxfp4"} if mxfp else {"group_size": 64, "bits": 3 if ".layers.3." in path else 2, "mode": "affine"}
        if path.endswith("engram.wkv"):
            return mxfp8
        if mxfp:
            return mxfp8 if source_fp8(path) else False
        return {"group_size": 64, "bits": 8, "mode": "affine"}

    specs = {}
    nn.quantize(model, class_predicate = lambda path, module: specs.setdefault(path, quantized_as(path, module)))
    params = dict(tree_flatten(model.parameters()))
    names = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}

    def omlx(key):
        key = key.replace("language_model.embed_tokens.", "language_model.embed.").replace(".switch_mlp.", ".experts.")
        key = re.sub(r"(\.experts|\.shared_experts)\.(\w+_proj)\.", lambda match: f"{match[1]}.{names[match[2]]}.", key)
        return re.sub(r"^(vision\.blocks\.\d+)\.mlp\.", r"\1.ffn.", key)

    floats = lambda key, value: value.astype(mx.bfloat16) if value.dtype == mx.float32 and "hc_" not in key and "gate.bias" not in key else value
    stored = {omlx(key): floats(key, value.reshape(-1, value.shape[-1]) if key.endswith("wo_a.weight") else value) for key, value in params.items()}
    table = "language_model.layers.1.engram.embed."
    packed = dict(zip(("weight", "scales", "biases"), mx.quantize(stored[table + "weight"], 32, 8 if mxfp else 4, mode = "mxfp8" if mxfp else "affine")))
    stored.update({table + name: value.view(mx.uint8) if mxfp and name == "weight" else value for name, value in packed.items()})
    stored["language_model.mtp.0.ffn.experts.w1.weight"] = mx.zeros((8, 128, 64), mx.uint32)  # DSpark stage
    mx.save_safetensors(str(tmp_path / "model.safetensors"), stored)
    quantized = {
        omlx(f"{path}.weight").removesuffix(".weight"):
            {**spec, "quantize_input": source_fp8(path)} if spec["mode"] == "affine" else {"bits": spec["bits"], "mode": spec["mode"]}
        for path, spec in specs.items() if spec
    }
    quantized["language_model.mtp.0.ffn.experts.w1"] = {"bits": 4, "mode": "mxfp4"}
    config = _mlx_vlm_config_override_data({**config, "omlx_deepseek_v41": {"version": 1, "quantized_modules": quantized}})
    experts = {"group_size": 32, "bits": 4, "mode": "mxfp4"} if mxfp else {"group_size": 64, "bits": 2, "mode": "affine"}
    assert _global_quant_params(config["quantization"]) == experts
    (tmp_path / "config.json").write_text(json.dumps(config))
    _ensure_omlx_layout("deepseek_v41")
    _ensure_native_vlm_weight_names("deepseek_v41")
    loaded = dict(tree_flatten(load_model(tmp_path).parameters()))
    assert loaded.keys() == params.keys() | {table + name for name in packed}
    for key, value in loaded.items():  # values too: w1 and w3 share a shape
        want = packed[key.removeprefix(table)] if key.startswith(table) else floats(key, params[key])
        want = want.astype(mx.float32) if key.endswith(("ffn.gate.weight", "head.weight")) else want
        assert value.dtype == want.dtype and mx.array_equal(value, want), key


def test_a_glm5_next_oq_quant_loads_as_its_model(tmp_path, monkeypatch):
    glm = pytest.importorskip("mlx_vlm.models.glm5_next.glm5_next")
    from mlx_vlm.models.glm5_next.config import ModelConfig
    from mlx_vlm.utils import load_model
    from unsloth_zoo.mlx.loader import _ensure_omlx_layout

    monkeypatch.setattr(glm.Model, "sanitize", glm.Model.sanitize)
    monkeypatch.delattr(glm.Model, "quantization_path_aliases", raising = False)
    linear = {"num_heads": 2, "head_dim": 64, "gate_lower_bound": -5.0, "short_conv_kernel_size": 4, "kda_layers": [0, 1, 2], "full_attn_layers": [3]}
    text = dict(model_type = "glm5_next_text", vocab_size = 512, hidden_size = 256, num_hidden_layers = 4, intermediate_size = 256,
                moe_intermediate_size = 128, n_routed_experts = 4, num_experts_per_tok = 2, n_shared_experts = 1, first_k_dense_replace = 2,
                num_attention_heads = 2, num_key_value_heads = 2, q_lora_rank = 128, kv_lora_rank = 128, qk_head_dim = 64,
                qk_nope_head_dim = 64, qk_rope_head_dim = 0, v_head_dim = 64, index_n_heads = 2, index_head_dim = 64, index_topk = 8,
                index_kpool = 4, hc_mult = 4, linear_attn_config = linear, layer_types = ["linear_attention"] * 3 + ["deepseek_sparse_attention"],
                mlp_layer_types = ["dense", "dense", "sparse", "sparse"], tie_word_embeddings = False)
    vision = dict(model_type = "glm5_next_vision", depth = 1, hidden_size = 64, intermediate_size = 128, num_heads = 1, out_hidden_size = 256)
    config = {"model_type": "glm5_next", "text_config": text, "vision_config": vision, "tie_word_embeddings": False}
    model = glm.Model(ModelConfig.from_dict(json.loads(json.dumps(config))))
    mx.random.seed(0)
    model.update(tree_map(lambda value: mx.random.normal(value.shape) * 0.05, model.parameters()))
    eight, experts = {"group_size": 64, "bits": 8, "mode": "affine"}, {"group_size": 64, "bits": 3, "mode": "affine"}
    quantize = lambda path, module: (hasattr(module, "to_quantized") and model.quant_predicate(path, module) and not path.startswith("vision")
                                     and not path.endswith("mlp.gate") and (experts if ".switch_mlp." in path else eight))
    nn.quantize(model, class_predicate = quantize)
    params = dict(tree_flatten(model.parameters()))

    # The layout omlx writes: the source's unfused projections, its forget gate module and fused convolution, `vision_model`.
    head, rank = 64, 128
    unfused = {"qkv_proj": [("q_proj", 128), ("k_proj", 128), ("v_proj", 128)], "gate_up_proj": [("gate_proj", None), ("up_proj", None)],
               "fbg_a_proj": [("forget_gate.f_a_proj", head), ("b_proj", 2), ("g_a_proj", head)],
               "qkv_a_proj": [("q_a_proj", rank), ("kv_a_proj_with_mqa", rank)]}
    stored, modules = {}, {}
    for key, value in params.items():
        key = key.replace("vision_tower.", "vision_model.")
        parent, _, leaf = key.rpartition(".")
        module, _, fused = parent.rpartition(".")
        if fused in unfused:
            parts = unfused[fused]
            sizes = [size or value.shape[0] // len(parts) for _, size in parts]
            for (name, _), piece in zip(parts, mx.split(value, list(np.cumsum(sizes)[:-1]), axis = 0)):
                stored[f"{module}.{name}.{leaf}"] = piece
                modules[f"{module}.{name}"] = eight
            continue
        key = re.sub(r"\.self_attn\.(f_b_proj|A_log|dt_bias)", r".self_attn.forget_gate.\1", key)
        stored[key.replace(".qkv_conv.conv.", ".conv1d.")] = value
        if leaf == "scales" and ".switch_mlp." not in key:
            modules[key.removesuffix(".scales").replace(".qkv_conv.conv", ".conv1d")] = eight
    stored["language_model.mtp.0.eh_proj.weight"] = mx.zeros((256, 512))
    modules["language_model.mtp.0.block.mlp.switch_mlp.down_proj"] = {"group_size": 64, "bits": 4, "mode": "affine"}
    mx.save_safetensors(str(tmp_path / "model.safetensors"), stored)
    (tmp_path / "config.json").write_text(json.dumps({**config, "quantization": {**experts, **modules}}))
    _ensure_omlx_layout("glm5_next")
    loaded = dict(tree_flatten(load_model(tmp_path).parameters()))
    assert loaded.keys() == params.keys()
    for key, value in loaded.items():
        assert value.dtype == params[key].dtype and mx.array_equal(value, params[key]), key


@pytest.mark.parametrize("model_type", ["inkling2", "inkling2_loop"])
def test_an_inkling2_oq_quant_loads_as_mlx_vlms_own_layout(tmp_path, monkeypatch, model_type):
    ink = pytest.importorskip("mlx_vlm.models.inkling2.inkling2")
    import mlx_vlm.utils as vlm_utils
    from mlx_vlm.models.inkling2.config import ModelConfig
    from unsloth_zoo.mlx.loader import _ensure_omlx_layout, _ensure_vlm_checkpoint_quantization

    monkeypatch.setattr(ink.Model, "sanitize", ink.Model.sanitize)
    for name in ("load_model_weights", "replace_scaled_quantized_linears"):
        monkeypatch.setattr(vlm_utils, name, getattr(vlm_utils, name))
    loop = {"loop_config": {"core_start": 2, "core_end": 4, "num_passes": 2, "gate_rank": 8, "is_varloop": False}} if model_type == "inkling2_loop" else {}
    text = dict(model_type = f"{model_type}_text", vocab_size = 256, hidden_size = 128, num_hidden_layers = 6, num_attention_heads = 4,
                num_key_value_heads = 2, head_dim = 32, swa_num_attention_heads = 4, swa_num_key_value_heads = 2, swa_head_dim = 32,
                sliding_window_size = 8, local_layer_ids = [0, 1, 3, 4], d_rel = 4, rel_extent = 8, sconv_kernel_size = 4,
                intermediate_size = 64, n_routed_experts = 4, num_experts_per_tok = 2, n_layers_per_attn_res_block = 2, **loop)
    vision = dict(hidden_size = 64, num_hidden_layers = 1, num_attention_heads = 2, projection_hidden_dim = 64, text_hidden_size = 128)
    config = {"model_type": model_type, "text_config": text, "vision_config": vision}
    model = ink.Model(ModelConfig.from_dict(json.loads(json.dumps(config))))
    if loop and "message_queries" not in model.language_model.model:
        pytest.skip(reason = "Inkling 2 Loop needs mlx-vlm >= 0.8.1 (unsloth-zoo#2723)")
    mx.random.seed(0)
    model.update(tree_map(lambda value: mx.random.normal(value.shape) * 0.05, model.parameters()))
    eight, nvfp4 = {"group_size": 64, "bits": 8, "mode": "affine"}, {"group_size": 16, "bits": 4, "mode": "nvfp4"}
    nn.quantize(model, class_predicate = lambda path, module: hasattr(module, "to_quantized") and not path.startswith("vision") and (
        (nvfp4 if ".layers.1." in path else {"group_size": 64, "bits": 4, "mode": "affine"}) if ".switch_mlp." in path
        else eight if ".self_attn." in path or path.endswith(("embed_tokens", "lm_head")) else False))
    params = dict(tree_flatten(model.parameters()))
    experts = "language_model.model.layers.1.mlp.switch_mlp."
    for projection, scale in (("gate_proj", 0.5), ("up_proj", 0.5), ("down_proj", 2.0)):  # gate and up share w13's outer scale
        params[f"{experts}{projection}.weight_scale_2"] = mx.array([scale, 1.0, 4.0, 0.25])

    # The layout omlx writes (the forward map of its patches/inkling2/loader.py), from mlx-vlm's names.
    stored, hidden = {}, 128
    get = lambda key: params.pop(key)
    leaves = lambda prefix: [leaf for leaf in ("weight", "scales", "biases") if f"{prefix}.{leaf}" in params]
    for i in range(6):
        src, dst = f"language_model.model.layers.{i}.", f"model.layers.{i}."
        attn = src + "self_attn."
        stack = lambda target, parts: stored.update(
            {f"{dst}attn.{target}.{leaf}": mx.concatenate([get(f"{attn}{part}.{leaf}") for part in parts]) for leaf in leaves(attn + parts[0])})
        if i in text["local_layer_ids"]:
            stack("in_proj", ["q_proj", "k_proj", "v_proj", "r_proj", "gate_proj", "sink_proj"])
            for name in ("k", "v"):
                stored[f"{dst}attn.{name}_conv"] = get(f"{attn}{name}_sconv.conv.weight").reshape(-1, 4)
        else:
            stack("q_proj", ["q_proj", "r_proj", "gate_proj", "sink_proj"])
            for name in ("k", "v"):
                stack(f"{name}_proj", [f"{name}_proj", f"{name}_sconv.weight_proj"])
                stored[f"{dst}attn.{name}_static"] = get(f"{attn}{name}_sconv.static_weight")
        for name in ("attn", "mlp"):
            stored[f"{dst}{name}_conv"] = get(f"{src}{name}_sconv.conv.weight").reshape(-1, 4)
        for gate_up in leaves(f"{src}mlp.switch_mlp.gate_proj"):
            gate, up = get(f"{src}mlp.switch_mlp.gate_proj.{gate_up}"), get(f"{src}mlp.switch_mlp.up_proj.{gate_up}")
            stored[f"{dst}mlp.experts.w13.{gate_up}"] = mx.stack([gate, up], axis = -2).reshape(4, -1, gate.shape[-1])
            stored[f"{dst}mlp.experts.w2.{gate_up}"] = get(f"{src}mlp.switch_mlp.down_proj.{gate_up}")
        if i == 1:
            stored[f"{dst}mlp.experts.w13.global_scale"] = params[f"{experts}gate_proj.weight_scale_2"] * 2688
            stored[f"{dst}mlp.experts.w2.global_scale"] = params[f"{experts}down_proj.weight_scale_2"] * 2688
        if f"{src}controllers.attn.down_weight" in params:
            controllers = [[get(f"{src}controllers.{name}.{part}_weight") for part in ("down", "gain", "forget")] for name in ("attn", "k", "v", "mlp")]
            stored[dst + "loop_down"] = mx.stack([down.reshape(8, 2, hidden).transpose(1, 2, 0) for down, _, _ in controllers])
            stored[dst + "loop_gain_forget"] = mx.stack([mx.concatenate([gain.T, forget.T], axis = 1) for _, gain, forget in controllers])
            stored[dst + "loop_message.query"] = params["language_model.model.message_queries"][i - 2]
        renames = {"q_input_layernorm": "q_input_norm", "k_input_layernorm": "k_input_norm", "v_input_layernorm": "v_input_norm",
                   "input_layernorm": "attn_norm", "post_attention_layernorm": "mlp_norm", "self_attn.": "attn.", "attention_input": "attn_input",
                   "mlp.gate_weight": "mlp.router_weight", "mlp.e_score_correction_bias": "mlp.router_bias", "rel_scale": "r_scale"}
        for key in [key for key in params if key.startswith(src) and ".switch_mlp." not in key]:
            name = key.removeprefix(src)
            for old, new in renames.items():
                name = name.replace(old, new)
            value = get(key)
            stored[dst + name] = value.reshape(-1, hidden) if name.endswith(".query") else value
    vision = {"pre_layernorm": "ln_pre", "layernorm_before": "ln_1", "layernorm_after": "ln_2", "lambda_1": "ls_1.gamma",
              "lambda_2": "ls_2.gamma", "mlp.fc1": "mlp.c_fc", "mlp.fc2": "mlp.c_proj"}
    for key in [key for key in params if not key.startswith("language_model.model.layers.") or ".switch_mlp." in key]:
        if key.startswith("vision_tower."):
            name = key.removeprefix("vision_tower.")
            for old, new in vision.items():
                name = name.replace(old, new)
            stored["vision_tower." + ("" if name.startswith("proj_") else "backbone.") + name] = params[key]
        elif not key.startswith(("language_model.model.layers.", "language_model.model.message_queries")):
            name = key.replace("language_model.model.embed_tokens.", "model.embed.").replace("language_model.model.", "model.")
            stored[name.removeprefix("language_model.")] = params[key].reshape(1, -1) if key.endswith("final_input.query") else params[key]
    params = dict(tree_flatten(model.parameters())) | {key: value for key, value in params.items() if key.endswith("weight_scale_2")}

    _ensure_vlm_checkpoint_quantization()
    _ensure_omlx_layout(model_type)
    loaded = {}
    for layout, weights in (("mlx-vlm", params), ("omlx", stored)):
        (tmp_path / layout).mkdir()
        mx.save_safetensors(str(tmp_path / layout / "model.safetensors"), weights)
        (tmp_path / layout / "config.json").write_text(json.dumps({**config, "quantization": {"group_size": 64, "bits": 4, "mode": "affine"}}))
        loaded[layout] = dict(tree_flatten(vlm_utils.load_model(tmp_path / layout).parameters()))
    assert len(stored) < len(params) and loaded["omlx"].keys() == loaded["mlx-vlm"].keys() >= params.keys() - {f"{experts}gate_proj.weight_scale_2"}
    for key, value in loaded["mlx-vlm"].items():
        assert value.dtype == loaded["omlx"][key].dtype and mx.array_equal(value, loaded["omlx"][key]), key


MISTRAL5_PARAMS = {
    "dim": 128, "n_layers": 6, "head_dim": 128, "hidden_dim": 256, "n_heads": 2, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 64,
    "max_position_embeddings": 4096, "hybrid_layer_pattern": "M-*EME", "squared_relu_tanh_clamp_scale": 16.0,
    "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 32, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3, "decay": {"lower_bound": -2.0}},
    "dsa": {"topk": 8, "n_heads": 4, "head_dim": 32, "norm_eps": 1e-6, "fp8_indexer": True, "fp8_kv_cache": True},
    "moe": {"num_experts": 4, "num_experts_per_tok": 2, "expert_hidden_dim": 256, "expert_latent_dim": 64, "routed_scale": 3.16, "router_bias_space": "logit"},
    "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
    "vision_encoder": {"hidden_size": 64, "num_attention_heads": 2, "intermediate_size": 64, "num_hidden_layers": 1, "patch_size": 14, "image_size": 56,
                       "spatial_merge_size": 2, "image_token_id": 10},
    "mtp": {"n_layers": 1, "depth": 3, "shortcut_moe": True, "dsa": {"topk": 8, "n_heads": 4, "head_dim": 32, "norm_eps": 1e-6}},
}


def _mistral5_experts(moe, spec, seed = 0):
    from mlx_vlm.models.mistral5.weights import partition_experts

    count, wide, latent = moe["num_experts"], moe["expert_hidden_dim"], moe["expert_latent_dim"]
    found = {}
    for i, (fc, shape) in enumerate((("fc1", (count, wide, latent)), ("fc2", (count, latent, wide)))):
        arrays = mx.quantize(mx.random.normal(shape, key = mx.random.key(2 * seed + i)).astype(mx.bfloat16) * 0.1, **spec)
        for leaf, array in zip(("weight", "scales", "biases"), arrays):
            key = f".experts.{fc}.{'weight' if leaf == 'weight' else 'scales'}"  # biases are partitioned under the scales key
            found[fc, leaf] = array, partition_experts({key: array}, moe)[key]
    return found


MISTRAL5_EXPERT_FORMATS = {"mxfp4": dict(group_size = 32, bits = 4, mode = "mxfp4"), "affine": dict(group_size = 64, bits = 3, mode = "affine")}


def _omlx_mistral5_checkpoint(folder, params, trunk, head, specs):
    """Write mlx-vlm's Mistral 5 tensors as omlx stores them (the forward map of its patches/mistral_large5/oq.py)."""
    fused = {"qkv": "wqkv_gate", "wo_gate": "wqkv_gate", "w_decay": "w_decay_beta", "w_beta": "w_decay_beta", "wq": "qkv_proj", "wk": "qkv_proj", "wv": "qkv_proj"}
    renames = [("attention_norm", "input_layernorm"), ("ffn_norm", "post_attention_layernorm"), ("attention_connection", "attention_wide_residual"),
               ("ffn_connection", "ffn_wide_residual"), ("shortcut_moe_reader", "mlp.shortcut_wide_residual"), ("ffn.shortcut_moe_pre_norm", "mlp.shortcut_norm"),
               ("ffn.experts.fc1", "mlp.switch_mlp.w1"), ("ffn.experts.fc2", "mlp.switch_mlp.w2"), ("ffn.", "mlp."), ("attention.conv.", "self_attn.conv1d."),
               ("attention.o_norm", "self_attn.o_norm.weight"), ("attention.wo.", "self_attn.o_proj."), ("attention.", "self_attn.")]
    top = [("vision_tower.vision_model.", "vision_tower."), ("pre_mm_projector_norm", "multi_modal_projector.norm"), ("patch_merger", "multi_modal_projector.patch_merger"),
           ("vision_language_adapter.w_in", "multi_modal_projector.linear_1"), ("vision_language_adapter.w_out", "multi_modal_projector.linear_2"),
           ("language_model.mtp.fc", "language_model.mtp.eagle_linear"), ("language_model.mtp.pre_fc_norm_embedding", "language_model.mtp.norm_e"),
           ("language_model.mtp.pre_fc_norm_hidden", "language_model.mtp.norm_h")]
    stacks, stored = {}, {}
    for key, value in [*trunk.items(), *((f"language_model.mtp.{key}", value) for key, value in head.items())]:
        parts = key.split(".")
        at = 4 if parts[0] == "language_model" and "layers" in parts[2:3] else 0
        prefix, name = ".".join(parts[: at]) + "." * bool(at), ".".join(parts[at :])
        if at and parts[at] == "attention" and parts[at + 1] in fused:
            stacks.setdefault(f"{prefix}self_attn.{fused[parts[at + 1]]}.{parts[-1]}", {})[parts[at + 1]] = value
            continue
        old, new = next((pair for pair in (renames if at else top) if name.startswith(pair[0])), ("", ""))
        stored[prefix + new + name[len(old) :]] = value
    for key, found in stacks.items():
        stored[key] = mx.concatenate([found[name] for name in fused if name in found])
    config = {
        "model_type": "mistral_large5", "eos_token_id": 2, "image_token_index": 10, "spatial_merge_size": 2,
        "text_config": {
            "vocab_size": 64, "hidden_size": 128, "intermediate_size": 256, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128, "rms_norm_eps": 1e-5,
            "max_position_embeddings": 4096, "hybrid_layer_pattern": "M-*EME", "activation_tanh_clamp_scale": 16.0, "num_residual_streams": 3, "wide_residual_max_forget": 0.1,
            "linear_num_key_heads": 2, "linear_num_value_heads": 2, "linear_key_head_dim": 32, "linear_value_head_dim": 64, "linear_conv_kernel_dim": 4, "linear_num_householder": 3,
            "linear_decay_lower_bound": -2.0, "n_routed_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": params["moe"]["expert_hidden_dim"], "moe_latent_size": 64,
            "routed_scaling_factor": 3.16, "router_bias_space": "logit", "index_topk": 8, "index_n_heads": 4, "index_head_dim": 32, "indexer_norm_eps": 1e-6, "mtp_config": params["mtp"],
        },
        "vision_config": {**params["vision_encoder"], "model_type": "pixtral", "head_dim": 32},
        "quantization": {"group_size": 64, "bits": 4, "mode": "affine", **specs},
    }
    folder.mkdir()
    mx.save_safetensors(str(folder / "model.safetensors"), stored, metadata = {"format": "mlx"})
    (folder / "config.json").write_text(json.dumps(config))
    return config


def test_a_mistral5_release_fetches_its_consolidated_shards(tmp_path):
    pytest.importorskip("mlx_vlm.models.mistral5.config")
    from unsloth_zoo.mlx.loader import _download_missing_index_shards

    shards, fetched = ["consolidated-00001-of-00002.safetensors", "consolidated-00002-of-00002.safetensors"], []
    fetch = lambda repo, revision, allow_patterns: fetched.append(allow_patterns) or tmp_path
    (tmp_path / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": dict(zip("ab", shards))}))
    _download_missing_index_shards("org/repo", str(tmp_path), None, fetch)
    assert fetched == []
    (tmp_path / "params.json").write_text(json.dumps(MISTRAL5_PARAMS))
    _download_missing_index_shards("org/repo", str(tmp_path), None, fetch)
    assert fetched == [shards]


@pytest.mark.parametrize("experts, hidden", [("mxfp4", 256), ("affine", 256), ("mxfp4", 7168), ("affine", 7168)])
def test_a_mistral5_oq_quant_loads_as_mlx_vlms_own_layout(tmp_path, monkeypatch, experts, hidden):
    mistral5 = pytest.importorskip("mlx_vlm.models.mistral5.mistral5")
    import mlx_vlm.utils as vlm_utils
    from mlx_vlm.models.mistral5.config import ModelConfig, from_consolidated
    from mlx_vlm.speculative.drafters import mistral5_mtp
    from unsloth_zoo.mlx import speculative
    from unsloth_zoo.mlx.utils import save_merged_model
    from unsloth_zoo.mlx.loader import _ensure_omlx_layout, _ensure_vlm_checkpoint_quantization, _keep_mistral5_router_biases, _mlx_lora_from_base, _mlx_lora_type_specs, _resolve_lora_keys, _mistral5_params_config, _mlx_vlm_config_override_data

    monkeypatch.setattr(mistral5.Model, "sanitize", mistral5.Model.sanitize)
    for name in ("load_model_weights", "replace_scaled_quantized_linears"):
        monkeypatch.setattr(vlm_utils, name, getattr(vlm_utils, name))
    monkeypatch.setattr(speculative, "_built", lambda wrapper, model, target, **kwargs: model)
    params = copy.deepcopy(MISTRAL5_PARAMS)
    params["moe"]["expert_hidden_dim"] = hidden  # 7168: mlx-vlm splits each expert's down projection in four
    release = from_consolidated(params)
    parts = {"trunk": mistral5.Model(ModelConfig.from_dict(copy.deepcopy(release))),
             "head": mistral5_mtp.Model(mistral5_mtp.ModelConfig.from_dict({"text_config": copy.deepcopy(release["text_config"]), "block_size": 4}))}
    eight = {"group_size": 64, "bits": 8, "mode": "affine"}
    expected, stored, specs = {}, {}, {}
    for part, model in parts.items():
        # Distinct values per tensor, so a swap of two same-shaped tensors shows.
        initial = tree_flatten(model.parameters())
        model.update(tree_unflatten([(key, mx.random.normal(value.shape, key = mx.random.key(i)) * 0.05) for i, (key, value) in enumerate(initial)
                                     if ".experts." not in key]))
        nn.quantize(model, class_predicate = lambda path, module: hasattr(module, "to_quantized") and path.endswith((".wo", ".wq", ".wk", ".wv", ".qkv", ".wo_gate", ".w1"))
                    and "indexer" not in path and eight)
        whole, spec = {}, MISTRAL5_EXPERT_FORMATS[experts]
        for seed, (path, module) in enumerate(model.named_modules()):
            if path.endswith(".experts"):
                for (fc, leaf), (array, held) in _mistral5_experts(params["moe"], spec, seed).items():
                    linear, whole[f"{path}.{fc}.{leaf}"] = module[fc], array
                    linear[leaf], linear.group_size, linear.bits, linear.mode = held, *spec.values()
                    specs[("language_model.mtp." if part == "head" else "") + path.replace(".ffn.experts", ".mlp.switch_mlp") + fc.replace("fc", ".w")] = spec
        expected[part] = dict(tree_flatten(model.parameters()))
        stored[part] = {**expected[part], **whole}
        root = "language_model.mtp." if part == "head" else ""
        for path in {key.rsplit(".", 1)[0] for key in expected[part] if key.endswith(".scales") and ".experts." not in key}:
            layer, _, module = (root + path).rpartition(".attention.")
            name = {"wo": "o_proj", "wq": "qkv_proj", "qkv": "wqkv_gate"}.get(module)
            specs.update({f"{layer}.self_attn.{name}": eight} if name else {} if layer else {(root + path).replace(".ffn.", ".mlp."): eight})
    config = _omlx_mistral5_checkpoint(tmp_path / "omlx", params, stored["trunk"], stored["head"], specs)

    translated = _mlx_vlm_config_override_data(config)
    assert ModelConfig.from_dict(copy.deepcopy(translated)).to_dict() == ModelConfig.from_dict(copy.deepcopy(release)).to_dict()
    _ensure_vlm_checkpoint_quantization()
    _ensure_omlx_layout("mistral5")
    (tmp_path / "view").mkdir()
    (tmp_path / "view" / "model.safetensors").symlink_to(tmp_path / "omlx" / "model.safetensors")
    (tmp_path / "view" / "config.json").write_text(json.dumps(translated))
    model = vlm_utils.load_model(tmp_path / "view")
    head = speculative.native_mtp_drafter(tmp_path / "omlx", None)
    ids = mx.arange(20)[None]
    for loaded, part in ((model, "trunk"), (head, "head")):
        found = dict(tree_flatten(loaded.parameters()))
        assert found.keys() == expected[part].keys()
        for key, value in expected[part].items():
            assert mx.array_equal(value, found[key]), key
    assert mx.array_equal(model(ids).logits, parts["trunk"](ids).logits)

    monkeypatch.setattr(mistral5.Model, "cast_predicate", None, raising = False)
    monkeypatch.delattr(mistral5.Model, "cast_predicate")
    _keep_mistral5_router_biases("mistral5")
    _convert_mlx_dtype(model, mx.bfloat16)
    assert {key.rpartition(".")[2] for key, value in tree_flatten(model.parameters()) if value.dtype == mx.float32} == {"router_biases"}

    assert _resolve_lora_keys(model, {"fc1", "fc2"}) == set()
    assert _resolve_lora_keys(model, {"fc1", "fc2", "w1"}) == {"ffn.w1", "ffn.shared_experts.w1"}
    experts = next(module for name, module in model.named_modules() if name.endswith(".experts"))
    experts.fc1 = _mlx_lora_from_base(experts.fc1, {"rank": 2, "scale": 1.0, "dropout": 0.0}, specs = _mlx_lora_type_specs())
    experts.fc1.lora_b, before = mx.ones_like(experts.fc1.lora_b), experts.fc1.linear.weight
    model._config = translated
    save_merged_model(model, type("Tokenizer", (), {"save_pretrained": lambda self, path: None})(), tmp_path / "merged", dequantize = True)
    saved, again = (dict(tree_flatten(found.parameters())) for found in (model, vlm_utils.load_model(tmp_path / "merged")))
    assert again.keys() == saved.keys() and all(mx.array_equal(value, again[key]) for key, value in saved.items())
    assert {key.split(".")[-3] for key in saved if key.endswith(".scales")} == {"experts"} and not mx.array_equal(experts.fc1.weight, before)

    (tmp_path / "release").mkdir()
    (tmp_path / "release" / "params.json").write_text(json.dumps(params))
    assert _mistral5_params_config(tmp_path / "release") == json.loads(json.dumps(release)) and _mistral5_params_config(tmp_path / "omlx") == {}
    assert _mlx_vlm_config_override_data({key: value for key, value in config.items() if key != "vision_config"}) is None


def test_a_mixed_fp_checkpoint_with_a_scaled_embedding_loads_as_packed(tmp_path, monkeypatch):
    qwen2_vl = pytest.importorskip("mlx_vlm.models.qwen2_vl")
    import mlx_vlm.utils as vlm_utils
    from unsloth_zoo.mlx.loader import _ensure_vlm_checkpoint_quantization, _with_packed_quantization

    for name in ("load_model_weights", "replace_scaled_quantized_linears"):
        monkeypatch.setattr(vlm_utils, name, getattr(vlm_utils, name))
    text = dict(model_type = "qwen2_vl", hidden_size = 128, num_hidden_layers = 2, intermediate_size = 256, num_attention_heads = 2,
                num_key_value_heads = 2, rms_norm_eps = 1e-6, vocab_size = 256, tie_word_embeddings = True,
                rope_scaling = {"type": "mrope", "mrope_section": [8, 12, 12]})
    config = {**text, "text_config": text, "vision_config": {"depth": 1, "embed_dim": 32, "hidden_size": 128, "num_heads": 2}}
    model = qwen2_vl.Model(vlm_utils.update_module_configs(
        qwen2_vl.ModelConfig.from_dict(json.loads(json.dumps(config))), qwen2_vl, config, ["text", "vision"]))
    mx.random.seed(0)
    model.update(tree_map(lambda value: mx.random.normal(value.shape) * 0.05, model.parameters()))
    nvfp4, mxfp8 = {"group_size": 16, "bits": 4, "mode": "nvfp4"}, {"group_size": 32, "bits": 8, "mode": "mxfp8"}
    # Layer 1's MLP and layer 0's attention depart from the default, as Ollama's mixed Gemma4 tags do.
    packed = {path: mxfp8 if ".layers.1.mlp." in path or ".layers.0.self_attn." in path else nvfp4
              for path, module in model.named_modules() if path.startswith("language_model") and hasattr(module, "to_quantized")}
    nn.quantize(model, class_predicate = lambda path, _module: packed.get(path, False))
    params = dict(tree_flatten(model.parameters()))
    scale = mx.array(0.25, dtype = mx.float32)
    mx.save_safetensors(str(tmp_path / "model.safetensors"), {**params, "language_model.model.embed_tokens.weight_scale_2": scale})
    (tmp_path / "config.json").write_text(json.dumps({**config, "quantization": nvfp4}))

    _ensure_vlm_checkpoint_quantization()
    loaded = vlm_utils.load_model(tmp_path)
    modules = dict(loaded.named_modules())
    assert {path: {"group_size": modules[path].group_size, "bits": modules[path].bits, "mode": modules[path].mode}
            for path in packed} == packed
    # The saved config names each departing layer, so a stock mlx-vlm reloads the export.
    saved = _with_packed_quantization(loaded, {"quantization": nvfp4})["quantization"]
    assert {path: saved[path] for path in packed if packed[path] != nvfp4} == {
        path: spec for path, spec in packed.items() if spec != nvfp4}
    embedding, stock = modules["language_model.model.embed_tokens"], model.language_model.model.embed_tokens
    assert not isinstance(embedding, nn.QuantizedEmbedding)
    ids, hidden = mx.array([[3, 255, 0, 17]]), mx.random.normal((1, 4, 128)).astype(mx.bfloat16)
    want_rows = (stock(ids).astype(mx.float32) * scale).astype(mx.bfloat16)
    want_logits = (stock.as_linear(hidden.astype(mx.float32)) * scale).astype(mx.bfloat16)
    assert mx.array_equal(embedding(ids), want_rows) and mx.array_equal(embedding.as_linear(hidden), want_logits)
    for key, value in tree_flatten(loaded.parameters()):
        assert mx.array_equal(value, scale if key.endswith("weight_scale_2") else params[key]), key

    from unsloth_zoo.mlx.utils import save_merged_model

    # A dense export folds the scale in rather than saving the packed weight.
    save_merged_model(loaded, type("Tokenizer", (), {"save_pretrained": lambda self, path: None})(), tmp_path / "dense",
                      dequantize = True)
    saved = mx.load(str(next((tmp_path / "dense").glob("*.safetensors"))))
    assert not any(key.endswith(("scales", "weight_scale_2")) for key in saved)
    dense = (mx.dequantize(stock.weight, stock.scales, group_size = 16, bits = 4, mode = "nvfp4", dtype = mx.float32)
             * scale).astype(mx.bfloat16)
    assert mx.array_equal(saved["language_model.model.embed_tokens.weight"], dense)


def test_lazy_weights_env_leaves_the_load_lazy(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MLX_LAZY_WEIGHTS", "1")
    model = _lazy_model(tmp_path)
    before = mx.get_active_memory()
    _finish_load(model, None)
    # Under the smallest layer, not under the total: any one layer evaluated is a leak.
    assert mx.get_active_memory() - before < _SMALLEST_LAYER


def test_a_full_fine_tune_never_trains_integer_leaves():
    from mlx.utils import tree_flatten
    table = nn.Embedding(4, 2)
    table.offsets, table.mask = mx.array([0, 3], mx.int64), mx.array([True, False])
    model = nn.Sequential(nn.Linear(2, 2), table)
    _finish_load(model, None)
    assert sorted(k for k, _ in tree_flatten(model.trainable_parameters())) == ["layers.0.bias", "layers.0.weight", "layers.1.weight"]


def test_load_reads_weights_in_bounded_evals(tmp_path, monkeypatch):
    from unsloth_zoo.mlx import loader

    model = _lazy_model(tmp_path)
    # Over the middle layer but under it plus the smallest: no chunk may hold both.
    budget = sorted(side * side * 4 for side in _SIDES)[1] + _SMALLEST_LAYER // 2
    monkeypatch.setattr(loader, "_EVAL_CHUNK_BYTES", budget)
    chunks, real_eval = [], mx.eval
    monkeypatch.setattr(mx, "eval", lambda *args: chunks.append([v.nbytes for _, v in tree_flatten(list(args))]) or real_eval(*args))
    before = mx.get_active_memory()
    _finish_load(model, None)
    assert all(chunk and (len(chunk) == 1 or sum(chunk) <= budget) for chunk in chunks), chunks
    assert sum(map(sum, chunks)) == _BYTES
    assert mx.get_active_memory() - before >= _BYTES


@pytest.mark.parametrize("device", [mx.gpu, mx.cpu])  # only the GPU reports a working set
@pytest.mark.parametrize("cast", [False, True])
def test_load_reads_weights_wired(tmp_path, monkeypatch, cast, device):
    model = _lazy_model(tmp_path)
    limits, at_eval, real_eval, set_wired = [0], [], mx.eval, mx.set_wired_limit
    monkeypatch.setattr(mx, "eval", lambda *args: at_eval.append((limits[-1], zoo_offload._ram_holds)) or real_eval(*args))
    monkeypatch.setattr(mx, "set_wired_limit", lambda limit: limits.append(limit) or set_wired(limit))
    with mx.stream(device):
        if cast:  # reads the weights before the load's last step
            _convert_mlx_dtype(model, mx.bfloat16)
        else:
            _finish_load(model, None)
    assert set(at_eval) == {(mx.device_info(mx.gpu)["max_recommended_working_set_size"], 1)}  # no PLE cache grows meanwhile
    assert limits[-1] == zoo_offload._ram_holds == 0


@pytest.mark.parametrize("load_first", [True, False])
def test_a_load_overlapping_a_generation_restores_the_wired_limit(tmp_path, monkeypatch, load_first):
    from unsloth_zoo.mlx.generate import generation_mode

    def limit():
        found = mx.set_wired_limit(0)
        mx.set_wired_limit(found)
        return found

    @contextlib.contextmanager
    def generation():
        with generation_mode(nn.Linear(4, 4)), zoo_inference._wired_limit_of(0, None):
            yield

    def overlap(*args):
        monkeypatch.setattr(mx, "eval", real_eval)
        other.submit(reply.__enter__ if load_first else finish).result()
        assert limit() == wired
        mx.set_cache_limit(3 << 30)   # as an offloaded model's cap would be installed meanwhile
        real_eval(*args)

    before, real_eval, reply = limit(), mx.eval, generation()
    wired, cache_before = mx.device_info(mx.gpu)["max_recommended_working_set_size"], mx.set_cache_limit(2 << 30)
    finish = lambda: reply.__exit__(None, None, None)
    model = _lazy_model(tmp_path)
    with concurrent.futures.ThreadPoolExecutor(1) as other:
        if not load_first:
            other.submit(reply.__enter__).result()
        monkeypatch.setattr(mx, "eval", overlap)
        _eval_in_chunks(model.parameters())
        cap = mx.set_cache_limit(cache_before)
        if load_first:
            assert limit() == wired
            other.submit(finish).result()
            mx.set_cache_limit(cache_before)
    assert limit() == before and cap == 3 << 30


@pytest.mark.parametrize("stopped", [False, True])
@pytest.mark.parametrize("vlm", [False, True])
def test_a_load_ending_during_a_reply_leaves_it_wired(monkeypatch, vlm, stopped):
    import mlx_lm
    import mlx_vlm
    from unsloth_zoo.mlx import loader
    from unsloth_zoo.mlx.generate import shared_wired_limit

    stock = sys.modules["mlx_vlm.generate.common" if vlm else "mlx_lm.generate"].wired_limit
    before = mx.set_wired_limit(0)
    seen, load = [], shared_wired_limit()

    def stream_generate(model, *args, **kwargs):
        with stock(model):
            load.__exit__(None, None, None)
            seen.append(mx.set_wired_limit(mx.device_info(mx.gpu)["max_recommended_working_set_size"]))
            yield SimpleNamespace(token = 3, generation_tokens = 1)

    def put(tokens):
        if stopped and seen:
            raise KeyboardInterrupt

    model = nn.Linear(4, 4)
    model._tokenizer = model._processor = SimpleNamespace(bos_token = None, eos_token_ids = {0})
    model._is_vlm_model = vlm
    monkeypatch.setattr(mlx_vlm if vlm else mlx_lm, "stream_generate", stream_generate)
    load.__enter__()
    try:
        with pytest.raises(KeyboardInterrupt) if stopped else contextlib.nullcontext():
            loader._mlx_generate(model, input_ids = [[1, 2]], max_new_tokens = 1, streamer = SimpleNamespace(put = put, end = lambda: None))
        assert seen == [mx.device_info(mx.gpu)["max_recommended_working_set_size"]]
        assert mx.set_wired_limit(before) == 0
    finally:
        mx.set_wired_limit(before)


def test_unwalkable_weights_report_but_do_not_fail_the_load(tmp_path, capsys):
    model = _lazy_model(tmp_path)

    def parameters():
        raise RuntimeError("cannot walk")

    model.parameters = parameters
    assert _finish_load(model, None) == (model, None)
    assert "cannot walk" in capsys.readouterr().out


def test_an_unreadable_weight_reports_but_does_not_fail_the_load(tmp_path, capsys, monkeypatch):
    model = _lazy_model(tmp_path)

    def refuse(*_args, **_kwargs):
        raise RuntimeError("cannot read shard")

    monkeypatch.setattr(mx, "eval", refuse)
    assert _finish_load(model, None) == (model, None)
    assert "cannot read shard" in capsys.readouterr().out


# Offload.

def _with_negative_zeros(module):
    weight = module.weight.astype(mx.bfloat16)
    module.weight = mx.where(mx.arange(weight.shape[-1]) % 7 == 3, mx.array(-0.0, mx.bfloat16), weight)
    return module


def _table(kind):
    if kind.startswith("sharded"):
        ShardedEmbedding = pytest.importorskip("mlx_vlm.models.qwen4_exp.language").ShardedEmbedding
        module = ShardedEmbedding(1000, 64, 7)
        for shard in module.shards:
            _with_negative_zeros(shard)
        if kind == "sharded_quantized":
            nn.quantize(module, group_size = 32, bits = 4)
        return "ngram_embedding", module
    module = _with_negative_zeros(nn.Embedding(500, 96))
    if kind in ("quantized", "mxfp4"):
        mode = "mxfp4" if kind == "mxfp4" else "affine"
        module = nn.QuantizedEmbedding.from_embedding(module, group_size = 32, bits = 4, mode = mode)
    return "embed_tokens_per_layer", module


_MLX_PREFIX, _HF_PREFIX = "language_model.model.", "model.language_model."


def _lazy_copy(build, directory, layout = _MLX_PREFIX):
    """Returns build()'s model with weights lazily mapped from directory, saved once, names under layout."""
    model = build()
    path = os.path.join(directory, "model.safetensors")
    rename = lambda name, a, b: b + name[len(a):] if name.startswith(a) else name
    if not os.path.exists(path):
        mx.save_safetensors(path, {
            rename(name, _MLX_PREFIX, layout): value for name, value in tree_flatten(model.parameters())
        })
    model.load_weights([(rename(name, layout, _MLX_PREFIX), value) for name, value in mx.load(path).items()])
    return model


def _holder(name, module):
    """``module`` at ``language_model.model.<name>``, where the VLM families keep their tables."""
    inner = nn.Module()
    setattr(inner, name, module)
    model = nn.Module()
    model.language_model = nn.Module()
    model.language_model.model = inner
    return model


def _site(model, name):
    return getattr(model.language_model.model, name)


def _cache_limit():
    limit = mx.set_cache_limit(0)
    mx.set_cache_limit(limit)
    return limit


def _bits(array):
    return np.array(array.view(mx.uint16) if array.dtype == mx.bfloat16 else array)


@pytest.mark.parametrize("kind", ["dense", "quantized", "mxfp4", "sharded", "sharded_quantized"])
@pytest.mark.parametrize("fraction", [1.0, 0.5])
def test_offloaded_table_matches_stock(tmp_path, kind, fraction):
    name, module = _table(kind)
    # Checkpoint layouts: Hugging Face's VLM, and a text checkpoint mlx-vlm wraps as its language model.
    layout = {"quantized": _HF_PREFIX, "mxfp4": "model."}.get(kind, _MLX_PREFIX)
    model = _lazy_copy(lambda: _holder(name, module), str(tmp_path), layout)
    # Repeats, unsorted rows on both sides of the held prefix of several shards; the second lookup mixes rows already read with new ones.
    rng = np.random.default_rng(0)
    first = rng.integers(0, 480, (3, 41))
    lookups = [mx.array(first), mx.array(np.concatenate([first[:, :20], rng.integers(0, 480, (3, 21))], 1))]
    expected = [_site(model, name)(ids) for ids in lookups]
    table_bytes = sum(value.nbytes for _, value in tree_flatten(model.parameters()))
    listing = sorted(os.listdir(tmp_path))

    report = offload_ple(model, str(tmp_path), fraction)

    replacement = _site(model, name)
    assert isinstance(replacement, DiskEmbedding) and not tree_flatten(model.parameters())
    assert report["tables"] == 1 and report["skipped"] == []
    assert report["on_disk_bytes"] + report["resident_bytes"] == table_bytes
    assert abs(report["resident_bytes"] - table_bytes * (1 - fraction)) <= table_bytes * 0.02
    for ids, reference in zip(lookups, expected):
        actual = replacement(ids)
        assert actual.dtype == reference.dtype and actual.shape == reference.shape
        np.testing.assert_array_equal(_bits(actual), _bits(reference))
    assert sorted(os.listdir(tmp_path)) == listing  # nothing is written next to the checkpoint


@pytest.mark.parametrize("kind", ["dense", "quantized", "sharded_quantized"])
def test_staged_rows_match_stock_once_filled(tmp_path, kind, monkeypatch):
    name, module = _table(kind)
    model = _lazy_copy(lambda: _holder(name, module), str(tmp_path))
    steps = [mx.array([[7, 401, 7]]), mx.array([[3, 250, 470]])]  # a repeat, then other rows
    expected = [_site(model, name)(ids) for ids in steps]
    offload_ple(model, str(tmp_path), 1.0)
    table, outs, rivals, evaluate = _site(model, name), [], [], mx.eval
    monkeypatch.setattr(mx, "async_eval", lambda ids, queued = (queued := []): queued.append((ids.dtype, ids.ndim, ids.tolist())))
    # Another forward asks for the slot while this one waits on the slot's last reader.
    monkeypatch.setattr(mx, "eval", lambda *arrays: rivals.append(table._staged(steps[0])) or evaluate(*arrays))
    zoo_offload.STAGED_FILLS.fills = fills = []
    try:
        for ids in steps:
            outs.append(table(ids + 0))
            assert len(fills) == 1
            assert getattr(fills[0], "lookup", None) is (None if kind == "dense" else outs[-1])
            fills.pop()()  # the next lookup reuses these rows: the first result must not read the second's
            # Another thread stages its own rows, never reading this thread's graph or buffers.
            other = []
            thread = threading.Thread(target = lambda: other.append(table._staged(steps[1])))
            thread.start()
            thread.join()
            assert other and other[0] is not None
            other[0][1].abandon()
    finally:
        zoo_offload.STAGED_FILLS.fills = None
    assert rivals and all(rival is None for rival in rivals)
    assert len(queued) == 4 and all(a == (mx.int64, 1, b.reshape(-1).tolist()) for a, b in zip(queued, (steps[0], steps[1], steps[1], steps[1])))
    for actual, reference in zip(outs, expected):
        assert actual.dtype == reference.dtype and actual.shape == reference.shape
        np.testing.assert_array_equal(_bits(actual), _bits(reference))


@pytest.mark.parametrize("interrupt", [False, True])
@pytest.mark.parametrize("wide_advice", [False, True])
def test_tree_reader_stages_and_recovers(tmp_path, monkeypatch, interrupt, wide_advice):
    import socket

    from unsloth_zoo.mlx import nax

    name, module = _table("sharded_quantized")
    model = _lazy_copy(lambda: _holder(name, module), str(tmp_path))
    monkeypatch.setattr(zoo_offload, "_stages_lookups", lambda _: True)
    monkeypatch.setattr(zoo_offload, "_prefers_advised", lambda _: True)
    monkeypatch.setattr(nax, "nax_available", lambda: False)
    monkeypatch.setattr(zoo_offload.STAGED_FILLS, "decode", True, raising = False)
    offload_ple(model, str(tmp_path), 1.0)
    table = _site(model, name)
    reader = table._tree_reader
    object.__setattr__(table, "_advised_decode", wide_advice)
    trials = 0
    ids = mx.array([[7, 701, 301, 7, 552, 990, 101, 492, 217, 339, 621, 301]], mx.int64)
    for shift in (0, 2, 4, 6):
        x = ids + shift
        out, fill = table._staged(x[:, :-1], submitted = x)
        assert reader.lock.locked() == (shift != 6)
        assert table._cache.small_advice.step == trials
        assert not np.isin(x.tolist(), table._cache.ids).any()
        if shift == 0:
            _, discarded = table._staged(x[:, :10], submitted = x)
            discarded.abandon()
            other = x + 1
            out, busy = table._staged(other[:, :10], submitted = other)
            assert not np.isin(x.tolist(), table._cache.ids).any()
            busy()
            np.testing.assert_array_equal(_bits(out), _bits(module(other[:, :10])))
            assert reader.lock.locked()
            trials += not wide_advice
            fill.abandon()
            assert not np.isin(x.tolist(), table._cache.ids).any()
        elif shift == 4 and interrupt:
            def cancel(sock, size):
                sock.recv(1)
                raise KeyboardInterrupt
            monkeypatch.setattr(zoo_offload, "_receive_exactly", cancel)
            with pytest.raises(KeyboardInterrupt):
                fill()
            fill.abandon()
        else:
            if shift == 4:
                reader.sock.shutdown(socket.SHUT_RD)
            fill()
            np.testing.assert_array_equal(_bits(out), _bits(module(x[:, :-1])))
            assert np.isin(x[:, :-1].tolist(), table._cache.ids).all()
            if shift == 2:
                mixed = mx.where(mx.arange(x.size)[None, :] % 5 == 1, x, x + 1)
                out, fill = table._staged(mixed[:, :-1], submitted = mixed)
                assert reader.lock.locked()
                fill()
                np.testing.assert_array_equal(_bits(out), _bits(module(mixed[:, :-1])))
            if shift >= 4 and not wide_advice:
                trials += 1
        assert not reader.lock.locked() and reader.disabled == (shift >= 4)
        assert table._cache.small_advice.step == trials


def _ram_table(tmp_path, kind = "sharded_quantized", fraction = 1.0):
    name, module = _table(kind)
    model = _lazy_copy(lambda: _holder(name, module), str(tmp_path))
    offload_ple(model, str(tmp_path), fraction)
    return _site(model, name), module


def test_table_rows_kept_in_memory_are_read_wired(tmp_path, monkeypatch):
    limits, at_read, to_mx, set_wired = [0], [], zoo_offload._Field.to_mx, mx.set_wired_limit
    monkeypatch.setattr(mx, "set_wired_limit", lambda limit: limits.append(limit) or set_wired(limit))
    monkeypatch.setattr(zoo_offload._Field, "to_mx", lambda field, buffer: at_read.append((limits[-1], zoo_offload._ram_holds)) or to_mx(field, buffer))
    _ram_table(tmp_path, fraction = 0.5)
    assert set(at_read) == {(mx.device_info(mx.gpu)["max_recommended_working_set_size"], 1)}
    assert limits[-1] == zoo_offload._ram_holds == 0


def _warm_chunk(cache):
    chunk = cache.next_chunk(0)
    chunk.run()
    assert chunk.publish(0)


def _set_vm_pages(monkeypatch, free = 0, files = 0, purgeable = 0, internal = 0, wire = 0):
    from unsloth_zoo.mlx import _memory

    pages = lambda gib: int(gib * 2**30) // zoo_offload.mmap.PAGESIZE
    fresh = {b"vm.page_free_count": free, b"vm.page_pageable_external_count": files, b"vm.page_purgeable_count": purgeable}
    monkeypatch.setattr(_memory, "_sysctl", lambda name: pages(fresh[name]))
    stats = _memory._VMStatistics(internal = pages(internal), wire = pages(wire))
    monkeypatch.setattr(_memory, "_vm_statistics", lambda: (stats, zoo_offload.mmap.PAGESIZE))


@pytest.mark.parametrize("pages, metal, spare", [
    (dict(free = 3, files = 14, internal = 10), 0, 7),               # 10 of 27 GiB stay file cache
    (dict(free = 3, files = 5, internal = 19), 0, -2),               # free pages the file cache will want are not spare
    (dict(free = 3, files = 14, internal = 10, purgeable = 1), 0, 8),
    (dict(free = 3, files = 14, internal = 10, wire = 20), 5.4, 5),  # our wired buffers raise the floor
    (dict(free = 3, files = 14, internal = 10, wire = 2.7), 27, 6),
])
def test_available_memory_leaves_macos_its_file_cache(monkeypatch, pages, metal, spare):
    from unsloth_zoo.mlx import _memory

    monkeypatch.setattr(_memory, "_BANKS", weakref.WeakSet())
    _set_vm_pages(monkeypatch, **pages)
    monkeypatch.setattr(mx, "get_active_memory", lambda: int(metal * 2**30))
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 0)
    assert _memory._available() / 2**30 == pytest.approx(spare, abs = 1e-3)


def test_ple_ram_yields_to_compression(tmp_path, monkeypatch):
    from unsloth_zoo.mlx import _memory

    table, module = _ram_table(tmp_path, "quantized")
    cache, moved = table._ram, [5 << 30]
    monkeypatch.setattr(_memory, "_squeezed_bytes", lambda: moved[0])
    monkeypatch.setattr(zoo_offload, "_available", lambda: 9 << 30)
    monkeypatch.setattr(zoo_offload, "_ram_room", lambda used, *a, **kw: 1 << 30)
    x = mx.array([[3, 91, 200]])

    def until(done, seconds = 5):
        deadline = time.monotonic() + seconds
        while not done() and time.monotonic() < deadline:
            time.sleep(0.02)
        return done()

    with zoo_offload.hold_ram_fills():
        np.testing.assert_array_equal(_bits(table(x)), _bits(module(x)))
        assert not until(lambda: cache.size, 1) and cache.last is not None
    assert until(lambda: cache.size == cache.total * cache.width)
    moved[0] += zoo_offload._SQUEEZE - 1
    time.sleep(0.4)
    assert cache.size
    time.sleep(1)  # an old trickle does not add up
    moved[0] += zoo_offload._SQUEEZE - 1
    time.sleep(0.4)
    assert cache.size

    def squeeze_some():   # under the threshold each time, over it within a second
        moved[0] += zoo_offload._SQUEEZE // 2
        time.sleep(0.2)
        return not cache.size

    assert until(squeeze_some)
    assert cache.retry > time.monotonic() + 20 and cache.watermark == 10 << 30
    np.testing.assert_array_equal(_bits(table(x)), _bits(module(x)))


def test_a_pending_ple_ram_fill_is_dropped_on_compression(tmp_path, monkeypatch):
    monkeypatch.setattr(zoo_offload, "_available", lambda: 9 << 30)
    monkeypatch.setattr(zoo_offload, "_ram_room", lambda used, *a, **kw: 1 << 30)
    cache = _ram_table(tmp_path, "quantized")[0]._ram
    cache.last = time.monotonic() - 1
    fill = cache.next_chunk(0)
    fill.run()
    assert fill.fields is not None
    zoo_offload._yield_ram([cache], True)
    assert not fill.publish(0) and not cache.chunks


def test_warm_inference_holds_ple_ram_fills(monkeypatch):
    held = []
    monkeypatch.setattr(zoo_inference, "_warm_inference", lambda *args: held.append(zoo_offload._ram_holds))
    zoo_inference.warm_inference(SimpleNamespace())
    assert held == [1] and zoo_offload._ram_holds == 0


def test_ple_ram_eviction_during_staged_read(tmp_path, monkeypatch):
    monkeypatch.setattr(zoo_offload, "_stages_lookups", lambda _: True)
    monkeypatch.setattr(zoo_offload, "_prefers_advised", lambda _: True)
    monkeypatch.setattr(zoo_offload.STAGED_FILLS, "decode", True, raising = False)
    monkeypatch.setattr(zoo_offload, "_ram_room", lambda *args, **kw: 1 << 30)
    table, module = _ram_table(tmp_path)
    cache = table._ram
    cache.step, cache.last = 317, 0
    _warm_chunk(cache)
    x = mx.array([[301, 701, 0, 440, 555, 704, 906, 650, 321, 916, 863, 301]], mx.int64)
    out, fill = table._staged(x, submitted = x)
    assert table._tree_reader.lock.locked()
    cache.last = 0
    assert cache.next_chunk(0) is None
    cache.chunks = ()
    fill()
    assert not cache.readers and cache.last > 0
    np.testing.assert_array_equal(_bits(out), _bits(module(x)))
    table._cache.ids.fill(-1)
    table._staged(x, submitted = x)[1].abandon()
    assert not cache.readers
    cache.last = 0
    for _ in range(4):
        _warm_chunk(cache)
    assert cache.next_chunk(0) is None
    table._cache.ids.fill(-1)
    out, fill = table._staged(x, submitted = x)
    assert not table._tree_reader.lock.locked()
    cache.chunks = ()
    fill()
    assert (table._cache.ids == -1).all()
    np.testing.assert_array_equal(_bits(out), _bits(module(x)))


def test_an_interrupted_ple_row_store_leaves_no_row_under_another_id():
    class Interrupted(np.ndarray):
        def __setitem__(self, *args):
            super().__setitem__(*args)
            raise KeyboardInterrupt

    cache, slots = zoo_offload._RowCache(72), np.array([3, 5])
    cache.store(slots, np.array([1, 2]), np.zeros((2, 72), np.uint8))
    cache.rows = cache.rows.view(Interrupted)
    with pytest.raises(KeyboardInterrupt):
        cache.store(slots[1:], np.array([9]), np.ones((1, 72), np.uint8))
    assert cache.ids[slots].tolist() == [1, -1] and not cache.lock.locked()


@pytest.mark.parametrize("active", [True, False])
def test_ple_ram_bulk_misses(tmp_path, monkeypatch, active):
    table, module = _ram_table(tmp_path)
    cache = table._ram
    cache.step, cache.last = int(table._offsets[-2]), 0
    monkeypatch.setattr(zoo_offload, "_ram_room", lambda *args, **kw: 1 << 30)
    _warm_chunk(cache)
    table.prefetch([999])
    table._planes.join()
    monkeypatch.setattr(zoo_offload, "_in_core", lambda *args: False)
    monkeypatch.setattr(zoo_offload, "_STAGED_ROWS", 32)
    monkeypatch.setattr(zoo_offload.mmap, "PAGESIZE", 16)
    warmed, warm = [], zoo_offload._warm_planes
    monkeypatch.setattr(zoo_offload, "_warm_planes", lambda tables: warmed.extend(tables) or warm(tables))
    ids = mx.arange(0, 999, 2)[None]
    np.testing.assert_array_equal(_bits(table(ids)), _bits(module(ids)))
    assert warmed == [table._tables[-1]]
    warmed.clear()
    cache.chunks = ()
    table._cache.ids.fill(-1)
    monkeypatch.setattr(zoo_offload, "_in_core", lambda *args: True)
    monkeypatch.setattr(table._planes, "is_alive", lambda: active)
    np.testing.assert_array_equal(_bits(table(ids)), _bits(module(ids)))
    assert warmed == list(table._tables)


def test_ple_ram_warmer(tmp_path, monkeypatch):
    table, module = _ram_table(tmp_path, "quantized")
    table._ram.step = 200
    started, resume, released, unloaded = (threading.Event() for _ in range(4))
    owner = weakref.ref(table._ram)
    read, balance = zoo_offload._pread_into, zoo_offload._balance_ram

    def block(*args):
        thread = threading.current_thread()
        if isinstance(thread, zoo_offload._RamFill) and thread.start_row and not resume.is_set():
            started.set()
            assert resume.wait(10)
        return read(*args)

    def observe(caches, pending):
        result = balance(caches, pending)
        if started.is_set():
            if (cache := owner()) is None:
                unloaded.set()
            elif not cache.size:
                released.set()
        return result

    limit = (256 << 20) + table._ram.step * table._ram.width
    monkeypatch.setattr(zoo_offload, "_ram_room", lambda used, *a, **kw: limit - used if started.is_set() else 1 << 30)
    monkeypatch.setattr(zoo_offload, "_pread_into", block)
    monkeypatch.setattr(zoo_offload, "_balance_ram", observe)
    monkeypatch.setattr(zoo_offload._memory, "_squeezed_bytes", lambda: 0)  # other apps' load on this Mac
    x = mx.array([[3, 91, 200]])
    np.testing.assert_array_equal(_bits(table(x)), _bits(module(x)))
    worker = zoo_offload._ram_worker
    assert worker is not None and worker.daemon and started.wait(5)
    try:
        assert released.wait(3)
        del table
        assert unloaded.wait(3)
        assert zoo_offload._ram_worker is worker and worker.is_alive()
    finally:
        resume.set()
    worker.join(5)
    assert not worker.is_alive() and zoo_offload._ram_worker is None


@pytest.mark.parametrize("physical", [True, False])
def test_ple_ram_ane_reservation(tmp_path, monkeypatch, physical):
    from unsloth_zoo.mlx import _memory, ane

    table, _ = _ram_table(tmp_path, "quantized")
    cache = table._ram
    banks = weakref.WeakSet()
    monkeypatch.setattr(_memory, "_BANKS", banks)
    monkeypatch.setattr(ane, "_BANKS", banks)
    monkeypatch.setattr(_memory, "_pressure_level", lambda: 1)
    _set_vm_pages(monkeypatch, free = 8)
    monkeypatch.setattr(mx, "get_memory_limit", lambda: 6 << 30)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 0)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
    cache.last = 0
    _warm_chunk(cache)
    monkeypatch.setattr(zoo_offload, "_ram_caches", weakref.WeakSet([cache]))
    free = zoo_offload._TRANSIENT_RESERVE + (256 << 20) + zoo_offload._RAM_CHUNK + cache.size
    if physical:
        # What the file cache leaves is the reserve plus less than a page, so only the incoming bank evicts.
        _set_vm_pages(monkeypatch, free = (zoo_offload._TRANSIENT_RESERVE * 27 / 17 + zoo_offload.mmap.PAGESIZE) / 2**30)
        assert zoo_offload._ram_room(0) >= 0
    else:
        monkeypatch.setattr(mx, "get_active_memory", lambda: (6 << 30) - free)
    proj = nn.QuantizedLinear(64, 64)
    mlp = SimpleNamespace(gate_proj = proj, up_proj = proj, down_proj = proj)
    def build(*args):
        assert not cache.size and len(banks) == 1
        raise OSError
    monkeypatch.setattr(ane, "_bank_program", build)
    with pytest.raises(OSError) as error:
        ane._Bank([(mlp, 32)], 64)
    assert error.value and not banks


def test_ple_ram_budget(tmp_path, monkeypatch):
    from unsloth_zoo.mlx import _memory, ane

    table, module = _ram_table(tmp_path, fraction = 0.5)
    cache = table._ram
    cache.step = 200
    monkeypatch.setattr(_memory, "_squeezed_bytes", lambda: 0)  # other apps' load on this Mac
    bank = ane._Bank.__new__(ane._Bank)
    bank.bytes, bank.users, bank.program = 100, 1, SimpleNamespace(close = lambda: None)
    banks = weakref.WeakSet([bank])
    monkeypatch.setattr(_memory, "_BANKS", banks)
    monkeypatch.setattr(ane, "_BANKS", banks)
    monkeypatch.setattr(_memory, "_pressure_level", lambda: 1)
    monkeypatch.setattr(mx, "device_info", lambda device = mx.cpu: {"memory_size": 8 << 30} if device == mx.gpu else {})
    monkeypatch.setattr(mx, "get_memory_limit", lambda: 6 << 30)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 400)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 500)
    monkeypatch.setattr(zoo_offload, "_available", lambda: 8 << 30)
    with mx.stream(mx.cpu):
        assert _memory._cache_room() == (6 << 30) - 1200
    _set_vm_pages(monkeypatch)
    assert _memory._available() == 0
    bank.release()
    assert _memory._cache_room() == (6 << 30) - 900
    bank.users = 1
    banks.add(bank)
    with monkeypatch.context() as patch:
        patch.setattr(ane, "_ABANDONED", [SimpleNamespace(bank = bank)])
        bank.release()
        assert _memory._cache_room() == (6 << 30) - 1200
    banks.clear()
    cache.last = time.monotonic()
    assert not zoo_offload._balance_ram([cache])
    cache.last = 0
    pending = None
    for _ in range(3):
        pending = zoo_offload._balance_ram([cache], pending)
        pending.join(5)
    assert not zoo_offload._balance_ram([cache], pending)
    assert cache.size == table.offload_bytes()[0]
    x = mx.array([[99, 825, 302, 77, 449, 999, 834]])
    np.testing.assert_array_equal(_bits(table(x)), _bits(module(x)))
    monkeypatch.setattr(mx, "get_active_memory", lambda: (6 << 30) - zoo_offload._TRANSIENT_RESERVE - (256 << 20) - 400 - 200 * cache.width)
    with cache.copying:
        zoo_offload._balance_ram([cache])
        assert cache.size == table.offload_bytes()[0]
    zoo_offload._balance_ram([cache])
    assert len(cache.chunks) == 1
    cache.last = 0
    monkeypatch.setattr(mx, "get_active_memory", lambda: (6 << 30) - zoo_offload._TRANSIENT_RESERVE - (257 << 20))
    assert not zoo_offload._balance_ram([cache])
    monkeypatch.setattr(zoo_offload, "_available", lambda: zoo_offload._TRANSIENT_RESERVE - 1)
    zoo_offload._balance_ram([cache])
    assert cache.size == 0
    monkeypatch.setattr(mx, "get_active_memory", lambda: 500)
    monkeypatch.setattr(zoo_offload, "_available", lambda: 8 << 30)
    cache.last = 0
    pending = zoo_offload._balance_ram([cache])
    pending.join(5)
    monkeypatch.setattr(_memory, "_pressure_level", lambda: 2)
    assert not pending.publish(0)
    monkeypatch.setattr(_memory, "_pressure_level", lambda: 1)
    assert not pending.publish(0) and not cache.next_chunk(0)
    monkeypatch.setattr(zoo_offload, "_available", lambda: 10 << 30)
    assert pending.publish(0)
    monkeypatch.setattr(_memory, "_pressure_level", lambda: 2)
    zoo_offload._balance_ram([cache])
    monkeypatch.setattr(_memory, "_pressure_level", lambda: 1)
    assert not cache.size and cache.watermark == 11 << 30 and not cache.next_chunk(0)
    monkeypatch.setattr(_memory, "_pressure_level", lambda: 2)
    monkeypatch.setattr(zoo_offload, "_available", lambda: 11 << 30)
    zoo_offload._balance_ram([cache])
    assert cache.watermark == 12 << 30
    monkeypatch.setattr(_memory, "_pressure_level", lambda: 1)
    assert not zoo_offload._balance_ram([cache])
    monkeypatch.setattr(_memory, "_pressure_level", lambda: 2)
    monkeypatch.setattr(zoo_offload, "_available", lambda: 20 << 30)
    zoo_offload._balance_ram([cache])
    assert cache.watermark == 12 << 30
    monkeypatch.setattr(_memory, "_pressure_level", lambda: 1)
    monkeypatch.setattr(zoo_offload, "_available", lambda: 13 << 30)
    assert cache.next_chunk(0) and pending.publish(0)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 8 << 30)
    zoo_offload._balance_ram([cache])
    assert cache.size == 0
    monkeypatch.setattr(mx, "get_active_memory", lambda: 500)
    def failed_start(fill):
        raise RuntimeError("could not start thread")
    monkeypatch.setattr(zoo_offload._RamFill, "start", failed_start)
    assert zoo_offload._balance_ram([cache]) is None
    assert cache.retry > time.monotonic()


def test_staged_rows_read_before_are_read_on_the_filling_thread(tmp_path, monkeypatch):
    monkeypatch.setattr(zoo_offload.sys, "platform", "linux")
    name, module = _table("sharded_quantized")
    model = _lazy_copy(lambda: _holder(name, module), str(tmp_path))
    steps = [mx.array([[7, 401, 999]]), mx.array([[401, 3, 50, 7, 60]]), mx.array([[3, 401, 7]])]
    expected = [_site(model, name)(ids) for ids in steps]
    offload_ple(model, str(tmp_path), 1.0)
    table, reads, read = _site(model, name), [], zoo_offload.read_ranges
    monkeypatch.setattr(zoo_offload, "read_ranges", lambda jobs, alongside: (reads.append((len(jobs), len(alongside))), read(jobs, alongside)))
    fields = len(table._tables[0].fields)
    zoo_offload.STAGED_FILLS.fills = fills = []
    try:
        for ids, reference in zip(steps, expected):
            actual = table(ids)
            fills.pop()()
            np.testing.assert_array_equal(_bits(actual), _bits(reference))
    finally:
        zoo_offload.STAGED_FILLS.fills = None
    assert reads == [(3 * fields, 0), (3 * fields, 2 * fields), (0, 3 * fields)]
    cap = zoo_offload._STAGED_ROWS
    assert table._staged(mx.zeros((1, cap + 1), mx.int32)) is None
    table._staged(mx.zeros((1, cap), mx.int32))[1].abandon()


def test_staged_verify_reads_keep_the_gpu_spinning_until_released(monkeypatch):
    if "Paravirtual" in mx.device_info().get("device_name", ""):
        pytest.skip("a paravirtual GPU does not see the host's release before the spin's bound")
    monkeypatch.setattr(zoo_offload, "_AWAKE_OFF", [])
    monkeypatch.setattr(zoo_offload, "_AWAKE", threading.local())
    held, outs, short, stall = mx.ones((4,)) * 3, [], (lambda: time.sleep(0.003)), (lambda: time.sleep(0.1))
    reads = [short] * 6 + [lambda: (short(), 1 / 0), lambda: None, stall, lambda: (stall(), 1 / 0)] + [short] * 4
    for plain_step, fill in [(True, short)] + [(False, read) for read in reads]:
        fill.abandon = lambda: None
        zoo_offload.STAGED_FILLS.fills, zoo_offload.STAGED_FILLS.held, zoo_offload.STAGED_FILLS.plain_step = [fill], [(held,)], plain_step
        with contextlib.suppress(ZeroDivisionError):
            zoo_offload.read_staged()
        del zoo_offload.STAGED_FILLS.plain_step
        ring = getattr(zoo_offload._AWAKE, "ring", [])
        outs.append(ring[-1][2] if ring else None)
    zoo_offload.STAGED_FILLS.fills = zoo_offload.STAGED_FILLS.held = None
    loads = [int(np.asarray(out)[0]) for out in outs[1:]]
    assert outs[0] is None and len(outs) == 15 and all(0 < n < zoo_offload._AWAKE_LOADS for n in loads[:7]) and loads[7] < min(loads[:7])
    assert loads[8:10] == [zoo_offload._AWAKE_LOADS] * 2


def test_staged_spins_skip_plain_steps_and_turn_off_after_repeated_bound_hits(monkeypatch):
    monkeypatch.setattr(zoo_offload, "_AWAKE_OFF", [])
    monkeypatch.setattr(zoo_offload, "_AWAKE", threading.local())
    held, stall = mx.ones((4,)) * 3, (lambda: time.sleep(0.02))
    stall.abandon = lambda: None
    for plain_step in (True, False, False, False, False):
        zoo_offload.STAGED_FILLS.fills, zoo_offload.STAGED_FILLS.held, zoo_offload.STAGED_FILLS.plain_step = [stall], [(held,)], plain_step
        zoo_offload.read_staged()
        del zoo_offload.STAGED_FILLS.plain_step
        assert bool(getattr(zoo_offload._AWAKE, "ring", None)) != plain_step
    zoo_offload.STAGED_FILLS.fills = zoo_offload.STAGED_FILLS.held = None
    for strike in range(zoo_offload._AWAKE_MISSES):
        slot = zoo_offload._AWAKE.ring[0]
        slot[2], slot[3] = mx.array([zoo_offload._AWAKE_LOADS], dtype = mx.uint32), 0.0
        assert (zoo_offload._awake() is None) == (strike == zoo_offload._AWAKE_MISSES - 1)
    assert zoo_offload._AWAKE_OFF and zoo_offload._awake() is None


def test_offloaded_quantized_tables_warm_their_scale_planes(tmp_path, monkeypatch):
    monkeypatch.setattr(zoo_offload.sys, "platform", "linux")
    name, module = _table("sharded_quantized")
    model = _lazy_copy(lambda: _holder(name, module), str(tmp_path))
    read, spans = os.preadv, []

    def preadv(fd, buffers, offset):
        got = read(fd, buffers, offset)
        if threading.current_thread().name == "unsloth-ple-planes":
            spans.append((fd, offset, got))
        return got

    monkeypatch.setattr(os, "preadv", preadv)
    offload_ple(model, str(tmp_path), 0.5)
    table = _site(model, name)
    table._planes.join()
    wanted = sorted((f.fd, f.offset + t.resident * f.row_bytes, (t.rows - t.resident) * f.row_bytes)
                    for t in table._tables for f in t.fields if f.name != "weight")
    ours = {f.fd for t in table._tables for f in t.fields}  # other tests' warming threads may still run
    assert len(wanted) == 2 * len(table._tables) and sorted(s for s in spans if s[0] in ours) == wanted


def test_offloaded_rows_the_page_cache_dropped_are_read_again(tmp_path, monkeypatch):
    monkeypatch.setattr(zoo_offload.sys, "platform", "linux")
    name, module = _table("sharded_quantized")
    model = _lazy_copy(lambda: _holder(name, module), str(tmp_path))
    ids, many = mx.array([[7, 400, 999, 3]]), mx.arange(0, 1000, 5)[None]
    expected, expected_many = _site(model, name)(ids), _site(model, name)(many)
    offload_ple(model, str(tmp_path), 1.0)
    reads, read, in_core = [], zoo_offload.read_ranges, zoo_offload._in_core
    monkeypatch.setattr(zoo_offload, "read_ranges", lambda jobs, alongside: (reads.append((len(jobs), len(alongside))), read(jobs, alongside)))
    table = _site(model, name)
    fields = sum(len(t.fields) for t in table._tables[:1])
    for evicted in (False, False, True):
        if evicted:
            monkeypatch.setattr(zoo_offload, "_in_core", lambda mapped, row, row_bytes: row >= 10)
        np.testing.assert_array_equal(_bits(table(ids)), _bits(expected))
    assert reads == [(4 * fields, 0), (0, 4 * fields), (4 * fields, 0)]
    for resident in (False, True, False):
        monkeypatch.setattr(zoo_offload, "_in_core", lambda mapped, row, row_bytes: resident)
        np.testing.assert_array_equal(_bits(table(mx.array([[143]]))), _bits(module(mx.array([[143]]))))
        assert reads[-1] == (fields * (not resident), fields * resident)
    table(many)
    for evicted in (False, True):
        checks = []
        monkeypatch.setattr(zoo_offload, "_in_core", lambda mapped, row, row_bytes: (checks.append(row), not evicted)[1])
        np.testing.assert_array_equal(_bits(table(many)), _bits(expected_many))
        assert len(checks) == 1 and reads[-1] == ((0, 200 * fields), (200 * fields, 0))[evicted]
    import mmap
    pages = np.frombuffer(mmap.mmap(-1, 6 * mmap.PAGESIZE), dtype = np.uint8)
    pages[[2 * mmap.PAGESIZE + 5, 3 * mmap.PAGESIZE, 5 * mmap.PAGESIZE]] = 1
    rows = ((0, 1), (2, 1), (3, 1), (1, 2), (0, 3), (2, 1.5), (4, 0.875))
    assert [in_core(pages, r, int(n * mmap.PAGESIZE)) for r, n in rows] == [False, True, True, True, False, False, False]


def _skip_without_uncached_reads(tmp_path):
    import fcntl
    (probe := tmp_path / "probe").write_bytes(bytes(4096))
    fd = os.open(probe, os.O_RDONLY)
    try:
        fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        fcntl.fcntl(fd, getattr(fcntl, "F_RDAHEAD", 45), 0)
    except (AttributeError, OSError):
        pytest.skip("this file system cannot read uncached (F_NOCACHE)")
    finally:
        os.close(fd)


def test_offloaded_rows_are_read_uncached_once_then_from_the_row_cache(tmp_path, monkeypatch):
    _skip_without_uncached_reads(tmp_path)
    monkeypatch.setattr(zoo_offload.sys, "platform", "darwin")
    name, module = _table("sharded_quantized")
    model = _lazy_copy(lambda: _holder(name, module), str(tmp_path))
    steps = [mx.array([[7, 401, 999, 7]]), mx.array([[401, 3, 999]]), mx.array([[3, 7]])]
    expected = [_site(model, name)(ids) for ids in steps]
    (split := tmp_path / "split").mkdir()
    tensors = sorted(mx.load(str(tmp_path / "model.safetensors")).items())
    for part in range(2):
        mx.save_safetensors(str(split / f"model-{part}.safetensors"), dict(tensors[part::2]))
    offload_ple(model, str(split), 1.0)
    table, reads, read = _site(model, name), [], zoo_offload.read_ranges
    monkeypatch.setattr(zoo_offload, "read_ranges", lambda jobs, alongside = (): (reads.append(jobs), read(jobs, alongside)))
    monkeypatch.setattr(zoo_offload, "_warm_planes", lambda tables, warm = zoo_offload._warm_planes: (thread := warm(tables)).join() or thread)
    monkeypatch.setattr(zoo_offload, "_ADVISED_READS", 0)
    assert table._planes is None
    files = {id(field.file) for t in table._tables for field in t.fields if field.map is not None}
    assert len(files) == 2 and all(np.shares_memory(field.map, field.file) for t in table._tables for field in t.fields if field.map is not None)
    for ids, reference in zip(steps, expected):
        np.testing.assert_array_equal(_bits(table(ids)), _bits(reference))
    object.__setattr__(table, "_planes", threading.Thread(target = (gate := threading.Event()).wait))
    table._planes.start()
    np.testing.assert_array_equal(_bits(table(mx.array([[150]]))), _bits(module(mx.array([[150]]))))
    gate.set() or table._planes.join()
    table._planes.complete = True
    many = mx.arange(11, 1000, 37)[None]
    np.testing.assert_array_equal(_bits(table(many)), _bits(module(many)))
    zoo_offload.STAGED_FILLS.fills = fills = []
    try:
        back = mx.concatenate([mx.array([401]), mx.arange(990, 12, -41)])[None]
        staged = table(back)
        fills.pop()()
    finally:
        zoo_offload.STAGED_FILLS.fills = None
    np.testing.assert_array_equal(_bits(staged), _bits(module(back)))
    staged_reads = reads.pop()
    assert staged_reads and all(job[0] in zoo_offload._UNCACHED for job in staged_reads)
    monkeypatch.setattr(zoo_offload, "_in_core", lambda mapped, row, row_bytes: row_bytes == table._tables[0].fields[0].row_bytes)
    np.testing.assert_array_equal(_bits(table(mx.array([[143]]))), _bits(module(mx.array([[143]]))))
    fields = len(table._tables[0].fields)
    assert [len(jobs) for jobs in reads] == [3 * fields, 1, 0, fields, many.size, fields]
    assert [job[0] in zoo_offload._UNCACHED for job in reads[0]] == ([True] + [False] * (fields - 1)) * 3
    advised, advise, spans = [], zoo_offload._advise, []
    advise(table._tables[0].fields[0].base, 0, 1)
    monkeypatch.setattr(zoo_offload, "_madvise", lambda first, length, advice: spans.append((first, length)) or 0)
    monkeypatch.setattr(zoo_offload, "_advise", lambda base, row, row_bytes: advised.append((base, row, row_bytes)) or advise(base, row, row_bytes))
    for limit, ids in ((32, [[160, 420]]), (1, [[190, 301]])):
        monkeypatch.setattr(zoo_offload, "_ADVISED_READS", limit)
        np.testing.assert_array_equal(_bits(table(mx.array(ids))), _bits(module(mx.array(ids))))
    monkeypatch.setattr(zoo_offload, "_advise", lambda base, row, row_bytes: False)
    np.testing.assert_array_equal(_bits(table(mx.array([[180]]))), _bits(module(mx.array([[180]]))))
    assert len(advised) == 2 * fields and [len(jobs) for jobs in reads[-3:]] == [0, 2 * fields, fields]
    offsets, owned = np.asarray(table._offsets), []
    for i in (160, 420):
        shard = int(np.searchsorted(offsets, i, side = "right")) - 1
        owned += [(field.map.ctypes.data, i - int(offsets[shard]), field.row_bytes) for field in table._tables[shard].fields]
    starts = [base + row * size for base, row, size in advised]
    page = zoo_offload.mmap.PAGESIZE   # each advice covers exactly its row's pages
    assert sorted(advised) == sorted(owned) and spans == [
        (start // page * page, start + size - start // page * page) for start, (_, _, size) in zip(starts, advised)]
    monkeypatch.setattr(zoo_offload, "_ROW_CACHE_BYTES", 1)
    object.__setattr__(table, "_cache", zoo_offload._RowCache(sum(f.row_bytes for f in table._tables[0].fields)))
    for _ in range(2):
        np.testing.assert_array_equal(_bits(table(steps[0])), _bits(expected[0]))
    assert 0 < len(reads[-1]) < 3 * fields
    path, data = tmp_path / "tail.bin", np.random.default_rng(0).integers(0, 256, 9000, dtype = np.uint8).tobytes()
    path.write_bytes(data)
    store, out = zoo_offload.CheckpointTensors(str(tmp_path)), bytearray(5000)
    fd, preadv, starts = store.fd(str(path), uncached = True), os.preadv, []
    monkeypatch.setattr(zoo_offload.os, "preadv", lambda f, views, at: (f == fd and starts.append((at, len(views[0]))), preadv(f, views, at))[1])
    for offset, size in ((9000 - 37, 37), (4000, 5000)):
        zoo_offload._read_all(fd, memoryview(out)[:size], offset)
        assert bytes(out[:size]) == data[offset:offset + size]
    assert starts == [(8192, 4096), (0, 12288)]
    mapped = store.map(str(path))
    assert bytes(mapped[100:140]) == data[100:140] and store.map(str(path)) is mapped
    store.close()
    assert fd not in zoo_offload._UNCACHED
    (tmp_path / "next.bin").write_bytes(data[::-1])
    os.replace(tmp_path / "next.bin", path)
    assert bytes(store.map(str(path))[:40]) == data[::-1][:40]
    store.close()


def test_decode_fills_are_advised_past_the_small_limit_where_the_load_timed_it_faster(tmp_path, monkeypatch):
    _skip_without_uncached_reads(tmp_path)
    monkeypatch.setattr(zoo_offload.sys, "platform", "darwin")
    monkeypatch.delenv("UNSLOTH_MLX_STAGED_PLE_ROWS", raising = False)
    name, module = _table("sharded_quantized")
    for key, value in (("_CALIBRATION_WARM", 0), ("_CALIBRATION_REPEATS", 1), ("_ADVISED_READS", 2), ("_MAPPED_READS", 6)):
        monkeypatch.setattr(zoo_offload, key, value)
    read, advise, in_core = zoo_offload.read_ranges, zoo_offload._advise, zoo_offload._in_core
    monkeypatch.setattr(np.random, "default_rng", lambda seed = None, rng = np.random.default_rng: rng(0))
    # Each clock read is 1 ms; an advise 5+ reads after the last costs as much as a pool read.
    clock, gap = [0.0], [0]
    tick = lambda: (gap.append(gap.pop() + 1), clock.append(clock.pop() + 0.001), clock[0])[-1]
    monkeypatch.setattr(zoo_offload, "time", SimpleNamespace(perf_counter = tick))
    slow_pool = lambda jobs: (clock.append(clock.pop() + 0.001), read(jobs))[1]
    slow_first = lambda *args: (clock.append(clock.pop() + 0.001 * (gap.pop() >= 5)), gap.append(0), advise(*args))[2]
    failing = lambda jobs: (_ for _ in ()).throw(OSError(5, "Input/output error"))
    chosen = []
    for pool, advising, cold, rows, fraction in ((slow_pool, advise, None, (1,), 1.0),
                                                 (slow_pool, advise, True, (1,), 1.0), (read, slow_first, True, (1,), 1.0),
                                                 (slow_pool, slow_first, True, (1,), 1.0), (slow_pool, advise, False, (1,), 1.0),
                                                 (slow_pool, lambda *args: False, True, (1,), 1.0),
                                                 (slow_pool, advise, True, (2,), 1.0), (failing, advise, True, (1,), 1.0),
                                                 (slow_pool, advise, True, (1,), 0.5)):
        monkeypatch.setattr(zoo_offload, "read_ranges", pool)
        monkeypatch.setattr(zoo_offload, "_advise", advising)
        monkeypatch.setattr(zoo_offload, "_in_core", in_core if cold is None else lambda mapped, row, row_bytes: not cold)
        monkeypatch.setattr(zoo_offload, "_CALIBRATION_ROWS", rows)
        offload_ple(model := _lazy_copy(lambda: _holder(name, module), str(tmp_path)), str(tmp_path), fraction)
        chosen.append(_site(model, name)._advised_decode)
    assert chosen == [True, True, False, False, False, False, False, False, False]
    calibrated, prefers, contract = [], zoo_offload._prefers_advised, zoo_inference._STAGED_ROWS_CONTRACT
    monkeypatch.setattr(zoo_offload, "_prefers_advised", lambda tables: calibrated.append(1) or prefers(tables))
    for env, off, staged in (("0", [], contract), ("1", [True], contract), ("1", [], {})):
        monkeypatch.setenv("UNSLOTH_MLX_STAGED_PLE_ROWS", env)
        monkeypatch.setattr(zoo_inference, "_STAGED_ROWS_OFF", off)
        monkeypatch.setattr(zoo_inference, "_STAGED_ROWS_CONTRACT", staged)
        offload_ple(_lazy_copy(lambda: _holder(name, module), str(tmp_path)), str(tmp_path), 1.0)
    assert not calibrated
    monkeypatch.setattr(zoo_inference, "_STAGED_ROWS_CONTRACT", contract)
    monkeypatch.setattr(zoo_inference, "_STAGED_ROWS_OFF", [])
    monkeypatch.setattr(zoo_offload, "_prefers_advised", prefers)
    monkeypatch.delenv("UNSLOTH_MLX_STAGED_PLE_ROWS")
    timed = []
    monkeypatch.setattr(zoo_offload, "_advise", lambda *args: timed.append(args) or advise(*args))
    offload_ple(model := _lazy_copy(lambda: _holder(name, module), str(tmp_path)), str(tmp_path), 1.0)
    table, reads, advised = _site(model, name), [], []
    codes = {t.fields[0].map.ctypes.data: t for t in table._tables}   # calibration times code rows past the resident ones
    assert timed and all(base in codes and codes[base].resident <= row < codes[base].rows for base, row, _ in timed)
    monkeypatch.setattr(zoo_offload, "_in_core", in_core)
    monkeypatch.setattr(zoo_offload, "read_ranges", lambda jobs, alongside = (): (reads.append(len(jobs)), read(jobs, alongside)))
    monkeypatch.setattr(zoo_offload, "_advise", lambda *args: advised.append(args[1]) or advise(*args))
    monkeypatch.setattr(zoo_offload.fcntl, "fcntl", lambda *args: advised.append(args))
    monkeypatch.setattr(zoo_offload, "_SERIAL_READS", 2)
    rows = iter(range(11, 1000, 29))
    for preferred, decode, staging, misses, pool in ((True, True, True, 5, False), (True, True, True, 6, False),
                                                     (True, True, True, 7, True), (True, False, True, 5, True),
                                                     (False, True, True, 5, True), (True, True, True, 2, False),
                                                     (True, True, False, 5, True)):
        object.__setattr__(table, "_advised_decode", preferred)
        ids = mx.array([[next(rows) for _ in range(misses)]])
        zoo_offload.STAGED_FILLS.fills = fills = [] if staging else None
        zoo_offload.STAGED_FILLS.decode = decode
        try:
            looked_up = table(ids)
            zoo_offload.STAGED_FILLS.decode = None  # the fill keeps what its staging saw
            if staging:
                fills.pop()()
        finally:
            zoo_offload.STAGED_FILLS.fills = zoo_offload.STAGED_FILLS.decode = None
        np.testing.assert_array_equal(_bits(looked_up), _bits(module(ids)))
        table._planes.join()
        expected = [(t.cached_fd if not j else f.fd, 44, zoo_offload.struct.pack("qi4x", f.offset + (i - start) * f.row_bytes, f.row_bytes))
                    for i in ids.tolist()[0] for t, start in zip(table._tables, table._offsets)
                    if start <= i < start + t.rows for j, f in enumerate(t.fields)]
        assert advised == expected if preferred and decode and staging and 2 < misses <= 6 else not any(isinstance(a, tuple) for a in advised)
        assert (sum(reads) > 0, len(advised) > 0) == (pool, not pool), (preferred, decode, staging, misses)
        reads.clear(), advised.clear()


def test_decode_advises_each_quantization_field_where_calibrated(tmp_path, monkeypatch):
    from unsloth_zoo.mlx import nax

    _skip_without_uncached_reads(tmp_path)
    name, module = _table("sharded_quantized")
    monkeypatch.setattr(zoo_offload, "_in_core", lambda *args: True)
    ids = np.array([11, 401, 999, 22, 35, 300, 507, 95, 603])
    for tensor_units, calibrated in ((True, True), (False, True), (True, False), (False, False)):
        monkeypatch.setattr(nax, "_nax_gpu", lambda: tensor_units)
        monkeypatch.setattr(zoo_offload, "_prefers_advised", lambda tables: calibrated)
        model = _lazy_copy(lambda: _holder(name, module), str(tmp_path))
        offload_ple(model, str(tmp_path), 1.0)
        table = _site(model, name)
        for decode, count in ((True, 8), (False, 9), (True, 9)):
            table._cache.ids.fill(-1)
            calls = []
            shards = np.searchsorted(table._offsets[1:], ids[:count], side = "right")
            rows = ids[:count] - table._offsets[shards]
            with monkeypatch.context() as patch:
                patch.setattr(zoo_offload.fcntl, "fcntl", lambda *args: calls.append(args))
                table._read(shards, rows, table._tables[0].buffers(count), decode)
            expected = [(t.store.fd(t._first_path) if not j else f.fd, 44,
                         zoo_offload.struct.pack("qi4x", f.offset + r * f.row_bytes, f.row_bytes))
                        for k, r in zip(shards, rows) for t in [table._tables[k]] for j, f in enumerate(t.fields)]
            assert calls == (expected if calibrated and decode and count > 8 else [])


@pytest.mark.parametrize("field_time, preferred", [(1, True), (3, False)])
def test_small_decode_fills_choose_measured_field_advice(tmp_path, monkeypatch, field_time, preferred):
    name, module = _table("sharded_quantized")
    monkeypatch.setattr(zoo_offload, "_prefers_advised", lambda tables: False)
    model = _lazy_copy(lambda: _holder(name, module), str(tmp_path))
    offload_ple(model, str(tmp_path), 1.0)
    table = _site(model, name)
    clock, advice, times = [0], [], []

    def elapsed():
        times.append(clock[0])
        return clock[0]

    def advise(tables, found, here, planes):
        advice.append(planes)
        return True

    class TimedRows(np.ndarray):
        def __setitem__(self, index, value):
            clock[0] += field_time if advice[-1] else 2
            super().__setitem__(index, value)

    monkeypatch.setattr(zoo_offload, "time", SimpleNamespace(perf_counter = elapsed))
    monkeypatch.setattr(zoo_offload, "_advise_rows", advise)

    def gather(count, decode):
        ids = (np.arange(count) * 97 + 5) % 1000
        shards = np.searchsorted(table._offsets[1:], ids, side = "right")
        rows = ids - table._offsets[shards]
        table._cache.ids.fill(-1)
        buffers = table._tables[0].buffers(count)
        buffers[0] = buffers[0].view(TimedRows)
        table._read(shards, rows, buffers, decode)
        for position, (index, row) in enumerate(zip(shards, rows)):
            for field, buffer in zip(table._tables[index].fields, buffers):
                np.testing.assert_array_equal(buffer[position], field.map[row])

    for count, decode in ((16, False), (8, True), (17, True)):
        gather(count, decode)
    object.__setattr__(table, "_advised_decode", True)
    gather(8, True)
    gather(16, True)
    object.__setattr__(table, "_advised_decode", False)
    assert advice == [False, False, False, False, True] and not times
    advice.clear()
    for _ in range(16):
        gather(16, True)
    assert advice == [False, True, True, False] * 4 and len(times) == 32
    gather(9, True)
    gather(16, True)
    assert advice[-2:] == [preferred, preferred] and len(times) == 32
    for _ in range(46):
        gather(16, True)
    assert len(times) == 32
    field_time = 3 if preferred else 1
    for _ in range(16):
        gather(16, True)
    gather(16, True)
    assert advice[-17:] == [False, True, True, False] * 4 + [not preferred] and len(times) == 64

    def fail_read(*args):
        raise OSError("read failure")

    table._cache.small_advice = zoo_offload._SmallFieldAdvice()
    monkeypatch.setattr(zoo_offload, "_advise_rows", lambda *args: False)
    monkeypatch.setattr(zoo_offload, "read_ranges", fail_read)
    with pytest.raises(OSError, match = "read failure"):
        gather(16, True)
    assert table._cache.small_advice.samples == ([], [])


def test_small_field_advice_ignores_samples_from_an_earlier_period():
    advice = zoo_offload._SmallFieldAdvice()
    planes, period = advice.choose()
    for _ in range(62):
        advice.choose()
    assert advice.choose() == (False, None)
    advice.observe(period, planes, 3)
    assert advice.samples == ([3], [])
    advice.choose()
    advice.observe(period, planes, 4)
    assert advice.samples == ([], [])


@pytest.mark.parametrize("kind", ["dense", "quantized"])
def test_bulk_offload_single_table_first_lookup(tmp_path, monkeypatch, kind):
    name, module = _table(kind)
    model = _lazy_copy(lambda: _holder(name, module), str(tmp_path))
    offload_ple(model, str(tmp_path), 1.0)
    monkeypatch.setattr(zoo_offload, "_STAGED_ROWS", 32)
    ids = mx.arange(100)[None]
    table = _site(model, name)
    np.testing.assert_array_equal(_bits(table(ids)), _bits(module(ids)))
    previous = table._planes
    monkeypatch.setattr(zoo_offload, "_in_core", lambda *args: True)
    np.testing.assert_array_equal(_bits(table(ids + 100)), _bits(module(ids + 100)))
    assert table._planes is previous


def test_bulk_offload_rewarms_evicted_planes_and_keeps_hit_positions(tmp_path, monkeypatch):
    name, module = _table("sharded_quantized")
    model = _lazy_copy(lambda: _holder(name, module), str(tmp_path))
    offload_ple(model, str(tmp_path), 1.0)
    table = _site(model, name)
    monkeypatch.setattr(zoo_offload, "_in_core", lambda *args: False)
    ids = mx.arange(3, 970, 5)[None]
    monkeypatch.setattr(zoo_offload, "_STAGED_ROWS", ids[:, ::4].size)
    table(ids[:, ::4])
    table._planes.join()
    previous = table._planes
    calls, jobs, read = [], [], zoo_offload.read_ranges
    monkeypatch.setattr(zoo_offload, "read_ranges", lambda batch, alongside = (): (jobs.extend(batch), read(batch, alongside)))

    def record(fd, cmd, arg):
        calls.append((fd, cmd, zoo_offload._RADVISORY.unpack(arg)))

    monkeypatch.setattr(zoo_offload.fcntl, "fcntl", record)
    monkeypatch.setattr(zoo_offload.mmap, "PAGESIZE", 16)
    np.testing.assert_array_equal(_bits(table(ids)), _bits(module(ids)))
    assert previous is not table._planes and not table._planes.is_alive()
    expected = []
    for i, row in enumerate(ids[0].tolist()):
        if i % 4:
            shard = np.searchsorted(table._offsets, row, side = "right") - 1
            t = table._tables[shard]
            _, offset = t.fields[0].location(row - table._offsets[shard])
            expected.append((t.cached_fd, zoo_offload._F_RDADVISE, (offset, t.fields[0].row_bytes)))
    assert not jobs and calls == expected

    existing = table._planes
    with monkeypatch.context() as active:
        active.setattr(existing, "is_alive", iter([True, False]).__next__)
        np.testing.assert_array_equal(_bits(table(ids + 3)), _bits(module(ids + 3)))
        assert table._planes is existing and not jobs

    with monkeypatch.context() as failed:
        readv = os.preadv
        start = table._tables[0].fields[1].offset

        def partial(fd, buffers, at):
            if threading.current_thread().name == "unsloth-ple-planes" and at != start:
                return 0
            return readv(fd, buffers, at)

        failed.setattr(os, "preadv", partial)
        np.testing.assert_array_equal(_bits(table(ids + 4)), _bits(module(ids + 4)))
        assert jobs
        jobs.clear()
        table._cache.ids.fill(-1)
        failed.setattr(zoo_offload, "_in_core", lambda *args: True)
        np.testing.assert_array_equal(_bits(table(ids)), _bits(module(ids)))
        assert len(jobs) == ids.size * len(table._tables[0].fields)
    jobs.clear()

    with monkeypatch.context() as small:
        small.setattr(zoo_offload.mmap, "PAGESIZE", 8)
        np.testing.assert_array_equal(_bits(table(ids + 2)), _bits(module(ids + 2)))
        assert jobs
    jobs.clear()

    def unavailable(*args):
        raise OSError

    monkeypatch.setattr(zoo_offload.fcntl, "fcntl", unavailable)
    np.testing.assert_array_equal(_bits(table(ids + 1)), _bits(module(ids + 1)))
    assert jobs


def test_cold_shard_pipeline_preserves_hits_and_fallback(tmp_path, monkeypatch):
    _skip_without_uncached_reads(tmp_path)
    name, module = _table("sharded_quantized")
    model = _lazy_copy(lambda: _holder(name, module), str(tmp_path))
    offload_ple(model, str(tmp_path), 1.0)
    table = _site(model, name)
    ids = mx.arange(int(table._offsets[1]) + 3, 990, 3)[None]
    table(ids[:, ::5])
    table._planes.join()
    monkeypatch.setattr(zoo_offload, "_STAGED_ROWS", 64)
    monkeypatch.setattr(zoo_offload, "_READ_THREADS", 2)
    monkeypatch.setattr(zoo_offload, "_in_core", lambda *args: False)
    monkeypatch.setattr(zoo_offload, "_ram_room", lambda used, *args, **kw: -used)
    commands, warmed = [], []
    warm_planes = zoo_offload._warm_planes

    def warm(tables):
        warmed.append(tables)
        return warm_planes(tables)

    def advise(fd, cmd, span):
        commands.append((fd, *zoo_offload._RADVISORY.unpack(span)))

    monkeypatch.setattr(zoo_offload.fcntl, "fcntl", advise)
    monkeypatch.setattr(zoo_offload, "_warm_planes", warm)
    prior = table._planes
    np.testing.assert_array_equal(_bits(table(ids)), _bits(module(ids)))
    assert table._planes is not prior
    assert warmed == [table._tables[1:]] and table._plane_start == 1
    assert commands and all(width > table._tables[0].fields[0].row_bytes for _, _, width in commands)
    table._planes.join()
    commands.clear()

    # A read reaching before the shards still being warmed widens the warming; one inside them does not.
    for start, widened in ((2, True), (1, False)):
        table._cache.ids.fill(-1)
        busy = SimpleNamespace(is_alive = lambda: True)
        object.__setattr__(table, "_planes", busy)
        object.__setattr__(table, "_plane_start", start)
        np.testing.assert_array_equal(_bits(table(ids)), _bits(module(ids)))
        assert (table._planes is not busy) == widened and table._plane_start == 1
    object.__setattr__(table, "_planes", prior)
    commands.clear()

    with monkeypatch.context() as sparse:
        sparse.setattr(zoo_offload, "_STAGED_ROWS", 8)
        sparse.setattr(zoo_offload.mmap, "PAGESIZE", 128)
        table._cache.ids.fill(-1)
        prior = table._planes
        sparse_ids = mx.array([[int(start) + row for start in table._offsets[:-1] for row in (5, 6)]])
        np.testing.assert_array_equal(_bits(table(sparse_ids)), _bits(module(sparse_ids)))
        assert table._planes is prior
        for shard in table._tables:
            for fd, field in zip([shard.cached_fd, *(f.fd for f in shard.fields[1:])], shard.fields):
                assert (fd, field.offset + 5 * field.row_bytes, 2 * field.row_bytes) in commands
    table._planes.join()
    commands.clear()

    def fail_late(*args):
        advise(*args)
        if len(commands) == 10:
            raise OSError

    drained = []
    wait, read = zoo_offload.wait, zoo_offload.read_ranges

    def drain(tasks):
        wait(tasks)
        drained.extend(tasks)

    def fallback(*args):
        assert drained and all(task.done() for task in drained)
        return read(*args)

    monkeypatch.setattr(zoo_offload, "wait", drain)
    monkeypatch.setattr(zoo_offload, "read_ranges", fallback)
    monkeypatch.setattr(zoo_offload.fcntl, "fcntl", fail_late)
    np.testing.assert_array_equal(_bits(table(ids + 1)), _bits(module(ids + 1)))
    assert len(commands) == 10


def test_prefetched_rows_are_looked_up_from_the_row_cache(tmp_path, monkeypatch):
    _skip_without_uncached_reads(tmp_path)
    monkeypatch.setattr(zoo_offload.sys, "platform", "darwin")
    name, module = _table("sharded_quantized")
    model = _lazy_copy(lambda: _holder(name, module), str(tmp_path))
    offload_ple(model, str(tmp_path), 1.0)
    table, reads, read = _site(model, name), [], zoo_offload.read_ranges
    monkeypatch.setattr(zoo_offload, "read_ranges", lambda jobs, alongside = (): (reads.append(len(jobs)), read(jobs, alongside)))
    monkeypatch.setattr(zoo_offload, "_ADVISED_READS", 0)
    ids = mx.array([[11, 401, 999, 11, 150]])
    table.prefetch(np.asarray(ids).reshape(-1).tolist() + [-1, 10 ** 9])
    assert sum(reads) > 0
    reads.clear()
    np.testing.assert_array_equal(_bits(table(ids)), _bits(module(ids)))
    assert sum(reads) == 0
    many = np.arange(13, 1000, 41)[None, ::-1].repeat(2, axis = 1)
    held, reads[:] = table.prepare(many), []
    np.testing.assert_array_equal(_bits(table.prepared(held, many)), _bits(module(mx.array(many))))
    prefix = many[:, :-2]
    np.testing.assert_array_equal(_bits(table.prepared(held, prefix)), _bits(module(mx.array(prefix))))
    changed = prefix.copy()
    changed[0, -1] += 1
    assert table.prepared(held, changed) is None
    distinct = np.array([[401, 11, 150]])
    np.testing.assert_array_equal(_bits(table.prepared(table.prepare(distinct), distinct)), _bits(module(mx.array(distinct))))
    assert sum(reads) == 0 and table.prepared(held, many[:, ::-1]) is None


def test_offloaded_rows_are_never_loaded(tmp_path):
    rows, dims = 8192, 2048  # 64 MiB of float32
    model = _lazy_copy(lambda: _holder("embed_tokens_per_layer", nn.Embedding(rows, dims)), str(tmp_path))
    site = model.language_model.model
    mx.synchronize()
    mx.clear_cache()
    before = mx.get_active_memory()
    mx.reset_peak_memory()
    offload_ple(model, str(tmp_path), 1.0)
    mx.eval(site.embed_tokens_per_layer(mx.array([[0, rows - 1, 4321]])))
    assert mx.get_peak_memory() - before < rows * dims * 4 // 16
    assert site.embed_tokens_per_layer(mx.zeros((1, 0), mx.int32)).shape == (1, 0, dims)
    for outside in (-1, rows):
        with pytest.raises(IndexError, match = "outside the table"):
            site.embed_tokens_per_layer(mx.array([outside]))


class _TextOnlyVLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = nn.Embedding(16, 8)
        self.vision_tower = nn.Linear(4096, 4096, bias = False)

    def get_input_embeddings(self, input_ids = None, pixel_values = None):
        return self.language_model(input_ids)

    def __call__(self, input_ids):
        return self.get_input_embeddings(input_ids).cumsum(axis = 1)


def test_a_detached_vision_tower_is_never_read(tmp_path):
    from unsloth_zoo.mlx.loader import _detach_vision_modules, _settle_detached_vision

    model = _lazy_copy(_TextOnlyVLM, str(tmp_path))
    mx.synchronize()
    mx.clear_cache()
    before = mx.get_active_memory()
    mx.reset_peak_memory()
    detached = _detach_vision_modules(model)
    mx.eval(model.parameters())
    assert _settle_detached_vision(model, detached) == 4096 * 4096 * 4
    assert mx.get_peak_memory() - before < 4096 * 4096 * 4 // 16
    assert "vision_tower" not in model and model._unsloth_supports_images is False


@pytest.mark.parametrize("cast", [True, False])
def test_offloaded_floats_get_the_load_cast(tmp_path, cast):
    def build():
        model = _holder("embed_tokens_per_layer", nn.QuantizedEmbedding.from_embedding(
            _with_negative_zeros(nn.Embedding(300, 64)), group_size = 32, bits = 4,
        ))
        model.cast_predicate = lambda _key: cast
        return model

    stock = _lazy_copy(build, str(tmp_path))
    offloaded = _lazy_copy(build, str(tmp_path))
    _convert_mlx_dtype(stock, mx.float32)
    report = offload_ple(offloaded, str(tmp_path), 0.5, cast_dtype = mx.float32)
    for ids in ([[5, 299, 150, 149, 0]], [[5, 149, 0]]):  # mixed, then held rows only
        expected = _site(stock, "embed_tokens_per_layer")(mx.array(ids))
        actual = _site(offloaded, "embed_tokens_per_layer")(mx.array(ids))
        assert expected.dtype == actual.dtype == (mx.float32 if cast else mx.bfloat16)
        np.testing.assert_array_equal(_bits(actual), _bits(expected))
    held = _site(offloaded, "embed_tokens_per_layer")._tables[0].held
    assert report["resident_bytes"] == sum(column.nbytes for column in held) > 0


def _moe(lib, dims = 512, hidden = 32, scales = mx.bfloat16, eval = True, quantized = True, experts = 64, v41 = False):
    """64 quantized experts, top-4, from mlx-vlm or mlx-lm SwitchGLU; 512 wide for mlx-vlm decode kernels."""
    switch_layers = pytest.importorskip(f"mlx_{lib}.models.switch_layers")
    mx.random.seed(0)
    block = nn.Module()
    block.top_k = 4
    v41 = v41 and pytest.importorskip("mlx_vlm.models.deepseek_v41.language")
    block.switch_mlp = v41.DeepseekV41SwitchGLU(dims, hidden, experts, activation = v41.DeepseekV41SwiGLU(10.0)) if v41 else switch_layers.SwitchGLU(dims, hidden, experts)
    model = nn.Module()
    model.layers = [block]
    if not quantized:
        return model
    nn.quantize(block, group_size = 32, bits = 4, class_predicate = lambda _, module: hasattr(module, "to_quantized"))
    for name in ("gate_proj", "up_proj", "down_proj"):
        linear = block.switch_mlp[name]
        linear.scales, linear.biases = linear.scales.astype(scales), linear.biases.astype(scales)
    model.train(not eval)
    return model


def _routes(shape, seed, among = 64):
    """Top-4 of 64 experts per position, drawn from the first ``among``."""
    logits = mx.random.normal((*shape, 64), key = mx.random.key(seed))
    logits = mx.where(mx.arange(64) < among, logits + 100, logits)
    return mx.argpartition(logits, kth = -4, axis = -1)[..., -4:]


def _moe_calls(dtype):
    # MoE kernel paths: a disjoint-expert decode block over 8 slots; decode blocks use gather_qmm_rhs once batch x top-k
    # reaches 64; prefill uses it from exactly 4 routes per expert; prefill among 12 experts uses it in a 16-slot table
    # but not with 64 experts.
    disjoint = mx.arange(12, dtype = mx.uint32).reshape(1, 3, 4)
    calls = [(mx.random.normal((1, 3, 512), key = mx.random.key(99)).astype(dtype), disjoint)]
    shapes = [(1, 1, 64), (8, 1, 64), (1, 4, 64), (64, 2, 64), (1, 20, 64), (1, 64, 64), (2, 300, 64), (1, 30, 12), (8, 2, 64)]
    calls += [
        (mx.random.normal((batch, length, 512), key = mx.random.key(i)).astype(dtype), _routes((batch, length), 100 + i, among))
        for i, (batch, length, among) in enumerate(shapes)
    ]
    # gather_qmm_rhs prefill whose rarely routed experts leave a chunk too small for that kernel.
    skewed = mx.concatenate([_routes((1, 290), 7, 12), _routes((1, 10), 8)], axis = 1)
    return calls + [(mx.random.normal((1, 300, 512), key = mx.random.key(9)).astype(dtype), skewed)]


def _verifier_steps(glu, x, indices):
    """Mirrors mlx-vlm's batch-invariant verifier: unsorted up/gate projections, then a down projection."""
    x, indices = mx.expand_dims(x.reshape(-1, x.shape[-1]), (-2, -3)), indices.reshape(-1, 4)
    up = glu.up_proj(x, indices, sorted_indices = False)
    gate = glu.gate_proj(x, indices, sorted_indices = False)
    activated = glu.activation(up, gate)
    down = glu.down_proj(activated, indices, sorted_indices = False)
    return mx.concatenate([down, glu.down_proj(activated * 2, indices, sorted_indices = False)])


@pytest.mark.parametrize("lib", ["vlm", "lm"])
@pytest.mark.parametrize("fraction", [1.0, 0.75, 0.1])
def test_offloaded_experts_match_stock(tmp_path, lib, fraction):
    stock = _lazy_copy(lambda: _moe(lib), str(tmp_path))
    calls = _moe_calls(mx.bfloat16)
    expected = [stock.layers[0].switch_mlp(*call) for call in calls]
    expected += [_verifier_steps(stock.layers[0].switch_mlp, *call) for call in calls[5:7]]
    table_bytes = sum(value.nbytes for _, value in tree_flatten(stock.parameters()))

    model = _lazy_copy(lambda: _moe(lib), str(tmp_path))
    report = offload_experts(model, str(tmp_path), fraction)

    glu = model.layers[0].switch_mlp
    assert isinstance(glu, OffloadSwitchGLU) and not tree_flatten(model.parameters())
    assert report["layers"] == 1 and report["on_disk_bytes"] == table_bytes
    slots = max(8, int(64 * (1 - fraction)))
    assert glu._slots.views is not None
    assert glu._slots.capacity == slots and report["resident_bytes"] == table_bytes * slots // 64
    # Only a downstream expression of each output is kept, while later calls evict its experts.
    actual = [glu(*call) * 1 for call in calls]
    actual += [_verifier_steps(glu, *call) for call in calls[5:7]]
    for got, want in zip(actual, expected):
        assert got.shape == want.shape
        np.testing.assert_array_equal(_bits(got), _bits(want))


@pytest.mark.parametrize("mode, hidden", [("mxfp4", 256), ("affine", 256), ("mxfp4", 7168), ("affine", 7168)])
def test_offloaded_mistral5_experts_match_stock(tmp_path, mode, hidden):
    """omlx's names on disk; at 7168 mlx-vlm splits each expert's down projection in four."""
    language = pytest.importorskip("mlx_vlm.models.mistral5.language")
    from mlx_vlm.models.mistral5.config import TextConfig, from_consolidated

    params = json.loads(json.dumps(MISTRAL5_PARAMS))
    params["moe"].update(num_experts = 64, num_experts_per_tok = 4, expert_hidden_dim = hidden, expert_latent_dim = 128)
    config = TextConfig.from_dict(from_consolidated(params)["text_config"])
    spec = MISTRAL5_EXPERT_FORMATS[mode]
    arrays = _mistral5_experts(params["moe"], spec)
    disk = {f"language_model.model.layers.0.mlp.switch_mlp.{fc.replace('fc', 'w')}.{leaf}": stored for (fc, leaf), (stored, _) in arrays.items()}
    mx.save_safetensors(str(tmp_path / "model.safetensors"), disk)

    def build():
        layer = nn.Module()
        layer.ffn = language.ShortcutMoE(config)
        for (fc, leaf), (_, array) in arrays.items():
            linear = layer.ffn.experts[fc]
            linear[leaf], linear.group_size, linear.bits, linear.mode = array, *spec.values()
        model = _holder("layers", [layer])
        model.eval()
        return model

    calls = []
    for i, (batch, length, among) in enumerate(((1, 1, 64), (1, 4, 64), (20, 2, 64), (1, 10, 64), (1, 12, 12), (1, 30, 64), (2, 100, 64), (1, 100, 12))):
        x = mx.random.normal((batch, length, 128), key = mx.random.key(i)).astype(mx.bfloat16)
        calls.append((x, _routes((batch, length), 100 + i, among), mx.random.uniform(shape = (batch, length, 4), key = mx.random.key(i))))
    for fraction, cast in ((1.0, None), (0.75, None), (0.75, mx.float32)):
        stock = build()
        if cast is not None:
            _convert_mlx_dtype(stock, cast)
        expected = [stock.language_model.model.layers[0].ffn.experts.weighted(*call) for call in calls]
        model = build()
        found = offloadable(model, str(tmp_path), cast_dtype = cast)
        report = offload_experts(model, str(tmp_path), fraction, cast_dtype = cast)
        experts = model.language_model.model.layers[0].ffn.experts
        assert report["on_disk_bytes"] == sum(array.nbytes for array in disk.values())
        assert cast is not None or report["on_disk_bytes"] == found["expert_bytes"]
        assert report["resident_bytes"] == found["expert_bytes"] * (8 if fraction == 1.0 else 16) // 64
        for got, want in zip([experts.weighted(*call) * 1 for call in calls], expected):
            np.testing.assert_array_equal(_bits(got), _bits(want))


@pytest.mark.parametrize("int8", [False, True])
def test_offloaded_experts_take_the_nax_expert_routes(tmp_path, monkeypatch, int8):
    from unsloth_zoo.mlx import inference, nax

    if not nax.nax_available():
        # Stock gather_qmm stands in for both NAX kernels, so the scope logic also runs before M5.
        def stand_in(x, w, scales, biases, indices, bits, token_rows = None, **kwargs):
            rows = x if token_rows is None else x[token_rows]
            return mx.gather_qmm(rows[:, None], w, scales, biases, rhs_indices = indices, transpose = True,
                                 group_size = x.shape[-1] // scales.shape[-1], bits = bits,
                                 sorted_indices = True)[:, 0]

        monkeypatch.setattr(nax, "nax_available", lambda: True)
        monkeypatch.setattr(nax, "gap_open", lambda name: True)
        monkeypatch.setattr(nax, "sorted_gather_qmm", stand_in)
        monkeypatch.setattr(nax, "int8_gather_qmm", stand_in)
        # The int8 check compares against int8-rounded activations, which the stock stand-in does not use.
        monkeypatch.setattr(inference, "_nax_int8_qmm_matches_native", lambda *args, **kwargs: True)
    stock = _lazy_copy(lambda: _moe("lm", hidden = 128), str(tmp_path))
    # Within the slots: too few routes per expert for the full table's sorted kernel, then enough; over the slots.
    calls = [(mx.random.normal((1, n, 512), key = mx.random.key(n)).astype(mx.bfloat16), _routes((1, n), n, among))
             for n, among in ((40, 12), (80, 12), (300, 64))]
    expected = [stock.layers[0].switch_mlp(*call) for call in calls]
    model = _lazy_copy(lambda: _moe("lm", hidden = 128), str(tmp_path))
    offload_experts(model, str(tmp_path), 0.75)
    glu = model.layers[0].switch_mlp
    assert glu._slots.capacity == 16

    tables = []
    name = "int8_gather_qmm" if int8 else "sorted_gather_qmm"
    kernel = getattr(nax, name)
    monkeypatch.setattr(nax, name, lambda *a, **kw: tables.append(a[1].shape[0]) or kernel(*a, **kw))
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *args: True)
    monkeypatch.setattr(nax, "_SORTED_GATHER_ROWS", {4: (4, 1000)})
    monkeypatch.setattr(nax, "_INT8_PREFILL_EXPERT_ROWS", {4: (4, 4)})
    monkeypatch.setattr(nax, "int8_gather_beats_a16", lambda *args: True)
    for verified in ("_NAX_SORTED_GATHER_VERIFIED", "_NAX_INT8_QMM_VERIFIED"):
        monkeypatch.setattr(inference, verified, {})
    with inference.nax_quantized_linear(model, int8):
        assert all(type(p).__name__.startswith("_NaxGather") and isinstance(p, zoo_offload._FullTableKernels)
                   for p in glu.projections())
        got = []
        for call in calls:
            tables.clear()
            got.append(glu(*call))
            # Three projections a call; the slot table's 16 experts, the full table's 64 on a wide layer.
            assert tables == {0: [], 1: [16] * 3, 2: [16] * 12}[len(got) - 1]
        assert glu._wide(read_next = False)
        tables.clear()
        got.append(glu(*calls[2]))
        assert tables == [64] * 3
    # A table the scope's routes were copied to goes native with the slot table's projections.
    assert len(glu.projections()) == 6
    assert not any(type(p).__name__.startswith("_NaxGather") or "_unsloth_nax_sorted_gather" in vars(p)
                   or "_unsloth_nax_int8_prefill" in vars(p) for p in glu.projections())
    glu._narrow()
    # Nested scopes over slot, full and read-ahead tables made before both scopes or inside the inner one, exited in
    # either order: each projection keeps its routes until the last scope holding them exits. The slot gate is left
    # to train, so the routes skip it and its copies, except a full table's made before the scopes (which evaluates).
    def make_tables():
        assert glu._wide(read_next = False)
        made, fill = glu._table()
        fill()
        done = concurrent.futures.Future()
        done.set_result(None)
        object.__setattr__(glu, "_ahead", (done, made))

    routed = lambda: [type(p).__name__.startswith("_NaxGather") and inference._nax_held(p) for p in glu.projections()]
    flagged = lambda: any(name.startswith("_unsloth_nax") for p in glu.projections() for name in vars(p))
    glu._glu.gate_proj.train()
    for before, inner_first in itertools.product((True, False), (True, False)):
        if before:
            make_tables()
        outer, inner = (inference.nax_quantized_linear(model, int8) for _ in range(2))
        outer.__enter__()
        inner.__enter__()
        if not before:
            make_tables()
        pattern = [False, True, True, before, True, True, False, True, True]   # the read-ahead copy trains too
        assert routed() == pattern
        (inner if inner_first else outer).__exit__(None, None, None)
        assert routed() == pattern
        (outer if inner_first else inner).__exit__(None, None, None)
        assert not any(routed()) and not flagged()
        glu._narrow()
        glu._join_ahead()
        assert len(glu.projections()) == 3
    glu._glu.gate_proj.train(False)
    # A table copied in a scope but attached only after its last exit runs stock; a later scope routes it again.
    with inference.nax_quantized_linear(model, int8):
        escaped, fill = glu._table()
        fill()
    object.__setattr__(glu, "_full", escaped)
    tables.clear()
    np.testing.assert_array_equal(_bits(glu(*calls[2])), _bits(expected[2]))
    assert not tables
    with inference.nax_quantized_linear(model, int8):
        assert all(routed())
        glu(*calls[2])
        assert tables == [64] * 3
    assert not any(routed()) and not flagged()
    glu._narrow()
    # A copy of a routed table taken between two scopes' entries is held with it until the last of them exits.
    assert glu._wide(read_next = False)
    outer, inner = (inference.nax_quantized_linear(model, int8) for _ in range(2))
    outer.__enter__()
    copied = copy.copy(glu._full)
    for name in ("gate_proj", "up_proj", "down_proj"):
        setattr(copied, name, copy.copy(getattr(glu._full, name)))
    object.__setattr__(glu, "_full", copied)
    inner.__enter__()
    outer.__exit__(None, None, None)
    assert all(routed())
    inner.__exit__(None, None, None)
    assert not any(routed()) and not flagged()
    glu._narrow()
    # A native copy carrying a stale route flag (copied mid-swap on another thread) is decided afresh.
    stale, fill = glu._table()
    fill()
    for name in ("gate_proj", "up_proj", "down_proj"):
        getattr(stale, name)._unsloth_nax_int8_prefill = True
    object.__setattr__(glu, "_full", stale)
    with inference.nax_quantized_linear(model, False):
        assert all(routed()) and not any("_unsloth_nax_int8_prefill" in vars(p) for p in glu.projections())
    glu._narrow()
    # A copy taken as the last scope exits keeps the routed class without its owner or flags: the next scope routes it.
    with inference.nax_quantized_linear(model, int8):
        routed_class = type(glu._glu.down_proj)
    torn, fill = glu._table()
    fill()
    for name in ("gate_proj", "up_proj", "down_proj"):
        getattr(torn, name).__class__ = routed_class
    object.__setattr__(glu, "_full", torn)
    with inference.nax_quantized_linear(model, int8):
        assert all(routed())
    assert not any(routed()) and not flagged()
    glu._narrow()
    for out, want in zip(got, expected + expected[2:]):
        if int8:
            assert mx.allclose(out, want, rtol = 5e-2, atol = 5e-2).item()
        else:
            np.testing.assert_array_equal(_bits(out), _bits(want))


def test_decode_blocks_follow_the_installed_mlx_vlm(monkeypatch):
    switch_layers = pytest.importorskip("mlx_vlm.models.switch_layers")
    glu = _moe("vlm").layers[0].switch_mlp
    short = mx.zeros((1, 2, 512), mx.bfloat16)
    monkeypatch.setattr(switch_layers, "DECODE_BLOCK_SIZE", 8, raising = False)  # as from 0.7.1
    assert zoo_offload._decode_block(glu, short)
    monkeypatch.delattr(switch_layers, "DECODE_BLOCK_SIZE")  # as before mlx-vlm 0.7.1
    assert not zoo_offload._decode_block(glu, short)


def test_offloaded_experts_run_on_another_thread(tmp_path):
    # Loaded here and generated on a server's request thread, which has its own MLX stream.
    stock = _lazy_copy(lambda: _moe("lm"), str(tmp_path))
    model = _lazy_copy(lambda: _moe("lm"), str(tmp_path))
    offload_experts(model, str(tmp_path), 1.0)
    calls = _moe_calls(mx.bfloat16)[:4]
    expected = [stock.layers[0].switch_mlp(*call) for call in calls]
    mx.eval(calls, expected)
    results = []

    def run():
        with mx.stream(mx.new_stream(mx.gpu)):
            for call in calls:
                out = model.layers[0].switch_mlp(*call)
                mx.eval(out)
                results.append(_bits(out))

    thread = threading.Thread(target = run)
    thread.start()
    thread.join(timeout = 120)
    assert len(results) == len(calls)
    for got, want in zip(results, expected):
        np.testing.assert_array_equal(got, _bits(want))


def test_a_request_threads_lazy_output_does_not_fail_the_next(tmp_path):
    # A prefill drops its last layer's output unevaluated; the next request runs on another thread.
    stock = _lazy_copy(lambda: _moe("lm"), str(tmp_path))
    model = _lazy_copy(lambda: _moe("lm"), str(tmp_path))
    offload_experts(model, str(tmp_path), 0.75)
    glu = model.layers[0].switch_mlp
    calls = _moe_calls(mx.bfloat16)
    expected = [stock.layers[0].switch_mlp(*call) for call in calls[1:4]]
    mx.eval(calls, expected)
    results, errors = [], []

    def run(evaluate, *chosen):
        try:
            with mx.stream(mx.new_stream(mx.gpu)):
                for call in chosen:
                    out = glu(*call)
                    if evaluate:
                        mx.eval(out)
                        results.append(_bits(out))
        except Exception as error:
            errors.append(error)

    misses = []
    for args in ((False, calls[0]), (True, *calls[1:4])):
        misses.append(glu._slots.misses)
        thread = threading.Thread(target = run, args = args)
        thread.start()
        thread.join(timeout = 120)
    assert not errors and len(results) == 3 and glu._slots.misses > misses[1]
    for got, want in zip(results, expected):
        np.testing.assert_array_equal(got, _bits(want))


@pytest.mark.parametrize("v41, apart", [(False, True), (True, True), (True, False), (False, False)])
def test_experts_a_checkpoint_stores_under_other_names(tmp_path, v41, apart):
    stock = _moe("vlm" if v41 else "lm", v41 = v41)
    stacked = dict(tree_flatten(stock.parameters()))
    names = {p: (p, n) for p, n in (("gate_proj", "w1"), ("down_proj", "w2"), ("up_proj", "w3"))} if v41 else {}
    for shard in range(2 if apart else 0):  # an expert's tensors may sit in any shard
        mx.save_safetensors(str(tmp_path / f"model-{shard}.safetensors"), {
            name.replace("switch_mlp.", f"experts.{expert}.").replace(*names.get(name.split(".")[-2], ("", ""))): value[expert]
            for name, value in stacked.items() for expert in range(shard, value.shape[0], 2)
        })
    if not apart:
        mx.save_safetensors(str(tmp_path / "model.safetensors"), {
            prefix + name.replace("switch_mlp.", "experts.").replace(*names.get(name.split(".")[-2], ("", ""))): value
            for name, value in stacked.items() for prefix in ("", "language_model.mtp.0.")
        })
    (tmp_path / "config.json").write_text(json.dumps({"num_experts_per_tok": 4}))
    model = _moe("vlm" if v41 else "lm", v41 = v41).load_weights(list(stacked.items()))
    table_bytes = sum(value.nbytes for value in stacked.values())
    inventory = offload_inventory(str(tmp_path))
    assert (inventory["expert_bytes"], inventory["experts_per_layer"]) == (table_bytes, 64)
    report = offload_experts(model, str(tmp_path), 0.75)
    assert report["layers"] == 1 and report["on_disk_bytes"] == table_bytes
    for x, indices in _moe_calls(mx.bfloat16):  # V4.1's on 3 routes a token, not the layer's top-k
        indices = indices[..., :3] if v41 else indices
        call = (x, indices, mx.random.uniform(shape = indices.shape, key = mx.random.key(indices.size)))[:3 if v41 else 2]
        np.testing.assert_array_equal(_bits(model.layers[0].switch_mlp(*call)), _bits(stock.layers[0].switch_mlp(*call)))


def _qwen3_moe(mlp_only_layers = (), bits = lambda path: 4):
    qwen3_moe = pytest.importorskip("mlx_lm.models.qwen3_moe")
    mx.random.seed(0)
    model = qwen3_moe.Model(qwen3_moe.ModelArgs(
        model_type = "qwen3_moe", hidden_size = 256, num_hidden_layers = 3, intermediate_size = 256,
        num_attention_heads = 4, num_experts = 16, num_experts_per_tok = 4, decoder_sparse_step = 1,
        mlp_only_layers = list(mlp_only_layers), moe_intermediate_size = 64, rms_norm_eps = 1e-6, vocab_size = 512,
        num_key_value_heads = 2, head_dim = 64, rope_theta = 1e6, tie_word_embeddings = False,
        max_position_embeddings = 8192, norm_topk_prob = True,
    ))
    nn.quantize(model, class_predicate = lambda path, module: (type(module).__name__ == "QuantizedSwitchLinear" or hasattr(module, "num_experts"))
                and {"group_size": 32, "bits": bits(path)})
    model.eval()
    return model


@pytest.mark.parametrize("apart", [False, True])
def test_a_wide_prefill_step_runs_layer_by_layer_on_full_tables(tmp_path, monkeypatch, apart):
    # Runs of adjacent experts read in pieces that end mid-expert.
    monkeypatch.setattr(zoo_offload, "_RUN_BYTES", 3000)
    cache_module = pytest.importorskip("mlx_lm.models.cache")
    tokens = mx.random.randint(0, 512, (1, 2 * 2048 + 5), key = mx.random.key(3))
    stock = _lazy_copy(_qwen3_moe, str(tmp_path))
    if apart:  # one tensor per expert, half the experts in each of two shards, with gaps between them
        stacked = mx.load(str(tmp_path / "model.safetensors"))
        os.remove(tmp_path / "model.safetensors")
        for shard in range(2):
            mx.save_safetensors(str(tmp_path / f"model-{shard}.safetensors"), {
                name.replace("switch_mlp.", f"experts.{expert}."): value[expert]
                for name, value in stacked.items() if "switch_mlp." in name for expert in range(shard * 8, shard * 8 + 8)
            } | ({name: value for name, value in stacked.items() if "switch_mlp." not in name} if shard else {}))
    expected_cache = cache_module.make_prompt_cache(stock)
    expected = []
    copy = lambda c: [_bits(a) if isinstance(a, mx.array) else a for _, a in tree_flatten(c.state)]
    for start in range(0, tokens.shape[1], 2048):
        expected.append(stock.model(tokens[:, start:start + 2048], cache = expected_cache))
        mx.eval(expected[-1], [c.state for c in expected_cache])
        if start == 0:
            first = [copy(c) for c in expected_cache]
        if start == 2048:
            second = [copy(c) for c in expected_cache]

    model = _qwen3_moe().load_weights(list(tree_flatten(stock.parameters())))
    offload_experts(model, str(tmp_path), 0.75)
    switches = [layer.mlp.switch_mlp for layer in model.model.layers]
    assert all(isinstance(glu, OffloadSwitchGLU) and (glu._slots.fields[0][2].apart is not None) == apart for glu in switches)
    assert [glu._next for glu in switches] == switches[1:] + [None]
    # Some experts resident first, which the full tables copy from the slots.
    mx.eval(model(tokens[:, :3], cache = cache_module.make_prompt_cache(model)))
    slots = lambda: [(s.misses, s.calls, s.slot_of.tolist(), s.score.tolist()) for s in (glu._slots for glu in switches)]
    before = slots()
    assert all(misses for misses, *_ in before)
    reads, read = [], zoo_offload.read_ranges
    monkeypatch.setattr(zoo_offload, "read_ranges", lambda jobs: (reads.extend(len(view) for *_, view in jobs), read(jobs)))
    tables, table = [], OffloadSwitchGLU._table
    monkeypatch.setattr(OffloadSwitchGLU, "_table", lambda self, spare = None: (made := table(self, spare), tables.append(
        spare is not None and made[0].down_proj["weight"] is spare["down_proj", "weight"]))[0])
    cache = cache_module.make_prompt_cache(model)
    assert zoo_offload.wide_prefill_step(model) == 2048 and zoo_offload.wide_prefill_step(stock) is None
    # Each layer's cache as a 2048-chunked prefill holds it after two chunks.
    with zoo_offload.capture_prefill_rows(4096, copy) as captured:
        hidden = model.model(tokens, cache = cache)
        mx.eval(hidden, [c.state for c in cache])
    assert list(captured) == [id(c) for c in cache]
    # The last layer refilled the first's table, and none is left spare.
    assert tables == [False, False, True] and all(glu._spare is None for glu in switches)
    # Each missing expert read once; adjacent experts of a stacked tensor merged, never those stored apart.
    missing = [(glu._slots.slot_of < 0).sum() for glu in switches]
    rows = [field.row_bytes for _, _, field in switches[0]._slots.fields]
    assert max(reads) <= 3000 and sum(reads) == sum(missing) * sum(rows)
    unmerged = sum(missing) * sum(-(-row // 3000) for row in rows)
    assert len(reads) == unmerged if apart else len(reads) < unmerged
    # Every expert came from a full table: the slots decode uses were left alone.
    assert slots() == before
    assert all(glu._ahead is None and glu._full is None for glu in switches)
    np.testing.assert_array_equal(_bits(hidden), _bits(mx.concatenate(expected, axis = 1)))
    for (_, got), (_, want) in zip(tree_flatten([c.state for c in cache]), tree_flatten([c.state for c in expected_cache]), strict = True):
        np.testing.assert_array_equal(*(_bits(a) if isinstance(a, mx.array) else a for a in (got, want)))
    step = tokens[:, -1:]
    with zoo_offload.capture_prefill_rows(2048, copy) as narrow:
        np.testing.assert_array_equal(_bits(model(step, cache = cache)), _bits(stock(step, cache = expected_cache)))
    assert not narrow
    # A call no wider than a step runs whole and fills a request it ends at.
    with zoo_offload.capture_prefill_rows(2048, copy) as short:
        mx.eval(model.model(tokens[:, :2048], cache = cache_module.make_prompt_cache(model)))
    for request, want in ((captured, second), (short, first)):
        assert len(request) == len(cache)
        for got, held in zip(request.values(), want, strict = True):
            assert all(np.array_equal(a, b) for a, b in zip(got, held, strict = True))
    # Without a causal mask the layer attends to the whole call, which consecutive steps cannot.
    x = stock.model.embed_tokens(tokens)
    layers = (model.model.layers[0], stock.model.layers[0])
    full = mx.ones((x.shape[1], x.shape[1]), dtype = mx.bool_)
    monkeypatch.setattr(type(layers[0]), "_wide_masks", (None, "causal"))
    rotating = lambda: cache_module.RotatingKVCache(2048)
    scores = rotating().make_mask(x.shape[1], return_array = False, window_size = None).astype(mx.float32)  # additive, not kept
    for mask, cache in ((None, cache_module.KVCache), (full, cache_module.KVCache), (full, rotating), (scores, rotating)):
        got, want = (layer(x, mask, cache()) for layer in layers)
        np.testing.assert_array_equal(_bits(got), _bits(want))
    monkeypatch.setattr(model.model.layers[-1], "__class__", type(stock.model.layers[-1]))
    monkeypatch.setattr(model.model.layers[-1], "mlp", stock.model.layers[-1].mlp)
    assert zoo_offload.wide_prefill_step(model) is None  # an unwidened layer runs a call whole


def test_a_failed_wide_pass_leaves_no_table_behind(tmp_path, monkeypatch):
    model = _qwen3_moe().load_weights(list(tree_flatten(_lazy_copy(_qwen3_moe, str(tmp_path)).parameters())))
    offload_experts(model, str(tmp_path), 0.75)
    switches = [layer.mlp.switch_mlp for layer in model.model.layers]
    for glu in switches[:2]:  # a pass aborted after the second layer: the third holds its read-ahead
        assert glu._wide(read_next = True)
        glu._narrow()
    assert switches[2]._ahead is not None
    table = OffloadSwitchGLU._table

    def fail(self, spare = None):
        if self is switches[1]:
            raise MemoryError
        return table(self, spare)

    monkeypatch.setattr(OffloadSwitchGLU, "_table", fail)
    with pytest.raises(MemoryError):
        switches[0]._wide(read_next = True)
    # The retry dropped the stale read-ahead, and its failed read-ahead left the first layer on its slots.
    assert switches[2]._ahead is None and switches[0]._full is None


@pytest.mark.parametrize("window", [None, 2048])  # a rotating cache past its window masks with an array
def test_a_layer_without_a_table_steps_on_its_slots(tmp_path, monkeypatch, window):
    cache_module = pytest.importorskip("mlx_lm.models.cache")
    tokens = mx.random.randint(0, 512, (1, 2 * 2048 + 5), key = mx.random.key(4))
    stock = _lazy_copy(lambda: _qwen3_moe([0]), str(tmp_path))
    expected_cache = cache_module.make_prompt_cache(stock, max_kv_size = window)
    expected = [stock.model(tokens[:, i:i + 2048], cache = expected_cache) for i in range(0, tokens.shape[1], 2048)]
    model = _qwen3_moe([0]).load_weights(list(tree_flatten(stock.parameters())))
    offload_experts(model, str(tmp_path), 0.75)
    dense, cast, _ = model.model.layers
    assert isinstance(dense, zoo_offload._WideLayer) and dense._offload_switch is None
    assert zoo_offload.wide_prefill_step(model) == 2048
    monkeypatch.setattr(cast.mlp.switch_mlp, "_table", lambda spare = None: None)
    cache = cache_module.make_prompt_cache(model, max_kv_size = window)
    np.testing.assert_array_equal(_bits(model.model(tokens, cache = cache)), _bits(mx.concatenate(expected, axis = 1)))
    for (_, got), (_, want) in zip(tree_flatten([c.state for c in cache]), tree_flatten([c.state for c in expected_cache]), strict = True):
        np.testing.assert_array_equal(*(_bits(a) if isinstance(a, mx.array) else a for a in (got, want)))


def test_every_wide_layer_still_takes_its_token_arguments():
    for name, (axes, *_) in zoo_offload._WIDE_LAYERS.items():
        module, _, layer = name.rpartition(".")
        assert {*axes, "cache"} <= set(inspect.signature(getattr(pytest.importorskip(module), layer).__call__).parameters), name
    assert zoo_offload._cache_mask(pytest.importorskip("mlx_lm.models.cache").ArraysCache(2), 4097) is None
    rotary = zoo_offload._token_slice(tuple(mx.arange(6).reshape(1, 6, 1) + shift for shift in (0, 10)), -2, 2, 4)
    assert [part.tolist() for part in rotary] == [[[[2], [3]]], [[[12], [13]]]]


def test_a_spare_table_of_another_layout_is_gone_before_the_next_is_made(tmp_path, monkeypatch):
    build = lambda: _qwen3_moe(bits = lambda path: 4 if ".layers.0." in path else 8)
    model = build().load_weights(list(tree_flatten(_lazy_copy(build, str(tmp_path)).parameters())))
    offload_experts(model, str(tmp_path), 0.75)
    alive, made, table = [], [], OffloadSwitchGLU._table

    def spy(self, spare = None):
        gc.collect()
        alive.append(sum(ref() is not None for ref in made))
        out = table(self, spare)
        made.append(weakref.ref(out[0].down_proj["weight"]))
        return out

    monkeypatch.setattr(OffloadSwitchGLU, "_table", spy)
    tokens = mx.random.randint(0, 512, (1, 2 * 2048 + 5), key = mx.random.key(3))
    mx.eval(model.model(tokens, cache = pytest.importorskip("mlx_lm.models.cache").make_prompt_cache(model)))
    # The 4-bit first layer's table fits neither 8-bit layer: two tables at most, as without reuse.
    assert alive == [0, 1, 1]
    alive.clear()
    switches = [layer.mlp.switch_mlp for layer in model.model.layers]
    switches[0]._wide(read_next = True)
    switches[0]._narrow()
    # A pass aborted after the first layer left the second its read-ahead and a spare: its retry holds neither.
    switches[0]._wide(read_next = True)
    assert alive == [0, 1, 0, 1]


def test_deepseek_v4_blocks_prefill_layer_by_layer(tmp_path):
    v4 = pytest.importorskip("mlx_vlm.models.deepseek_v4.deepseek_v4")
    lm = v4.Model(v4.ModelConfig(vocab_size = 512, hidden_size = 512, moe_intermediate_size = 64, num_hidden_layers = 4, n_routed_experts = 16, head_dim = 64,
        num_attention_heads = 4, q_lora_rank = 64, qk_rope_head_dim = 32, compress_ratios = [0, 4, 128, 0], o_groups = 2, o_lora_rank = 32, index_topk = 64)).language_model.eval()
    # Hash-routed blocks pick experts by token id: distinct ids, distinct experts.
    lm.load_weights([(f"model.layers.{i}.ffn.gate.tid2eid", mx.argsort(mx.random.uniform(shape = (512, 16)), axis = -1)[:, :6]) for i in range(3)], strict = False)
    nn.quantize(lm, group_size = 32, bits = 4, class_predicate = lambda _, module: type(module).__name__ == "SwitchLinear")
    mx.save_safetensors(str(tmp_path / "model.safetensors"), dict(tree_flatten(lm.parameters())))
    tokens = mx.random.randint(0, 512, (1, 2 * 2048 + 5), key = mx.random.key(3))
    expected = [lm.model(tokens[:, i:i + 2048], cache = cache, skip_final_norm = True) for cache in [lm.make_cache()] for i in range(0, tokens.shape[1], 2048)]
    offload_experts(lm, str(tmp_path), 0.75)
    assert zoo_offload.wide_prefill_step(lm) is None  # a call with image rows runs whole
    np.testing.assert_array_equal(_bits(lm.model(tokens, cache = lm.make_cache(), skip_final_norm = True)), _bits(mx.concatenate(expected, axis = 1)))
    assert [block.ffn.switch_mlp._slots.misses for block in lm.model.layers] == [0] * 4  # full tables, the slots untouched


def _large_moe_language_model(family):
    module = pytest.importorskip(f"mlx_vlm.models.{family}.language")
    config = pytest.importorskip(f"mlx_vlm.models.{family}.config")
    if family == "deepseek_v41":
        args = config.ModelConfig(vocab_size = 512, hidden_size = 256, moe_intermediate_size = 64, num_hidden_layers = 6, n_routed_experts = 16, head_dim = 64,
            num_attention_heads = 4, q_lora_rank = 64, qk_rope_head_dim = 32, compress_ratios = [0, 2, 2, 1, 1, 0], kv_source_layer_ids = [1, 3], index_source_layer_ids = [1, 2, 3, 4],
            candidate_source_layer_id = 3, candidate_topk_blocks = 4, candidate_block_size = 8, index_n_heads = 4, index_head_dim = 32, index_topk = 16, o_groups = 2, o_lora_rank = 32,
            sliding_window = 16, engram_layer_ids = [1], engram_num_embeddings = [24832], engram_vocab_size = 4096, engram_n_heads = 2, engram_head_dim = 32,
            engram_compressed_vocab_size = 512, image_token_id = 511)
        lm = module.LanguageModel(args)
        lm.engram_hash = pytest.importorskip("mlx_vlm.models.deepseek_v41.engram").NgramHashState(args, lm.layout, token_map = list(range(512)))
        return lm
    if family == "glm5_next":
        return module.LanguageModel(config.TextConfig(vocab_size = 512, hidden_size = 256, intermediate_size = 256, moe_intermediate_size = 64, num_hidden_layers = 5, first_k_dense_replace = 1,
            num_attention_heads = 4, num_key_value_heads = 4, n_routed_experts = 16, num_experts_per_tok = 4, kv_lora_rank = 32, q_lora_rank = 64, v_head_dim = 32, qk_nope_head_dim = 32,
            index_topk = 16, index_kpool = 4, index_head_dim = 32, index_n_heads = 4, linear_head_dim = 16, linear_num_heads = 4, layer_types = ["linear_attention", "deepseek_sparse_attention"] * 2 + ["linear_attention"],
            indexer_types = ["full", "full", "full", "shared", "full"]))
    return module.LanguageModel(config.TextConfig(vocab_size = 512, hidden_size = 256, intermediate_size = 64, num_hidden_layers = 3, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 32,
        dense_intermediate_size = 64, shared_intermediate_size = 64, num_local_experts = 16, num_experts_per_tok = 4, rotary_dim = 16, max_position_embeddings = 8192, pack_shared_expert = False, moe_layer_freq = [0, 1, 1],
        sparse_attention_config = {"use_sparse_attention": True, "sparse_index_dim": 32, "sparse_num_index_heads": 2, "sparse_topk_blocks": 4, "sparse_block_size": 16,
                                   "sparse_score_type": "max", "sparse_init_block": 0, "sparse_local_block": 1, "sparse_attention_freq": [1, 1, 1], "sparse_disable_index_value": [1, 1, 1]}))


@pytest.mark.parametrize("family", ["deepseek_v41", "glm5_next", "minimax_m3_vl"])
def test_large_moe_layers_prefill_as_chunked_on_full_tables(tmp_path, monkeypatch, family):
    mx.random.seed(0)
    lm = _large_moe_language_model(family).eval()
    nn.quantize(lm, group_size = 32, bits = 4, class_predicate = lambda _, module: type(module).__name__ == "SwitchLinear")
    mx.eval(lm.parameters())
    mx.save_safetensors(str(tmp_path / "model.safetensors"), dict(tree_flatten(lm.parameters())))
    tokens = mx.random.randint(0, 511, (1, 2 * 2048 + 5), key = mx.random.key(3))
    # Hidden states: a wide call's head runs on every row at once, which a chunked prefill's never does.
    forward = (lambda t, c: lm(t, cache = c).logits) if family == "deepseek_v41" else (lambda t, c: lm.model(t, cache = c))
    copy = lambda c: [getattr(c, "offset", None)] + [_bits(a) if isinstance(a, mx.array) else a for _, a in tree_flatten(c.state)]
    expected_cache = lm.make_cache()
    expected = []
    for start in range(0, tokens.shape[1], 2048):
        expected.append(forward(tokens[:, start:start + 2048], expected_cache))
        mx.eval(expected[-1], [c.state for c in expected_cache])
        if start == 0:
            first = [copy(c) for c in expected_cache]
        elif start == 2048:
            boundary = [copy(c) for c in expected_cache]
    report = offload_experts(lm, str(tmp_path), 0.75)
    assert report["layers"], report
    cache = lm.make_cache()
    switches = [module for _, module in lm.named_modules() if isinstance(module, OffloadSwitchGLU)]
    with zoo_offload.capture_prefill_rows(4096, copy) as captured:
        hidden = forward(tokens, cache)
        mx.eval(hidden, [c.state for c in cache])
    assert list(captured) == [id(c) for c in cache]
    for got, want in zip(captured.values(), boundary, strict = True):
        assert all(np.array_equal(a, b) for a, b in zip(got, want, strict = True))
    assert all(glu._slots.misses == 0 for glu in switches)
    assert zoo_offload.wide_prefill_step(lm) == 2048
    np.testing.assert_array_equal(_bits(hidden), _bits(mx.concatenate(expected, axis = 1)))
    for (_, got), (_, want) in zip(tree_flatten([c.state for c in cache]), tree_flatten([c.state for c in expected_cache]), strict = True):
        np.testing.assert_array_equal(*(_bits(a) if isinstance(a, mx.array) else a for a in (got, want)))
    step = tokens[:, -1:]
    np.testing.assert_array_equal(_bits(forward(step, cache)), _bits(forward(step, expected_cache)))
    assert any(glu._slots.misses for glu in switches)
    # A step-wide call runs whole and still captures; a narrow or wide call on that prefix captures at its offset.
    for width in (2048, tokens.shape[1] - 2048):
        short_cache = lm.make_cache()
        for want, part in ((first, tokens[:, :2048]), (boundary, tokens[:, 2048:2048 + width])):
            with zoo_offload.capture_prefill_rows(2048, copy) as short:
                mx.eval(forward(part, short_cache))
            assert list(short) == [id(c) for c in short_cache]
            for got, expect in zip(short.values(), want, strict = True):
                assert all(np.array_equal(a, b) for a, b in zip(got, expect, strict = True))
    if family == "deepseek_v41":
        assert not hasattr(cache[0], "unsloth_wide_steps")
        end = zoo_offload._DeepseekV41Steps.end
        def failing(steps, start):
            if steps.layer == 2 and start:
                raise MemoryError
            return end(steps, start)
        monkeypatch.setattr(zoo_offload._DeepseekV41Steps, "end", failing)
        with pytest.raises(MemoryError):
            forward(tokens, failed := lm.make_cache())
        assert not hasattr(failed[0], "unsloth_wide_steps")
        monkeypatch.setattr(zoo_offload._DeepseekV41Steps, "end", end)
        # A batch cache, even of one row, runs whole.
        batch = lambda: [language.BatchDeepseekV41Cache([language.DeepseekV41Cache(len(lm.layers))])]
        language = pytest.importorskip("mlx_vlm.models.deepseek_v41.language")
        got = forward(tokens, batch())
        monkeypatch.setattr(zoo_offload, "_PREFILL_STEP", tokens.shape[1])
        np.testing.assert_array_equal(_bits(got), _bits(forward(tokens, batch())))


def test_offloaded_experts_are_never_loaded(tmp_path):
    model = _lazy_copy(lambda: _moe("lm", hidden = 512), str(tmp_path))
    table_bytes = sum(value.nbytes for _, value in tree_flatten(model.parameters()))
    mx.synchronize()
    mx.clear_cache()
    before = mx.get_active_memory()
    mx.reset_peak_memory()
    offload_experts(model, str(tmp_path), 1.0)
    mx.eval(model.layers[0].switch_mlp(mx.ones((1, 1, 512), mx.bfloat16), _routes((1, 1), 0)))
    assert mx.get_peak_memory() - before < table_bytes // 4


def test_offloaded_expert_floats_get_the_load_cast(tmp_path):
    # Loaded in training mode and switched to eval afterwards, as generation does.
    stock = _lazy_copy(lambda: _moe("vlm", scales = mx.float16, eval = False), str(tmp_path))
    offloaded = _lazy_copy(lambda: _moe("vlm", scales = mx.float16, eval = False), str(tmp_path))
    _convert_mlx_dtype(stock, mx.bfloat16)
    offload_experts(offloaded, str(tmp_path), 0.75, cast_dtype = mx.bfloat16)
    assert offloaded.layers[0].switch_mlp._slots.views is None
    stock.eval()
    offloaded.eval()
    for x, indices in _moe_calls(mx.bfloat16)[::2]:
        expected = stock.layers[0].switch_mlp(x, indices)
        actual = offloaded.layers[0].switch_mlp(x, indices)
        assert actual.dtype == expected.dtype == mx.bfloat16
        np.testing.assert_array_equal(_bits(actual), _bits(expected))
    assert not offloaded.layers[0].switch_mlp._slots.readers


def test_slot_readers_kept_are_bounded_in_bytes(monkeypatch):
    monkeypatch.setattr(zoo_offload, "_PENDING_BYTES", 1000)
    slots = zoo_offload._ExpertSlots([], 4, 2)
    for _ in range(3):
        slots.read_by(mx.zeros((100,), dtype = mx.float32) + 1)
    assert len(slots.readers) == 0


@pytest.mark.parametrize("v41", [False, True])
def test_deepseek_v41_experts_keep_a_longer_routing_history(tmp_path, v41):
    model = _moe("vlm" if v41 else "lm", v41 = v41)
    mx.save_safetensors(str(tmp_path / "model.safetensors"), dict(tree_flatten(model.parameters())))
    offload_experts(model, str(tmp_path), 0.75)
    slots = zoo_offload._ExpertSlots([], 4, 3, model.layers[0].switch_mlp._slots.decay)
    # Expert 0 routed 4 times 20 calls ago, expert 1 once now: V4.1 keeps 0, the stock rule keeps 1.
    for routes in [[0] * 4] + [[2]] * 18 + [[1], [3]]:
        slots.ensure(np.array(routes), np.unique(routes))
    assert (slots.slot_of[0] >= 0) == v41 and (slots.slot_of[1] >= 0) != v41


def test_concurrent_offloaded_loads_restore_the_cache_limit(monkeypatch):
    # Two loads finishing at once must not both take the cap as the first model's, or the second saves the capped limit as the one to restore.
    import unsloth_zoo.mlx.loader as zoo_loader

    state = {"limit": 8 << 30}
    both_first = threading.Barrier(2, timeout = 1)

    def set_cache_limit(value):
        if value == zoo_loader._OFFLOAD_CACHE_LIMIT:
            try:
                both_first.wait()
            except threading.BrokenBarrierError:
                pass
        state["limit"], old = value, state["limit"]
        return old

    monkeypatch.setattr(mx, "set_cache_limit", set_cache_limit)
    monkeypatch.setattr(zoo_loader, "_offload_cache_cap", {"models": 0, "previous": None, "applied": None})
    models = [type("Model", (), {})() for _ in range(2)]
    threads = [threading.Thread(target = zoo_loader._cap_cache_while_alive, args = (m,)) for m in models]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout = 10)
    assert state["limit"] == zoo_loader._OFFLOAD_CACHE_LIMIT
    del models, threads
    gc.collect()
    assert state["limit"] == 8 << 30


def _parts(ple = None, experts = None):
    return {"ple": ple, "experts": experts}


def test_offload_controls_and_refusals(tmp_path):
    for off in (None, False, 0, "off"):
        assert offload_setting(off) == _parts()
    assert offload_setting(0.25) == _parts(0.25, 0.25)
    assert offload_setting(1) == _parts(1.0, 1.0)
    assert offload_setting("auto") == offload_setting(True) == _parts("auto", "auto")
    assert offload_setting({"experts": 0.5}) == _parts(None, 0.5)
    assert offload_setting(print) is print
    for bad, name in ((1.5, "offload"), (-0.1, "offload"), ("on", "offload"), ("0.5", "offload"), ({"ple": 2}, "offload\\['ple'\\]")):
        with pytest.raises(ValueError, match = name + " must be"):
            offload_setting(bad)
    with pytest.raises(ValueError, match = "'ple' and 'experts'"):
        offload_setting({"expert": 0.5})

    for value in (0.5, {"experts": 0.5}):
        with pytest.raises(ValueError, match = "full_finetuning"):
            FastMLXModel.from_pretrained("unused", full_finetuning = True, offload = value)

    dense = tmp_path / "dense"
    dense.mkdir()
    model = _lazy_copy(lambda: _moe("vlm", quantized = False), str(dense))
    assert offload_experts(model, str(dense), 1.0) == {"layers": 0, "on_disk_bytes": 0, "resident_bytes": 0, "skipped": []}
    top_12 = tmp_path / "top_12"
    top_12.mkdir()
    model = _lazy_copy(lambda: _moe("lm"), str(top_12))
    model.layers[0].top_k = 12  # the slots hold at least one token's routes
    offload_experts(model, str(top_12), 1.0)
    assert model.layers[0].switch_mlp._slots.capacity == 12
    model = _lazy_copy(lambda: _moe("lm"), str(top_12))
    model.layers[0].gate = nn.Module()  # on the router, as GLM-5 and DeepSeek V4 keep it
    model.layers[0].gate.top_k, model.layers[0].top_k = 12, None
    offload_experts(model, str(top_12), 1.0)
    assert model.layers[0].switch_mlp._slots.capacity == 12
    # A planned fraction keeps exactly its whole experts, whatever the float rounding.
    sixty = tmp_path / "sixty"
    sixty.mkdir()
    model = _lazy_copy(lambda: _moe("lm", experts = 60), str(sixty))
    offload_experts(model, str(sixty), (60 - 25) / 60)
    assert model.layers[0].switch_mlp._slots.capacity == 25

    # An offloaded load caps MLX's buffer cache at 1 GiB (keeping a lower limit) while it lives; a load that offloads nothing leaves it alone.
    previous = mx.set_cache_limit(4 << 30)
    try:
        for limit, capped in ((4 << 30, 1 << 30), (512 << 20, 512 << 20)):
            mx.set_cache_limit(limit)
            models = [_lazy_copy(lambda: _moe("lm"), str(top_12)) for _ in range(2)]
            for offloaded in models:
                with warnings.catch_warnings():
                    warnings.simplefilter("error")  # one knob for both: a part it lacks is not news
                    _apply_offload(offloaded, str(top_12), offload_setting(1.0), None, 2048)
            del offloaded
            assert _cache_limit() == capped
            del models[0]
            gc.collect()
            assert _cache_limit() == capped
            del models[0]
            gc.collect()
            assert _cache_limit() == limit
        mx.set_cache_limit(4 << 30)
        ple = _lazy_copy(lambda: _holder("embed_tokens_per_layer", nn.Embedding(16, 8)), str(tmp_path))
        _apply_offload(ple, str(tmp_path), _parts(ple = 1.0), None, 2048)
        assert _cache_limit() == 1 << 30
        del ple
        gc.collect()
        model = _lazy_copy(lambda: _moe("lm", quantized = False), str(dense))
        with pytest.warns(UserWarning, match = "offload is set, but this model has no PLE table or quantized MoE experts"):
            _apply_offload(model, str(dense), offload_setting(1.0), None, 2048)
        assert _cache_limit() == 4 << 30
        # A limit set since the cap, lower or higher, stays when the model goes.
        for newer in (256 << 20, 2 << 30):
            ple = _lazy_copy(lambda: _holder("embed_tokens_per_layer", nn.Embedding(16, 8)), str(tmp_path))
            _apply_offload(ple, str(tmp_path), _parts(ple = 1.0), None, 2048)
            mx.set_cache_limit(newer)
            del ple
            gc.collect()
            assert _cache_limit() == newer
    finally:
        mx.set_cache_limit(previous)

    model = _lazy_copy(lambda: _holder("embed_tokens_per_layer", nn.Embedding(16, 8)), str(tmp_path))
    model.update(tree_map(lambda value: value.astype(mx.bfloat16), model.parameters()))
    report = offload_ple(model, str(tmp_path), 1.0)  # the checkpoint holds float32, the model bf16
    assert report["tables"] == 0 and len(report["skipped"]) == 1
    assert isinstance(_site(model, "embed_tokens_per_layer"), nn.Embedding)

    model = _lazy_copy(lambda: _holder("embed_tokens_per_layer", nn.Embedding(16, 8)), str(tmp_path))
    model._unsloth_offload = {"ple": offload_ple(model, str(tmp_path), 1.0)}
    with pytest.raises(ValueError, match = "inference only"):
        FastMLXModel.get_peft_model(model, r = 8)
    with pytest.raises(ValueError, match = "inference only"):
        _mlx_save_pretrained_merged(model, str(tmp_path / "merged"), tokenizer = object())
    assert not (tmp_path / "merged").exists()


def test_offloadable(tmp_path):
    def build():
        model = _moe("lm")
        model.language_model = _holder(*_table("quantized")).language_model
        return model

    # What it counts is what the offload then takes, and in float32 the bytes the load would hold.
    model = _lazy_copy(build, str(tmp_path))
    found = offloadable(model, str(tmp_path))
    wide = lambda prefix: sum(
        v.size * 4 if mx.issubdtype(v.dtype, mx.floating) else v.nbytes
        for k, v in tree_flatten(model.parameters()) if k.startswith(prefix)
    )
    assert offloadable(model, str(tmp_path), cast_dtype = mx.float32) == {
        **found, "ple_bytes": wide("language_model"), "expert_bytes": wide("layers"),
        "expert_floor_bytes": wide("layers") * 8 // 64, "expert_layer_bytes": wide("layers"),
    }
    assert wide("layers") > found["expert_bytes"]
    ple, experts = (offload(model, str(tmp_path), 1.0) for offload in (offload_ple, offload_experts))
    assert found == {
        "ple_bytes": ple["on_disk_bytes"], "expert_bytes": experts["on_disk_bytes"],
        "expert_floor_bytes": experts["resident_bytes"], "experts_per_layer": 64,
        "expert_layer_bytes": experts["on_disk_bytes"], "ple": None, "experts": None,
    }
    # Experts the offload keeps in memory are not counted, with its reason.
    for change, reason in ((lambda block: delattr(block, "top_k"), "its routing top-k is unknown"),
                           (lambda block: setattr(block, "top_k", 64), "its 64 experts per layer all stay resident")):
        model = _lazy_copy(build, str(tmp_path))
        change(model.layers[0])
        found = offloadable(model, str(tmp_path))
        assert (found["expert_bytes"], found["experts"]) == (0, reason) and found["ple"] is None


def _inventory(ple = 30, experts = 64, floor = 2, per_layer = 64):
    return {
        "total_bytes": 0, "ple_bytes": ple, "expert_bytes": experts, "expert_floor_bytes": floor,
        "experts_per_layer": per_layer, "expert_layer_bytes": 1, "ple": None, "experts": None,
    }


@pytest.fixture
def units(monkeypatch):
    # Arbitrary units: PLE offload's working memory is 1, an expert offload's 2, no margin; experts stay resident while
    # 4096 context tokens (16) fit beside them.
    monkeypatch.setattr(zoo_offload, "_OFFLOAD_CONTEXT", 4096)
    monkeypatch.setattr(zoo_offload, "_PLE_OVERHEAD", 1)
    monkeypatch.setattr(zoo_offload, "_CACHE_CAP", 0)
    monkeypatch.setattr(zoo_offload, "SAFETY_MARGIN", (0, 0))
    return monkeypatch


def _plan(budget, inventory = None, cost = lambda t, step: t // 256 + (step // 2048 - 1) * 4, **kwargs):
    # A unit per 256 tokens of context, 4 more per 2048 tokens of prefill step beyond the first.
    return plan_offload(
        budget = budget, resident = 4, inventory = inventory or _inventory(), context_cost = cost,
        ceiling = 8192, minimum = 1024, **kwargs,
    )


def test_offload_inventory(tmp_path):
    lazy = _lazy_copy(lambda: _moe("lm"), str(tmp_path))
    experts = sum(value.nbytes for _, value in tree_flatten(lazy.parameters()))
    table = mx.zeros((32, 8), mx.bfloat16)
    mx.save_safetensors(str(tmp_path / "extra.safetensors"), {
        "language_model.model.embed_tokens_per_layer.weight": table,
        "model.layers.1.ple_embedding.ngram_embedding.0.weight": table,
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": table[:16],
        **{f"model.language_model.layers.2.ple.ple_embedding.ngram_embedding.{k}": table[:16] for k in ("shard_0.weight", "weight_scale")},
        "language_model.layers.1.engram.embed.weight": table,  # mlx-vlm maps it, never resident
        # the drafter head is never offloaded
        **{f"mtp.layers.0.switch_mlp.{p}.{f}": table for p in ("gate_proj", "up_proj", "down_proj") for f in ("weight", "scales")},
    })
    config = {"text_config": {"num_experts_per_tok": 4}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    inventory = offload_inventory(str(tmp_path))
    assert inventory == {
        "total_bytes": experts + 8 * table.nbytes + 3 * table[:16].nbytes, "ple_bytes": 2 * table.nbytes + table[:16].nbytes, "expert_bytes": experts,
        "expert_floor_bytes": experts * 8 // 64, "experts_per_layer": 64, "expert_layer_bytes": experts,
        "ple": None, "experts": None,
    }
    assert offload_footprint(inventory, 1.0, 0.5) == 5 * experts // 2 + (256 << 20) + (1 << 30)
    # Loaded at four bytes an element, floating-point tensors (bf16 here) double; packed weights do not.
    widened = sum(v.size * 4 if mx.issubdtype(v.dtype, mx.floating) else v.nbytes for _, v in tree_flatten(lazy.parameters()))
    inventory = offload_inventory(str(tmp_path), 4)
    assert (inventory["ple_bytes"], inventory["expert_bytes"]) == (5 * table.nbytes, widened) and widened > experts

    (tmp_path / "config.json").write_text("{}")
    assert offload_inventory(str(tmp_path))["experts"] == "its routing top-k is unknown"
    dense = tmp_path / "dense"
    dense.mkdir()
    _lazy_copy(lambda: _moe("lm", quantized = False), str(dense))
    (dense / "config.json").write_text(json.dumps(config))
    inventory = offload_inventory(str(dense))
    assert inventory["experts"] == "its routed experts are not quantized" and inventory["expert_bytes"] == 0
    assert inventory["ple"] == "the model has no per-layer embedding table"
    # offload_experts keeps experts with global scales in memory, so they are not offloadable.
    scaled = tmp_path / "scaled"
    scaled.mkdir()
    lazy = _lazy_copy(lambda: _moe("lm"), str(scaled))
    up = next(k for k, _ in tree_flatten(lazy.parameters()) if k.endswith("up_proj.weight"))
    mx.save_safetensors(str(scaled / "scale.safetensors"), {up.replace(".weight", ".global_scale"): mx.ones((64,))})
    (scaled / "config.json").write_text(json.dumps(config))
    inventory = offload_inventory(str(scaled))
    assert inventory["experts"] == "its experts have global scales" and inventory["expert_bytes"] == 0
    # A layer counts only with all three projections quantized.
    partial = tmp_path / "partial"
    partial.mkdir()
    mx.save_safetensors(str(partial / "model.safetensors"), {
        k: v for k, v in tree_flatten(lazy.parameters()) if not k.startswith(up.replace("up_proj.weight", "down_proj.s"))
    })
    (partial / "config.json").write_text(json.dumps(config))
    assert offload_inventory(str(partial))["experts"] == "its routed experts are not quantized"


def test_mistral5_offload_is_priced_from_any_config(tmp_path):
    pytest.importorskip("mlx_vlm.models.mistral5")
    stack = mx.zeros((512, 32, 4), mx.uint32)
    text = {"num_key_value_heads": 1, "head_dim": 256, "vocab_size": 8, "hybrid_layer_pattern": "M-MEM*E*-"}
    forms = {  # config, experts' names, cache values a token
        "omlx": ({**text, "num_hidden_layers": 5, "num_experts_per_tok": 10, "index_head_dim": 128}, "mlp.switch_mlp.w", 2 * (2 * 256 + 128)),
        "mlx-vlm": ({**text, "moe": {"num_experts_per_tok": 10}, "dsa": {"head_dim": 128}}, "ffn.experts.fc", 2 * (2 * 256 + 128)),
        "release": (MISTRAL5_PARAMS, None, 2 * 128 + 32),
        "mimo": ({"num_hidden_layers": 2, "num_attention_heads": 2, "head_dim": 8, "hybrid_layer_pattern": [0, 1], "index_head_dim": 4}, None, 2 * 2 * 2 * 8),
    }
    for form, (config, name, values) in forms.items():
        folder = tmp_path / form
        folder.mkdir()
        (folder / ("params.json" if form == "release" else "config.json")).write_text(json.dumps(config))
        assert zoo_offload.context_bytes(str(folder), 1000) - zoo_offload.context_bytes(str(folder), 0) == 2 * 2 * 1000 * values
        if name is not None:
            mx.save_safetensors(str(folder / "model.safetensors"), {
                f"language_model.model.layers.1.{name}{i}.{leaf}": stack for i in (1, 2) for leaf in ("weight", "scales")})
            inventory = offload_inventory(str(folder))
            assert (inventory["experts"], inventory["expert_bytes"], inventory["expert_floor_bytes"]) == (None, 4 * stack.nbytes, 4 * stack.nbytes * 10 // 512)


def test_plan_offload_rule(units):
    assert [zoo_offload.prefill_step_limit(budget=b, resident=4, inventory=_inventory(), context_cost=lambda t, s: 16 + s, context=4096, ple=None, experts=None) for b in (4209, 8306, 16498)] == [4095, 8192, 8192]
    plan = lambda ple, experts, context, step: {"ple": ple, "experts": experts, "context": context, "prefill_step": step}
    # 8192 tokens (32 units) is the ceiling; without offloaded experts the step stays 2048.
    assert _plan(200) == plan(None, None, 8192, 2048)
    assert _plan(4 + 32 + 94) == plan(None, None, 8192, 2048)
    assert _plan(4 + 32 + 93) == plan(1.0, None, 8192, 2048)
    # Experts stay resident (65 with PLE offloaded) while 4096 tokens fit beside them; the context then takes all that is left.
    assert _plan(4 + 65 + 16) == plan(1.0, None, 4096, 2048)
    assert _plan(4 + 65 + 23) == plan(1.0, None, 5888, 2048)
    assert _plan(4 + 65 + 23, _inventory(ple = 4)) == plan(None, None, 5120, 2048)  # the least offload
    # Short of that, experts pay for 4096 tokens in whole experts: 80 - 16 - PLE overhead 1 - expert overhead 2 = 61 of
    # 64 stay at step 2048 (3/2048 per token; 7/4096 at step 4096).
    assert _plan(4 + 65 + 15) == plan(1.0, 3 / 64, 4096, 2048)
    # Whole experts of 4 units each leave slack the context then takes: 24 - (1 + 4 + 2) = 17 units.
    assert _plan(28, _inventory(per_layer = 16)) == plan(1.0, 15 / 16, 4352, 2048)
    assert _plan(4 + 65 + 15, context = 8192) == plan(1.0, 31 / 64, 8192, 8192)  # a pinned context is kept
    # 40 units of room: at step 2048, 24 - 3 = 21 stay (43/2048 per token); at 4096, 17 stay (47/4096: fewer re-read bytes); 8192 is past the context.
    assert _plan(44) == plan(1.0, 47 / 64, 4096, 4096)
    assert _plan(44, prefill_step = 2048) == plan(1.0, 43 / 64, 4096, 2048)
    # The context experts pay for stays within the minimum and the ceiling.
    units.setattr(zoo_offload, "_OFFLOAD_CONTEXT", 512)
    assert _plan(44) == plan(1.0, 31 / 64, 1024, 2048)
    units.setattr(zoo_offload, "_OFFLOAD_CONTEXT", 16384)
    assert _plan(4 + 65 + 15) == plan(1.0, 31 / 64, 8192, 8192)
    units.setattr(zoo_offload, "_OFFLOAD_CONTEXT", 4096)
    # A pinned context keeps its size; with the PLE knob off, experts alone pay; 8192 does not fit.
    assert _plan(4 + 32 + 42, context = 8192, offload = _parts(experts = "auto")) == plan(None, 58 / 64, 8192, 4096)
    assert _plan(40, context = 8192) == plan(None, None, None, None)
    # Nothing fits next to half the room: context drops to what the smallest footprint leaves.
    assert _plan(24, _inventory(floor = 8)) == plan(1.0, 56 / 64, 2304, 2048)
    assert _plan(18, _inventory(floor = 8)) == plan(None, None, None, None)
    # The safety margin, absolute or a fraction of the estimate, comes off the budget first.
    units.setattr(zoo_offload, "SAFETY_MARGIN", (10, 0))
    assert _plan(4 + 32 + 94 + 10) == plan(None, None, 8192, 2048)
    assert _plan(4 + 32 + 94 + 9) == plan(1.0, None, 8192, 2048)
    units.setattr(zoo_offload, "SAFETY_MARGIN", (0, 0.03))
    assert _plan(134) == plan(None, None, 8192, 2048)
    assert _plan(133) == plan(1.0, None, 8192, 2048)
    units.setattr(zoo_offload, "SAFETY_MARGIN", (0, 0))
    # A hand-set fraction is kept; only the auto part and the step are chosen.
    assert _plan(200, offload = _parts("auto", 0.5)) == plan(None, 0.5, 8192, 8192)
    # What a resolved offload holds: PLE rows and experts kept (never under the floor) plus working memory.
    inventory = _inventory()
    assert offload_footprint(inventory, None, None) == 30 + 64
    assert offload_footprint(inventory, 1.0, 0.5) == 1 + 32 + 2
    assert offload_footprint(inventory, 0.5, 1.0) == 15 + 1 + 2 + 2
    assert offload_footprint({**inventory, "ple": "no table", "expert_bytes": 0}, 1.0, 1.0) == 0
    units.setattr(zoo_offload, "_CACHE_CAP", 2); units.setattr(zoo_offload, "_PLE_OVERHEAD", 3)
    assert _plan(44, context = 4096, prefill_step = 2048) == plan(1.0, 45 / 64, 4096, 2048)


def test_context_bytes(tmp_path):
    config = {"num_hidden_layers": 8, "full_attention_interval": 4, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 0}
    (tmp_path / "config.json").write_text(json.dumps({"text_config": config}))
    assert context_bytes(str(tmp_path), 1000) == 2 * 2 * 2 * 64 * 2 * 2 * 1000 + (2 << 30)
    # Omni models keep the decoder's config under the thinker; the talker's is not the one priced.
    talker = {**config, "num_key_value_heads": 64}
    (tmp_path / "config.json").write_text(json.dumps({"talker_config": {"text_config": talker}, "thinker_config": {"text_config": config}}))
    assert context_bytes(str(tmp_path), 1000) == 2 * 2 * 2 * 64 * 2 * 2 * 1000 + (2 << 30)
    (tmp_path / "config.json").write_text(json.dumps({"vision_config": config}))
    with pytest.raises(ValueError, match = "cannot be priced"):
        context_bytes(str(tmp_path), 1000)
    config.update(layer_types = ["sliding_attention", "full_attention", "linear_attention"], sliding_window = 100, vocab_size = 10)
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert context_bytes(str(tmp_path), 1000, 4096) == 2 * 2 * 2 * 64 * 2 * (1000 + 100) + 4 * 4096 * 10 + (2 << 30)


def test_auto_offload(tmp_path, monkeypatch):
    # The rule keeps 4 GiB of margin and reserve, so a small runner's own budget fits nothing.
    device_info = mx.device_info
    monkeypatch.setattr(mx, "device_info", lambda *args: {**device_info(*args), "max_recommended_working_set_size": 64 << 30})
    model = _lazy_copy(lambda: _moe("lm"), str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps({"num_experts_per_tok": 4, "vocab_size": 16, "num_hidden_layers": 2, "num_key_value_heads": 2, "head_dim": 8}))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing to offload, nothing said
        assert _auto_offload(model, str(tmp_path), _parts("auto", "auto"), 4096, mx.bfloat16) == _parts()
    assert model._unsloth_auto_prefill_step == 8192; seen = {}
    monkeypatch.setattr(zoo_offload, "plan_offload", lambda **k: seen.update(k) or {"ple": None, "experts": 0.75, "context": 4096, "prefill_step": 8192})
    with pytest.warns(UserWarning, match = r"offload 'auto' leaves 75% .*fit in .*prefill_step_size.*8192.*'experts' to 'off'"):
        assert _auto_offload(model, str(tmp_path), _parts(0.5, "auto"), 4096, mx.float32) == _parts(0.5, 0.75)
    assert seen["offload"] == _parts(0.5, "auto") and seen["budget"] == 64 << 30 and seen["prefill_step"] == 2048 and model._unsloth_auto_prefill_step == 8192
    # The checkpoint's size and what this model can offload, at the dtype the load converts to.
    assert seen["inventory"] == {**offload_inventory(str(tmp_path), 4), **offloadable(model, str(tmp_path), cast_dtype = mx.float32)}
    assert seen["inventory"]["expert_bytes"] > offloadable(model, str(tmp_path))["expert_bytes"]
    assert seen["context_cost"](1000, 4096) == context_bytes(str(tmp_path), 1000, 4096, 4)
    monkeypatch.setattr(zoo_offload, "plan_offload", lambda **_: {"ple": None, "experts": None, "context": None, "prefill_step": None})
    with pytest.warns(UserWarning) as record:  # all that can go to disk does; there is no PLE table
        assert _auto_offload(model, str(tmp_path), _parts("auto", "auto"), 4096, mx.bfloat16) == _parts(None, 1.0)
    said = [str(w.message) for w in record]
    assert len(said) == 2 and "do not fit" in said[0] and "leaves 100%" in said[1] and "fit in" not in said[1]

    monkeypatch.setattr(zoo_offload, "plan_offload", lambda **k: seen.update(k) or {"ple": None, "experts": None, "context": 4096, "prefill_step": 2048})
    del model.layers[0].top_k  # the experts this model's offload keeps, the headers alone would count
    assert _auto_offload(model, str(tmp_path), _parts(None, "auto"), 4096, mx.bfloat16) == _parts()
    assert seen["inventory"]["expert_bytes"] == 0 < offload_inventory(str(tmp_path))["expert_bytes"]
    (tmp_path / "config.json").write_text(json.dumps({"num_experts_per_tok": 4}))  # a context it cannot price
    with pytest.warns(UserWarning, match = "cannot be priced. .*'auto' stays off"):
        assert _auto_offload(model, str(tmp_path), _parts(0.5, "auto"), 4096, mx.bfloat16) == _parts(0.5)

    # A caller's own plan decides in place of the rule, with the downloaded checkpoint.
    monkeypatch.setattr(zoo_offload, "plan_offload", None)
    asked = []
    fresh = _lazy_copy(lambda: _moe("lm"), str(tmp_path))
    _apply_offload(fresh, str(tmp_path), lambda *a: asked.append(a) or {"experts": 0.75}, None, 4096)
    assert asked == [(str(tmp_path),)] and set(fresh._unsloth_offload) == {"experts"}
    # What it leaves "auto" goes to the rule, which here cannot price the context.
    with pytest.warns(UserWarning, match = "cannot be priced. .*'auto' stays off"):
        _apply_offload(_lazy_copy(lambda: _moe("lm"), str(tmp_path)), str(tmp_path), lambda _: "auto", None, 4096)

    setting = _parts("auto", 0.5)
    assert _settle_offload(setting, False, "refused") is setting
    assert _settle_offload(_parts("auto"), True, "refused") == _settle_offload(print, True, "refused") == _parts()
    with pytest.raises(ValueError, match = "refused"):
        _settle_offload(setting, True, "refused")
