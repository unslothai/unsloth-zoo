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

"""A 16-bit merged save of a MoE repository that stores one tensor per expert in FP8 or NVFP4. Plain Transformers must
load it with every weight in place. Gemma 4 has no converter for per-expert names, so its save must hold stacks."""

import copy
import json
import os
import re
import subprocess
import sys

import pytest
import torch
import transformers
from safetensors import safe_open
from safetensors.torch import load_file, save_file

import _merge_e2e_helpers as H
from test_cpu_compressed_tensors_merged_save import _KINDS

needs_v5 = pytest.mark.skipif(int(transformers.__version__.split(".")[0]) < 5,
                              reason = "Transformers 4 has one module per expert and no Gemma 4")
IDS = [[5, 9, 33, 70, 2, 11, 64, 8, 19, 77, 45, 6]]
_TEXT = dict(vocab_size = 96, hidden_size = 64, intermediate_size = 64, moe_intermediate_size = 32, num_hidden_layers = 2,
             num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16, max_position_embeddings = 64,
             num_experts_per_tok = 2, num_experts = 12, tie_word_embeddings = False, initializer_range = 0.1)
_DEEPSEEK = dict(n_routed_experts = 12, n_shared_experts = 1, n_group = 1, topk_group = 1, first_k_dense_replace = 0)
_MLA = dict(_DEEPSEEK, num_key_value_heads = 4, q_lora_rank = 32, kv_lora_rank = 32, qk_rope_head_dim = 8,
            v_head_dim = 16, qk_nope_head_dim = 8)
_FULL = ["full_attention"] * 2
# The models of our MoE repositories with one tensor per expert: model_type, class, config of the text part.
_MODELS = {
    "gemma4": ("Gemma4ForConditionalGeneration", dict(
        enable_moe_block = True, top_k_experts = 2, layer_types = ["sliding_attention", "full_attention"],
        global_head_dim = 16, num_global_key_value_heads = 2, hidden_size_per_layer_input = 0, num_kv_shared_layers = 0,
        final_logit_softcapping = None)),
    "qwen3_moe": ("Qwen3MoeForCausalLM", {}),
    "qwen3_next": ("Qwen3NextForCausalLM", dict(layer_types = _FULL, shared_expert_intermediate_size = 32)),
    "qwen3_5_moe": ("Qwen3_5MoeForConditionalGeneration", dict(layer_types = _FULL, shared_expert_intermediate_size = 32)),
    "qwen4_moe": ("Qwen4MoeForConditionalGeneration", dict(layer_types = _FULL, shared_expert_intermediate_size = 32)),
    "qwen4_exp": ("Qwen4ExpForConditionalGeneration", dict(
        layer_types = ["linear_attention", "full_attention"], shared_expert_intermediate_size = 32, hc_count = 2,
        hc_lowrank = 16, linear_conv_kernel_dim = 4, linear_key_head_dim = 16, linear_value_head_dim = 16,
        linear_num_key_heads = 2, linear_num_value_heads = 4, indexer_head_dim = 16, indexer_n_heads = 2,
        indexer_kv_heads = 1, indexer_budget = 8, indexer_compress_ratio = 4)),
    "glm4_moe": ("Glm4MoeForCausalLM", _DEEPSEEK),
    "glm4_moe_lite": ("Glm4MoeLiteForCausalLM", _MLA),
    "glm4v_moe": ("Glm4vMoeForConditionalGeneration", dict(_DEEPSEEK, rope_parameters = {
        "rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5, "mrope_section": [1, 1, 2]})),
    "glm_moe_dsa": ("GlmMoeDsaForCausalLM", _MLA),
}
_VISION = dict(depth = 1, num_hidden_layers = 1, hidden_size = 32, intermediate_size = 32, num_heads = 2,
               num_attention_heads = 2, num_key_value_heads = 2, head_dim = 16, out_hidden_size = 64,
               deepstack_visual_indexes = [])


def _pack_block_fp8(weight):
    """DeepSeek's and Qwen's own FP8: the scale of a 128 x 128 block is named weight_scale_inv and multiplies."""
    scale = (weight.abs().max() / 448).reshape(1, 1)
    codes = (weight / scale).to(torch.float8_e4m3fn)
    return {"weight": codes, "weight_scale_inv": scale}, codes.float() * scale


def _build(family):
    name, text = _MODELS[family]
    try:
        config = transformers.AutoConfig.for_model(family)
        model_class = getattr(transformers, name)
    except (ValueError, KeyError, AttributeError):
        pytest.skip(f"this transformers has no {family}")
    text = {**_TEXT, **text}
    if family == "gemma4":
        text["num_experts_per_tok"] = 2
    if hasattr(config, "text_config"):
        parts = {"text_config": dict(text, model_type = config.text_config.model_type)}
        if getattr(config, "vision_config", None) is not None:
            known = config.vision_config.to_dict()
            parts["vision_config"] = {**known, **{k: v for k, v in _VISION.items() if k in known}}
        for part in ("audio_config",):
            if hasattr(config, part):
                parts[part] = None
        config = type(config)(**parts, tie_word_embeddings = False)
    else:
        config = type(config)(**text)
    torch.manual_seed(0)
    model = model_class(config).to(torch.bfloat16).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if ".experts." in name:
                param.normal_(std = 0.1)
    return model


def _quantized(model, folder, kind, shards):
    """`model` in the layout of our repositories, one FP8 or NVFP4 tensor per expert. The model gets the decoded weights;
    returns the names of its 16-bit save."""
    dense = f"{folder}/dense"
    model.save_pretrained(dense)
    with open(f"{dense}/config.json") as f:
        config = json.load(f)
    if kind == "block_fp8":
        pack = _pack_block_fp8
        quant = {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128], "activation_scheme": "dynamic"}
    else:
        pack, fmt, weights = _KINDS[kind]
        quant = {"quant_method": "compressed-tensors", "format": fmt, "quantization_status": "compressed", "ignore": ["lm_head"],
                 "config_groups": {"group_0": {"format": fmt, "targets": ["Linear"], "weights": weights}}}
    config["quantization_config"] = quant
    folder = f"{folder}/quantized"
    os.makedirs(folder)
    with open(f"{folder}/config.json", "w") as f:
        json.dump(config, f)

    params, stored = dict(model.named_parameters()), {}

    def add(name, weight):
        state, plain = pack(weight.float().contiguous())
        stored.update({f"{name}.{k}": v.contiguous() for k, v in state.items()})
        return plain

    with torch.no_grad():
        for key, value in H.read_safetensors_dir(dense).items():
            if ".experts." not in key:
                stored[key] = value
        for name, param in params.items():
            stack = re.fullmatch(r"(.+\.experts)\.(gate_up_proj|down_proj)", name)
            if stack is not None:
                projs = ("gate_proj", "up_proj") if stack[2] == "gate_up_proj" else ("down_proj",)
                for e in range(param.shape[0]):
                    param[e] = torch.cat([add(f"{stack[1]}.{e}.{proj}", w) for proj, w in zip(projs, param[e].chunk(len(projs)))])
            elif re.search(r"\.experts\.\d+\.\w+_proj\.weight$", name):
                param.copy_(add(name[: -len(".weight")], param))
    assert any(".experts.11." in key for key in stored)
    keys, metadata = sorted(stored), {"format": "pt"}
    if shards == 1:
        save_file(stored, f"{folder}/model.safetensors", metadata = metadata)
        return set(H.read_safetensors_dir(dense))
    names = [f"model-{i + 1:05}-of-{shards:05}.safetensors" for i in range(shards)]
    where = {key: names[i * shards // len(keys)] for i, key in enumerate(keys)}
    for name in names:
        save_file({k: stored[k] for k in keys if where[k] == name}, f"{folder}/{name}", metadata = metadata)
    with open(f"{folder}/model.safetensors.index.json", "w") as f:
        json.dump({"metadata": {}, "weight_map": where}, f)
    return set(H.read_safetensors_dir(dense))


_PLAIN = """
import sys, torch, transformers
folder, name, ids = sys.argv[1], sys.argv[2], eval(sys.argv[3])
model, report = getattr(transformers, name).from_pretrained(folder, dtype = torch.bfloat16, output_loading_info = True)
assert not {"unsloth", "unsloth_zoo"} & set(sys.modules)
weights = {n: p.data for n, p in model.named_parameters()}
with torch.no_grad(): logits = model.eval().float()(input_ids = torch.tensor(ids)).logits
torch.save({"logits": logits, "weights": weights, "missing": sorted(report["missing_keys"]), "unexpected": sorted(report["unexpected_keys"])}, folder + "/plain.pt")
"""


def _plain_reload(folder, name):
    """Loading report and logits of the saved folder in Transformers without Unsloth."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    extra = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and not os.path.isdir(f"{p}/unsloth_zoo") and not os.path.isdir(f"{p}/unsloth")]
    env["PYTHONPATH"] = os.pathsep.join(extra)
    run = subprocess.run([sys.executable, "-c", _PLAIN, folder, name, repr(IDS)], env = env, cwd = folder, text = True,
                         stdout = subprocess.PIPE, stderr = subprocess.STDOUT)
    assert run.returncode == 0, run.stdout[-3000:]
    return torch.load(f"{folder}/plain.pt")


def _case(family, kind, shards, scenario, tmp_path, grow = 0, reload = True):
    H.set_offline_cpu_env()
    model = _build(family)
    names = _quantized(model, str(tmp_path), kind, shards)
    from peft import LoraConfig, get_peft_model
    if grow:
        torch.manual_seed(2)
        model.resize_token_embeddings(_TEXT["vocab_size"] + grow)
    stacks = [n for n, p in model.named_parameters() if re.search(r"\.experts\.(gate_up_proj|down_proj)$", n)]
    linears = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and re.search(r"\.experts\.\d+\.\w+_proj$", n)]
    attention = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and re.search(r"layers\.\d+\.self_attn\.\w+_proj$", n)
                 and "vision" not in n and "visual" not in n]
    kwargs = {"target_modules": attention if scenario == "attention" else attention + linears}
    if scenario == "experts" and stacks:
        kwargs["target_parameters"] = stacks
    peft_model = get_peft_model(model, LoraConfig(r = 4, lora_alpha = 8, **kwargs))
    torch.manual_seed(1)
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if ".lora_" in name:
                param.normal_(std = 0.05)
        # float32: in bf16 a CPU without AVX512 rounds enough to send a token to other experts of this tiny model.
        twin = copy.deepcopy(peft_model).eval().float()
        want = twin(input_ids = torch.tensor(IDS)).logits
        with twin.disable_adapter():
            base = twin(input_ids = torch.tensor(IDS)).logits
        del twin
    out = str(tmp_path / "merged")
    H.run_merge(peft_model, str(tmp_path / "quantized"), out, save_dtype = torch.bfloat16)
    if not reload: return out
    written, index = set(H.read_safetensors_dir(out)), H.read_index(out)
    assert (index is None) == (shards == 1)
    if index is not None:
        assert set(index["weight_map"]) == written
    merged = {n: p.data for n, p in peft_model.merge_and_unload().named_parameters()}
    return names, written, want, base, merged, _plain_reload(out, _MODELS[family][0])


def _distance(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp(min = 1e-12)).item()


def _check(merged, plain):
    """Plain Transformers found every weight, and each is what PEFT's own merge gives."""
    assert not plain["missing"] and not plain["unexpected"], (plain["missing"][:4], plain["unexpected"][:4])
    assert set(plain["weights"]) == set(merged) and sum(".experts." in name for name in merged) >= 2
    far = {name: _distance(plain["weights"][name], weight) for name, weight in merged.items()}
    assert max(far.values()) < 0.01, sorted(far.items(), key = lambda x: -x[1])[:4]


@needs_v5
@pytest.mark.parametrize("scenario", ["experts", "attention"])
@pytest.mark.parametrize("shards", [1, 3])
@pytest.mark.parametrize("kind", ["nvfp4", "fp8"])
def test_gemma4_experts_are_saved_as_stacks(tmp_path, kind, shards, scenario):
    names, written, want, base, merged, plain = _case("gemma4", kind, shards, scenario, tmp_path)
    assert written == names and not any(".experts.0." in key for key in written)
    _check(merged, plain)
    assert _distance(plain["logits"], want) < 0.05 and _distance(want, base) > 0.2


@needs_v5
@pytest.mark.parametrize("scenario", ["experts", "attention"])
def test_a_shard_with_whole_stacks_is_written_once(tmp_path, monkeypatch, scenario):
    """The decoded experts go straight into the stacks, and the file is the one the second pass would give."""
    from unsloth_zoo import expert_stacks, saving_utils
    written = []
    write = expert_stacks._write
    monkeypatch.setattr(expert_stacks, "_write", lambda *args: written.append(args[1]) or write(*args))
    (tmp_path / "once").mkdir(), (tmp_path / "twice").mkdir()
    once = _case("gemma4", "nvfp4", 1, scenario, tmp_path / "once")
    assert not written and once[1] == once[0]
    monkeypatch.setattr(saving_utils, "stacked_layout", lambda *args: None)
    _case("gemma4", "nvfp4", 1, scenario, tmp_path / "twice")
    assert written == ["model.safetensors"]
    files = [(tmp_path / run / "merged" / "model.safetensors").read_bytes() for run in ("once", "twice")]
    assert files[0] == files[1]


@needs_v5
@pytest.mark.parametrize("family, kind, shards, grow", [
    ("gemma4", "nvfp4", 1, 0), ("gemma4", "fp8", 3, 0), ("gemma4", "nvfp4", 1, 8),
    ("qwen3_moe", "block_fp8", 1, 0), ("qwen3_moe", "nvfp4", 4, 0),
])
def test_an_expert_lora_is_merged_while_the_shard_is_decoded(tmp_path, monkeypatch, family, kind, shards, grow):
    """One pass where a shard holds its scales and stacks, else two: the files are the same."""
    from unsloth_zoo import saving_utils
    decoded, in_place = [], []
    decode, shard = saving_utils._fp8_shard_decoder, saving_utils._InPlaceShard
    monkeypatch.setattr(saving_utils, "_fp8_shard_decoder", lambda *args, **kwargs: decoded.append(args[1]) or decode(*args, **kwargs))
    monkeypatch.setattr(saving_utils, "_InPlaceShard", lambda *args, **kwargs: in_place.append(1) or shard(*args, **kwargs))
    files = []
    for run in ("1", "0"):
        monkeypatch.setenv("UNSLOTH_MERGE_SINGLE_PASS", run)
        decoded.clear(), in_place.clear()
        (tmp_path / run).mkdir()
        out = _case(family, kind, shards, "experts", tmp_path / run, grow = grow, reload = False)
        assert len(decoded) == shards
        # Overwritten after they were decoded: all of them without the single pass, else those that share a stack or a scale.
        assert len(in_place) == shards if run == "0" else len(in_place) < shards or (family, shards) == ("gemma4", 3)
        files.append({name: open(os.path.join(out, name), "rb").read() for name in sorted(os.listdir(out))})
    assert files[0] == files[1] and sum(name.endswith(".safetensors") for name in files[0]) == shards


@needs_v5
def test_which_shards_take_the_stacks_right_away():
    from unsloth_zoo.expert_stacks import stacked_layout

    def model(transposed = False):
        experts = torch.nn.Module()
        for name, (e, rows, columns) in {"gate_up_proj": (3, 4, 5), "down_proj": (3, 5, 2)}.items():
            experts.register_parameter(name, torch.nn.Parameter(torch.empty(e, *((columns, rows) if transposed else (rows, columns)))))
        out = torch.nn.Module()
        out.experts = experts
        return out

    header, offset = {"__metadata__": {"format": "pt"}, "norm.weight": {"dtype": "BF16", "shape": [5], "data_offsets": [0, 10]}}, 10
    for e in range(3):
        for proj, shape in (("down_proj", [5, 2]), ("gate_proj", [2, 5]), ("up_proj", [2, 5])):
            header[f"layers.0.experts.{e}.{proj}.weight"] = {"dtype": "BF16", "shape": shape, "data_offsets": [offset, offset + 20]}
            offset += 20
    out, offsets, end = stacked_layout(header, model(), ["layers.1.experts.0.up_proj.weight"])
    assert list(out) == ["__metadata__", "norm.weight", "layers.0.experts.gate_up_proj", "layers.0.experts.down_proj"]
    assert end == offset and out["layers.0.experts.gate_up_proj"] == {"dtype": "BF16", "shape": [3, 4, 5], "data_offsets": [10, 130]}
    assert [offsets[f"layers.0.experts.{e}.{p}.weight"] for e in range(3) for p in ("gate_proj", "up_proj", "down_proj")] == \
        [10, 30, 130, 50, 70, 150, 90, 110, 170]
    # Not one after the other, in another shard too, or not all there: left to stack_per_expert_weights.
    assert stacked_layout(header, model(transposed = True)) is None
    assert stacked_layout(header, model(), ["layers.0.experts.3.up_proj.weight"]) is None
    assert stacked_layout({k: v for k, v in header.items() if ".1.up_proj" not in k}, model()) is None
    assert stacked_layout({"norm.weight": header["norm.weight"]}, model()) is None


@needs_v5
@pytest.mark.parametrize("family", [f for f in _MODELS if f != "gemma4"])
def test_other_models_load_what_is_written(tmp_path, family):
    kind = "nvfp4" if family in ("qwen3_5_moe", "glm4_moe_lite") else "block_fp8"  # as our repositories
    _check(*_case(family, kind, 1, "experts", tmp_path)[-2:])


@needs_v5
@pytest.mark.parametrize("transposed", [False, True])
def test_a_stack_is_copied_expert_by_expert(tmp_path, monkeypatch, transposed):
    """gpt-oss's (experts, columns, rows) as well as the usual (experts, rows, columns), over two shards."""
    from unsloth_zoo import expert_stacks
    from unsloth_zoo.expert_stacks import stack_per_expert_weights

    class Experts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            shapes = {"gate_up_proj": (12, 6, 10), "down_proj": (12, 10, 3)}
            for name, (e, rows, columns) in shapes.items():
                self.register_parameter(name, torch.nn.Parameter(
                    torch.empty(e, columns, rows) if transposed else torch.empty(e, rows, columns)))

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = Experts()

    shape = {"gate_proj": (3, 10), "up_proj": (3, 10), "down_proj": (10, 3)}
    weights = {f"layers.0.experts.{e}.{proj}.weight": torch.randn(s).to(torch.bfloat16)
               for e in range(12) for proj, s in shape.items()}
    other, files = {"norm.weight": torch.arange(5)}, ["a.safetensors", "b.safetensors"]
    first = dict(list(weights.items())[:17])
    save_file(first, str(tmp_path / files[0]))
    save_file({**{k: v for k, v in weights.items() if k not in first}, **other}, str(tmp_path / files[1]))
    write = expert_stacks._write

    def one_shard_at_a_time(*args):
        assert sorted(os.listdir(tmp_path)) == files
        return write(*args)

    monkeypatch.setattr(expert_stacks, "_write", one_shard_at_a_time)
    keys = stack_per_expert_weights(str(tmp_path), files, Model())
    assert set(keys) == set(files) and sorted(os.listdir(tmp_path)) == files
    got = {**load_file(str(tmp_path / files[0])), **load_file(str(tmp_path / files[1]))}
    assert set(got) == {"layers.0.experts.gate_up_proj", "layers.0.experts.down_proj", "norm.weight"}
    pick = lambda e, proj: weights[f"layers.0.experts.{e}.{proj}.weight"]
    gate_up = torch.stack([torch.cat([pick(e, "gate_proj"), pick(e, "up_proj")]) for e in range(12)])
    down = torch.stack([pick(e, "down_proj") for e in range(12)])
    assert torch.equal(got["layers.0.experts.gate_up_proj"], gate_up.transpose(1, 2) if transposed else gate_up)
    assert torch.equal(got["layers.0.experts.down_proj"], down.transpose(1, 2) if transposed else down)
    assert torch.equal(got["norm.weight"], other["norm.weight"])

    missing = {k: v for k, v in weights.items() if k != "layers.0.experts.4.up_proj.weight"}
    save_file(missing, str(tmp_path / "c.safetensors"))
    with pytest.raises(RuntimeError, match = "not all there"):
        stack_per_expert_weights(str(tmp_path), ["c.safetensors"], Model())
    with safe_open(str(tmp_path / "c.safetensors"), framework = "pt") as f:
        assert set(f.keys()) == set(missing)


def test_models_that_read_per_expert_names_keep_them(tmp_path):
    from unsloth_zoo.expert_stacks import stack_per_expert_weights

    H.set_offline_cpu_env()
    model = H.build_and_save_base(H.make_spec("qwen3_moe"), str(tmp_path), dtype = torch.bfloat16)
    keys = set(load_file(str(tmp_path / "model.safetensors")))
    assert any(".experts.0." in key for key in keys)
    assert stack_per_expert_weights(str(tmp_path), ["model.safetensors"], model) == {}


@needs_v5
def test_a_save_that_would_load_random_experts_stops(tmp_path, monkeypatch):
    from unsloth_zoo import saving_utils

    monkeypatch.setattr(saving_utils, "stack_per_expert_weights", lambda *args: {})
    monkeypatch.setattr(saving_utils, "stacked_layout", lambda *args: None)
    with pytest.raises(RuntimeError, match = r"random numbers, for example .*experts\.down_proj.*Save the LoRA adapter"):
        _case("gemma4", "nvfp4", 1, "experts", tmp_path)


def test_a_part_the_checkpoint_never_had_is_no_reason_to_stop():
    from unsloth_zoo.saved_names import names_transformers_cannot_read

    H.set_offline_cpu_env()
    model = _build("qwen3_moe")
    names = set(model.state_dict())
    assert names_transformers_cannot_read(names, model) == ([], [])
    assert names_transformers_cannot_read({n for n in names if not n.startswith("lm_head")}, model) == ([], [])


@needs_v5
def test_doubtful_names_do_not_stop_a_save(monkeypatch):
    from transformers import conversion_mapping
    from transformers.core_model_loading import Chunk, WeightConverter
    from unsloth_zoo.saved_names import names_transformers_cannot_read as check

    H.set_offline_cpu_env()
    model = _build("qwen3_moe")
    names = set(model.state_dict())
    norm, attention = "model.layers.0.input_layernorm.weight", "model.layers.0.self_attn"
    # absent, beside leftovers of other weights
    assert check(names - {norm} | {f"{attention}.rotary_emb.inv_freq", "model.layers.0.input_layernorm.kv_scale"}, model) == ([], [])
    # the same weight under another name
    assert check(names - {norm} | {f"{norm}_packed"}, model) == ([norm], [f"{norm}_packed"])
    # what the model itself says may be absent
    with monkeypatch.context() as m:
        m.setattr(type(model), "_keys_to_ignore_on_load_missing", ["input_layernorm"])
        assert check(names - {norm} | {f"{norm}_packed"}, model) == ([], [])
    # one tensor that is split into several weights
    with monkeypatch.context() as m:
        split = WeightConverter("self_attn.kv.weight", ["self_attn.k_proj.weight", "self_attn.v_proj.weight"], [Chunk(dim = 0)])
        m.setattr(conversion_mapping, "get_model_conversion_mapping", lambda *args, **kwargs: [split])
        stored = {f"{attention}.kv.weight", f"{attention}.v_proj.weight_scale"}
        own = names - {f"{attention}.k_proj.weight", f"{attention}.v_proj.weight"}
        assert not check(own | stored, model)[0]
    # remote code
    monkeypatch.setattr(type(model), "is_custom_code", lambda self: True)
    assert check(names - {norm} | {f"{norm}_packed"}, model) == ([], [])
