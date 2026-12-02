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

import importlib.util
import pathlib
import types

import pytest
import torch
from torch import nn

_PATH = pathlib.Path(__file__).resolve().parents[1] / "unsloth_zoo" / "vllm_inkling2.py"
_spec = importlib.util.spec_from_file_location("_zoo_vllm_inkling2", _PATH)
ink = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ink)


def _config(model_type = "inkling2_loop", loop = True, varloop = False):
    text = types.SimpleNamespace(
        model_type = model_type + "_text", vocab_size = 10, unpadded_vocab_size = 10,
        loop_config = {"core_start": 1, "core_end": 2, "num_passes": 2, "gate_rank": 2, "is_varloop": varloop}
        if loop else None,
    )
    return types.SimpleNamespace(model_type = model_type, text_config = text)


def test_detects_inkling2_only():
    assert ink.is_inkling2_config(_config())
    assert ink.is_inkling2_config(_config("inkling2", loop = False))
    assert not ink.is_inkling2_config(types.SimpleNamespace(model_type = "llama"))
    assert not ink.is_inkling2_config(None)


@pytest.mark.parametrize("version", ["0.34.0", "0.34.1rc1.dev474+g6b013f577", "0.11.2"])
def test_refuses_vllm_before_035(version):
    reason = ink.inkling2_vllm_refusal(_config(), vllm_version = version, has_native = True)
    assert reason is not None and "vLLM >= 0.35" in reason and version in reason


@pytest.mark.parametrize("version", ["0.35.0rc0", "0.35.0", "0.36.1"])
def test_accepts_vllm_035_and_newer(version):
    assert ink.inkling2_vllm_refusal(_config(), vllm_version = version, has_native = True) is None
    assert ink.inkling2_vllm_refusal(_config("inkling2", loop = False), vllm_version = version, has_native = True) is None


def test_refuses_missing_native_model_bitsandbytes_and_varloop():
    assert "vllm.models.inkling2" in ink.inkling2_vllm_refusal(_config(), vllm_version = "0.35.0", has_native = False)
    assert "bitsandbytes" in ink.inkling2_vllm_refusal(
        _config(), load_in_4bit = True, vllm_version = "0.35.0", has_native = True
    )
    assert "is_varloop" in ink.inkling2_vllm_refusal(_config(varloop = True), vllm_version = "0.35.0", has_native = True)
    assert ink.inkling2_vllm_refusal(types.SimpleNamespace(model_type = "llama"), vllm_version = "0.1") is None


def test_engine_args_clear_loop_serving_overrides():
    args = ink.inkling2_engine_args(_config())
    assert args["limit_mm_per_prompt"]["image"] == 0
    assert args["hf_overrides"] == {"text_config": {"loop_num_passes": None, "loop_share_cache": False}}
    assert "hf_overrides" not in ink.inkling2_engine_args(_config("inkling2", loop = False))


def test_lora_keys_map_to_checkpoint_names():
    head = "base_model.model.model.language_model.layers.7.self_attn."
    keys = {head + f"{leaf}.lora_{ab}.weight": None for leaf in ink._LORA_LEAVES for ab in "AB"}
    out = ink.remap_inkling2_lora_keys(keys)
    assert len(out) == len(keys)
    for leaf, ckpt in ink._LORA_LEAVES.items():
        for ab in "AB":
            assert f"base_model.model.model.llm.layers.7.attn.{ckpt}.lora_{ab}.weight" in out
    text = ink.remap_inkling2_lora_keys({"base_model.model.model.layers.0.self_attn.k_proj.linear.lora_A.weight": 1})
    assert list(text) == ["base_model.model.model.llm.layers.0.attn.wk_dv.lora_A.weight"]


@pytest.mark.parametrize("key", [
    "base_model.model.model.language_model.layers.0.mlp.experts.lora_A.weight",
    "base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_B.weight",
    "base_model.model.model.language_model.layers.6.q_message_gate.down_proj.lora_A.weight",
    "base_model.model.model.language_model.layers.0.self_attn.k_proj.sconv.weight_proj.lora_A.weight",
    "base_model.model.model.vision_tower.layers.0.self_attn.q_proj.lora_A.weight",
])
def test_lora_outside_attention_is_refused_not_dropped(key):
    with pytest.raises(NotImplementedError, match = "NVFP4 / MXFP8"):
        ink.remap_inkling2_lora_keys({key: 1, "base_model.model.model.language_model.layers.0.self_attn."
                                      "q_proj.linear.lora_A.weight": 2})


class _Linear(nn.Module):
    def __init__(self, rows, cols, lora = False):
        super().__init__()
        inner = nn.Module()
        inner.weight = nn.Parameter(torch.randn(rows, cols), requires_grad = False)
        if lora:
            self.base_layer = inner
        else:
            self.weight = inner.weight


class _Norm(nn.Module):
    def __init__(self, rows, hidden):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(rows, hidden), requires_grad = False)


def _fake_vllm(hidden = 8, split = (4, 2, 4, 2, 2, 2, 0), lora = False):
    split = [s for s in split if s]
    layer = nn.Module()
    attn = nn.Module()
    attn.split_sizes = list(split)
    attn.qkvr = _Linear(sum(split), hidden, lora)
    attn.wo_ud = _Linear(hidden, split[0], lora)
    attn.q_scale = nn.Parameter(torch.randn(2, 2), requires_grad = False)
    layer.attn = attn
    layer.attn_norm = _Norm(3, hidden)
    layer.mlp_norm = _Norm(1, hidden)
    model = nn.Module()
    model.layers = nn.ModuleList([layer])
    model.embed_tokens = _Linear(12, hidden)
    model.norm = _Norm(1, hidden)
    top = nn.Module()
    top.model = model
    top.lm_head = _Linear(12, hidden)
    return top


@pytest.mark.parametrize("lora", [False, True])
def test_state_dict_is_views_in_qkvr_order(lora):
    vllm = _fake_vllm(split = (4, 2, 4, 2, 2, 2, 8), lora = lora)
    views = ink.get_inkling2_vllm_state_dict(vllm, _config())
    qkvr = ink._weight(vllm.model.layers[0].attn.qkvr)
    start = 0
    for name, size in zip(ink._QKVR_SLICES, (4, 2, 4, 2, 2, 2)):
        view = views[f"layers.0.{name}"]
        assert view.untyped_storage().data_ptr() == qkvr.untyped_storage().data_ptr()
        assert torch.equal(view, qkvr[start : start + size])
        start += size
    norm = vllm.model.layers[0].attn_norm.weight
    assert torch.equal(views["layers.0.k_input_layernorm.weight"], norm[1])
    assert views["layers.0.post_attention_layernorm.weight"].shape == (8,)
    assert views["embed_tokens.weight"].shape[0] == 12 and views["lm_head.weight"].shape[0] == 10
    assert views["lm_head.weight"].untyped_storage().data_ptr() == \
        ink._weight(vllm.lm_head).untyped_storage().data_ptr()


def test_state_dict_refuses_unknown_qkvr_split():
    vllm = _fake_vllm()
    vllm.model.layers[0].attn.split_sizes = [4, 2]
    with pytest.raises(NotImplementedError, match = "qkvr"):
        ink.get_inkling2_vllm_state_dict(vllm, _config())


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([nn.Module()])
        layer = self.model.language_model.layers[0]
        layer.dense = nn.Linear(8, 4, bias = False)
        layer.fp32 = nn.Linear(8, 4, bias = False)
        layer.experts = nn.Linear(8, 4, bias = False)
        self.lm_head = nn.Linear(8, 10, bias = False)


def _convert(monkeypatch, views, loaded, device = "cpu"):
    class _Auto:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return loaded
    monkeypatch.setattr(ink, "_hf_model_class", lambda config, is_vision_model: _Auto)
    monkeypatch.setattr(ink, "_register_expert_dequantization", lambda: None)
    monkeypatch.setattr(ink, "_hf_config", lambda model_class, model_name: None)
    return ink.convert_inkling2_vllm_to_huggingface(views, _config(), torch.float32, model_name = "x",
                                                    device = torch.device(device))


def test_convert_shares_equal_tensors_and_keeps_the_rest(monkeypatch):
    loaded = _Tiny()
    storage = torch.randn(30, 8)
    views = {
        "layers.0.dense.weight": storage[:4],
        "layers.0.fp32.weight": loaded.model.language_model.layers[0].fp32.weight.detach().to(torch.bfloat16),
        "lm_head.weight": storage[10:20],
    }
    with torch.no_grad():
        loaded.model.language_model.layers[0].dense.weight.copy_(storage[:4])
        loaded.lm_head.weight.copy_(storage[10:20])
    model = _convert(monkeypatch, views, loaded)
    info = model._unsloth_inkling2_vllm_sharing
    assert sorted(info["shared"]) == ["lm_head.weight", "model.language_model.layers.0.dense.weight"]
    for name in info["shared"]:
        assert model.get_parameter(name).untyped_storage().data_ptr() == storage.untyped_storage().data_ptr()
    assert "model.language_model.layers.0.experts.weight" in info["copied"]
    assert info["kept_reasons"] == {"vLLM dtype torch.bfloat16": 1, "not in vLLM's layout": 1}


def test_convert_refuses_a_mismatched_view(monkeypatch):
    loaded = _Tiny()
    views = {"layers.0.dense.weight": loaded.model.language_model.layers[0].dense.weight.detach() + 1}
    with pytest.raises(NotImplementedError, match = "differs between vLLM and the checkpoint"):
        _convert(monkeypatch, views, loaded)


def test_vllm_utils_routes_inkling2():
    source = (_PATH.parent / "vllm_utils.py").read_text()
    for hook in ("inkling2_engine_args(config", "get_inkling2_vllm_state_dict(vllm_internals",
                 "convert_inkling2_vllm_to_huggingface(quant_state_dict", "inkling2_vllm_refusal(config",
                 "remap_inkling2_lora_keys(state_dict)"):
        assert hook in source, hook


def test_flashinfer_workspace_base_is_absolute():
    source = (_PATH.parent / "vllm_utils.py").read_text()
    body = source[source.index("def _maybe_set_flashinfer_workspace_base"):]
    body = body[:body.index("\npass")]
    assert "os.path.abspath(compile_folder)" in body
    assert body.count("os.path.abspath(") == 2


def test_training_class_is_transformers_own_by_architecture():
    import transformers
    config = types.SimpleNamespace(architectures = ["Inkling2LoopForConditionalGeneration"])
    with pytest.raises(NotImplementedError, match = "has no class"):
        ink._hf_model_class(types.SimpleNamespace(architectures = ["NoSuchModel"]), True)
    if not hasattr(transformers, "Inkling2LoopForConditionalGeneration"):
        pytest.skip(reason = "installed transformers has no Inkling 2 class to look up")
    assert ink._hf_model_class(config, True) is transformers.Inkling2LoopForConditionalGeneration


def test_training_copies_are_not_inference_tensors(monkeypatch):
    loaded = _Tiny()
    storage = torch.randn(30, 8)
    with torch.no_grad():
        loaded.model.language_model.layers[0].dense.weight.copy_(storage[:4])
    # Inference mode as vllm_utils runs it; "meta" stands in for the GPU (copies are moved there).
    with torch.inference_mode():
        model = _convert(monkeypatch, {"layers.0.dense.weight": storage[:4]}, loaded, device = "meta")
    copied = model._unsloth_inkling2_vllm_sharing["copied"]
    assert copied
    for name, param in model.named_parameters():
        assert not param.is_inference(), name


def _fake_gpu_worker(monkeypatch, value = 21):
    import sys
    worker = types.ModuleType("vllm.v1.worker.gpu_worker")
    worker._MAX_SPLIT_SIZE_MB = value
    for name in ("vllm", "vllm.v1", "vllm.v1.worker"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setattr(sys.modules["vllm.v1.worker"], "gpu_worker", worker, raising = False)
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu_worker", worker)
    return worker


def test_profile_split_scope_raises_vllm_cap_for_inkling2_and_restores(monkeypatch):
    monkeypatch.delenv("UNSLOTH_INKLING2_PROFILE_SPLIT", raising = False)
    worker = _fake_gpu_worker(monkeypatch)
    with ink.inkling2_profile_split_scope(_config()):
        assert worker._MAX_SPLIT_SIZE_MB == ink.INKLING2_PROFILE_MAX_SPLIT_MB == 512
    assert worker._MAX_SPLIT_SIZE_MB == 21
    with pytest.raises(RuntimeError):
        with ink.inkling2_profile_split_scope(_config("inkling2", loop = False)):
            assert worker._MAX_SPLIT_SIZE_MB == 512
            raise RuntimeError("engine failed")
    assert worker._MAX_SPLIT_SIZE_MB == 21


def test_profile_split_scope_leaves_other_models_kill_switch_and_larger_caps(monkeypatch):
    worker = _fake_gpu_worker(monkeypatch)
    with ink.inkling2_profile_split_scope(types.SimpleNamespace(model_type = "llama")):
        assert worker._MAX_SPLIT_SIZE_MB == 21
    monkeypatch.setenv("UNSLOTH_INKLING2_PROFILE_SPLIT", "0")
    with ink.inkling2_profile_split_scope(_config()):
        assert worker._MAX_SPLIT_SIZE_MB == 21
    monkeypatch.delenv("UNSLOTH_INKLING2_PROFILE_SPLIT")
    worker._MAX_SPLIT_SIZE_MB = 1024
    with ink.inkling2_profile_split_scope(_config()):
        assert worker._MAX_SPLIT_SIZE_MB == 1024
    worker._MAX_SPLIT_SIZE_MB = None  # a vLLM without the module default: nothing to raise
    with ink.inkling2_profile_split_scope(_config()):
        assert worker._MAX_SPLIT_SIZE_MB is None


def test_vllm_utils_starts_the_engine_inside_the_split_scope():
    source = (_PATH.parent / "vllm_utils.py").read_text()
    body = source[source.index("with inkling2_profile_split_scope(config):"):]
    body = body[:body.index("loaded = True")]
    assert "AsyncLLMEngine.from_engine_args" in body and "LLMEngine.from_engine_args" in body and "LLM(**engine_args)" in body
