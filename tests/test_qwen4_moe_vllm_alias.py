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

"""fast_inference on Qwen4 MoE (qwen4_moe, Qwen4-35B-A3B): it shares weights through the Qwen4Exp path, and on a
vLLM without the Qwen4 MoE architecture its config reaches vLLM as a Qwen4ExpConfig (hf_overrides callable), with the
repo's tokenizer-compat/ tokenizer instead of the remote-code tiktoken one."""

import json
import os
import pickle
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from unsloth_zoo import vllm_qwen4_exp as q4

OLD_VLLM = {"Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration", "Qwen4ExpMTP", "Qwen3_5MoeForConditionalGeneration"}
NEW_VLLM = OLD_VLLM | {"Qwen4MoeForConditionalGeneration"}


def _cfg(model_type = "qwen4_moe", text_type = "qwen4_moe_text", archs = ("Qwen4MoeForConditionalGeneration",)):
    return SimpleNamespace(
        model_type = model_type, architectures = list(archs), text_config = SimpleNamespace(model_type = text_type),
    )


def test_qwen4_moe_takes_the_qwen4_exp_weight_path():
    assert q4.is_qwen4_exp_config(_cfg())
    assert q4.is_qwen4_moe_config(_cfg())
    assert q4.is_qwen4_exp_config(_cfg("qwen4_exp", "qwen4_exp_text", ("Qwen4ExpForConditionalGeneration",)))
    assert not q4.is_qwen4_moe_config(_cfg("qwen4_exp", "qwen4_exp_text", ("Qwen4ExpForConditionalGeneration",)))
    assert not q4.is_qwen4_exp_config(_cfg("qwen3_5_moe", "qwen3_5_moe_text", ("Qwen3_5MoeForConditionalGeneration",)))
    assert not q4.is_qwen4_exp_config(_cfg("qwen4", "qwen4_text", ("Qwen4ForConditionalGeneration",)))


def test_alias_only_when_vllm_lacks_qwen4_moe_but_has_qwen4_exp():
    assert q4._qwen4_moe_needs_alias(_cfg(), OLD_VLLM) is True
    assert q4._qwen4_moe_needs_alias(_cfg(), NEW_VLLM) is False
    assert q4._qwen4_moe_needs_alias(_cfg(), {"Qwen3_5MoeForConditionalGeneration"}) is False
    assert q4._qwen4_moe_needs_alias(_cfg("qwen4_exp", "qwen4_exp_text", ("Qwen4ExpForConditionalGeneration",)), OLD_VLLM) is False


def test_support_check_accepts_qwen4_moe_on_old_vllm_and_refuses_without_qwen4_exp():
    q4.check_vllm_supports_qwen4_exp(_cfg(), OLD_VLLM)
    q4.check_vllm_supports_qwen4_exp(_cfg(), NEW_VLLM)
    with pytest.raises(NotImplementedError, match = "Qwen4ExpForConditionalGeneration"):
        q4.check_vllm_supports_qwen4_exp(_cfg(), {"Qwen3_5MoeForConditionalGeneration"})


def _repo(tmp_path, remote = True, compat = True):
    tc = {"tokenizer_class": "Qwen4Tokenizer"}
    if remote: tc["auto_map"] = {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]}
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(tc))
    if compat:
        (tmp_path / "tokenizer-compat").mkdir()
        (tmp_path / "tokenizer-compat" / "tokenizer.json").write_text("{}")
    return str(tmp_path)


def test_compat_tokenizer_only_for_a_remote_root_tokenizer(tmp_path):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    for d in (a, b, c): d.mkdir()
    assert q4._qwen4_compat_tokenizer(_repo(a)) == os.path.join(str(a), "tokenizer-compat")
    assert q4._qwen4_compat_tokenizer(_repo(b, remote = False)) is None
    assert q4._qwen4_compat_tokenizer(_repo(c, compat = False)) is None


def test_engine_args_keep_dict_overrides_inside_the_callable(tmp_path):
    repo = _repo(tmp_path)
    extra = q4.qwen4_moe_vllm_engine_args(_cfg(), repo, {"hf_overrides": {"head_dtype": "float32"}}, OLD_VLLM)
    assert extra["tokenizer"] == os.path.join(repo, "tokenizer-compat")
    fn = extra["hf_overrides"]
    assert isinstance(fn, q4.Qwen4MoeAsQwen4ExpConfig) and fn.overrides == {"head_dtype": "float32"}
    assert pickle.loads(pickle.dumps(fn)).overrides == fn.overrides
    assert "hf_overrides" not in q4.qwen4_moe_vllm_engine_args(_cfg(), repo, {"hf_overrides": {"a": 1}}, NEW_VLLM)
    assert "tokenizer" not in q4.qwen4_moe_vllm_engine_args(_cfg(), repo, {"tokenizer": "/x"}, NEW_VLLM)
    other = _cfg("qwen3_5_moe", "qwen3_5_moe_text", ("Qwen3_5MoeForConditionalGeneration",))
    assert q4.qwen4_moe_vllm_engine_args(other, repo, {}, OLD_VLLM) == {}
    with pytest.raises(NotImplementedError):
        q4.qwen4_moe_vllm_engine_args(_cfg(), repo, {"hf_overrides": lambda c: c}, OLD_VLLM)


def test_mtp_speculation_is_refused_on_the_qwen4_exp_alias(tmp_path):
    # vLLM rewrites an MTP draft's config (Qwen4ExpMTP) before the target's hf_overrides callable, which then sees
    # qwen4_moe and rebuilds the full Qwen4Exp model: the draft would be a second full model.
    repo = _repo(tmp_path)
    for method in ("mtp", "qwen4_exp_mtp"):
        with pytest.raises(NotImplementedError, match = "MTP"):
            q4.check_qwen4_moe_speculative(_cfg(), {"method": method, "num_speculative_tokens": 1}, OLD_VLLM)
        with pytest.raises(NotImplementedError, match = "MTP"):
            q4.qwen4_moe_vllm_engine_args(_cfg(), repo, {"speculative_config": {"method": method}}, OLD_VLLM)
        q4.check_qwen4_moe_speculative(_cfg(), {"method": method}, NEW_VLLM)
        other = _cfg("qwen4_exp", "qwen4_exp_text", ("Qwen4ExpForConditionalGeneration",))
        q4.check_qwen4_moe_speculative(other, {"method": method}, OLD_VLLM)
    for spec in ({"method": "suffix"}, {"method": "ngram", "num_speculative_tokens": 3}, None):
        q4.check_qwen4_moe_speculative(_cfg(), spec, OLD_VLLM)
    assert "hf_overrides" in q4.qwen4_moe_vllm_engine_args(_cfg(), repo, {"speculative_config": {"method": "suffix"}}, OLD_VLLM)
    # load_vllm refuses before its LoRA depth probe, which builds the same draft.
    source = open(os.path.join(os.path.dirname(q4.__file__), "vllm_utils.py"), encoding = "utf-8").read()
    check = source.index("check_qwen4_moe_speculative(config, user_speculative_config)")
    assert check < source.index("user_speculative_config = _resolve_speculative_depth(")


def _tiny_qwen4_moe_dict():
    return {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen4_moe_text", "hidden_size": 64, "num_hidden_layers": 4,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"], "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 32, "num_experts": 4, "num_experts_per_tok": 2,
            "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32, "vocab_size": 512,
            "hc_count": 2, "hc_lowrank": 8, "ple_layer_ids": [2], "mtp_num_hidden_layers": 1,
            "eos_token_id": 1, "bos_token_id": 1, "ple_embed_dim": 64, "ngram_vocab_size_base": 1000,
            "split_ngram_parts": 4, "heads_per_ngram": 2, "make_ngram_vocab_size_divisible_by": 8,
            "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 16, "indexer_budget": 16,
            "indexer_compress_ratio": 4,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
                                "mrope_section": [2, 1, 1], "mrope_interleaved": True},
        },
        "vision_config": {"model_type": "qwen4_moe_vision", "depth": 1, "hidden_size": 32, "intermediate_size": 64,
                          "num_heads": 2, "out_hidden_size": 64},
    }


def test_config_rebuilt_as_qwen4_exp_with_the_same_fields():
    transformers = pytest.importorskip("transformers")
    if not (hasattr(transformers, "Qwen4MoeConfig") and hasattr(transformers, "Qwen4ExpConfig")):
        pytest.skip(reason = "needs transformers >= 5.26 (Qwen4MoeConfig and Qwen4ExpConfig)")
    src = transformers.Qwen4MoeConfig.from_dict(_tiny_qwen4_moe_dict())
    out = q4.Qwen4MoeAsQwen4ExpConfig({"head_dtype": "float32"})(src)
    assert type(out) is transformers.Qwen4ExpConfig
    assert out.model_type == "qwen4_exp" and out.text_config.model_type == "qwen4_exp_text"
    assert out.vision_config.model_type == "qwen4_exp_vision"
    assert out.architectures == ["Qwen4ExpForConditionalGeneration"]
    assert out.head_dtype == "float32"
    a, b = src.text_config.to_dict(), out.text_config.to_dict()
    same = ("hidden_size", "num_hidden_layers", "layer_types", "hc_count", "hc_lowrank", "ple_layer_ids", "num_experts",
            "indexer_budget", "indexer_compress_ratio", "rope_parameters", "vocab_size", "shared_expert_intermediate_size")
    assert {k: a[k] for k in same} == {k: b[k] for k in same}
    other_dict = _tiny_qwen4_moe_dict()
    other_dict.update(model_type = "qwen4_exp", architectures = ["Qwen4ExpForConditionalGeneration"])
    other_dict["text_config"]["model_type"], other_dict["vision_config"]["model_type"] = "qwen4_exp_text", "qwen4_exp_vision"
    other = transformers.Qwen4ExpConfig.from_dict(other_dict)
    assert q4.Qwen4MoeAsQwen4ExpConfig()(other) is other


def test_training_and_vllm_models_have_identical_tensors():
    """The alias is safe only because the transformers Qwen4Moe and Qwen4Exp classes hold the same tensors."""
    transformers = pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    if not hasattr(transformers, "Qwen4MoeForConditionalGeneration"):
        pytest.skip(reason = "needs transformers >= 5.26 (Qwen4MoeForConditionalGeneration)")
    src = transformers.Qwen4MoeConfig.from_dict(_tiny_qwen4_moe_dict())
    exp = q4.Qwen4MoeAsQwen4ExpConfig()(src)
    with torch.device("meta"):
        m = transformers.Qwen4MoeForConditionalGeneration(src)
        e = transformers.Qwen4ExpForConditionalGeneration(exp)
    shapes = lambda model: {n: tuple(t.shape) for n, t in list(model.named_parameters()) + list(model.named_buffers())}
    assert shapes(m) == shapes(e)


def test_vision_tower_keeps_its_fused_qkv():
    from unsloth_zoo.empty_model import QWEN_VL_MERGED_QKV_TYPES
    assert {"qwen4_moe", "qwen4_moe_vision"} <= set(QWEN_VL_MERGED_QKV_TYPES)
