# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
import pytest

from unsloth_zoo.vllm_utils import _is_moe_expert_lora_key


EXPERT_KEYS = [
    "base_model.model.model.layers.0.mlp.experts.gate_up_proj.lora_A.weight",
    "base_model.model.model.layers.3.mlp.experts.down_proj.lora_B.weight",
    "model.layers.0.experts.gate_up_proj.lora_A.weight",
    "model.layers.11.experts.down_proj.lora_B.weight",
]

NON_EXPERT_KEYS = [
    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
    "base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight",
    "base_model.model.model.layers.0.mlp.gate_proj.lora_A.weight",
    "base_model.model.model.layers.0.mlp.up_proj.lora_A.weight",
    "base_model.model.model.layers.0.mlp.down_proj.lora_B.weight",
    # shared_expert is a dense mlp vLLM serves.
    "base_model.model.model.layers.0.mlp.experts_gate.lora_A.weight",
    "base_model.model.model.layers.0.mlp.shared_expert.up_proj.lora_A.weight",
]


@pytest.mark.parametrize("key", EXPERT_KEYS)
def test_stacked_expert_adapters_are_detected(key):
    assert _is_moe_expert_lora_key(key), key


@pytest.mark.parametrize("key", NON_EXPERT_KEYS)
def test_dense_adapters_are_not_detected(key):
    assert not _is_moe_expert_lora_key(key), key


def test_detector_matches_dotted_segments_not_substrings():
    assert _is_moe_expert_lora_key("a.experts.b.lora_A.weight")
    assert not _is_moe_expert_lora_key("a.my_experts_thing.b.lora_A.weight")
    assert not _is_moe_expert_lora_key("a.expertsb.lora_A.weight")


# vLLM silently skips expert keys it cannot place in on-disk adapters.
import os

import pytest
import torch

from unsloth_zoo.vllm_utils import _saved_adapter_expert_lora_keys


def _write_safetensors(path, keys):
    from safetensors.torch import save_file
    save_file({k: torch.zeros(2, 2) for k in keys}, path)


def test_reads_expert_keys_from_safetensors(tmp_path):
    _write_safetensors(str(tmp_path / "adapter_model.safetensors"), [
        "base_model.model.model.layers.0.mlp.experts.gate_up_proj.lora_A.weight",
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
    ])
    got = _saved_adapter_expert_lora_keys(str(tmp_path))
    assert len(got) == 1 and "experts" in got[0]


def test_dense_only_adapter_is_allowed(tmp_path):
    _write_safetensors(str(tmp_path / "adapter_model.safetensors"), [
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
        "base_model.model.model.layers.0.mlp.down_proj.lora_B.weight",
        "base_model.model.model.layers.0.mlp.shared_expert.up_proj.lora_A.weight",
    ])
    assert _saved_adapter_expert_lora_keys(str(tmp_path)) == []


def test_reads_expert_keys_from_bin(tmp_path):
    torch.save(
        {"base_model.model.model.layers.0.mlp.experts.down_proj.lora_B.weight": torch.zeros(2, 2)},
        str(tmp_path / "adapter_model.bin"),
    )
    assert len(_saved_adapter_expert_lora_keys(str(tmp_path))) == 1


def test_missing_or_unreadable_adapter_is_not_our_error(tmp_path):
    assert _saved_adapter_expert_lora_keys(str(tmp_path)) == []
    (tmp_path / "adapter_model.safetensors").write_bytes(b"not a safetensors file")
    assert _saved_adapter_expert_lora_keys(str(tmp_path)) == []


def test_non_lora_expert_tensors_are_ignored(tmp_path):
    _write_safetensors(str(tmp_path / "adapter_model.safetensors"), [
        "base_model.model.model.layers.0.mlp.experts.gate_up_proj.weight",
    ])
    assert _saved_adapter_expert_lora_keys(str(tmp_path)) == []


MOE_SPELLING_KEYS = [
    "base_model.model.model.layers.0.moe.gate_up_proj.lora_A.weight",
    "base_model.model.model.layers.7.moe.down_proj.lora_B.weight",
    "model.layers.0.mlp.moe.gate_up_proj.lora_A.weight",
]


@pytest.mark.parametrize("key", MOE_SPELLING_KEYS)
def test_moe_spelling_is_detected(key):
    assert _is_moe_expert_lora_key(key), key


def test_moe_spelling_is_still_segment_matched():
    assert not _is_moe_expert_lora_key("a.moecoder.b.lora_A.weight")
    assert not _is_moe_expert_lora_key("a.my_moe_thing.b.lora_A.weight")
    assert not _is_moe_expert_lora_key("base_model.model.model.layers.0.mlp.shared_expert.up_proj.lora_A.weight")


GRANITE_EXPERT_KEYS = [
    "base_model.model.model.layers.0.block_sparse_moe.input_linear.lora_A.default.weight",
    "base_model.model.model.layers.0.block_sparse_moe.output_linear.lora_B.default.weight",
    "model.layers.9.block_sparse_moe.input_linear.lora_A.weight",
]

GRANITE_DENSE_KEYS = [
    "base_model.model.model.layers.0.shared_mlp.input_linear.lora_A.weight",
    "base_model.model.model.layers.0.shared_mlp.output_linear.lora_B.weight",
    "base_model.model.model.encoder.input_linear.lora_A.weight",
]


@pytest.mark.parametrize("key", GRANITE_EXPERT_KEYS)
def test_granitemoe_stacked_experts_are_detected(key):
    assert _is_moe_expert_lora_key(key), key


@pytest.mark.parametrize("key", GRANITE_DENSE_KEYS)
def test_granite_dense_linears_are_not_detected(key):
    assert not _is_moe_expert_lora_key(key), key


def test_qualified_match_requires_the_parent_segment():
    assert not _is_moe_expert_lora_key("a.b.input_linear.lora_A.weight")
    assert not _is_moe_expert_lora_key("input_linear.output_linear.lora_A.weight")
    assert not _is_moe_expert_lora_key("a.block_sparse_moe.x.input_linear.lora_A.weight")


def test_granitemoe_new_layout_still_caught_by_bare_segment():
    assert _is_moe_expert_lora_key(
        "base_model.model.model.layers.0.block_sparse_moe.experts.gate_up_proj.lora_A.weight"
    )


def test_granitemoe_old_layout_is_caught_on_disk(tmp_path):
    _write_safetensors(str(tmp_path / "adapter_model.safetensors"), [
        "base_model.model.model.layers.0.block_sparse_moe.input_linear.lora_A.default.weight",
        "base_model.model.model.layers.0.shared_mlp.input_linear.lora_A.default.weight",
    ])
    got = _saved_adapter_expert_lora_keys(str(tmp_path))
    assert len(got) == 1 and "block_sparse_moe" in got[0]


def test_moe_spelling_is_caught_on_disk(tmp_path):
    _write_safetensors(str(tmp_path / "adapter_model.safetensors"), [
        "base_model.model.model.layers.0.moe.gate_up_proj.lora_A.weight",
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
    ])
    got = _saved_adapter_expert_lora_keys(str(tmp_path))
    assert len(got) == 1 and ".moe." in got[0]


import types

import torch.nn as nn

from unsloth_zoo.vllm_utils import (
    _check_lora_is_servable,
    _moe_expert_lora_refusal_reason,
    _peft_max_rank,
    _resolve_lora_key_to_module,
    _saved_adapter_lora_keys,
    _unmatched_lora_keys,
    _vllm_mixed_moe_lora_enabled,
    _vllm_lora_target_names,
)

# vLLM is optional (not in CPU CI): a top-level import broke collection.
try:
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.layers.fused_moe import MoERunner
    HAS_VLLM = True
except Exception:
    LinearBase = MoERunner = nn.Module
    HAS_VLLM = False

requires_vllm = pytest.mark.skipif(not HAS_VLLM, reason = "vLLM is not installed")


class _FakeLinear(LinearBase):
    def __init__(self): nn.Module.__init__(self)


class _FakeExperts(MoERunner):
    def __init__(self): nn.Module.__init__(self)


class _Node(nn.Module):
    pass


def _build_vllm_model(paths, is_3d_moe_weight = True, lora_config = None):
    class _FakeVllmModel(nn.Module):
        packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    _FakeVllmModel.is_3d_moe_weight = is_3d_moe_weight

    root = _FakeVllmModel()
    if lora_config is not None:
        root.vllm_config = types.SimpleNamespace(lora_config = lora_config)
    for path, cls in paths.items():
        parts = path.split(".")
        node = root
        for part in parts[:-1]:
            if part not in node._modules: node.add_module(part, _Node())
            node = node._modules[part]
        node.add_module(parts[-1], cls())
    return root


def _fake_worker_lora_manager(enable_mixed_moe_lora_format = False, adapter_manager = True):
    manager = types.SimpleNamespace(
        lora_config = types.SimpleNamespace(
            enable_mixed_moe_lora_format = enable_mixed_moe_lora_format,
        ),
    )
    if adapter_manager:
        manager._adapter_manager = types.SimpleNamespace(
            modules = {},
            _enable_mixed_moe_lora_format = enable_mixed_moe_lora_format,
        )
    return manager


def _fake_trainer(vllm_model, lora_manager = None, **attrs):
    runner = types.SimpleNamespace(model = vllm_model)
    if lora_manager is not None: runner.lora_manager = lora_manager
    worker = types.SimpleNamespace(model_runner = runner)
    executor = types.SimpleNamespace(driver_worker = worker)
    engine = types.SimpleNamespace(model_executor = executor)
    model = types.SimpleNamespace(vllm_engine = types.SimpleNamespace(llm_engine = engine))
    for k, v in attrs.items(): setattr(model, k, v)
    return model


QWEN_PATHS = {
    "model.layers.0.self_attn.qkv_proj": _FakeLinear,
    "model.layers.0.self_attn.o_proj": _FakeLinear,
    "model.layers.0.mlp.experts": _FakeExperts,
}
QWEN_EXPERT_KEYS = [
    "base_model.model.model.layers.0.mlp.experts.base_layer.lora_A.weight",
    "base_model.model.model.layers.0.mlp.experts.base_layer.lora_B.weight",
    "base_model.model.model.layers.0.mlp.experts.lora_A.weight",
    "base_model.model.model.layers.0.mlp.experts.lora_B.weight",
    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
    "base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight",
]


@requires_vllm
def test_target_names_include_packed_constituents():
    names, _ = _vllm_lora_target_names(_build_vllm_model(QWEN_PATHS))
    assert "model.layers.0.self_attn.qkv_proj" in names
    # q/k/v are one module in vLLM, so the adapter's own name must still resolve
    assert "model.layers.0.self_attn.q_proj" in names
    assert "model.layers.0.self_attn.v_proj" in names
    assert "model.layers.0.mlp.experts" in names


@requires_vllm
def test_three_d_moe_expert_lora_is_allowed():
    model = _fake_trainer(_build_vllm_model(QWEN_PATHS, is_3d_moe_weight = True))
    assert _moe_expert_lora_refusal_reason(model, {"r": 16}) is None
    _check_lora_is_servable(model, QWEN_EXPERT_KEYS, "the training model", {"r": 16})


@requires_vllm
def test_two_d_moe_expert_lora_is_refused():
    model = _fake_trainer(_build_vllm_model(QWEN_PATHS, is_3d_moe_weight = False))
    reason = _moe_expert_lora_refusal_reason(model, {"r": 16})
    assert reason is not None and "is_3d_moe_weight" in reason
    with pytest.raises(NotImplementedError, match = "is_3d_moe_weight"):
        _check_lora_is_servable(model, QWEN_EXPERT_KEYS, "the training model", {"r": 16})


@requires_vllm
def test_rank_above_128_is_refused():
    """fused_moe_lora_op.py asserts rank <= 128."""
    model = _fake_trainer(_build_vllm_model(QWEN_PATHS))
    assert "128" in _moe_expert_lora_refusal_reason(model, {"r": 256})
    assert _moe_expert_lora_refusal_reason(model, {"r": 128}) is None
    assert "128" in _moe_expert_lora_refusal_reason(model, {"r": 16, "rank_pattern": {"experts": 256}})


@requires_vllm
def test_bitsandbytes_is_refused():
    model = _fake_trainer(_build_vllm_model(QWEN_PATHS), is_loaded_in_4bit = True)
    assert "bitsandbytes" in _moe_expert_lora_refusal_reason(model, {"r": 16})

    quantized = _fake_trainer(
        _build_vllm_model(QWEN_PATHS),
        config = types.SimpleNamespace(
            quantization_config = types.SimpleNamespace(quant_method = "bitsandbytes"),
        ),
    )
    assert "bitsandbytes" in _moe_expert_lora_refusal_reason(quantized, {"r": 16})


@requires_vllm
def test_mixed_moe_lora_format_is_refused():
    vllm_model = _build_vllm_model(
        QWEN_PATHS, lora_config = types.SimpleNamespace(enable_mixed_moe_lora_format = True),
    )
    reason = _moe_expert_lora_refusal_reason(_fake_trainer(vllm_model), {"r": 16})
    assert reason is not None and "mixed_moe_lora_format" in reason


@requires_vllm
def test_mixed_moe_mode_is_read_off_the_lora_manager_not_the_model():
    vllm_model = _build_vllm_model(QWEN_PATHS, is_3d_moe_weight = True)
    assert not hasattr(vllm_model, "vllm_config")

    model = _fake_trainer(vllm_model, lora_manager = _fake_worker_lora_manager(True))
    assert _vllm_mixed_moe_lora_enabled(model) is True
    reason = _moe_expert_lora_refusal_reason(model, {"r": 16})
    assert reason is not None and "mixed_moe_lora_format" in reason
    with pytest.raises(NotImplementedError, match = "mixed_moe_lora_format"):
        _check_lora_is_servable(model, QWEN_EXPERT_KEYS, "the training model", {"r": 16})


@requires_vllm
def test_mixed_moe_mode_falls_back_to_the_worker_lora_config():
    vllm_model = _build_vllm_model(QWEN_PATHS, is_3d_moe_weight = True)
    manager = _fake_worker_lora_manager(True, adapter_manager = False)
    assert _vllm_mixed_moe_lora_enabled(_fake_trainer(vllm_model, lora_manager = manager)) is True


@requires_vllm
def test_mixed_moe_mode_off_still_allows_a_stacked_adapter():
    vllm_model = _build_vllm_model(QWEN_PATHS, is_3d_moe_weight = True)
    model = _fake_trainer(vllm_model, lora_manager = _fake_worker_lora_manager(False))
    assert _vllm_mixed_moe_lora_enabled(model) is False
    assert _moe_expert_lora_refusal_reason(model, {"r": 16}) is None


def test_unreachable_engine_stays_conservative():
    reason = _moe_expert_lora_refusal_reason(types.SimpleNamespace(), {"r": 16})
    assert reason is not None and "could not be inspected" in reason


# vLLM checks only the last path component and zeroes unmatched modules at debug level.

GEMMA_PATHS = {
    "language_model.model.layers.0.self_attn.qkv_proj": _FakeLinear,
    "language_model.model.layers.0.moe.experts": _FakeExperts,
}


@requires_vllm
def test_parent_path_mismatch_is_caught_even_when_the_leaf_matches():
    model = _fake_trainer(_build_vllm_model(GEMMA_PATHS))
    unmatched = _unmatched_lora_keys(model, [
        "base_model.model.language_model.model.layers.0.experts.lora_A.weight",
    ])
    assert [n for _, n in unmatched] == ["language_model.model.layers.0.experts"]

    matched = _unmatched_lora_keys(model, [
        "base_model.model.language_model.model.layers.0.moe.experts.lora_A.weight",
        "base_model.model.language_model.model.layers.0.self_attn.q_proj.lora_A.weight",
    ])
    assert matched == []


@requires_vllm
def test_check_raises_on_an_unresolvable_key():
    model = _fake_trainer(_build_vllm_model(QWEN_PATHS))
    bad = "base_model.model.model.layers.0.self_attn.nonexistent_proj.lora_A.weight"
    with pytest.raises(RuntimeError, match = "silently ignore"):
        _check_lora_is_servable(model, [bad], "the training model", {"r": 16})


@requires_vllm
def test_dense_adapter_on_a_matching_engine_passes():
    model = _fake_trainer(_build_vllm_model(QWEN_PATHS))
    _check_lora_is_servable(model, [
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
        "base_model.model.model.layers.0.self_attn.k_proj.lora_B.weight",
        "base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight",
    ], "the training model", {"r": 16})


def test_name_check_is_skipped_when_the_engine_cannot_be_inspected():
    assert _unmatched_lora_keys(types.SimpleNamespace(), ["a.b.lora_A.weight"]) is None


@requires_vllm
def test_unparseable_keys_are_left_to_vllm():
    model = _fake_trainer(_build_vllm_model(QWEN_PATHS))
    assert _unmatched_lora_keys(model, ["not_a_lora_tensor"]) == []
    assert _resolve_lora_key_to_module("not_a_lora_tensor", None) is None


@requires_vllm
def test_name_check_has_an_escape_hatch(monkeypatch):
    model = _fake_trainer(_build_vllm_model(QWEN_PATHS))
    bad = "base_model.model.model.layers.0.self_attn.nonexistent_proj.lora_A.weight"
    monkeypatch.setenv("UNSLOTH_DISABLE_LORA_NAME_CHECK", "1")
    _check_lora_is_servable(model, [bad], "the training model", {"r": 16})


def test_saved_adapter_lora_keys_returns_every_adapter_tensor(tmp_path):
    _write_safetensors(str(tmp_path / "adapter_model.safetensors"), [
        "base_model.model.model.layers.0.mlp.experts.gate_up_proj.lora_A.weight",
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
        "base_model.model.model.layers.0.self_attn.q_proj.base_layer.weight",
    ])
    assert sorted(_saved_adapter_lora_keys(str(tmp_path))) == [
        "base_model.model.model.layers.0.mlp.experts.gate_up_proj.lora_A.weight",
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
    ]


def test_peft_max_rank_handles_objects_and_missing_values():
    assert _peft_max_rank(types.SimpleNamespace(r = 32, rank_pattern = None)) == 32
    assert _peft_max_rank({"r": "not an int"}) is None
    assert _peft_max_rank(None) is None


# Wrapped live engines nest LinearBase/MoERunner at <module>.base_layer.

WRAPPED_PATHS = {
    "model.layers.0.self_attn.qkv_proj.base_layer": _FakeLinear,
    "model.layers.0.self_attn.o_proj.base_layer": _FakeLinear,
    "model.layers.0.mlp.experts.base_layer": _FakeExperts,
}


@requires_vllm
def test_wrapped_modules_resolve_to_the_adapter_name():
    names, _ = _vllm_lora_target_names(_build_vllm_model(WRAPPED_PATHS))
    assert "model.layers.0.self_attn.qkv_proj" in names
    assert "model.layers.0.self_attn.q_proj" in names
    assert "model.layers.0.mlp.experts" in names

    model = _fake_trainer(_build_vllm_model(WRAPPED_PATHS))
    assert _unmatched_lora_keys(model, QWEN_EXPERT_KEYS) == []


@requires_vllm
def test_manager_modules_are_preferred_over_the_module_walk():
    """activate_adapter walks the manager's dict, so a module vLLM did not wrap is absent."""
    vllm_model = _build_vllm_model(WRAPPED_PATHS)
    manager = types.SimpleNamespace(
        modules = {"model.layers.0.self_attn.qkv_proj": object()},
        packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]},
    )
    names, _ = _vllm_lora_target_names(vllm_model, manager)
    assert names == {
        "model.layers.0.self_attn.qkv_proj",
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
    }
    assert "model.layers.0.mlp.experts" not in names


@requires_vllm
def test_embedding_modules_are_matched_by_leaf_name():
    """lm_head is a ParallelLMHead, not a LinearBase."""
    vllm_model = _build_vllm_model(QWEN_PATHS)
    vllm_model.embedding_modules = {"embed_tokens": "input_embeddings", "lm_head": "output_embeddings"}
    model = _fake_trainer(vllm_model)
    assert _unmatched_lora_keys(model, [
        "base_model.model.lm_head.lora_A.weight",
        "base_model.model.model.embed_tokens.lora_B.weight",
    ]) == []
