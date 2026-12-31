# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import collections
import importlib.util
import sys
import types

# Stub needs a real __spec__ for find_spec(); inline so package init imports no real deps.
if importlib.util.find_spec("bitsandbytes") is None:
    from importlib.machinery import ModuleSpec
    _bnb = types.ModuleType("bitsandbytes")
    _bnb.__spec__ = ModuleSpec("bitsandbytes", loader=None, is_package=True)
    _bnb.__path__ = []
    _bnb_nn = types.ModuleType("bitsandbytes.nn")
    _bnb_nn.__spec__ = ModuleSpec("bitsandbytes.nn", loader=None)
    # Older peft subclasses bnb.nn classes at import time.
    for _cls in ("Linear8bitLt", "Linear4bit", "Int8Params", "Params4bit"):
        setattr(_bnb_nn, _cls, type(_cls, (object,), {}))
    _bnb.nn = _bnb_nn
    sys.modules["bitsandbytes"] = _bnb
    sys.modules["bitsandbytes.nn"] = _bnb_nn

from unsloth_zoo.saving_utils import (  # noqa: E402
    LoraStats,
    _infer_prefix_and_remap,
    _count_backed_lora_modules,
    _get_lora_scaling,
    create_lora_statistics,
)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402


def _lw(keys):
    d = collections.defaultdict(lambda: LoraStats(None, None, None, 0))
    for k in keys:
        d[k] = k
    return d


def test_remap_reorders_ministral_language_keys():
    disk = [f"language_model.model.layers.0.self_attn.{p}.weight" for p in ("q_proj", "k_proj")]
    out = _infer_prefix_and_remap(
        _lw([f"model.language_model.layers.0.self_attn.{p}" for p in ("q_proj", "k_proj")]),
        disk,
    )
    assert out is not None
    for p in ("q_proj", "k_proj"):
        tgt = f"language_model.model.layers.0.self_attn.{p}"
        assert out.get(tgt) == f"model.language_model.layers.0.self_attn.{p}"


def test_remap_returns_none_when_already_aligned():
    disk = ["model.layers.0.self_attn.q_proj.weight"]
    assert _infer_prefix_and_remap(_lw(["model.layers.0.self_attn.q_proj"]), disk) is None


def test_remap_does_not_misroute_vision_onto_language_tensor():
    disk = ["language_model.model.layers.0.self_attn.q_proj.weight"]
    out = _infer_prefix_and_remap(
        _lw([
            "model.language_model.layers.0.self_attn.q_proj",
            "model.vision_tower.layers.0.self_attn.q_proj",
        ]),
        disk,
    )
    tgt = "language_model.model.layers.0.self_attn.q_proj"
    assert out.get(tgt) == "model.language_model.layers.0.self_attn.q_proj"


def test_remap_qwen35_extra_prefix_still_works():
    disk = ["model.language_model.layers.0.self_attn.q_proj.weight"]
    out = _infer_prefix_and_remap(_lw(["model.layers.0.self_attn.q_proj"]), disk)
    assert out is not None
    assert out.get("model.language_model.layers.0.self_attn.q_proj") == "model.layers.0.self_attn.q_proj"


def test_remap_strips_extra_wrapper_prefix_onto_base_tensor():
    disk = ["vision_tower.transformer.layers.0.attention.q_proj.weight"]
    out = _infer_prefix_and_remap(
        _lw(["model.vision_tower.transformer.layers.0.attention.q_proj"]), disk)
    assert out is not None
    tgt = "vision_tower.transformer.layers.0.attention.q_proj"
    assert out.get(tgt) == "model.vision_tower.transformer.layers.0.attention.q_proj"


def test_remap_mixed_language_reorder_and_vision_strip():
    disk = (
        [f"language_model.model.layers.0.self_attn.{p}.weight" for p in ("q_proj", "k_proj")]
        + [f"vision_tower.transformer.layers.0.attention.{p}.weight" for p in ("q_proj", "k_proj")]
    )
    lora = (
        [f"model.language_model.layers.0.self_attn.{p}" for p in ("q_proj", "k_proj")]
        + [f"model.vision_tower.transformer.layers.0.attention.{p}" for p in ("q_proj", "k_proj")]
    )
    out = _infer_prefix_and_remap(_lw(lora), disk)
    assert out is not None
    for p in ("q_proj", "k_proj"):
        assert out.get(f"language_model.model.layers.0.self_attn.{p}") == \
            f"model.language_model.layers.0.self_attn.{p}"
        assert out.get(f"vision_tower.transformer.layers.0.attention.{p}") == \
            f"model.vision_tower.transformer.layers.0.attention.{p}"
    for tgt in out:
        if isinstance(tgt, str):
            assert (tgt + ".weight") in set(disk)


def _count(keys, disk_keys, model_class_name="PreTrainedModel", tie=False):
    return _count_backed_lora_modules(_lw(keys), set(disk_keys), model_class_name, tie)


def test_count_normal_aligned():
    keys = [f"model.layers.0.self_attn.{p}" for p in ("q_proj", "k_proj", "v_proj")]
    disk = [k + ".weight" for k in keys]
    assert _count(keys, disk) == 3


def test_count_reordered_vlm():
    keys = [f"model.language_model.layers.0.self_attn.{p}" for p in ("q_proj", "k_proj", "v_proj")]
    disk = [f"language_model.model.layers.0.self_attn.{p}.weight" for p in ("q_proj", "k_proj", "v_proj")]
    assert _count(keys, disk) == 3


def test_count_gemma4_clippable_linear():
    keys = [f"model.layers.0.mlp.{p}" for p in ("gate_proj", "up_proj", "down_proj")]
    disk = [f"model.layers.0.mlp.{p}.linear.weight" for p in ("gate_proj", "up_proj", "down_proj")]
    assert _count(keys, disk) == 3


def test_count_moe_per_expert():
    keys = ["model.layers.0.mlp.experts.base_layer", "model.layers.0.mlp.experts"]
    disk = [f"model.layers.0.mlp.experts.{e}.{p}.weight" for e in (0, 1) for p in ("gate_proj", "up_proj", "down_proj")]
    assert _count(keys, disk) == 2


def test_count_vision_tower_unbacked_excluded():
    keys = [
        "model.language_model.layers.0.self_attn.q_proj",
        "model.vision_tower.transformer.layers.0.attention.q_proj",
    ]
    disk = ["language_model.model.layers.0.self_attn.q_proj.weight"]
    assert _count(keys, disk) == 1


def test_count_tied_embed_and_bare_lm_head():
    assert _count(["model.embed_tokens", "lm_head"], ["model.embed_tokens.weight"],
                  model_class_name="LlamaForCausalLM", tie=True) == 1


def test_count_tied_bare_lm_head_with_layer():
    assert _count(["lm_head", "model.layers.0.self_attn.q_proj"],
                  ["model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight"],
                  model_class_name="LlamaForCausalLM", tie=True) == 2


def test_count_untied_lm_head_on_disk():
    assert _count(["lm_head", "model.layers.0.self_attn.q_proj"],
                  ["lm_head.weight", "model.layers.0.self_attn.q_proj.weight"],
                  model_class_name="LlamaForCausalLM", tie=False) == 2


def test_count_composite_tied_embed_and_bare_lm_head():
    assert _count(["model.language_model.embed_tokens", "lm_head"],
                  ["model.language_model.embed_tokens.weight"],
                  model_class_name="PreTrainedModel", tie=True) == 1


def test_count_composite_tied_bare_lm_head_unbridgeable_dropped():
    assert _count(["lm_head"], ["model.language_model.embed_tokens.weight"],
                  model_class_name="PreTrainedModel", tie=True) == 0


def test_count_mxfp4_packed_experts():
    """MXFP4 fused experts lack .weight but are dequantized on save, so counted."""
    keys = ["model.layers.0.mlp.experts.gate_up_proj", "model.layers.0.mlp.experts.down_proj",
            "model.layers.0.self_attn.q_proj"]
    disk = ["model.layers.0.mlp.experts.gate_up_proj_blocks", "model.layers.0.mlp.experts.gate_up_proj_scales",
            "model.layers.0.mlp.experts.down_proj_blocks", "model.layers.0.mlp.experts.down_proj_scales",
            "model.layers.0.self_attn.q_proj.weight"]
    assert _count(keys, disk) == 3


def test_count_mxfp4_blocks_without_scales_not_counted():
    keys = ["model.layers.0.mlp.experts.gate_up_proj", "model.layers.0.self_attn.q_proj"]
    disk = ["model.layers.0.mlp.experts.gate_up_proj_blocks",
            "model.layers.0.self_attn.q_proj.weight"]
    assert _count(keys, disk) == 1


def test_count_cross_namespace_same_trailing_path_union():
    keys = ["model.language_model.layers.0.self_attn.q_proj",
            "model.vision_tower.transformer.layers.0.self_attn.q_proj"]
    union = ["language_model.model.layers.0.self_attn.q_proj.weight",
             "vision_tower.transformer.layers.0.self_attn.q_proj.weight"]
    assert _count(keys, union) == 2


def test_remap_cross_namespace_union_resolves_both():
    union = ["language_model.model.layers.0.self_attn.q_proj.weight",
             "vision_tower.transformer.layers.0.self_attn.q_proj.weight"]
    out = _infer_prefix_and_remap(
        _lw(["model.language_model.layers.0.self_attn.q_proj",
             "model.vision_tower.transformer.layers.0.self_attn.q_proj"]),
        union,
    )
    assert out is not None
    assert out.get("language_model.model.layers.0.self_attn.q_proj") == \
        "model.language_model.layers.0.self_attn.q_proj"
    assert out.get("vision_tower.transformer.layers.0.self_attn.q_proj") == \
        "model.vision_tower.transformer.layers.0.self_attn.q_proj"


def test_remap_common_prefix_still_applies_to_moe_expert_backing():
    """MoE keys may be backed only by descendant expert tensors, with no direct .weight."""
    disk = [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.mlp.experts.0.up_proj.weight",
        "model.layers.0.mlp.experts.0.down_proj.weight",
    ]
    out = _infer_prefix_and_remap(
        _lw([
            "layers.0.self_attn.q_proj",
            "layers.0.mlp.experts.base_layer",
            "layers.0.mlp.experts",
        ]),
        disk,
    )
    assert out is not None
    assert out["model.layers.0.mlp.experts.base_layer"] == "layers.0.mlp.experts.base_layer"
    assert out["model.layers.0.mlp.experts"] == "layers.0.mlp.experts"


def test_count_fused_3d_experts_without_weight_suffix():
    keys = ["model.layers.0.experts.base_layer", "model.layers.0.experts"]
    disk = ["model.layers.0.experts.gate_up_proj", "model.layers.0.experts.down_proj"]
    assert _count(keys, disk) == 2


def test_count_moe_alias_resolves_to_fused_experts():
    """The merge aliases .moe LoRA keys to .experts."""
    keys = ["model.layers.0.moe.base_layer", "model.layers.0.moe"]
    disk = ["model.layers.0.experts.gate_up_proj", "model.layers.0.experts.down_proj"]
    assert _count(keys, disk) == 2


def test_count_mxfp4_per_expert_packed():
    keys = ["model.layers.0.mlp.experts.base_layer"]
    disk = ["model.layers.0.mlp.experts.0.gate_proj_blocks", "model.layers.0.mlp.experts.0.gate_proj_scales"]
    assert _count(keys, disk) == 1


def test_remap_reordered_clippable_linear():
    """Gemma4 ClippableLinear stores <module>.linear.weight."""
    disk = ["language_model.model.layers.0.mlp.gate_proj.linear.weight"]
    out = _infer_prefix_and_remap(_lw(["model.language_model.layers.0.mlp.gate_proj"]), disk)
    assert out is not None
    assert out["language_model.model.layers.0.mlp.gate_proj"] == \
        "model.language_model.layers.0.mlp.gate_proj"
    assert _count(["model.language_model.layers.0.mlp.gate_proj"], disk) == 1


def test_remap_reordered_linear_applied_via_seeded_vote():
    disk = ["language_model.model.layers.0.self_attn.q_proj.weight",
            "language_model.model.layers.0.mlp.gate_proj.linear.weight"]
    out = _infer_prefix_and_remap(
        _lw(["model.language_model.layers.0.self_attn.q_proj",
             "model.language_model.layers.0.mlp.gate_proj"]),
        disk,
    )
    assert out is not None
    assert out["language_model.model.layers.0.mlp.gate_proj"] == \
        "model.language_model.layers.0.mlp.gate_proj"


def test_remap_short_reordered_embed_tokens_alone():
    out = _infer_prefix_and_remap(_lw(["model.language_model.embed_tokens"]),
                                  ["language_model.model.embed_tokens.weight"])
    assert out is not None
    assert out["language_model.model.embed_tokens"] == "model.language_model.embed_tokens"


def test_remap_short_reordered_lm_head_alone():
    out = _infer_prefix_and_remap(_lw(["model.language_model.lm_head"]),
                                  ["language_model.model.lm_head.weight"])
    assert out is not None
    assert out["language_model.model.lm_head"] == "model.language_model.lm_head"


def test_remap_short_suffix_does_not_cross_namespaces():
    """A short-suffix match that only adds a prefix must not vote (cross-namespace misroute)."""
    out = _infer_prefix_and_remap(
        _lw(["model.vision_tower.embed_tokens", "model.language_model.layers.0.self_attn.q_proj"]),
        ["language_model.model.layers.0.self_attn.q_proj.weight"])
    assert out.get("language_model.model.layers.0.self_attn.q_proj") == \
        "model.language_model.layers.0.self_attn.q_proj"
    assert "model.vision_tower.embed_tokens" not in out or \
        out["model.vision_tower.embed_tokens"] == "model.vision_tower.embed_tokens"


def test_remap_prefix_add_onto_linear_weight():
    out = _infer_prefix_and_remap(_lw(["model.layers.0.mlp.gate_proj"]),
                                  ["model.language_model.layers.0.mlp.gate_proj.linear.weight"])
    assert out is not None
    assert out["model.language_model.layers.0.mlp.gate_proj"] == "model.layers.0.mlp.gate_proj"


def test_remap_strip_does_not_drop_semantic_namespace_to_bare_layers():
    out = _infer_prefix_and_remap(
        _lw(["model.vision_tower.layers.0.self_attn.q_proj"]),
        ["layers.0.self_attn.q_proj.weight"],
    )
    assert out is None or out.get("model.vision_tower.layers.0.self_attn.q_proj") == \
        "model.vision_tower.layers.0.self_attn.q_proj"
    assert not (out and out.get("layers.0.self_attn.q_proj") ==
                "model.vision_tower.layers.0.self_attn.q_proj")


def test_remap_strip_still_drops_leading_model_wrapper():
    out = _infer_prefix_and_remap(
        _lw(["model.vision_tower.transformer.layers.0.attention.q_proj"]),
        ["vision_tower.transformer.layers.0.attention.q_proj.weight"])
    assert out is not None
    assert out["vision_tower.transformer.layers.0.attention.q_proj"] == \
        "model.vision_tower.transformer.layers.0.attention.q_proj"


def test_count_fused_named_gate_up_proj_backed_by_per_expert():
    keys = ["model.layers.0.mlp.experts.gate_up_proj"]
    disk = ["model.layers.0.mlp.experts.0.gate_proj.weight", "model.layers.0.mlp.experts.0.up_proj.weight",
            "model.layers.0.mlp.experts.1.gate_proj.weight", "model.layers.0.mlp.experts.1.up_proj.weight"]
    assert _count(keys, disk) == 1


def test_count_native_mxfp4_does_not_count_packed():
    """Native mxfp4 save keeps packed experts unmerged, hence count_packed_mxfp4=False."""
    keys = ["model.layers.0.mlp.experts.gate_up_proj"]
    disk = ["model.layers.0.mlp.experts.gate_up_proj_blocks", "model.layers.0.mlp.experts.gate_up_proj_scales"]
    assert _count_backed_lora_modules(_lw(keys), set(disk), "PreTrainedModel", False,
                                      count_packed_mxfp4=False) == 0
    assert _count_backed_lora_modules(_lw(keys), set(disk), "PreTrainedModel", False,
                                      count_packed_mxfp4=True) == 1


class _Scalar:
    def __getitem__(self, k): return 4.0

def test_get_lora_scaling_active_adapters_plural():
    m = types.SimpleNamespace(active_adapters=["default"], scaling=_Scalar())
    assert _get_lora_scaling(m) == 4.0

def test_get_lora_scaling_active_adapter_singular():
    """Older peft exposes only the singular active_adapter."""
    m = types.SimpleNamespace(active_adapter="default", scaling=_Scalar())
    assert _get_lora_scaling(m) == 4.0

def test_get_lora_scaling_unresolved_returns_zero():
    m = types.SimpleNamespace(active_adapter="missing", scaling={})
    assert _get_lora_scaling(m) == 0.0


class _FakeLoRALinear(nn.Module):
    def __init__(self, n=8, r=4, alpha=8):
        super().__init__()
        self.base_layer = nn.Linear(n, n, bias=False)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(n, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, n, bias=False)})
        self.scaling = {"default": alpha / r}
        self.active_adapter = "default"

class _Inner(nn.Module):
    def __init__(self, n=3):
        super().__init__()
        self.layers = nn.ModuleList([_FakeLoRALinear() for _ in range(n)])

class _PeftLike(nn.Module):
    def __init__(self, inner):
        super().__init__()
        class _BM(nn.Module):
            def __init__(self, m):
                super().__init__(); self.model = m
        self.base_model = _BM(inner)

def test_create_lora_statistics_counts_align_for_unmatched_class():
    """Uncaptured scaling would merge the delta with alpha = 0 (#2966)."""
    model = _PeftLike(_Inner(3))
    lora_weights, _ = create_lora_statistics(model, merge_into_original=True, return_state_dict=False)
    alphas = [v.alpha for v in lora_weights.values() if v.lora_A is not None]
    assert len(alphas) == 3
    assert all(abs(a - 2.0) < 1e-9 for a in alphas)


def test_non_lora_scaled_module_not_misclassified():
    inner = _Inner(2)
    non_lora = nn.Linear(8, 8, bias=False)
    non_lora.scaling = 0.125
    non_lora.active_adapter = "default"
    non_lora.requires_grad_(False)  # As PEFT leaves the base: a trained layer is merged on its own.
    inner.add_module("attn_like", non_lora)
    model = _PeftLike(inner)

    lora_weights, _ = create_lora_statistics(model, merge_into_original=True, return_state_dict=False)
    assert sum(1 for v in lora_weights.values() if v.lora_A is not None) == 2
    assert not any(k.endswith("attn_like") for k in lora_weights)
