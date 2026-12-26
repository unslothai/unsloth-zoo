# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import json
import os
import sys
import types

import pytest
import torch

pytest.importorskip("compressed_tensors")
pytest.importorskip("accelerate")
pytest.importorskip("safetensors")
transformers = pytest.importorskip("transformers")
# transformers 4.x keeps per-expert Linears its quantizer already sizes.
pytestmark = pytest.mark.skipif(int(transformers.__version__.split(".")[0]) < 5, reason = "transformers 4.x")

from safetensors.torch import save_file  # noqa: E402

from unsloth_zoo import device_map_planner as planner  # noqa: E402
from unsloth_zoo.block_swap import swap_indices  # noqa: E402

L, E, H, FF, V = 12, 8, 256, 128, 512


@pytest.fixture(autouse = True)
def packed_loader(monkeypatch):
    """The planner requires unsloth's packed expert loader patch before sizing packed."""
    from transformers.quantizers.quantizer_compressed_tensors import CompressedTensorsHfQuantizer

    original = CompressedTensorsHfQuantizer._process_model_before_weight_loading

    def hook(self, model, **kwargs):
        return original(self, model, **kwargs)

    hook._unsloth_packed_experts = True
    monkeypatch.setattr(CompressedTensorsHfQuantizer, "_process_model_before_weight_loading", hook)
    return original
# Codes are two per byte, fp8 scales one per 16, plus one fp32 global each.
CODES = E * 3 * FF * H // 2
KEPT = E * 3 * FF * H // 16 + E * 3 * 4
PACKED = CODES + KEPT


def _write(path, experts = E, fmt = "nvfp4", projs = ("gate_proj", "up_proj", "down_proj")):
    config = {
        "architectures": ["OlmoeForCausalLM"], "model_type": "olmoe", "hidden_size": H, "intermediate_size": FF,
        "num_attention_heads": 4, "num_key_value_heads": 4, "num_hidden_layers": L, "num_experts": E,
        "num_experts_per_tok": 2, "vocab_size": V, "max_position_embeddings": 512, "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized",
            "quantization_status": "compressed", "ignore": ["lm_head", "re:.*self_attn.*", "re:.*mlp.gate$"],
            "config_groups": {"group_0": {
                "targets": ["Linear"], "format": "nvfp4-pack-quantized",
                "weights": {"num_bits": 4, "type": "float", "symmetric": True, "strategy": "tensor_group",
                            "group_size": 16, "dynamic": False, "observer": "minmax",
                            "scale_dtype": "torch.float8_e4m3fn"},
            }},
        },
    }
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f)
    tensors = {}
    for layer in range(L):
        for e in range(experts):
            for proj, (n, k) in (("gate_proj", (FF, H)), ("up_proj", (FF, H)), ("down_proj", (H, FF))):
                if proj not in projs:
                    continue
                base = f"model.layers.{layer}.mlp.experts.{e}.{proj}"
                if fmt == "nvfp4":
                    tensors[base + ".weight_packed"] = torch.zeros(n, k // 2, dtype = torch.uint8)
                    tensors[base + ".weight_scale"] = torch.zeros(n, k // 16, dtype = torch.float8_e4m3fn)
                    tensors[base + ".weight_global_scale"] = torch.ones(1, dtype = torch.float32)
                else:
                    tensors[base + ".weight"] = torch.zeros(n, k, dtype = torch.bfloat16)
    save_file(tensors, os.path.join(path, "model.safetensors"))
    return str(path)


def _layer_sizes(path):
    model, quantizer, _ = planner.build_meta_model(path, dtype = torch.bfloat16)
    sizes = planner._compute_module_sizes(model, quantizer)
    return model, quantizer, sizes


def test_packed_experts_are_charged_their_checkpoint_bytes(tmp_path):
    model, quantizer, sizes = _layer_sizes(_write(tmp_path))
    stacks = planner._packed_stack_bytes(model)
    assert len(stacks) == 2 * L
    experts = model.model.layers[0].mlp.experts
    assert sizes["model.layers.0.mlp.experts"] == PACKED
    assert sum(kept for _, kept in stacks.values()) == L * KEPT
    dense = sum(p.numel() * p.element_size() for p in experts.parameters())
    assert dense == E * 3 * FF * H * 2
    os.environ["UNSLOTH_PACKED_EXPERTS"] = "0"
    try:
        _, _, plain = _layer_sizes(str(tmp_path))
    finally:
        del os.environ["UNSLOTH_PACKED_EXPERTS"]
    assert plain["model.layers.0.mlp.experts"] == dense
    assert sizes[""] == plain[""] - L * (dense - PACKED)


def test_swapped_layers_keep_their_scales_resident(tmp_path):
    model, quantizer, sizes = _layer_sizes(_write(tmp_path))
    plan = planner.plan_block_swap(
        model = model, hf_quantizer = quantizer, max_memory = {0: int(sizes[""] * 0.7)},
        reserve_bytes = 0, safety_bytes = 0, headroom_bytes = 0, placement = "spread",
    )
    assert 0 < plan.layers < L
    swapped = swap_indices(L, plan.layers, "spread")
    assert plan.swapped_bytes == sum(sizes[f"model.layers.{i}"] - KEPT for i in swapped)


def test_auto_offloads_fewer_layers_than_at_16_bit(tmp_path):
    path = _write(tmp_path)
    model, quantizer, sizes = _layer_sizes(path)
    budget = {0: int(sizes[""] * 1.05)}
    packed = planner.plan_block_swap(model = model, hf_quantizer = quantizer, max_memory = budget, reserve_bytes = 0)
    os.environ["UNSLOTH_PACKED_EXPERTS"] = "0"
    try:
        model16, q16, _ = _layer_sizes(path)
        dense = planner.plan_block_swap(model = model16, hf_quantizer = q16, max_memory = budget, reserve_bytes = 0)
    finally:
        del os.environ["UNSLOTH_PACKED_EXPERTS"]
    assert packed.layers == 0 < dense.layers


@pytest.mark.parametrize("case", [
    {"experts": E - 1}, {"fmt": "bf16"}, {"projs": ("gate_proj", "up_proj")}, {"projs": ("gate_proj",)},
])
def test_experts_the_loader_would_not_pack_stay_16_bit(tmp_path, case):
    path = _write(tmp_path, **case)
    model, _, sizes = _layer_sizes(path)
    assert planner._packed_stack_bytes(model) == {}
    assert sizes["model.layers.0.mlp.experts"] == E * 3 * FF * H * 2


def test_without_the_packed_loader_experts_stay_16_bit(tmp_path, monkeypatch, packed_loader):
    from transformers.quantizers.quantizer_compressed_tensors import CompressedTensorsHfQuantizer

    monkeypatch.setattr(CompressedTensorsHfQuantizer, "_process_model_before_weight_loading", packed_loader)
    model, _, sizes = _layer_sizes(_write(tmp_path))
    assert planner._packed_stack_bytes(model) == {}
    assert sizes["model.layers.0.mlp.experts"] == E * 3 * FF * H * 2


@pytest.mark.parametrize("fmt, handled, joins", (
    ("nvfp4_modelopt", True, True), ("nvfp4_modelopt", False, True),
    ("fp8_row", True, False), ("fp8_row", False, False), ("fp8_row", True, True), ("fp8_row", True, None),
))
def test_experts_without_a_gate_are_charged_packed_when_the_loader_keeps_them(monkeypatch, fmt, handled, joins):
    nemotron = pytest.importorskip("transformers.models.nemotron_h.modeling_nemotron_h")
    if not hasattr(nemotron, "NemotronHExperts"):
        pytest.skip("this transformers keeps one Linear per expert")
    if not hasattr(nemotron.NemotronHExperts.forward, "__wrapped__"):
        pytest.skip("this transformers has no choice of experts implementation for Nemotron-H")
    loader = types.SimpleNamespace(_runs_packed = lambda *args: True)
    if joins is not None:
        loader._transformers_joins_experts = lambda *args: joins
    monkeypatch.setitem(sys.modules, "unsloth.models.packed_expert_loader", loader)
    config = transformers.NemotronHConfig(
        vocab_size = V, hidden_size = H, layers_block_type = ["mlp", "moe"], num_hidden_layers = 2, intermediate_size = FF,
        moe_intermediate_size = FF, moe_shared_expert_intermediate_size = FF, n_routed_experts = E,
        num_experts_per_tok = 2, num_attention_heads = 4, num_key_value_heads = 4,
    )
    with torch.device("meta"):
        model = transformers.NemotronHForCausalLM(config)
    model.config._experts_implementation = "unsloth" if handled else "grouped_mm"
    entries = []
    for prefix in ("backbone.layers.1", "mtp.layers.1"):   # the prediction layers count from 0 again
        for e in range(E):
            for proj, (n, k) in (("up_proj", (FF, H)), ("down_proj", (H, FF))):
                key = f"{prefix}.mixer.experts.{e}.{proj}"
                if fmt == "fp8_row":
                    entries += [(f"{key}.weight", "F8_E4M3", (n, k)), (f"{key}.weight_scale", "F32", (n, 1))]
                else:
                    entries += [(f"{key}.weight", "U8", (n, k // 2)), (f"{key}.weight_scale", "F8_E4M3", (n, k // 16)),
                                (f"{key}.weight_scale_2", "F32", ())]
    quantizer = type("CompressedTensorsHfQuantizer", (), {"quantization_config": None})()
    stacks = planner.packed_expert_stack_bytes(model, quantizer, entries)
    if not handled or (fmt == "fp8_row" and joins is not False):   # transformers joins the FP8 experts in 16 bit
        return pytest.fail("counted packed") if stacks else None
    codes = E * 2 * FF * H // (1 if fmt == "fp8_row" else 2)
    scales = E * (FF + H) * 4 if fmt == "fp8_row" else E * 2 * FF * H // 16 + E * 2 * 4
    assert set(stacks) == {f"model.layers.1.mixer.experts.{n}" for n in ("up_proj", "down_proj")}
    assert sum(n for n, _ in stacks.values()) == codes + scales
    assert sum(kept for _, kept in stacks.values()) == scales


@pytest.mark.parametrize("joins", (True, False))
def test_fp8_with_a_scale_per_row_is_charged_as_the_loader_leaves_it(tmp_path, monkeypatch, joins):
    monkeypatch.setitem(sys.modules, "unsloth.models.packed_expert_loader", types.SimpleNamespace(
        _transformers_joins_experts = lambda model, stack: joins,
    ))
    model, quantizer, _ = planner.build_meta_model(_write(tmp_path), dtype = torch.bfloat16)
    entries = [
        (f"model.layers.{layer}.mlp.experts.{e}.{proj}.{suffix}", dtype, (n, k if suffix == "weight" else 1))
        for layer in range(L) for e in range(E)
        for proj, n, k in (("gate_proj", FF, H), ("up_proj", FF, H), ("down_proj", H, FF))
        for suffix, dtype in (("weight", "F8_E4M3"), ("weight_scale", "BF16"))
    ]
    stacks = planner.packed_expert_stack_bytes(model, quantizer, entries)
    assert len(stacks) == (0 if joins else 2 * L)
    want = 0 if joins else L * E * (3 * FF * H + 2 * (2 * FF + H))
    assert 0 <= want - sum(n for n, _ in stacks.values()) <= len(stacks)   # each size is rounded down
