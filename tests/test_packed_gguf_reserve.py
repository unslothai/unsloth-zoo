# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""offload_layers = "auto" leaves room for the layer a packed GGUF recompute keeps decoded; other loads plan as before."""

import types

import pytest
import torch
from torch import nn

import unsloth_zoo  # noqa: F401
from unsloth_zoo import block_swap, device_map_planner

GIB = 2**30
HIDDEN, WIDE, VOCAB, LAYERS = 6656, 19968, 202048, 52
CONFIG = types.SimpleNamespace(
    model_type = "muse_glimmer_text", hidden_size = HIDDEN, intermediate_size = WIDE, vocab_size = VOCAB,
    num_attention_heads = 32, head_dim = 128, num_hidden_layers = LAYERS,
)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        for name, i, o in (("q", HIDDEN, 4096), ("k", HIDDEN, 256), ("v", HIDDEN, 256), ("o", 4096, HIDDEN),
                           ("gate", HIDDEN, WIDE), ("up", HIDDEN, WIDE), ("down", WIDE, HIDDEN)):
            setattr(self, name, nn.Linear(i, o, bias = False))


def _layers(n = LAYERS):
    with torch.device("meta"):
        return [Layer() for _ in range(n)]


def _reserve(tokens, decoded):
    lora = device_map_planner._lora_training_bytes(block_swap.lora_param_count(_layers(), 16))
    return block_swap.estimate_training_reserve_bytes(
        CONFIG, tokens, extra_bytes = lora, flash_attention = True, small_logits = False, decoded_bytes = decoded) / GIB


# GiB above the loaded model, cache included: Muse Glimmer 30B GGUF, LoRA rank 16 on all layers, RTX 3090.
@pytest.mark.parametrize("compiled, tokens, needed", [
    (True, 1024, 2.45), (True, 2048, 2.67), (True, 4096, 3.36), (False, 1024, 2.49), (False, 2048, 3.11), (False, 4096, 4.37),
])
def test_the_reserve_covers_the_measured_step(monkeypatch, compiled, tokens, needed):
    monkeypatch.setenv("UNSLOTH_COMPILE_DISABLE", "0" if compiled else "1")
    decoded = block_swap.decoded_layer_bytes(_layers(1))
    assert decoded == 2 * (HIDDEN * (4096 + 256 + 256 + 4096) + 3 * HIDDEN * WIDE)
    assert needed <= _reserve(tokens, decoded) <= needed + 0.6


def test_other_loads_keep_their_reserve(monkeypatch):
    monkeypatch.setenv("UNSLOTH_COMPILE_DISABLE", "1")
    lora = 10**8
    for f in (block_swap.estimate_training_reserve_bytes, block_swap.training_step_bytes):
        before = f(CONFIG, 4096, extra_bytes = lora, flash_attention = False)
        monkeypatch.setenv("UNSLOTH_COMPILE_DISABLE", "0")
        assert before == f(CONFIG, 4096, extra_bytes = lora, flash_attention = False)
        monkeypatch.setenv("UNSLOTH_COMPILE_DISABLE", "1")


def test_only_packed_linears_count():
    layer = _layers(1)[0]
    layer.q.packed = True
    assert block_swap.decoded_layer_bytes([layer], lambda m: getattr(m, "packed", False)) == 2 * HIDDEN * 4096


def test_the_plan_asks_the_quantizer(monkeypatch):
    seen = []
    real = block_swap.estimate_training_reserve_bytes
    monkeypatch.setattr(block_swap, "estimate_training_reserve_bytes",
                        lambda *a, decoded_bytes = 0, **k: seen.append(decoded_bytes) or real(*a, decoded_bytes = decoded_bytes, **k))
    model = nn.Module()
    model.config, model.model = CONFIG, nn.Module()
    model.model.layers = nn.ModuleList(_layers(4))
    for packed in (False, True):
        seen.clear()
        quantizer = types.SimpleNamespace(keeps_decoded_layer = True) if packed else None
        monkeypatch.setattr(device_map_planner, "_compute_module_sizes", lambda m, q = None: {
            "": 4 * GIB, **{f"model.layers.{i}": GIB for i in range(4)}})
        monkeypatch.setattr(device_map_planner, "_adjust_budgets_for_quantizer", lambda b, q: (b, None))
        monkeypatch.setattr(device_map_planner, "_usable_devices", lambda m: [0])
        device_map_planner.plan_block_swap(model = model, hf_quantizer = quantizer, max_memory = {0: 40 * GIB})
        assert all(bool(x) is packed for x in seen) and seen


def test_a_margin_counts_the_room_the_reserve_has_already(monkeypatch):
    model = nn.Module()
    model.config, model.model = CONFIG, nn.Module()
    model.model.layers = nn.ModuleList(_layers(4))
    monkeypatch.setattr(device_map_planner, "_compute_module_sizes", lambda m, q = None: {
        "": 4 * GIB, **{f"model.layers.{i}": GIB for i in range(4)}})
    monkeypatch.setattr(device_map_planner, "_usable_devices", lambda m: [0])

    def plan(margin):
        return device_map_planner.plan_block_swap(
            model = model, max_memory = {0: 40 * GIB}, margin_bytes = margin).reserve_bytes

    step = plan(8 * GIB) - 8 * GIB
    assert plan(0) == plan(1 << 20) > step > 0


@pytest.mark.parametrize("packed", [False, True])
def test_a_tight_card_keeps_the_margin_where_it_fits(monkeypatch, packed):
    model = nn.Module()
    model.config, model.model = CONFIG, nn.Module()
    model.model.layers = nn.ModuleList(_layers(8))
    monkeypatch.setattr(device_map_planner, "_compute_module_sizes", lambda m, q = None: {
        "": 8 * GIB, **{f"model.layers.{i}": GIB for i in range(8)}})
    monkeypatch.setattr(device_map_planner, "_adjust_budgets_for_quantizer", lambda b, q: (b, None))
    monkeypatch.setattr(device_map_planner, "_usable_devices", lambda m: [0])
    monkeypatch.setattr(block_swap, "_SMALL_LOGITS_LOADS", set())
    margin = 768 << 20
    lora = device_map_planner._lora_training_bytes(block_swap.lora_param_count(_layers(8), 16))
    step = block_swap.training_step_bytes(
        CONFIG, 512, extra_bytes = lora, decoded_bytes = block_swap.decoded_layer_bytes(_layers(1)) if packed else 0)

    def plan(card, margin_bytes):
        try:
            return device_map_planner.plan_block_swap(
                model = model, max_memory = {0: card}, seq_len = 512, margin_bytes = margin_bytes,
                hf_quantizer = types.SimpleNamespace(keeps_decoded_layer = True) if packed else None)
        except device_map_planner.DeviceMapInfeasible:
            return None

    kept = dropped = 0
    for card in range(4 * GIB, 9 * GIB, 64 << 20):
        with_margin, without = plan(card, margin), plan(card, 0)
        assert (with_margin is None) is (without is None)
        if with_margin is None or "batches of" not in with_margin.reserve_basis:
            continue
        if with_margin.reserve_bytes >= step + margin:
            kept += 1
        else:
            dropped += 1
            assert (with_margin.layers, with_margin.reserve_bytes) == (without.layers, without.reserve_bytes)
    assert kept and dropped
