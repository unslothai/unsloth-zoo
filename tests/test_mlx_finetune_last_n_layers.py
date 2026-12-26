# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import inspect

import pytest


@pytest.fixture(autouse=True, scope="module")
def _install_shim():
    try:
        import mlx  # noqa: F401
    except ImportError:
        from mlx_simulation import simulate_mlx_on_torch
        simulate_mlx_on_torch()


def test_get_peft_model_has_finetune_last_n_layers_param():
    from unsloth_zoo.mlx.loader import FastMLXModel
    sig = inspect.signature(FastMLXModel.get_peft_model)
    assert "finetune_last_n_layers" in sig.parameters
    assert sig.parameters["finetune_last_n_layers"].default is None


def test_get_peft_model_passes_finetune_last_n_layers_through(monkeypatch):
    import unsloth_zoo.mlx.loader as loader_mod

    class FakeLayer: pass
    class FakeInner:
        layers = [FakeLayer() for _ in range(8)]
    class FakeModel:
        model = FakeInner()
        _unsloth_full_finetuning = False
        _is_vlm_model = False
        def freeze(self): pass
        def unfreeze(self, **kwargs): pass
        # get_peft_model's parameter summary walks these.
        def parameters(self): return {}
        def trainable_parameters(self): return {}

    captured = {"calls": []}
    def fake_linear_to_lora_layers(model, num_layers, config):
        captured["calls"].append(num_layers)
        return 1

    import unsloth_zoo.mlx.loader as L
    monkeypatch.setattr(L, "_fix_missing_no_grad", lambda m: None)
    monkeypatch.setattr(L, "_resolve_lora_keys", lambda m, t: [
        "model.layers.0.self_attn.q_proj",
        "model.layers.1.mlp.gate_proj",
    ])
    monkeypatch.setattr(L, "_apply_mlx_lora_initialization", lambda m, init: None)
    monkeypatch.setattr(L, "linear_to_lora_layers", fake_linear_to_lora_layers)

    captured["calls"].clear()
    loader_mod.FastMLXModel.get_peft_model(
        FakeModel(),
        r=8, lora_alpha=16, lora_dropout=0.0,
        target_modules=["q_proj", "gate_proj"],
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        use_gradient_checkpointing=False,
    )
    assert captured["calls"] == [8]

    captured["calls"].clear()
    loader_mod.FastMLXModel.get_peft_model(
        FakeModel(),
        r=8, lora_alpha=16, lora_dropout=0.0,
        target_modules=["q_proj", "gate_proj"],
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        finetune_last_n_layers=5,
        use_gradient_checkpointing=False,
    )
    assert captured["calls"] == [5]

    captured["calls"].clear()
    loader_mod.FastMLXModel.get_peft_model(
        FakeModel(),
        r=8, lora_alpha=16, lora_dropout=0.0,
        target_modules=["q_proj", "gate_proj"],
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        finetune_last_n_layers=999,
        use_gradient_checkpointing=False,
    )
    assert captured["calls"] == [8]

    captured["calls"].clear()
    loader_mod.FastMLXModel.get_peft_model(
        FakeModel(),
        r=8, lora_alpha=16, lora_dropout=0.0,
        target_modules=["q_proj", "gate_proj"],
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        finetune_last_n_layers=0,
        use_gradient_checkpointing=False,
    )
    assert captured["calls"] == [1]
