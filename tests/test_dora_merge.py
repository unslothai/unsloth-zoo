# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import copy

import pytest
import torch
import torch.nn as nn

from unsloth_zoo.saving_utils import create_lora_statistics, _merge_lora, LoraStats


class _Tiny(nn.Module):
    def __init__(self, d_in=32, d_out=24):
        super().__init__()
        self.q_proj = nn.Linear(d_in, d_out, bias=False)

    def forward(self, x):
        return self.q_proj(x)


def _find_q_stats(lora_weights):
    for v in lora_weights.values():
        if v.lora_A is not None and v.lora_B is not None:
            return v
    return None


def test_dora_merge_matches_peft():
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(0)
    base = _Tiny().to(torch.float32)
    W0 = base.q_proj.weight.detach().clone()

    cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj"], use_dora=True)
    pm = get_peft_model(copy.deepcopy(base), cfg)

    for n, p in pm.named_parameters():
        if n.endswith("lora_B.default.weight"):
            with torch.no_grad():
                p.copy_(torch.randn_like(p) * 0.1)
        if n.endswith("lora_magnitude_vector.default.weight"):
            with torch.no_grad():
                p.add_(torch.randn_like(p) * 0.1)

    merged_peft = copy.deepcopy(pm).merge_and_unload()
    W_peft = None
    for n, p in merged_peft.named_parameters():
        if n.endswith("q_proj.weight"):
            W_peft = p.detach().float().clone()
    assert W_peft is not None

    result = create_lora_statistics(pm, merge_into_original=True, return_state_dict=True)
    lora_weights = result[0] if isinstance(result, tuple) else result
    stats = _find_q_stats(lora_weights)
    assert stats is not None
    assert stats.magnitude is not None, "DoRA magnitude was not captured"

    W_uns = _merge_lora(W0.clone(), stats, "q_proj").cpu().float()

    max_abs = (W_uns - W_peft).abs().max().item()
    assert torch.allclose(W_uns, W_peft, atol=1e-4, rtol=1e-4), f"max abs diff {max_abs}"
    assert (W_uns - W0.float()).abs().max().item() > 1e-3


def test_plain_lora_unaffected():
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(1)
    base = _Tiny().to(torch.float32)
    W0 = base.q_proj.weight.detach().clone()
    cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj"], use_dora=False)
    pm = get_peft_model(copy.deepcopy(base), cfg)
    for n, p in pm.named_parameters():
        if n.endswith("lora_B.default.weight"):
            with torch.no_grad():
                p.copy_(torch.randn_like(p) * 0.1)

    result = create_lora_statistics(pm, merge_into_original=True, return_state_dict=True)
    lora_weights = result[0] if isinstance(result, tuple) else result
    stats = _find_q_stats(lora_weights)
    assert stats is not None and stats.magnitude is None

    W_uns = _merge_lora(W0.clone(), stats, "q_proj").cpu().float()
    expected = W0.float() + stats.alpha * (stats.lora_B.float() @ stats.lora_A.float())
    assert torch.allclose(W_uns, expected, atol=1e-5)


def test_dora_on_moe_expert_is_refused():
    from unsloth_zoo.saving_utils import _merge_moe_fused_gate_up_expert

    E, rank, H, I = 4, 4, 8, 6
    gate_up_W = torch.randn(E, 2 * I, H)
    A = torch.randn(E * rank, H)
    B = torch.randn(2 * I, E * rank)
    stats = LoraStats(None, A, B, 1.0, magnitude=torch.randn(2 * I))
    with pytest.raises(RuntimeError, match="DoRA"):
        _merge_moe_fused_gate_up_expert(gate_up_W, stats, torch.float32)


def test_dora_on_embedding_is_refused():
    """DoRA on Embedding has no lora_A/B, so _merge_lora would silently drop it."""
    from peft import LoraConfig, get_peft_model

    class _WithEmbed(nn.Module):
        def __init__(self, vocab=16, hidden=8):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, hidden)
            self.q_proj = nn.Linear(hidden, hidden, bias=False)

        def forward(self, ids):
            return self.q_proj(self.embed_tokens(ids))

    torch.manual_seed(0)
    cfg = LoraConfig(r=4, lora_alpha=8, use_dora=True,
                     target_modules=["embed_tokens", "q_proj"])
    pm = get_peft_model(_WithEmbed(), cfg)
    with pytest.raises(RuntimeError, match="DoRA"):
        create_lora_statistics(pm, merge_into_original=True, return_state_dict=True)


def test_dora_on_mxfp4_packed_moe_is_refused(monkeypatch, tmp_path):
    """MXFP4 MoE merge calls _merge_lora directly, so it must refuse DoRA itself."""
    import unsloth_zoo.saving_utils as su
    from safetensors.torch import save_file

    E, rank, H, I = 2, 4, 8, 6
    base = "model.layers.0.mlp.experts.gate_up_proj"
    save_file(
        {
            base + "_blocks": torch.zeros(E, 2 * I, H // 2, dtype=torch.uint8),
            base + "_scales": torch.zeros(E, 2 * I, 1, dtype=torch.uint8),
        },
        str(tmp_path / "model.safetensors"),
    )
    monkeypatch.setattr(su, "_convert_lora_keys_to_safetensor_format",
                        lambda lw, keys, model_class_name=None: lw)
    monkeypatch.setattr(su, "convert_moe_packed_tensors",
                        lambda b, s, rows_per_chunk=None: torch.randn(E, 2 * I, H))
    monkeypatch.setattr(su, "_choose_mxfp4_processing_strategy",
                        lambda b, s: ("cuda", 0, 1024))

    A = torch.randn(E * rank, H)
    B = torch.randn(2 * I, E * rank)
    stats = LoraStats(None, A, B, 1.0, magnitude=torch.randn(2 * I))
    with pytest.raises(RuntimeError, match="DoRA"):
        su._merge_and_overwrite_lora_mxfp4(
            str(tmp_path), "model.safetensors", {base: stats},
            torch.float32, "GptOssForCausalLM",
            base_model_is_quantized=True, quant_type="mxfp4",
        )


@pytest.mark.parametrize("use_dora", [False, True])
@pytest.mark.parametrize("conv, kernel", [("Conv1d", 3), ("Conv2d", 1), ("Conv2d", 3), ("Conv3d", (2, 3, 3))])
def test_a_convolution_merges_as_in_peft(conv, kernel, use_dora):
    """Gemma 3n's vision attention is made of 1x1 convolutions, Qwen-VL's patch embedding is a Conv3d."""
    from peft import LoraConfig, get_peft_model
    from unsloth_zoo.saving_utils import LoraStats, _merge_lora

    torch.manual_seed(0)
    model = torch.nn.Sequential(getattr(torch.nn, conv)(6, 10, kernel, bias = False))
    base = model[0].weight.detach().clone()
    model = get_peft_model(model, LoraConfig(r = 4, lora_alpha = 8, target_modules = ["0"], use_dora = use_dora))
    layer = model.base_model.model[0]
    torch.nn.init.normal_(layer.lora_B["default"].weight, std = 0.1)
    magnitude = layer.lora_magnitude_vector["default"].weight if use_dora else None
    stats = LoraStats(
        layer.base_layer, layer.lora_A["default"].weight.detach(), layer.lora_B["default"].weight.detach(),
        layer.scaling["default"], magnitude = magnitude,
    )
    merged = _merge_lora(base.clone(), stats, "conv").cpu()
    layer.merge()
    assert merged.shape == base.shape and not torch.equal(merged, base)
    torch.testing.assert_close(merged, layer.base_layer.weight.detach(), atol = 1e-5, rtol = 1e-5)


def test_a_grouped_convolution_is_still_refused():
    from unsloth_zoo.saving_utils import LoraStats, _merge_lora

    conv = torch.nn.Conv2d(8, 8, 3, groups = 8, bias = False)
    stats = LoraStats(conv, torch.randn(2, 1, 3, 3), torch.randn(8, 2, 1, 1), 1.0)
    with pytest.raises(ValueError, match = "cannot merge a LoRA adapter"):
        _merge_lora(conv.weight.detach().clone(), stats, "conv")
