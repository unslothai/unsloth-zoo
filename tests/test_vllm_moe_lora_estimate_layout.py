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

"""Expert LoRA shapes per layer and LoRA slot, from vllm/lora/layers/fused_moe.py; 2D not-gated and 3D are 0.29.0 only."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import importlib.util
import pytest
from transformers import Qwen2MoeConfig, Qwen3MoeConfig

from unsloth_zoo import vllm_utils

GB = 1024 ** 3

VLLM_EXPERT_LORA_SHAPES = {
    "2d_gated": (
        lambda E, r, H, I: [(E, r, H), (E, r, H), (E, r, I)],
        lambda E, r, H, I: [(E, I, r), (E, I, r), (E, H, r)],
    ),
    "2d_not_gated": (
        lambda E, r, H, I: [(E, r, H), (E, r, I)],
        lambda E, r, H, I: [(E, I, r), (E, H, r)],
    ),
    "3d": (
        lambda E, r, H, I: [(E, r, H), (E, r, I)],
        lambda E, r, H, I: [(E, 2 * I, r), (E, H, r)],
    ),
}
LAYOUTS = {"2d_gated": (False, True), "2d_not_gated": (False, False), "3d": (True, True)}


def _numel(shapes):
    total = 0
    for shape in shapes:
        n = 1
        for d in shape: n *= d
        total += n
    return total


def _table_bytes(name, config, r):
    E, H, I = config.num_experts, config.hidden_size, config.moe_intermediate_size
    a, b = VLLM_EXPERT_LORA_SHAPES[name]
    return config.num_hidden_layers * (_numel(a(E, r, H, I)) + _numel(b(E, r, H, I))) * 2


def _qwen3_30b_a3b():
    return Qwen3MoeConfig(
        vocab_size = 151936, hidden_size = 2048, intermediate_size = 6144, moe_intermediate_size = 768,
        num_experts = 128, num_experts_per_tok = 8, num_attention_heads = 32, num_key_value_heads = 4,
        head_dim = 128, max_position_embeddings = 40960, tie_word_embeddings = False, num_hidden_layers = 48,
    )


def _qwen2_moe():
    # Not a 3D MoE model in vLLM, so it gets the 2D wrapper on every version.
    return Qwen2MoeConfig(
        vocab_size = 151936, hidden_size = 2048, intermediate_size = 5632, moe_intermediate_size = 1408,
        shared_expert_intermediate_size = 5632, num_experts = 60, num_experts_per_tok = 4,
        num_attention_heads = 16, num_key_value_heads = 16, num_hidden_layers = 24,
        max_position_embeddings = 8192, tie_word_embeddings = False,
    )


def _kv_gb(config, monkeypatch, **kwargs):
    monkeypatch.setattr(vllm_utils, "get_mem_info", lambda: (80 * GB, 80 * GB))
    return vllm_utils.approximate_vllm_memory_usage(
        config, account_for_gradients = False, cuda_graph_overhead = False, gpu_memory_utilization = 1.0,
        max_seq_length = 4096, **kwargs,
    )[3]


def _lora_gap(config, monkeypatch, r, **kwargs):
    return _kv_gb(config, monkeypatch, enable_lora = False) - \
        _kv_gb(config, monkeypatch, enable_lora = True, max_lora_rank = r, **kwargs)


@pytest.mark.parametrize("name", ["2d_gated", "2d_not_gated"])
@pytest.mark.parametrize("r", [16, 64])
def test_each_layout_charges_vllms_buffers(name, r, monkeypatch):
    config = _qwen3_30b_a3b()
    got = _lora_gap(config, monkeypatch, r, moe_lora_layout = LAYOUTS[name]) - \
        _lora_gap(config, monkeypatch, r, moe_lora_layout = LAYOUTS["3d"])
    want = _table_bytes(name, config, r) - _table_bytes("3d", config, r)
    assert got == pytest.approx(want / GB, rel = 1e-3, abs = 1e-6)


def test_3d_layout_total_matches_table(monkeypatch):
    # Attention LoRA is the same in both layouts and cancels in the difference, leaving the expert buffers.
    config, r = _qwen3_30b_a3b(), 64
    gated_2d = _lora_gap(config, monkeypatch, r, moe_lora_layout = LAYOUTS["2d_gated"])
    assert gated_2d - _lora_gap(config, monkeypatch, r, moe_lora_layout = LAYOUTS["3d"]) == \
        pytest.approx(1.5, rel = 1e-3)
    assert _table_bytes("2d_gated", config, r) / GB == pytest.approx(6.1875)
    assert _table_bytes("3d", config, r) / GB == pytest.approx(4.6875)


def test_default_layout_for_a_2d_moe_model_is_gated_2d(monkeypatch):
    config, r = _qwen2_moe(), 16
    default = _lora_gap(config, monkeypatch, r)
    explicit = _lora_gap(config, monkeypatch, r, moe_lora_layout = LAYOUTS["2d_gated"])
    assert default == pytest.approx(explicit, rel = 1e-9)
    E, H = config.num_experts, config.hidden_size
    three_d = _lora_gap(config, monkeypatch, r, moe_lora_layout = LAYOUTS["3d"])
    assert default - three_d == pytest.approx(config.num_hidden_layers * E * r * H * 2 / GB, rel = 1e-3)


def test_default_estimate_charges_each_expert_at_vllms_2d_size(monkeypatch):
    r = 32
    many, few = _qwen2_moe(), _qwen2_moe()
    few.num_experts = 40
    got = _lora_gap(many, monkeypatch, r) - _lora_gap(few, monkeypatch, r)
    want = _table_bytes("2d_gated", many, r) - _table_bytes("2d_gated", few, r)
    assert got == pytest.approx(want / GB, rel = 1e-3)


@pytest.mark.skipif(importlib.util.find_spec("vllm") is None, reason = "needs vLLM to read its LoRA wrappers")
def test_layout_follows_the_installed_vllm():
    try:
        from vllm.lora.layers import fused_moe
    except Exception as e:
        pytest.skip(f"vLLM does not import here: {e}")
    has_3d = hasattr(fused_moe, "FusedMoE3DWithLoRA")
    try:
        stacked = vllm_utils._stacked_moe_lora_class("qwen3_moe") is not None
    except Exception:
        stacked = False
    # patch_vllm_stacked_moe_lora marks Qwen3-MoE as 3D only when transformers stacks the experts.
    assert vllm_utils._vllm_moe_lora_layout(_qwen3_30b_a3b()) == (has_3d and stacked, True)
    assert vllm_utils._vllm_moe_lora_layout(_qwen2_moe()) == (False, True)


def _fake_vllm(monkeypatch, models):
    import types
    fused_moe = types.ModuleType("vllm.lora.layers.fused_moe")
    fused_moe.FusedMoEWithLoRA = type("FusedMoEWithLoRA", (), {"__init__": lambda self: None})
    fused_moe.FusedMoE3DWithLoRA = type("FusedMoE3DWithLoRA", (), {})
    registry = types.ModuleType("vllm.model_executor.models.registry")
    registry.ModelRegistry = types.SimpleNamespace(_try_load_model_cls = models.get)
    for name in ("vllm", "vllm.lora", "vllm.lora.layers", "vllm.model_executor", "vllm.model_executor.models"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.lora.layers.fused_moe", fused_moe)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.registry", registry)


def test_layout_reads_the_registered_class(monkeypatch):
    import types
    stacked = type("Stacked", (), {"is_3d_moe_weight": True})
    _fake_vllm(monkeypatch, {"Qwen4ExpForConditionalGeneration": stacked, "Plain2D": type("Plain2D", (), {})})
    # Qwen4 MoE on a vLLM without that architecture runs as Qwen4Exp, which Unsloth marks 3D.
    qwen4_moe = types.SimpleNamespace(model_type = "qwen4_moe", architectures = ["Qwen4MoeForConditionalGeneration"])
    assert vllm_utils._vllm_moe_lora_layout(qwen4_moe) == (True, True)
    plain = types.SimpleNamespace(model_type = "plain_moe", architectures = ["Plain2D"])
    assert vllm_utils._vllm_moe_lora_layout(plain) == (False, True)
    unknown = types.SimpleNamespace(model_type = "plain_moe", architectures = ["Unknown"])
    assert vllm_utils._vllm_moe_lora_layout(unknown) == (False, True)


@pytest.mark.parametrize("model_type, arch", [("qwen3_moe", "Qwen3MoeForCausalLM"),
                                              ("deepseek_v2", "DeepseekV2ForCausalLM"),
                                              ("deepseek_v3", "DeepseekV3ForCausalLM")])
@pytest.mark.parametrize("stacked", [True, False])
def test_stacked_types_follow_the_patch(monkeypatch, model_type, arch, stacked):
    """transformers 4.x keeps per-expert modules, so patch_vllm_stacked_moe_lora declines, vLLM keeps
    is_3d_moe_weight False and builds the 2D wrapper; the estimate must charge 2D there."""
    import types
    vllm_cls = type(arch, (), {})
    _fake_vllm(monkeypatch, {arch: vllm_cls})

    def stacked_class(name):
        if not stacked:
            raise ImportError("transformers has no stacked experts class")
        return vllm_cls

    monkeypatch.setattr(vllm_utils, "_stacked_moe_lora_class", stacked_class)
    config = types.SimpleNamespace(model_type = model_type, architectures = [arch])
    assert vllm_utils.patch_vllm_stacked_moe_lora(config) is stacked
    assert getattr(vllm_cls, "is_3d_moe_weight", False) is stacked
    assert vllm_utils._vllm_moe_lora_layout(config) == (stacked, True)
