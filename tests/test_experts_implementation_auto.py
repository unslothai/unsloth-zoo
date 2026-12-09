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

"""transformers 5.27 resolves an unset experts implementation to "auto"; FP4 / FP8 experts must keep LoRA and Unsloth's FP8 path."""
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("peft")


def _fp8_interface_or_skip():
    try:
        from transformers.integrations.finegrained_fp8 import ALL_FP8_EXPERTS_FUNCTIONS, FP8ExpertsInterface
    except Exception:
        pytest.skip("this transformers has no FP8 experts interface")
    return ALL_FP8_EXPERTS_FUNCTIONS, FP8ExpertsInterface


def _tiny_deepseek_v4_fp4():
    try:
        from transformers import DeepseekV4Config, DeepseekV4ForCausalLM
    except Exception:
        pytest.skip("this transformers has no DeepSeek-V4")
    config = DeepseekV4Config(
        vocab_size = 64, hidden_size = 32, moe_intermediate_size = 16, num_hidden_layers = 1,
        num_attention_heads = 2, head_dim = 16, q_lora_rank = 16, n_routed_experts = 4,
        num_experts_per_tok = 2, o_groups = 1, o_lora_rank = 16, index_n_heads = 2,
        index_head_dim = 16, index_topk = 4, qk_rope_head_dim = 8, max_position_embeddings = 64,
    )
    config.expert_dtype = "fp4"
    return DeepseekV4ForCausalLM(config)


def _pack_experts_as_fp4(experts):
    # Same layout as an FP4 checkpoint: int8 holding two e2m1 values per byte, one e8m0 scale per 32 inputs.
    torch.manual_seed(0)
    e8m0 = getattr(torch, "float8_e8m0fnu", torch.uint8)
    for name in ("gate_up_proj", "down_proj"):
        E, M, K = getattr(experts, name).shape
        packed = torch.randint(0, 256, (E, M, K // 2), dtype = torch.uint8).view(torch.int8)
        scale = torch.full((E, M, max(1, K // 32)), 127, dtype = torch.uint8)
        scale = scale.view(e8m0) if e8m0 is not torch.uint8 else scale
        setattr(experts, name, torch.nn.Parameter(packed, requires_grad = False))
        setattr(experts, f"{name}_scale_inv", torch.nn.Parameter(scale, requires_grad = False))
    return experts


def test_lora_on_fp4_experts_with_the_default_experts_implementation():
    from peft import LoraConfig, get_peft_model
    from unsloth_zoo.temporary_patches.moe_experts_interface import patch_experts_interface
    from unsloth_zoo.temporary_patches.moe_utils_fp8 import patch_peft_param_wrapper_fp4_expert_shape
    patch_experts_interface()
    patch_peft_param_wrapper_fp4_expert_shape()
    model = _tiny_deepseek_v4_fp4()
    implementation = model.config._experts_implementation
    # FP4-packed experts keep transformers' own default ("grouped_mm" before 5.27, "auto" from 5.27).
    assert implementation in ("grouped_mm", "auto"), implementation
    experts = _pack_experts_as_fp4(model.model.layers[0].mlp.experts)
    lora = LoraConfig(r = 4, target_modules = [], target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"])
    model = get_peft_model(model, lora)
    shapes = {
        n: tuple(p.shape) for n, p in model.named_parameters()
        if "lora_" in n and "experts" in n
    }
    assert len(shapes) == 4, shapes
    # LoRA is sized on the logical (unpacked) K, never the packed K // 2.
    assert {d for s in shapes.values() for d in s} >= {32, 16 * 2}
    assert experts.gate_up_proj._original_shape == (4, 32, 32)
    assert experts.down_proj._original_shape == (4, 32, 16)


def test_fp4_lora_guard_accepts_auto_and_still_refuses_eager():
    from types import SimpleNamespace
    from peft import LoraConfig
    from peft.tuners.lora.layer import ParamWrapper
    from unsloth_zoo.temporary_patches.moe_utils_fp8 import patch_peft_param_wrapper_fp4_expert_shape
    patch_peft_param_wrapper_fp4_expert_shape()

    class Experts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = torch.nn.Parameter(torch.zeros(2, 8, 32, dtype = torch.int8), requires_grad = False)
            self.gate_up_proj_scale_inv = torch.nn.Parameter(torch.zeros(2, 8, 2, dtype = torch.uint8), requires_grad = False)
            self.num_experts = 2

    config = LoraConfig(r = 4, target_parameters = ["gate_up_proj"])
    for impl in ("auto", "grouped_mm", "batched_mm"):
        module = Experts()
        module.config = SimpleNamespace(_experts_implementation = impl)
        wrapper = ParamWrapper(module, "default", parameter_name = "gate_up_proj", config = config, r = 4)
        assert wrapper.get_param().shape == (2, 8, 64)
    for impl in ("eager", "deepgemm_megamoe"):
        module = Experts()
        module.config = SimpleNamespace(_experts_implementation = impl)
        with pytest.raises(NotImplementedError, match = impl):
            ParamWrapper(module, "default", parameter_name = "gate_up_proj", config = config, r = 4)


def test_fp8_auto_routes_through_unsloth_and_is_only_added_where_registered(monkeypatch):
    interface, interface_cls = _fp8_interface_or_skip()
    from unsloth_zoo.temporary_patches import moe_utils_fp8 as fp8
    transformers_has_auto = "auto" in interface_cls._global_mapping
    fp8.patch_fp8_experts_interface()
    # Older transformers must not learn a new valid name from Unsloth.
    assert ("auto" in interface) == transformers_has_auto
    for key in ("grouped_mm", "batched_mm", "unsloth") + (("auto",) if transformers_has_auto else ()):
        assert interface[key].__name__ == "_unsloth_fp8_dispatch", key
    if not transformers_has_auto:
        return
    calls = []
    monkeypatch.setattr(fp8, "forward_moe_backend_fp8", lambda self, h, i, w: calls.append("unsloth") or h)
    monkeypatch.setattr(fp8, "_experts_are_fp4", lambda module: False)
    monkeypatch.setattr(fp8, "_experts_are_expert_parallel", lambda module: False)
    hidden = torch.zeros(3, 4)
    out = interface["auto"](torch.nn.Module(), hidden, torch.zeros(3, 2, dtype = torch.long), torch.ones(3, 2))
    assert out is hidden and calls == ["unsloth"]
