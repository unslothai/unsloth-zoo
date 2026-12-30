# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import types

import pytest
import torch
import torch.nn as nn

pytest.importorskip("transformers.integrations.moe")

from unsloth_zoo.temporary_patches.moe_experts_interface import (
    UNSLOTH_EXPERTS_IMPLEMENTATION,
    expert_forward_is_handled,
    patch_experts_interface,
    unsloth_experts_forward,
    _unsloth_experts_dispatch,
)
from unsloth_zoo.temporary_patches.moe_utils import forward_moe_backend


def _transformers_default_experts():
    from transformers.integrations.moe import ExpertsInterface
    return "auto" if "auto" in getattr(ExpertsInterface, "_global_mapping", {}) else "grouped_mm"


@pytest.fixture(autouse = True)
def _restore_transformers_experts_state():
    from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS
    from transformers.modeling_utils import PreTrainedModel
    getter = PreTrainedModel.__dict__.get("get_correct_experts_implementation")
    local = dict(getattr(ALL_EXPERTS_FUNCTIONS, "_local_mapping", {}))
    yield
    if getter is not None:
        PreTrainedModel.get_correct_experts_implementation = getter
    if hasattr(ALL_EXPERTS_FUNCTIONS, "_local_mapping"):
        ALL_EXPERTS_FUNCTIONS._local_mapping.clear()
        ALL_EXPERTS_FUNCTIONS._local_mapping.update(local)


def _experts(cls_forward, module_name, has_gate = True, implementation = None, wrapped = False):
    def forward(self, hidden_states, top_k_index, top_k_weights):
        return hidden_states
    forward.__module__ = module_name
    if wrapped:
        forward.__wrapped__ = cls_forward
    cls = type("SomeExperts", (nn.Module,), {"forward": forward})
    m = cls()
    m.gate_up_proj = nn.Parameter(torch.zeros(2, 8, 4))
    m.down_proj = nn.Parameter(torch.zeros(2, 4, 4))
    m.has_gate = has_gate
    m.config = types.SimpleNamespace(_experts_implementation = implementation)
    return m


def test_registered_and_default():
    from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS
    from transformers.modeling_utils import PreTrainedModel
    patch_experts_interface()
    assert ALL_EXPERTS_FUNCTIONS[UNSLOTH_EXPERTS_IMPLEMENTATION] is unsloth_experts_forward
    dummy = types.SimpleNamespace(_grouped_mm_can_dispatch = lambda: True)
    getter = PreTrainedModel.get_correct_experts_implementation
    assert getter(dummy, None) == UNSLOTH_EXPERTS_IMPLEMENTATION
    assert getter(dummy, "grouped_mm") == "grouped_mm"


def test_handled_when_forward_is_unsloths():
    cls = type("PatchedExperts", (nn.Module,), {"forward": forward_moe_backend})
    m = cls()
    assert expert_forward_is_handled(m)


def test_handled_via_decorated_class_and_config():
    m = _experts(None, "transformers.models.x.modeling_x", wrapped = True, implementation = "unsloth")
    assert expert_forward_is_handled(m)
    m = _experts(None, "transformers.models.x.modeling_x", wrapped = True, implementation = "grouped_mm")
    assert not expert_forward_is_handled(m)
    m = _experts(None, "transformers.models.x.modeling_x", wrapped = True, implementation = "unsloth", has_gate = False)
    assert not expert_forward_is_handled(m)


def test_not_handled_when_forward_is_the_models_own():
    m = _experts(None, "transformers.models.llama4.modeling_llama4")
    assert not expert_forward_is_handled(m)
    m = _experts(None, "unsloth_compiled_module_llama4")
    assert not expert_forward_is_handled(m)


def test_ungated_falls_back_to_transformers(monkeypatch):
    from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS
    import unsloth_zoo.temporary_patches.moe_utils as moe_utils
    monkeypatch.setattr(moe_utils, "_check_torch_grouped_mm_supported", lambda: True)
    calls = []
    def fake(self, h, i, w):
        calls.append("grouped_mm"); return h
    original = ALL_EXPERTS_FUNCTIONS._local_mapping.get("grouped_mm") if hasattr(ALL_EXPERTS_FUNCTIONS, "_local_mapping") else None
    ALL_EXPERTS_FUNCTIONS["grouped_mm"] = fake
    try:
        m = _experts(None, "transformers.models.x.modeling_x", has_gate = False)
        h = torch.zeros(2, 4)
        assert _unsloth_experts_dispatch(m, h, torch.zeros(2, 1, dtype = torch.long), torch.ones(2, 1)) is h
        assert calls == ["grouped_mm"]
    finally:
        if original is not None:
            ALL_EXPERTS_FUNCTIONS["grouped_mm"] = original
        elif hasattr(ALL_EXPERTS_FUNCTIONS, "_local_mapping"):
            ALL_EXPERTS_FUNCTIONS._local_mapping.pop("grouped_mm", None)


def test_custom_gate_falls_back_and_is_not_packed(monkeypatch):
    from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS
    import unsloth_zoo.temporary_patches.moe_utils as moe_utils
    monkeypatch.setattr(moe_utils, "_check_torch_grouped_mm_supported", lambda: True)
    calls = []
    def fake(self, h, i, w):
        calls.append("grouped_mm"); return h
    original = ALL_EXPERTS_FUNCTIONS._local_mapping.get("grouped_mm") if hasattr(ALL_EXPERTS_FUNCTIONS, "_local_mapping") else None
    ALL_EXPERTS_FUNCTIONS["grouped_mm"] = fake
    try:
        m = _experts(None, "transformers.models.x.modeling_x", wrapped = True, implementation = "unsloth")
        assert expert_forward_is_handled(m)
        type(m)._apply_gate = lambda self, x: x.clamp(max = 7.0)
        assert not expert_forward_is_handled(m)
        h = torch.zeros(2, 4)
        assert _unsloth_experts_dispatch(m, h, torch.zeros(2, 1, dtype = torch.long), torch.ones(2, 1)) is h
        assert calls == ["grouped_mm"]
        from transformers.integrations.moe import _default_apply_gate
        type(m)._apply_gate = _default_apply_gate
        assert expert_forward_is_handled(m)
    finally:
        if original is not None:
            ALL_EXPERTS_FUNCTIONS["grouped_mm"] = original
        elif hasattr(ALL_EXPERTS_FUNCTIONS, "_local_mapping"):
            ALL_EXPERTS_FUNCTIONS._local_mapping.pop("grouped_mm", None)


def test_expert_parallel_keeps_transformers_default():
    from transformers.modeling_utils import PreTrainedModel
    patch_experts_interface()
    getter = PreTrainedModel.get_correct_experts_implementation
    ep = types.SimpleNamespace(
        _grouped_mm_can_dispatch = lambda: True,
        config = types.SimpleNamespace(distributed_config = types.SimpleNamespace(enable_expert_parallel = True)),
    )
    assert getter(ep, None) == _transformers_default_experts()
    no_ep = types.SimpleNamespace(
        _grouped_mm_can_dispatch = lambda: True,
        config = types.SimpleNamespace(distributed_config = types.SimpleNamespace(enable_expert_parallel = False)),
    )
    assert getter(no_ep, None) == UNSLOTH_EXPERTS_IMPLEMENTATION
    assert getter(ep, UNSLOTH_EXPERTS_IMPLEMENTATION) == _transformers_default_experts()


def test_fallback_uses_the_eager_forward_without_grouped_mm(monkeypatch):
    import unsloth_zoo.temporary_patches.moe_utils as moe_utils
    monkeypatch.setattr(moe_utils, "_check_torch_grouped_mm_supported", lambda: False)
    calls = []
    def eager(self, h, i, w):
        calls.append("eager"); return h
    m = _experts(eager, "transformers.models.x.modeling_x", has_gate = False, wrapped = True)
    h = torch.zeros(2, 4)
    assert _unsloth_experts_dispatch(m, h, torch.zeros(2, 1, dtype = torch.long), torch.ones(2, 1)) is h
    assert calls == ["eager"]


def test_every_transformers_custom_gate_class_is_detected():
    import importlib
    from unsloth_zoo.temporary_patches.moe_experts_interface import _has_custom_gate
    found = []
    for module_name, class_name in (
        ("transformers.models.deepseek_v4.modeling_deepseek_v4", "DeepseekV4Experts"),
        ("transformers.models.minimax_m3_vl.modeling_minimax_m3_vl", "MiniMaxM3VLExperts"),
        ("transformers.models.openai_privacy_filter.modeling_openai_privacy_filter", "OpenAIPrivacyFilterExperts"),
    ):
        try:
            cls = getattr(importlib.import_module(module_name), class_name)
        except Exception:
            continue
        found.append(class_name)
        assert _has_custom_gate(cls.__new__(cls)), class_name
    try:
        from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts
        assert not _has_custom_gate(Qwen3MoeExperts.__new__(Qwen3MoeExperts))
    except ImportError:
        pass
    if not found:
        pytest.skip("this transformers has none of the custom-gate expert classes")


def test_fp8_experts_registry_resolves_the_unsloth_default(monkeypatch):
    fp8 = pytest.importorskip("transformers.integrations.finegrained_fp8")
    from unsloth_zoo.temporary_patches import moe_utils_fp8

    moe_utils_fp8.patch_fp8_experts_interface()
    forward = fp8.ALL_FP8_EXPERTS_FUNCTIONS.get_interface("unsloth", None)
    calls = []
    monkeypatch.setattr(moe_utils_fp8, "forward_moe_backend_fp8", lambda *a: calls.append(a) or "ok")
    assert forward(object(), "h", "i", "w") == "ok"
    assert len(calls) == 1


def test_a_class_marked_for_its_own_gate_counts_as_handled():
    pytest.importorskip("transformers.integrations.moe")
    from unsloth_zoo.temporary_patches.moe_experts_interface import _has_custom_gate

    class Clamped(nn.Module):
        def _apply_gate(self, gate_up_out):
            return gate_up_out

    assert _has_custom_gate(Clamped())
    Clamped._unsloth_own_apply_gate = True
    assert not _has_custom_gate(Clamped())


def test_bnb_handled_check_defers_to_the_generic_route(monkeypatch):
    from unsloth_zoo.temporary_patches import moe_utils_bnb4bit as mb

    m = _experts(None, "transformers.models.x.modeling_x", wrapped = True, implementation = "grouped_mm")
    monkeypatch.delattr(mb, "_route_generic_bnb4bit_experts_class", raising = False)
    assert not mb._expert_forward_is_handled(m)

    def route(module):
        type(module).forward = forward_moe_backend
        return True

    monkeypatch.setattr(mb, "_route_generic_bnb4bit_experts_class", route, raising = False)
    assert mb._expert_forward_is_handled(m)

    declined = _experts(None, "transformers.models.x.modeling_x", wrapped = True, implementation = "grouped_mm")
    monkeypatch.setattr(mb, "_route_generic_bnb4bit_experts_class", lambda module: False, raising = False)
    assert not mb._expert_forward_is_handled(declined)


def test_only_the_cached_dispatcher_module_counts_as_unsloth():
    from unsloth_zoo.temporary_patches.moe_experts_interface import _forward_is_unsloth
    def forward(self, hidden_states, top_k_index, top_k_weights):
        return hidden_states
    for ours in ("unsloth_cached_moe_utils", "moe_utils"):
        forward.__module__ = ours
        assert _forward_is_unsloth(forward), ours
    for other in ("my_project.moe_utils", "transformers_modules.x.custom_moe_utils"):
        forward.__module__ = other
        assert not _forward_is_unsloth(forward), other


def test_fp4_experts_keep_transformers_dispatchers(monkeypatch):
    from transformers.modeling_utils import PreTrainedModel
    fp8 = pytest.importorskip("transformers.integrations.finegrained_fp8")
    from unsloth_zoo.temporary_patches import moe_utils_fp8

    patch_experts_interface()
    getter = PreTrainedModel.get_correct_experts_implementation
    fp4 = types.SimpleNamespace(_grouped_mm_can_dispatch = lambda: True, config = types.SimpleNamespace(expert_dtype = "fp4"))
    fp8_model = types.SimpleNamespace(_grouped_mm_can_dispatch = lambda: True, config = types.SimpleNamespace(expert_dtype = "fp8"))
    assert getter(fp4, None) == _transformers_default_experts()
    assert getter(fp8_model, None) == UNSLOTH_EXPERTS_IMPLEMENTATION

    moe_utils_fp8.patch_fp8_experts_interface()
    calls = []
    monkeypatch.setattr(moe_utils_fp8, "forward_moe_backend_fp8", lambda *a: calls.append("unsloth") or "unsloth")

    class Experts:
        def forward(self, *a):
            raise AssertionError("dispatched forward")
        forward.__wrapped__ = lambda self, *a: calls.append("eager") or "eager"

    experts = Experts()
    forward = fp8.ALL_FP8_EXPERTS_FUNCTIONS.get_interface("unsloth", None)
    fp4_route = "unsloth" if hasattr(moe_utils_fp8, "_dequantize_full_expert_weights_fp4") else "eager"
    experts.config = types.SimpleNamespace(expert_dtype = "fp4")
    assert forward(experts, "h", "i", "w") == fp4_route
    experts.config = types.SimpleNamespace(expert_dtype = "fp8")
    assert forward(experts, "h", "i", "w") == "unsloth"
    experts.has_gate = False
    assert forward(experts, "h", "i", "w") == "eager"
    assert calls == [fp4_route, "unsloth", "eager"]


def test_expert_parallel_reaches_the_nested_text_model():
    from transformers import PretrainedConfig
    from transformers.modeling_utils import PreTrainedModel
    patch_experts_interface()
    getter = PreTrainedModel.get_correct_experts_implementation

    class Outer(PretrainedConfig):
        sub_configs = {"text_config": PretrainedConfig}

    text = PretrainedConfig()
    outer = Outer()
    outer.text_config = text
    outer.distributed_config = types.SimpleNamespace(enable_expert_parallel = True)
    nested = types.SimpleNamespace(_grouped_mm_can_dispatch = lambda: True, config = text)
    assert getter(nested, None) == UNSLOTH_EXPERTS_IMPLEMENTATION
    assert getter(types.SimpleNamespace(_grouped_mm_can_dispatch = lambda: True, config = outer), None) == _transformers_default_experts()
    assert getter(nested, None) == _transformers_default_experts()
    assert "unsloth" not in str(text.to_dict())
    other = types.SimpleNamespace(_grouped_mm_can_dispatch = lambda: True, config = PretrainedConfig())
    assert getter(other, None) == UNSLOTH_EXPERTS_IMPLEMENTATION


def test_the_fp8_eager_fallback_survives_repeated_decoration():
    fp8 = pytest.importorskip("transformers.integrations.finegrained_fp8")
    from transformers.integrations.moe import use_experts_implementation
    from unsloth_zoo.temporary_patches import moe_utils_fp8

    moe_utils_fp8.patch_fp8_experts_interface()

    class Ungated(torch.nn.Module):
        def forward(self, hidden_states, top_k_index, top_k_weights):
            return "eager"

    for _ in range(3):
        Ungated = use_experts_implementation(
            experts_class = Ungated, experts_interface = fp8.ALL_FP8_EXPERTS_FUNCTIONS,
            has_bias = False, has_gate = False,
        )
    experts = Ungated.__new__(Ungated)
    torch.nn.Module.__init__(experts)
    experts.config = types.SimpleNamespace(_experts_implementation = UNSLOTH_EXPERTS_IMPLEMENTATION)
    experts.has_gate = False
    assert experts.forward("h", "i", "w") == "eager"


def test_a_runtime_switch_is_refused_once_experts_are_packed_4bit():
    from transformers.modeling_utils import PreTrainedModel

    class Params4bit(nn.Parameter):
        pass

    def model(packed):
        root = nn.Module()
        root._grouped_mm_can_dispatch = lambda: True
        root.experts = _experts(None, "transformers.integrations.moe")
        if packed:
            root.experts.gate_up_proj = Params4bit(torch.zeros(8, 1, dtype = torch.uint8), requires_grad = False)
        return root

    patch_experts_interface()
    getter = PreTrainedModel.get_correct_experts_implementation
    with pytest.raises(RuntimeError, match = "4-bit"):
        getter(model(True), "grouped_mm")
    assert getter(model(True), None) == UNSLOTH_EXPERTS_IMPLEMENTATION
    assert getter(model(False), "grouped_mm") == "grouped_mm"


def test_expert_parallel_fp8_experts_keep_transformers_path(monkeypatch):
    fp8 = pytest.importorskip("transformers.integrations.finegrained_fp8")
    from unsloth_zoo.temporary_patches import moe_utils_fp8

    moe_utils_fp8.patch_fp8_experts_interface()
    calls = []
    monkeypatch.setattr(moe_utils_fp8, "forward_moe_backend_fp8", lambda *a: calls.append("unsloth") or "unsloth")

    class Experts:
        def forward(self, *a):
            raise AssertionError("dispatched forward")
        forward.__wrapped__ = lambda self, *a: calls.append("eager") or "eager"

    forward = fp8.ALL_FP8_EXPERTS_FUNCTIONS.get_interface("unsloth", None)
    experts = Experts()
    experts.config = types.SimpleNamespace(
        expert_dtype = "fp8",
        distributed_config = types.SimpleNamespace(enable_expert_parallel = True),
    )
    assert forward(experts, "h", "i", "w") == "eager"
    experts.config = types.SimpleNamespace(
        expert_dtype = "fp8",
        distributed_config = types.SimpleNamespace(enable_expert_parallel = False),
    )
    assert forward(experts, "h", "i", "w") == "unsloth"
    assert calls == ["eager", "unsloth"]


def test_dense_stacks_without_expert_lora_take_transformers_grouped_mm(monkeypatch):
    import unsloth_zoo.temporary_patches.moe_experts_interface as MEI
    import unsloth_zoo.temporary_patches.moe_utils as moe_utils
    calls = []
    monkeypatch.setattr(MEI, "_TRANSFORMERS_GROUPED_MM", lambda self, h, i, w: calls.append("grouped_mm") or h)
    monkeypatch.setattr(MEI, "_unsloth_experts_dispatch", lambda self, h, i, w: calls.append("unsloth") or h)
    monkeypatch.setattr(moe_utils, "_TORCH_GROUPED_MM_SUPPORTED", True)
    m = _experts(None, "transformers.models.x.modeling_x", implementation = "unsloth")
    h, i, w = torch.zeros(2, 4), torch.zeros(2, 1, dtype = torch.long), torch.ones(2, 1)
    assert unsloth_experts_forward(m, h, i, w) is h
    assert calls == ["grouped_mm"]

    calls.clear()
    monkeypatch.setattr(moe_utils, "_TORCH_GROUPED_MM_SUPPORTED", False)
    monkeypatch.setattr(MEI, "_TRANSFORMERS_GROUPED_MM_HAS_FALLBACK", True)
    unsloth_experts_forward(m, h, i, w)
    assert calls == ["grouped_mm"]
    calls.clear()
    monkeypatch.setattr(MEI, "_TRANSFORMERS_GROUPED_MM_HAS_FALLBACK", False)
    unsloth_experts_forward(m, h, i, w)
    assert calls == ["unsloth"]
    monkeypatch.setattr(moe_utils, "_TORCH_GROUPED_MM_SUPPORTED", True)

    calls.clear()
    m._unsloth_lora_gate_up_proj = ("A", "B", 1.0)
    unsloth_experts_forward(m, h, i, w)
    assert calls == ["unsloth"]
    del m._unsloth_lora_gate_up_proj

    class Packed(nn.Parameter):
        pass
    calls.clear()
    m.down_proj = Packed(torch.zeros(2, 4, 4))
    unsloth_experts_forward(m, h, i, w)
    assert calls == ["unsloth"]
    calls.clear()
    m.down_proj = nn.Parameter(torch.zeros(2, 4, 4, dtype = torch.uint8), requires_grad = False)
    unsloth_experts_forward(m, h, i, w)
    assert calls == ["unsloth"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "grouped_mm experts forward on CUDA")
def test_dense_experts_stay_inside_a_fullgraph_compiled_block():
    olmoe = pytest.importorskip("transformers.models.olmoe.modeling_olmoe")
    from transformers.models.olmoe.configuration_olmoe import OlmoeConfig
    patch_experts_interface()
    config = OlmoeConfig(hidden_size = 64, intermediate_size = 32, num_experts = 4, num_experts_per_tok = 2)
    config._experts_implementation = UNSLOTH_EXPERTS_IMPLEMENTATION
    experts = olmoe.OlmoeExperts(config).cuda().to(torch.bfloat16)
    for p in experts.parameters():
        torch.nn.init.normal_(p, std = 0.02)
    h = torch.randn(8, 64, device = "cuda", dtype = torch.bfloat16)
    index = torch.randint(0, 4, (8, 2), device = "cuda")
    weights = torch.rand(8, 2, device = "cuda", dtype = torch.bfloat16)
    torch._dynamo.reset()
    compiled = torch.compile(lambda h, i, w: experts(h, i, w), fullgraph = True)
    with torch.no_grad():
        got = compiled(h, index, weights)
        config._experts_implementation = "grouped_mm"
        expected = experts(h, index, weights)
    torch.testing.assert_close(got, expected, atol = 2e-2, rtol = 2e-2)


def test_nested_recheck_of_unsloth_does_not_reach_a_fixed_list_validator(monkeypatch):
    from transformers.modeling_utils import PreTrainedModel

    def fixed_list_original(self, requested_experts):
        applicable = "grouped_mm" if requested_experts is None else requested_experts
        if applicable not in ["eager", "grouped_mm", "batched_mm", "deepgemm"]:
            raise ValueError(f'Specified `experts_implementation="{applicable}"` is not supported.')
        return applicable

    monkeypatch.setattr(PreTrainedModel, "get_correct_experts_implementation", fixed_list_original)
    patch_experts_interface()
    getter = PreTrainedModel.get_correct_experts_implementation
    model = types.SimpleNamespace(_grouped_mm_can_dispatch = lambda: True, config = types.SimpleNamespace())
    assert getter(model, None) == UNSLOTH_EXPERTS_IMPLEMENTATION
    assert getter(model, UNSLOTH_EXPERTS_IMPLEMENTATION) == UNSLOTH_EXPERTS_IMPLEMENTATION
    assert getter(model, "eager") == "eager"


def test_dense_stacks_follow_generates_decode_switch_to_batched_mm(monkeypatch):
    import unsloth_zoo.temporary_patches.moe_experts_interface as MEI
    calls = []
    monkeypatch.setattr(MEI, "_TRANSFORMERS_GROUPED_MM", lambda self, h, i, w: calls.append("grouped_mm") or h)
    monkeypatch.setattr(MEI, "_TRANSFORMERS_BATCHED_MM", lambda self, h, i, w: calls.append("batched_mm") or h)
    monkeypatch.setattr(MEI, "_unsloth_experts_dispatch", lambda self, h, i, w: calls.append("unsloth") or h)
    monkeypatch.setattr(MEI, "_TRANSFORMERS_GROUPED_MM_HAS_FALLBACK", True)
    m = _experts(None, "transformers.models.x.modeling_x", implementation = "unsloth")
    h, i, w = torch.zeros(2, 4), torch.zeros(2, 1, dtype = torch.long), torch.ones(2, 1)

    monkeypatch.setattr(MEI, "_DECODING_DEPTH", 1)
    with torch.no_grad():
        unsloth_experts_forward(m, h, i, w)
    unsloth_experts_forward(m, h, i, w)
    m._unsloth_lora_gate_up_proj = ("A", "B", 1.0)
    with torch.no_grad():
        unsloth_experts_forward(m, h, i, w)
    assert calls == ["batched_mm", "grouped_mm", "unsloth"]


def _writes_with(monkeypatch, card, answers, experts, top_k, hidden, intermediate, dtype = torch.float16, triton = False,
                 cuda = "13.0", change = lambda m: None, asked = []):
    """The implementation of one generate() step on a card this machine does not have."""
    import unsloth_zoo.temporary_patches.moe_experts_interface as MEI
    monkeypatch.setattr(MEI, "_MEMORY_BANDWIDTH", {}, raising = False)
    monkeypatch.setattr(MEI, "_SLOW_GROUPED_MM_DTYPE", {})
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: card.get("name", ""))
    monkeypatch.setattr(torch.version, "cuda", cuda)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: types.SimpleNamespace(**card))
    monkeypatch.setattr(MEI, "_TRANSFORMERS_BATCHED_MM", lambda *a: None)
    monkeypatch.setattr(MEI, "_TRANSFORMERS_CHOOSER", None)
    monkeypatch.setattr(MEI, "_has_grouped_mm_kernel", lambda weight: triton is not None, raising = False)
    monkeypatch.setattr(MEI, "_triton_serves_grouped_mm", lambda m, h, i: asked.append(answers) or bool(triton))
    monkeypatch.setattr(MEI, "_DECODING_DEPTH", 1)

    def stack(*shape):
        meta = torch.empty(experts, *shape, dtype = dtype, device = "meta")
        return types.SimpleNamespace(
            shape = meta.shape, dtype = dtype, device = torch.device("cuda", 0), numel = meta.numel,
        )
    m = types.SimpleNamespace(_parameters = {
        "gate_up_proj": stack(2 * intermediate, hidden), "down_proj": stack(hidden, intermediate),
    })
    change(m)
    h, i = torch.zeros(answers, 1), torch.zeros(answers, top_k, dtype = torch.long)
    with torch.no_grad():
        return "batched_mm" if MEI._batched_mm_is_faster(m, h, i) else "grouped_mm"


_T4 = dict(name = "Tesla T4", memory_clock_rate = 5001000, memory_bus_width = 256, major = 7, minor = 5)
_RADEON_8060S = dict(memory_clock_rate = 1000000, memory_bus_width = 256, major = 11, minor = 5, is_integrated = True)
_MI300X = dict(memory_clock_rate = 1300000, memory_bus_width = 8192, major = 9, minor = 4)
_EXPERT_SIZES = {
    "glm": dict(experts = 64, top_k = 4, hidden = 2048, intermediate = 1536),
    "granite": dict(experts = 40, top_k = 8, hidden = 1536, intermediate = 512),
    "deepseek": dict(experts = 64, top_k = 6, hidden = 2048, intermediate = 1408),
    "olmoe": dict(experts = 64, top_k = 8, hidden = 2048, intermediate = 1024),
}


@pytest.mark.parametrize("sizes, last_batched, first_grouped", [("glm", 4, 8), ("granite", 8, 16), ("deepseek", 4, 8), ("olmoe", 4, 8)])
def test_many_answers_are_written_with_grouped_mm_before_transformers_5_27(monkeypatch, sizes, last_batched, first_grouped):
    # The faster one as timed on a T4 with transformers 5.5.4 and 5.22.2.
    route = lambda answers: _writes_with(monkeypatch, _T4, answers, **_EXPERT_SIZES[sizes])
    assert route(first_grouped) == route(4 * first_grouped) == "grouped_mm"
    assert route(1) == route(last_batched) == "batched_mm"


def test_a_kernel_without_a_loop_takes_over_earlier_and_a_fast_card_later(monkeypatch):
    # The Radeon choices are the faster ones as timed there.
    glm = _EXPERT_SIZES["glm"]
    radeon = dict(cuda = None, dtype = torch.bfloat16, **glm)
    assert _writes_with(monkeypatch, _RADEON_8060S, 1, triton = True, **radeon) == "grouped_mm"
    granite = dict(cuda = None, dtype = torch.bfloat16, **_EXPERT_SIZES["granite"])
    assert _writes_with(monkeypatch, _RADEON_8060S, 1, **granite) == "batched_mm"
    assert _writes_with(monkeypatch, _RADEON_8060S, 4, **granite) == "grouped_mm"
    assert _writes_with(monkeypatch, _MI300X, 16, triton = True, **radeon) == "batched_mm"
    assert _writes_with(monkeypatch, _MI300X, 128, triton = True, **radeon) == "grouped_mm"


@pytest.mark.parametrize("card, bandwidth", [
    (_RADEON_8060S, 64e9),   # what ROCm reports; 5.27 reads the same
    (dict(memory_clock_rate = 1258000, memory_bus_width = 256, major = 12, minor = 0, is_integrated = False), 644e9),
    (_MI300X, 5325e9),
])
def test_the_memory_bandwidth_of_radeon_cards(monkeypatch, card, bandwidth):
    import unsloth_zoo.temporary_patches.moe_experts_interface as MEI
    monkeypatch.setattr(MEI, "_MEMORY_BANDWIDTH", {})
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: types.SimpleNamespace(**card))
    assert MEI._memory_bandwidth(0) == pytest.approx(bandwidth, rel = 0.01)


def test_writing_keeps_batched_mm_where_the_estimate_has_no_facts(monkeypatch):
    many = dict(answers = 32, **_EXPERT_SIZES["glm"])
    no_clock = dict(major = 7, minor = 5)   # torch before it reported the memory clock
    assert _writes_with(monkeypatch, no_clock, **many) == "batched_mm"
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert _writes_with(monkeypatch, _T4, **many) == "batched_mm"


def test_the_slow_kernel_question_is_only_asked_where_it_decides(monkeypatch):
    asked = []
    glm = dict(asked = asked, **_EXPERT_SIZES["glm"])
    assert _writes_with(monkeypatch, _T4, 32, **glm) == "grouped_mm"
    assert _writes_with(monkeypatch, _MI300X, 16, cuda = None, **glm) == _writes_with(monkeypatch, _T4, 5, triton = None, **glm) == "batched_mm"
    assert asked == []
    assert _writes_with(monkeypatch, _T4, 5, **glm) == "batched_mm"
    assert asked == [5]


@pytest.mark.parametrize("name, dtype", [
    ("NVIDIA L4", torch.bfloat16), ("NVIDIA L4", torch.float16), ("NVIDIA GeForce RTX 3090", torch.bfloat16),
    ("NVIDIA A100-SXM4-40GB", torch.bfloat16), ("Tesla T4", torch.bfloat16), ("Tesla T4", torch.float32),
])
def test_nvidia_cards_that_were_not_timed_keep_batched_mm(monkeypatch, name, dtype):
    for triton in (False, True):
        assert _writes_with(
            monkeypatch, dict(_T4, name = name), 64, triton = triton, dtype = dtype, **_EXPERT_SIZES["glm"]) == "batched_mm"


def test_up_to_four_answers_keep_batched_mm_on_a_t4(monkeypatch):
    mixtral = dict(experts = 8, top_k = 2, hidden = 4096, intermediate = 14336)
    assert _writes_with(monkeypatch, _T4, 4, **mixtral) == "batched_mm"
    assert _writes_with(monkeypatch, _T4, 5, **mixtral) == "grouped_mm"


def test_writing_keeps_batched_mm_for_expert_lora_and_offloaded_experts(monkeypatch):
    hooks = pytest.importorskip("accelerate.hooks")

    def fold(m):
        m._parameters["gate_up_proj"] = torch.empty(64, 3072, 2048, dtype = torch.float16, device = "meta")

    def parametrize(m):
        m._modules = {"parametrizations": object()}
        del m._parameters["gate_up_proj"]

    def hook(m, offload, chained = False):
        m._hf_hook = hooks.AlignDevicesHook(execution_device = 0, offload = offload)
        if chained:
            m._hf_hook = hooks.SequentialHook(hooks.ModelHook(), m._hf_hook)

    route = lambda change: _writes_with(monkeypatch, _T4, 32, change = change, **_EXPERT_SIZES["glm"])
    assert route(fold) == route(parametrize) == "batched_mm"
    assert route(lambda m: hook(m, True)) == route(lambda m: hook(m, True, chained = True)) == "batched_mm"
    assert route(lambda m: hook(m, False)) == route(lambda m: None) == "grouped_mm"


def test_dense_stacks_follow_transformers_choice_per_call(monkeypatch):
    import unsloth_zoo.temporary_patches.moe_experts_interface as MEI
    calls = []
    monkeypatch.setattr(MEI, "_TRANSFORMERS_GROUPED_MM", lambda self, h, i, w: calls.append("grouped_mm") or h)
    monkeypatch.setattr(MEI, "_TRANSFORMERS_BATCHED_MM", lambda self, h, i, w: calls.append("batched_mm") or h)
    monkeypatch.setattr(MEI, "_TRANSFORMERS_GROUPED_MM_HAS_FALLBACK", True)
    monkeypatch.setattr(MEI, "_TRANSFORMERS_CHOOSER", lambda m, h, i: "batched_mm" if h.shape[0] <= 2 else "grouped_mm")
    monkeypatch.setattr(MEI, "_on_a_card_with_slow_grouped_mm", lambda m, backward = False: slow[0])
    slow = [True]
    m = _experts(None, "transformers.models.x.modeling_x", implementation = "unsloth")
    i, w = torch.zeros(2, 1, dtype = torch.long), torch.ones(2, 1)
    with torch.no_grad():
        unsloth_experts_forward(m, torch.zeros(2, 4), i, w)
        unsloth_experts_forward(m, torch.zeros(3, 4), i, w)
    unsloth_experts_forward(m, torch.zeros(2, 4), i, w)
    assert calls == ["batched_mm", "grouped_mm", "grouped_mm"]
    slow[0] = False
    with torch.no_grad():
        unsloth_experts_forward(m, torch.zeros(2, 4), i, w)
    assert calls[3:] == ["grouped_mm"]


@pytest.mark.parametrize("name, arch, slow", [
    ("Tesla T4", None, torch.float16), ("Tesla V100-SXM2-16GB", None, None), ("NVIDIA GeForce GTX 1080 Ti", None, None),
    ("NVIDIA GeForce GTX 1660", None, None), ("NVIDIA T400 4GB", None, None), ("NVIDIA GeForce RTX 2080 Ti", None, None),
    ("NVIDIA A100-SXM4-40GB", None, None), ("NVIDIA L4", None, None), ("NVIDIA B200", None, None),
    ("AMD Radeon Graphics", "gfx1151", torch.bfloat16), ("AMD Radeon RX 9070 XT", "gfx1201", None),
    ("AMD Radeon RX 7900 XTX", "gfx1100", None), ("AMD Instinct MI300X", "gfx942:sramecc+:xnack-", None),
])
def test_only_the_measured_cards_leave_grouped_mm(monkeypatch, name, arch, slow):
    import unsloth_zoo.temporary_patches.moe_experts_interface as MEI
    monkeypatch.setattr(MEI, "_SLOW_GROUPED_MM_DTYPE", {})
    monkeypatch.setattr(torch.version, "cuda", None if arch else "13.0")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: name)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: types.SimpleNamespace(gcnArchName = arch))
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        weight = types.SimpleNamespace(device = torch.device("cuda", 0), dtype = dtype)
        m = types.SimpleNamespace(_parameters = {"down_proj": weight})
        assert MEI._on_a_card_with_slow_grouped_mm(m) == (dtype == slow)
        assert MEI._on_a_card_with_slow_grouped_mm(m, backward = True) == (dtype == slow == torch.float16)


@pytest.mark.parametrize("transposed", [False, True])
def test_stacks_our_triton_kernel_serves_stay_on_grouped_mm(monkeypatch, transposed):
    import unsloth_zoo.temporary_patches.moe_experts_interface as MEI
    calls, asked = [], []
    monkeypatch.setattr(MEI, "_TRANSFORMERS_GROUPED_MM", lambda self, h, i, w: calls.append("grouped_mm") or h)
    monkeypatch.setattr(MEI, "_TRANSFORMERS_BATCHED_MM", lambda self, h, i, w: calls.append("batched_mm") or h)
    monkeypatch.setattr(MEI, "_TRANSFORMERS_GROUPED_MM_HAS_FALLBACK", True)
    monkeypatch.setattr(MEI, "_TRANSFORMERS_CHOOSER", lambda m, h, i: "batched_mm")
    monkeypatch.setattr(MEI, "_on_a_card_with_slow_grouped_mm", lambda m, backward = False: True)
    served = [True]
    monkeypatch.setattr(MEI, "_moe_utils_module", lambda: types.SimpleNamespace(
        _GROUPED_MM_TRITON_OP = object(),
        _triton_grouped_mm_wanted = lambda h, w: asked.append((tuple(h.shape), tuple(w.shape))) or served[0],
    ))
    m = _experts(None, "transformers.models.x.modeling_x", implementation = "unsloth")
    m.is_transposed = transposed
    if transposed:
        m.gate_up_proj = nn.Parameter(torch.zeros(2, 4, 8))
    h, i, w = torch.zeros(2, 4), torch.zeros(2, 3, dtype = torch.long), torch.ones(2, 3)
    with torch.no_grad():
        unsloth_experts_forward(m, h, i, w)
        served[0] = False
        unsloth_experts_forward(m, h, i, w)
    assert calls == ["grouped_mm", "batched_mm"]
    assert asked == [((6, 4), (2, 4, 8))] * 2


def _route_on_a_fake_card(
    monkeypatch, slow = True, can_use_grouped_mm = False, triton = False, trainable = False, grad = True,
):
    import unsloth_zoo.temporary_patches.moe_experts_interface as MEI
    calls = []
    monkeypatch.setattr(MEI, "_TRANSFORMERS_GROUPED_MM", lambda self, h, i, w: calls.append("transformers"))
    monkeypatch.setattr(MEI, "_TRANSFORMERS_GROUPED_MM_HAS_FALLBACK", True)
    monkeypatch.setattr(MEI, "_TRANSFORMERS_CHOOSER", None)
    monkeypatch.setattr(MEI, "_TRANSFORMERS_CAN_USE_GROUPED_MM", lambda h, w, offs: can_use_grouped_mm)
    monkeypatch.setattr(MEI, "_on_a_card_with_slow_grouped_mm", lambda m, backward = False: slow)
    monkeypatch.setattr(MEI, "_triton_serves_grouped_mm", lambda m, h, i: triton)
    monkeypatch.setattr(MEI, "_forward_dense_with_expert_lora", lambda self, h, i, w: calls.append("unsloth"))
    m = _experts(None, "transformers.models.x.modeling_x", implementation = "unsloth")
    m.act_fn = nn.SiLU()
    m.requires_grad_(trainable)
    h = types.SimpleNamespace(device = torch.device("cuda"))
    with torch.set_grad_enabled(grad):
        unsloth_experts_forward(m, h, torch.zeros(2, 1, dtype = torch.long), torch.ones(2, 1))
    return calls


def test_frozen_experts_train_on_our_backend_where_transformers_would_loop(monkeypatch):
    assert _route_on_a_fake_card(monkeypatch) == ["unsloth"]
    assert _route_on_a_fake_card(monkeypatch, slow = False) == ["transformers"]
    assert _route_on_a_fake_card(monkeypatch, can_use_grouped_mm = True) == ["transformers"]
    assert _route_on_a_fake_card(monkeypatch, triton = True) == ["transformers"]
    assert _route_on_a_fake_card(monkeypatch, trainable = True) == ["transformers"]
    assert _route_on_a_fake_card(monkeypatch, grad = False) == ["transformers"]


def test_our_backend_gives_transformers_outputs_and_gradients_on_frozen_experts():
    import unsloth_zoo.temporary_patches.moe_experts_interface as MEI
    patch_experts_interface()
    experts = _tiny_moe().model.layers[-1].mlp.experts.requires_grad_(False)
    torch.manual_seed(1)
    index = torch.stack([torch.randperm(8)[:2] for _ in range(33)])
    results = []
    for forward in (MEI._TRANSFORMERS_GROUPED_MM, MEI._forward_dense_with_expert_lora):
        torch.manual_seed(2)
        h = torch.randn(33, 64, requires_grad = True)
        w = torch.rand(33, 2, requires_grad = True)
        out = forward(experts, h, index, w)
        (out * torch.linspace(-1, 1, 64)).sum().backward()
        results.append((out.detach(), h.grad, w.grad))
    for ours, theirs in zip(results[1], results[0]):
        torch.testing.assert_close(ours, theirs, rtol = 1e-4, atol = 1e-6)


def _pretend_transformers_loops(monkeypatch, MEI):
    if MEI._TRANSFORMERS_CAN_USE_GROUPED_MM is None:
        pytest.skip("transformers before 5.3 never loops: these cards already run our backend")
    monkeypatch.setattr(MEI, "_on_a_card_with_slow_grouped_mm", lambda m, backward = False: True)
    monkeypatch.setattr(MEI, "_TRANSFORMERS_CAN_USE_GROUPED_MM", lambda h, w, offs: False)


@pytest.mark.parametrize("family", ["glm4_moe_lite", "glm4_moe", "deepseek_v3", "deepseek_v2", "olmoe", "granitemoe"])
def test_no_experts_class_of_this_transformers_trains_on_its_loop(monkeypatch, family):
    """By module, not by class name: transformers 5.13 renamed three of these classes and lost our forward."""
    import importlib
    import unsloth_zoo.temporary_patches.moe_experts_interface as MEI
    from transformers import AutoConfig
    patch_experts_interface()
    _pretend_transformers_loops(monkeypatch, MEI)
    modeling = importlib.import_module(f"transformers.models.{family}.modeling_{family}")
    classes = [c for c in vars(modeling).values()
               if isinstance(c, type) and c.__module__ == modeling.__name__ and hasattr(c, "_apply_gate")]
    if not classes and family == "granitemoe":
        pytest.skip("granitemoe joined the experts interface in transformers 5.13")
    assert classes, f"{family} no longer uses the experts interface: check which forward its experts run"
    config = AutoConfig.for_model(
        family, hidden_size = 16, intermediate_size = 8, moe_intermediate_size = 8, n_routed_experts = 4,
        num_local_experts = 4, num_experts = 4, num_experts_per_tok = 2, num_attention_heads = 4,
    )
    config._experts_implementation = UNSLOTH_EXPERTS_IMPLEMENTATION
    monkeypatch.setattr(MEI, "_TRANSFORMERS_GROUPED_MM", lambda *a: pytest.fail(f"{family} trains on the slow loop"))
    for cls in classes:
        experts = cls(config).requires_grad_(False)
        for p in experts.parameters():
            nn.init.normal_(p, std = 0.1)
        h = torch.randn(6, 16, requires_grad = True)
        experts(h, torch.arange(12).view(6, 2) % 4, torch.ones(6, 2)).sum().backward()
        assert h.grad.abs().sum() > 0


@pytest.mark.parametrize("same_jitter", [True, False])
def test_the_checkpoint_replay_on_our_backend_keeps_the_first_pass_routing(monkeypatch, same_jitter):
    transformers = pytest.importorskip("transformers")
    import unsloth_zoo.gradient_checkpointing as gc
    import unsloth_zoo.temporary_patches.moe_experts_interface as MEI
    import unsloth_zoo.temporary_patches.moe_utils as moe_utils
    patch_experts_interface()
    _pretend_transformers_loops(monkeypatch, MEI)
    torch.manual_seed(0)
    model = transformers.PhimoeForCausalLM(transformers.PhimoeConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 16, num_hidden_layers = 2, num_attention_heads = 4,
        num_key_value_heads = 4, num_local_experts = 8, num_experts_per_tok = 2, router_jitter_noise = 0.9,
        router_aux_loss_coef = 0.5, max_position_embeddings = 64,
    )).train()
    for name, p in model.named_parameters():
        p.requires_grad_("experts" not in name)
    model.gradient_checkpointing_enable()
    checkpointer = gc.Unsloth_Gradient_Checkpointer if same_jitter else gc._Unsloth_Gradient_Checkpointer_No_RNG
    for module in model.modules():
        if hasattr(module, "_gradient_checkpointing_func"):
            module._gradient_checkpointing_func = checkpointer.apply

    first, routed, offered = [], [], []
    grouped, rows, ours = MEI._TRANSFORMERS_GROUPED_MM, moe_utils.forward_moe_backend_rows, MEI._forward_dense_with_expert_lora
    monkeypatch.setattr(moe_utils, "_CACHED_FORWARD_MOE_BACKEND", moe_utils.forward_moe_backend)
    monkeypatch.setattr(MEI, "_TRANSFORMERS_GROUPED_MM", lambda m, h, i, w: first.append(i.clone()) or grouped(m, h, i, w))
    monkeypatch.setattr(moe_utils, "forward_moe_backend_rows", lambda m, h, i, w: routed.append(i.clone()) or rows(m, h, i, w))
    monkeypatch.setattr(
        MEI, "_forward_dense_with_expert_lora", lambda m, h, i, w: offered.append(i.clone()) or ours(m, h, i, w))

    ids = torch.arange(24).view(2, 12)
    def step():
        model.zero_grad(set_to_none = True)
        torch.manual_seed(1)
        out = model(ids, labels = ids, output_router_logits = True, use_cache = False)
        out.loss.backward()
        assert out.aux_loss > 0
        return [out.loss.detach(), out.aux_loss.detach()] + [p.grad for p in model.parameters() if p.grad is not None]

    got = step()
    assert (len(first), len(offered), len(routed)) == (2, 2, 2)
    for a, b in zip(first, reversed(routed)):
        assert torch.equal(a, b)
    assert same_jitter == all(torch.equal(a, b) for a, b in zip(first, reversed(offered)))
    routed.clear()
    monkeypatch.setattr(MEI, "_on_a_card_with_slow_grouped_mm", lambda m, backward = False: False)
    want = step()
    assert not routed and len(got) == len(want)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol = 1e-4, atol = 1e-6)


def test_decode_switch_wrapper_counts_only_unsloth_models_off_cpu(monkeypatch):
    import contextlib
    import unsloth_zoo.temporary_patches.moe_experts_interface as MEI
    try:
        from transformers.generation.utils import GenerationMixin
    except Exception:
        pytest.skip("no GenerationMixin")
    if "_optimize_model_for_decode" not in GenerationMixin.__dict__:
        pytest.skip("transformers 5.27+ choose per call: test_generate_still_reaches_batched_mm_on_this_transformers")
    seen = []

    @contextlib.contextmanager
    def original(self, *args, **kwargs):
        seen.append(self.device.type)
        yield

    monkeypatch.setattr(GenerationMixin, "_optimize_model_for_decode", original)
    MEI._patch_decode_switch()
    wrapped = GenerationMixin.__dict__["_optimize_model_for_decode"]
    assert getattr(wrapped, "_unsloth_patched", False)
    MEI._patch_decode_switch()
    assert GenerationMixin.__dict__["_optimize_model_for_decode"] is wrapped

    def model(device, impl):
        return types.SimpleNamespace(
            device = torch.device(device), get_experts_implementation = lambda: impl,
        )
    depths = []
    for device, impl in [("cuda", "unsloth"), ("cuda", {"text": "unsloth"}), ("cpu", "unsloth"), ("cuda", "grouped_mm")]:
        with wrapped(model(device, impl)):
            depths.append(MEI._DECODING_DEPTH)
        assert MEI._DECODING_DEPTH == 0
    assert depths == [1, 1, 0, 0]
    assert seen == ["cuda", "cuda", "cpu", "cuda"]
    with pytest.raises(RuntimeError):
        with wrapped(model("cuda", "unsloth")):
            raise RuntimeError
    assert MEI._DECODING_DEPTH == 0


def _tiny_moe():
    transformers = pytest.importorskip("transformers")
    for name in ("Olmoe", "Glm4MoeLite"):
        config_cls = getattr(transformers, f"{name}Config", None)
        if config_cls is not None:
            break
    else:
        pytest.skip("no tiny MoE of this transformers uses the experts interface")
    extra = dict(
        moe_intermediate_size = 32, n_routed_experts = 8, num_experts_per_tok = 2, n_shared_experts = 1, n_group = 1,
        topk_group = 1, first_k_dense_replace = 1, q_lora_rank = 16, kv_lora_rank = 16, qk_rope_head_dim = 8,
        qk_nope_head_dim = 8, v_head_dim = 16,
    ) if name == "Glm4MoeLite" else dict(num_experts = 8, num_experts_per_tok = 2)
    torch.manual_seed(0)
    config = config_cls(
        vocab_size = 64, hidden_size = 64, intermediate_size = 32, num_hidden_layers = 2, num_attention_heads = 4,
        num_key_value_heads = 4, max_position_embeddings = 64, pad_token_id = 0, bos_token_id = 1, eos_token_id = 2, **extra,
    )
    model = transformers.AutoModelForCausalLM.from_config(config, dtype = torch.float32).eval()
    model.generation_config.eos_token_id = None
    return model


def test_generate_still_reaches_batched_mm_on_this_transformers(monkeypatch):
    import transformers.integrations.moe as transformers_moe
    from transformers.generation.utils import GenerationMixin
    import unsloth_zoo.temporary_patches.moe_experts_interface as MEI

    patch_experts_interface()
    if MEI._TRANSFORMERS_BATCHED_MM is None:
        pytest.skip("this transformers has no batched_mm")
    monkeypatch.setattr(MEI, "_TRANSFORMERS_GROUPED_MM_HAS_FALLBACK", True)
    model = _tiny_moe()
    if "_optimize_model_for_decode" in GenerationMixin.__dict__:
        hook = GenerationMixin.__dict__["_optimize_model_for_decode"]
        assert getattr(hook, "_unsloth_patched", False)
        fake = types.SimpleNamespace(
            device = torch.device("cuda"), config = model.config,
            get_experts_implementation = getattr(model, "get_experts_implementation", None),
            set_experts_implementation = lambda *a, **k: None,
        )
        with hook(fake):
            assert MEI._DECODING_DEPTH == 1
        monkeypatch.setattr(MEI, "_DECODING_DEPTH", 1)
    else:
        strategies = getattr(transformers_moe, "_DEVICE_STRATEGIES", None)
        assert strategies is not None, "transformers has neither the decode hook nor a per-call choice we know"
        monkeypatch.setitem(strategies, "cpu", lambda device: (3e11, False))
        monkeypatch.setattr(MEI, "_on_a_card_with_slow_grouped_mm", lambda m, backward = False: True)

    calls = []
    for name in ("_TRANSFORMERS_GROUPED_MM", "_TRANSFORMERS_BATCHED_MM"):
        fn = getattr(MEI, name)
        monkeypatch.setattr(MEI, name, lambda *a, _fn = fn, _name = name: calls.append(_name) or _fn(*a))
    if getattr(type(model.model.layers[-1].mlp.experts).forward, "_unsloth_moe_forward", False):
        pytest.skip("these experts run unsloth's own forward")
    ids = torch.arange(3, 9)[None]
    fast = model.generate(ids, attention_mask = torch.ones_like(ids), max_new_tokens = 6, do_sample = False)
    assert calls.count("_TRANSFORMERS_BATCHED_MM") >= 5, calls

    calls.clear()
    model(ids, labels = ids).loss.backward()
    assert calls and "_TRANSFORMERS_BATCHED_MM" not in calls
    monkeypatch.setattr(MEI, "_DECODING_DEPTH", 0)
    monkeypatch.setattr(MEI, "_TRANSFORMERS_CHOOSER", None)
    calls.clear()
    slow = model.generate(ids, attention_mask = torch.ones_like(ids), max_new_tokens = 6, do_sample = False)
    assert "_TRANSFORMERS_BATCHED_MM" not in calls
    assert torch.equal(fast, slow)


def test_custom_gate_expert_lora_casts_under_non_cuda_autocast(monkeypatch):
    import unsloth_zoo.temporary_patches.moe_experts_interface as mei

    seen = {}

    def backend(module, h, idx, w):
        seen["dtype"] = h.dtype
        return h

    monkeypatch.setattr(mei, "_dense_standard_with_expert_lora", lambda m: True)
    monkeypatch.setattr(mei, "_moe_utils_module", lambda: types.SimpleNamespace(get_forward_moe_backend = lambda: backend))
    experts = nn.Module()
    experts.gate_up_proj = nn.Parameter(torch.zeros(2, 8, 4, dtype = torch.bfloat16))
    h = torch.randn(3, 4)
    with torch.autocast("cpu", dtype = torch.bfloat16):
        out = mei._unsloth_experts_dispatch(experts, h, torch.zeros(3, 1, dtype = torch.long), torch.ones(3, 1))
    assert seen["dtype"] == torch.bfloat16
    assert out.dtype == torch.float32


def _interface_experts(implementation):
    import unsloth_zoo.temporary_patches.moe_experts_interface as mei

    class Experts(nn.Module):
        def forward(self, h, i, w):
            return h
        forward.__wrapped__ = forward

    m = Experts()
    m.act_fn = nn.SiLU()
    m.gate_up_proj = nn.Parameter(torch.zeros(2, 8, 4, dtype = torch.bfloat16))
    m.down_proj = nn.Parameter(torch.zeros(2, 4, 4, dtype = torch.bfloat16))
    m.config = types.SimpleNamespace(_experts_implementation = implementation)
    return mei, m


@pytest.mark.parametrize("custom_gate", [False, True])
def test_interface_route_static_answer_needs_the_unsloth_implementation(monkeypatch, custom_gate):
    mei, m = _interface_experts("unsloth")
    monkeypatch.setattr(mei, "_has_custom_gate", lambda module: custom_gate)
    assert mei.interface_route_reads_stash(m) is True
    m.config._experts_implementation = "grouped_mm"
    assert mei.interface_route_reads_stash(m) is False
    m.config._experts_implementation = "unsloth"
    m.has_gate = False
    assert mei.interface_route_reads_stash(m) is False
    del m.has_gate
    m.gate_up_proj = nn.Parameter(torch.zeros(2, 8, 4, dtype = torch.uint8), requires_grad = False)
    assert mei.interface_route_reads_stash(m) is False


@pytest.mark.parametrize("custom_gate", [False, True])
def test_dense_expert_lora_route_is_traced_and_flags_only_own_gates(monkeypatch, custom_gate):
    mei, m = _interface_experts("unsloth")
    calls = []

    def backend(module, h, idx, w):
        calls.append(module)
        return h

    monkeypatch.setattr(mei, "_has_custom_gate", lambda module: custom_gate)
    monkeypatch.setattr(mei, "_moe_utils_module", lambda: types.SimpleNamespace(_CACHED_FORWARD_MOE_BACKEND = backend))
    monkeypatch.setattr(mei, "_unsloth_experts_dispatch", lambda *a: pytest.fail("dense expert LoRA reached the disabled dispatch"))
    m._unsloth_lora_gate_up_proj = object()
    h = torch.randn(3, 4, dtype = torch.bfloat16)
    mei.unsloth_experts_forward(m, h, torch.zeros(3, 1, dtype = torch.long), torch.ones(3, 1, dtype = torch.bfloat16))
    assert calls == [m]
    assert m.__dict__.get("_unsloth_own_apply_gate", False) is custom_gate


def test_backend_warmup_only_for_experts_interface_classes(monkeypatch):
    import unsloth_zoo.temporary_patches.moe_experts_interface as mei

    calls = []
    fake = types.SimpleNamespace(
        get_forward_moe_backend = lambda: (lambda *a: None),
        _check_torch_grouped_mm_supported = lambda: calls.append("grouped_mm"),
        _transposed_view_grouped_mm_is_safe = lambda: calls.append("view"),
    )
    monkeypatch.setattr(mei, "_moe_utils_module", lambda: fake)

    class Dense:
        @classmethod
        def _can_set_experts_implementation(cls):
            return False

    class Moe(Dense):
        @classmethod
        def _can_set_experts_implementation(cls):
            return True

    mei._warm_moe_backend(Dense())
    mei._warm_moe_backend(object())
    assert calls == []
    mei._warm_moe_backend(Moe())
    assert calls == ["grouped_mm", "view"]


def test_fused_fp8_experts_are_traced_and_others_are_not(monkeypatch):
    from unsloth_zoo.packed_experts import Fp8BlockExpertParam
    from unsloth_zoo.temporary_patches import moe_fp8_grouped as fp8

    mei, m = _interface_experts("unsloth")
    fp8_stack = lambda *shape: Fp8BlockExpertParam(
        torch.zeros(shape, dtype = torch.uint8), packed_scales = torch.ones(shape[0], 1, 1), packed_block = (128, 128))
    m.gate_up_proj, m.down_proj = fp8_stack(2, 8, 4), fp8_stack(2, 4, 4)
    monkeypatch.delenv("UNSLOTH_MOE_FP8_COMPILE", raising = False)
    monkeypatch.setattr(fp8, "fp8_fused_enabled", lambda device: True)
    assert mei.interface_route_reads_stash(m) is False
    monkeypatch.setattr(mei, "_holds_fp8_block_stacks", lambda module: True)
    assert not hasattr(m.gate_up_proj, "_unsloth_fold_in_trace")
    assert mei.interface_route_reads_stash(m) is True
    assert m.gate_up_proj._unsloth_fold_in_trace and m.down_proj._unsloth_fold_in_trace

    routes = []
    monkeypatch.setattr(mei, "_forward_dense_with_expert_lora", lambda *a: routes.append("traced"))
    monkeypatch.setattr(mei, "_unsloth_experts_dispatch", lambda *a: routes.append("eager"))
    call = lambda: mei.unsloth_experts_forward(m, torch.zeros(1, 4), torch.zeros(1, 1, dtype = torch.long), torch.ones(1, 1))
    call()
    monkeypatch.setenv("UNSLOTH_MOE_FP8_COMPILE", "0")
    assert mei.interface_route_reads_stash(m) is False
    call()
    monkeypatch.delenv("UNSLOTH_MOE_FP8_COMPILE")
    monkeypatch.setattr(fp8, "fp8_fused_enabled", lambda device: False)
    assert mei.interface_route_reads_stash(m) is False
    call()
    assert routes == ["traced", "eager", "eager"]


def test_fp8_stacks_get_bf16_activations_under_autocast(monkeypatch):
    mei, m = _interface_experts("unsloth")
    m.gate_up_proj = nn.Parameter(torch.zeros(2, 8, 4, dtype = torch.uint8), requires_grad = False)
    seen = {}

    def backend(self, h, i, w):
        seen["dtype"] = h.dtype
        return h

    monkeypatch.setattr(mei, "_moe_utils_module", lambda: types.SimpleNamespace(get_forward_moe_backend = lambda: backend))
    with torch.autocast("cpu", dtype = torch.bfloat16):
        out = mei._forward_dense_with_expert_lora(m, torch.randn(3, 4), None, None)
    assert seen["dtype"] == torch.bfloat16 and out.dtype == torch.float32


@pytest.mark.parametrize("fmt", ["mxfp4", "nvfp4", "mxfp8", "fp8_block"])
def test_packed_custom_gate_experts_route_through_unsloth_backend_with_own_gate(fmt):
    peft = pytest.importorskip("peft")
    from transformers.integrations.moe import use_experts_implementation
    from unsloth_zoo.packed_experts import quantize_experts_mxfp8, quantize_moe_expert_stacks
    from unsloth_zoo.temporary_patches.moe_utils import patch_param_wrapper_for_moe
    from unsloth_zoo.temporary_patches.mxfp4 import patch_peft_param_wrapper_mxfp4

    patch_experts_interface()
    patch_param_wrapper_for_moe()
    patch_peft_param_wrapper_mxfp4()

    @use_experts_implementation
    class ClampedExperts(nn.Module):
        def __init__(self, config, num_experts = 4, hidden_dim = 64, intermediate_dim = 32, swiglu_limit = 0.25):
            super().__init__()
            self.config = config
            self.num_experts = num_experts
            self.hidden_dim = hidden_dim
            self.intermediate_dim = intermediate_dim
            self.swiglu_limit = swiglu_limit
            self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * intermediate_dim, hidden_dim))
            self.down_proj = nn.Parameter(torch.empty(num_experts, hidden_dim, intermediate_dim))

        def forward(self, hidden_states, top_k_index, top_k_weights):
            out = torch.zeros_like(hidden_states)
            for e in range(self.num_experts):
                pos, tok = torch.where(top_k_index.t() == e)
                if not tok.numel():
                    continue
                gu = torch.nn.functional.linear(hidden_states[tok], self.gate_up_proj[e])
                h = self._apply_gate(gu)
                h = torch.nn.functional.linear(h, self.down_proj[e]) * top_k_weights[tok, pos, None]
                out.index_add_(0, tok, h.to(out.dtype))
            return out

        def _apply_gate(self, gate_up):
            gate, up = gate_up.chunk(2, dim = -1)
            gate = gate.clamp(min = None, max = self.swiglu_limit)
            up = up.clamp(min = -self.swiglu_limit, max = self.swiglu_limit)
            return torch.nn.functional.silu(gate) * up

    cfg = types.SimpleNamespace(_experts_implementation = UNSLOTH_EXPERTS_IMPLEMENTATION)

    class Holder(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = ClampedExperts(cfg)

        def forward(self, x, idx, w):
            return self.experts(x, idx, w)

    torch.manual_seed(0)
    holder = Holder().to(torch.bfloat16)
    for p in holder.parameters():
        torch.nn.init.normal_(p, std = 0.8)
    assert not expert_forward_is_handled(holder.experts)

    if fmt == "mxfp8":
        with torch.no_grad():
            for name in ("gate_up_proj", "down_proj"):
                holder.experts._parameters[name] = quantize_experts_mxfp8(
                    holder.experts._parameters[name].data, torch.bfloat16, transposed = False
                )
    else:
        assert quantize_moe_expert_stacks(holder, fmt = fmt, dtype = torch.bfloat16) == 2
    assert expert_forward_is_handled(holder.experts)

    deq_gu = holder.experts.gate_up_proj.dequantize(torch.bfloat16).detach().clone()
    deq_dn = holder.experts.down_proj.dequantize(torch.bfloat16).detach().clone()

    lora_cfg = peft.LoraConfig(
        r = 4, lora_alpha = 8, target_modules = [], target_parameters = ["experts.gate_up_proj", "experts.down_proj"],
        init_lora_weights = False,
    )
    wrapped = peft.get_peft_model(holder, lora_cfg)
    torch.manual_seed(1)
    with torch.no_grad():
        for n, p in wrapped.named_parameters():
            if "lora_B" in n:
                p.normal_(0.0, 0.3)

    x = (torch.randn(6, 64, dtype = torch.bfloat16) * 1.5).requires_grad_(True)
    idx = torch.tensor([[0, 2], [1, 3], [2, 0], [3, 1], [0, 3], [1, 2]], dtype = torch.long)
    weights = torch.softmax(torch.randn(6, 2), dim = -1).to(torch.bfloat16)

    wrapped.train()
    got = wrapped(x, idx, weights)
    got.float().square().sum().backward()

    assert holder.experts.get_base_layer().__dict__.get("_unsloth_own_apply_gate") is True
    lora_grads = [
        p.grad.abs().max().item()
        for n, p in wrapped.named_parameters()
        if "lora_" in n and p.requires_grad
    ]
    assert len(lora_grads) == 4 and all(g > 0 for g in lora_grads), lora_grads
    assert x.grad is not None and x.grad.abs().max().item() > 0

    ref = ClampedExperts(cfg).to(torch.bfloat16)
    with torch.no_grad():
        deltas = {
            m.parameter_name: m.get_delta_weight("default").to(torch.bfloat16)
            for m in wrapped.modules()
            if type(m).__name__ == "ParamWrapper"
        }
        ref.gate_up_proj.copy_(deq_gu + deltas["gate_up_proj"])
        ref.down_proj.copy_(deq_dn + deltas["down_proj"])
        eager = ClampedExperts.forward.__wrapped__
        want = eager(ref, x.detach(), idx, weights)
        ref_unclamped = ClampedExperts(cfg, swiglu_limit = float("inf")).to(torch.bfloat16)
        ref_unclamped.gate_up_proj.copy_(ref.gate_up_proj)
        ref_unclamped.down_proj.copy_(ref.down_proj)
        unclamped = eager(ref_unclamped, x.detach(), idx, weights)

    assert (want.float() - unclamped.float()).abs().max().item() > 0.2
    torch.testing.assert_close(got.detach().float(), want.float(), atol = 5e-2, rtol = 2e-2)

    wrapped.eval()
    with torch.no_grad():
        got_eval = wrapped(x.detach()[:2], idx[:2], weights[:2])
    torch.testing.assert_close(got_eval.float(), want[:2].float(), atol = 5e-2, rtol = 2e-2)


def test_foreign_non_unsloth_packed_custom_gate_keeps_eager_fallback():
    calls = []

    def eager(self, h, i, w):
        calls.append("eager")
        return h

    m = _experts(eager, "transformers.models.x.modeling_x", wrapped = True, implementation = "unsloth")
    type(m)._apply_gate = lambda self, x: x.clamp(max = 7.0)
    m.gate_up_proj = nn.Parameter(torch.zeros(2, 8, 4, dtype = torch.uint8), requires_grad = False)
    assert not expert_forward_is_handled(m)
    h = torch.zeros(2, 4)
    assert _unsloth_experts_dispatch(m, h, torch.zeros(2, 1, dtype = torch.long), torch.ones(2, 1)) is h
    assert calls == ["eager"]


@pytest.mark.parametrize("flag, value", [("has_bias", True), ("is_transposed", True), ("is_concatenated", False)])
def test_packed_custom_gate_experts_of_another_layout_do_not_reach_our_backend(monkeypatch, flag, value):
    from unsloth_zoo.packed_experts import quantize_experts_nvfp4

    def eager(self, h, i, w):
        raise RuntimeError("eager forward")

    m = _experts(eager, "transformers.models.x.modeling_x", wrapped = True, implementation = "unsloth")
    type(m)._apply_gate = lambda self, x: x.clamp(max = 7.0)
    m.gate_up_proj, m.down_proj = (
        quantize_experts_nvfp4(torch.randn(shape), torch.bfloat16, transposed = False) for shape in ((2, 64, 32), (2, 32, 32))
    )
    assert expert_forward_is_handled(m)
    setattr(m, flag, value)
    assert not expert_forward_is_handled(m)
    with pytest.raises(RuntimeError, match = "eager forward"):
        _unsloth_experts_dispatch(m, torch.zeros(2, 32), torch.zeros(2, 1, dtype = torch.long), torch.ones(2, 1))


def test_packed_custom_gate_experts_with_an_unsloth_forward_keep_it(monkeypatch):
    from unsloth_zoo.packed_experts import quantize_experts_nvfp4
    from unsloth_zoo.temporary_patches import moe_experts_interface as mei

    calls = []

    def own(self, h, i, w):
        calls.append("own")
        return h

    def experts(module):
        own.__module__ = module
        m = _experts(own, module, wrapped = True, implementation = "unsloth")
        type(m)._apply_gate = lambda self, x: x.clamp(max = 7.0)
        m.gate_up_proj, m.down_proj = (
            quantize_experts_nvfp4(torch.randn(shape), torch.bfloat16, transposed = False) for shape in ((2, 64, 32), (2, 32, 32))
        )
        return m

    assert expert_forward_is_handled(experts("transformers.models.x.modeling_x"))
    m = experts("unsloth.models.deepseek_v41.modeling")
    assert not expert_forward_is_handled(m)
    h = torch.zeros(2, 32)
    assert _unsloth_experts_dispatch(m, h, torch.zeros(2, 1, dtype = torch.long), torch.ones(2, 1)) is h
    assert calls == ["own"]

    from unsloth_zoo.temporary_patches import moe_fp8_grouped as fp8
    monkeypatch.delenv("UNSLOTH_MOE_FP8_COMPILE", raising = False)
    monkeypatch.setattr(fp8, "fp8_fused_enabled", lambda device: True)
    monkeypatch.setattr(fp8, "fp8_fold_traces", lambda: True)
    monkeypatch.setattr(mei, "_holds_fp8_block_stacks", lambda module: True)
    assert not mei._fp8_experts_run_fused(m)
    assert mei._fp8_experts_run_fused(experts("transformers.models.x.modeling_x"))


def test_fused_fp8_custom_gate_experts_are_traced_and_keep_own_gate(monkeypatch):
    from unsloth_zoo.packed_experts import Fp8BlockExpertParam
    from unsloth_zoo.temporary_patches import moe_fp8_grouped as fp8

    mei, m = _interface_experts("unsloth")
    del m.act_fn
    type(m)._apply_gate = lambda self, gate_up: gate_up.chunk(2, dim = -1)[0].clamp(max = 1.0)
    fp8_stack = lambda *shape: Fp8BlockExpertParam(
        torch.zeros(shape, dtype = torch.uint8), packed_scales = torch.ones(shape[0], 1, 1), packed_block = (128, 128)
    )
    m.gate_up_proj, m.down_proj = fp8_stack(2, 8, 4), fp8_stack(2, 4, 4)
    monkeypatch.delenv("UNSLOTH_MOE_FP8_COMPILE", raising = False)
    monkeypatch.setattr(fp8, "fp8_fused_enabled", lambda device: True)
    monkeypatch.setattr(mei, "_holds_fp8_block_stacks", lambda module: True)
    assert mei._has_custom_gate(m) is True
    assert mei.interface_route_reads_stash(m) is True
    assert m.gate_up_proj._unsloth_fold_in_trace and m.down_proj._unsloth_fold_in_trace

    seen = []
    monkeypatch.setattr(mei, "_moe_utils_module", lambda: types.SimpleNamespace(_CACHED_FORWARD_MOE_BACKEND = lambda mod, *a: seen.append(mod) or a[0]))
    monkeypatch.setattr(mei, "_unsloth_experts_dispatch", lambda *a: pytest.fail("fused FP8 custom-gate experts fell back to eager dispatch"))
    h = torch.zeros(2, 4)
    assert mei.unsloth_experts_forward(m, h, torch.zeros(2, 1, dtype = torch.long), torch.ones(2, 1)) is h
    assert seen == [m]
    assert m.__dict__.get("_unsloth_own_apply_gate") is True
