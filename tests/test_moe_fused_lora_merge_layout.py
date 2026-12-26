# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import gc
import json
import os
import stat
import sys
from unittest import mock

import pytest
import torch
import torch.nn as nn

peft = pytest.importorskip("peft")
from peft import LoraConfig, get_peft_model  # noqa: E402

from unsloth_zoo.temporary_patches import moe_utils as MU  # noqa: E402


NUM_EXPERTS = 4
INTERMEDIATE = 8
HIDDEN = 12
TWO_INTER = 2 * INTERMEDIATE
# NUM_EXPERTS and RANK exceed one so packings differ; unequal sizes catch axis mix-ups.
RANK = 3
TOTAL_RANK = NUM_EXPERTS * RANK


def _peft_supports_target_parameters() -> bool:
    try:
        LoraConfig(r=1, target_parameters=["dummy"])
        return True
    except TypeError:
        return False
    except Exception:
        return True


requires_target_parameters = pytest.mark.skipif(
    not _peft_supports_target_parameters(),
    reason="PEFT < 0.18 lacks target_parameters",
)

requires_packing_fix = pytest.mark.skipif(
    not callable(getattr(MU, "moe_lora_b_layout", None)),
    reason="needs the lora_B packing fix (unsloth_zoo#1269)",
)



@pytest.fixture
def moe_param_wrapper_patch():
    from peft import PeftModel
    from peft.tuners.lora.layer import ParamWrapper

    saved = (
        ParamWrapper.forward,
        ParamWrapper.get_delta_weight,
        PeftModel.save_pretrained,
    )
    assert MU.patch_param_wrapper_for_moe(), "the MoE ParamWrapper patch did not apply"
    try:
        yield
    finally:
        ParamWrapper.forward, ParamWrapper.get_delta_weight, PeftModel.save_pretrained = saved


@pytest.fixture
def legacy_lora_b_layout(monkeypatch):
    """Legacy declaration alone redirects get_delta_weight; works with or without unsloth_zoo 1269."""
    monkeypatch.setenv("UNSLOTH_MOE_LORA_B_LAYOUT", MU.LORA_B_LAYOUT_GROUPED_BY_EXPERT)


@pytest.fixture
def default_lora_b_layout(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_LORA_B_LAYOUT", raising=False)


class _FusedExperts(nn.Module):

    num_experts = NUM_EXPERTS

    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(NUM_EXPERTS, TWO_INTER, HIDDEN))

    def forward(self, x):
        return torch.einsum("bh,eih->bei", x, self.gate_up_proj)


class _UnfusedExperts(nn.Module):

    num_experts = NUM_EXPERTS

    def __init__(self):
        super().__init__()
        self.up_proj = nn.Parameter(torch.randn(NUM_EXPERTS, INTERMEDIATE, HIDDEN))
        self.down_proj = nn.Parameter(torch.randn(NUM_EXPERTS, HIDDEN, INTERMEDIATE))

    def forward(self, x):
        return torch.einsum("bh,eih->bei", x, self.up_proj)


class _ToyMoE(nn.Module):
    """Nest the Parameter: PEFT refuses to target an nn.Parameter on the top-level module."""

    num_experts = NUM_EXPERTS

    def __init__(self, experts_cls=_FusedExperts):
        super().__init__()
        self.experts = experts_cls()

    def forward(self, x):
        return self.experts(x)


class _ToyMoEWithDense(_ToyMoE):

    def __init__(self, experts_cls=_FusedExperts):
        super().__init__(experts_cls)
        self.dense = nn.Linear(HIDDEN, HIDDEN)

    def forward(self, x):
        return self.experts(self.dense(x))


def _fused_wrappers(model):
    wrappers = {}
    for module in model.modules():
        name = getattr(module, "parameter_name", None)
        if name and hasattr(module, "lora_A"):
            wrappers[name] = module
    return wrappers


def _wrap(target_parameters, experts_cls=_FusedExperts, seed=0, model=None,
          adapter_name="default"):
    torch.manual_seed(seed)
    model = get_peft_model(
        _ToyMoE(experts_cls) if model is None else model,
        LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0.0, bias="none",
                   target_modules=[], target_parameters=target_parameters),
        adapter_name=adapter_name,
    )
    wrappers = _fused_wrappers(model)
    assert wrappers, "PEFT wrapped no expert parameter"
    return model, wrappers


def _pristine_get_delta_weight():
    """unsloth patches get_delta_weight on transformers 5; __wrapped__ is PEFT's own."""
    from peft.tuners.lora.layer import ParamWrapper

    function = ParamWrapper.get_delta_weight
    return getattr(function, "__wrapped__", function)


def _seed_lora_b(wrapper, seed=1, adapter_name="default"):
    """lora_B is initialised to zero, which hides every packing error."""
    weight = wrapper.lora_B[adapter_name].weight
    with torch.no_grad():
        weight.copy_(torch.randn(weight.shape, generator=torch.Generator().manual_seed(seed)))
    return weight


def _separated_forward_delta(wrapper, adapter_name="default"):
    weight_A = wrapper.lora_A[adapter_name].weight
    weight_B = wrapper.lora_B[adapter_name].weight
    first, second, scaling, _ = MU.extract_moe_lora_weights_for_grouped_mm(
        wrapper, weight_A, weight_B, wrapper.scaling[adapter_name],
        int(wrapper.num_experts),
    )
    delta = torch.bmm(first.float(), second.float()) * scaling
    param = wrapper.get_param()
    if tuple(delta.shape) != tuple(param.shape):
        delta = delta.transpose(1, 2)
    return delta



@requires_target_parameters
def test_peft_still_packs_lora_b_rank_major():
    model, wrappers = _wrap(["experts.gate_up_proj"])
    wrapper = wrappers["gate_up_proj"]
    weight_B = _seed_lora_b(wrapper)
    weight_A = wrapper.lora_A["default"].weight
    scaling = wrapper.scaling["default"]
    got = _pristine_get_delta_weight()(wrapper, "default").float()

    # PEFT 3165 (0.19.1) flipped in/out axis; read _did_swap_in_out_features; not expert/rank.
    dim_B = weight_B.shape[0]
    subscript = "e o i" if getattr(wrapper, "_did_swap_in_out_features", False) else "e i o"
    A = weight_A.reshape(NUM_EXPERTS, RANK, -1).float()
    rank_major = torch.einsum(
        f"o r e, e r i -> {subscript}",
        weight_B.reshape(dim_B, RANK, NUM_EXPERTS).float(), A,
    ) * scaling
    grouped = torch.einsum(
        f"o e r, e r i -> {subscript}",
        weight_B.reshape(dim_B, NUM_EXPERTS, RANK).float(), A,
    ) * scaling

    assert torch.allclose(got, rank_major, atol=1e-5), (
        f"PEFT {peft.__version__} no longer packs lora_B rank-major; revisit "
        f"moe_utils.moe_lora_b_layout and "
        f"moe_utils._patched_param_wrapper_get_delta_weight (#6930)"
    )
    assert not torch.allclose(got, grouped, atol=1e-3), (
        "the two packings coincide in this fixture, so it cannot tell them apart"
    )



def test_a_bitsandbytes_without_the_params4bit_class_is_treated_as_absent():
    assert MU.Params4bit is None or isinstance(MU.Params4bit, type)
    if MU.Params4bit is None:
        assert MU.HAS_BNB is False, (
            "HAS_BNB with no Params4bit class is the combination that raises"
        )

    import subprocess
    import sys

    program = (
        "import sys, types, importlib.machinery\n"
        "mod = types.ModuleType('bitsandbytes'); nn = types.ModuleType('bitsandbytes.nn')\n"
        "nn.Params4bit = object()\n"
        "mod.nn = nn\n"
        # Stubs need __spec__; transformers 4.57 find_spec raises ValueError without one.
        "mod.__spec__ = importlib.machinery.ModuleSpec('bitsandbytes', None)\n"
        "nn.__spec__ = importlib.machinery.ModuleSpec('bitsandbytes.nn', None)\n"
        "mod.__version__ = '0.48.0'\n"
        "sys.modules['bitsandbytes'] = mod; sys.modules['bitsandbytes.nn'] = nn\n"
        "from unsloth_zoo.temporary_patches import moe_utils as MU\n"
        "import torch, torch.nn as tnn\n"
        "class Experts(tnn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.gate_up_proj = tnn.Parameter(torch.zeros(4, 8, 6))\n"
        "print('HAS_BNB', MU.HAS_BNB)\n"
        "print('is_moe', MU._is_moe_experts_module(Experts()))\n"
    )
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "HAS_BNB False" in done.stdout, done.stdout
    assert "is_moe True" in done.stdout, done.stdout


@requires_target_parameters
def test_layout_of_a_fused_expert_wrapper_follows_the_declared_layout(
    moe_param_wrapper_patch, legacy_lora_b_layout,
):
    _, wrappers = _wrap(["experts.gate_up_proj"])
    assert MU.moe_lora_b_layout_for_wrapper(wrappers["gate_up_proj"]) == \
        MU.LORA_B_LAYOUT_GROUPED_BY_EXPERT


@requires_target_parameters
@requires_packing_fix
def test_layout_of_a_fused_expert_wrapper_is_rank_major_by_default(
    moe_param_wrapper_patch, default_lora_b_layout,
):
    _, wrappers = _wrap(["experts.gate_up_proj"])
    assert MU.moe_lora_b_layout_for_wrapper(wrappers["gate_up_proj"]) == \
        MU.LORA_B_LAYOUT_RANK_MAJOR


@requires_target_parameters
def test_get_delta_weight_is_pefts_own_unless_the_legacy_layout_is_declared(
    moe_param_wrapper_patch, default_lora_b_layout,
):
    """Keep PEFT's get_delta_weight unless legacy: redirecting also hits rank-major adapters."""
    _, wrappers = _wrap(["experts.gate_up_proj"])
    wrapper = wrappers["gate_up_proj"]
    _seed_lora_b(wrapper)

    got = wrapper.get_delta_weight("default").float()
    expected = _pristine_get_delta_weight()(wrapper, "default").float()
    assert expected.abs().max().item() > 1e-3, "the fixture's delta is too small to test"
    torch.testing.assert_close(got, expected, atol=0.0, rtol=0.0)


@requires_target_parameters
def test_get_delta_weight_reconstructs_the_separated_forward_delta(
    moe_param_wrapper_patch, legacy_lora_b_layout,
):
    _, wrappers = _wrap(["experts.gate_up_proj"])
    wrapper = wrappers["gate_up_proj"]
    _seed_lora_b(wrapper)

    expected = _separated_forward_delta(wrapper)
    got = wrapper.get_delta_weight("default").float()
    assert expected.abs().max().item() > 1e-3, "the fixture's delta is too small to test"
    torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-5)


@requires_target_parameters
def test_merge_then_unmerge_round_trips_the_fused_parameter(
    moe_param_wrapper_patch, legacy_lora_b_layout,
):
    _, wrappers = _wrap(["experts.gate_up_proj"])
    wrapper = wrappers["gate_up_proj"]
    _seed_lora_b(wrapper)

    before = wrapper.get_param().detach().clone()
    expected = _separated_forward_delta(wrapper)
    wrapper.merge()
    merged = wrapper.get_param().detach().clone()
    torch.testing.assert_close(merged.float(), (before.float() + expected),
                               atol=1e-6, rtol=1e-5)
    wrapper.unmerge()
    torch.testing.assert_close(wrapper.get_param().detach().float(), before.float(),
                               atol=1e-5, rtol=1e-5)


@requires_target_parameters
def test_merge_and_unload_writes_the_separated_forward_delta(
    moe_param_wrapper_patch, legacy_lora_b_layout,
):
    model, wrappers = _wrap(["experts.gate_up_proj"])
    wrapper = wrappers["gate_up_proj"]
    _seed_lora_b(wrapper)

    before = wrapper.get_param().detach().clone()
    expected = _separated_forward_delta(wrapper)
    assert expected.abs().max().item() > 1e-3, "the fixture's delta is too small to test"

    unloaded = model.merge_and_unload()
    merged = unloaded.experts.gate_up_proj.detach()
    assert not hasattr(merged, "lora_A"), "merge_and_unload left the wrapper on"
    torch.testing.assert_close(merged.float(), before.float() + expected,
                               atol=1e-6, rtol=1e-5)


@requires_target_parameters
def test_merge_adapter_and_unmerge_adapter_go_through_the_same_delta(
    moe_param_wrapper_patch, legacy_lora_b_layout,
):
    model, wrappers = _wrap(["experts.gate_up_proj"])
    wrapper = wrappers["gate_up_proj"]
    _seed_lora_b(wrapper)

    before = wrapper.get_param().detach().clone()
    expected = _separated_forward_delta(wrapper)
    assert expected.abs().max().item() > 1e-3, "the fixture's delta is too small to test"

    model.base_model.merge_adapter()
    assert wrapper.merged, "merge_adapter did not merge the fused expert wrapper"
    torch.testing.assert_close(wrapper.get_param().detach().float(),
                               before.float() + expected, atol=1e-6, rtol=1e-5)

    model.base_model.unmerge_adapter()
    assert not wrapper.merged
    torch.testing.assert_close(wrapper.get_param().detach().float(), before.float(),
                               atol=1e-5, rtol=1e-5)


@requires_target_parameters
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_the_delta_comes_back_in_the_parameters_dtype(
    dtype, moe_param_wrapper_patch, legacy_lora_b_layout,
):
    _, wrappers = _wrap(["experts.gate_up_proj"])
    wrapper = wrappers["gate_up_proj"]
    wrapper.to(dtype)
    _seed_lora_b(wrapper)
    delta = wrapper.get_delta_weight("default")
    param = wrapper.get_param()
    assert delta.dtype == param.dtype
    assert delta.device == param.device
    assert tuple(delta.shape) == tuple(param.shape)


@requires_target_parameters
def test_unfused_expert_parameters_keep_pefts_own_packing(moe_param_wrapper_patch):
    from peft.tuners.lora.layer import ParamWrapper

    _, wrappers = _wrap(["experts.up_proj", "experts.down_proj"],
                        experts_cls=_UnfusedExperts)
    for name, wrapper in wrappers.items():
        assert MU.moe_lora_b_layout_for_wrapper(wrapper) == MU.LORA_B_LAYOUT_RANK_MAJOR, name
        _seed_lora_b(wrapper)
        original = _pristine_get_delta_weight()
        torch.testing.assert_close(
            wrapper.get_delta_weight("default").float(),
            original(wrapper, "default").float(),
            atol=0.0, rtol=0.0,
        )
    assert getattr(ParamWrapper.get_delta_weight, "_unsloth_moe_layout_patched", False)


@requires_target_parameters
def test_the_patches_are_idempotent(moe_param_wrapper_patch):
    import inspect

    from peft import PeftModel
    from peft.tuners.lora.layer import ParamWrapper

    before = (ParamWrapper.forward, ParamWrapper.get_delta_weight, PeftModel.save_pretrained)
    assert MU.patch_param_wrapper_for_moe()
    assert MU.patch_param_wrapper_for_moe()
    after = (ParamWrapper.forward, ParamWrapper.get_delta_weight, PeftModel.save_pretrained)
    assert before[1] is after[1], "get_delta_weight was wrapped twice"
    assert before[2] is after[2], "save_pretrained was wrapped twice"
    assert not getattr(
        _pristine_get_delta_weight(), "_unsloth_moe_layout_patched", False,
    ), "the patch wrapped itself, so the original is no longer reachable"
    # Matched by code name because identity fails on the compiled cache copy.
    names = []
    inspect.unwrap(PeftModel.save_pretrained, stop=lambda function: names.append(function.__code__.co_name))
    own = MU._patched_peft_model_save_pretrained.__code__.co_name
    assert names.count(own) == 1, f"save_pretrained wrapped itself: {names}"



@requires_target_parameters
def test_layout_marker_is_written_to_adapter_config(
    tmp_path, moe_param_wrapper_patch, legacy_lora_b_layout,
):
    model, _ = _wrap(["experts.gate_up_proj"])
    model.save_pretrained(str(tmp_path))

    config = json.loads((tmp_path / "adapter_config.json").read_text())
    assert config["lora_B_layout"] == "grouped_by_expert"
    detail = config["unsloth_fused_expert_lora"]
    assert detail["lora_A_layout"] == "grouped_by_expert"
    assert detail["parameters"]["gate_up_proj"] == {
        "lora_B_layout": "grouped_by_expert",
        "num_experts": NUM_EXPERTS,
    }


@requires_target_parameters
@requires_packing_fix
def test_the_marker_records_rank_major_for_an_adapter_trained_after_the_fix(
    tmp_path, moe_param_wrapper_patch, default_lora_b_layout,
):
    """grouped_by_expert permutes lora_B columns from e*r+j to j*E+e."""
    model, _ = _wrap(["experts.gate_up_proj"])
    model.save_pretrained(str(tmp_path))

    config = json.loads((tmp_path / "adapter_config.json").read_text())
    assert config["lora_B_layout"] == "rank_major"
    assert config["unsloth_fused_expert_lora"]["parameters"]["gate_up_proj"] == {
        "lora_B_layout": "rank_major",
        "num_experts": NUM_EXPERTS,
    }


@requires_target_parameters
def test_the_marker_records_pefts_packing_when_peft_owns_the_wrapper(
    tmp_path, moe_param_wrapper_patch,
):
    model, _ = _wrap(["experts.up_proj", "experts.down_proj"],
                     experts_cls=_UnfusedExperts)
    model.save_pretrained(str(tmp_path))

    config = json.loads((tmp_path / "adapter_config.json").read_text())
    assert config["lora_B_layout"] == "rank_major"
    parameters = config["unsloth_fused_expert_lora"]["parameters"]
    assert set(parameters) == {"up_proj", "down_proj"}
    assert all(entry["lora_B_layout"] == "rank_major" for entry in parameters.values())


@requires_target_parameters
def test_a_non_main_process_save_writes_no_marker(
    tmp_path, moe_param_wrapper_patch, legacy_lora_b_layout,
):
    """The marker writer must read is_main_process positionally like PEFT."""
    import inspect

    from peft import PeftModel

    original = getattr(PeftModel.save_pretrained, "__wrapped__", PeftModel.save_pretrained)
    parameters = list(inspect.signature(original).parameters)
    assert parameters[:2] == ["self", "save_directory"], parameters[:2]
    positional = [
        {"safe_serialization": True, "selected_adapters": None,
         "save_embedding_layers": "auto", "is_main_process": False}[name]
        for name in parameters[2:6]
    ]

    model, _ = _wrap(["experts.gate_up_proj"])
    path = tmp_path / "adapter_config.json"

    model.save_pretrained(str(tmp_path))
    config = json.loads(path.read_text())
    assert config["lora_B_layout"] == "grouped_by_expert"

    for key in ("lora_B_layout", "unsloth_fused_expert_lora"):
        config.pop(key)
    path.write_text(json.dumps(config, indent=2, sort_keys=True))
    model.save_pretrained(str(tmp_path), *positional)
    reread = json.loads(path.read_text())
    assert "lora_B_layout" not in reread
    assert "unsloth_fused_expert_lora" not in reread

    model.save_pretrained(str(tmp_path))
    assert json.loads(path.read_text())["lora_B_layout"] == "grouped_by_expert"


def test_a_dense_adapter_gets_no_marker(tmp_path, moe_param_wrapper_patch):
    torch.manual_seed(0)
    model = get_peft_model(
        nn.Sequential(nn.Linear(HIDDEN, HIDDEN)),
        LoraConfig(r=RANK, lora_alpha=2 * RANK, target_modules=["0"]),
    )
    model.save_pretrained(str(tmp_path))
    config = json.loads((tmp_path / "adapter_config.json").read_text())
    assert "lora_B_layout" not in config
    assert "unsloth_fused_expert_lora" not in config


@requires_target_parameters
def test_a_dense_adapter_beside_a_fused_one_gets_no_marker(
    tmp_path, moe_param_wrapper_patch, legacy_lora_b_layout,
):
    model, wrappers = _wrap(["experts.gate_up_proj"], model=_ToyMoEWithDense())
    model.add_adapter(
        "dense",
        LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0.0, bias="none",
                   target_modules=["dense"]),
    )
    wrapper = wrappers["gate_up_proj"]
    assert "dense" not in wrapper.lora_A, (
        "the dense adapter reached the fused expert wrapper, so this fixture is not the "
        "two-adapter case it means to be"
    )

    model.save_pretrained(str(tmp_path))

    fused_config = json.loads((tmp_path / "adapter_config.json").read_text())
    assert fused_config["lora_B_layout"] == "grouped_by_expert"
    assert "gate_up_proj" in fused_config["unsloth_fused_expert_lora"]["parameters"]

    dense_config = json.loads((tmp_path / "dense" / "adapter_config.json").read_text())
    assert "lora_B_layout" not in dense_config, (
        "the fused adapter's expert packing was written into the dense adapter's config"
    )
    assert "unsloth_fused_expert_lora" not in dense_config


@requires_target_parameters
def test_the_layout_scan_is_scoped_to_one_adapter(moe_param_wrapper_patch):
    model, _ = _wrap(["experts.gate_up_proj"], model=_ToyMoEWithDense())
    model.add_adapter(
        "dense",
        LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0.0, bias="none",
                   target_modules=["dense"]),
    )

    fused = MU.fused_expert_lora_layout(model, "default")
    assert fused is not None
    assert set(fused["parameters"]) == {"gate_up_proj"}
    assert MU.fused_expert_lora_layout(model, "dense") is None
    assert MU.fused_expert_lora_layout(model, "no-such-adapter") is None

    assert MU.fused_expert_lora_layout(model) == fused
    model.set_adapter("dense")
    try:
        assert MU.fused_expert_lora_layout(model) is None
    finally:
        model.set_adapter("default")


@requires_target_parameters
def test_a_save_leaves_a_dense_adapters_own_keys_alone(tmp_path, moe_param_wrapper_patch):
    model, _ = _wrap(["experts.gate_up_proj"], model=_ToyMoEWithDense())
    model.add_adapter(
        "dense",
        LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0.0, bias="none",
                   target_modules=["dense"]),
    )
    model.save_pretrained(str(tmp_path))

    # PEFT rewrites adapter_config.json on every save, so the writer is called directly.
    path = tmp_path / "dense" / "adapter_config.json"
    config = json.loads(path.read_text())
    config["lora_B_layout"] = "planted_by_someone_else"
    planted = json.dumps(config, indent=2, sort_keys=True)
    path.write_text(planted)

    written = MU.write_fused_expert_lora_layout(model, str(tmp_path))
    assert str(path) not in written, "the writer touched an adapter it has nothing to say about"
    assert path.read_text() == planted, "the writer rewrote a dense adapter's config"
    assert written == [str(tmp_path / "adapter_config.json")], written


@requires_target_parameters
def test_the_flat_key_is_never_the_mixed_sentinel(
    tmp_path, monkeypatch, moe_param_wrapper_patch, legacy_lora_b_layout,
):
    """The stale flat lora_B_layout key is removed only if this writer wrote it."""
    model, _ = _wrap(["experts.gate_up_proj"])
    model.save_pretrained(str(tmp_path))
    path = tmp_path / "adapter_config.json"
    assert json.loads(path.read_text())["lora_B_layout"] == "grouped_by_expert"

    monkeypatch.setattr(MU, "fused_expert_lora_layout", lambda *args, **kwargs: {
        "lora_A_layout": "grouped_by_expert",
        "parameters": {"gate_up_proj": {"lora_B_layout": "mixed",
                                        "num_experts": NUM_EXPERTS}},
    })
    MU.write_fused_expert_lora_layout(model, str(tmp_path))

    config = json.loads(path.read_text())
    assert config["unsloth_fused_expert_lora"]["parameters"]["gate_up_proj"][
        "lora_B_layout"] == "mixed"
    assert "lora_B_layout" not in config, (
        "the mixed sentinel was written as the flat key a converter branches on"
    )

    config["lora_B_layout"] = "planted_by_someone_else"
    path.write_text(json.dumps(config, indent=2, sort_keys=True))
    MU.write_fused_expert_lora_layout(model, str(tmp_path))
    assert json.loads(path.read_text())["lora_B_layout"] == "planted_by_someone_else"


@requires_target_parameters
def test_moe_lora_b_layout_claims_nothing_for_a_wrapper_with_no_adapters(
    moe_param_wrapper_patch, legacy_lora_b_layout,
):
    _, wrappers = _wrap(["experts.gate_up_proj"])
    wrapper = wrappers["gate_up_proj"]
    assert MU.moe_lora_b_layout_for_wrapper(wrapper) == MU.LORA_B_LAYOUT_GROUPED_BY_EXPERT

    del wrapper.lora_A["default"]
    assert MU.moe_lora_b_layout_for_wrapper(wrapper) == MU.LORA_B_LAYOUT_RANK_MAJOR
    assert MU.moe_lora_b_layout_for_wrapper(wrapper, "default") == MU.LORA_B_LAYOUT_RANK_MAJOR


@requires_target_parameters
def test_the_marker_leaves_the_config_loadable_by_peft(tmp_path, moe_param_wrapper_patch):
    model, _ = _wrap(["experts.gate_up_proj"])
    model.save_pretrained(str(tmp_path))
    reloaded = LoraConfig.from_pretrained(str(tmp_path))
    assert reloaded.r == RANK
    assert list(reloaded.target_parameters) == ["experts.gate_up_proj"]


@requires_target_parameters
def test_a_save_that_writes_no_config_is_not_an_error(tmp_path, moe_param_wrapper_patch):
    model, _ = _wrap(["experts.gate_up_proj"])
    written = MU.write_fused_expert_lora_layout(model, str(tmp_path / "nothing-here"))
    assert written == []



@pytest.mark.parametrize("num_experts,rank", [
    (1, 1), (1, 4), (4, 1),
    (2, 2), (3, 3), (4, 4),
    (4, 3), (3, 4), (6, 2),
])
def test_the_two_packings_differ_whenever_experts_and_rank_both_exceed_one(
    num_experts, rank,
):
    out_features, in_features = 5, 7
    generator = torch.Generator().manual_seed(0)
    weight_A = torch.randn(num_experts * rank, in_features, generator=generator,
                           dtype=torch.float64)
    weight_B = torch.randn(out_features, num_experts * rank, generator=generator,
                           dtype=torch.float64)
    A = weight_A.reshape(num_experts, rank, in_features)

    rank_major = torch.einsum("o r e, e r i -> e i o",
                              weight_B.reshape(out_features, rank, num_experts), A)
    grouped = torch.einsum("o e r, e r i -> e i o",
                           weight_B.reshape(out_features, num_experts, rank), A)

    difference = (rank_major - grouped).abs().max().item()
    if num_experts == 1 or rank == 1:
        assert difference == 0.0, (num_experts, rank, difference)
    else:
        assert difference > 1e-6, (
            f"E={num_experts}, R={rank}: the two packings agreed, so the condition in "
            f"moe_utils is wrong"
        )



def _transformers_v5() -> bool:
    import transformers
    return int(transformers.__version__.split(".")[0]) >= 5


@requires_target_parameters
@pytest.mark.skipif(not _transformers_v5(),
                    reason="the separated grouped_mm LoRA path is transformers 5 only")
@pytest.mark.parametrize("declared_layout", [
    MU.LORA_B_LAYOUT_GROUPED_BY_EXPERT,
    pytest.param(None, marks=requires_packing_fix),
])
def test_merge_matches_the_adapter_forward_on_a_tiny_fused_moe(
    tmp_path, monkeypatch, declared_layout,
):
    """gpt-oss is used because it builds offline on transformers 4 and 5."""
    if declared_layout is None:
        monkeypatch.delenv("UNSLOTH_MOE_LORA_B_LAYOUT", raising=False)
    else:
        monkeypatch.setenv("UNSLOTH_MOE_LORA_B_LAYOUT", declared_layout)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import _merge_e2e_helpers as H

    if not H.family_available("gpt_oss"):
        pytest.skip("this transformers has no gpt_oss")
    H.set_offline_cpu_env()
    # patch_gpt_oss_moe_for_lora only patches the model it was loaded for.
    monkeypatch.setenv("UNSLOTH_MODEL_NAME", "unsloth/gpt-oss-20b-BF16")

    import transformers.models.gpt_oss.modeling_gpt_oss as modeling_gpt_oss
    from peft import PeftModel
    from peft.tuners.lora.layer import ParamWrapper
    from unsloth_zoo.temporary_patches.gpt_oss import patch_gpt_oss_moe_for_lora

    # Patch rebinds GptOssExperts.forward process-wide; restore it so getsource sees upstream.
    experts_cls = modeling_gpt_oss.GptOssExperts
    saved = (ParamWrapper.forward, ParamWrapper.get_delta_weight, PeftModel.save_pretrained)
    saved_experts_forward = experts_cls.forward
    was_patched = hasattr(experts_cls, "_unsloth_lora_patched")
    # The MoE backend is cached per process; reset it so an earlier test's choice is not reused.
    import unsloth_zoo.temporary_patches.moe_utils as moe_utils
    monkeypatch.setattr(moe_utils, "_SELECTED_MOE_BACKEND", None, raising=False)
    try:
        patch_gpt_oss_moe_for_lora()
        if ParamWrapper.forward.__name__ != "_patched_param_wrapper_forward":
            pytest.skip("the separated MoE LoRA forward did not apply on this stack")

        spec = H.make_spec("gpt_oss")
        torch.manual_seed(0)
        model = H.build_and_save_base(spec, str(tmp_path / "base"), dtype=torch.float32)
        peft_model = H.attach_lora(model, spec, "expert_only", r=6)
        peft_model.eval()
        fused_wrappers = [
            module for module in peft_model.modules()
            if getattr(module, "parameter_name", None) and hasattr(module, "lora_A")
            and int(getattr(module, "num_experts", 1) or 1) > 1
        ]
        ids = torch.randint(0, 32, (1, 6))
        with torch.no_grad():
            adapter_logits = peft_model(input_ids=ids).logits.float()

        saved_B = {}
        with torch.no_grad():
            for name, parameter in peft_model.named_parameters():
                if "lora_B" in name:
                    saved_B[name] = parameter.detach().clone()
                    parameter.zero_()
            zeroed_logits = peft_model(input_ids=ids).logits.float()
            for name, parameter in peft_model.named_parameters():
                if name in saved_B:
                    parameter.copy_(saved_B[name])
        effect = (adapter_logits - zeroed_logits).abs().max().item()
        if not fused_wrappers:
            pytest.skip(
                "this transformers builds the gpt-oss experts in a layout PEFT's "
                "target_parameters does not reach, so there is no fused expert LoRA to "
                "merge here"
            )
        if effect <= 1e-3:
            # Skip, not assert, if LoRA misses the forward: a merge failure would mislead.
            pytest.skip(
                f"the expert LoRA does not reach the forward on this stack (effect "
                f"{effect}), so merge parity cannot be measured here"
            )

        merged = peft_model.merge_and_unload()
        with torch.no_grad():
            merged_logits = merged(input_ids=ids).logits.float()
        torch.testing.assert_close(merged_logits, adapter_logits, atol=1e-4, rtol=1e-3)
    finally:
        ParamWrapper.forward, ParamWrapper.get_delta_weight, PeftModel.save_pretrained = saved
        if not was_patched:
            experts_cls.forward = saved_experts_forward
            for attribute in ("_unsloth_lora_patched", "_original_forward"):
                if attribute in experts_cls.__dict__:
                    delattr(experts_cls, attribute)
        # PEFT's weakproxies break a later test's gc.get_objects(); drop refs and collect.
        peft_model = merged = model = None
        gc.collect()



def _write_cache_copy(directory, text):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "moe_utils.py"
    path.write_text(text, encoding="utf-8")
    return path


def test_a_cache_copy_that_matches_this_module_is_used():
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        import pathlib
        path = _write_cache_copy(
            pathlib.Path(directory),
            pathlib.Path(MU.__file__).read_text(encoding="utf-8"),
        )
        assert MU._cached_copy_is_current(str(path), MU.__file__)


def test_a_cache_copy_from_another_version_is_ignored():
    import pathlib
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        stale = _write_cache_copy(
            pathlib.Path(directory),
            "# an older unsloth_zoo\ndef patch_param_wrapper_for_moe():\n    return True\n",
        )
        assert not MU._cached_copy_is_current(str(stale), MU.__file__)

        previous = os.environ.get("UNSLOTH_COMPILE_LOCATION")
        os.environ["UNSLOTH_COMPILE_LOCATION"] = directory
        try:
            assert MU._load_cached_moe_utils_module() is None, (
                "a stale cache copy must not be loaded and asked to patch"
            )
        finally:
            if previous is None:
                os.environ.pop("UNSLOTH_COMPILE_LOCATION", None)
            else:
                os.environ["UNSLOTH_COMPILE_LOCATION"] = previous


def test_an_unwritable_stale_cache_still_gets_this_releases_patches(tmp_path):
    import pathlib
    import subprocess
    import textwrap

    cache = tmp_path / "unsloth_compiled_cache"
    cache.mkdir()
    stale = cache / "moe_utils.py"
    stale.write_text(
        textwrap.dedent(
            """
            def patch_param_wrapper_for_moe():
                return True
            def forward_moe_backend(*args, **kwargs):
                raise NotImplementedError
            """
        ),
        encoding="utf-8",
    )
    os.chmod(stale, 0o444)

    program = textwrap.dedent(
        """
        import json, sys
        from unsloth_zoo.temporary_patches.moe_utils import patch_param_wrapper_for_moe
        patch_param_wrapper_for_moe()
        try:
            from peft.tuners.lora.layer import ParamWrapper
        except Exception:
            print(json.dumps({"skip": "no ParamWrapper"})); sys.exit(0)
        print(json.dumps({
            "get_delta_weight_patched": bool(
                getattr(ParamWrapper.get_delta_weight, "_unsloth_moe_layout_patched", False)
            ),
        }))
        """
    )
    environment = dict(os.environ)
    environment["UNSLOTH_COMPILE_LOCATION"] = str(cache)
    environment["UNSLOTH_IS_PRESENT"] = "1"
    root = str(pathlib.Path(MU.__file__).resolve().parents[3])
    environment["PYTHONPATH"] = root + os.pathsep + environment.get("PYTHONPATH", "")
    try:
        completed = subprocess.run(
            [sys.executable, "-c", program], env=environment,
            capture_output=True, text=True, timeout=900,
        )
    finally:
        os.chmod(stale, 0o644)

    assert completed.returncode == 0, completed.stderr[-4000:]
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    if "skip" in payload:
        pytest.skip(payload["skip"])
    assert payload["get_delta_weight_patched"], (
        "a stale unwritable unsloth_compiled_cache/moe_utils.py silently kept the "
        "pre-#6930 merge"
    )


@requires_target_parameters
def test_a_forward_that_never_reads_the_stash_is_reported_rank_major(
    moe_param_wrapper_patch, legacy_lora_b_layout,
):
    """Only a measured False may override the structural rank-major/grouped answer."""
    _, wrappers = _wrap(["experts.gate_up_proj"])
    wrapper = wrappers["gate_up_proj"]
    experts_module = wrapper.get_base_layer()

    assert MU._wrapper_uses_separated_moe_lora(wrapper), \
        "the structural test must still claim this wrapper, or the test proves nothing"
    assert MU.moe_lora_b_layout_for_wrapper(wrapper) == MU.LORA_B_LAYOUT_GROUPED_BY_EXPERT

    MU._record_moe_lora_forward_verdict(experts_module, "gate_up_proj", False)
    assert MU.moe_lora_forward_applies_stash(experts_module, "gate_up_proj") is False
    assert MU.moe_lora_b_layout_for_wrapper(wrapper) == MU.LORA_B_LAYOUT_RANK_MAJOR, \
        "a forward that does not read the stash leaves PEFT's rank-major packing in place"

    MU._record_moe_lora_forward_verdict(experts_module, "gate_up_proj", True)
    assert MU.moe_lora_b_layout_for_wrapper(wrapper) == MU.LORA_B_LAYOUT_GROUPED_BY_EXPERT


def test_an_unmeasured_verdict_does_not_override_the_structural_answer(
    moe_param_wrapper_patch, legacy_lora_b_layout,
):
    """None means unmeasured, not False."""
    _, wrappers = _wrap(["experts.gate_up_proj"])
    wrapper = wrappers["gate_up_proj"]
    assert MU.moe_lora_forward_applies_stash(
        wrapper.get_base_layer(), "gate_up_proj",
    ) is None
    assert MU.moe_lora_b_layout_for_wrapper(wrapper) == MU.LORA_B_LAYOUT_GROUPED_BY_EXPERT


def test_a_failed_config_rewrite_leaves_the_original_loadable(tmp_path):
    path = tmp_path / "adapter_config.json"
    original = json.dumps({"peft_type": "LORA", "r": 8}, indent=2, sort_keys=True)
    path.write_text(original, encoding="utf-8")

    class _Boom(Exception):
        pass

    real_fdopen = os.fdopen

    def _explode(fd, *args, **kwargs):
        handle = real_fdopen(fd, *args, **kwargs)
        original_write = handle.write

        def _write(text):
            original_write(text[: len(text) // 2])
            raise _Boom("the filesystem filled up")

        handle.write = _write
        return handle

    with mock.patch.object(os, "fdopen", _explode):
        with pytest.raises(_Boom):
            MU._atomic_write_text(str(path), '{"peft_type": "LORA", "r": 16}')

    assert path.read_text(encoding="utf-8") == original, \
        "a failed rewrite must leave the original config byte for byte"
    assert json.loads(path.read_text(encoding="utf-8"))["r"] == 8
    leftovers = [p.name for p in tmp_path.iterdir() if p.name != "adapter_config.json"]
    assert leftovers == [], f"a failed write left litter behind: {leftovers}"


def test_the_atomic_rewrite_replaces_the_file_on_success(tmp_path):
    path = tmp_path / "adapter_config.json"
    path.write_text("{}", encoding="utf-8")
    payload = json.dumps({"peft_type": "LORA", "lora_B_layout": "rank_major"},
                         indent=2, sort_keys=True)
    MU._atomic_write_text(str(path), payload)
    assert path.read_text(encoding="utf-8") == payload
    assert [p.name for p in tmp_path.iterdir()] == ["adapter_config.json"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
@pytest.mark.parametrize("mode", [0o644, 0o664, 0o600])
def test_the_atomic_rewrite_keeps_the_config_permissions(tmp_path, mode):
    """mkstemp's 0600 mode would otherwise carry over to the config via os.replace."""
    path = tmp_path / "adapter_config.json"
    path.write_text(json.dumps({"peft_type": "LORA"}), encoding="utf-8")
    os.chmod(path, mode)

    MU._atomic_write_text(str(path), json.dumps({"peft_type": "LORA", "r": 8}))

    assert stat.S_IMODE(os.stat(path).st_mode) == mode
    assert json.loads(path.read_text(encoding="utf-8"))["r"] == 8


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_a_config_that_does_not_exist_yet_is_not_given_a_laxer_mode(tmp_path):
    path = tmp_path / "adapter_config.json"
    MU._atomic_write_text(str(path), "{}")
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
