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

"""The stash probe must still give a verdict when Dynamo compiles its frame alone (fullgraph=False)."""

import importlib.util
import pathlib

import pytest
import torch

# By path, not `tests.`: that name binds to unsloth's own tests package under its CI.
_spec = importlib.util.spec_from_file_location(
    "_moe_stacked_expert_lora_sibling",
    pathlib.Path(__file__).with_name("test_moe_stacked_expert_lora_reaches_forward.py"),
)
_sibling = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sibling)
MU = _sibling.MU
_StashIgnoringExperts = _sibling._StashIgnoringExperts
_StashReadingExperts = _sibling._StashReadingExperts
_build = _sibling._build
_inputs = _sibling._inputs
restore_param_wrapper = _sibling.restore_param_wrapper


def _wrapper_and_experts(model):
    for module in model.modules():
        if type(module).__name__ == "ParamWrapper" and getattr(module, "parameter_name", None) == "gate_up_proj":
            return module, module.get_base_layer()
    raise AssertionError("no gate_up_proj ParamWrapper")


@pytest.mark.parametrize("experts_cls, expected", [(_StashIgnoringExperts, False), (_StashReadingExperts, True)])
def test_probe_gives_a_verdict_when_dynamo_compiles_its_frame(restore_param_wrapper, experts_cls, expected):
    assert MU.patch_param_wrapper_for_moe()
    model = _build(experts_cls)
    wrapper, experts = _wrapper_and_experts(model)
    x = _inputs()
    torch._dynamo.reset()
    probe = torch.compile(
        lambda: MU._measure_moe_lora_stash_read(wrapper, experts, "gate_up_proj", x, (), {}),
        fullgraph = False, backend = "eager",
    )
    assert probe() is expected
    assert MU.moe_lora_forward_applies_stash(experts, "gate_up_proj") is expected


def _records(experts, attr):
    return {name: dict(entry) if isinstance(entry, dict) else entry for name, entry in experts.__dict__.get(attr, {}).items()}


@pytest.mark.parametrize("experts_cls, expected", [(_StashIgnoringExperts, False), (_StashReadingExperts, True)])
def test_records_made_before_the_trace_stay_as_they_are(restore_param_wrapper, experts_cls, expected):
    assert MU.patch_param_wrapper_for_moe()
    model = _build(experts_cls)
    _, experts = _wrapper_and_experts(model)
    assert MU.prepare_moe_lora_records(model) >= 1
    compiled = _records(experts, MU._MOE_LORA_COMPILED_VERDICT_ATTR)
    assert compiled["gate_up_proj"][1] is expected
    assert MU.moe_lora_forward_applies_stash(experts, "gate_up_proj") is None
    x = _inputs()
    plain = model(x).detach()
    assert _records(experts, MU._MOE_LORA_COMPILED_VERDICT_ATTR) == compiled
    assert MU.moe_lora_forward_applies_stash(experts, "gate_up_proj") is expected
    graphs = []

    def backend(gm, inputs):
        graphs.append(gm)
        return gm

    torch._dynamo.reset()
    fresh = _build(experts_cls)
    fresh.load_state_dict(model.state_dict())
    MU.prepare_moe_lora_records(fresh)
    _, experts = _wrapper_and_experts(fresh)
    before = set(experts.__dict__), _records(experts, MU._MOE_LORA_COMPILED_VERDICT_ATTR)
    run = torch.compile(fresh, backend = backend)
    first = run(x).detach()
    count = len(graphs)
    assert (set(experts.__dict__), _records(experts, MU._MOE_LORA_COMPILED_VERDICT_ATTR)) == before
    second = run(x).detach()
    assert count and len(graphs) == count
    torch.testing.assert_close(first, plain)
    torch.testing.assert_close(second, plain)


def test_a_measured_answer_replaces_the_one_read_from_the_code(restore_param_wrapper, monkeypatch):
    # The code can hide that a forward applies the LoRA itself; a compiled layer must follow the measurement.
    assert MU.patch_param_wrapper_for_moe()
    model = _build(_StashReadingExperts)
    _, experts = _wrapper_and_experts(model)
    monkeypatch.setattr(MU, "_forward_statically_reads_stash", lambda module: False)
    monkeypatch.setattr(MU, "_interface_route_reads_stash", lambda module: False)
    MU.prepare_moe_lora_records(model)
    compiled = MU._MOE_LORA_COMPILED_VERDICT_ATTR
    assert MU.moe_lora_forward_applies_stash(experts, "gate_up_proj", compiled) is False
    model(_inputs())
    assert MU.moe_lora_forward_applies_stash(experts, "gate_up_proj", compiled) is True


def test_a_compiled_call_follows_the_record_made_before_the_trace(restore_param_wrapper):
    assert MU.patch_param_wrapper_for_moe()
    model = _build(_StashIgnoringExperts)
    x = _inputs()
    plain = model(x).detach()
    MU.prepare_moe_lora_records(model)
    _, experts = _wrapper_and_experts(model)
    # A wrong measured record: following it would drop the expert LoRA from the output.
    MU._record_moe_lora_forward_verdict(experts, "gate_up_proj", True)
    assert not torch.allclose(model(x), plain)
    torch._dynamo.reset()
    torch.testing.assert_close(torch.compile(model, backend = "eager")(x).detach(), plain)
