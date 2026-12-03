# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""CPU tensors reaching glm5_next / kimi_linear KDA on a host with fla live take the wrapper's torch fallback
(fla's Triton kernels cannot read CPU pointers); other devices keep fla, and the GLM safe_gate routing still applies."""

import os
import sys
import types

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
os.environ.setdefault("UNSLOTH_VENDORED_FLA_NO_AUTORUN", "1")

try:
    from unsloth_zoo.temporary_patches import fla_vendor
except ImportError as _e:
    pytest.skip(f"unsloth_zoo unavailable: {_e}", allow_module_level = True)


def _hub_wrapper(kernel, torch_ref):
    implementation = kernel

    def wrapper(*args, **kwargs):
        return implementation(*args, **kwargs)

    wrapper.__wrapped__ = torch_ref
    return wrapper


def _fake_kda_module(monkeypatch, name):
    seen = []

    def chunk_kda(q, g = None, safe_gate = False, lower_bound = None):
        seen.append(("fla", safe_gate, lower_bound))

    def fused_recurrent_kda(q, g = None):
        seen.append(("fla_recurrent",))

    def torch_chunk(q, g = None, **kwargs):
        seen.append(("torch", sorted(kwargs)))

    def torch_recurrent(q, g = None, **kwargs):
        seen.append(("torch_recurrent",))

    module = types.ModuleType(name)
    module.chunk_kimi_delta_attention = _hub_wrapper(chunk_kda, torch_chunk)
    module.recurrent_kimi_delta_attention = _hub_wrapper(fused_recurrent_kda, torch_recurrent)
    monkeypatch.setitem(sys.modules, name, module)
    return module, chunk_kda, seen


@pytest.fixture
def glm5(monkeypatch):
    monkeypatch.setattr(fla_vendor, "_kda_safe_gate_state", {"bound": None, "bounds": set(), "layers": 0})
    monkeypatch.setattr(fla_vendor, "_kda_safe_gate_hardware_ok", lambda: True)
    monkeypatch.delenv("UNSLOTH_KDA_SAFE_GATE", raising = False)
    return _fake_kda_module(monkeypatch, fla_vendor._GLM5_NEXT_MODULE)


CPU = torch.zeros(1)
META = torch.empty(1, device = "meta")  # stands in for a GPU tensor


@pytest.mark.parametrize("name", ["glm5_next", "kimi_linear"])
def test_cpu_calls_take_the_torch_fallback_other_devices_keep_fla(monkeypatch, name):
    module, chunk_kda, seen = _fake_kda_module(monkeypatch, f"transformers.models.{name}.modeling_{name}")
    assert fla_vendor._install_kda_cpu_torch_path() == 2
    assert fla_vendor._install_kda_cpu_torch_path() == 0  # idempotent
    module.chunk_kimi_delta_attention(CPU, g = 1)
    module.recurrent_kimi_delta_attention(CPU, g = 1)
    module.chunk_kimi_delta_attention(META, g = 1)
    module.recurrent_kimi_delta_attention(META, g = 1)
    assert seen == [("torch", []), ("torch_recurrent",), ("fla", False, None), ("fla_recurrent",)]
    # Repair and binding checks still see the fla kernel itself, so the repair keeps the router.
    assert fla_vendor._resolved_implementation(module.chunk_kimi_delta_attention) is chunk_kda


@pytest.mark.parametrize("router_first", [True, False])
def test_safe_gate_and_cpu_router_compose(glm5, router_first):
    module, chunk_kda, seen = glm5
    if router_first:
        fla_vendor._install_kda_cpu_torch_path()
        fla_vendor._glm5_record_kda_bound(-5.0)
    else:
        fla_vendor._glm5_record_kda_bound(-5.0)
        fla_vendor._install_kda_cpu_torch_path()
    module.chunk_kimi_delta_attention(META, g = 1)
    module.chunk_kimi_delta_attention(CPU, g = 1)  # no safe_gate kwargs leak into the torch fallback
    fla_vendor._glm5_record_kda_bound(-3.0)  # mixed bounds turn safe_gate off, the router stays
    module.chunk_kimi_delta_attention(META, g = 1)
    module.chunk_kimi_delta_attention(CPU, g = 1)
    assert seen == [("fla", True, -5.0), ("torch", []), ("fla", False, None), ("torch", [])]
    assert fla_vendor._resolved_implementation(module.chunk_kimi_delta_attention) is chunk_kda


def test_torch_fallback_bound_is_left_alone(glm5):
    module, _, seen = glm5
    cell = fla_vendor._hub_implementation_cell(module.chunk_kimi_delta_attention)
    cell.cell_contents = module.chunk_kimi_delta_attention.__wrapped__
    fla_vendor._install_kda_cpu_torch_path()
    assert cell.cell_contents is module.chunk_kimi_delta_attention.__wrapped__
