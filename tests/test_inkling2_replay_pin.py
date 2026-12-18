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

"""Inkling 2 NF4 experts: the checkpoint replay keeps its dequantized stacks for the backward by default on the GPUs
listed in INKLING2_REPLAY_PIN_CAPABILITIES (UNSLOTH_MOE_GC_REPLAY_PIN unset), only when the fused NF4 grouped GEMM
would decline the call; UNSLOTH_MOE_GC_REPLAY_PIN=0 is the kill switch. CPU only: devices, capability and the fused
NF4 policy are stubbed."""

import contextlib
import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

import unsloth_zoo.temporary_patches.moe_utils as mu
import unsloth_zoo.temporary_patches.moe_nf4_grouped as nf4
import unsloth_zoo.temporary_patches.moe_utils_bnb4bit as mb
from unsloth_zoo.temporary_patches.inkling2 import INKLING2_REPLAY_PIN_CAPABILITIES

PIN = "UNSLOTH_MOE_GC_REPLAY_PIN"
CUDA = torch.device("cuda", 0)


class _Inkling2LikeExperts:
    _unsloth_replay_pin_capabilities = INKLING2_REPLAY_PIN_CAPABILITIES
    num_experts = 128

    def __init__(self):
        self.gate_up_proj = object()
        self.down_proj = object()


class _OtherExperts(_Inkling2LikeExperts):
    _unsloth_replay_pin_capabilities = None


def _top_k(tokens, k = 8):
    return torch.zeros(tokens, k, dtype = torch.long)


@pytest.fixture
def gpu(monkeypatch):
    """An sm89 CUDA device in a checkpoint replay, eager, not capturing, fused NF4 auto at 64 rows per expert."""
    state = {"cap": (8, 9), "replay": True, "mode": "auto", "rows": 64}
    monkeypatch.delenv(PIN, raising = False)
    monkeypatch.delenv("UNSLOTH_MOE_RECOMPUTE", raising = False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: state["cap"])
    monkeypatch.setattr(mu, "_cuda_capturing", lambda device: False)
    monkeypatch.setattr(mu, "_in_gc_recompute", lambda: state["replay"])
    monkeypatch.setattr(nf4, "nf4_fused_mode", lambda device = None: state["mode"])
    monkeypatch.setattr(nf4, "nf4_auto_fused", lambda rows, experts, device = None: rows <= state["rows"] * experts)
    return state


def test_inkling2_declares_sm89_only():
    assert INKLING2_REPLAY_PIN_CAPABILITIES == ((8, 9),)


def test_patch_sets_the_class_flag():
    from unsloth_zoo.temporary_patches.inkling2 import patch_inkling2_moe_experts

    modeling = pytest.importorskip(
        "transformers.models.inkling2.modeling_inkling2", reason = "Inkling 2 needs transformers >= 5.24"
    )
    Inkling2Experts = modeling.Inkling2Experts
    patch_inkling2_moe_experts()
    if not callable(getattr(Inkling2Experts, "_apply_gate", None)):
        pytest.skip(reason = "Inkling 2 experts have no _apply_gate, so patch_inkling2_moe_experts leaves them unpatched")
    assert Inkling2Experts._unsloth_replay_pin_capabilities == INKLING2_REPLAY_PIN_CAPABILITIES


def test_default_pins_inkling_on_sm89_above_the_fused_cap(gpu):
    # 2048 tokens x top-8 / 128 experts = 128 rows per expert > 64: fused declines, the replay pins.
    assert mu._replay_pin_default(_Inkling2LikeExperts(), _top_k(2048), CUDA) is True


def test_default_keeps_the_fused_path_at_or_below_its_cap(gpu):
    # 1024 tokens = 64 rows per expert: the fused GEMM takes the call (pinning measured 10% slower there).
    assert mu._replay_pin_default(_Inkling2LikeExperts(), _top_k(1024), CUDA) is False
    gpu["mode"] = "1"
    assert mu._replay_pin_default(_Inkling2LikeExperts(), _top_k(4096), CUDA) is False
    gpu["mode"] = "force"
    assert mu._replay_pin_default(_Inkling2LikeExperts(), _top_k(4096), CUDA) is False


def test_default_pins_when_fused_is_off(gpu):
    gpu["mode"] = "0"
    assert mu._replay_pin_default(_Inkling2LikeExperts(), _top_k(64), CUDA) is True


@pytest.mark.parametrize("cap", [(8, 0), (8, 6), (9, 0), (12, 0), (7, 5)])
def test_default_off_on_unmeasured_gpus(gpu, cap):
    gpu["cap"] = cap
    assert mu._replay_pin_default(_Inkling2LikeExperts(), _top_k(4096), CUDA) is False


def test_default_off_for_other_models_cpu_first_pass_and_capture(gpu, monkeypatch):
    assert mu._replay_pin_default(_OtherExperts(), _top_k(4096), CUDA) is False
    assert mu._replay_pin_default(_Inkling2LikeExperts(), _top_k(4096), torch.device("cpu")) is False
    gpu["replay"] = False
    assert mu._replay_pin_default(_Inkling2LikeExperts(), _top_k(4096), CUDA) is False
    gpu["replay"] = True
    monkeypatch.setattr(mu, "_cuda_capturing", lambda device: True)
    assert mu._replay_pin_default(_Inkling2LikeExperts(), _top_k(4096), CUDA) is False


@pytest.mark.parametrize("value", ["0", "1", "", "off"])
def test_any_explicit_env_leaves_the_decision_to_the_env(gpu, monkeypatch, value):
    monkeypatch.setenv(PIN, value)
    assert mu._replay_pin_default(_Inkling2LikeExperts(), _top_k(4096), CUDA) is False


def _recompute(monkeypatch, *, default, fits = True, replay = True):
    monkeypatch.setattr(mu, "_base_is_recomputable", lambda source: True)
    monkeypatch.setattr(mu, "_source_pins_large_dequant", lambda source: True)
    monkeypatch.setattr(mu, "_in_gc_recompute", lambda: replay)
    monkeypatch.setattr(mu, "_momentary_pin_fits", lambda source, dtype = None: fits)
    return mu._moe_recompute_enabled(object(), dtype = torch.bfloat16, replay_pin_default = default)


def test_recompute_policy_with_the_default(monkeypatch):
    monkeypatch.delenv(PIN, raising = False)
    monkeypatch.delenv("UNSLOTH_MOE_RECOMPUTE", raising = False)
    assert _recompute(monkeypatch, default = False) is True               # as before: recompute
    assert _recompute(monkeypatch, default = True) is False               # replay pins
    assert _recompute(monkeypatch, default = True, fits = False) is True  # does not fit: recompute
    assert _recompute(monkeypatch, default = True, replay = False) is True  # first pass: recompute


def test_kill_switch_and_explicit_pin(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_RECOMPUTE", raising = False)
    monkeypatch.setenv(PIN, "0")
    assert _recompute(monkeypatch, default = True) is True
    monkeypatch.setenv(PIN, "1")
    assert _recompute(monkeypatch, default = False) is False   # explicit opt-in for every model, unchanged
    monkeypatch.setenv("UNSLOTH_MOE_RECOMPUTE", "1")
    assert _recompute(monkeypatch, default = True) is True     # UNSLOTH_MOE_RECOMPUTE still wins


def _dispatch(monkeypatch, experts, tokens):
    calls = []
    monkeypatch.setattr(mb, "_is_bnb4bit_param", lambda weight: True)
    monkeypatch.setattr(mu, "select_moe_backend_without_sonic", lambda device = None: "grouped_mm")
    monkeypatch.setattr(mu, "_base_is_recomputable", lambda source: True)
    monkeypatch.setattr(mu, "_source_pins_large_dequant", lambda source: True)
    monkeypatch.setattr(mu, "_momentary_pin_fits", lambda source, dtype = None: True)
    monkeypatch.setattr(mu, "forward_native_grouped_mm", lambda self, hs, ti, tw: (calls.append("recompute"), hs)[1])
    monkeypatch.setattr(mu, "swap_moe_weights_for_call", lambda self, gu, dn, fn, hs, *a: (calls.append("pin"), hs)[1])
    monkeypatch.setattr(mb, "_dequantize_bnb4bit_expert_weights", lambda weight, dtype: torch.zeros(1))
    import unsloth_zoo.temporary_patches.moe_routed as routed
    monkeypatch.setattr(routed, "routed_moe_forward", lambda *a, **k: None)
    hs = torch.zeros(tokens, 4, dtype = torch.bfloat16)
    top_k = _top_k(tokens)
    orig = mu._replay_pin_default
    monkeypatch.setattr(mu, "_replay_pin_default", lambda module, index, device: orig(module, index, CUDA))
    mb.forward_moe_backend_bnb4bit(experts, hs, top_k, torch.ones(tokens, 8))
    return calls


def test_dispatcher_pins_inkling_replay_and_honours_the_kill_switch(gpu, monkeypatch):
    assert _dispatch(monkeypatch, _Inkling2LikeExperts(), 2048) == ["pin"]
    assert _dispatch(monkeypatch, _Inkling2LikeExperts(), 1024) == ["recompute"]   # fused cap
    assert _dispatch(monkeypatch, _OtherExperts(), 2048) == ["recompute"]
    gpu["replay"] = False
    assert _dispatch(monkeypatch, _Inkling2LikeExperts(), 2048) == ["recompute"]
    gpu["replay"] = True
    monkeypatch.setenv(PIN, "0")
    assert _dispatch(monkeypatch, _Inkling2LikeExperts(), 2048) == ["recompute"]


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
