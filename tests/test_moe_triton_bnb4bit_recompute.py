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

"""unsloth_triton MoE with a dequantized (bnb 4-bit) base under UNSLOTH_MOE_RECOMPUTE=1: backward rebuilds the dense
expert stacks from their providers instead of saving them, as grouped_mm's recompute does. Same output and dX as the
saving path; the providers run only in backward; no saved tensor is a dense stack; unset or 0 keeps the saving path."""

import sys
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from unsloth_zoo.temporary_patches import moe_utils


def _sorted_rows(X, gather_indices, topk, permute_x):
    return X[gather_indices // topk] if permute_x else X


def _reference_grouped_gemm(X = None, W = None, m_sizes = None, topk = None, gather_indices = None,
                            permute_x = False, permute_y = False, **kwargs):
    X = _sorted_rows(X, gather_indices, topk, permute_x)
    outputs, start = [], 0
    for expert_idx, size in enumerate(m_sizes.tolist()):
        end = start + int(size)
        outputs.append(X[start:end] @ W[expert_idx].T)
        start = end
    Y = torch.cat(outputs, dim = 0)
    if permute_y:
        Y = Y[torch.argsort(gather_indices)]
    return Y


def _reference_dX(dY = None, W = None, m_sizes = None, gather_indices = None, topk = None, permute_x = False,
                  permute_y = False, **kwargs):
    """dX of _reference_grouped_gemm: [rows * topk, K] indexed by gather_indices when permute_x (the caller sums
    over topk), else in expert-sorted row order."""
    if permute_y:
        dY = dY[gather_indices]
    parts, start = [], 0
    for expert_idx, size in enumerate(m_sizes.tolist()):
        end = start + int(size)
        parts.append(dY[start:end] @ W[expert_idx])
        start = end
    dX_sorted = torch.cat(parts, dim = 0)
    if permute_x:
        out = torch.zeros_like(dX_sorted)
        out[gather_indices] = dX_sorted
        return out
    return dX_sorted


def _install_fake_kernels(monkeypatch, calls):
    parent = None
    for name in ("unsloth", "unsloth.kernels", "unsloth.kernels.moe", "unsloth.kernels.moe.grouped_gemm"):
        module = types.ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
        if parent is not None:
            monkeypatch.setattr(parent, name.rsplit(".", 1)[1], module, raising = False)
        parent = module
    interface = types.ModuleType("unsloth.kernels.moe.grouped_gemm.interface")

    def grouped_gemm(**kwargs):
        calls["fwd"] += 1
        return _reference_grouped_gemm(**kwargs)

    def grouped_gemm_dX(**kwargs):
        calls["dX"] += 1
        return _reference_dX(**kwargs)

    interface.grouped_gemm = grouped_gemm
    interface.grouped_gemm_dX = grouped_gemm_dX
    monkeypatch.setitem(sys.modules, interface.__name__, interface)
    monkeypatch.setattr(parent, "interface", interface, raising = False)
    autotune_cache = types.ModuleType("unsloth.kernels.moe.autotune_cache")
    autotune_cache.get_or_autotune_moe_kernels = lambda **kw: (None, None, None)
    monkeypatch.setitem(sys.modules, autotune_cache.__name__, autotune_cache)
    monkeypatch.setattr(sys.modules["unsloth.kernels.moe"], "autotune_cache", autotune_cache, raising = False)
    monkeypatch.setattr(moe_utils, "_triton_moe_tensors_on_gpu", lambda module, hidden_states: True)


def _experts(num_experts = 4, hidden = 48, intermediate = 32):
    torch.manual_seed(0)
    experts = nn.Module()
    experts.num_experts = num_experts
    experts.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * intermediate, hidden, dtype = torch.float64),
                                        requires_grad = False)
    experts.down_proj = nn.Parameter(torch.randn(num_experts, hidden, intermediate, dtype = torch.float64),
                                     requires_grad = False)
    experts.act_fn = F.silu
    experts._unsloth_moe_configs = (intermediate, (None, None, None), (None, None, None))
    return experts


def _inputs(experts, num_tokens = 12, top_k = 2):
    g = torch.Generator().manual_seed(1)
    X = torch.randn(num_tokens, experts.down_proj.shape[1], dtype = torch.float64, generator = g)
    index = torch.stack([torch.randperm(experts.num_experts, generator = g)[:top_k] for _ in range(num_tokens)])
    weights = torch.rand(num_tokens, top_k, dtype = torch.float64, generator = g)
    return X, index, weights


def _run(experts, X, index, weights, providers = None, saved = None):
    X = X.clone().requires_grad_(True)
    kwargs = {} if providers is None else {"base_providers": providers}

    def pack(t):
        if saved is not None:
            saved.append(tuple(t.shape))
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = moe_utils.forward_triton_grouped_gemm(experts, X, index, weights, **kwargs)
    grad = torch.randn(out.shape, dtype = out.dtype, generator = torch.Generator().manual_seed(2))
    out.backward(grad)
    return out.detach(), X.grad


def _providers(experts, counter):
    def make(name):
        def provider():
            counter[name] += 1
            return getattr(experts, name).detach().clone()
        return provider
    return {"gate_up_proj": make("gate_up_proj"), "down_proj": make("down_proj")}


def test_recompute_matches_saving_path_and_saves_no_stack(monkeypatch):
    calls = {"fwd": 0, "dX": 0}
    _install_fake_kernels(monkeypatch, calls)
    experts = _experts()
    X, index, weights = _inputs(experts)
    saved_plain, saved_recompute = [], []
    out_plain, dX_plain = _run(experts, X, index, weights, saved = saved_plain)
    assert calls == {"fwd": 2, "dX": 0}  # the saving path's backward is autograd through the reference GEMM

    counter = {"gate_up_proj": 0, "down_proj": 0}
    providers = _providers(experts, counter)
    calls.update(fwd = 0, dX = 0)

    real_apply = moe_utils._TritonGroupedGemmRecompute.apply
    applied = []

    def apply(*args):
        applied.append(1)
        assert counter == {"gate_up_proj": 0, "down_proj": 0}  # forward uses the swapped-in W, never the provider
        return real_apply(*args)

    monkeypatch.setattr(moe_utils._TritonGroupedGemmRecompute, "apply", apply)
    out_rec, dX_rec = _run(experts, X, index, weights, providers = providers, saved = saved_recompute)
    assert len(applied) == 2
    assert calls == {"fwd": 2, "dX": 2}
    assert counter == {"gate_up_proj": 1, "down_proj": 1}  # rebuilt once each, in backward
    torch.testing.assert_close(out_rec, out_plain, rtol = 0, atol = 0)
    torch.testing.assert_close(dX_rec, dX_plain, rtol = 1e-12, atol = 1e-12)
    # The reference GEMM saves per-expert slices of W; no activation has these shapes (rows per expert < 48).
    stacks = {tuple(experts.gate_up_proj.shape[1:])[::-1], tuple(experts.down_proj.shape[1:])[::-1]}  # W[e].T
    assert stacks <= set(saved_plain), "the saving path should have saved the dense weights (test tests nothing)"
    assert not stacks & set(saved_recompute), f"recompute path saved a dense stack: {saved_recompute}"


def test_input_major_stacks_rebuild_through_the_transpose(monkeypatch):
    calls = {"fwd": 0, "dX": 0}
    _install_fake_kernels(monkeypatch, calls)
    experts = _experts()
    X, index, weights = _inputs(experts)
    out_plain, dX_plain = _run(experts, X, index, weights)
    # Same experts stored input-major ([E, in, out], grouped_mm layout): the forward transposes them for the kernel.
    experts.gate_up_proj = nn.Parameter(experts.gate_up_proj.detach().transpose(-2, -1).contiguous(),
                                        requires_grad = False)
    experts.down_proj = nn.Parameter(experts.down_proj.detach().transpose(-2, -1).contiguous(), requires_grad = False)
    experts._unsloth_grouped_mm_format = True
    counter = {"gate_up_proj": 0, "down_proj": 0}
    out_rec, dX_rec = _run(experts, X, index, weights, providers = _providers(experts, counter))
    assert counter == {"gate_up_proj": 1, "down_proj": 1}
    torch.testing.assert_close(out_rec, out_plain, rtol = 0, atol = 0)
    torch.testing.assert_close(dX_rec, dX_plain, rtol = 1e-12, atol = 1e-12)


def test_no_grad_and_trainable_base_keep_the_plain_path(monkeypatch):
    calls = {"fwd": 0, "dX": 0}
    _install_fake_kernels(monkeypatch, calls)
    experts = _experts()
    X, index, weights = _inputs(experts)
    counter = {"gate_up_proj": 0, "down_proj": 0}
    providers = _providers(experts, counter)
    monkeypatch.setattr(moe_utils._TritonGroupedGemmRecompute, "apply",
                        lambda *a: pytest.fail("recompute used where nothing needs a gradient"))
    with torch.no_grad():
        moe_utils.forward_triton_grouped_gemm(experts, X, index, weights, base_providers = providers)
    experts.gate_up_proj.requires_grad_(True)
    experts.down_proj.requires_grad_(True)
    moe_utils.forward_triton_grouped_gemm(experts, X, index, weights, base_providers = providers).sum().backward()
    assert counter == {"gate_up_proj": 0, "down_proj": 0}


@pytest.mark.parametrize(
    "env, recompute, handed",
    [
        ("1", True, True),     # UNSLOTH_MOE_RECOMPUTE=1: rebuild in backward
        (None, True, False),   # default: the stacks stay saved (no extra dequant)
        ("0", False, False),
        ("1", False, False),   # a base that must pin (trainable) never recomputes
    ],
)
def test_bnb4bit_dispatcher_hands_providers_to_triton_only_when_recomputing(monkeypatch, env, recompute, handed):
    bnb4 = pytest.importorskip("unsloth_zoo.temporary_patches.moe_utils_bnb4bit")
    from unsloth_zoo.temporary_patches import moe_routed

    experts = _experts()
    X, index, weights = _inputs(experts)
    dense = {"gate_up_proj": experts.gate_up_proj.detach(), "down_proj": experts.down_proj.detach()}
    dequant_calls = []

    def dequant(weight, dtype):
        name = "gate_up_proj" if weight is experts.gate_up_proj else "down_proj"
        dequant_calls.append(name)
        return dense[name].to(dtype)

    seen = {}

    def swap(module, gate_up, down, forward_fn, *args):
        seen["providers"] = getattr(forward_fn, "keywords", {}).get("base_providers")
        seen["func"] = getattr(forward_fn, "func", forward_fn)
        return args[0]

    monkeypatch.setattr(moe_routed, "routed_moe_forward", lambda *a, **k: None)
    monkeypatch.setattr(moe_utils, "select_moe_backend_without_sonic", lambda device = None: "unsloth_triton")
    monkeypatch.setattr(moe_utils, "_moe_recompute_enabled", lambda source, dtype = None: recompute)
    if env is None:
        monkeypatch.delenv("UNSLOTH_MOE_RECOMPUTE", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_MOE_RECOMPUTE", env)
    monkeypatch.setattr(moe_utils, "swap_moe_weights_for_call", swap)
    monkeypatch.setattr(bnb4, "_is_bnb4bit_param", lambda p: True)
    monkeypatch.setattr(bnb4, "_dequantize_bnb4bit_expert_weights", dequant)
    bnb4.forward_moe_backend_bnb4bit(experts, X.requires_grad_(True), index, weights)
    assert seen["func"] is moe_utils.forward_triton_grouped_gemm
    if not handed:
        assert seen["providers"] is None
        return
    assert sorted(seen["providers"]) == ["down_proj", "gate_up_proj"]
    dequant_calls.clear()
    rebuilt = seen["providers"]["gate_up_proj"]()
    assert dequant_calls == ["gate_up_proj"] and torch.equal(rebuilt, dense["gate_up_proj"].to(rebuilt.dtype))
