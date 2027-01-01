# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""MoE layers on the Triton kernels: one graph for every layer and pass, whoever set the kernel settings."""

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from unsloth_zoo.temporary_patches import moe_utils

pytestmark = pytest.mark.usefixtures("triton_moe_on_cpu", "compile_enabled")

E, H, I, TOP_K = 4, 64, 32, 2


def _sort(top_k_index, num_experts):
    flat = top_k_index.reshape(-1)
    counts = torch.zeros(num_experts, dtype = torch.int32).index_add(0, flat, torch.ones_like(flat, dtype = torch.int32))
    return counts, flat.argsort(stable = True), torch.cumsum(counts, 0, dtype = torch.int32)


def _grouped_gemm(X, W, m_sizes, gather_indices, topk, permute_x, permute_y, kernel_config_fwd, **kwargs):
    assert kernel_config_fwd == ("tuned for", X.shape[-1])
    slots = torch.arange(gather_indices.shape[0])
    experts = (slots[:, None] >= torch.cumsum(m_sizes, 0)[None]).sum(1)
    rows = X[gather_indices // topk] if permute_x else X
    out = torch.einsum("nk,nok->no", rows, W[experts])
    return torch.empty_like(out).index_copy(0, gather_indices, out) if permute_y else out


@pytest.fixture
def tuner_calls(monkeypatch):
    cache = pytest.importorskip("unsloth.kernels.moe.autotune_cache")
    interface = pytest.importorskip("unsloth.kernels.moe.grouped_gemm.interface")
    calls = []

    @torch.compiler.disable
    def tune(num_experts, hidden_dim, intermediate_dim, top_k, dtype, weight_dtype = None, device = None):
        calls.append((num_experts, hidden_dim, intermediate_dim, top_k, dtype, weight_dtype))
        return ("tuned for", hidden_dim), None, None

    monkeypatch.setattr(cache, "get_or_autotune_moe_kernels", tune)
    monkeypatch.setattr(interface, "grouped_gemm", _grouped_gemm)
    monkeypatch.setattr(moe_utils, "moe_routing_sort", _sort)
    monkeypatch.setattr(moe_utils, "_should_use_separated_lora", lambda: False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    torch._dynamo.reset()
    yield calls
    torch._dynamo.reset()


class _Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_experts, self.hidden_dim, self.intermediate_dim = E, H, I
        self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, H).bfloat16() * 0.05, requires_grad = False)
        self.down_proj = nn.Parameter(torch.randn(E, H, I).bfloat16() * 0.05, requires_grad = False)


class _MoE(nn.Module):
    def __init__(self, packed):
        super().__init__()
        self.packed, self.gate, self.experts = packed, nn.Linear(H, E, bias = False, dtype = torch.bfloat16), _Experts()
        if packed:  # the bytes stand for a 4-bit stack
            for name in ("gate_up_proj", "down_proj"):
                bits = getattr(self.experts, name).detach().view(torch.uint8)
                setattr(self.experts, name, nn.Parameter(bits, requires_grad = False))

    def forward(self, x):
        flat = x.view(-1, x.shape[-1])
        weights, index = torch.topk(self.gate(flat).float().softmax(-1), TOP_K, dim = -1)
        args = self.experts, flat, index, weights.to(flat.dtype)
        if not self.packed:
            return x + moe_utils.forward_triton_grouped_gemm(*args).view(x.shape)
        dense = {name: getattr(self.experts, name).view(torch.bfloat16) for name in ("gate_up_proj", "down_proj")}
        out = moe_utils.swap_moe_weights_for_call(
            self.experts, *dense.values(), moe_utils.forward_triton_grouped_gemm, *args[1:],
        )
        return x + out.view(x.shape)


def _step(layers, forward, kept, reentrant):
    x = torch.randn(2, 8, H, generator = torch.Generator().manual_seed(0)).bfloat16().requires_grad_()
    h = x
    for i, layer in enumerate(layers):
        h = forward(layer, h) if i < kept else checkpoint(forward, layer, h, use_reentrant = reentrant)
    h.float().square().mean().backward()
    return h.detach(), x.grad


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("kept", [0, 1, 3])
@pytest.mark.parametrize("reentrant", [False, True])
def test_layers_and_passes_share_one_graph(tuner_calls, packed, kept, reentrant):
    torch.manual_seed(0)
    layers = nn.ModuleList([_MoE(packed) for _ in range(3)])
    want = _step(layers, _MoE.forward, kept, reentrant)
    for layer in layers:  # as they are before the first training step
        vars(layer.experts).pop("_unsloth_moe_configs"), vars(layer.experts).pop("_unsloth_moe_configs_key")
    tuner_calls.clear()
    counter = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
    compiled = torch.compile(_MoE.forward, backend = counter, dynamic = True)
    for _ in range(2):
        got = _step(layers, compiled, kept, reentrant)
        assert torch.equal(got[0], want[0])
        # Older PyTorch rounds the compiled backward differently.
        assert (got[1] - want[1]).float().norm() <= torch.finfo(torch.bfloat16).eps * want[1].float().norm()
    # The reentrant checkpoint runs its forward without gradients, which is a second graph.
    assert counter.frame_count == (2 if reentrant and kept < 3 else 1)
    assert set(tuner_calls) == {(E, H, I, TOP_K, torch.bfloat16, None), (E, I, H // 2, TOP_K, torch.bfloat16, None)}
    assert not any(hasattr(layer.experts, "_unsloth_moe_configs") for layer in layers)
