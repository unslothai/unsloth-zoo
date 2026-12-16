# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""transformers >= 5.23 Mxfp4GptOssMLP.forward calls experts.forward_routed; Unsloth's experts must answer it."""
import contextlib
import importlib.util
import os
import sys

import pytest
import torch

if importlib.util.find_spec("triton_kernels") is None:
    try:
        import vllm

        sys.path.append(os.path.join(os.path.dirname(vllm.__file__), "third_party"))
    except Exception:
        pass
if importlib.util.find_spec("triton_kernels") is None:
    pytest.skip(reason = "triton_kernels (or vLLM's vendored copy) is not installed, so patch_gpt_oss keeps the stock experts", allow_module_level = True)

import transformers.integrations.mxfp4 as M
from transformers import GptOssConfig
from unsloth_zoo.temporary_patches import gpt_oss as G


@pytest.fixture(scope = "module")
def experts_cls():
    with pytest.MonkeyPatch.context() as mp:
        # Install the class even where the hub kernels are unusable (no `kernels`, no GPU).
        mp.setattr(G, "_mxfp4_hub_kernel_unreachable", lambda: False)
        G.patch_gpt_oss()
    cls = M.Mxfp4GptOssExperts
    if cls.__module__ != G.__name__:
        pytest.skip(reason = "patch_gpt_oss left the stock Mxfp4GptOssExperts in place on this transformers")
    return cls


def test_forward_routed_runs_the_routed_forward(experts_cls, monkeypatch):
    cfg = GptOssConfig(num_local_experts = 2, intermediate_size = 64, hidden_size = 64, num_hidden_layers = 1)
    ex = experts_cls(cfg)
    seen = []

    def routing(self, h, routing_data, gather_idx, scatter_idx, *rest):
        seen.append((routing_data, gather_idx, scatter_idx))
        return h, routing_data, gather_idx, scatter_idx, None

    monkeypatch.setattr(G, "torch_cuda_device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(G, "_mxfp4_experts_routing", routing)
    monkeypatch.setattr(G, "_ogs_native_inference_ok", lambda device, backend: False)
    monkeypatch.setattr(G, "mxfp4_ogs_experts_forward", lambda self, h, *a: h * 2)
    x = torch.randn(3, 64, dtype = torch.bfloat16)
    rd, gi, si = object(), object(), object()
    out = ex.forward_routed(x, rd, gi, si)
    assert seen == [(rd, gi, si)]
    assert torch.equal(out, x * 2)


def test_upstream_mlp_calls_only_what_the_experts_define(experts_cls):
    import inspect

    mlp = getattr(M, "Mxfp4GptOssMLP", None)
    if mlp is None:
        pytest.skip(reason = "transformers < 5.23 has no Mxfp4GptOssMLP; its module level mlp_forward calls experts(...)")
    if "forward_routed" in inspect.getsource(mlp.forward):
        assert callable(getattr(experts_cls, "forward_routed", None))


@pytest.mark.parametrize("unsloth_experts", [True, False])
def test_upstream_mlp_routes_unsloth_experts_itself(experts_cls, monkeypatch, unsloth_experts):
    # Hub routing objects can come from another triton_kernels API generation than Unsloth's experts run on.
    mlp_cls = getattr(M, "Mxfp4GptOssMLP", None)
    if mlp_cls is None or hasattr(M, "mlp_forward"):
        pytest.skip(reason = "transformers < 5.22 routes through the module level mlp_forward, patched separately")
    patched = mlp_cls.forward
    assert patched._unsloth_stock_forward.__module__ == M.__name__
    calls = []
    monkeypatch.setattr(patched, "_unsloth_stock_forward", lambda self, h: calls.append("stock"))
    monkeypatch.setattr(patched, "_unsloth_routed_forward", lambda self, h: calls.append("unsloth"))
    cfg = GptOssConfig(num_local_experts = 2, intermediate_size = 64, hidden_size = 64, num_hidden_layers = 1)
    experts = experts_cls(cfg) if unsloth_experts else torch.nn.Module()
    mlp = mlp_cls(torch.nn.Module(), experts)
    x = torch.empty(1, 3, 64, device = "meta")
    mlp.forward(x)
    mlp.forward(torch.empty(1, 3, 64))
    assert calls == (["unsloth"] if unsloth_experts else ["stock"]) + ["stock"]
