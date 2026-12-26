# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""fp16 adapters on T4 met bf16 matmul_ogs rows: grouped_mm dtype mismatch."""

import types

import pytest
import torch

from unsloth_zoo.temporary_patches import gpt_oss as go


@pytest.mark.parametrize("adapter_dtype", [torch.float16, torch.bfloat16])
def test_lora_grouped_mm_gets_the_adapter_dtype(monkeypatch, adapter_dtype):
    E, H, I, T, k, r = 2, 8, 8, 3, 2, 4
    seen = []

    def grouped_mm(x, w, offsets):
        seen.append((x.dtype, w.dtype))
        assert x.dtype == w.dtype
        return x @ w[0]

    monkeypatch.setattr(go, "native_moe_grouped_mm", grouped_mm)
    monkeypatch.setattr(go, "_ogs_lora_offsets", lambda routing_data: None)
    monkeypatch.setattr(go._OgsGateUp, "apply", staticmethod(lambda x, *a: torch.zeros(T * k, 2 * I, dtype = torch.bfloat16)))
    monkeypatch.setattr(go._OgsSwiglu, "apply", staticmethod(lambda pre, *a: pre[..., ::2].clone()))
    monkeypatch.setattr(go._OgsDown, "apply", staticmethod(lambda h, *a: torch.zeros(T, H, dtype = torch.bfloat16)))
    routing = types.SimpleNamespace(n_expts_act = k, gate_scal = torch.ones(T * k))
    gather = types.SimpleNamespace(src_indx = torch.arange(T * k))
    scatter = types.SimpleNamespace(dst_indx = torch.arange(T * k))
    lora = lambda i, o: (torch.randn(E, i, r, dtype = adapter_dtype), torch.randn(E, r, o, dtype = adapter_dtype), 2.0, E)
    module = types.SimpleNamespace(alpha = 1.702, limit = 7.0, gate_up_proj_bias = None, down_proj_bias = None)
    out = go.mxfp4_ogs_experts_forward(
        module, torch.randn(T, H, dtype = adapter_dtype), routing, gather, scatter,
        gate_up_lora = lora(H, 2 * I), down_lora = lora(I, H),
    )
    assert out.shape == (T, H) and len(seen) == 4
    assert all(pair == (adapter_dtype, adapter_dtype) for pair in seen)
