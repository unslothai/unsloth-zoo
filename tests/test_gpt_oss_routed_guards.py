# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level = True)
bnb = pytest.importorskip("bitsandbytes")
pytest.importorskip("peft")

from unsloth_zoo.temporary_patches.gpt_oss import torch_native_forward

from test_gpt_oss_routed_nf4 import H, TOP_K, _Experts, _lora_wrap, _routing


def _reference_with_lora_bias(ex, x, idx, w):
    def proj(m, v):
        base = m.base_layer
        W = bnb.functional.dequantize_4bit(base.weight.data, base.weight.quant_state).double()
        a = m.active_adapters[0]
        y = W @ v + base.bias.double()
        y = y + (m.lora_B[a].weight.double() @ (m.lora_A[a].weight.double() @ v) + m.lora_B[a].bias.double()) * m.scaling[a]
        return y
    x2 = x.reshape(-1, H).double()
    out = torch.zeros_like(x2)
    for t in range(x2.shape[0]):
        for e in idx[t].tolist():
            gu = proj(ex.gate_up_projs[e], x2[t])
            gate, up = gu[::2].clamp(max = 7.0), gu[1::2].clamp(-7.0, 7.0)
            out[t] += w[t, e].double() * proj(ex.down_projs[e], (up + 1) * gate * torch.sigmoid(1.702 * gate))
    return out.view(x.shape)


def test_lora_bias_decode_matches_peft_math():
    # lora_bias=True: PEFT adds lora_B.bias, which the routed kernels drop.
    ex = _lora_wrap(_Experts(True), lora_bias = True).eval()
    for name, p in ex.named_parameters():
        if "lora_B" in name and name.endswith("bias"):
            p.data.fill_(0.5)
    T = 2
    x = torch.randn(1, T, H, device = "cuda", dtype = torch.float32)
    idx, w = _routing(T, seed = 4)
    assert idx.numel() == T * TOP_K
    with torch.no_grad():
        got = torch_native_forward(ex, x, idx, w)
        ref = _reference_with_lora_bias(ex, x, idx, w)
    err = (got.double() - ref).abs().max().item()
    assert err <= 2 ** -6 * ref.abs().max().item() + 1e-3, (err, ref.abs().max().item())


class _NF4MLP(torch.nn.Module):
    def __init__(self, experts):
        super().__init__()
        from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
        from transformers.models.gpt_oss.modeling_gpt_oss import GptOssTopKRouter
        cfg = GptOssConfig(hidden_size = H, num_local_experts = len(experts.gate_up_projs), num_experts_per_tok = TOP_K)
        self.router = GptOssTopKRouter(cfg).cuda()
        with torch.no_grad():
            self.router.weight.normal_(0, 0.1)
            self.router.bias.normal_(0, 0.1)
        self.experts = experts


def test_routed_mlp_forward_nf4_compiles_fullgraph():
    # Pointer tables are read, not built, while compiling: data_ptr is not traceable.
    from unsloth_zoo.temporary_patches.gpt_oss_routed import routed_mlp_forward
    mlp = _NF4MLP(_Experts(True).eval()).eval()
    x = torch.randn(3, 1, H, device = "cuda", dtype = torch.float32)
    with torch.no_grad():
        eager = routed_mlp_forward(mlp, x)
        assert eager is not None and mlp.experts._unsloth_routed_nf4
        torch._dynamo.reset()
        compiled = torch.compile(lambda h: routed_mlp_forward(mlp, h), fullgraph = True)
        torch.testing.assert_close(compiled(x), eager, rtol = 1e-5, atol = 1e-5)
