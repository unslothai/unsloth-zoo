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

"""float16 gated delta net layer (Qwen3.5 / Qwen4 linear attention): a GradScaler-sized loss scale must not turn
the gated RMSNorm input gradient into inf / NaN when some core_attn_out rows have near-zero variance. Without an
overflow the patched layer has the original forward and the same gradients; bfloat16 never engages."""

import pytest
import torch

modeling = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from unsloth_zoo.temporary_patches import gated_norm_fp16 as gnorm

pytestmark = pytest.mark.skipif(
    not hasattr(modeling, "Qwen3_5GatedDeltaNet"), reason = "transformers without Qwen3.5 gated delta net"
)

T = 96
# Loss scale: the norm input gradient (amplified by rsqrt of the near-zero rows) leaves float16, the in_proj
# gradients behind the delta rule stay about 300x below that, as in real Qwen3.5 / Qwen4 runs at 2**16.
LARGE_SCALE = 2.0 ** 19


def _config():
    return Qwen3_5TextConfig(
        hidden_size = 64, intermediate_size = 128, num_hidden_layers = 1, num_attention_heads = 4,
        num_key_value_heads = 2, head_dim = 16, linear_num_key_heads = 2, linear_num_value_heads = 4,
        linear_key_head_dim = 32, linear_value_head_dim = 64, linear_conv_kernel_dim = 4, vocab_size = 128,
        layer_types = ["linear_attention"],
    )


def _layer(dtype, quiet_head = None, seed = 0):
    torch.manual_seed(seed)
    layer = modeling.Qwen3_5GatedDeltaNet(_config(), layer_idx = 0)
    with torch.no_grad():
        for p in layer.parameters():
            if p.dim() > 1:
                p.normal_(0, 0.08)
        if quiet_head is not None:
            # Value channels of one head nearly zero: its core_attn_out rows have near-zero variance.
            start = 2 * layer.key_dim + quiet_head * layer.head_v_dim
            layer.in_proj_qkv.weight[start : start + layer.head_v_dim] *= 1e-4
    layer = layer.to(dtype)
    for name, p in layer.named_parameters():
        # LoRA-like: projections train, conv1d / A_log / dt_bias / norm stay frozen.
        p.requires_grad_(name.startswith("in_proj") or name.startswith("out_proj"))
    return layer


def _run(layer, x, scale):
    x = x.detach().clone().requires_grad_(True)
    out = layer(x)
    out.float().pow(2).mean().mul(scale).backward()
    grads = {n: p.grad.detach().clone() for n, p in layer.named_parameters() if p.grad is not None}
    grads["x"] = x.grad.detach().clone()
    return out.detach(), grads


@pytest.fixture(autouse = True)
def _patched(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GATED_NORM_FP16", "1")
    gnorm.patch_gated_norm_fp16()
    assert getattr(modeling.Qwen3_5GatedDeltaNet.forward, gnorm._MARK, False)
    assert getattr(modeling.Qwen3_5RMSNormGated.forward, gnorm._MARK, False)
    yield


def _inputs(dtype):
    torch.manual_seed(1)
    return torch.randn(1, T, 64).to(dtype)


def _both(dtype, scale, monkeypatch, quiet_head = None):
    x = _inputs(dtype)
    before = gnorm._STATS["engaged"]
    head = _run(_layer(dtype, quiet_head), x, scale)
    engaged = gnorm._STATS["engaged"] - before
    monkeypatch.setenv("UNSLOTH_GATED_NORM_FP16", "0")
    base = _run(_layer(dtype, quiet_head), x, scale)
    monkeypatch.setenv("UNSLOTH_GATED_NORM_FP16", "1")
    return head, base, engaged


def test_float16_same_when_nothing_overflows(monkeypatch):
    (out_h, g_h), (out_b, g_b), engaged = _both(torch.float16, 1.0, monkeypatch)
    assert engaged == 1
    assert torch.equal(out_h, out_b)
    assert g_h.keys() == g_b.keys()
    # Closed-form backward vs autograd's: same math, float16 rounding apart.
    for name in g_h:
        a, b = g_h[name].float(), g_b[name].float()
        assert float((a - b).norm() / b.norm()) < 2e-3, name


def test_float16_overflow_is_rescaled_not_inf(monkeypatch):
    (out_h, g_h), (out_b, g_b), engaged = _both(torch.float16, LARGE_SCALE, monkeypatch, quiet_head = 1)
    assert engaged == 1
    assert torch.equal(out_h, out_b)
    # The unpatched layer overflows at the norm boundary and poisons the projections behind the delta rule.
    assert not all(bool(torch.isfinite(g).all()) for g in g_b.values())
    assert all(bool(torch.isfinite(g).all()) for g in g_h.values())
    # Same gradients as a float32 copy of the layer, to float16 accuracy.
    ref = _layer(torch.float16, quiet_head = 1).float()
    _, g_r = _run(ref, _inputs(torch.float16).float(), LARGE_SCALE)
    for name in g_h:
        a, b = g_h[name].float(), g_r[name]
        err = float((a - b).norm() / b.norm())
        assert err < 5e-2, (name, err)


def test_bfloat16_never_engages(monkeypatch):
    (out_h, g_h), (out_b, g_b), engaged = _both(torch.bfloat16, LARGE_SCALE, monkeypatch, quiet_head = 1)
    assert engaged == 0
    assert torch.equal(out_h, out_b)
    for name in g_h:
        assert torch.equal(g_h[name], g_b[name]), name


def test_trainable_conv1d_keeps_original_path():
    layer = _layer(torch.float16)
    layer.conv1d.weight.requires_grad_(True)
    before = gnorm._STATS["engaged"]
    _run(layer, _inputs(torch.float16), 1.0)
    assert gnorm._STATS["engaged"] == before


def test_no_grad_untouched():
    layer = _layer(torch.float16)
    before = gnorm._STATS["engaged"]
    with torch.no_grad():
        layer(_inputs(torch.float16))
    assert gnorm._STATS["engaged"] == before


def test_recompute_check_tolerates_rounding_and_rejects_other_math(monkeypatch):
    norm = modeling.Qwen3_5RMSNormGated(64).to(torch.float16)
    x = torch.randn(32, 64).to(torch.float16)
    gate = torch.randn(32, 64).to(torch.float16)
    original = modeling.Qwen3_5RMSNormGated.forward.__wrapped__

    def rounded(self, h, g):  # what a fused / compiled forward may return: one fp16 ulp off here and there
        out = original(self, h, g)
        return (out.float() * (1 + 2 ** -11)).to(out.dtype)

    def sigmoid_gate(self, h, g):  # different math (wrong activation)
        return original(self, h, torch.logit(torch.sigmoid(g.float()).sigmoid()).to(g.dtype))

    monkeypatch.setattr(gnorm, "_RECOMPUTE_OK", {})
    assert gnorm._recompute_matches(norm, x, gate, rounded)
    monkeypatch.setattr(gnorm, "_RECOMPUTE_OK", {})
    assert not gnorm._recompute_matches(norm, x, gate, sigmoid_gate)


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("UNSLOTH_GATED_NORM_FP16")
    layer = _layer(torch.float16)
    before = gnorm._STATS["engaged"]
    _run(layer, _inputs(torch.float16), 1.0)
    assert gnorm._STATS["engaged"] == before
