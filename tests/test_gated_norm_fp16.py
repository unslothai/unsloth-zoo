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

from types import MethodType

import pytest
import torch

modeling = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from unsloth_zoo.temporary_patches import gated_norm_fp16 as gnorm

pytestmark = pytest.mark.skipif(
    not hasattr(modeling, "Qwen3_5GatedDeltaNet"), reason = "transformers without Qwen3.5 gated delta net"
)

T = 96
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Overflows the norm input grad in float16; in_proj grads stay ~300x below that.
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
    layer = layer.to(device = DEVICE, dtype = dtype)
    for name, p in layer.named_parameters():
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
    return torch.randn(1, T, 64).to(device = DEVICE, dtype = dtype)


def _both(dtype, scale, monkeypatch, quiet_head = None, prepare = lambda layer: layer):
    x = _inputs(dtype)
    before = gnorm._STATS["engaged"]
    head = _run(prepare(_layer(dtype, quiet_head)), x, scale)
    engaged = gnorm._STATS["engaged"] - before
    monkeypatch.setenv("UNSLOTH_GATED_NORM_FP16", "0")
    base = _run(prepare(_layer(dtype, quiet_head)), x, scale)
    monkeypatch.setenv("UNSLOTH_GATED_NORM_FP16", "1")
    return head, base, engaged


def test_float16_same_when_nothing_overflows(monkeypatch):
    (out_h, g_h), (out_b, g_b), engaged = _both(torch.float16, 1.0, monkeypatch)
    assert engaged == 1
    assert torch.equal(out_h, out_b)
    assert g_h.keys() == g_b.keys()
    for name in g_h:
        a, b = g_h[name].float(), g_b[name].float()
        # 5e-3: on CUDA the closed-form backward is compiled (T4 measured 2.03e-3 on in_proj_a).
        assert float((a - b).norm() / b.norm()) < 5e-3, name


def test_float16_overflow_is_rescaled_not_inf(monkeypatch):
    (out_h, g_h), (out_b, g_b), engaged = _both(torch.float16, LARGE_SCALE, monkeypatch, quiet_head = 1)
    assert engaged == 1
    assert torch.equal(out_h, out_b)
    # Baseline must overflow here, or the test checks nothing.
    assert not all(bool(torch.isfinite(g).all()) for g in g_b.values())
    assert all(bool(torch.isfinite(g).all()) for g in g_h.values())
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

    def rounded(self, h, g):
        out = original(self, h, g)
        return (out.float() * (1 + 2 ** -11)).to(out.dtype)

    def sigmoid_gate(self, h, g):
        return original(self, h, torch.logit(torch.sigmoid(g.float()).sigmoid()).to(g.dtype))

    monkeypatch.setattr(gnorm, "_RECOMPUTE_OK", {})
    assert gnorm._recompute_matches(norm, x, gate, rounded)
    monkeypatch.setattr(gnorm, "_RECOMPUTE_OK", {})
    assert not gnorm._recompute_matches(norm, x, gate, sigmoid_gate)


def test_on_by_default(monkeypatch):
    monkeypatch.delenv("UNSLOTH_GATED_NORM_FP16", raising = False)
    assert gnorm._enabled()


@pytest.mark.parametrize("value", ["0", "false", "off", "No"])
def test_kill_switch_turns_it_off(monkeypatch, value):
    monkeypatch.setenv("UNSLOTH_GATED_NORM_FP16", value)
    layer = _layer(torch.float16)
    before = gnorm._STATS["engaged"]
    _run(layer, _inputs(torch.float16), 1.0)
    assert gnorm._STATS["engaged"] == before


def _fla_like_forward(self, x, g, residual = None, prenorm = False, residual_in_fp32 = False):
    x32 = x.float()
    y = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim = True) + self.eps) * self.weight.float()
    return (y * torch.nn.functional.silu(g.float())).to(x.dtype)


class _FlaLikeRMSNormGated(torch.nn.Module):
    def __init__(self, hidden_size, eps):
        super().__init__()
        self.eps = eps
        self.activation = "swish"
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))
        self.register_parameter("bias", None)

    forward = _fla_like_forward


def _kernelized(layer):
    layer.norm.eps = gnorm._norm_eps(layer.norm)
    layer.norm.forward = MethodType(_fla_like_forward, layer.norm)
    return layer


def _replaced(layer):
    old = layer.norm
    new = _FlaLikeRMSNormGated(old.weight.shape[0], gnorm._norm_eps(old))
    layer.norm = new.to(device = old.weight.device, dtype = old.weight.dtype)
    return layer


@pytest.mark.parametrize("prepare", [_kernelized, _replaced], ids = ["kernelized", "replaced"])
def test_float16_overflow_rescaled_for_fla_norm(monkeypatch, prepare):
    (out_h, g_h), (out_b, g_b), engaged = _both(
        torch.float16, LARGE_SCALE, monkeypatch, quiet_head = 1, prepare = prepare,
    )
    assert engaged == 1
    assert torch.equal(out_h, out_b)
    assert not all(bool(torch.isfinite(g).all()) for g in g_b.values())
    assert all(bool(torch.isfinite(g).all()) for g in g_h.values())
    ref = prepare(_layer(torch.float16, quiet_head = 1)).float()
    _, g_r = _run(ref, _inputs(torch.float16).float(), LARGE_SCALE)
    for name in g_h:
        a, b = g_h[name].float(), g_r[name]
        err = float((a - b).norm() / b.norm())
        assert err < 5e-2, (name, err)


def test_fla_norm_forward_restored_after_call():
    layer = _kernelized(_layer(torch.float16))
    bound = layer.norm.__dict__["forward"]
    before = gnorm._STATS["engaged"]
    _run(layer, _inputs(torch.float16), 1.0)
    assert gnorm._STATS["engaged"] == before + 1
    assert layer.norm.__dict__["forward"] is bound
    layer = _replaced(_layer(torch.float16))
    _run(layer, _inputs(torch.float16), 1.0)
    assert gnorm._STATS["engaged"] == before + 2
    assert "forward" not in layer.norm.__dict__


def test_unsupported_fla_norm_keeps_original_path():
    layer = _replaced(_layer(torch.float16))
    layer.norm.bias = torch.nn.Parameter(torch.zeros_like(layer.norm.weight))
    before = gnorm._STATS["engaged"]
    _run(layer, _inputs(torch.float16), 1.0)
    assert gnorm._STATS["engaged"] == before


def test_fla_norm_backward_keeps_float32_intermediates():
    # dy * silu(g) is ~1e5 here: rounding it to float16 like transformers' autograd would give inf.
    norm = _FlaLikeRMSNormGated(2, 1e-6).to(device = DEVICE, dtype = torch.float16)
    norm.__dict__[gnorm._BOX] = gnorm._Box()
    forward = gnorm._instance_norm_forward(norm)
    x = torch.tensor([[100.0, 200.0]], device = DEVICE, dtype = torch.float16, requires_grad = True)
    g = torch.full((1, 2), 10.0, device = DEVICE, dtype = torch.float16)
    before = gnorm._STATS["engaged"]
    forward(norm, x, g).backward(torch.full((1, 2), 1e4, device = DEVICE, dtype = torch.float16))
    assert gnorm._STATS["engaged"] == before + 1
    ref_norm = _FlaLikeRMSNormGated(2, 1e-6).to(DEVICE)
    x32 = x.detach().float().requires_grad_(True)
    _fla_like_forward(ref_norm, x32, g.float()).backward(torch.full((1, 2), 1e4, device = DEVICE))
    assert torch.isfinite(x.grad).all()
    torch.testing.assert_close(x.grad.float(), x32.grad, rtol = 1e-2, atol = 1e-2)


def test_compiled_layers_under_checkpoint_take_the_original_path():
    """Compiled gated delta net layers under a non-reentrant checkpoint train as with the patch off: on main the
    traced engagement count recompiled per call and the recompute picked another graph (CheckpointError)."""
    def run(enabled):
        torch._dynamo.reset()
        layers = [_layer(torch.float16, seed = seed) for seed in range(3)]
        compiled = [torch.compile(layer, backend = "aot_eager") for layer in layers]
        engaged = gnorm._STATS["engaged"]
        grads = []
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("UNSLOTH_GATED_NORM_FP16", "1" if enabled else "0")
            # Two steps at one length: the per-call engagement count guards recompiled on every call before the
            # fix, so a second step already shows it. New lengths are left out on purpose: each one recompiles the
            # gated delta net chunk loop with dynamic shapes (~50 s per run on CPU), which pushed this test past the
            # CI's 300 s timeout without catching anything more.
            for step in range(2):
                torch.manual_seed(step)
                h = torch.randn(1, T, 64, device = DEVICE, dtype = torch.float16).requires_grad_(True)
                for layer in compiled:
                    h = h + torch.utils.checkpoint.checkpoint(layer, h, use_reentrant = False)
                h.float().pow(2).mean().backward()
        grads = [p.grad.clone() for layer in layers for p in layer.parameters() if p.grad is not None]
        torch._dynamo.reset()
        return grads, gnorm._STATS["engaged"] - engaged

    on, engaged = run(True)
    off, _ = run(False)
    assert engaged == 0
    assert len(on) == len(off) and all(torch.equal(a, b) for a, b in zip(on, off))
