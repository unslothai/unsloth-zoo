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

"""MoE same-routing replay and kept base under torch's non-reentrant checkpoint (what Unsloth uses under DDP, #3713,
and with the router aux loss): the recompute takes the forward's routing and its frozen base expert outputs, so it
saves the forward's tensors and skips one base GEMM / dequant per projection. CPU (fp32 grouped_mm) and CUDA."""

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

import unsloth_zoo.gradient_checkpointing as GC
from unsloth_zoo.temporary_patches import moe_gc_keep_base as KB
from unsloth_zoo.temporary_patches import moe_grouped_fp16 as MG
from unsloth_zoo.temporary_patches import moe_lora_fold as LF
from unsloth_zoo.temporary_patches import moe_utils as MU

_ENV = ("UNSLOTH_MOE_GC_KEEP_BASE", "UNSLOTH_MOE_GC_KEEP_BASE_MB", "UNSLOTH_MOE_LORA_FOLD", "UNSLOTH_MOE_GC_SAME_ROUTING",
        "UNSLOTH_MOE_GROUPED_TRITON", "UNSLOTH_MOE_RECOMPUTE", "UNSLOTH_MOE_NF4_FUSED", "UNSLOTH_MOE_SELECTIVE_DEQUANT")
needs_hook_query = pytest.mark.skipif(
    not hasattr(torch._C._autograd, "_top_saved_tensors_default_hooks"),
    reason = "torch without the saved-tensors hook query",
)
_CUDA = torch.cuda.is_available() and MU._check_torch_grouped_mm_supported()
DEVICES = ["cpu"] + (["cuda"] if _CUDA else [])


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for name in _ENV:
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_MOE_SELECTIVE_DEQUANT", "0")
    monkeypatch.setenv("UNSLOTH_MOE_LORA_FOLD", "0")
    MU._TRITON_GROUPED_MM_POLICY.clear()
    KB.KEEP_BASE_STATS.clear()
    KB._ORDER.clear()
    GC.MOE_GC_ROUTING_STATS.clear()
    yield
    MU._TRITON_GROUPED_MM_POLICY.clear()
    assert getattr(GC._GC_ROUTING_TLS, "frame", None) is None


def _setup(monkeypatch, device):
    if device == "cpu":
        # torch._grouped_mm runs fp32 on CPU; Unsloth only probes CUDA for it. The automatic cap is CUDA only.
        monkeypatch.setattr(MU, "_TORCH_GROUPED_MM_SUPPORTED", True)
        monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE_MB", "64")
        return torch.float32
    return torch.bfloat16


def _nf4(w):
    from bitsandbytes.nn import Params4bit
    E, N, K = w.shape
    p = Params4bit(w.reshape(-1, K).cpu(), requires_grad = False, quant_type = "nf4", blocksize = 64,
                   compress_statistics = True, quant_storage = torch.uint8).to("cuda")
    p._original_shape = torch.Size((E, N, K))
    p.quant_state.dtype = torch.bfloat16
    return p


class Experts(nn.Module):
    def __init__(self, E, H, I, device, dtype, nf4, g):
        super().__init__()
        w1 = (torch.randn(E, 2 * I, H, generator = g) * H ** -0.5).to(dtype)
        w2 = (torch.randn(E, H, I, generator = g) * I ** -0.5).to(dtype)
        self.num_experts = E
        if nf4:
            self.gate_up_proj, self.down_proj = _nf4(w1), _nf4(w2)
        else:
            self.gate_up_proj = nn.Parameter(w1.to(device), requires_grad = False)
            self.down_proj = nn.Parameter(w2.to(device), requires_grad = False)
        self.act_fn = nn.SiLU()


class Layer(nn.Module):
    """Router + experts through forward_moe_backend, LoRA r on gate_up and down. `shift_in_recompute` routes every
    token of a recompute to the next experts: a replay that does not take the forward's routing then computes other
    experts than the loss used."""

    shift_in_recompute = False

    def __init__(self, device, dtype, E = 8, H = 64, I = 48, k = 2, r = 8, nf4 = False, seed = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed + 10)
        self.router = nn.Linear(H, E, bias = False).to(device, dtype)
        with torch.no_grad():
            self.router.weight.copy_(torch.randn(E, H, generator = g) * H ** -0.5)
        self.experts = Experts(E, H, I, device, dtype, nf4, g)
        self.k, self.E = k, E
        mk = lambda *s: nn.Parameter((torch.randn(*s, generator = g) * 0.05).to(device))
        self.gu = nn.ParameterList([mk(E, H, r), mk(E, r, 2 * I)])
        self.dn = nn.ParameterList([mk(E, I, r), mk(E, r, H)])

    def forward(self, x):
        w, idx = torch.topk(torch.softmax(self.router(x).float(), -1), self.k, -1)
        w = (w / w.sum(-1, keepdim = True)).to(x.dtype)
        if self.shift_in_recompute and torch._C._current_graph_task_id() != -1:
            idx = (idx + 1) % self.E
        for name, lora in (("gate_up_proj", self.gu), ("down_proj", self.dn)):
            setattr(self.experts, MU.moe_lora_stash_name(name), (lora[0], lora[1], 2.0))
        return x + MU.forward_moe_backend(self.experts, x, idx, w)


def _layers(device, dtype, n = 2, nf4 = False):
    return nn.ModuleList([Layer(device, dtype, nf4 = nf4, seed = s) for s in range(n)]).train()


def _x(device, dtype, T = 64, H = 64):
    return (torch.randn(T, H, generator = torch.Generator().manual_seed(5)) * 0.5).to(device, dtype)


def _forward(layers, x, use_checkpoint):
    h = x
    for layer in layers:
        h = checkpoint(layer, h, use_reentrant = False) if use_checkpoint else layer(h)
    return (h.float() ** 2).mean()


def _step(layers, x0, use_checkpoint = True, backwards = 1):
    for p in layers.parameters():
        p.grad = None
    x = x0.detach().clone().requires_grad_(True)
    loss = _forward(layers, x, use_checkpoint)
    for i in range(backwards):
        loss.backward(retain_graph = i + 1 < backwards)
    return [loss.detach(), x.grad.clone(), *[p.grad.clone() for p in layers.parameters() if p.grad is not None]]


def _assert_equal(got, want):
    assert len(got) == len(want)
    for a, b in zip(got, want):
        assert torch.equal(a, b), (a - b).abs().max()


@needs_hook_query
@pytest.mark.parametrize("device", DEVICES)
def test_routing_and_kept_base_engage_bitwise(monkeypatch, device):
    """The forward keeps 2 layers x 2 base outputs and both routings; the recompute takes them all back; every
    gradient is bitwise the keep-off one, and the base GEMM runs in the forward only."""
    dtype = _setup(monkeypatch, device)
    layers, x0 = _layers(device, dtype), _x(device, dtype)
    calls = []
    real = MU._base_grouped_mm
    monkeypatch.setattr(MU, "_base_grouped_mm", lambda *a, **k: calls.append(torch.is_grad_enabled()) or real(*a, **k))
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", "0")
    off = _step(layers, x0)
    assert calls.count(True) == 8 and KB.KEEP_BASE_STATS["stored"] == 0   # forward + recompute, with grad
    calls.clear()
    GC.MOE_GC_ROUTING_STATS.clear()
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", "1")
    on = _step(layers, x0)
    _assert_equal(on, off)
    assert len(on) == 2 + 2 * 5
    # The forward runs each base GEMM once without grad and keeps it; the recompute runs none.
    assert calls == [False] * 4, calls
    assert KB.KEEP_BASE_STATS["stored"] == 4 and KB.KEEP_BASE_STATS["reused"] == 4, dict(KB.KEEP_BASE_STATS)
    assert GC.MOE_GC_ROUTING_STATS["stored"] == 2 and GC.MOE_GC_ROUTING_STATS["reused"] == 2
    assert KB.kept_base_bytes() == 0
    # And against no checkpoint at all (eager rounding may differ only in the base GEMM's autograd path).
    ref = _step(layers, x0, use_checkpoint = False)
    for a, b in zip(on, ref):
        torch.testing.assert_close(a, b, rtol = 2e-2 if dtype != torch.float32 else 1e-5, atol = 1e-5)


@needs_hook_query
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("keep", ["0", "1"])
def test_recompute_takes_the_forward_routing(monkeypatch, device, keep):
    """A recompute that routes differently (here: every token to the next experts) must still give the gradient
    of the forward that made the loss: the replay takes the forward's ids and weights."""
    dtype = _setup(monkeypatch, device)
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", keep)
    layers, x0 = _layers(device, dtype), _x(device, dtype)
    want = _step(layers, x0)
    GC.MOE_GC_ROUTING_STATS.clear()
    monkeypatch.setattr(Layer, "shift_in_recompute", True)
    got = _step(layers, x0)
    _assert_equal(got, want)
    assert GC.MOE_GC_ROUTING_STATS["reused"] == 2 and GC.MOE_GC_ROUTING_STATS["mismatch"] == 0


@needs_hook_query
@pytest.mark.parametrize("device", DEVICES)
def test_retain_graph_and_in_flight_microbatches(monkeypatch, device):
    """A second backward (retain_graph) recomputes the base its first one took; two micro-batches in flight each
    replay their own forward."""
    dtype = _setup(monkeypatch, device)
    layers, x0 = _layers(device, dtype), _x(device, dtype)
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", "0")
    off = _step(layers, x0, backwards = 2)
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", "1")
    on = _step(layers, x0, backwards = 2)
    _assert_equal(on, off)
    assert KB.KEEP_BASE_STATS["reused"] == 4 and KB.KEEP_BASE_STATS["missing"] == 4

    xs = [x0, (x0 * 1.5).flip(0)]
    refs = []
    for x in xs:
        refs.append(_step(layers, x))
    for p in layers.parameters():
        p.grad = None
    leaves = [x.detach().clone().requires_grad_(True) for x in xs]
    losses = [_forward(layers, leaf, True) for leaf in leaves]
    grads = []
    for i in (1, 0):
        for p in layers.parameters():
            p.grad = None
        losses[i].backward()
        grads.append((i, [leaves[i].grad, *[p.grad.clone() for p in layers.parameters() if p.grad is not None]]))
    for i, got in grads:
        _assert_equal(got, refs[i][1:])


@needs_hook_query
@pytest.mark.parametrize("device", DEVICES)
def test_kill_switches(monkeypatch, device):
    dtype = _setup(monkeypatch, device)
    layers, x0 = _layers(device, dtype), _x(device, dtype)
    monkeypatch.setenv("UNSLOTH_MOE_GC_SAME_ROUTING", "0")
    _step(layers, x0)
    assert sum(GC.MOE_GC_ROUTING_STATS.values()) == 0 and sum(KB.KEEP_BASE_STATS.values()) == 0
    monkeypatch.delenv("UNSLOTH_MOE_GC_SAME_ROUTING")
    with GC.suspended_checkpoint_routing():
        _step(layers, x0)
    assert sum(GC.MOE_GC_ROUTING_STATS.values()) == 0 and sum(KB.KEEP_BASE_STATS.values()) == 0


class AuxLayer(Layer):
    """output_router_logits = True: the checkpointed layer also returns its router logits for the aux loss."""

    def forward(self, x):
        return super().forward(x), self.router(x)


def _aux_step(layers, x0, use_checkpoint = True):
    lb = pytest.importorskip("transformers.models.qwen3_moe.modeling_qwen3_moe").load_balancing_loss_func
    for p in layers.parameters():
        p.grad = None
    x = x0.detach().clone().requires_grad_(True)
    h, logits = x, []
    for layer in layers:
        h, r = checkpoint(layer, h, use_reentrant = False) if use_checkpoint else layer(h)
        logits.append(r)
    aux = lb(tuple(logits), layers[0].E, layers[0].k)
    loss = (h.float() ** 2).mean() + 0.01 * aux
    loss.backward()
    assert layers[0].router.weight.grad is not None
    return [loss.detach(), aux.detach(), x.grad.clone(), *[p.grad.clone() for p in layers.parameters() if p.grad is not None]]


@needs_hook_query
@pytest.mark.parametrize("device", DEVICES)
def test_router_aux_loss(monkeypatch, device):
    """Router aux loss path (Unsloth's non-reentrant checkpoint when output_router_logits is on): the router logits
    leave the checkpoint and take the aux loss gradient. Keep-base on equals off bitwise, a rerouting recompute still
    gives the forward's gradients (router weight included), and both match no checkpoint."""
    dtype = _setup(monkeypatch, device)
    layers = nn.ModuleList([AuxLayer(device, dtype, seed = s) for s in range(2)]).train()
    x0 = _x(device, dtype)
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", "0")
    off = _aux_step(layers, x0)
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", "1")
    KB.KEEP_BASE_STATS.clear()
    GC.MOE_GC_ROUTING_STATS.clear()
    on = _aux_step(layers, x0)
    _assert_equal(on, off)
    assert KB.KEEP_BASE_STATS["stored"] == 4 and KB.KEEP_BASE_STATS["reused"] == 4, dict(KB.KEEP_BASE_STATS)
    assert GC.MOE_GC_ROUTING_STATS["stored"] == 2 and GC.MOE_GC_ROUTING_STATS["reused"] == 2
    monkeypatch.setattr(Layer, "shift_in_recompute", True)
    _assert_equal(_aux_step(layers, x0), on)
    monkeypatch.setattr(Layer, "shift_in_recompute", False)
    ref = _aux_step(layers, x0, use_checkpoint = False)
    for a, b in zip(on, ref):
        torch.testing.assert_close(a, b, rtol = 2e-2 if dtype != torch.float32 else 1e-5, atol = 1e-5)


@needs_hook_query
@pytest.mark.skipif(not _CUDA, reason = "needs CUDA with torch._grouped_mm")
def test_nf4_dequant_passes(monkeypatch):
    """QLoRA under torch's checkpoint: 3 full-stack dequants per projection per step (forward, recompute, dX) become
    2, with bitwise equal gradients."""
    pytest.importorskip("bitsandbytes")
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "0")
    layers, x0 = _layers("cuda", torch.bfloat16, n = 1, nf4 = True), _x("cuda", torch.bfloat16)
    n = []
    real = MU._dequantize_bnb4bit_full
    monkeypatch.setattr(MU, "_dequantize_bnb4bit_full", lambda p: n.append(1) or real(p))
    out = {}
    for keep, want in (("0", 6), ("1", 4)):
        monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", keep)
        n.clear()
        out[keep] = _step(layers, x0)
        assert len(n) == want, (keep, len(n))
    _assert_equal(out["1"], out["0"])


@needs_hook_query
@pytest.mark.skipif(not _CUDA, reason = "needs CUDA with torch._grouped_mm")
@pytest.mark.parametrize("nf4", [False, True])
def test_with_lora_fold(monkeypatch, nf4):
    """Fold on (Triton forced): the forward and the recompute both add the folded LoRA onto the kept base, so the
    recompute saves the forward's tensors (torch's metadata check passes) and gradients match keep off to bf16
    rounding (keep off folds inside the GEMM instead)."""
    if nf4:
        pytest.importorskip("bitsandbytes")
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "1")
    monkeypatch.setenv("UNSLOTH_MOE_LORA_FOLD", "1")
    MU._TRITON_GROUPED_MM_POLICY.clear()
    if torch.cuda.get_device_capability() < (8, 0) or not MG.triton_grouped_available(torch.device("cuda")):
        pytest.skip("Triton grouped GEMM unavailable")
    layers, x0 = _layers("cuda", torch.bfloat16, n = 1, nf4 = nf4), _x("cuda", torch.bfloat16)
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", "0")
    off = _step(layers, x0)
    LF.LORA_FOLD_STATS["accumulate"] = 0
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", "1")
    on = _step(layers, x0)
    assert LF.LORA_FOLD_STATS["accumulate"] == 4   # 2 projections x (forward + recompute)
    assert KB.KEEP_BASE_STATS["reused"] == 2
    for a, b in zip(on, off):
        cos = torch.nn.functional.cosine_similarity(a.double().flatten(), b.double().flatten(), dim = 0)
        assert cos > 0.9999, cos
        assert ((a.double() - b.double()).norm() / b.double().norm()) < 2e-2
